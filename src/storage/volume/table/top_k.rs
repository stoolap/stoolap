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
/// One row held by [`TopK`]: ordered so that the worst row of the k is the
/// greatest, which puts it on top of a max-heap.
pub(super) struct Ranked {
    key: Value,
    row_id: i64,
    row: Held,
    ascending: bool,
    nulls_first: bool,
}

/// A row [`TopK`] holds: whole, or a sealed row with only its key and
/// WHERE columns, the rest read once it is kept
pub(super) enum Held {
    Row(Row),
    /// The volume, by its place in the read's list, the row's position, and
    /// the columns read so far
    Sealed(usize, usize, Row),
}

impl Ranked {
    fn beats(&self, other: &Self) -> std::cmp::Ordering {
        rank_order(
            self.ascending,
            self.nulls_first,
            (&self.key, self.row_id),
            (&other.key, other.row_id),
        )
    }
}

/// Which of two `(key, row id)` rows a top-k keeps first: by the ORDER BY
/// rule, ties by row id, the oldest first in either order, as the sort of
/// every row keeps them
fn rank_order(
    ascending: bool,
    nulls_first: bool,
    (key, row_id): (&Value, i64),
    (other_key, other_id): (&Value, i64),
) -> std::cmp::Ordering {
    crate::core::value::compare_order_key(Some(key), Some(other_key), ascending, Some(nulls_first))
        .then(row_id.cmp(&other_id))
}

impl PartialEq for Ranked {
    fn eq(&self, other: &Self) -> bool {
        self.beats(other) == std::cmp::Ordering::Equal
    }
}

impl Eq for Ranked {}

impl PartialOrd for Ranked {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Ranked {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.beats(other)
    }
}

/// The sealed rows an ordered walk passes before it judges what is left
pub(super) const TOP_K_WALK_BUDGET: usize = 65_536;

/// About how many rows a walk passes, its filter read on each, for the cost
/// of one row an index read finds
pub(super) const TOP_K_WALK_ROWS_PER_READ: usize = 8;

/// Whether a walk that passed `walked` sealed rows and found `found` of the
/// `needed` its WHERE passes is past its budget, with more left to walk
/// than the `read` the volumes' own read of the WHERE costs. The walk is
/// judged by the share of rows passed that the WHERE kept, and passes at
/// most the `left` rows it has not reached
pub(super) fn walk_costs_more(
    (found, needed): (usize, usize),
    (walked, left): (usize, usize),
    read: usize,
) -> bool {
    if walked < TOP_K_WALK_BUDGET {
        return false;
    }
    let share = (found as f64 + 1.0) / walked as f64;
    let walk = (needed.saturating_sub(found) as f64 / share).min(left as f64);
    walk > read as f64
}

/// How a top-k walk of one volume meets the rows tying the worst key of a
/// full heap
pub(super) enum TieCut {
    /// Each row is offered
    Off,
    /// A reverse walk of a sorted volume stops at the first such row and
    /// names its position, so the run of that key is read from its start,
    /// the oldest rows first
    Mark(Option<usize>),
    /// A forward walk of that run, its ids ascending, stops at the first row
    /// the heap refuses: each row after it is newer
    Refused,
}

/// The first row of `range` whose key in the sorted column `vcol` is `key`
/// or above, by binary search; None when the column holds no raw key to
/// search by
pub(super) fn sorted_run_start(
    vol: &FrozenVolume,
    vcol: usize,
    key: &Value,
    (start, end): (usize, usize),
) -> Result<Option<usize>> {
    let target = match (key, vol.columns.data_type(vcol)) {
        (Value::Integer(i), DataType::Integer) => *i,
        (Value::Timestamp(ts), DataType::Timestamp) => {
            match crate::core::value::timestamp_code(ts) {
                Some(code) => code,
                None => return Ok(None),
            }
        }
        _ => return Ok(None),
    };
    let store = match vol.columns.should_use_group_cache() {
        true => vol.columns.compressed_store(),
        false => None,
    };
    let first = match store {
        Some(store) => store.binary_search_ge(vcol, target, &vol.meta.row_groups)?,
        None => Some(vol.columns.get(vcol)?.binary_search_ge(target)),
    };
    Ok(first.map(|first| first.clamp(start, end)))
}

/// The best `k` rows seen so far by one column, ties broken by row id,
/// the oldest row first.
pub(super) struct TopK {
    k: usize,
    col: usize,
    ascending: bool,
    nulls_first: bool,
    /// The first k rows, heaped only when a row better than their worst
    /// arrives: rows that come best first never need the heap
    pub(super) filling: Vec<Ranked>,
    /// Where the worst of `filling` is
    worst: usize,
    pub(super) heap: std::collections::BinaryHeap<Ranked>,
}

impl TopK {
    pub(super) fn new(k: usize, col: usize, ascending: bool, nulls_first: bool) -> Self {
        Self {
            k,
            col,
            ascending,
            nulls_first,
            filling: Vec::with_capacity(k.saturating_add(1).min(4096)),
            worst: 0,
            heap: std::collections::BinaryHeap::new(),
        }
    }

    /// The row ids of the rows held
    pub(super) fn row_ids(&self) -> impl Iterator<Item = i64> + '_ {
        self.filling
            .iter()
            .chain(self.heap.iter())
            .map(|r| r.row_id)
    }

    pub(super) fn offer(&mut self, row_id: i64, row: Row) {
        let Some(key) = row.get(self.col) else {
            return;
        };
        if self.admits(key, row_id) {
            let key = key.clone();
            self.keep(key, row_id, Held::Row(row));
        }
    }

    /// Keeps a row the caller found `admits` takes, by its key
    pub(super) fn keep(&mut self, key: Value, row_id: i64, row: Held) {
        let filling = self.heap.is_empty() && self.filling.len() < self.k;
        let candidate = Ranked {
            key,
            row_id,
            row,
            ascending: self.ascending,
            nulls_first: self.nulls_first,
        };
        if filling {
            if self
                .filling
                .get(self.worst)
                .is_none_or(|worst| candidate.cmp(worst) == std::cmp::Ordering::Greater)
            {
                self.worst = self.filling.len();
            }
            self.filling.push(candidate);
            return;
        }
        if self.heap.is_empty() {
            self.heap = std::mem::take(&mut self.filling).into();
        }
        self.heap.pop();
        self.heap.push(candidate);
    }

    /// Whether a row of `key` would be kept: fewer than k are held, or it
    /// beats the worst of them
    pub(super) fn admits(&self, key: &Value, row_id: i64) -> bool {
        if self.heap.is_empty() && self.filling.len() < self.k {
            return true;
        }
        self.worst().is_some_and(|worst| {
            rank_order(
                self.ascending,
                self.nulls_first,
                (key, row_id),
                (&worst.key, worst.row_id),
            ) == std::cmp::Ordering::Less
        })
    }

    /// The worst of the k rows, once k are held
    fn worst(&self) -> Option<&Ranked> {
        if !self.heap.is_empty() {
            return self.heap.peek();
        }
        if self.filling.len() < self.k {
            return None;
        }
        self.filling.get(self.worst)
    }

    /// The key a row must beat once k rows are held
    pub(super) fn worst_key(&self) -> Option<&Value> {
        self.worst().map(|r| &r.key)
    }

    /// Rows still to take before k are held
    pub(super) fn missing(&self) -> usize {
        if self.heap.is_empty() {
            self.k.saturating_sub(self.filling.len())
        } else {
            0
        }
    }

    /// Whether k rows are held and the worst has a key a side file holds:
    /// then no NULL or NaN row can beat it, both sorting after every key
    fn worst_is_keyed(&self) -> bool {
        self.worst_key()
            .is_some_and(|key| !key.is_null() && !matches!(key, Value::Float(f) if f.is_nan()))
    }

    /// The row ids held from the read's volume `slot`, into `out` sorted
    pub(super) fn held_from(&self, slot: usize, out: &mut Vec<i64>) {
        out.clear();
        for ranked in self.filling.iter().chain(self.heap.iter()) {
            if matches!(ranked.row, Held::Sealed(at, ..) if at == slot) {
                out.push(ranked.row_id);
            }
        }
        out.sort_unstable();
    }

    /// Which of two keys comes first in the statement's order
    fn order(&self, a: &Value, b: &Value) -> std::cmp::Ordering {
        crate::core::value::compare_order_key(
            Some(a),
            Some(b),
            self.ascending,
            Some(self.nulls_first),
        )
    }

    /// Which of two zones to read first: one without a bound, then by bound
    pub(super) fn bound_order(&self, a: Option<&Value>, b: Option<&Value>) -> std::cmp::Ordering {
        match (a, b) {
            (Some(a), Some(b)) => self.order(a, b),
            (a, b) => b.is_none().cmp(&a.is_none()),
        }
    }

    /// The row groups of `vol` a walk by schema column `vcol` opens, as
    /// (start, end, bound), in bound order and clipped to `start..end`: a
    /// group the zone maps of `vcol` rule out is left out, and a volume
    /// without group metadata is one group. Bounded when `group_bounds`,
    /// NULLs kept out when `null_free`
    pub(super) fn walk_groups<'v>(
        &self,
        vol: &'v FrozenVolume,
        vcol: usize,
        (group_bounds, null_free): (bool, bool),
        (start, end): (usize, usize),
    ) -> Vec<(usize, usize, Option<&'v Value>)> {
        let mut groups: Vec<(usize, usize, Option<&Value>)> = vol
            .meta
            .row_groups
            .iter()
            .filter_map(|rg| {
                let bound = match rg.zone_maps.get(vcol) {
                    Some(zm) if group_bounds => match self.zone_bound(zm, null_free) {
                        ZoneBound::Empty => return None,
                        ZoneBound::Unbounded => None,
                        ZoneBound::Key(key) => Some(key),
                    },
                    _ => None,
                };
                Some((rg.start_idx as usize, rg.end_idx as usize, bound))
            })
            .collect();
        if vol.meta.row_groups.is_empty() {
            groups.push((0, vol.meta.row_count, None));
        }
        for group in &mut groups {
            group.0 = group.0.max(start);
            group.1 = group.1.min(end);
        }
        groups.retain(|g| g.0 < g.1);
        // Bound order, not physical order: a volume written out of time order
        // has its best group anywhere. A group without a bound goes first.
        groups.sort_by(|a, b| self.bound_order(a.2, b.2));
        groups
    }

    /// True once k rows are held and no row bounded by `bound` can beat the worst
    pub(super) fn cannot_improve(&self, bound: &Value) -> bool {
        self.worst()
            .is_some_and(|worst| self.order(bound, &worst.key) == std::cmp::Ordering::Greater)
    }

    /// The rows in order, the first `offset` dropped, a sealed one completed
    /// by `fill` from its volume and position; sealed rows are completed in
    /// volume and position order, so a reader decodes each group once
    pub(super) fn into_rows(
        self,
        offset: usize,
        mut fill: impl FnMut(usize, usize, &mut Row) -> Result<()>,
    ) -> Result<RowVec> {
        let mut ranked = if self.heap.is_empty() {
            self.filling
        } else {
            self.heap.into_vec()
        };
        ranked.sort_unstable();
        let mut rows = RowVec::with_capacity(ranked.len().saturating_sub(offset));
        let mut sealed: Vec<(usize, usize, usize)> = Vec::new();
        for (at, kept) in ranked.into_iter().skip(offset).enumerate() {
            let row = match kept.row {
                Held::Row(row) => row,
                Held::Sealed(volume, position, row) => {
                    sealed.push((volume, position, at));
                    row
                }
            };
            rows.push((kept.row_id, row));
        }
        sealed.sort_unstable();
        for (volume, position, at) in sealed {
            if let Some((_, row)) = rows.get_mut(at) {
                fill(volume, position, row)?;
            }
        }
        Ok(rows)
    }

    /// The best key a row of `zone` can hold in this order, NULL when one of
    /// its NULLs comes first; `null_free` when the WHERE keeps NULL out
    pub(super) fn zone_bound<'z>(&self, zone: &'z ZoneMap, null_free: bool) -> ZoneBound<'z> {
        const NULL: Value = Value::Null(DataType::Null);
        if self.nulls_first && !null_free && zone.null_count > 0 {
            return ZoneBound::Key(&NULL);
        }
        let best = if self.ascending { &zone.min } else { &zone.max };
        match (best.is_null(), zone.null_count < zone.row_count) {
            (false, _) => ZoneBound::Key(best),
            // NaN, which no zone map bounds
            (true, true) => ZoneBound::Unbounded,
            (true, false) if null_free => ZoneBound::Empty,
            (true, false) => ZoneBound::Key(&NULL),
        }
    }
}

/// Completes the sealed rows a top-k read keeps, which come in volume and
/// position order: one volume's reader is held at a time, and its decoded
/// groups go when the next volume's rows begin
pub(super) struct KeptRows<'a> {
    pub(super) volumes: &'a [(Arc<FrozenVolume>, super::writer::ColumnMapping)],
    /// The schema columns the scan already read
    pub(super) known: &'a [bool],
    pub(super) reader: Option<(usize, super::writer::RowReader)>,
}

impl KeptRows<'_> {
    pub(super) fn fill(&mut self, volume: usize, position: usize, row: &mut Row) -> Result<()> {
        let (vol, mapping) = &self.volumes[volume];
        if self.reader.as_ref().is_none_or(|(at, _)| *at != volume) {
            self.reader = Some((volume, super::writer::RowReader::new(Arc::clone(vol))));
        }
        match self.reader.as_mut() {
            Some((_, reader)) => Ok(reader.fill(position, mapping, self.known, row)?),
            None => Ok(()),
        }
    }
}

/// What a zone map says of the rows a top-k read can take from its zone
pub(super) enum ZoneBound<'z> {
    /// None of them
    Empty,
    /// Any of them may come first
    Unbounded,
    /// None comes before this key
    Key(&'z Value),
}

impl SegmentedTable {
    /// Offers a volume's rows to a top-k by its side file's ranges in key
    /// order: k positions, then twice as many a round, none past the worst
    /// once k are held; a round is false when its scanner read the volume
    /// whole. False when the volume must still be scanned: a refused reader,
    /// the scan share passed, or `unkeyed` rows while the worst is no key.
    pub(super) fn top_k_side_rounds(
        &self,
        cs: &super::manifest::ColdSegment,
        def: &SideIndexDef,
        comparisons: &[(&str, crate::core::Operator, &Value)],
        unkeyed: bool,
        keep: &mut TopK,
        round: &mut dyn FnMut(&mut TopK, super::secondary::SidePlan) -> Result<bool>,
    ) -> Result<bool> {
        use super::secondary::SidePlan;
        use crate::core::Operator;
        let Some(side) = cs.side_for(def, Capability::Range) else {
            return Ok(false);
        };
        let schema = self.hot.schema();
        let Some(column) = def
            .leading()
            .and_then(|c| schema.columns.get(c.column as usize))
        else {
            return Ok(false);
        };
        // Descending, a NaN the range takes in comes before every key
        if !keep.ascending {
            let (low, high) =
                Self::i64_bounds(schema, comparisons, def).unwrap_or((i64::MIN, i64::MAX));
            if Self::range_misses_nan(cs, def, &KeyRange::I64(low, high)) {
                return Ok(false);
            }
        }
        let Some((mut low, mut high)) = self.side_positions(side, def, comparisons)? else {
            return Ok(false);
        };
        let share = cs.volume.meta.row_count as u64 / SIDE_SCAN_SHARE;
        let (mut walked, mut chunk) = (0, keep.k as u64);
        while low < high {
            // Once k are held, only the keys up to the worst, ties included
            if keep.missing() == 0 {
                let worst = keep.worst_key().cloned();
                let mut up_to_worst = comparisons.to_vec();
                if let Some(worst) = &worst {
                    let op = if keep.ascending {
                        Operator::Lte
                    } else {
                        Operator::Gte
                    };
                    up_to_worst.push((column.name_lower.as_str(), op, worst));
                }
                let Some((from, to)) = self.side_positions(side, def, &up_to_worst)? else {
                    return Ok(false);
                };
                (low, high) = if keep.ascending {
                    (low, to.min(high))
                } else {
                    (from.max(low), high)
                };
                if low >= high {
                    break;
                }
            }
            let take = chunk.min(high - low);
            walked += take;
            if walked > share {
                return Ok(false);
            }
            let range = if keep.ascending {
                (low, low + take)
            } else {
                (high - take, high)
            };
            if !round(keep, SidePlan::new(Arc::clone(side), def.identity, range))? {
                return Ok(true);
            }
            if keep.ascending {
                low += take;
            } else {
                high -= take;
            }
            chunk = take.saturating_mul(2);
        }
        Ok(!unkeyed || keep.worst_is_keyed())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn scan_top_k_impl(
        &self,
        walk: Option<&IndexPlan>,
        walked_only: bool,
        where_expr: Option<&dyn Expression>,
        column_name: &str,
        ascending: bool,
        nulls_first: bool,
        limit: usize,
        offset: usize,
        columns: Option<&[bool]>,
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::note_read("seg.scan_top_k");
        if self.snapshot.is_some() {
            return Ok(None);
        }
        // Without volumes the hot store answers alone, from its index or not
        // at all. No seal fence here, a query must not wait out a seal: a seal
        // registers its volume before it removes a hot row, so an answer taken
        // while the generation held saw every row hot; if a seal registered
        // meanwhile, the path below reads hot and volumes together.
        if !self.segment_mgr.has_segments() {
            let begun = self.segment_mgr.destructions_begun();
            let generation = self.segment_mgr.seal_generation();
            if !self.segment_mgr.is_destruction_in_progress() {
                let answer = self.hot.scan_top_k(
                    walk,
                    walked_only,
                    where_expr,
                    column_name,
                    ascending,
                    nulls_first,
                    limit,
                    offset,
                    columns,
                    deadline,
                )?;
                if self.segment_mgr.seal_generation() == generation
                    && !self.destruction_since(begun)
                    && !self.segment_mgr.has_segments()
                {
                    return Ok(answer);
                }
            }
        }
        let needed = limit.saturating_add(offset);
        if needed == 0 {
            return Ok(Some(RowVec::new()));
        }
        let schema = self.hot.schema();
        let col_lower = column_name.to_lowercase();
        let Some(col_idx) = schema
            .columns
            .iter()
            .position(|c| c.name_lower == col_lower)
        else {
            return Ok(None);
        };
        let null_free = !schema.columns[col_idx].nullable
            || where_expr.is_some_and(|w| index_plan::excludes_null(w, schema, column_name));
        let bounded = self.bounds_order(Some(col_idx));

        self.newest_across_seals(|generation| {
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::storage::failpoints::volume::merged_read_began();
            // The hot store answers from an index when it can; then only its
            // best rows are read, and a sealed copy of a hot row is recognised
            // per candidate instead of through a set of every matching hot row
            let cut = self.read_cut();
            let hot_top = self.hot.scan_top_k(
                walk,
                walked_only,
                where_expr,
                column_name,
                ascending,
                nulls_first,
                needed,
                0,
                columns,
                deadline,
            )?;
            let sealed_copies_checked = hot_top.is_some();
            let hot_rows = match hot_top {
                Some(rows) => rows,
                // Hot rows no walk reads would be read whole
                None if walked_only => match self.hot.fast_row_count()? {
                    Some(0) => RowVec::new(),
                    _ => return Ok(Some(None)),
                },
                None => self
                    .hot
                    .collect_access_rows(ScanAccess::Seq, where_expr, deadline)?,
            };
            let comparisons = where_expr
                .map(|e| e.collect_comparisons())
                .unwrap_or_default();
            // With no hot row left the volumes answer, but for a NULL bound,
            // which the WHERE's own read takes as before
            if walked_only
                && !sealed_copies_checked
                && comparisons.iter().any(|(_, _, v)| v.is_null())
            {
                return Ok(Some(None));
            }
            // A WHERE that keeps few rows has the walk pass most of the table
            // before it finds `needed` sealed rows, past which no row it
            // reads can be kept. When an equality reads another indexed
            // column and the WHERE cannot fail, the volumes' own read of the
            // WHERE answers once the walk costs more than it. Both are judged
            // over the sealed rows alone, the hot ones kept either way
            let switchable = !walked_only
                && where_expr.is_some_and(|w| !w.can_fail())
                && comparisons.iter().any(|&(column, op, value)| {
                    op == crate::core::Operator::Eq
                        && !value.is_null()
                        && !eq_names(column, column_name)
                        && self.hot.has_index_on_column(column)
                });
            // What the volumes' own read of the WHERE would read of each
            // volume in bound order, the range its zone maps, blooms and
            // sorted columns leave and its cost, taken a volume at a time
            // while the walk left costs more than the volumes priced
            let mut asks: Option<ReachAsks<'_>> = None;
            let mut priced: Vec<(usize, PrunedReach)> = Vec::new();
            let (mut walked, mut found) = (0usize, 0usize);
            // Judged at the budget and again each time the rows walked
            // double, so the judgments cost the walk a share of its rows
            let mut judged_at = TOP_K_WALK_BUDGET;
            let wanted = needed;
            let mut hot_skip: KeySet<i64> =
                KeySet::with_capacity_and_hasher(hot_rows.len(), Default::default());
            let mut keep = TopK::new(needed, col_idx, ascending, nulls_first);
            for (row_id, row) in hot_rows {
                hot_skip.insert(row_id);
                keep.offer(row_id, row);
            }
            // Cold rows this transaction deleted or updated are not in the volumes'
            // committed tombstones yet
            self.segment_mgr
                .insert_pending_tombstones_into(self.pending(), &mut hot_skip);

            // The tombstones before the volumes, since a compaction removes
            // those it applied only after it published
            let tombstones_arc = self.segment_mgr.tombstone_set();
            let volumes = {
                let volumes =
                    self.born_volumes(self.segment_mgr.get_volumes_newest_first_lazy(), &cut);
                #[cfg(feature = "test-failpoints")]
                crate::storage::failpoints::volume::top_k_volumes_taken();
                volumes
            };
            // A NaN, which no zone map bounds, comes first descending
            let nan_first =
                |vol: &FrozenVolume, vcol: usize| !ascending && vol.meta.nan_count(vcol) != Some(0);
            // Every volume must carry the column: one sealed before it was
            // added reads its default, which no zone map bounds
            let mut ordered: Vec<(usize, usize, Option<&Value>)> =
                Vec::with_capacity(volumes.len());
            for (i, (_, cs)) in volumes.iter().enumerate() {
                let vol = &cs.volume;
                // Through the mapping, so a renamed column's bounds and stop
                // key come from the column the schema means
                let Some(vcol) = cs.mapping.volume_column(vol, &col_lower) else {
                    return Ok(Some(None));
                };
                let bound = match vol.meta.zone_maps.get(vcol) {
                    Some(zm) if bounded && !nan_first(vol, vcol) => keep.zone_bound(zm, null_free),
                    _ => ZoneBound::Unbounded,
                };
                match bound {
                    ZoneBound::Empty => {}
                    ZoneBound::Unbounded => ordered.push((i, vcol, None)),
                    ZoneBound::Key(key) => ordered.push((i, vcol, Some(key))),
                }
            }
            ordered.sort_by(|a, b| keep.bound_order(a.2, b.2));

            let bloom_hashes = Self::precompute_bloom_hashes(&comparisons);
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::storage::failpoints::volume::merged_read_collected();
            if self.seal_moved(generation) {
                return Ok(None);
            }
            let hidden = Arc::new(Self::hidden_in(
                tombstones_arc,
                hot_skip,
                ordered.iter().map(|&(i, ..)| &volumes[i].1),
            ));
            let current_schema = self.hot.schema();
            let all_cols: Vec<usize> = (0..current_schema.columns.len()).collect();
            let prepared_filter = where_expr.map(|expr| {
                let mut filter = expr.with_aliases(&Default::default());
                filter.prepare_for_schema(current_schema);
                filter
            });
            // A sealed row is built from the key and the WHERE's columns, and
            // whole only once kept; whole from the start when the WHERE's
            // columns are not known
            let mut read_cols = vec![col_idx];
            let key_first = prepared_filter
                .as_ref()
                .is_none_or(|filter| filter.collect_column_indices(&mut read_cols));
            let needed: Option<Vec<bool>> = key_first.then(|| {
                let mut mask = vec![false; current_schema.columns.len()];
                for &ci in &read_cols {
                    if let Some(read) = mask.get_mut(ci) {
                        *read = true;
                    }
                }
                mask
            });
            let mut kept_from: Vec<(Arc<FrozenVolume>, super::writer::ColumnMapping)> = Vec::new();
            // A volume's best keys come from its side file first when the WHERE
            // reads the order column alone: other columns prune by row group.
            // A scan after the rounds passes the rows they kept, which only a
            // key-first read tells apart by volume
            let order_def = (needed.is_some() && read_cols.iter().all(|&c| c == col_idx))
                .then(|| self.order_side_def(col_idx))
                .flatten();
            let mut held_here: Vec<i64> = Vec::new();
            let open_scanner = |vol: &Arc<FrozenVolume>,
                                cs: &super::manifest::ColdSegment,
                                mapping: &super::writer::ColumnMapping,
                                (start, end): (usize, usize),
                                (walk, positions): (
                Option<super::secondary::SidePlan>,
                Option<Vec<usize>>,
            ),
                                ordered: Option<bool>|
             -> Result<VolumeScanner> {
                let mut scanner =
                    VolumeScanner::with_range(Arc::clone(vol), all_cols.clone(), start, end, None)?;
                scanner.deadline = deadline;
                scanner.set_hidden_rows(&hidden);
                scanner.set_visibility_bitmap(cs.visible.clone());
                scanner.view = self.view.clone();
                scanner.cut = cut.clone();
                scanner.set_column_mapping(mapping.clone());
                if let Some(mask) = &needed {
                    scanner.set_needed_cols(mask);
                }
                if let Some(walk) = walk {
                    scanner.set_side_plan(walk);
                }
                if let Some(positions) = positions {
                    scanner.set_positions(positions);
                }
                if let Some(ascending) = ordered {
                    scanner.set_ordered_walk(ascending);
                }
                if let Some(filter) = &prepared_filter {
                    scanner.set_filter(filter.clone_box());
                }
                Ok(scanner)
            };
            // Offers the scanner's rows; `held` names the rows of its volume
            // already kept, which a scan after the volume's side rounds meets again
            let take_rows = |scanner: &mut VolumeScanner,
                             keep: &mut TopK,
                             (slot, vcol, sorted): (usize, usize, bool),
                             held: &[i64],
                             cut: &mut TieCut|
             -> Result<usize> {
                if let Some(worst) = keep.worst_key() {
                    if sorted {
                        scanner.set_stop_key(vcol, worst, ascending);
                    } else {
                        scanner.set_skip_key(vcol, worst, ascending);
                    }
                }
                let mut found = 0usize;
                while scanner.next() {
                    found += 1;
                    #[cfg(feature = "test-failpoints")]
                    crate::storage::failpoints::volume::top_k_cold_row_built();
                    // Taken only when kept, so a passed row leaves its buffer
                    let row_id = scanner.current_row_id();
                    let Some(key) = scanner.row().get(col_idx) else {
                        continue;
                    };
                    if let TieCut::Mark(at) = cut
                        && keep.worst_key() == Some(key)
                    {
                        // The run's read offers this row
                        *at = Some(scanner.position());
                        found -= 1;
                        break;
                    }
                    if !keep.admits(key, row_id) {
                        if matches!(cut, TieCut::Refused) {
                            break;
                        }
                        continue;
                    }
                    if sealed_copies_checked && self.hot.has_row_id(row_id)? {
                        continue;
                    }
                    if held.binary_search(&row_id).is_ok() {
                        continue;
                    }
                    if needed.is_some() {
                        let (key, position) = (key.clone(), scanner.position());
                        let (row_id, row) = scanner.take_row_with_id();
                        keep.keep(key, row_id, Held::Sealed(slot, position, row));
                    } else {
                        let (row_id, row) = scanner.take_row_with_id();
                        keep.offer(row_id, row);
                    }
                    if let Some(worst) = keep.worst_key() {
                        if sorted {
                            scanner.set_stop_key(vcol, worst, ascending);
                        } else {
                            scanner.set_skip_key(vcol, worst, ascending);
                        }
                    }
                }
                match scanner.err() {
                    Some(e) => Err(e.clone()),
                    None => Ok(found),
                }
            };

            // The rows of the groups a walk would open in volume `i`'s
            // `range` that `keep` could still use, less those the zone maps
            // rule out
            let rows_open = |keep: &TopK, i: usize, vcol: usize, range: (usize, usize)| {
                let cs = &volumes[i].1;
                let vol = &cs.volume;
                let column = |name: &str| cs.mapping.volume_column(vol, name);
                let group_bounds = bounded && !nan_first(vol, vcol);
                let shift = vol.meta.group_shift();
                keep.walk_groups(vol, vcol, (group_bounds, null_free), range)
                    .into_iter()
                    .take_while(|&(.., bound)| bound.is_none_or(|b| !keep.cannot_improve(b)))
                    .filter(|&(start, ..)| {
                        vol.meta.row_groups.get(start >> shift).is_none_or(|rg| {
                            !zone_rules_out(vol, &rg.zone_maps, &comparisons, column)
                        })
                    })
                    .map(|(start, end, _)| end - start)
                    .sum::<usize>()
            };
            // Whether the walk left for the volumes' own read of the WHERE
            let mut by_index = false;
            'walk: for (at, &(i, vcol, bound)) in ordered.iter().enumerate() {
                if bound.is_some_and(|bound| keep.cannot_improve(bound)) {
                    break;
                }
                let (seg_id, cs) = &volumes[i];
                let (should_skip, mut narrow_start, mut narrow_end) = Self::prune_volume(
                    &cs.volume,
                    &cs.mapping,
                    &comparisons,
                    &bloom_hashes,
                    false,
                )?;
                if should_skip {
                    continue;
                }
                let loaded;
                let vol: &Arc<FrozenVolume> = if cs.volume.is_cold() {
                    // Through the file the list captured, so a compaction
                    // since leaves the volume readable
                    loaded = match self.load_captured(*seg_id, cs.file.as_ref())? {
                        Some(v) => v,
                        None => continue,
                    };
                    // Only a loaded volume can narrow the range through the sorted
                    // columns' binary search; a warm one already did above
                    (_, narrow_start, narrow_end) = Self::prune_volume(
                        &loaded,
                        &cs.mapping,
                        &comparisons,
                        &bloom_hashes,
                        false,
                    )?;
                    &loaded
                } else {
                    &cs.volume
                };
                let sorted = vol.is_sorted(vcol);
                let mapping = cs.mapping.clone();
                let slot = kept_from.len();
                if needed.is_some() {
                    kept_from.push((Arc::clone(vol), mapping.clone()));
                }
                held_here.clear();
                if let Some(def) = order_def.as_ref().filter(|_| !sorted) {
                    let nulls = !null_free
                        && vol
                            .meta
                            .zone_maps
                            .get(vcol)
                            .is_none_or(|zm| zm.null_count > 0);
                    // A NULL first comes before every key the side file holds
                    if !(nulls_first && nulls) {
                        let unkeyed = nulls || Self::may_hold_unkeyed_nan(cs, def);
                        let done = self.top_k_side_rounds(
                            cs,
                            def,
                            &comparisons,
                            unkeyed,
                            &mut keep,
                            &mut |keep, walk| {
                                #[cfg(feature = "test-failpoints")]
                                crate::storage::failpoints::volume::top_k_side_round();
                                let rows = (0, vol.meta.row_count);
                                let mut scanner = open_scanner(
                                    vol,
                                    cs,
                                    &mapping,
                                    rows,
                                    (Some(walk), None),
                                    None,
                                )?;
                                keep.held_from(slot, &mut held_here);
                                let cut = &mut TieCut::Off;
                                take_rows(
                                    &mut scanner,
                                    keep,
                                    (slot, vcol, sorted),
                                    &held_here,
                                    cut,
                                )?;
                                Ok(scanner.side_walked())
                            },
                        )?;
                        if done {
                            continue;
                        }
                        keep.held_from(slot, &mut held_here);
                    }
                }
                let group_bounds = bounded && !nan_first(vol, vcol);
                let groups = keep.walk_groups(
                    vol,
                    vcol,
                    (group_bounds, null_free),
                    (narrow_start, narrow_end),
                );

                for (g, &(start, end, group_bound)) in groups.iter().enumerate() {
                    if let Some(bound) = group_bound
                        && keep.cannot_improve(bound)
                    {
                        break;
                    }
                    // In a sorted volume the rows come in key order: walk from the
                    // best end and stop at the first key the heap cannot use
                    // Otherwise unusable rows pass unbuilt; DESC walks newest first
                    let walk_order = (sorted || !ascending).then_some(sorted && ascending);
                    #[cfg(feature = "test-failpoints")]
                    crate::storage::failpoints::volume::top_k_group_scanned();
                    let mut scanner =
                        open_scanner(vol, cs, &mapping, (start, end), (None, None), walk_order)?;
                    let mut cut = match (sorted, ascending) {
                        (true, false) => TieCut::Mark(None),
                        _ => TieCut::Off,
                    };
                    let mut passed = take_rows(
                        &mut scanner,
                        &mut keep,
                        (slot, vcol, sorted),
                        &held_here,
                        &mut cut,
                    )?;
                    // A reverse walk stopped at a row tying the worst key:
                    // the key's run up to it is read from its first row, or
                    // the rest of the group from its start when no search
                    // finds the run
                    let mut run_from = None;
                    if let TieCut::Mark(Some(at)) = cut {
                        let worst = keep.worst_key().cloned();
                        let found_run = match &worst {
                            Some(worst) => sorted_run_start(vol, vcol, worst, (start, at))?,
                            None => None,
                        };
                        let from = found_run.unwrap_or(start);
                        let mut run = open_scanner(
                            vol,
                            cs,
                            &mapping,
                            (from, at + 1),
                            (None, None),
                            Some(true),
                        )?;
                        let mut cut = match (found_run, vol.row_order()) {
                            (Some(_), None) => TieCut::Refused,
                            _ => TieCut::Off,
                        };
                        // Walked forward, a smaller key is passed, not a stop:
                        // the read from the group's start meets them first
                        passed += take_rows(
                            &mut run,
                            &mut keep,
                            (slot, vcol, false),
                            &held_here,
                            &mut cut,
                        )?;
                        run_from = Some(from);
                    }
                    if switchable && found < wanted {
                        found += passed;
                        // A walk its stop key ended passed the rows before
                        // it; a group the zone maps rule out, none
                        walked += match (run_from, scanner.stopped_at(), walk_order) {
                            (Some(from), ..) => end - from,
                            (None, Some(at), Some(false)) => end.saturating_sub(at + 1),
                            (None, Some(at), _) => at.saturating_sub(start),
                            (None, None, _) if scanner.skips_group_of(start) => 0,
                            (None, None, _) => end - start,
                        };
                        if found >= wanted || walked < judged_at {
                            continue;
                        }
                        judged_at = walked.saturating_mul(2);
                        #[cfg(feature = "test-failpoints")]
                        crate::storage::failpoints::volume::top_k_walk_judged();
                        let can_improve =
                            |bound: Option<&Value>| bound.is_none_or(|b| !keep.cannot_improve(b));
                        // The groups the walk would still open, by the
                        // metadata it holds: the current volume's ahead,
                        // then each volume ahead the heap's cut leaves
                        let mut left: usize = groups[g + 1..]
                            .iter()
                            .take_while(|group| can_improve(group.2))
                            .filter(|group| !scanner.skips_group_of(group.0))
                            .map(|group| group.1 - group.0)
                            .sum();
                        let rows_in = |i: usize, vcol: usize, range: (usize, usize)| {
                            rows_open(&keep, i, vcol, range)
                        };
                        // A volume's rows by its zone maps alone, an upper
                        // bound read from no file
                        let zone_rows = |i: usize, vcol: usize| {
                            let cs = &volumes[i].1;
                            let vol = &cs.volume;
                            let column = |name: &str| cs.mapping.volume_column(vol, name);
                            if zone_rules_out(vol, &vol.meta.zone_maps, &comparisons, column) {
                                0
                            } else {
                                rows_in(i, vcol, (0, vol.meta.row_count))
                            }
                        };
                        // A volume priced already counts the range its
                        // zone maps, blooms and sorted columns leave, as
                        // the walk's own read; one not priced yet, by its
                        // zone maps alone
                        let mut ahead: Vec<usize> = Vec::new();
                        for (pos, &(i, vcol, bound)) in ordered.iter().enumerate().skip(at + 1) {
                            if !can_improve(bound) {
                                break;
                            }
                            ahead.push(match priced.get(pos) {
                                Some(&(_, (range, _))) => {
                                    range.map_or(0, |range| rows_in(i, vcol, range))
                                }
                                None => zone_rows(i, vcol),
                            });
                        }
                        left += ahead.iter().sum::<usize>();
                        // A volume priced counts its read only while the
                        // heap's cut leaves a group of its range open
                        let mut read: usize = (priced.iter().zip(&ordered))
                            .take_while(|(_, volume)| can_improve(volume.2))
                            .filter(|&(&(_, (range, _)), &(i, vcol, _))| {
                                range.is_some_and(|range| rows_in(i, vcol, range) > 0)
                            })
                            .map(|(&(cost, _), _)| cost)
                            .sum();
                        // Each volume in bound order as the WHERE's own read
                        // would take it, while the walk left costs more than
                        // those priced: the rows a side file or a unique
                        // index finds, or the range it scans. A volume the
                        // heap's cut rules out is never read, as the walk
                        // never reads it
                        while walk_costs_more((found, wanted), (walked, left), read) {
                            let pos = priced.len();
                            let Some(&(i, vcol, _)) =
                                ordered.get(pos).filter(|volume| can_improve(volume.2))
                            else {
                                by_index = true;
                                break 'walk;
                            };
                            // A volume whose zone maps leave the walk no
                            // group, ahead of it or passed, holds no row the
                            // WHERE passes the heap could keep: neither
                            // priced nor read
                            let rows = match pos.checked_sub(at + 1) {
                                Some(n) => ahead.get(n).copied(),
                                None => Some(zone_rows(i, vcol)),
                            };
                            if rows == Some(0) {
                                priced.push((0, (None, None)));
                                continue;
                            }
                            let asks = match &mut asks {
                                Some(asks) => &*asks,
                                slot @ None => &*slot.insert(self.reach_asks(&comparisons)?),
                            };
                            // Before the volume's bloom and side file, which
                            // may be read from its file
                            deadline.check()?;
                            // A range the read narrows to no group the walk
                            // would open holds no row the heap could keep:
                            // no index is asked for it
                            let (range, reach) =
                                self.volume_reach_pruned(&volumes[i].1, asks, &|range| {
                                    rows_in(i, vcol, range) > 0
                                })?;
                            let narrowed = range.map_or(0, |range| rows_in(i, vcol, range));
                            let cost = reach.as_ref().map_or(0, |reach| {
                                match (&reach.positions, &reach.walk) {
                                    (Some(positions), _) => {
                                        TOP_K_WALK_ROWS_PER_READ * positions.len()
                                    }
                                    (None, Some(walk)) => {
                                        TOP_K_WALK_ROWS_PER_READ * walk.candidates() as usize
                                    }
                                    (None, None) => reach.end - reach.start,
                                }
                            });
                            read += cost;
                            if let Some(rows) =
                                pos.checked_sub(at + 1).and_then(|n| ahead.get_mut(n))
                            {
                                left = left - *rows + narrowed;
                                *rows = narrowed;
                            }
                            priced.push((cost, (range, reach)));
                            #[cfg(feature = "test-failpoints")]
                            crate::storage::failpoints::volume::top_k_volume_priced();
                        }
                    }
                }
            }
            // The volumes' rows the WHERE passes, read as the walk priced
            // them, beside the hot rows and the sealed ones already kept.
            // Rows are kept as the walk keeps them, built whole only once
            // past the offset
            if let Some(asks) = asks.filter(|_| by_index) {
                // Before the rows held are gathered
                deadline.check()?;
                #[cfg(feature = "test-failpoints")]
                crate::storage::failpoints::volume::top_k_index_read();
                let mut held: Vec<i64> = keep.row_ids().collect();
                held.sort_unstable();
                for ((_, (range, reach)), &(at, vcol, bound)) in priced.into_iter().zip(&ordered) {
                    if bound.is_some_and(|bound| keep.cannot_improve(bound)) {
                        break;
                    }
                    // A volume none of whose groups in its range the rows
                    // kept so far leave open is not read
                    let Some(reach) = reach.filter(|_| {
                        range.is_some_and(|range| rows_open(&keep, at, vcol, range) > 0)
                    }) else {
                        continue;
                    };
                    // Before the volume's file, side file or index window
                    deadline.check()?;
                    let (seg_id, cs) = &volumes[at];
                    let loaded;
                    let vol: &Arc<FrozenVolume> = if cs.volume.is_cold() {
                        loaded = match self.load_captured(*seg_id, cs.file.as_ref())? {
                            Some(v) => v,
                            None => continue,
                        };
                        &loaded
                    } else {
                        &cs.volume
                    };
                    let Some(range) = Self::reach_range(cs, vol, (&reach, false), &asks)? else {
                        continue;
                    };
                    // A cold volume, loaded, may narrow its range by its
                    // sorted columns to no group left open
                    if rows_open(&keep, at, vcol, range) == 0 {
                        continue;
                    }
                    let Some(vcol) = cs.mapping.volume_column(vol, &col_lower) else {
                        return Ok(Some(None));
                    };
                    #[cfg(feature = "test-failpoints")]
                    crate::storage::failpoints::volume::top_k_index_volume_opened();
                    let slot = kept_from.len();
                    if needed.is_some() {
                        kept_from.push((Arc::clone(vol), cs.mapping.clone()));
                    }
                    let VolumeReach {
                        walk, positions, ..
                    } = reach;
                    let mut scanner = open_scanner(
                        vol,
                        cs,
                        &cs.mapping,
                        range,
                        (walk.map(|walk| *walk), positions),
                        None,
                    )?;
                    take_rows(
                        &mut scanner,
                        &mut keep,
                        (slot, vcol, false),
                        &held,
                        &mut TieCut::Off,
                    )?;
                    #[cfg(feature = "test-failpoints")]
                    crate::storage::failpoints::volume::top_k_volume_index_read();
                }
            }
            self.check_cold()?;
            // A kept row reads the columns the statement reads that the scan
            // did not; the others stay as the scan left them, typed NULLs
            let as_scanned: Option<Vec<bool>> = needed.as_ref().map(|read| {
                read.iter()
                    .enumerate()
                    .map(|(ci, &read)| read || columns.is_some_and(|c| !c.get(ci).unwrap_or(&true)))
                    .collect()
            });
            let mut kept = KeptRows {
                volumes: &kept_from,
                known: as_scanned.as_deref().unwrap_or_default(),
                reader: None,
            };
            let rows = keep.into_rows(offset, |slot, position, row| {
                deadline.charge(DeadlineSite::StorageRead, 1)?;
                kept.fill(slot, position, row)
            })?;
            Ok(Some(Some(rows)))
        })
    }
}
