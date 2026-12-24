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
}
