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

use super::publication::VisibilityChange;
use super::*;

/// Recompute the visibility bitmaps for all segments in `segments`, ordered
/// as `seg_order` (ascending), `bounds` the id range of each from the
/// manifest: every segment masked by the live copies of the segments after it
pub(super) fn compute_visibility_bitmaps(
    seg_order: &[u64],
    bounds: &crate::common::KeyMap<u64, (i64, i64)>,
    segments: &mut crate::common::KeyMap<u64, ColdSegment>,
) {
    mask_segments(seg_order, |_| true, bounds, segments);
}

/// The visibility of a compaction's `outputs` in `segments`, ordered as
/// `seg_order` (ascending), `bounds` the id range of each from the manifest:
/// each output masked by the live copies of the segments after it. The
/// others keep theirs: the batch is closed over overlap and no copy outside
/// it outlives a tombstone it applies, so nothing that masked them is gone
pub(super) fn mask_outputs(
    seg_order: &[u64],
    outputs: &[u64],
    bounds: &crate::common::KeyMap<u64, (i64, i64)>,
    segments: &mut crate::common::KeyMap<u64, ColdSegment>,
) {
    mask_segments(
        seg_order,
        |seg_id| outputs.contains(seg_id),
        bounds,
        segments,
    );
    debug_assert!(
        same_as_full_pass(seg_order, bounds, segments),
        "a compaction's publication changed a bitmap the full pass would set otherwise"
    );
}

/// A segment's volume and dead positions, taken out of the map for a pass
type HeldCopies = Option<(Arc<FrozenVolume>, Option<Arc<[u32]>>)>;

/// Sets the visibility of each segment of `seg_order` that `target` names:
/// its dead positions, and each position whose id a later segment holds a
/// live copy of. Only rows where a target's id range meets another segment's
/// are read, each a bounded number of times however many segments overlap.
/// A dead copy takes no part in precedence; an untouched target keeps no bitmap
fn mask_segments(
    seg_order: &[u64],
    target: impl Fn(&u64) -> bool,
    bounds: &crate::common::KeyMap<u64, (i64, i64)>,
    segments: &mut crate::common::KeyMap<u64, ColdSegment>,
) {
    let held: Vec<HeldCopies> = (seg_order.iter())
        .map(|id| (segments.get(id)).map(|cs| (Arc::clone(&cs.volume), cs.dead.clone())))
        .collect();
    let ranges: Vec<Option<(i64, i64)>> = (seg_order.iter().zip(&held))
        .map(|(id, held)| {
            let (volume, _) = held.as_ref()?;
            bounds.get(id).copied().or_else(|| volume.id_bounds())
        })
        .collect();
    let targets: Vec<bool> = seg_order.iter().map(&target).collect();
    // Per position: the parts of its range a later segment shares, read when
    // it is a target, and the parts an earlier target shares, where its live
    // copies can hide one
    let newer: Vec<Box<[(i64, i64)]>> = (0..seg_order.len())
        .map(|p| match targets[p] {
            true => covered(ranges[p], ranges[p + 1..].iter().flatten().copied()),
            false => Box::default(),
        })
        .collect();
    let older: Vec<Box<[(i64, i64)]>> = (0..seg_order.len())
        .map(|p| {
            covered(
                ranges[p],
                (0..p).filter(|&q| targets[q]).filter_map(|q| ranges[q]),
            )
        })
        .collect();
    let mut bits: Vec<Option<Vec<u64>>> = (held.iter().zip(&targets))
        .map(|(held, &is_target)| {
            let (volume, dead) = held.as_ref().filter(|_| is_target)?;
            (dead.as_deref()).map(|dead| bits_without(volume.meta.row_count, dead))
        })
        .collect();
    let mut shared = (held.iter().enumerate())
        .filter(|&(p, _)| !newer[p].is_empty() || !older[p].is_empty())
        .filter_map(|(_, held)| held.as_ref())
        .peekable();
    if shared.peek().is_some() {
        if shared.all(|(volume, _)| ascends(volume)) {
            merge_copies(&held, &newer, &older, &mut bits);
        } else {
            hash_copies(&held, &newer, &older, &mut bits);
        }
    }
    for ((seg_id, &is_target), bits) in seg_order.iter().zip(&targets).zip(bits) {
        if is_target && let Some(cs) = segments.get_mut(seg_id) {
            cs.visible = bits.map(Arc::new);
        }
    }
}

/// Masks the targets when every volume sharing ids holds them ascending: one
/// merge of their shared rows, by id and newest copy first, with no set
fn merge_copies(
    held: &[HeldCopies],
    newer: &[Box<[(i64, i64)]>],
    older: &[Box<[(i64, i64)]>],
    bits: &mut [Option<Vec<u64>>],
) {
    use std::cmp::Reverse;
    // Per position: the row slices its shared parts cut, and where it stands
    let mut slices: Vec<Vec<(usize, usize)>> = Vec::with_capacity(held.len());
    let mut at = vec![(0usize, 0usize); held.len()];
    let mut heap = std::collections::BinaryHeap::new();
    for (p, held) in held.iter().enumerate() {
        let mut rows = Vec::new();
        if let Some((volume, _)) = held {
            let ids = &volume.meta.row_ids;
            for (lo, hi) in merged(newer[p].iter().chain(&older[p]).copied().collect()) {
                let start = ids.first_at_least(0..ids.len(), lo);
                let end = hi
                    .checked_add(1)
                    .map_or(ids.len(), |past| ids.first_at_least(0..ids.len(), past));
                if start < end {
                    rows.push((start, end));
                }
            }
            if let Some(&(start, _)) = rows.first() {
                at[p] = (0, start);
                heap.push(Reverse((ids.at(start), Reverse(p))));
            }
        }
        slices.push(rows);
    }
    let (mut current, mut newer_live) = (None, false);
    while let Some(Reverse((id, Reverse(p)))) = heap.pop() {
        count_visibility_visits(1);
        let Some((volume, dead)) = &held[p] else {
            continue;
        };
        let (slice, pos) = at[p];
        if current != Some(id) {
            (current, newer_live) = (Some(id), false);
        }
        // Only a target reads a later segment's parts
        if newer_live && !newer[p].is_empty() {
            hide(&mut bits[p], volume.meta.row_count, pos);
        }
        if dead
            .as_deref()
            .is_none_or(|dead| dead.binary_search(&(pos as u32)).is_err())
        {
            newer_live = true;
        }
        // Rows below every other cursor's id have no other copy: skipped
        let Some(&Reverse((least, _))) = heap.peek() else {
            break;
        };
        let ids = &volume.meta.row_ids;
        let mut next = None;
        for (s, &(start, end)) in slices[p].iter().enumerate().skip(slice) {
            let from = if s == slice { pos + 1 } else { start };
            let skip = skip_below(ids, from..end, least);
            if skip < end {
                next = Some((s, skip));
                break;
            }
        }
        if let Some((slice, pos)) = next {
            at[p] = (slice, pos);
            heap.push(Reverse((ids.at(pos), Reverse(p))));
        }
    }
}

/// Masks the targets newest segment first by a set of the live ids that can
/// hide an earlier target, for volumes whose ids do not all ascend
fn hash_copies(
    held: &[HeldCopies],
    newer: &[Box<[(i64, i64)]>],
    older: &[Box<[(i64, i64)]>],
    bits: &mut [Option<Vec<u64>>],
) {
    let mut newer_live: crate::common::KeySet<i64> = crate::common::KeySet::default();
    for (p, held) in held.iter().enumerate().rev() {
        let Some((volume, dead)) = held else {
            continue;
        };
        let ids = &volume.meta.row_ids;
        if !newer[p].is_empty() && !newer_live.is_empty() {
            for (pos, id) in ids.iter().enumerate() {
                count_visibility_visits(1);
                if within(&newer[p], id) && newer_live.contains(&id) {
                    hide(&mut bits[p], volume.meta.row_count, pos);
                }
            }
        }
        if !older[p].is_empty() {
            let mut dead = dead.as_deref().unwrap_or(&[]).iter().peekable();
            for (pos, id) in ids.iter().enumerate() {
                count_visibility_visits(1);
                if dead.next_if_eq(&&(pos as u32)).is_none() && within(&older[p], id) {
                    newer_live.insert(id);
                }
            }
        }
    }
}

/// Clears `pos` in a bitmap over `row_count` rows, made full on first use
fn hide(bits: &mut Option<Vec<u64>>, row_count: usize, pos: usize) {
    let bits = bits.get_or_insert_with(|| bits_without(row_count, &[]));
    bits[pos >> 6] &= !(1u64 << (pos & 63));
}

/// Whether `volume` holds its ids ascending, from the decided order when
/// there is one, else by a scan that decides nothing
fn ascends(volume: &FrozenVolume) -> bool {
    match volume.meta.row_order.get() {
        Some(order) => order.is_none(),
        None => {
            count_visibility_visits(volume.meta.row_count);
            volume.meta.row_ids.ascends()
        }
    }
}

/// The parts of `range` that `others` cover, sorted and merged; none of an
/// absent range
pub(super) fn covered(
    range: Option<(i64, i64)>,
    others: impl Iterator<Item = (i64, i64)>,
) -> Box<[(i64, i64)]> {
    let Some(range) = range else {
        return Box::default();
    };
    merged(
        others
            .filter(|&(lo, hi)| lo <= range.1 && range.0 <= hi)
            .map(|(lo, hi)| (lo.max(range.0), hi.min(range.1)))
            .collect(),
    )
}

/// `parts` sorted, with the ones that meet or touch made one, holding no
/// room for the parts merged away
fn merged(mut parts: Vec<(i64, i64)>) -> Box<[(i64, i64)]> {
    parts.sort_unstable();
    parts.dedup_by(|next, kept| {
        let joins = next.0 <= kept.1.saturating_add(1);
        if joins {
            kept.1 = kept.1.max(next.1);
        }
        joins
    });
    parts.into_boxed_slice()
}

/// The first of `rows` whose id is `least` or larger, in ids that ascend:
/// steps that double from the start, then a search inside the last step,
/// so skipping k rows reads O(log k) ids and skipping none reads one
fn skip_below(ids: &super::row_ids::RowIds, rows: std::ops::Range<usize>, least: i64) -> usize {
    let (mut below, mut step) = (rows.start, 1);
    loop {
        if below >= rows.end {
            return rows.end;
        }
        count_visibility_visits(1);
        if ids.at(below) >= least {
            return below;
        }
        let probe = below.saturating_add(step).min(rows.end);
        if probe == rows.end || {
            count_visibility_visits(1);
            ids.at(probe) >= least
        } {
            count_visibility_visits(search_reads(probe - below));
            return ids.first_at_least(below + 1..probe, least);
        }
        (below, step) = (probe + 1, step * 2);
    }
}

/// The ids a binary search over `len` positions reads
fn search_reads(len: usize) -> usize {
    (usize::BITS - len.leading_zeros()) as usize
}

/// Whether `id` falls in one of the sorted, merged `parts`
fn within(parts: &[(i64, i64)], id: i64) -> bool {
    let i = parts.partition_point(|&(_, hi)| hi < id);
    parts.get(i).is_some_and(|&(lo, _)| lo <= id)
}

/// The id range each manifest entry records, by segment
pub(super) fn segment_bounds<'a>(
    metas: impl IntoIterator<Item = &'a SegmentMeta>,
) -> crate::common::KeyMap<u64, (i64, i64)> {
    metas
        .into_iter()
        .map(|m| (m.segment_id, (m.min_row_id, m.max_row_id)))
        .collect()
}

/// Whether every segment's visibility equals what `compute_visibility_bitmaps`
/// gives the same map, an absent bitmap and a full one counting as one
#[cfg(debug_assertions)]
fn same_as_full_pass(
    seg_order: &[u64],
    bounds: &crate::common::KeyMap<u64, (i64, i64)>,
    segments: &crate::common::KeyMap<u64, ColdSegment>,
) -> bool {
    let bits_of = |cs: &ColdSegment| match &cs.visible {
        Some(bits) => (**bits).clone(),
        None => bits_without(cs.volume.meta.row_count, &[]),
    };
    let mut full = segments.clone();
    compute_visibility_bitmaps(seg_order, bounds, &mut full);
    segments
        .iter()
        .all(|(id, cs)| full.get(id).is_some_and(|f| bits_of(f) == bits_of(cs)))
}

#[cfg(not(debug_assertions))]
fn same_as_full_pass(
    _: &[u64],
    _: &crate::common::KeyMap<u64, (i64, i64)>,
    _: &crate::common::KeyMap<u64, ColdSegment>,
) -> bool {
    true
}

/// Positions of `cs` whose copy is visible
pub(super) fn visible_positions(cs: &ColdSegment) -> usize {
    let n = cs.volume.meta.row_ids.len();
    let Some(bits) = &cs.visible else {
        return n;
    };
    let full: usize = bits
        .iter()
        .take(n / 64)
        .map(|w| w.count_ones() as usize)
        .sum();
    let tail = bits
        .get(n / 64)
        .filter(|_| !n.is_multiple_of(64))
        .map_or(0, |w| (w & ((1u64 << (n % 64)) - 1)).count_ones() as usize);
    full + tail
}

/// One search in a volume of `n` rows, in walked ids: a step that misses
/// the cache costs about what four ids walked in order do
fn search_cost(n: usize) -> usize {
    4 * (usize::BITS - n.leading_zeros()) as usize
}

/// Visible copies in `segments` of the ids `tombstones` holds. A segment no
/// tombstone falls in by its `bounds` (sorted by segment id) is skipped, one
/// whose order is decided is searched when that is cheaper, any other is
/// walked; no order is decided. Tombstones too many, or a map too sparse, to
/// search or sort out cheaper walk them all
pub(super) fn tombstoned_visible(
    segments: &KeyMap<u64, ColdSegment>,
    tombstones: &KeyMap<i64, u64>,
    bounds: &[(u64, i64, i64)],
) -> usize {
    let rows: usize = segments.values().map(|cs| cs.volume.meta.row_count).sum();
    let widest = segments.values().map(|cs| cs.volume.meta.row_count).max();
    // A pass over the keys visits every slot, so it costs the capacity
    let pass = tombstones.capacity();
    let search = tombstones
        .len()
        .saturating_mul(search_cost(widest.unwrap_or(0)));
    let narrow = pass.saturating_mul(segments.len()).saturating_add(search) <= rows;
    let range_of = |id: &u64| {
        let k = bounds
            .binary_search_by(|b| {
                #[cfg(feature = "test-failpoints")]
                crate::storage::failpoints::volume::count_bounds_probe();
                b.0.cmp(id)
            })
            .ok()?;
        bounds.get(k).map(|b| (b.1, b.2))
    };
    let mut hits = 0;
    for (id, cs) in segments.iter() {
        if let Some((lo, hi)) = narrow.then(|| range_of(id)).flatten() {
            let in_range = || tombstones.keys().filter(move |t| (lo..=hi).contains(*t));
            let found = in_range().count();
            if found == 0 {
                continue;
            }
            let vol = &cs.volume;
            let n = vol.meta.row_count;
            let searched = found.saturating_mul(search_cost(n)).saturating_add(pass);
            if vol.meta.row_order.get().is_some() && searched < n {
                hits += in_range()
                    .filter_map(|&t| vol.locate(t))
                    .filter(|&i| cs.is_visible(i))
                    .count();
                continue;
            }
        }
        let ids = &cs.volume.meta.row_ids;
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::count_ids_walk(ids.len());
        let mut live = 0usize;
        for (i, row_id) in ids.iter().enumerate() {
            if !cs.is_visible(i) {
                continue;
            }
            if tombstones.contains_key(&row_id) {
                continue;
            }
            live += 1;
        }
        hits += visible_positions(cs).saturating_sub(live);
    }
    hits
}

/// Whether `count` is what a walk over every visible, untombstoned
/// position of the same captured segments gives
#[cfg(debug_assertions)]
pub(super) fn same_as_walk(
    count: usize,
    segments: &KeyMap<u64, ColdSegment>,
    tombstones: &KeyMap<i64, u64>,
) -> bool {
    let walked: usize = segments
        .values()
        .map(|cs| {
            let ids = &cs.volume.meta.row_ids;
            ids.iter()
                .enumerate()
                .filter(|&(i, id)| cs.is_visible(i) && !tombstones.contains_key(&id))
                .count()
        })
        .sum();
    walked == count
}

#[cfg(not(debug_assertions))]
pub(super) fn same_as_walk(_: usize, _: &KeyMap<u64, ColdSegment>, _: &KeyMap<i64, u64>) -> bool {
    true
}

/// Clears, in `bits` (made from `base` on the first clear), the rows of
/// `old` whose ids `new` holds again, within the range both span, and
/// records in `hidden` each (id, position) that was visible in `base`.
/// The smaller side is walked and the other located, except that an `old`
/// whose order is not decided is walked against a set of `new`'s ids
fn mask_shared_ids(
    old: &FrozenVolume,
    (old_lo, old_hi): (i64, i64),
    new: &FrozenVolume,
    base: &Option<Arc<Vec<u64>>>,
    bits: &mut Option<Vec<u64>>,
    hidden: &mut Vec<(i64, u32)>,
) {
    let Some((new_lo, new_hi)) = new.id_bounds() else {
        return;
    };
    if old_hi < new_lo || new_hi < old_lo {
        return;
    }
    let (lo, hi) = (old_lo.max(new_lo), old_hi.min(new_hi));
    let row_count = old.meta.row_count;
    let mut clear = |pos: usize, id: i64| {
        if base
            .as_ref()
            .is_none_or(|visible| visible[pos >> 6] & (1u64 << (pos & 63)) != 0)
        {
            hidden.push((id, pos as u32));
        }
        let bits = bits.get_or_insert_with(|| match base {
            Some(visible) => (**visible).clone(),
            None => {
                let mut all = vec![!0u64; row_count.div_ceil(64)];
                if !row_count.is_multiple_of(64) {
                    all[row_count / 64] = (1u64 << (row_count % 64)) - 1;
                }
                all
            }
        });
        bits[pos >> 6] &= !(1u64 << (pos & 63));
    };
    if row_count < new.meta.row_count {
        for (pos, id) in old.meta.row_ids.iter().enumerate() {
            if (lo..=hi).contains(&id) && new.locate(id).is_some() {
                clear(pos, id);
            }
        }
    } else if old.meta.row_order.get().is_none() {
        // Locating in a volume whose order is not decided yet would sort it
        // and keep the permutation, so its ids are walked against a set
        let shared: crate::common::KeySet<i64> = new
            .meta
            .row_ids
            .iter()
            .filter(|id| (lo..=hi).contains(id))
            .collect();
        if shared.is_empty() {
            return;
        }
        for (pos, id) in old.meta.row_ids.iter().enumerate() {
            if shared.contains(&id) {
                clear(pos, id);
            }
        }
    } else {
        for id in new.meta.row_ids.iter() {
            if (lo..=hi).contains(&id)
                && let Some(pos) = old.locate(id)
            {
                clear(pos, id);
            }
        }
    }
}

/// Sets back, in `bits`, the positions of `hidden` (sorted by id) whose ids
/// are in `dead_ids`: a new copy that got no authority masks none
pub(super) fn unmask_dead_ids(hidden: &[(i64, u32)], bits: &mut [u64], dead_ids: &[i64]) {
    for &id in dead_ids {
        if let Ok(at) = hidden.binary_search_by_key(&id, |&(id, _)| id) {
            let pos = hidden[at].1 as usize;
            bits[pos >> 6] |= 1u64 << (pos & 63);
        }
    }
}

/// The bitmap each segment of `order` (id and manifest id bounds, so an
/// older segment's ids are read only where a new volume's range meets
/// them) gets when `volumes`, newer than all of them, are registered,
/// with the bitmap it replaces
pub(super) fn visibility_changes(
    order: impl Iterator<Item = (u64, i64, i64)>,
    segments: &crate::common::KeyMap<u64, ColdSegment>,
    volumes: &[Arc<FrozenVolume>],
) -> Vec<VisibilityChange> {
    let mut changes = Vec::new();
    for (seg_id, lo, hi) in order {
        let Some(cs) = segments.get(&seg_id) else {
            continue;
        };
        let mut bits = None;
        let mut hidden = Vec::new();
        for volume in volumes {
            mask_shared_ids(
                &cs.volume,
                (lo, hi),
                volume,
                &cs.visible,
                &mut bits,
                &mut hidden,
            );
        }
        if let Some(bits) = bits {
            hidden.sort_unstable_by_key(|&(id, _)| id);
            changes.push((seg_id, cs.visible.clone(), Arc::new(bits), hidden));
        }
    }
    changes
}

impl SegmentManager {
    /// Recompute visibility bitmaps for all segments.
    /// Called after a batch of `load_volume_for_existing_segment` calls (recovery)
    /// so that the bitmaps reflect the final set of loaded volumes.
    pub fn recompute_visibility(&self) {
        let manifest = self.manifest.read();
        let seg_ids: Vec<u64> = manifest.segments.iter().map(|m| m.segment_id).collect();
        let bounds = segment_bounds(&manifest.segments);
        drop(manifest);
        let mut segments = self.segments.write();
        let mut new_map = (**segments).clone();
        compute_visibility_bitmaps(&seg_ids, &bounds, &mut new_map);
        *segments = Arc::new(new_map);
    }
}
