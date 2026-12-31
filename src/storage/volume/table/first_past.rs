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

//! The first of one key's rows past a time, hot or sealed.

use super::secondary::{is_refused, IndexFile, READS};
use super::*;

/// Positions a walk over a key's side file entry takes at once: it mostly
/// ends at the first
const WALK_WINDOW: usize = 64;

#[derive(Clone, Copy)]
struct KeySide<'a> {
    file: &'a Arc<IndexFile>,
    identity: u64,
    /// A range already probed before loading a cold volume
    range: Option<(u64, u64)>,
}

fn counted_probe(range: Option<(u64, u64)>) -> Option<(u64, u64)> {
    READS.count(&READS.probes, 1);
    if range.is_none() {
        READS.count(&READS.misses, 1);
    }
    range
}

/// The rows of one volume a read asks one by one
struct VolumeAsks<'a> {
    cs: &'a super::manifest::ColdSegment,
    volume: &'a Arc<FrozenVolume>,
    side: Option<KeySide<'a>>,
    /// The key's and the time's columns in the volume
    columns: (usize, usize),
    /// The positions the time leaves
    positions: std::ops::Range<usize>,
    /// Whether a later volume may hold an older row of the key: only that
    /// one can be left out by the row id of a version past the time. Looks
    /// at each volume up to that one, so a walk asks it once
    later: &'a dyn Fn() -> Result<bool>,
}

impl SegmentedTable {
    pub(super) fn first_row_past_impl(
        &self,
        asks: &KeyPast,
        needed: Option<&[bool]>,
        deadline: Deadline,
    ) -> Result<Option<(i64, Row)>> {
        if let Some(found) = self.unsealed(|hot| hot.first_row_past(asks, needed, deadline)) {
            return found;
        }
        self.settled_across_seals(|| {
            let cut = self.read_cut();
            let mut found = self.hot.first_row_past(asks, needed, deadline)?;
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::storage::failpoints::volume::hot_rows_taken();
            self.check_cold()?;
            let view = self.born_snapshot(&cut);
            self.check_cold()?;

            let schema = self.hot.schema();
            let name = |column: usize| schema.columns[column].name.as_str();
            let (key, past) = (Value::Integer(asks.key.1), Value::Timestamp(asks.past.1));
            // The times first: a Bloom filter may have to be read for the key
            let comparisons = [
                (name(asks.began), crate::core::Operator::Lte, &past),
                (name(asks.past.0), crate::core::Operator::Gt, &past),
                (name(asks.key.0), crate::core::Operator::Eq, &key),
            ];
            let blooms = Self::precompute_bloom_hashes(&comparisons);
            let def = self.order_side_def(asks.key.0);

            // Once a volume starts above the search ceiling, so do the rest.
            let mut volumes: smallvec::SmallVec<[_; 16]> = (view.volumes())
                .filter_map(|(seg_id, cs)| Some((cs.volume.id_bounds()?.0, seg_id, cs)))
                .collect();
            volumes.sort_unstable_by_key(|(smallest, seg_id, _)| (*smallest, *seg_id));
            let mut older = found.as_ref().map(|(id, _)| *id);
            let may_hold = |cs: &super::manifest::ColdSegment| {
                let zone = |column| Some(&cs.volume.meta.zone_maps[cs.physical_column(column)?]);
                zone(asks.began).is_none_or(|began| began.may_contain_lte(&past, false))
                    && zone(asks.past.0).is_none_or(|ended| ended.may_contain_gte(&past, false))
                    && zone(asks.key.0).is_none_or(|keys| keys.may_contain_eq(&key, false))
            };
            for (at, &(smallest, seg_id, cs)) in volumes.iter().enumerate() {
                if older.is_some_and(|id| id < smallest) {
                    break;
                }
                deadline.check()?;
                let prune =
                    |volume| Self::prune_volume(volume, &cs.mapping, &comparisons, &blooms, false);
                let (skip, mut start, mut end) = prune(&cs.volume)?;
                if skip {
                    continue;
                }
                let mut side = def.as_ref().and_then(|def| {
                    let Some(file) = cs.side_for(def, Capability::Equality) else {
                        READS.count(&READS.ineligible, 1);
                        return None;
                    };
                    Some(KeySide {
                        file,
                        identity: def.identity,
                        range: None,
                    })
                });
                let loaded;
                let volume = if cs.volume.is_cold() {
                    if let Some(entry) = &mut side {
                        // A temporary reader gives up its reservation before the volume load.
                        let range = entry.file.equal(entry.identity, asks.key.1).or_else(|err| {
                            if !is_refused(&err) {
                                return Err(err);
                            }
                            entry
                                .file
                                .reader(entry.identity, WALK_WINDOW)?
                                .equal(asks.key.1)
                        });
                        match range {
                            Ok(range) => {
                                let Some(range) = counted_probe(range) else {
                                    continue;
                                };
                                entry.range = Some(range);
                            }
                            Err(error) if is_refused(&error) => {
                                READS.count(&READS.refused, 1);
                                side = None;
                            }
                            Err(error) => return Err(side_error(error)),
                        }
                    }
                    let Some(volume) = self.load_volume_of_view(&view, seg_id)? else {
                        return Err(crate::core::Error::internal(
                            "a sealed volume left its view",
                        ));
                    };
                    if side.is_some() {
                        READS.count(&READS.reloads, 1);
                    }
                    loaded = volume;
                    // Its sorted columns can be searched now
                    let (skip, first, last) = prune(&loaded)?;
                    if skip {
                        continue;
                    }
                    (start, end) = (first, last);
                    &loaded
                } else {
                    cs.volume.mark_accessed();
                    &cs.volume
                };
                let (Some(key_at), Some(past_at)) = (
                    cs.physical_column(asks.key.0),
                    cs.physical_column(asks.past.0),
                ) else {
                    return Err(crate::core::Error::internal(
                        "a sealed volume without the key or the time of its rows",
                    ));
                };
                let ceiling = older;
                let later = || {
                    for &(smallest, _, cs) in &volumes[at + 1..] {
                        if ceiling.is_some_and(|id| id < smallest) {
                            break;
                        }
                        deadline.charge(DeadlineSite::StorageRead, 1)?;
                        #[cfg(any(test, feature = "test-failpoints"))]
                        crate::storage::failpoints::volume::later_volume_asked();
                        if may_hold(cs) {
                            return Ok(true);
                        }
                    }
                    Ok(false)
                };
                let asked = VolumeAsks {
                    cs,
                    volume,
                    side,
                    columns: (key_at, past_at),
                    positions: start..end,
                    later: &later,
                };
                let shows = |id| self.shows_sealed(id, &view, &cut, deadline);
                if let Some((id, at)) =
                    Self::first_in_volume(&asked, asks, &mut older, &shows, deadline)?
                {
                    let mut reader = super::writer::RowReader::new(Arc::clone(volume));
                    let row = reader.row_needed(at, Some(id), &cs.mapping, needed)?;
                    found = Some((id, row));
                    older = Some(id);
                }
            }
            Ok(found)
        })
    }

    /// Whether this handle's reads at `cut` see the sealed copy of `id`
    fn shows_sealed(
        &self,
        id: i64,
        view: &super::manifest::ColdSnapshot,
        cut: &CommitCut,
        deadline: Deadline,
    ) -> Result<bool> {
        Ok(!self.is_row_tombstoned(&view.ts, id, cut)
            && !self.segment_mgr.is_pending_tombstone(self.pending(), id)
            && !self.hot.has_visible_row(id, deadline)?)
    }

    /// The row of smallest id, and its position, among the volume's rows
    /// `asks` names that `shows` keeps, below a ceiling a future row may lower.
    fn first_in_volume(
        asked: &VolumeAsks<'_>,
        asks: &KeyPast,
        older: &mut Option<i64>,
        shows: &dyn Fn(i64) -> Result<bool>,
        deadline: Deadline,
    ) -> Result<Option<(i64, usize)>> {
        let VolumeAsks {
            cs,
            volume,
            side,
            columns: (key_at, past_at),
            ref positions,
            later,
        } = *asked;
        let (start, end) = (positions.start, positions.end);
        let ids = volume.row_ids()?;
        // The first row met is then the one of smallest id
        let in_order = ids.ascends() && volume.is_sorted(past_at);
        let ceiling = *older;
        let mut lower_ceiling = |at| {
            let id = ids.at(at);
            *older = Some(ceiling.map_or(id, |ceiling| ceiling.min(id)));
        };
        let mut first: Option<(i64, usize)> = None;
        // Whether the walk goes on past the row at `at`, one of the key
        let ask = |first: &mut Option<(i64, usize)>, at: usize| -> Result<bool> {
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::storage::failpoints::volume::key_version_asked();
            let id = ids.at(at);
            let below = first.map(|(id, _)| id).or(ceiling);
            if below.is_some_and(|below| below <= id) {
                return Ok(!in_order);
            }
            let past = match volume.cell(past_at, at)? {
                Value::Timestamp(time) => time > asks.past.1,
                _ => false,
            };
            if !past || !cs.is_visible(at) || !shows(id)? {
                return Ok(true);
            }
            *first = Some((id, at));
            Ok(!in_order)
        };

        if let Some(side) = side {
            match side.file.reader(side.identity, WALK_WINDOW) {
                Ok(mut reader) => {
                    let range = match side.range {
                        Some(range) => range,
                        None => {
                            let Some(range) =
                                counted_probe(reader.equal(asks.key.1).map_err(side_error)?)
                            else {
                                return Ok(None);
                            };
                            range
                        }
                    };
                    let from = reader
                        .first_at_least(range, start as u32)
                        .map_err(side_error)?;
                    let to = if end < volume.meta.row_count {
                        reader
                            .first_at_least((from, range.1), end as u32)
                            .map_err(side_error)?
                    } else {
                        range.1
                    };
                    reader.walk((from, to));
                    'walk: while let Some(window) = reader.next_window().map_err(side_error)? {
                        READS.count(&READS.windows, 1);
                        READS.count(&READS.candidates, window.len() as u64);
                        for &at in window {
                            deadline.charge(DeadlineSite::StorageRead, 1)?;
                            if !ask(&mut first, at as usize)? {
                                break 'walk;
                            }
                        }
                    }
                    if first.is_some() {
                        READS.count(&READS.rows, 1);
                    } else if to < range.1 && later()? {
                        // The first position beyond `end` is a future version, not an answer.
                        reader.walk((to, to + 1));
                        if let Some(&at) = reader
                            .next_window()
                            .map_err(side_error)?
                            .and_then(|w| w.first())
                        {
                            READS.count(&READS.windows, 1);
                            lower_ceiling(at as usize);
                        }
                    }
                    return Ok(first);
                }
                Err(error) if is_refused(&error) => READS.count(&READS.refused, 1),
                Err(error) => return Err(side_error(error)),
            }
        }
        let mut reads_on = false;
        volume.for_each_group_from(key_at, start, |base, column| {
            let column::ColumnData::Int64 { values, nulls } = column else {
                return Err(crate::core::Error::internal("a key column of another type"));
            };
            let from = start.saturating_sub(base);
            let until = end.saturating_sub(base).min(values.len());
            for beat in (from..until).step_by(CHARGE_BEAT) {
                let last = (beat + CHARGE_BEAT).min(until);
                deadline.charge(DeadlineSite::StorageRead, last - beat)?;
                for at in beat..last {
                    if values[at] == asks.key.1 && !nulls[at] && !ask(&mut first, base + at)? {
                        return Ok(false);
                    }
                }
            }
            if base + until < end {
                return Ok(true);
            }
            let ends = first.is_some() || end >= volume.meta.row_count;
            if ends || !(reads_on || later()?) {
                return Ok(false);
            }
            reads_on = true;
            // In the suffix only the key is read; a match can bound later volumes.
            for beat in (until..values.len()).step_by(CHARGE_BEAT) {
                let last = (beat + CHARGE_BEAT).min(values.len());
                deadline.charge(DeadlineSite::StorageRead, last - beat)?;
                for at in beat..last {
                    if values[at] == asks.key.1 && !nulls[at] {
                        lower_ceiling(base + at);
                        return Ok(false);
                    }
                }
            }
            Ok(true)
        })?;
        Ok(first)
    }
}
