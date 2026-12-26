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
/// The side file probes one estimate takes over all its counts before it
/// leaves the rest to the statistics
pub(crate) const SEALED_PROBES: usize = 256;

/// A table's volumes as an estimate counts them, captured once for all its
/// counts, with the rows they hold that no statement sees: the deleted ones
/// and the copies a seal left without authority
pub(crate) struct SealedView {
    cold: super::manifest::ColdSnapshot,
    hidden: u64,
    volumes: Arc<SegmentManager>,
    /// The settled seal generation taken before the capture
    generation: u64,
}

/// The view `sealed_equal_count` counts `volumes` in; None while one of
/// them hides rows behind another's, which a side file cannot tell apart,
/// or while the seal fence cannot be read without waiting
pub(crate) fn sealed_view(volumes: Arc<SegmentManager>) -> Option<SealedView> {
    let generation = volumes.try_settled_seal_generation()?;
    let cold = volumes.cold_snapshot();
    #[cfg(feature = "test-failpoints")]
    crate::storage::failpoints::volume::estimate_cold_view_taken();
    // Tombstones and dead copies as the snapshot captured them with its volumes
    let mut hidden = cold.ts.len() as u64;
    for (_, cs) in cold.volumes() {
        if cs.visible.is_some() {
            return None;
        }
        hidden += cs.dead.as_ref().map_or(0, |dead| dead.len() as u64);
    }
    Some(SealedView {
        cold,
        hidden,
        volumes,
        generation,
    })
}

/// How many sealed rows of `view`, of a table of `schema` and the side
/// index definitions `side_defs`, have `column` equal to `value`, as each
/// volume's side file counts them by its key pages, read through the page
/// cache with no lock held, or estimates them by its directory where the
/// cache refuses a page. None when a volume holds no side file entry that
/// counts them, when the rows the view hides could be half the count, or
/// when `probes` runs out
pub(crate) fn sealed_equal_count(
    (schema, side_defs): (&Schema, &[SideIndexDef]),
    view: &SealedView,
    column: &str,
    value: &Value,
    probes: &std::cell::Cell<usize>,
) -> Option<u64> {
    let defs = |each: &mut dyn FnMut(SideIndexDef)| side_defs.iter().cloned().for_each(each);
    let comparison = [(column, crate::core::Operator::Eq, value)];
    let asks = SegmentedTable::side_asks_of(schema, &defs, &comparison);
    let ask = asks.first()?;
    let keys = ask.keys.range();
    let identity = ask.def.identity;
    let mut total = 0u64;
    for (_, cs) in view.cold.volumes() {
        probes.set(probes.get().checked_sub(1)?);
        let side = cs.side_for(&ask.def, keys.capability())?;
        if SegmentedTable::range_misses_nan(cs, &ask.def, &keys) {
            return None;
        }
        let exact = match keys {
            KeyRange::I64(low, high) if low == high => side.equal(identity, low),
            KeyRange::I64(..) => return None,
            KeyRange::Bytes { lower, upper, .. } => {
                side.range_bytes(identity, lower, upper).map(Some)
            }
        };
        let estimate = || match keys {
            KeyRange::I64(low, high) => side.candidate_estimate(identity, low, high),
            KeyRange::Bytes { lower, upper, .. } => {
                side.byte_candidate_estimate(identity, lower, upper)
            }
        };
        total += match exact {
            Ok(found) => found.map_or(0, |(start, end)| end.saturating_sub(start)),
            Err(_) => estimate().ok()?.unwrap_or(0),
        };
    }
    // A seal since the capture may have moved rows the hot count read before
    if view.volumes.seal_generation() != view.generation {
        return None;
    }
    // The live matches lie between the count and the count less the hidden
    (total == 0 || view.hidden.saturating_mul(2) < total).then_some(total)
}
