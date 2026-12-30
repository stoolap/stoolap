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

use std::sync::atomic::Ordering;
use std::sync::Arc;

use crate::common::deadline::{Deadline, DeadlineSite, CHARGE_BEAT};
use crate::common::CompactArc;
use crate::core::{Row, RowVec, Schema, Value};
use crate::storage::expression::CompiledFilter;
use crate::storage::mvcc::commit_log::ReadPoint;
use crate::storage::mvcc::registry::{CommitCut, StatementView};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::{
    read_for_delete, unpack_arena_idx, ParkedPublication, RowVersion, VersionChainEntry,
    VersionStore,
};

/// Whether `row` passes `filter`, asked through `compiled` (whole when
/// `fully`) when it cannot fail and by `evaluate` when it can, whose error
/// is the statement's; a filter compiled whole has no error to raise
#[inline]
fn compiled_passes(
    filter: &dyn crate::storage::expression::Expression,
    fallible: bool,
    compiled: &CompiledFilter,
    fully: bool,
    row: &Row,
) -> crate::core::Result<bool> {
    if fully {
        Ok(compiled.matches_arc_slice(row.as_slice()))
    } else if fallible {
        filter.evaluate(row)
    } else {
        Ok(compiled.matches(row))
    }
}

/// The filter `compiled_passes` is given for one that cannot fail, which
/// it never evaluates
static UNASKED: crate::storage::expression::ConstBoolExpr =
    crate::storage::expression::ConstBoolExpr::new(true);

/// A scan's filter: compiled once for the schema of the rows the scan took
/// when it cannot fail, kept to evaluate when it can
pub(crate) struct ScanFilter {
    fallible: Option<Box<dyn crate::storage::expression::Expression>>,
    compiled: CompiledFilter,
    fully: bool,
}

impl ScanFilter {
    pub(crate) fn new(
        schema: &Schema,
        filter: &dyn crate::storage::expression::Expression,
    ) -> Self {
        if filter.can_fail() {
            return Self {
                fallible: Some(filter.clone_box()),
                compiled: CompiledFilter::True,
                fully: false,
            };
        }
        let compiled = CompiledFilter::compile(filter, schema);
        Self {
            fallible: None,
            fully: compiled.is_fully_compiled(),
            compiled,
        }
    }

    /// Whether `row` passes, as `compiled_passes` asks it
    #[inline]
    pub(crate) fn passes(&self, row: &Row) -> crate::core::Result<bool> {
        match &self.fallible {
            Some(filter) => compiled_passes(&**filter, true, &self.compiled, false, row),
            None => compiled_passes(&UNASKED, false, &self.compiled, self.fully, row),
        }
    }
}

/// The stamp of a version published before its transaction took a commit
/// sequence: a reader asks the registry for that commit
pub const UNSTAMPED: i64 = i64::MAX;

/// What became of a transaction, for a version carrying [`UNSTAMPED`]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommitOf {
    Committed(i64),
    /// Active, committing, or rolled back: its versions are not committed
    NotCommitted,
    /// No longer recorded
    Unknown,
}

/// Where a writer stands, from one read of its status
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriterState {
    /// Active or committing: its versions may still commit or go
    Open,
    /// Rolled back: its versions stand for nothing
    RolledBack,
    /// Committed, or no longer recorded
    Ended,
}

/// Visibility checker trait - will be implemented by TransactionRegistry
///
/// This allows VersionStore to check visibility without circular dependencies
pub trait VisibilityChecker: Send + Sync {
    /// Check if a version created by `version_txn_id` is visible to `viewing_txn_id`
    fn is_visible(&self, version_txn_id: i64, viewing_txn_id: i64) -> bool;

    /// [`Self::is_visible`] for a statement of `viewing_txn_id` held to `view`
    fn is_visible_at(
        &self,
        version_txn_id: i64,
        viewing_txn_id: i64,
        _view: &StatementView,
    ) -> bool {
        self.is_visible(version_txn_id, viewing_txn_id)
    }

    /// Get the current global sequence number
    fn get_current_sequence(&self) -> i64;

    /// Check if a transaction was committed before a given commit sequence cutoff.
    ///
    /// Returns true if the transaction is committed AND its commit sequence
    /// is less than the cutoff. Used for consistent snapshot iteration to ensure
    /// only transactions committed before the snapshot point are included.
    ///
    /// Default implementation returns true for all committed transactions.
    fn is_committed_before(&self, _txn_id: i64, _cutoff_commit_seq: i64) -> bool {
        true // Default: no cutoff filtering
    }

    /// Check if a transaction uses snapshot isolation.
    ///
    /// Under snapshot isolation, the arena-only fast path is unsafe because
    /// HEAD versions committed after the viewer's snapshot are not visible,
    /// and the correct behavior requires walking version chains to find older
    /// visible versions.
    fn needs_snapshot_isolation(&self, _txn_id: i64) -> bool {
        false // Default: ReadCommitted (arena fast path is safe)
    }

    /// The engine's DDL guard; None when no engine reads through this
    fn ddl_guard(&self) -> Option<&parking_lot::ReentrantMutex<()>> {
        None
    }

    /// The sequence maintenance may act below: a commit with a lower
    /// sequence is complete and seen by every snapshot and live view
    fn maintenance_limit(&self) -> i64 {
        i64::MAX
    }

    /// [`Self::maintenance_limit`] for history behind a completed head,
    /// None without a lock when no snapshot or view can read that history
    fn history_limit(&self) -> Option<i64> {
        None
    }

    /// Asked before versions of `txn_id` reach the shared store: true lets
    /// them in, false refuses a transaction that already ended
    fn admit_publication(&self, _txn_id: i64) -> bool {
        true
    }

    /// The commit sequence of `txn_id` while it commits, the stamp its
    /// published versions carry; 0 when it is not committing
    fn committing_sequence(&self, _txn_id: i64) -> i64 {
        0
    }

    /// The commit of `txn_id`, for a version published before it took a
    /// sequence and so carrying [`UNSTAMPED`]
    fn commit_of(&self, _txn_id: i64) -> CommitOf {
        CommitOf::Unknown
    }

    /// Where `txn_id` stands, from one read of its status
    fn writer_state(&self, _txn_id: i64) -> WriterState {
        WriterState::Ended
    }

    /// The transaction whose commit took `commit_seq` and is not yet
    /// visible, if one is
    fn committing_at(&self, _commit_seq: i64) -> Option<i64> {
        None
    }

    /// A place among the publications `txn_id` makes outside its commit,
    /// taken as one begins while the transaction is open; None otherwise
    fn reserve_publication(&self, _txn_id: i64) -> Option<usize> {
        None
    }

    /// [`Self::reserve_publication`] for a publication to `store`, which
    /// the place remembers
    fn reserve_publication_in(&self, txn_id: i64, store: &VersionStore) -> Option<usize> {
        let _ = store;
        self.reserve_publication(txn_id)
    }

    /// Keeps `parked` until `txn_id` ends, in `place` when it took one or
    /// after the others while the transaction is open; gives it back when
    /// it has to be settled now
    fn park_publication(
        &self,
        _txn_id: i64,
        _place: Option<usize>,
        parked: Box<ParkedPublication>,
    ) -> Result<(), Box<ParkedPublication>> {
        Err(parked)
    }

    /// Whether `txn_id` parked a publication that changed `store`, or
    /// holds a place not yet filled
    fn published_early(&self, _txn_id: i64, _store: &VersionStore) -> bool {
        false
    }

    /// Whether any transaction parked a publication that changed `store`,
    /// or holds a place not yet filled
    fn published_early_by_any(&self, _store: &VersionStore) -> bool {
        false
    }

    /// The point a retention pass takes for `time` (nanoseconds): a version
    /// it sees is older than the retention. None: no history is kept for
    /// AS OF, so every version is older
    fn retention_point(&self, _time: i64) -> Option<ReadPoint> {
        None
    }

    /// The time (nanoseconds) of the oldest point that has completed
    /// through `seq`, for an error naming it
    fn oldest_time_through(&self, _seq: i64) -> Option<i64> {
        None
    }

    /// The commits complete now
    fn commit_cut(&self) -> CommitCut {
        CommitCut::every()
    }
}

/// The deadline a timed chain walk charges, and the older versions it has
/// passed since its last charge
type Meter<'u> = (Deadline, &'u mut usize);

/// Whether any version of `chain` is visible to `txn_id` through `checker`.
/// `TIMED` charges `meter` each version it passes
#[inline(always)]
fn chain_seen<C: VisibilityChecker + ?Sized, const TIMED: bool>(
    checker: &ReaderChecker<'_, '_, C>,
    txn_id: i64,
    chain: &VersionChainEntry,
    (deadline, unpaid): Meter<'_>,
) -> crate::core::Result<bool> {
    let mut current = Some(chain);
    while let Some(node) = current {
        if TIMED {
            deadline.charge_one(DeadlineSite::StorageRead, unpaid)?;
        }
        if checker.is_visible(node.version.txn_id, txn_id) {
            return Ok(true);
        }
        current = node.prev.as_deref();
    }
    Ok(false)
}

/// The row of `chain` that `txn_id` sees through `checker`, unless a
/// deletion it sees hides it. `last` is the last head transaction asked
/// and its answer, so a run of heads from one transaction asks once.
/// `TIMED` charges `meter` each older version it passes
#[inline(always)]
fn seen_row<'v, C: VisibilityChecker + ?Sized, const TIMED: bool>(
    chain: &'v VersionChainEntry,
    checker: &ReaderChecker<'_, '_, C>,
    txn_id: i64,
    last: &mut (i64, bool),
    (deadline, unpaid): Meter<'_>,
) -> crate::core::Result<Option<&'v Row>> {
    let head_txn_id = chain.version.txn_id;
    if head_txn_id != last.0 {
        *last = (head_txn_id, checker.is_visible(head_txn_id, txn_id));
    }
    let mut seen = last.1.then_some(chain);
    if seen.is_none() {
        let mut current = chain.prev.as_deref();
        while let Some(e) = current {
            if TIMED {
                deadline.charge_one(DeadlineSite::StorageRead, unpaid)?;
            }
            if checker.is_visible(e.version.txn_id, txn_id) {
                seen = Some(e);
                break;
            }
            current = e.prev.as_deref();
        }
    }
    let Some(e) = seen else {
        return Ok(None);
    };
    let deleted_at = e.version.deleted_at_txn_id;
    if deleted_at != 0 && checker.is_visible(deleted_at, txn_id) {
        return Ok(None);
    }
    Ok(Some(&e.version.data))
}

/// Passes `each` the row `seen_row` gives of every chain of `chunks`
#[inline(always)]
fn visit_visible<'v, C: VisibilityChecker + ?Sized>(
    chunks: impl Iterator<Item = (&'v [i64], &'v [VersionChainEntry])>,
    checker: &ReaderChecker<'_, '_, C>,
    txn_id: i64,
    mut each: impl FnMut(i64, &'v Row) -> crate::core::Result<()>,
) -> crate::core::Result<()> {
    let mut last = (0i64, false);
    let mut unpaid = 0usize;
    for (ids, chains) in chunks {
        for (&row_id, chain) in ids.iter().zip(chains) {
            let meter = (Deadline::NONE, &mut unpaid);
            if let Some(row) = seen_row::<C, false>(chain, checker, txn_id, &mut last, meter)? {
                each(row_id, row)?;
            }
        }
    }
    Ok(())
}

/// [`visit_visible`] charging `deadline` each leaf and each run of older
/// versions it passes, compiled apart so the untimed loop holds no charge,
/// which costs a row loop its registers
#[inline(never)]
fn visit_timed<'v, C: VisibilityChecker + ?Sized>(
    chunks: impl Iterator<Item = (&'v [i64], &'v [VersionChainEntry])>,
    checker: &ReaderChecker<'_, '_, C>,
    txn_id: i64,
    deadline: Deadline,
    mut each: impl FnMut(i64, &'v Row) -> crate::core::Result<()>,
) -> crate::core::Result<()> {
    let mut last = (0i64, false);
    let mut unpaid = 0usize;
    for (ids, chains) in chunks {
        deadline.charge(DeadlineSite::StorageRead, ids.len())?;
        let meter = (deadline, &mut unpaid);
        visit_leaf::<C, true>(ids, chains, checker, txn_id, &mut last, meter, &mut each)?;
    }
    Ok(())
}

/// Adds to `result` the rows of `chains` the reader sees that `matches_row`
/// keeps, past the first `offset` of them, which `skipped` counts: true
/// once `result` holds `limit`. `TIMED` charges `meter` each older version
/// it passes
#[inline(always)]
fn limited_matches_into<'v, C: VisibilityChecker + ?Sized, const TIMED: bool>(
    chains: impl Iterator<Item = (&'v i64, &'v VersionChainEntry)>,
    checker: &ReaderChecker<'_, '_, C>,
    txn_id: i64,
    matches_row: &impl Fn(&Row) -> crate::core::Result<bool>,
    (limit, offset, skipped): (usize, usize, &mut usize),
    (result, (deadline, unpaid)): (&mut RowVec, Meter<'_>),
) -> crate::core::Result<bool> {
    for (&row_id, chain) in chains {
        let mut current: Option<&VersionChainEntry> = Some(chain);

        while let Some(e) = current {
            let version_txn_id = e.version.txn_id;
            let deleted_at_txn_id = e.version.deleted_at_txn_id;

            if checker.is_visible(version_txn_id, txn_id) {
                if deleted_at_txn_id != 0 && checker.is_visible(deleted_at_txn_id, txn_id) {
                    break; // Row is deleted
                }

                if matches_row(&e.version.data)? {
                    if *skipped < offset {
                        *skipped += 1;
                    } else {
                        result.push((row_id, e.version.data.clone()));
                        if result.len() >= limit {
                            return Ok(true); // Early termination!
                        }
                    }
                }
                break;
            }
            if TIMED {
                deadline.charge_one(DeadlineSite::StorageRead, unpaid)?;
            }
            current = e.prev.as_ref().map(|b| b.as_ref());
        }
    }
    Ok(false)
}

/// Adds to `result` the rows of `chains` the reader sees, past the first
/// `offset` of them, which `skipped` counts: true once `result` holds
/// `limit`. `TIMED` charges `meter` each older version it passes
#[inline(always)]
fn limited_rows_into<'v, C: VisibilityChecker + ?Sized, const TIMED: bool>(
    chains: impl Iterator<Item = (&'v i64, &'v VersionChainEntry)>,
    checker: &ReaderChecker<'_, '_, C>,
    txn_id: i64,
    (limit, offset, skipped): (usize, usize, &mut usize),
    (result, (deadline, unpaid)): (&mut RowVec, Meter<'_>),
) -> crate::core::Result<bool> {
    for (&row_id, chain) in chains {
        // FAST PATH: Check HEAD version first - O(1) for common case
        let head_txn_id = chain.version.txn_id;
        let head_deleted_at = chain.version.deleted_at_txn_id;

        // Track the actual visible entry, not just a boolean
        let visible_entry: Option<&VersionChainEntry> = if checker.is_visible(head_txn_id, txn_id) {
            // HEAD is visible - check if deleted
            if head_deleted_at == 0 || !checker.is_visible(head_deleted_at, txn_id) {
                Some(chain)
            } else {
                None
            }
        } else {
            // SLOW PATH: HEAD not visible - traverse chain for older versions
            let mut found_entry: Option<&VersionChainEntry> = None;
            let mut current: Option<&VersionChainEntry> = chain.prev.as_ref().map(|b| b.as_ref());
            while let Some(e) = current {
                if TIMED {
                    deadline.charge_one(DeadlineSite::StorageRead, unpaid)?;
                }
                let version_txn_id = e.version.txn_id;
                let deleted_at_txn_id = e.version.deleted_at_txn_id;

                if checker.is_visible(version_txn_id, txn_id) {
                    if deleted_at_txn_id == 0 || !checker.is_visible(deleted_at_txn_id, txn_id) {
                        found_entry = Some(e);
                    }
                    break;
                }
                current = e.prev.as_ref().map(|b| b.as_ref());
            }
            found_entry
        };

        if let Some(entry) = visible_entry {
            if *skipped < offset {
                *skipped += 1;
            } else {
                result.push((row_id, entry.version.data.clone()));
                if result.len() >= limit {
                    return Ok(true); // Early termination!
                }
            }
        }
    }
    Ok(false)
}

/// Adds to `result` the ids of `chains` the reader sees that `exclude`
/// leaves in: true once `result` holds `limit`. `TIMED` charges `meter`
/// each older version it passes
#[inline(always)]
fn ids_excluding_into<'v, C: VisibilityChecker + ?Sized, const TIMED: bool>(
    chains: impl Iterator<Item = (&'v i64, &'v VersionChainEntry)>,
    checker: &ReaderChecker<'_, '_, C>,
    txn_id: i64,
    (exclude, limit): (&crate::common::I64Set, usize),
    (result, (deadline, unpaid)): (&mut Vec<i64>, Meter<'_>),
) -> crate::core::Result<bool> {
    for (&row_id, chain) in chains {
        if exclude.contains(row_id) {
            continue;
        }
        // The newest version this transaction sees decides whether
        // the row exists for it
        let mut current: Option<&VersionChainEntry> = Some(chain);
        let mut exists = false;
        while let Some(e) = current {
            if checker.is_visible(e.version.txn_id, txn_id) {
                let deleted_at = e.version.deleted_at_txn_id;
                exists = deleted_at == 0 || !checker.is_visible(deleted_at, txn_id);
                break;
            }
            if TIMED {
                deadline.charge_one(DeadlineSite::StorageRead, unpaid)?;
            }
            current = e.prev.as_ref().map(|b| b.as_ref());
        }
        if exists {
            result.push(row_id);
            if result.len() >= limit {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// The store [`VersionStore::for_each_visible`] reads under its locks: the
/// chains, the arena's row metadata and its rows
type HeldStore<'s> = (
    &'s crate::common::CowBTree<VersionChainEntry>,
    &'s [crate::storage::mvcc::arena::ArenaRowMeta],
    &'s [CompactArc<[Value]>],
);

/// Passes `callback` the row the reader sees of each of `row_ids` that has
/// one: false once `callback` stops. `TIMED` charges `meter` each older
/// version it passes
#[inline(always)]
fn each_visible_of<C: VisibilityChecker + ?Sized, const TIMED: bool>(
    row_ids: &[i64],
    store: HeldStore<'_>,
    checker: &ReaderChecker<'_, '_, C>,
    txn_id: i64,
    (callback, (deadline, unpaid)): (&mut impl FnMut(i64, Row) -> bool, Meter<'_>),
) -> crate::core::Result<bool> {
    for &row_id in row_ids {
        if let Some((_, row)) =
            visible_batch_row::<_, TIMED>(row_id, store, checker, txn_id, (deadline, unpaid))?
            && !callback(row_id, row)
        {
            return Ok(false);
        }
    }
    Ok(true)
}

#[inline(always)]
fn visible_batch_row<C: VisibilityChecker + ?Sized, const TIMED: bool>(
    row_id: i64,
    (versions, arena_meta, arena_data): HeldStore<'_>,
    checker: &ReaderChecker<'_, '_, C>,
    txn_id: i64,
    (deadline, unpaid): Meter<'_>,
) -> crate::core::Result<Option<(i64, Row)>> {
    if row_id > 0 {
        let idx = (row_id - 1) as usize;
        if let Some(meta) = arena_meta.get(idx)
            && meta.row_id == row_id
            && checker.is_visible(meta.txn_id, txn_id)
        {
            if meta.deleted_at_txn_id == 0 || !checker.is_visible(meta.deleted_at_txn_id, txn_id) {
                let row = Row::from_arc(CompactArc::clone(&arena_data[idx]));
                return Ok(Some((meta.txn_id, row)));
            }
            return Ok(None);
        }
    }

    let mut current = versions.get(row_id);
    while let Some(entry) = current {
        let version = &entry.version;
        if checker.is_visible(version.txn_id, txn_id) {
            if version.deleted_at_txn_id != 0
                && checker.is_visible(version.deleted_at_txn_id, txn_id)
            {
                return Ok(None);
            }
            let row = unpack_arena_idx(entry.arena_idx)
                .and_then(|idx| arena_data.get(idx))
                .map(|arc| Row::from_arc(CompactArc::clone(arc)))
                .unwrap_or_else(|| version.data.clone());
            return Ok(Some((version.txn_id, row)));
        }
        current = entry.prev.as_deref();
        if TIMED && current.is_some() {
            deadline.charge_one(DeadlineSite::StorageRead, unpaid)?;
        }
    }
    Ok(None)
}

/// Passes `callback` the row the reader sees of each of `chains` that
/// `matches_row` keeps and `hidden` does not name, asked before a filter
/// that is `fallible` and after one that is not: false once `callback`
/// stops. `TIMED` charges `meter` each older version it passes
#[inline(always)]
fn filtered_each_of<'v, C: VisibilityChecker + ?Sized, const TIMED: bool>(
    chains: impl Iterator<Item = (&'v i64, &'v VersionChainEntry)>,
    checker: &ReaderChecker<'_, '_, C>,
    txn_id: i64,
    (matches_row, fallible, hidden): (
        &impl Fn(&Row) -> crate::core::Result<bool>,
        bool,
        &impl Fn(i64) -> bool,
    ),
    (callback, (deadline, unpaid)): (&mut impl FnMut(i64, Row) -> bool, Meter<'_>),
) -> crate::core::Result<bool> {
    for (&row_id, chain) in chains {
        // Before a filter that can fail, after one that cannot
        if fallible && hidden(row_id) {
            continue;
        }
        let mut current: Option<&VersionChainEntry> = Some(chain);

        while let Some(e) = current {
            let version_txn_id = e.version.txn_id;
            let deleted_at_txn_id = e.version.deleted_at_txn_id;

            if checker.is_visible(version_txn_id, txn_id) {
                if deleted_at_txn_id != 0 && checker.is_visible(deleted_at_txn_id, txn_id) {
                    break;
                }

                if matches_row(&e.version.data)?
                    && (fallible || !hidden(row_id))
                    && !callback(row_id, e.version.data.clone())
                {
                    return Ok(false);
                }
                break;
            }
            if TIMED {
                deadline.charge_one(DeadlineSite::StorageRead, unpaid)?;
            }
            current = e.prev.as_deref();
        }
    }
    Ok(true)
}

/// The rows `seen_row` gives of one leaf's chains, passed to `each`;
/// `TIMED` charges `meter` each older version passed
#[inline(always)]
fn visit_leaf<'v, C: VisibilityChecker + ?Sized, const TIMED: bool>(
    ids: &'v [i64],
    chains: &'v [VersionChainEntry],
    checker: &ReaderChecker<'_, '_, C>,
    txn_id: i64,
    last: &mut (i64, bool),
    (deadline, unpaid): Meter<'_>,
    each: &mut impl FnMut(i64, &'v Row) -> crate::core::Result<()>,
) -> crate::core::Result<()> {
    for (&row_id, chain) in ids.iter().zip(chains) {
        let meter = (deadline, &mut *unpaid);
        if let Some(row) = seen_row::<C, TIMED>(chain, checker, txn_id, last, meter)? {
            each(row_id, row)?;
        }
    }
    Ok(())
}

/// The store's rows as they were when a scan took them, whatever commits,
/// seals or truncates after, read a leaf at a time
pub(crate) struct HotRows {
    store: Arc<VersionStore>,
    leaves: crate::common::LeafCursor<VersionChainEntry>,
    last: (i64, bool),
    held: usize,
}

impl HotRows {
    /// The rows taken, seen or not: an upper bound of the rows read
    pub(crate) fn held(&self) -> usize {
        self.held
    }

    /// Adds to `out` the rows of the next leaves that `reader` sees and
    /// `keep` keeps, until `out` holds `rows` rows: false once the leaves
    /// ran out
    pub(crate) fn fill(
        &mut self,
        reader: Reader<'_>,
        out: &mut RowVec,
        rows: usize,
        deadline: Deadline,
        mut keep: impl FnMut(&Row) -> crate::core::Result<bool>,
    ) -> crate::core::Result<bool> {
        let Some(checker) = self.store.visibility_checker.as_ref() else {
            return Ok(false);
        };
        let checker = reader.over(&**checker);
        let txn_id = reader.txn_id;
        let mut take = |id: i64, row: &Row, out: &mut RowVec| {
            if keep(row)? {
                out.push((id, row.clone()));
            }
            Ok(())
        };
        // An untimed scan skips the charge, which costs the row loop its registers
        let timed = !deadline.is_none();
        while out.len() < rows {
            let Some((ids, chains)) = self.leaves.leaf() else {
                return Ok(false);
            };
            if timed {
                deadline.charge(DeadlineSite::StorageRead, ids.len())?;
            }
            let last = &mut self.last;
            let meter = (Deadline::NONE, &mut 0);
            visit_leaf::<_, false>(
                ids,
                chains,
                &checker,
                txn_id,
                last,
                meter,
                &mut |id, row| take(id, row, out),
            )?;
            self.leaves.advance();
        }
        Ok(self.leaves.leaf().is_some())
    }
}

/// The rows of a list of ids as the store held them when a read took its
/// root, whatever commits, seals or truncates after, read in the ids' order
pub(crate) struct HotIds {
    store: Arc<VersionStore>,
    root: crate::common::CowBTree<VersionChainEntry>,
    ids: crate::core::RowIdVec,
    at: usize,
    /// Versions passed in chains since the deadline was last charged
    pub(super) unpaid: usize,
}

/// The fewest ids of a run [`HotIds::fill`] takes from a walk over the keys
const WALKED_RUN: usize = 256;

/// The most keys a walk passes per id of its run
const WALKED_SPAN: usize = 32;

impl HotIds {
    /// The ids left to read: an upper bound of the rows read
    pub(crate) fn held(&self) -> usize {
        self.ids.len() - self.at
    }

    /// Adds to `out`, normalized to `schema`, the rows of the next ids that
    /// `reader` sees and `keep` keeps, until `out` holds `rows` rows: false
    /// once the ids ran out
    pub(crate) fn fill(
        &mut self,
        reader: Reader<'_>,
        schema: &Schema,
        out: &mut RowVec,
        rows: usize,
        deadline: Deadline,
        mut keep: impl FnMut(&Row) -> crate::core::Result<bool>,
    ) -> crate::core::Result<bool> {
        let Some(checker) = self.store.visibility_checker.as_ref() else {
            return Ok(false);
        };
        let checker = reader.over(&**checker);
        let txn_id = reader.txn_id;
        // Only the root answers: the store's arena holds a row's newest
        // version, which a commit after the root was taken may have changed
        let mut last = (0i64, false);
        // The leaf of the last id looked up: ids near each other share one
        let mut leaf: (&[i64], &[VersionChainEntry]) = (&[], &[]);
        let mut chain_of = |row_id: i64| {
            let held = matches!(leaf.0, [first, .., last] if (*first..=*last).contains(&row_id));
            if !held {
                leaf = self.root.leaf_of(row_id).unwrap_or((&[], &[]));
            }
            let at = leaf.0.binary_search(&row_id).ok()?;
            Some(&leaf.1[at])
        };
        // A long run whose ids lie close together takes its chains from one
        // walk over the root's keys between its least and greatest id, a
        // key walked costing far less than a lookup
        let mut walked: Vec<Option<&VersionChainEntry>> = Vec::new();
        // A run that `keep` thinned reads twice as many ids next
        let mut wanted = 0;
        while out.len() < rows && self.at < self.ids.len() {
            wanted = (rows - out.len()).max(wanted * 2).min(CHARGE_BEAT);
            let run = &self.ids[self.at..self.ids.len().min(self.at + wanted)];
            deadline.charge(DeadlineSite::StorageRead, run.len())?;
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::mvcc::hot_index_rows_add(run.len());
            let (least, most) = run.iter().fold((i64::MAX, i64::MIN), |(least, most), &id| {
                (least.min(id), most.max(id))
            });
            let span = usize::try_from(most as i128 - least as i128 + 1)
                .ok()
                .filter(|&span| run.len() >= WALKED_RUN && span <= run.len() * WALKED_SPAN);
            walked.clear();
            if let Some(span) = span {
                walked.resize(span, None);
                for (keys, chains) in self.root.range_chunks(least..=most) {
                    for (key, chain) in keys.iter().zip(chains) {
                        walked[(key - least) as usize] = Some(chain);
                    }
                }
            }
            for &row_id in run {
                let chain = match walked.is_empty() {
                    true => chain_of(row_id),
                    false => walked[(row_id - least) as usize],
                };
                let Some(chain) = chain else {
                    continue;
                };
                // Each version a chain passes is charged as well
                let meter = (deadline, &mut self.unpaid);
                let row = match deadline.is_none() {
                    true => seen_row::<_, false>(chain, &checker, txn_id, &mut last, meter)?,
                    false => seen_row::<_, true>(chain, &checker, txn_id, &mut last, meter)?,
                };
                let Some(row) = row else {
                    continue;
                };
                // A row as long as the schema is asked before it is copied
                if row.len() == schema.columns.len() {
                    if keep(row)? {
                        out.push((row_id, row.clone()));
                    }
                    continue;
                }
                let row = crate::storage::mvcc::table::normalize_row_to_schema(row.clone(), schema);
                if keep(&row)? {
                    out.push((row_id, row));
                }
            }
            self.at += run.len();
        }
        Ok(self.at < self.ids.len())
    }
}

/// Who reads the store: the transaction, and the statement view its reads
/// are held to when it has one
#[derive(Clone, Copy)]
pub struct Reader<'a> {
    pub txn_id: i64,
    pub view: Option<&'a StatementView>,
}

impl From<i64> for Reader<'_> {
    fn from(txn_id: i64) -> Self {
        Self { txn_id, view: None }
    }
}

impl<'a> Reader<'a> {
    /// `checker` as this reader sees through it
    #[inline(always)]
    pub(super) fn over<'c, C: VisibilityChecker + ?Sized>(
        self,
        checker: &'c C,
    ) -> ReaderChecker<'c, 'a, C> {
        ReaderChecker {
            checker,
            view: self.view,
        }
    }
}

/// How a pass over the arena's heads ended
pub(super) enum HeadsPass {
    /// Every head the reader sees was visited
    Answered,
    /// The arena holds no rows; the chains may
    Empty,
    /// The heads cannot answer for the reader, or a commit published
    Unheld,
    /// The statement's deadline passed between two strides of heads
    Stopped,
}

/// A checker answering for one reader: through its view when it has one
pub(super) struct ReaderChecker<'c, 'a, C: ?Sized> {
    checker: &'c C,
    view: Option<&'a StatementView>,
}

impl<C: VisibilityChecker + ?Sized> ReaderChecker<'_, '_, C> {
    #[inline(always)]
    pub(super) fn is_visible(&self, version_txn_id: i64, viewing_txn_id: i64) -> bool {
        match self.view {
            Some(view) => self
                .checker
                .is_visible_at(version_txn_id, viewing_txn_id, view),
            None => self.checker.is_visible(version_txn_id, viewing_txn_id),
        }
    }

    #[inline(always)]
    fn needs_snapshot_isolation(&self, txn_id: i64) -> bool {
        self.checker.needs_snapshot_isolation(txn_id)
    }
}

impl VersionStore {
    /// Quick check if a row might exist
    pub fn quick_check_row_existence(&self, row_id: i64) -> bool {
        if self.closed.load(Ordering::Acquire) {
            return false;
        }

        self.versions.read().contains_key(row_id)
    }

    /// Gets the latest visible version of a row. It carries no delete: a
    /// delete the reader sees leaves no version, and one it does not see
    /// leaves the row live to it
    pub fn get_visible_version(&self, row_id: i64, reader: Reader<'_>) -> Option<RowVersion> {
        // An untimed read charges nothing, so it fails nowhere
        self.visible_version::<false>(row_id, reader, (Deadline::NONE, &mut 0), &mut None)
    }

    /// [`Self::get_visible_version`] charging `meter` each older version
    /// its chain walk passes
    #[inline(never)]
    pub(crate) fn get_visible_version_charged(
        &self,
        row_id: i64,
        reader: Reader<'_>,
        meter: Meter<'_>,
    ) -> crate::core::Result<Option<RowVersion>> {
        let mut failed = None;
        let found = self.visible_version::<true>(row_id, reader, meter, &mut failed);
        failed.map_or(Ok(found), Err)
    }

    /// [`Self::get_visible_version`]; `TIMED` charges `meter` each older
    /// version the chain walk passes, and a charge that fails goes to
    /// `failed` with no version returned
    #[inline(always)]
    fn visible_version<const TIMED: bool>(
        &self,
        row_id: i64,
        reader: Reader<'_>,
        (deadline, unpaid): Meter<'_>,
        failed: &mut Option<crate::core::Error>,
    ) -> Option<RowVersion> {
        if self.closed.load(Ordering::Acquire) {
            return None;
        }

        let checker = reader.over(&**self.visibility_checker.as_ref()?);
        let txn_id = reader.txn_id;

        // Phase 1: Speculative arena probe (arena lock only, self-contained).
        // For row_id N, probe arena slot N-1. Verify meta.row_id == row_id.
        // Hit rate ~100% for sequential-insert tables (arena slot reused on UPDATE).
        // Arena guard is acquired and dropped here to avoid lock ordering inversion
        // with the commit path (which holds versions.write → arena.write).
        if row_id > 0 {
            let probe_idx = (row_id - 1) as usize;
            let arena_guard = self.arena.read_guard();
            let arena_meta = arena_guard.meta();
            if probe_idx < arena_meta.len() {
                let meta = arena_meta[probe_idx];
                if meta.row_id == row_id && checker.is_visible(meta.txn_id, txn_id) {
                    if meta.deleted_at_txn_id != 0
                        && checker.is_visible(meta.deleted_at_txn_id, txn_id)
                    {
                        return None;
                    }
                    let data = Row::from_arc(CompactArc::clone(&arena_guard.data()[probe_idx]));
                    #[cfg(feature = "test-failpoints")]
                    crate::storage::failpoints::volume::note_read(
                        "vs.get_visible_version.arena_probe",
                    );
                    return Some(RowVersion {
                        txn_id: meta.txn_id,
                        deleted_at_txn_id: 0,
                        data,
                        // Arena metadata doesn't store create_time (saves 8 bytes/row).
                        // All callers of get_visible_version() only use .data, .is_deleted(),
                        // and .txn_id. AS OF reads the stamps through the CowBTree (rows_at).
                        create_time: 0,
                    });
                }
            }
            // arena_guard dropped here before acquiring versions lock
        }

        // Phase 2: CowBTree fallback (correct lock ordering: versions first, then arena)
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::note_read("vs.get_visible_version.chain");
        let versions = self.versions.read();
        let chain = versions.get(row_id)?;

        // Check HEAD visibility (most common case)
        let head_txn_id = chain.version.txn_id;
        let head_deleted_at = chain.version.deleted_at_txn_id;

        if checker.is_visible(head_txn_id, txn_id) {
            if head_deleted_at != 0 && checker.is_visible(head_deleted_at, txn_id) {
                return None;
            }
            // Use arena data via chain.arena_idx for O(1) Arc clone
            let row = if let Some(idx) = unpack_arena_idx(chain.arena_idx) {
                let arena_guard = self.arena.read_guard();
                if let Some(arc_row) = arena_guard.data().get(idx) {
                    Row::from_arc(CompactArc::clone(arc_row))
                } else {
                    chain.version.data.clone()
                }
            } else {
                chain.version.data.clone()
            };
            return Some(RowVersion {
                txn_id: head_txn_id,
                deleted_at_txn_id: 0,
                data: row,
                create_time: chain.version.create_time,
            });
        }

        // Traverse version chain for older visible versions
        let mut current: Option<&VersionChainEntry> = chain.prev.as_ref().map(|b| b.as_ref());

        while let Some(e) = current {
            if TIMED && let Err(e) = deadline.charge_one(DeadlineSite::StorageRead, unpaid) {
                *failed = Some(e);
                return None;
            }
            let version_txn_id = e.version.txn_id;
            let deleted_at_txn_id = e.version.deleted_at_txn_id;

            if checker.is_visible(version_txn_id, txn_id) {
                if deleted_at_txn_id != 0 && checker.is_visible(deleted_at_txn_id, txn_id) {
                    return None;
                }
                let mut version = e.version.clone();
                version.deleted_at_txn_id = 0;
                return Some(version);
            }
            current = e.prev.as_ref().map(|b| b.as_ref());
        }

        None
    }

    /// Check if any of the given row_ids have a visible version
    /// Returns the first row_id that has a visible version, or None if none exist
    /// OPTIMIZATION: Used for conflict detection - stops at first hit, no data fetch
    /// `deadline` is charged each older version a chain walk passes
    #[inline]
    pub fn has_any_visible_version(
        &self,
        row_ids: &[i64],
        reader: Reader<'_>,
        deadline: Deadline,
    ) -> crate::core::Result<Option<i64>> {
        if self.closed.load(Ordering::Acquire) || row_ids.is_empty() {
            return Ok(None);
        }

        let Some(checker) = self.visibility_checker.as_ref() else {
            return Ok(None);
        };
        let checker = reader.over(&**checker);
        let txn_id = reader.txn_id;

        // Lock ordering: versions first, then arena (matches commit path)
        let versions = self.versions.read();
        let arena_guard = self.arena.read_guard();
        let arena_meta = arena_guard.meta();

        for &row_id in row_ids {
            // Speculative arena probe: O(1) for auto-increment PKs
            if row_id > 0 {
                let probe_idx = (row_id - 1) as usize;
                if probe_idx < arena_meta.len() {
                    let meta = arena_meta[probe_idx];
                    if meta.row_id == row_id && checker.is_visible(meta.txn_id, txn_id) {
                        if meta.deleted_at_txn_id == 0
                            || !checker.is_visible(meta.deleted_at_txn_id, txn_id)
                        {
                            return Ok(Some(row_id)); // Conflict!
                        }
                        continue; // Deleted, check next
                    }
                }
            }

            // CowBTree lookup: O(log n)
            if let Some(chain) = versions.get(row_id) {
                let head_txn_id = chain.version.txn_id;
                let head_deleted_at = chain.version.deleted_at_txn_id;

                if checker.is_visible(head_txn_id, txn_id) {
                    if head_deleted_at == 0 || !checker.is_visible(head_deleted_at, txn_id) {
                        return Ok(Some(row_id)); // Found visible version - conflict!
                    }
                    continue; // Deleted, check next
                }

                // Check chain for older visible versions
                let mut current: Option<&VersionChainEntry> =
                    chain.prev.as_ref().map(|b| b.as_ref());

                while let Some(e) = current {
                    deadline.charge(DeadlineSite::StorageRead, 1)?;
                    if checker.is_visible(e.version.txn_id, txn_id) {
                        if e.version.deleted_at_txn_id == 0
                            || !checker.is_visible(e.version.deleted_at_txn_id, txn_id)
                        {
                            return Ok(Some(row_id)); // Found visible version - conflict!
                        }
                        break; // Deleted, move to next row
                    }
                    current = e.prev.as_ref().map(|b| b.as_ref());
                }
            }
        }
        Ok(None)
    }

    /// Gets multiple visible versions in a single batch operation
    ///
    /// Pre-acquires all locks once, then performs per-key CowBTree lookups
    /// with visibility checking and version chain traversal as needed.
    pub fn get_visible_versions_batch(&self, row_ids: &[i64], reader: Reader<'_>) -> RowVec {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::note_read("vs.get_visible_versions_batch");
        if self.closed.load(Ordering::Acquire) || row_ids.is_empty() {
            return RowVec::new();
        }

        let checker = match self.visibility_checker.as_ref() {
            Some(c) => reader.over(&**c),
            None => return RowVec::new(),
        };
        let txn_id = reader.txn_id;

        // Lock ordering: versions first, then arena (matches commit path)
        let versions = self.versions.read();
        let arena_guard = self.arena.read_guard();
        let arena_meta = arena_guard.meta();
        let arena_data = arena_guard.data();

        // Fast path: if both arena and version tree are empty, no rows can match.
        // This avoids iterating millions of phantom row_ids from volume-populated indexes.
        if arena_meta.is_empty() && versions.is_empty() {
            return RowVec::new();
        }

        // Don't over-allocate: most row_ids may be phantom (from volume indexes)
        let mut results = RowVec::with_capacity(row_ids.len().min(4096));

        for &row_id in row_ids {
            // Speculative arena probe: O(1) for auto-increment PKs
            if row_id > 0 {
                let probe_idx = (row_id - 1) as usize;
                if probe_idx < arena_meta.len() {
                    let meta = arena_meta[probe_idx];
                    if meta.row_id == row_id && checker.is_visible(meta.txn_id, txn_id) {
                        if meta.deleted_at_txn_id == 0
                            || !checker.is_visible(meta.deleted_at_txn_id, txn_id)
                        {
                            #[cfg(feature = "test-failpoints")]
                            crate::storage::failpoints::volume::note_read(
                                "vs.get_visible_versions_batch.arena_probe",
                            );
                            let row = Row::from_arc(CompactArc::clone(&arena_data[probe_idx]));
                            results.push((row_id, row));
                        }
                        continue; // Skip CowBTree lookup
                    }
                }
            }

            // CowBTree lookup: O(log n)
            if let Some(chain) = versions.get(row_id) {
                let head_txn_id = chain.version.txn_id;
                let head_deleted_at = chain.version.deleted_at_txn_id;

                if checker.is_visible(head_txn_id, txn_id) {
                    if head_deleted_at == 0 || !checker.is_visible(head_deleted_at, txn_id) {
                        let row = if let Some(idx) = unpack_arena_idx(chain.arena_idx) {
                            if let Some(arc_row) = arena_data.get(idx) {
                                Row::from_arc(CompactArc::clone(arc_row))
                            } else {
                                chain.version.data.clone()
                            }
                        } else {
                            chain.version.data.clone()
                        };
                        results.push((row_id, row));
                    }
                    continue;
                }

                // Traverse version chain for older visible versions
                let mut current: Option<&VersionChainEntry> =
                    chain.prev.as_ref().map(|b| b.as_ref());
                while let Some(e) = current {
                    if checker.is_visible(e.version.txn_id, txn_id) {
                        if e.version.deleted_at_txn_id == 0
                            || !checker.is_visible(e.version.deleted_at_txn_id, txn_id)
                        {
                            let row = if let Some(idx) = unpack_arena_idx(e.arena_idx) {
                                if let Some(arc_row) = arena_data.get(idx) {
                                    Row::from_arc(CompactArc::clone(arc_row))
                                } else {
                                    e.version.data.clone()
                                }
                            } else {
                                e.version.data.clone()
                            };
                            results.push((row_id, row));
                        }
                        break;
                    }
                    current = e.prev.as_ref().map(|b| b.as_ref());
                }
            }
        }
        results
    }

    /// Iterates visible versions for given row_ids with early termination support.
    ///
    /// Pre-acquires all locks ONCE, then performs per-key CowBTree lookups.
    /// Calls `callback(row_id, row_data)` for each visible row.
    /// Stops iteration if callback returns `false` (used for LIMIT).
    ///
    /// This is more efficient than calling get_visible_version() per row_id because:
    /// - Single lock acquisition for CowBTree + arena (not per-row)
    /// - Supports early termination (unlike get_visible_versions_batch which collects all)
    ///
    /// `deadline` is charged a run of ids at a time.
    pub fn for_each_visible<F>(
        &self,
        row_ids: &[i64],
        reader: Reader<'_>,
        deadline: Deadline,
        callback: F,
    ) -> crate::core::Result<()>
    where
        F: FnMut(i64, Row) -> bool,
    {
        self.for_each_visible_with_charge(row_ids, reader, deadline, &mut 0, callback)
    }

    /// [`Self::for_each_visible`] with the unpaid chain work of earlier chunks.
    pub(crate) fn for_each_visible_with_charge(
        &self,
        row_ids: &[i64],
        reader: Reader<'_>,
        deadline: Deadline,
        unpaid: &mut usize,
        callback: impl FnMut(i64, Row) -> bool,
    ) -> crate::core::Result<()> {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::note_read("vs.for_each_visible");
        let meter = (deadline, unpaid);
        match deadline.is_none() {
            true => self.each_visible::<false>(row_ids, reader, meter, callback),
            false => self.each_visible_timed(row_ids, reader, meter, callback),
        }
    }

    /// [`Self::for_each_visible`]; `TIMED` charges `deadline` a run of ids
    /// at a time
    #[inline(always)]
    fn each_visible<const TIMED: bool>(
        &self,
        row_ids: &[i64],
        reader: Reader<'_>,
        (deadline, unpaid): Meter<'_>,
        mut callback: impl FnMut(i64, Row) -> bool,
    ) -> crate::core::Result<()> {
        if self.closed.load(Ordering::Acquire) || row_ids.is_empty() {
            return Ok(());
        }

        let checker = match self.visibility_checker.as_ref() {
            Some(c) => reader.over(&**c),
            None => return Ok(()),
        };
        let txn_id = reader.txn_id;

        // Lock ordering: versions first, then arena (matches commit path)
        let versions = self.versions.read();
        let arena_guard = self.arena.read_guard();
        let _held = crate::storage::held::HeldLock::enter();
        let store = (&*versions, arena_guard.meta(), arena_guard.data());
        if TIMED {
            for ids in row_ids.chunks(CHARGE_BEAT) {
                deadline.charge(DeadlineSite::StorageRead, ids.len())?;
                let each = (&mut callback, (deadline, &mut *unpaid));
                if !each_visible_of::<_, true>(ids, store, &checker, txn_id, each)? {
                    break;
                }
            }
        } else {
            let each = (&mut callback, (deadline, unpaid));
            each_visible_of::<_, false>(row_ids, store, &checker, txn_id, each)?;
        }
        Ok(())
    }

    /// [`Self::each_visible`] charged, compiled apart so the untimed loop
    /// holds no charge
    #[inline(never)]
    fn each_visible_timed(
        &self,
        row_ids: &[i64],
        reader: Reader<'_>,
        meter: Meter<'_>,
        callback: impl FnMut(i64, Row) -> bool,
    ) -> crate::core::Result<()> {
        self.each_visible::<true>(row_ids, reader, meter, callback)
    }

    /// [`Self::get_visible_versions_batch`] charging `deadline` a run of ids
    /// and each run of older versions a chain walk passes. The rows come
    /// back with the store's locks let go, so a filter asked of them may
    /// write to the table
    pub(crate) fn get_visible_versions_batch_charged(
        &self,
        row_ids: &[i64],
        reader: Reader<'_>,
        deadline: Deadline,
    ) -> crate::core::Result<RowVec> {
        let mut rows = RowVec::with_capacity(row_ids.len().min(4096));
        self.each_visible_timed(row_ids, reader, (deadline, &mut 0), |row_id, row| {
            rows.push((row_id, row));
            true
        })?;
        Ok(rows)
    }

    /// Appends hot DELETE rows and stores their writers in consumed candidate cells.
    #[inline(never)]
    pub(crate) fn read_delete_batch<const TIMED: bool>(
        &self,
        candidates: &mut Vec<i64>,
        reader: Reader<'_>,
        rows: &mut RowVec,
        deadline: Deadline,
    ) -> crate::core::Result<()> {
        #[cfg(feature = "test-failpoints")]
        if TIMED {
            crate::storage::failpoints::volume::note_read("vs.read_delete_batch.timed");
        } else {
            crate::storage::failpoints::volume::note_read("vs.read_delete_batch");
        }
        if self.closed.load(Ordering::Acquire) || candidates.is_empty() {
            candidates.clear();
            return Ok(());
        }
        let Some(checker) = self.visibility_checker.as_ref() else {
            candidates.clear();
            return Ok(());
        };
        rows.reserve(candidates.len());
        let start = rows.len();
        let checker = reader.over(&**checker);
        {
            let versions = read_for_delete(&self.versions, deadline)?;
            let arena = self.arena.read_guard_by(deadline)?;
            if !TIMED && arena.meta().is_empty() && versions.is_empty() {
                candidates.clear();
                return Ok(());
            }
            let store = (&*versions, arena.meta(), arena.data());
            let step = if TIMED { CHARGE_BEAT } else { candidates.len() };
            let mut unpaid = 0;
            for from in (0..candidates.len()).step_by(step) {
                let to = (from + step).min(candidates.len());
                if TIMED {
                    deadline.charge(DeadlineSite::StorageRead, to - from)?;
                }
                for i in from..to {
                    let row_id = candidates[i];
                    if let Some((writer, row)) = visible_batch_row::<_, TIMED>(
                        row_id,
                        store,
                        &checker,
                        reader.txn_id,
                        (deadline, &mut unpaid),
                    )? {
                        // The output can only overwrite candidates already read.
                        candidates[rows.len() - start] = writer;
                        rows.push((row_id, row));
                    }
                }
            }
        }
        candidates.truncate(rows.len() - start);
        Ok(())
    }

    /// Counts visible versions for batch operations (COUNT optimization)
    ///
    /// This is an optimized version of get_visible_versions_batch that only counts
    /// visible rows without cloning their data. Used for COUNT(*) subqueries.
    ///
    /// Uses parallel processing for large batches (>1000 row_ids) to leverage
    /// multiple CPU cores for visibility checking.
    pub fn count_visible_versions_batch(&self, row_ids: &[i64], reader: Reader<'_>) -> usize {
        if self.closed.load(Ordering::Acquire) || row_ids.is_empty() {
            return 0;
        }

        let checker = match self.visibility_checker.as_ref() {
            Some(c) => reader.over(&**c),
            None => return 0,
        };
        let txn_id = reader.txn_id;

        /// Minimum batch size before enabling parallel processing
        #[cfg(feature = "parallel")]
        const PARALLEL_THRESHOLD: usize = 1000;
        /// Chunk size for parallel processing
        #[cfg(feature = "parallel")]
        const PARALLEL_CHUNK_SIZE: usize = 512;

        // Lock ordering: versions first, then arena (matches commit path)
        // Clone CowBTree for parallel path (O(1) Arc clone of root node)
        let versions = self.versions.read().clone();
        let arena_guard = self.arena.read_guard();
        let arena_meta = arena_guard.meta();

        #[cfg(feature = "parallel")]
        if row_ids.len() >= PARALLEL_THRESHOLD {
            return row_ids
                .par_chunks(PARALLEL_CHUNK_SIZE)
                .map(|chunk| {
                    let mut chunk_count = 0;
                    for &row_id in chunk {
                        // Speculative arena probe: O(1) for auto-increment PKs
                        if row_id > 0 {
                            let probe_idx = (row_id - 1) as usize;
                            if probe_idx < arena_meta.len() {
                                let meta = arena_meta[probe_idx];
                                if meta.row_id == row_id && checker.is_visible(meta.txn_id, txn_id)
                                {
                                    if meta.deleted_at_txn_id == 0
                                        || !checker.is_visible(meta.deleted_at_txn_id, txn_id)
                                    {
                                        chunk_count += 1;
                                    }
                                    continue;
                                }
                            }
                        }

                        // CowBTree fallback: O(log n)
                        if let Some(chain) = versions.get(row_id) {
                            let head_txn_id = chain.version.txn_id;
                            let head_deleted_at = chain.version.deleted_at_txn_id;

                            if checker.is_visible(head_txn_id, txn_id) {
                                if head_deleted_at == 0
                                    || !checker.is_visible(head_deleted_at, txn_id)
                                {
                                    chunk_count += 1;
                                }
                                continue;
                            }

                            let mut current: Option<&VersionChainEntry> =
                                chain.prev.as_ref().map(|b| b.as_ref());
                            while let Some(e) = current {
                                if checker.is_visible(e.version.txn_id, txn_id) {
                                    if e.version.deleted_at_txn_id == 0
                                        || !checker.is_visible(e.version.deleted_at_txn_id, txn_id)
                                    {
                                        chunk_count += 1;
                                    }
                                    break;
                                }
                                current = e.prev.as_ref().map(|b| b.as_ref());
                            }
                        }
                    }
                    chunk_count
                })
                .sum();
        }

        // Sequential path for small batches (or when parallel feature is disabled)
        let mut count = 0;
        for &row_id in row_ids {
            // Speculative arena probe: O(1) for auto-increment PKs
            if row_id > 0 {
                let probe_idx = (row_id - 1) as usize;
                if probe_idx < arena_meta.len() {
                    let meta = arena_meta[probe_idx];
                    if meta.row_id == row_id && checker.is_visible(meta.txn_id, txn_id) {
                        if meta.deleted_at_txn_id == 0
                            || !checker.is_visible(meta.deleted_at_txn_id, txn_id)
                        {
                            count += 1;
                        }
                        continue;
                    }
                }
            }

            // CowBTree fallback: O(log n)
            if let Some(chain) = versions.get(row_id) {
                let head_txn_id = chain.version.txn_id;
                let head_deleted_at = chain.version.deleted_at_txn_id;

                if checker.is_visible(head_txn_id, txn_id) {
                    if head_deleted_at == 0 || !checker.is_visible(head_deleted_at, txn_id) {
                        count += 1;
                    }
                    continue;
                }

                let mut current: Option<&VersionChainEntry> =
                    chain.prev.as_ref().map(|b| b.as_ref());
                while let Some(e) = current {
                    if checker.is_visible(e.version.txn_id, txn_id) {
                        if e.version.deleted_at_txn_id == 0
                            || !checker.is_visible(e.version.deleted_at_txn_id, txn_id)
                        {
                            count += 1;
                        }
                        break;
                    }
                    current = e.prev.as_ref().map(|b| b.as_ref());
                }
            }
        }
        count
    }

    /// Gets visible versions for batch update operations
    ///
    /// Returns (row_id, row_data, original_version) for each visible row.
    /// The original_version, its commit stamp kept, is used for write-set
    /// tracking to avoid redundant lookups.
    ///
    /// This is optimized for UPDATE operations where we need to:
    /// 1. Read the current row data
    /// 2. Track the original version for conflict detection
    /// 3. Skip redundant lookups during put
    ///
    /// `deadline` is charged each older version a chain walk passes.
    pub fn get_visible_versions_for_update(
        &self,
        row_ids: &[i64],
        txn_id: i64,
        deadline: Deadline,
    ) -> crate::core::Result<Vec<(i64, Row, RowVersion)>> {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::note_read("vs.get_visible_versions_for_update");
        match deadline.is_none() {
            true => self.versions_for_update::<false>(row_ids, txn_id, deadline),
            false => self.versions_for_update_timed(row_ids, txn_id, deadline),
        }
    }

    /// [`Self::versions_for_update`] charged, compiled apart so the untimed
    /// loop holds no charge
    #[inline(never)]
    fn versions_for_update_timed(
        &self,
        row_ids: &[i64],
        txn_id: i64,
        deadline: Deadline,
    ) -> crate::core::Result<Vec<(i64, Row, RowVersion)>> {
        self.versions_for_update::<true>(row_ids, txn_id, deadline)
    }

    /// [`Self::get_visible_versions_for_update`]; `TIMED` charges `deadline`
    /// each older version a chain walk passes
    #[inline(always)]
    fn versions_for_update<const TIMED: bool>(
        &self,
        row_ids: &[i64],
        txn_id: i64,
        deadline: Deadline,
    ) -> crate::core::Result<Vec<(i64, Row, RowVersion)>> {
        if self.closed.load(Ordering::Acquire) {
            return Ok(Vec::new());
        }

        let checker = match self.visibility_checker.as_ref() {
            Some(c) => c,
            None => return Ok(Vec::new()),
        };

        let mut results = Vec::with_capacity(row_ids.len());

        // Clone CowBTree to release read lock early, allowing concurrent commits
        let versions = self.snapshot_versions();

        for &row_id in row_ids {
            if let Some(chain) = versions.get(row_id) {
                // FAST PATH: Check HEAD version first - O(1) for common case
                let head_txn_id = chain.version.txn_id;
                let head_deleted_at = chain.version.deleted_at_txn_id;

                if checker.is_visible(head_txn_id, txn_id) {
                    // HEAD is visible - check if deleted
                    if head_deleted_at == 0 || !checker.is_visible(head_deleted_at, txn_id) {
                        results.push((row_id, chain.version.data.clone(), chain.version.clone()));
                    }
                    continue;
                }

                // SLOW PATH: HEAD not visible - traverse chain for older versions
                let mut current: Option<&VersionChainEntry> =
                    chain.prev.as_ref().map(|b| b.as_ref());
                while let Some(e) = current {
                    if TIMED {
                        deadline.charge(DeadlineSite::StorageRead, 1)?;
                    }
                    let version_txn_id = e.version.txn_id;
                    let deleted_at_txn_id = e.version.deleted_at_txn_id;

                    if checker.is_visible(version_txn_id, txn_id) {
                        if deleted_at_txn_id == 0 || !checker.is_visible(deleted_at_txn_id, txn_id)
                        {
                            results.push((row_id, e.version.data.clone(), e.version.clone()));
                        }
                        break;
                    }
                    current = e.prev.as_ref().map(|b| b.as_ref());
                }
            }
        }

        Ok(results)
    }

    /// Returns all row IDs in the version store (sorted)
    pub fn get_all_row_ids(&self) -> Vec<i64> {
        if self.closed.load(Ordering::Acquire) {
            return Vec::new();
        }

        // Clone tree to avoid holding lock for the duration of iteration
        let versions = self.versions.read().clone();
        versions.keys().collect()
    }

    /// [`Self::collect_seen_row_ids_into`] for a reader of the newest
    /// committed state: while no commit publishes here every chain is
    /// committed, so every id is added without a visibility check
    pub fn collect_decided_row_ids_into(
        &self,
        reader: Reader<'_>,
        dest: &mut crate::common::KeySet<i64>,
    ) {
        if self.closed.load(Ordering::Acquire) {
            return;
        }
        let versions = self.versions.read();
        if self.publish_epoch_if_quiet().is_some() {
            dest.reserve(versions.len().saturating_sub(dest.len()));
            for key in versions.keys() {
                dest.insert(key);
            }
            return;
        }
        drop(versions);
        self.collect_seen_row_ids_into(reader, dest);
    }

    /// [`Self::collect_decided_row_ids_into`] for one row, or, when `seen`,
    /// [`Self::collect_seen_row_ids_into`]; the reader is built only when
    /// a version must be checked
    pub fn has_decided_row<'r>(
        &self,
        reader: impl FnOnce() -> Reader<'r>,
        row_id: i64,
        seen: bool,
    ) -> bool {
        let versions = self.versions.read();
        let Some(chain) = versions.get(row_id) else {
            return false;
        };
        if !seen && self.publishing.load(Ordering::SeqCst) == 0 {
            return true;
        }
        let Some(checker) = self.visibility_checker.as_ref() else {
            return false;
        };
        let _held = crate::storage::held::HeldLock::enter();
        let reader = reader();
        let meter = (Deadline::NONE, &mut 0);
        let seen = chain_seen::<_, false>(&reader.over(&**checker), reader.txn_id, chain, meter);
        matches!(seen, Ok(true))
    }

    /// Adds the row ids whose chain holds a version `reader` sees, a delete
    /// included: that version, not any sealed copy, decides the row for it
    pub fn collect_seen_row_ids_into(
        &self,
        reader: Reader<'_>,
        dest: &mut crate::common::KeySet<i64>,
    ) {
        let seen = self.seen_row_ids(reader);
        dest.reserve(seen.len().saturating_sub(dest.len()));
        for row_id in seen {
            dest.insert(row_id);
        }
    }

    /// [`Self::collect_seen_row_ids_into`] inserting each id into `dest` as
    /// it is met, `deadline` charged each version passed
    pub fn insert_seen_row_ids(
        &self,
        reader: Reader<'_>,
        dest: &mut crate::common::KeySet<i64>,
        deadline: Deadline,
    ) -> crate::core::Result<()> {
        if self.closed.load(Ordering::Acquire) {
            return Ok(());
        }
        let Some(checker) = self.visibility_checker.as_ref() else {
            return Ok(());
        };
        let checker = reader.over(&**checker);
        // The root only under the lock: the set grows with it let go
        let versions = self.snapshot_versions();
        let mut unpaid = 0usize;
        for (&row_id, chain) in versions.iter() {
            let meter = (deadline, &mut unpaid);
            if chain_seen::<_, true>(&checker, reader.txn_id, chain, meter)? {
                dest.insert(row_id);
            }
        }
        Ok(())
    }

    /// The ids [`Self::collect_seen_row_ids_into`] adds, in a buffer that
    /// grows only by them, so the set it fills grows once
    pub(super) fn seen_row_ids(&self, reader: Reader<'_>) -> Vec<i64> {
        let mut seen = Vec::new();
        if self.closed.load(Ordering::Acquire) {
            return seen;
        }
        let Some(checker) = self.visibility_checker.as_ref() else {
            return seen;
        };
        let checker = reader.over(&**checker);
        let versions = self.versions.read();
        let mut unpaid = 0usize;
        for (&row_id, chain) in versions.iter() {
            let meter = (Deadline::NONE, &mut unpaid);
            if matches!(
                chain_seen::<_, false>(&checker, reader.txn_id, chain, meter),
                Ok(true)
            ) {
                seen.push(row_id);
            }
        }
        seen
    }

    /// Returns all row IDs that are visible to the given transaction
    ///
    /// OPTIMIZATION: Single-pass iteration with O(1) lock acquisition instead of O(N).
    /// Uses the same HEAD-first visibility pattern as count_visible_rows.
    pub fn get_all_visible_row_ids(&self, reader: Reader<'_>) -> Vec<i64> {
        if self.closed.load(Ordering::Acquire) {
            return Vec::new();
        }

        let checker = match self.visibility_checker.as_ref() {
            Some(c) => reader.over(&**c),
            None => return Vec::new(),
        };
        let txn_id = reader.txn_id;

        // FAST PATH: Scan the arena's heads; dropped if a publish overlapped
        if let Some(epoch) = self.arena_window(&checker, reader) {
            let arena_guard = self.arena.read_guard();
            let arena_meta = arena_guard.meta();
            let arena_len = arena_guard.len();

            if arena_len > 0 {
                let mut visible_row_ids = Vec::with_capacity(arena_len);
                for meta in arena_meta {
                    if meta.txn_id != 0
                        && meta.deleted_at_txn_id == 0
                        && checker.is_visible(meta.txn_id, txn_id)
                    {
                        visible_row_ids.push(meta.row_id);
                    }
                }
                if self.publish_epoch_if_quiet() == Some(epoch) {
                    return visible_row_ids;
                }
            }
        }

        // SLOW PATH: Full CowBTree iteration
        let versions = self.versions.read().clone();
        let mut visible_row_ids = Vec::with_capacity(versions.len());

        for (&row_id, chain) in versions.iter() {
            // FAST PATH: Check HEAD version first - O(1) for common case
            let head_txn_id = chain.version.txn_id;
            let head_deleted_at = chain.version.deleted_at_txn_id;

            if checker.is_visible(head_txn_id, txn_id) {
                // HEAD is visible - check if deleted
                if head_deleted_at == 0 || !checker.is_visible(head_deleted_at, txn_id) {
                    visible_row_ids.push(row_id);
                }
                continue;
            }

            // SLOW PATH: HEAD not visible - traverse chain for older versions
            let mut current: Option<&VersionChainEntry> = chain.prev.as_ref().map(|b| b.as_ref());
            while let Some(e) = current {
                let version_txn_id = e.version.txn_id;
                let deleted_at_txn_id = e.version.deleted_at_txn_id;

                if checker.is_visible(version_txn_id, txn_id) {
                    if deleted_at_txn_id == 0 || !checker.is_visible(deleted_at_txn_id, txn_id) {
                        visible_row_ids.push(row_id);
                    }
                    break;
                }
                current = e.prev.as_ref().map(|b| b.as_ref());
            }
        }

        visible_row_ids
    }

    /// Count visible non-deleted rows in a single pass (optimized for row_count)
    ///
    /// OPTIMIZATION: This method counts rows in O(1) lock acquisition instead of O(N)
    /// by iterating through versions once without cloning any row data.
    pub fn count_visible_rows(
        &self,
        reader: Reader<'_>,
        deadline: Deadline,
    ) -> crate::core::Result<usize> {
        if self.closed.load(Ordering::Acquire) {
            return Ok(0);
        }

        let checker = match self.visibility_checker.as_ref() {
            Some(c) => reader.over(&**c),
            None => return Ok(0),
        };
        let txn_id = reader.txn_id;

        // FAST PATH: Count the arena's heads; dropped if a publish overlapped
        if let Some(epoch) = self.arena_window(&checker, reader) {
            let arena_guard = self.arena.read_guard();
            let arena_meta = arena_guard.meta();
            let arena_len = arena_guard.len();

            if arena_len > 0 {
                let mut count = 0usize;
                for metas in arena_meta.chunks(CHARGE_BEAT) {
                    deadline.charge(DeadlineSite::StorageRead, metas.len())?;
                    for meta in metas {
                        if meta.txn_id != 0
                            && meta.deleted_at_txn_id == 0
                            && checker.is_visible(meta.txn_id, txn_id)
                        {
                            count += 1;
                        }
                    }
                }
                if self.publish_epoch_if_quiet() == Some(epoch) {
                    return Ok(count);
                }
            }
        }

        // SLOW PATH: Full CowBTree iteration
        let mut count = 0;
        let mut unpaid = 0;
        let versions = self.versions.read().clone();
        for chain in versions.values() {
            unpaid += 1;
            if unpaid == CHARGE_BEAT {
                unpaid = 0;
                deadline.charge(DeadlineSite::StorageRead, CHARGE_BEAT)?;
            }
            // FAST PATH: Check HEAD version first - O(1) for common case
            let head_txn_id = chain.version.txn_id;
            let head_deleted_at = chain.version.deleted_at_txn_id;

            if checker.is_visible(head_txn_id, txn_id) {
                // HEAD is visible - check if deleted
                if head_deleted_at == 0 || !checker.is_visible(head_deleted_at, txn_id) {
                    count += 1;
                }
                continue;
            }

            // SLOW PATH: HEAD not visible - traverse chain for older versions
            let mut current: Option<&VersionChainEntry> = chain.prev.as_ref().map(|b| b.as_ref());
            while let Some(e) = current {
                unpaid += 1;
                if unpaid == CHARGE_BEAT {
                    unpaid = 0;
                    deadline.charge(DeadlineSite::StorageRead, CHARGE_BEAT)?;
                }
                let version_txn_id = e.version.txn_id;
                let deleted_at_txn_id = e.version.deleted_at_txn_id;

                if checker.is_visible(version_txn_id, txn_id) {
                    if deleted_at_txn_id == 0 || !checker.is_visible(deleted_at_txn_id, txn_id) {
                        count += 1;
                    }
                    break;
                }
                current = e.prev.as_ref().map(|b| b.as_ref());
            }
        }

        Ok(count)
    }

    /// The epoch a pass over the arena's heads may answer `reader` under, or
    /// None when the chains must be walked: rows are claimed, the reader
    /// reads a snapshot, a commit is publishing, or its view excludes a
    /// commit that published here. The pass answers only if the epoch holds
    pub(super) fn arena_window<C: VisibilityChecker + ?Sized>(
        &self,
        checker: &ReaderChecker<'_, '_, C>,
        reader: Reader<'_>,
    ) -> Option<u64> {
        // Read before the checks: a commit that ends between the two moves it
        let epoch = self.publish_epoch_if_quiet()?;
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::arena_epoch_read();
        if !self.uncommitted_writes.read().is_empty()
            || checker.needs_snapshot_isolation(reader.txn_id)
            || reader
                .view
                .is_some_and(|view| self.newest_commit_seq.load(Ordering::SeqCst) > view.floor())
        {
            return None;
        }
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::arena_window_opened();
        Some(epoch)
    }

    pub fn needs_snapshot_isolation(&self, txn_id: i64) -> bool {
        self.visibility_checker
            .as_ref()
            .is_some_and(|c| c.needs_snapshot_isolation(txn_id))
    }

    /// Returns all visible rows using RowVec for zero-allocation reuse.
    ///
    /// The returned `RowVec` auto-returns to cache on drop. `deadline` is
    /// charged a leaf of the rows read at a time
    #[inline]
    pub fn get_all_visible_rows_cached(
        &self,
        reader: Reader<'_>,
        deadline: Deadline,
    ) -> crate::core::Result<RowVec> {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::note_read("vs.get_all_visible_rows_cached");
        match deadline.is_none() {
            true => self.all_visible_rows::<false>(reader, deadline),
            false => self.all_visible_rows::<true>(reader, deadline),
        }
    }

    /// [`Self::get_all_visible_rows_cached`]; `TIMED` charges `deadline` a
    /// leaf of the rows read at a time. Each copy stays out of its caller,
    /// which keeps the row copy inlined in its loop
    #[inline(never)]
    fn all_visible_rows<const TIMED: bool>(
        &self,
        reader: Reader<'_>,
        deadline: Deadline,
    ) -> crate::core::Result<RowVec> {
        let mut result = RowVec::new();

        if self.closed.load(Ordering::Acquire) {
            return Ok(result);
        }

        let checker = match self.visibility_checker.as_ref() {
            Some(c) => reader.over(&**c),
            None => return Ok(result),
        };
        let txn_id = reader.txn_id;

        // Clone CowBTree to release read lock early, allowing concurrent commits
        let versions = self.snapshot_versions();

        // Ensure capacity
        let current_capacity = result.capacity();
        let needed = versions.len();
        if current_capacity < needed {
            result.reserve(needed - current_capacity);
        }
        let keep = |row_id, row: &Row| {
            result.push((row_id, row.clone()));
            Ok(())
        };
        if TIMED {
            visit_timed(versions.iter_chunks(), &checker, txn_id, deadline, keep)?;
        } else {
            let collected = visit_visible(versions.iter_chunks(), &checker, txn_id, keep);
            debug_assert!(collected.is_ok());
        }
        Ok(result)
    }

    /// Returns all visible rows with their original RowVersions for UPDATE operations.
    ///
    /// This is optimized for UPDATE operations that need to track the original version
    /// for conflict detection. By returning the RowVersion along with the row data,
    /// callers can avoid redundant `get_visible_version()` calls during the put phase.
    ///
    /// Returns: Vec of (row_id, row_data, original_version) tuples.
    #[inline]
    pub fn get_all_visible_rows_for_update(
        &self,
        txn_id: i64,
        deadline: Deadline,
    ) -> crate::core::Result<Vec<(i64, Row, RowVersion)>> {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::note_read("vs.get_all_visible_rows_for_update");
        match deadline.is_none() {
            true => self.rows_for_update::<false>(txn_id, deadline),
            false => self.rows_for_update_timed(txn_id, deadline),
        }
    }

    /// [`Self::rows_for_update`] charged, compiled apart so the untimed
    /// loop holds no charge
    #[inline(never)]
    fn rows_for_update_timed(
        &self,
        txn_id: i64,
        deadline: Deadline,
    ) -> crate::core::Result<Vec<(i64, Row, RowVersion)>> {
        self.rows_for_update::<true>(txn_id, deadline)
    }

    /// [`Self::get_all_visible_rows_for_update`]; `TIMED` charges `deadline`
    /// each older version a chain walk passes
    #[inline(always)]
    fn rows_for_update<const TIMED: bool>(
        &self,
        txn_id: i64,
        deadline: Deadline,
    ) -> crate::core::Result<Vec<(i64, Row, RowVersion)>> {
        if self.closed.load(Ordering::Acquire) {
            return Ok(Vec::new());
        }

        let checker = match self.visibility_checker.as_ref() {
            Some(c) => c,
            None => return Ok(Vec::new()),
        };

        let current_seq = checker.get_current_sequence();

        // Clone CowBTree to release read lock early, allowing concurrent commits
        let versions = self.snapshot_versions();

        let mut result: Vec<(i64, Row, RowVersion)> = Vec::with_capacity(versions.len());

        for (&row_id, chain) in versions.iter() {
            deadline.charge(DeadlineSite::StorageUpdate, 1)?;
            // FAST PATH: Check HEAD version first - O(1) for common case
            let head_txn_id = chain.version.txn_id;
            let head_deleted_at = chain.version.deleted_at_txn_id;

            if checker.is_visible(head_txn_id, txn_id) {
                // HEAD is visible - check if deleted
                if head_deleted_at == 0 || !checker.is_visible(head_deleted_at, txn_id) {
                    let mut version_copy = chain.version.clone();
                    version_copy.create_time = current_seq;
                    result.push((row_id, chain.version.data.clone(), version_copy));
                }
                continue;
            }

            // SLOW PATH: HEAD not visible - traverse chain for older versions
            let mut current: Option<&VersionChainEntry> = chain.prev.as_ref().map(|b| b.as_ref());
            while let Some(e) = current {
                if TIMED {
                    deadline.charge(DeadlineSite::StorageUpdate, 1)?;
                }
                let version_txn_id = e.version.txn_id;
                let deleted_at_txn_id = e.version.deleted_at_txn_id;

                if checker.is_visible(version_txn_id, txn_id) {
                    if deleted_at_txn_id == 0 || !checker.is_visible(deleted_at_txn_id, txn_id) {
                        let mut version_copy = e.version.clone();
                        version_copy.create_time = current_seq;
                        result.push((row_id, e.version.data.clone(), version_copy));
                    }
                    break;
                }
                current = e.prev.as_ref().map(|b| b.as_ref());
            }
        }

        Ok(result)
    }

    /// Get all visible rows for UPDATE with filter applied BEFORE cloning.
    ///
    /// This is a performance optimization for UPDATE operations with WHERE clauses.
    /// Instead of fetching all rows and then filtering, we filter during the scan
    /// to avoid allocating Row objects for non-matching rows.
    ///
    /// Returns (row_id, Row, RowVersion) tuples - the RowVersion is needed for
    /// MVCC conflict detection during the update. A row `hidden` names is
    /// left out, before a filter that can fail is asked of it; an error on a
    /// row `forgives` names, asked only then, leaves that row out instead.
    pub fn get_all_visible_rows_for_update_filtered(
        &self,
        txn_id: i64,
        filter: &dyn crate::storage::expression::Expression,
        hidden: impl Fn(i64) -> bool,
        forgives: impl Fn(i64) -> bool,
        deadline: Deadline,
    ) -> crate::core::Result<Vec<(i64, Row, RowVersion)>> {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::note_read(
            "vs.get_all_visible_rows_for_update_filtered",
        );
        let keep = (filter, hidden, forgives);
        match deadline.is_none() {
            true => self.filtered_for_update::<false>(txn_id, keep, deadline),
            false => self.filtered_for_update_timed(txn_id, keep, deadline),
        }
    }

    /// [`Self::filtered_for_update`] charged, compiled apart so the untimed
    /// loop holds no charge
    #[inline(never)]
    fn filtered_for_update_timed(
        &self,
        txn_id: i64,
        keep: (
            &dyn crate::storage::expression::Expression,
            impl Fn(i64) -> bool,
            impl Fn(i64) -> bool,
        ),
        deadline: Deadline,
    ) -> crate::core::Result<Vec<(i64, Row, RowVersion)>> {
        self.filtered_for_update::<true>(txn_id, keep, deadline)
    }

    /// [`Self::get_all_visible_rows_for_update_filtered`]; `TIMED` charges
    /// `deadline` each older version a chain walk passes
    #[inline(always)]
    fn filtered_for_update<const TIMED: bool>(
        &self,
        txn_id: i64,
        (filter, hidden, forgives): (
            &dyn crate::storage::expression::Expression,
            impl Fn(i64) -> bool,
            impl Fn(i64) -> bool,
        ),
        deadline: Deadline,
    ) -> crate::core::Result<Vec<(i64, Row, RowVersion)>> {
        if self.closed.load(Ordering::Acquire) {
            return Ok(Vec::new());
        }

        let checker = match self.visibility_checker.as_ref() {
            Some(c) => c,
            None => return Ok(Vec::new()),
        };

        let current_seq = checker.get_current_sequence();

        // Compile the filter once at the start for speedup in hot loop
        let schema = self.schema.read();
        let compiled_filter = CompiledFilter::compile(filter, &schema);
        drop(schema); // Release lock early
        let fully = compiled_filter.is_fully_compiled();
        let fallible = !fully && filter.can_fail();
        let matches_row =
            |row: &Row| compiled_passes(filter, fallible, &compiled_filter, fully, row);

        // Clone CowBTree to release read lock early, allowing concurrent commits
        let versions = self.snapshot_versions();

        // Single-pass: read, filter, and collect in one loop
        let mut result: Vec<(i64, Row, RowVersion)> = Vec::with_capacity(versions.len() / 4);

        for (&row_id, chain) in versions.iter() {
            deadline.charge(DeadlineSite::StorageUpdate, 1)?;
            // Before a filter that can fail, after one that cannot
            if fallible && hidden(row_id) {
                continue;
            }
            // FAST PATH: Check HEAD version first - O(1) for common case
            let head_txn_id = chain.version.txn_id;
            let head_deleted_at = chain.version.deleted_at_txn_id;

            if checker.is_visible(head_txn_id, txn_id) {
                // HEAD is visible - check if deleted
                if (head_deleted_at == 0 || !checker.is_visible(head_deleted_at, txn_id))
                    && matches_row(&chain.version.data).or_else(|error| {
                        if forgives(row_id) {
                            Ok(false)
                        } else {
                            Err(error)
                        }
                    })?
                    && (fallible || !hidden(row_id))
                {
                    let mut version_copy = chain.version.clone();
                    version_copy.create_time = current_seq;
                    result.push((row_id, chain.version.data.clone(), version_copy));
                }
                continue;
            }

            // SLOW PATH: HEAD not visible - traverse chain for older versions
            let mut current: Option<&VersionChainEntry> = chain.prev.as_ref().map(|b| b.as_ref());
            while let Some(e) = current {
                if TIMED {
                    deadline.charge(DeadlineSite::StorageUpdate, 1)?;
                }
                let version_txn_id = e.version.txn_id;
                let deleted_at_txn_id = e.version.deleted_at_txn_id;

                if checker.is_visible(version_txn_id, txn_id) {
                    if (deleted_at_txn_id == 0 || !checker.is_visible(deleted_at_txn_id, txn_id))
                        && matches_row(&e.version.data).or_else(|error| {
                            if forgives(row_id) {
                                Ok(false)
                            } else {
                                Err(error)
                            }
                        })?
                        && (fallible || !hidden(row_id))
                    {
                        let mut version_copy = e.version.clone();
                        version_copy.create_time = current_seq;
                        result.push((row_id, e.version.data.clone(), version_copy));
                    }
                    break;
                }
                current = e.prev.as_ref().map(|b| b.as_ref());
            }
        }

        Ok(result)
    }

    /// Get visible rows with limit and offset applied at the storage layer.
    ///
    /// # True Early Termination
    /// Iteration is ordered by row_id, enabling true
    /// early termination: skip `offset` visible rows, then collect `limit` rows
    /// and stop iterating.
    ///
    /// # Arguments
    /// * `txn_id` - Transaction ID for visibility check
    /// * `limit` - Maximum number of rows to return
    /// * `offset` - Number of rows to skip before collecting
    /// * `deadline` - Charged a leaf of the rows read at a time
    pub fn get_visible_rows_with_limit(
        &self,
        reader: Reader<'_>,
        limit: usize,
        offset: usize,
        deadline: Deadline,
    ) -> crate::core::Result<RowVec> {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::note_read("vs.get_visible_rows_with_limit");
        match deadline.is_none() {
            true => self.rows_with_limit::<false>(reader, (limit, offset), deadline),
            false => self.rows_with_limit_timed(reader, (limit, offset), deadline),
        }
    }

    /// [`Self::get_visible_rows_with_limit`]; `TIMED` charges `deadline` a
    /// leaf of the rows read at a time
    #[inline(always)]
    fn rows_with_limit<const TIMED: bool>(
        &self,
        reader: Reader<'_>,
        (limit, offset): (usize, usize),
        deadline: Deadline,
    ) -> crate::core::Result<RowVec> {
        if self.closed.load(Ordering::Acquire) || limit == 0 {
            return Ok(RowVec::new());
        }

        let checker = match self.visibility_checker.as_ref() {
            Some(c) => reader.over(&**c),
            None => return Ok(RowVec::new()),
        };
        let txn_id = reader.txn_id;

        // Clone CowBTree to release read lock early, allowing concurrent commits
        let versions = self.snapshot_versions();

        // Collect with early termination
        // A user-supplied limit can be i64::MAX; only pre-allocate what
        // the store could actually return
        let mut result = RowVec::with_capacity(limit.min(4096));
        let mut skipped = 0usize;
        let mut unpaid = 0usize;
        if TIMED {
            for (ids, chains) in versions.iter_chunks() {
                deadline.charge(DeadlineSite::StorageRead, ids.len())?;
                let bounds = (limit, offset, &mut skipped);
                let into = (&mut result, (deadline, &mut unpaid));
                let leaf = ids.iter().zip(chains);
                if limited_rows_into::<_, true>(leaf, &checker, txn_id, bounds, into)? {
                    break;
                }
            }
        } else {
            let bounds = (limit, offset, &mut skipped);
            let into = (&mut result, (deadline, &mut unpaid));
            limited_rows_into::<_, false>(versions.iter(), &checker, txn_id, bounds, into)?;
        }
        Ok(result)
    }

    /// [`Self::rows_with_limit`] charged, compiled apart so the untimed
    /// loop holds no charge
    #[inline(never)]
    fn rows_with_limit_timed(
        &self,
        reader: Reader<'_>,
        bounds: (usize, usize),
        deadline: Deadline,
    ) -> crate::core::Result<RowVec> {
        self.rows_with_limit::<true>(reader, bounds, deadline)
    }

    /// The row ids visible to `txn_id`, in key order, leaving out the ones
    /// in `exclude` and stopping after `limit` of them; `deadline` is
    /// charged a leaf of the ids read at a time
    pub fn visible_row_ids_excluding(
        &self,
        reader: Reader<'_>,
        exclude: &crate::common::I64Set,
        limit: usize,
        deadline: Deadline,
    ) -> crate::core::Result<Vec<i64>> {
        match deadline.is_none() {
            true => self.ids_excluding::<false>(reader, (exclude, limit), deadline),
            false => self.ids_excluding_timed(reader, (exclude, limit), deadline),
        }
    }

    /// [`Self::visible_row_ids_excluding`]; `TIMED` charges `deadline` a
    /// leaf of the ids read at a time
    #[inline(always)]
    fn ids_excluding<const TIMED: bool>(
        &self,
        reader: Reader<'_>,
        (exclude, limit): (&crate::common::I64Set, usize),
        deadline: Deadline,
    ) -> crate::core::Result<Vec<i64>> {
        if self.closed.load(Ordering::Acquire) || limit == 0 {
            return Ok(Vec::new());
        }
        let checker = match self.visibility_checker.as_ref() {
            Some(c) => reader.over(&**c),
            None => return Ok(Vec::new()),
        };
        let txn_id = reader.txn_id;
        // Read under the lock rather than cloning the tree: the walk stops
        // at the limit, and a full one only reads keys and heads
        let versions = self.versions.read();
        let mut result = Vec::with_capacity(limit.min(4096));
        let keep = (exclude, limit);
        let mut unpaid = 0usize;
        if TIMED {
            for (ids, chains) in versions.iter_chunks() {
                deadline.charge(DeadlineSite::StorageRead, ids.len())?;
                let leaf = ids.iter().zip(chains);
                let into = (&mut result, (deadline, &mut unpaid));
                if ids_excluding_into::<_, true>(leaf, &checker, txn_id, keep, into)? {
                    break;
                }
            }
        } else {
            let into = (&mut result, (deadline, &mut unpaid));
            ids_excluding_into::<_, false>(versions.iter(), &checker, txn_id, keep, into)?;
        }
        Ok(result)
    }

    /// [`Self::ids_excluding`] charged, compiled apart so the untimed loop
    /// holds no charge
    #[inline(never)]
    fn ids_excluding_timed(
        &self,
        reader: Reader<'_>,
        keep: (&crate::common::I64Set, usize),
        deadline: Deadline,
    ) -> crate::core::Result<Vec<i64>> {
        self.ids_excluding::<true>(reader, keep, deadline)
    }

    /// Get visible rows with LIMIT (with early termination).
    ///
    /// Note: Functionally identical to get_visible_rows_with_limit. Kept for API compatibility.
    #[inline]
    pub fn get_visible_rows_with_limit_unordered(
        &self,
        reader: Reader<'_>,
        limit: usize,
        offset: usize,
        deadline: Deadline,
    ) -> crate::core::Result<RowVec> {
        // Delegate to the sorted version
        self.get_visible_rows_with_limit(reader, limit, offset, deadline)
    }

    /// Collect visible rows ordered by row_id (PRIMARY KEY) with efficient OFFSET/LIMIT
    ///
    /// This method uses range iteration to efficiently skip OFFSET rows
    /// without cloning them, providing O(offset + limit) complexity instead of
    /// O(n) for full materialization.
    ///
    /// # Arguments
    /// * `txn_id` - Transaction ID for visibility checks
    /// * `ascending` - If true, iterate from smallest to largest row_id
    /// * `limit` - Maximum number of rows to return
    /// * `offset` - Number of visible rows to skip before collecting
    ///
    /// # Returns
    /// Vector of rows in row_id order, or None if iteration fails
    pub fn collect_rows_pk_ordered(
        &self,
        reader: Reader<'_>,
        ascending: bool,
        limit: usize,
        offset: usize,
    ) -> Option<RowVec> {
        // An untimed read charges nothing, so it raises no error
        self.pk_ordered::<false>(reader, ascending, (limit, offset), Deadline::NONE)
            .unwrap_or_default()
    }

    /// [`Self::collect_rows_pk_ordered`] charging `deadline` each chain it
    /// reads and each run of older versions it passes; compiled apart so
    /// the untimed loop holds no charge
    #[inline(never)]
    pub(crate) fn collect_rows_pk_ordered_charged(
        &self,
        reader: Reader<'_>,
        ascending: bool,
        (limit, offset): (usize, usize),
        deadline: Deadline,
    ) -> crate::core::Result<Option<RowVec>> {
        self.pk_ordered::<true>(reader, ascending, (limit, offset), deadline)
    }

    /// [`Self::collect_rows_pk_ordered`]; `TIMED` charges `deadline` a run
    /// of the chains and older versions read
    #[inline(always)]
    fn pk_ordered<const TIMED: bool>(
        &self,
        reader: Reader<'_>,
        ascending: bool,
        (limit, offset): (usize, usize),
        deadline: Deadline,
    ) -> crate::core::Result<Option<RowVec>> {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::note_read("vs.collect_rows_pk_ordered");
        if self.closed.load(Ordering::Acquire) || limit == 0 {
            return Ok(Some(RowVec::new()));
        }

        let checker = match self.visibility_checker.as_ref() {
            Some(c) => reader.over(&**c),
            None => return Ok(Some(RowVec::new())),
        };
        let txn_id = reader.txn_id;

        // Clone CowBTree to release read lock early, allowing concurrent commits
        let versions = self.snapshot_versions();

        // Collect with offset/limit
        // Cap capacity to avoid overflow when limit is usize::MAX
        let capacity = limit.min(versions.len()).min(10_000);
        let mut result = RowVec::with_capacity(capacity);
        let mut skipped = 0usize;
        let mut unpaid = 0usize;

        if ascending {
            // Forward iteration with early termination
            for (row_id, chain) in versions.iter() {
                // Inline visibility check
                let mut current: Option<&VersionChainEntry> = Some(chain);
                while let Some(entry) = current {
                    if TIMED {
                        deadline.charge_one(DeadlineSite::StorageRead, &mut unpaid)?;
                    }
                    if checker.is_visible(entry.version.txn_id, txn_id) {
                        if entry.version.deleted_at_txn_id == 0
                            || !checker.is_visible(entry.version.deleted_at_txn_id, txn_id)
                        {
                            // Found visible entry
                            if skipped < offset {
                                skipped += 1;
                            } else {
                                result.push((*row_id, entry.version.data.clone()));
                                if result.len() >= limit {
                                    return Ok(Some(result));
                                }
                            }
                        }
                        break;
                    }
                    current = entry.prev.as_ref().map(|b| b.as_ref());
                }
            }
        } else {
            // Reverse iteration with early termination: O(limit + offset) instead of O(n)
            for (&row_id, chain) in versions.iter_rev() {
                let mut current: Option<&VersionChainEntry> = Some(chain);
                while let Some(entry) = current {
                    if TIMED {
                        deadline.charge_one(DeadlineSite::StorageRead, &mut unpaid)?;
                    }
                    if checker.is_visible(entry.version.txn_id, txn_id) {
                        if entry.version.deleted_at_txn_id == 0
                            || !checker.is_visible(entry.version.deleted_at_txn_id, txn_id)
                        {
                            if skipped < offset {
                                skipped += 1;
                            } else {
                                result.push((row_id, entry.version.data.clone()));
                                if result.len() >= limit {
                                    return Ok(Some(result));
                                }
                            }
                        }
                        break;
                    }
                    current = entry.prev.as_ref().map(|b| b.as_ref());
                }
            }
        }

        Ok(Some(result))
    }

    /// Collect visible rows using keyset pagination (WHERE id > X ORDER BY id LIMIT Y)
    ///
    /// This method uses range iteration starting from a specific row_id,
    /// providing O(limit) complexity instead of O(n) for full table scans.
    ///
    /// # Arguments
    /// * `txn_id` - Transaction ID for visibility checks
    /// * `start_after_row_id` - Start iteration after this row_id (exclusive, for id > X)
    /// * `start_from_row_id` - Start iteration from this row_id (inclusive, for id >= X)
    /// * `ascending` - If true, iterate from smallest to largest row_id
    /// * `limit` - Maximum number of rows to return
    ///
    /// # Returns
    /// RowVec of (row_id, row) pairs in row_id order
    pub fn collect_rows_keyset(
        &self,
        reader: Reader<'_>,
        start_after_row_id: Option<i64>,
        start_from_row_id: Option<i64>,
        ascending: bool,
        limit: usize,
        deadline: Deadline,
    ) -> crate::core::Result<RowVec> {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::note_read("vs.collect_rows_keyset");
        if self.closed.load(Ordering::Acquire) || limit == 0 {
            return Ok(RowVec::new());
        }

        let checker = match self.visibility_checker.as_ref() {
            Some(c) => reader.over(&**c),
            None => return Ok(RowVec::new()),
        };
        let txn_id = reader.txn_id;

        // Clone CowBTree to release read lock early, allowing concurrent commits
        let versions = self.snapshot_versions();

        // Helper to find visible version and get row data
        let find_visible_row =
            |chain: &VersionChainEntry, unpaid: &mut usize| -> crate::core::Result<Option<Row>> {
                let mut current: Option<&VersionChainEntry> = Some(chain);
                while let Some(e) = current {
                    let version_txn_id = e.version.txn_id;
                    let deleted_at_txn_id = e.version.deleted_at_txn_id;

                    if checker.is_visible(version_txn_id, txn_id) {
                        if deleted_at_txn_id != 0 && checker.is_visible(deleted_at_txn_id, txn_id) {
                            break; // Row is deleted
                        }

                        return Ok(Some(e.version.data.clone()));
                    }
                    current = e.prev.as_ref().map(|b| b.as_ref());
                    // Each older version read counts as an entry
                    *unpaid += 1;
                    if *unpaid == CHARGE_BEAT {
                        *unpaid = 0;
                        deadline.charge(DeadlineSite::StorageRead, CHARGE_BEAT)?;
                    }
                }
                Ok(None)
            };

        // Determine range bounds
        let start_bound = if let Some(after_id) = start_after_row_id {
            std::ops::Bound::Excluded(after_id)
        } else if let Some(from_id) = start_from_row_id {
            std::ops::Bound::Included(from_id)
        } else {
            std::ops::Bound::Unbounded
        };

        // Collect with early termination
        // A user-supplied limit can be i64::MAX; only pre-allocate what
        // the store could actually return
        let mut result = RowVec::with_capacity(limit.min(4096));
        // Entries no snapshot sees are walked past uncounted by the limit
        let mut unpaid = 0;

        if ascending {
            for (&row_id, chain) in versions.range((start_bound, std::ops::Bound::Unbounded::<i64>))
            {
                unpaid += 1;
                if unpaid == CHARGE_BEAT {
                    unpaid = 0;
                    deadline.charge(DeadlineSite::StorageRead, CHARGE_BEAT)?;
                }
                if let Some(row_data) = find_visible_row(chain, &mut unpaid)? {
                    result.push((row_id, row_data));
                    if result.len() >= limit {
                        break;
                    }
                }
            }
        } else {
            // Reverse range iteration with early termination: O(limit) instead of O(n)
            for (&row_id, chain) in
                versions.range_rev((start_bound, std::ops::Bound::Unbounded::<i64>))
            {
                unpaid += 1;
                if unpaid == CHARGE_BEAT {
                    unpaid = 0;
                    deadline.charge(DeadlineSite::StorageRead, CHARGE_BEAT)?;
                }
                if let Some(row_data) = find_visible_row(chain, &mut unpaid)? {
                    result.push((row_id, row_data));
                    if result.len() >= limit {
                        break;
                    }
                }
            }
        }
        deadline.charge(DeadlineSite::StorageRead, unpaid)?;

        Ok(result)
    }

    /// Get all visible rows with filter applied during collection
    /// This saves memory by not allocating space for non-matching rows
    ///
    /// # Performance
    ///
    /// The filter expression is compiled into a `CompiledFilter` at the start
    /// to eliminate virtual dispatch overhead in the hot loop. This provides
    /// ~3-5x speedup for filter-heavy queries.
    pub fn get_all_visible_rows_filtered(
        &self,
        reader: Reader<'_>,
        filter: &dyn crate::storage::expression::Expression,
        deadline: Deadline,
    ) -> crate::core::Result<RowVec> {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::note_read("vs.get_all_visible_rows_filtered");
        if self.closed.load(Ordering::Acquire) {
            return Ok(RowVec::new());
        }

        let checker = match self.visibility_checker.as_ref() {
            Some(c) => reader.over(&**c),
            None => return Ok(RowVec::new()),
        };
        let txn_id = reader.txn_id;

        // Compile the filter once at the start for ~3-5x speedup in hot loop
        // CompiledFilter eliminates virtual dispatch via enum-based specialization
        let schema = self.schema.read();
        let compiled_filter = CompiledFilter::compile(filter, &schema);
        drop(schema); // Release lock early
        let fully = compiled_filter.is_fully_compiled();
        let fallible = !fully && filter.can_fail();
        let matches_row =
            |row: &Row| compiled_passes(filter, fallible, &compiled_filter, fully, row);

        // Clone CowBTree to release read lock early, allowing concurrent commits
        let versions = self.snapshot_versions();

        // Single-pass: read, filter, and collect in one loop
        let mut result = RowVec::with_capacity(versions.len() / 4);
        let keep = |row_id, row: &Row| {
            if matches_row(row)? {
                result.push((row_id, row.clone()));
            }
            Ok(())
        };
        match deadline.is_none() {
            true => visit_visible(versions.iter_chunks(), &checker, txn_id, keep)?,
            false => visit_timed(versions.iter_chunks(), &checker, txn_id, deadline, keep)?,
        }
        Ok(result)
    }

    /// The rows a scan reads a leaf at a time, taken now; None when the
    /// store reads no row
    pub(crate) fn hot_rows(self: &Arc<Self>) -> Option<HotRows> {
        if self.closed.load(Ordering::Acquire) || self.visibility_checker.is_none() {
            return None;
        }
        let versions = self.snapshot_versions();
        Some(HotRows {
            store: Arc::clone(self),
            leaves: versions.leaves(),
            last: (0, false),
            held: versions.len(),
        })
    }

    /// The rows of `ids`, read later from the root taken now
    pub(crate) fn hot_ids(self: &Arc<Self>, ids: crate::core::RowIdVec) -> Option<HotIds> {
        if self.closed.load(Ordering::Acquire) || self.visibility_checker.is_none() {
            return None;
        }
        Some(HotIds {
            store: Arc::clone(self),
            root: self.snapshot_versions(),
            ids,
            at: 0,
            unpaid: 0,
        })
    }

    /// Iterate visible rows matching a filter with early termination via callback.
    ///
    /// Calls `callback(row_id, row_data)` for each matching row. The callback
    /// returns `true` to continue or `false` to stop iteration.
    /// This avoids materializing all matching rows into a Vec. A row `hidden`
    /// names is left out, before a filter that can fail is asked of it.
    /// `deadline` is charged a leaf of the rows read at a time.
    pub fn for_each_visible_filtered<F>(
        &self,
        reader: Reader<'_>,
        filter: &dyn crate::storage::expression::Expression,
        hidden: impl Fn(i64) -> bool,
        deadline: Deadline,
        callback: F,
    ) -> crate::core::Result<()>
    where
        F: FnMut(i64, Row) -> bool,
    {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::note_read("vs.for_each_visible_filtered");
        match deadline.is_none() {
            true => self.filtered_each::<false>(reader, filter, hidden, deadline, callback),
            false => self.filtered_each_timed(reader, filter, hidden, deadline, callback),
        }
    }

    /// [`Self::for_each_visible_filtered`]; `TIMED` charges `deadline` a
    /// leaf of the rows read at a time
    #[inline(always)]
    fn filtered_each<const TIMED: bool>(
        &self,
        reader: Reader<'_>,
        filter: &dyn crate::storage::expression::Expression,
        hidden: impl Fn(i64) -> bool,
        deadline: Deadline,
        mut callback: impl FnMut(i64, Row) -> bool,
    ) -> crate::core::Result<()> {
        if self.closed.load(Ordering::Acquire) {
            return Ok(());
        }

        let checker = match self.visibility_checker.as_ref() {
            Some(c) => reader.over(&**c),
            None => return Ok(()),
        };
        let txn_id = reader.txn_id;

        let schema = self.schema.read();
        let compiled_filter = CompiledFilter::compile(filter, &schema);
        drop(schema);
        let fully = compiled_filter.is_fully_compiled();
        let fallible = !fully && filter.can_fail();
        let matches_row =
            |row: &Row| compiled_passes(filter, fallible, &compiled_filter, fully, row);

        let versions = self.snapshot_versions();
        let keep = (&matches_row, fallible, &hidden);
        let mut unpaid = 0usize;
        if TIMED {
            for (ids, chains) in versions.iter_chunks() {
                deadline.charge(DeadlineSite::StorageRead, ids.len())?;
                let leaf = ids.iter().zip(chains);
                let each = (&mut callback, (deadline, &mut unpaid));
                if !filtered_each_of::<_, true>(leaf, &checker, txn_id, keep, each)? {
                    break;
                }
            }
        } else {
            let each = (&mut callback, (deadline, &mut unpaid));
            filtered_each_of::<_, false>(versions.iter(), &checker, txn_id, keep, each)?;
        }
        Ok(())
    }

    /// [`Self::filtered_each`] charged, compiled apart so the untimed loop
    /// holds no charge
    #[inline(never)]
    fn filtered_each_timed(
        &self,
        reader: Reader<'_>,
        filter: &dyn crate::storage::expression::Expression,
        hidden: impl Fn(i64) -> bool,
        deadline: Deadline,
        callback: impl FnMut(i64, Row) -> bool,
    ) -> crate::core::Result<()> {
        self.filtered_each::<true>(reader, filter, hidden, deadline, callback)
    }

    /// Get visible rows with filter, limit and offset applied at the storage layer.
    ///
    /// # True Early Termination
    /// Iteration is ordered. After collecting `limit` matching rows
    /// (after skipping `offset`), we can stop iterating.
    ///
    /// # Arguments
    /// * `txn_id` - Transaction ID for visibility check
    /// * `filter` - Expression filter to apply to rows
    /// * `limit` - Maximum number of matching rows to return
    /// * `offset` - Number of matching rows to skip before collecting
    /// * `deadline` - Charged a leaf of the rows read at a time
    pub fn get_visible_rows_filtered_with_limit(
        &self,
        reader: Reader<'_>,
        filter: &dyn crate::storage::expression::Expression,
        limit: usize,
        offset: usize,
        deadline: Deadline,
    ) -> crate::core::Result<RowVec> {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::note_read("vs.get_visible_rows_filtered_with_limit");
        let bounds = (limit, offset);
        match deadline.is_none() {
            true => self.filtered_with_limit::<false>(reader, filter, bounds, deadline),
            false => self.filtered_with_limit_timed(reader, filter, bounds, deadline),
        }
    }

    /// [`Self::get_visible_rows_filtered_with_limit`]; `TIMED` charges
    /// `deadline` a leaf of the rows read at a time
    #[inline(always)]
    fn filtered_with_limit<const TIMED: bool>(
        &self,
        reader: Reader<'_>,
        filter: &dyn crate::storage::expression::Expression,
        (limit, offset): (usize, usize),
        deadline: Deadline,
    ) -> crate::core::Result<RowVec> {
        if self.closed.load(Ordering::Acquire) || limit == 0 {
            return Ok(RowVec::new());
        }

        let checker = match self.visibility_checker.as_ref() {
            Some(c) => reader.over(&**c),
            None => return Ok(RowVec::new()),
        };
        let txn_id = reader.txn_id;

        // Compile the filter once at the start
        let schema = self.schema.read();
        let compiled_filter = CompiledFilter::compile(filter, &schema);
        drop(schema);
        let fully = compiled_filter.is_fully_compiled();
        let fallible = !fully && filter.can_fail();
        let matches_row =
            |row: &Row| compiled_passes(filter, fallible, &compiled_filter, fully, row);

        // Clone CowBTree to release read lock early, allowing concurrent commits
        let versions = self.snapshot_versions();

        // Collect with offset/limit and early termination
        // A user-supplied limit can be i64::MAX; only pre-allocate what
        // the store could actually return
        let mut result = RowVec::with_capacity(limit.min(4096));
        let mut skipped = 0usize;
        let mut unpaid = 0usize;
        if TIMED {
            for (ids, chains) in versions.iter_chunks() {
                deadline.charge(DeadlineSite::StorageRead, ids.len())?;
                let rows = ids.iter().zip(chains);
                let bounds = (limit, offset, &mut skipped);
                let into = (&mut result, (deadline, &mut unpaid));
                if limited_matches_into::<_, true>(
                    rows,
                    &checker,
                    txn_id,
                    &matches_row,
                    bounds,
                    into,
                )? {
                    break;
                }
            }
        } else {
            let rows = versions.iter();
            let bounds = (limit, offset, &mut skipped);
            let into = (&mut result, (deadline, &mut unpaid));
            limited_matches_into::<_, false>(rows, &checker, txn_id, &matches_row, bounds, into)?;
        }
        Ok(result)
    }

    /// [`Self::filtered_with_limit`] charged, compiled apart so the untimed
    /// loop holds no charge
    #[inline(never)]
    fn filtered_with_limit_timed(
        &self,
        reader: Reader<'_>,
        filter: &dyn crate::storage::expression::Expression,
        bounds: (usize, usize),
        deadline: Deadline,
    ) -> crate::core::Result<RowVec> {
        self.filtered_with_limit::<true>(reader, filter, bounds, deadline)
    }

    /// Get visible rows with filter and LIMIT (with early termination).
    ///
    /// Note: Functionally identical to get_visible_rows_filtered_with_limit. Kept for API compatibility.
    #[inline]
    pub fn get_visible_rows_filtered_with_limit_unordered(
        &self,
        reader: Reader<'_>,
        filter: &dyn crate::storage::expression::Expression,
        limit: usize,
        offset: usize,
        deadline: Deadline,
    ) -> crate::core::Result<RowVec> {
        // Delegate to the sorted version
        self.get_visible_rows_filtered_with_limit(reader, filter, limit, offset, deadline)
    }
}
