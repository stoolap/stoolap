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

//! A call's deadline and the loops that charge their work against it

use std::cell::Cell;
use std::time::Duration;

use crate::common::time_compat::Instant;
use crate::core::Result;

/// Units of work a thread does between two reads of the clock
pub(crate) const CHARGE_BEAT: usize = 4096;

thread_local! {
    /// Units this thread charges against one deadline before it reads the
    /// clock again; nested loops of that deadline draw from it as one, and
    /// a charge against another deadline reads the clock first
    static BEAT: Cell<(usize, Option<Instant>)> = const { Cell::new((0, None)) };
}

/// A loop that charges its work against the call's deadline, by name, so
/// a test can stop a statement at each one
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeadlineSite {
    /// A prepared statement's scan of its rows
    Scan,
    /// A grouped statement's keys computed over each row its run returns
    LateKeys,
    /// A subquery block's run and its scan
    Block,
    /// A join's rows the general path judges as it streams them
    JoinedRows,
    /// A join read in parts
    JoinParts,
    /// A streamed result's rows as the caller reads them
    Result,
    /// An ordered walk of an index
    IndexWalk,
    /// An INSERT's rows, as it writes each
    Insert,
    /// An UPDATE's rows, as it computes each new row
    Update,
    /// A DELETE's rows, as it judges each
    Delete,
    /// The child rows a foreign key action reads or writes
    ForeignKey,
    /// A COPY's rows, as it reads each from its file
    Copy,
    /// A hash join's build rows, probe rows and candidate pairs
    HashJoin,
    /// A nested loop join's rows and the pairs it judges
    NestedLoop,
    /// An index join's outer rows and the inner rows each probe finds
    IndexProbe,
    /// A hash join's rows built and probed on worker threads
    ParallelJoin,
    /// The rows an ORDER BY reads, and their count before each sort
    Sort,
    /// A window function's rows and partitions
    Window,
    /// The rows a UNION, INTERSECT or EXCEPT reads
    SetOp,
    /// A recursive CTE's working rows, at each iteration
    RecursiveCte,
    /// The rows a table-valued function makes, as they are read
    Tvf,
    /// The rows an aggregation folds into groups and the groups it reads
    Aggregate,
    /// The rows a storage DELETE judges, hot and sealed
    StorageDelete,
    /// The rows a storage UPDATE judges, hot and sealed
    StorageUpdate,
    /// The rows a storage read hands a statement, hot and sealed
    StorageRead,
    /// The rows a storage aggregate folds, hot and sealed
    StorageAggregate,
    /// The rows ANALYZE folds into zone maps, its sample and its statistics
    Analyze,
}

impl DeadlineSite {
    /// Every site, which a test stops a statement at in turn
    pub const ALL: [DeadlineSite; 27] = [
        DeadlineSite::Scan,
        DeadlineSite::LateKeys,
        DeadlineSite::Block,
        DeadlineSite::JoinedRows,
        DeadlineSite::JoinParts,
        DeadlineSite::Result,
        DeadlineSite::IndexWalk,
        DeadlineSite::Insert,
        DeadlineSite::Update,
        DeadlineSite::Delete,
        DeadlineSite::ForeignKey,
        DeadlineSite::Copy,
        DeadlineSite::HashJoin,
        DeadlineSite::NestedLoop,
        DeadlineSite::IndexProbe,
        DeadlineSite::ParallelJoin,
        DeadlineSite::Sort,
        DeadlineSite::Window,
        DeadlineSite::SetOp,
        DeadlineSite::RecursiveCte,
        DeadlineSite::Tvf,
        DeadlineSite::Aggregate,
        DeadlineSite::StorageDelete,
        DeadlineSite::StorageUpdate,
        DeadlineSite::StorageRead,
        DeadlineSite::StorageAggregate,
        DeadlineSite::Analyze,
    ];
}

/// The instant past which a call's statements stop, copied into every
/// context and result of the call; None runs them to their end
#[derive(Clone, Copy, Debug, Default)]
pub struct Deadline(Option<Instant>);

impl Deadline {
    /// No deadline: the work runs to its end
    pub const NONE: Self = Self(None);

    /// Stop past `at`; None never stops
    pub(crate) fn at(at: Option<Instant>) -> Self {
        Self(at)
    }

    /// `timeout_ms` from now; 0 sets none
    pub(crate) fn after_ms(timeout_ms: u64) -> Self {
        Self((timeout_ms > 0).then(|| Instant::now() + Duration::from_millis(timeout_ms)))
    }

    /// The instant past which the statements stop, if any
    pub(crate) fn instant(self) -> Option<Instant> {
        self.0
    }

    /// Whether the work runs to its end, so a loop can leave out its charges
    #[inline(always)]
    pub(crate) fn is_none(self) -> bool {
        self.0.is_none()
    }

    /// Count `units` of work at `site`; the clock is read when the thread's
    /// beat runs out, and at every charge once the deadline has passed
    #[inline]
    pub fn charge(self, site: DeadlineSite, units: usize) -> Result<()> {
        match self.0 {
            None => Ok(()),
            Some(at) => charge_until(at, site, units),
        }
    }

    /// Count one unit of work into `unpaid`, charging `site` each run of
    /// [`CHARGE_BEAT`] units
    #[inline(always)]
    pub(crate) fn charge_one(self, site: DeadlineSite, unpaid: &mut usize) -> Result<()> {
        *unpaid += 1;
        if *unpaid == CHARGE_BEAT {
            *unpaid = 0;
            return self.charge(site, CHARGE_BEAT);
        }
        Ok(())
    }

    /// Fail when the deadline has passed, reading the clock now
    pub fn check(self) -> Result<()> {
        match self.0 {
            None => Ok(()),
            Some(at) => passed(at, None),
        }
    }
}

#[inline(never)]
fn charge_until(at: Instant, site: DeadlineSite, units: usize) -> Result<()> {
    let (left, owner) = BEAT.with(Cell::get);
    #[cfg(feature = "test-failpoints")]
    let left = match crate::common::failpoints::deadline_forced() {
        true => 0,
        false => left,
    };
    if left > units && owner == Some(at) {
        BEAT.with(|cell| cell.set((left - units, owner)));
        return Ok(());
    }
    BEAT.with(|cell| cell.set((0, None)));
    passed(at, Some(site))?;
    BEAT.with(|cell| cell.set((CHARGE_BEAT, Some(at))));
    Ok(())
}

/// QueryCancelled once `at` is past, read at `site` or at a statement's step
fn passed(at: Instant, site: Option<DeadlineSite>) -> Result<()> {
    #[cfg(feature = "test-failpoints")]
    if crate::common::failpoints::deadline_passed_at(site) {
        return Err(crate::core::Error::QueryCancelled);
    }
    #[cfg(not(feature = "test-failpoints"))]
    let _ = site;
    match Instant::now() >= at {
        true => Err(crate::core::Error::QueryCancelled),
        false => Ok(()),
    }
}
