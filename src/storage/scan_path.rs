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

use std::sync::atomic::{AtomicU32, Ordering};

/// Every read a statement's scan takes of its table, and the thread pool
/// judging its WHERE on the rows read. Each notes, under test-failpoints,
/// that it read them, for the equivalence test against recorded answers,
/// and for an EXPLAIN ANALYZE run
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScanPath {
    /// Every row of the table's in-memory store, as the store read them
    Seq,
    /// The rows the keys or an index plan name, where the store took the plan
    Index,
    /// The rows read judged by the WHERE on the thread pool
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    ParallelFilter,
    /// The rows an index plan names, each read as the reader asks for it
    IndexStreamed,
    /// The rows of an index's range walked in chunks until a LIMIT is read
    IndexWalked,
}

impl ScanPath {
    #[inline]
    pub(crate) fn taken(self) {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::scan_path_taken(self as usize);
        crate::common::path_trace::note("scan", self.name());
    }

    pub(crate) const fn name(self) -> &'static str {
        match self {
            ScanPath::Seq => "seq",
            ScanPath::Index => "index",
            ScanPath::ParallelFilter => "parallel_filter",
            ScanPath::IndexStreamed => "index_streamed",
            ScanPath::IndexWalked => "index_walked",
        }
    }
}

#[cfg(any(test, feature = "test-failpoints"))]
impl ScanPath {
    pub(crate) const ALL: [ScanPath; 5] = [
        ScanPath::Seq,
        ScanPath::Index,
        ScanPath::ParallelFilter,
        ScanPath::IndexStreamed,
        ScanPath::IndexWalked,
    ];
}

/// What a storage aggregate leaves unread because a zone map shows that
/// every row passes a condition of the WHERE. Noted as [`ScanPath`] is
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ProofPath {
    /// A condition every row of a volume passes, tested on none of them
    Condition,
    /// The rows of a volume with no condition left, answered by its statistics
    Statistics,
}

impl ProofPath {
    pub(crate) const ALL: [ProofPath; 2] = [ProofPath::Condition, ProofPath::Statistics];

    /// Marks the path in `taken`, which the volumes of a read share
    #[inline]
    pub(crate) fn took(self, taken: &AtomicU32) {
        taken.fetch_or(1 << self as u32, Ordering::Relaxed);
    }

    /// Notes the paths marked in `taken`, on the statement's own thread
    #[inline]
    pub(crate) fn note(taken: &AtomicU32) {
        let taken = taken.load(Ordering::Relaxed);
        if taken != 0 {
            Self::note_marked(taken);
        }
    }

    fn note_marked(taken: u32) {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::proof_paths_marked(taken);
        for path in Self::ALL {
            if taken & (1 << path as u32) != 0 {
                crate::common::path_trace::note("volume", path.name());
            }
        }
    }

    pub(crate) const fn name(self) -> &'static str {
        match self {
            ProofPath::Condition => "condition_proved",
            ProofPath::Statistics => "statistics",
        }
    }
}
