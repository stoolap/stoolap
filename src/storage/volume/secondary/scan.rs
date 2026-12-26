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

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use super::reader::{IndexFile, Reader};
#[cfg(feature = "test-failpoints")]
use super::refused;
use super::{KEYS_PER_PAGE, PAGE_BYTES, POSITIONS_PER_PAGE, POS_ENTRY};

// =============================================================================
// The query path's side of the contract: what a reader counts, and the
// walk a scanner carries
// =============================================================================

/// Counters of the reads through side files, for `PRAGMA INDEX_READ_STATS`
/// and the tests; process-wide.
pub struct ReadCounters {
    /// Volumes whose side file answered a probe (an empty answer included)
    pub probes: AtomicU64,
    /// Probes whose answer was empty, so the volume was not read at all
    pub misses: AtomicU64,
    /// Candidate positions the probes named
    pub candidates: AtomicU64,
    /// Rows produced from candidates, after every visibility rule
    pub rows: AtomicU64,
    /// Windows walked
    pub windows: AtomicU64,
    /// Volumes served by the scan because the working reservation was refused
    pub refused: AtomicU64,
    /// Volumes served by the scan because no side file column stands for
    /// the index (none attached, or another identity)
    pub ineligible: AtomicU64,
    /// Volumes served by the scan because the candidates were too many
    pub cost_scans: AtomicU64,
    /// Small volumes served by the scan because their pages are not
    /// resident and the cache has no room for them without an eviction
    pub page_scans: AtomicU64,
    /// Metadata-only volumes reloaded because a probe had candidates
    pub reloads: AtomicU64,
}

pub static READS: ReadCounters = ReadCounters {
    probes: AtomicU64::new(0),
    misses: AtomicU64::new(0),
    candidates: AtomicU64::new(0),
    rows: AtomicU64::new(0),
    windows: AtomicU64::new(0),
    refused: AtomicU64::new(0),
    ineligible: AtomicU64::new(0),
    cost_scans: AtomicU64::new(0),
    page_scans: AtomicU64::new(0),
    reloads: AtomicU64::new(0),
};

thread_local! {
    /// The counts of a read whose decisions may yet be left to another read
    static HELD_READS: std::cell::Cell<Option<[u64; 10]>> = const { std::cell::Cell::new(None) };
}

/// This thread's counts held back from [`READS`] while it lives: released
/// into them when the read it counts answers, dropped when the read leaves
/// its decisions to one that asks again, so each decision counts once
pub(crate) struct HeldReads {
    #[cfg(feature = "test-failpoints")]
    decisions: (usize, usize),
}

impl HeldReads {
    pub(crate) fn new() -> Self {
        HELD_READS.with(|held| held.set(Some([0; 10])));
        Self {
            #[cfg(feature = "test-failpoints")]
            decisions: crate::storage::failpoints::volume::side_decisions(),
        }
    }

    /// Counts what the read held back, and `rows` as the rows it answered
    /// by the side files
    pub(crate) fn release(self, rows: u64) {
        let mut counts = HELD_READS.with(|held| held.take()).unwrap_or_default();
        counts[ROWS_AT] = rows;
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::index_reads_counted(counts);
        for (counter, by) in READS.counters().into_iter().zip(counts) {
            if by > 0 {
                counter.fetch_add(by, Ordering::Relaxed);
            }
        }
        std::mem::forget(self);
    }
}

impl Drop for HeldReads {
    fn drop(&mut self) {
        HELD_READS.with(|held| held.set(None));
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::set_side_decisions(self.decisions);
    }
}

/// Where `rows` and `reloads` sit in [`ReadCounters::counters`]
const ROWS_AT: usize = 3;
const RELOADS_AT: usize = 9;

impl ReadCounters {
    /// Counts `by` on `counter`. A held read counts its rows as it is
    /// released, not the ones its probe names
    pub fn count(&self, counter: &AtomicU64, by: u64) {
        let held = HELD_READS.with(|held| {
            let mut counts = held.get()?;
            let at = self
                .counters()
                .iter()
                .position(|c| std::ptr::eq(*c, counter))?;
            if at != ROWS_AT {
                counts[at] += by;
            }
            held.set(Some(counts));
            Some(())
        });
        if held.is_none() {
            counter.fetch_add(by, Ordering::Relaxed);
            #[cfg(feature = "test-failpoints")]
            if let Some(at) = self
                .counters()
                .iter()
                .position(|c| std::ptr::eq(*c, counter))
            {
                let mut counts = [0; 10];
                counts[at] = by;
                crate::storage::failpoints::volume::index_reads_counted(counts);
            }
        }
    }

    /// A volume file a held read loaded; nothing when no read is held
    pub(crate) fn count_held_reload(&self) {
        HELD_READS.with(|held| {
            if let Some(mut counts) = held.get() {
                counts[RELOADS_AT] += 1;
                held.set(Some(counts));
            }
        });
    }

    fn counters(&self) -> [&AtomicU64; 10] {
        [
            &self.probes,
            &self.misses,
            &self.candidates,
            &self.rows,
            &self.windows,
            &self.refused,
            &self.ineligible,
            &self.cost_scans,
            &self.page_scans,
            &self.reloads,
        ]
    }

    /// The counters by name, in a fixed order
    pub fn snapshot(&self) -> [(&'static str, u64); 10] {
        [
            ("probes", self.probes.load(Ordering::Relaxed)),
            ("misses", self.misses.load(Ordering::Relaxed)),
            ("candidates", self.candidates.load(Ordering::Relaxed)),
            ("rows", self.rows.load(Ordering::Relaxed)),
            ("windows", self.windows.load(Ordering::Relaxed)),
            ("refused", self.refused.load(Ordering::Relaxed)),
            ("ineligible", self.ineligible.load(Ordering::Relaxed)),
            ("cost_scans", self.cost_scans.load(Ordering::Relaxed)),
            ("page_scans", self.page_scans.load(Ordering::Relaxed)),
            ("reloads", self.reloads.load(Ordering::Relaxed)),
        ]
    }
}

/// Positions a side file walk yields per window
pub const SIDE_WINDOW: usize = 4096;

/// A reader's working reservation for a window: the window, a raw page and
/// the parsed key and position pages
pub fn reader_bytes(window: usize) -> usize {
    window.max(1) * POS_ENTRY
        + PAGE_BYTES
        + KEYS_PER_PAGE * (std::mem::size_of::<i64>() + std::mem::size_of::<u64>())
        + POSITIONS_PER_PAGE * std::mem::size_of::<u32>()
}

/// A walk decided for a volume: the side file, the identity of the entry
/// and the position index range the probe found. The reader and its
/// working reservation are taken when the walk starts (`walk`), not when
/// the decision is made, so volumes waiting their turn hold nothing.
pub struct SidePlan {
    file: Arc<IndexFile>,
    identity: u64,
    range: (u64, u64),
}

impl SidePlan {
    pub fn new(file: Arc<IndexFile>, identity: u64, range: (u64, u64)) -> Self {
        Self {
            file,
            identity,
            range,
        }
    }

    /// Candidates the walk will name
    pub fn candidates(&self) -> u64 {
        self.range.1 - self.range.0
    }

    /// Starts the walk: takes the reader's working reservation now. Refused
    /// (`is_refused`), the volume goes through the scan.
    pub fn walk(&self, window: usize) -> std::io::Result<SideWalk> {
        #[cfg(feature = "test-failpoints")]
        if crate::storage::failpoints::volume::side_walk_refused() {
            return Err(refused("a side walk's reader, by the test"));
        }
        let mut reader = self.file.reader(self.identity, window)?;
        reader.walk(self.range);
        Ok(SideWalk { reader, at: 0 })
    }
}

/// The positions a reader's walk names, taken one at a time by a scanner
/// or a collect loop from the reader's own window: windows are pulled as
/// they are consumed, so a LIMIT that is satisfied early leaves the later
/// windows unread, and nothing is copied out of the reservation.
pub struct SideWalk {
    reader: Reader,
    at: usize,
}

impl SideWalk {
    /// The next candidate position, None at the end; a page that fails to
    /// read is the walk's error and the walk stays where it was
    pub fn next_position(&mut self) -> std::io::Result<Option<usize>> {
        if self.at >= self.reader.window().len() {
            match self.reader.next_window() {
                Ok(Some(window)) if !window.is_empty() => {
                    self.at = 0;
                    READS.count(&READS.windows, 1);
                }
                Ok(_) => return Ok(None),
                Err(error) => {
                    // The reader's window is empty now; so is this one
                    self.at = 0;
                    return Err(error);
                }
            }
        }
        let position = self.reader.window()[self.at] as usize;
        self.at += 1;
        Ok(Some(position))
    }

    /// Candidates left, including the current window's rest
    #[cfg(test)]
    pub fn remaining(&self) -> u64 {
        self.reader.remaining() + (self.reader.window().len() - self.at) as u64
    }
}
