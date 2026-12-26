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

//! The heap entries of a graph search, and the buffers it reuses between calls.

use std::collections::BinaryHeap;

// ─────────────────────────────────────────────────────────────
// Heap helpers for HNSW search
// ─────────────────────────────────────────────────────────────

/// Max-heap entry (farthest first — for pruning the result set)
pub(super) struct MaxEntry {
    pub(super) distance: f32,
    pub(super) node: u32,
}

impl PartialEq for MaxEntry {
    fn eq(&self, other: &Self) -> bool {
        self.distance == other.distance
    }
}
impl Eq for MaxEntry {}
impl PartialOrd for MaxEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MaxEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.distance.total_cmp(&other.distance)
    }
}

/// Min-heap entry (closest first — for candidate exploration)
pub(super) struct MinEntry {
    pub(super) distance: f32,
    pub(super) node: u32,
}

impl PartialEq for MinEntry {
    fn eq(&self, other: &Self) -> bool {
        self.distance == other.distance
    }
}
impl Eq for MinEntry {}
impl PartialOrd for MinEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MinEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Reversed for min-heap behavior in BinaryHeap (which is max-heap)
        other.distance.total_cmp(&self.distance)
    }
}

/// Reusable scratch buffers for search_layer to avoid per-call allocations.
/// Uses a bitset for visited tracking — 1 bit per node (32x smaller than u32 generation
/// array) keeps the working set in L1 cache for dramatically fewer cache misses.
pub(super) struct SearchScratch {
    /// Bitset for visited nodes: bit N = node N has been visited this call
    pub(super) visited: Vec<u64>,
    /// Reusable min-heap for candidate exploration
    pub(super) candidates: BinaryHeap<MinEntry>,
    /// Reusable max-heap for result pruning
    pub(super) result: BinaryHeap<MaxEntry>,
}

impl SearchScratch {
    pub(super) fn new() -> Self {
        Self {
            visited: Vec::new(),
            candidates: BinaryHeap::new(),
            result: BinaryHeap::new(),
        }
    }

    /// Prepare for a new search_layer call. Grows bitset if needed, clears visited bits.
    #[inline]
    pub(super) fn reset(&mut self, node_count: usize) {
        let words = (node_count + 63) >> 6;
        if self.visited.len() < words {
            self.visited.resize(words, 0);
        } else {
            // Clear only the portion we need — memset is fast for L1-sized data
            // (12.5KB for 100K nodes, ~200ns to clear)
            self.visited[..words].fill(0);
        }
        self.candidates.clear();
        self.result.clear();
    }
}

/// Reusable scratch buffers for query-time search_layer calls.
/// Uses bitset for visited tracking (1 bit/node) — 32x smaller than FxHashSet,
/// keeps working set in L1 cache for dramatically fewer cache misses.
/// Thread-local storage avoids per-call heap allocation after the first invocation.
pub(super) struct QueryScratch {
    /// Bitset for visited nodes: bit N = node N has been visited this call
    pub(super) visited: Vec<u64>,
    pub(super) candidates: BinaryHeap<MinEntry>,
    pub(super) result: BinaryHeap<MaxEntry>,
}

impl QueryScratch {
    fn new() -> Self {
        Self {
            visited: Vec::new(),
            candidates: BinaryHeap::new(),
            result: BinaryHeap::new(),
        }
    }

    #[inline]
    pub(super) fn reset(&mut self, node_count: usize) {
        let words = (node_count + 63) >> 6;
        if self.visited.len() < words {
            self.visited.resize(words, 0);
        } else {
            self.visited[..words].fill(0);
        }
        self.candidates.clear();
        self.result.clear();
    }
}

thread_local! {
    pub(super) static QUERY_SCRATCH: std::cell::RefCell<QueryScratch> =
        std::cell::RefCell::new(QueryScratch::new());
}

// Bitset-based scratch for parallel build (zero-overhead visited tracking).
// Uses Vec<u64> bitset (1 bit/node) — 32x smaller than generation array, fits L1 cache.
#[cfg(feature = "parallel")]
thread_local! {
    pub(super) static BUILD_SCRATCH: std::cell::RefCell<SearchScratch> =
        std::cell::RefCell::new(SearchScratch::new());
}
