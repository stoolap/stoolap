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

//! Reading the graph: the greedy descent, the search of one layer, and the k nearest rows.

use super::distance::{
    bytes_to_f32_vec, cosine_distance_f32, ip_distance_f32, l2_distance_sq_f32, prefetch_read,
};
use super::scratch::{MaxEntry, MinEntry, QUERY_SCRATCH};
use super::{HnswDistanceMetric, HnswInner};

impl HnswInner {
    /// Search a single layer for ef nearest neighbors (read-only, uses thread-local scratch).
    /// Uses bitset visited tracking (1 bit/node) and prefetch hints for cache-friendly traversal.
    fn search_layer(
        &self,
        query: &[f32],
        entry_points: &[u32],
        ef: usize,
        layer: usize,
    ) -> Vec<MaxEntry> {
        QUERY_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let node_count = self.nodes.len();
            scratch.reset(node_count);

            let visited_ptr = scratch.visited.as_mut_ptr();
            let deleted_ptr = self.deleted_bits.as_ptr();
            let vectors_ptr = self.vectors.as_ptr();
            let dims_bytes = self.dims_bytes;
            let dims = dims_bytes / 4;
            let metric = self.metric;

            for &ep in entry_points {
                if (ep as usize) >= node_count {
                    continue;
                }
                let n_idx = ep as usize;
                // SAFETY: visited is sized to node_count bits; n_idx < node_count (checked above).
                unsafe {
                    *visited_ptr.add(n_idx >> 6) |= 1u64 << (n_idx & 63);
                }
                // SAFETY: n_idx < node_count, so n_idx * dims_bytes is within the vectors buffer.
                let v_ptr = unsafe { vectors_ptr.add(n_idx * dims_bytes) as *const f32 };
                // SAFETY: vectors buffer stores dims f32 values per node; pointer is aligned (system allocator).
                let v_slice = unsafe { std::slice::from_raw_parts(v_ptr, dims) };
                let d = match metric {
                    HnswDistanceMetric::L2 => l2_distance_sq_f32(v_slice, query),
                    HnswDistanceMetric::Cosine => cosine_distance_f32(v_slice, query),
                    HnswDistanceMetric::InnerProduct => ip_distance_f32(v_slice, query),
                };
                scratch.candidates.push(MinEntry {
                    distance: d,
                    node: ep,
                });
                scratch.result.push(MaxEntry {
                    distance: d,
                    node: ep,
                });
            }

            let mut farthest_dist = scratch.result.peek().map_or(f32::MAX, |e| e.distance);
            let mut result_len = scratch.result.len();

            let nodes_ptr = self.nodes.as_ptr();
            let nodes_len = self.nodes.len();

            while let Some(MinEntry {
                distance: c_dist,
                node: c_id,
            }) = scratch.candidates.pop()
            {
                if c_dist > farthest_dist && result_len >= ef {
                    break;
                }

                // Prefetch the NEXT candidate's node struct while we process this one
                if let Some(next) = scratch.candidates.peek() {
                    let next_id = next.node as usize;
                    if next_id < nodes_len {
                        // SAFETY: next_id < nodes_len, so the pointer is within the nodes slice.
                        let next_node_ptr = unsafe { nodes_ptr.add(next_id) } as *const u8;
                        prefetch_read(next_node_ptr);
                    }
                }

                // SAFETY: c_id was inserted from a valid node index; all node indices < nodes_len.
                let node = unsafe { &*nodes_ptr.add(c_id as usize) };
                if layer < node.neighbors.len() {
                    let neighbors = &node.neighbors[layer];
                    let nlen = neighbors.len();
                    let nptr = neighbors.as_ptr();

                    let mut ni = 0usize;
                    while ni < nlen {
                        // SAFETY: ni < nlen, so the pointer is within the neighbors slice.
                        let (neighbor, _) = unsafe { *nptr.add(ni) };
                        ni += 1;

                        let n_idx = neighbor as usize;

                        // Prefetch the NEXT neighbor's visited bit
                        if ni < nlen {
                            // SAFETY: ni < nlen, pointer within neighbors slice.
                            let next_nb = unsafe { (*nptr.add(ni)).0 } as usize;
                            let next_v_word = next_nb >> 6;
                            // SAFETY: next_v_word < visited word count since neighbors are valid node indices.
                            prefetch_read(unsafe { visited_ptr.add(next_v_word) } as *const u8);
                        }

                        let v_word_idx = n_idx >> 6;
                        let v_bit_mask = 1u64 << (n_idx & 63);

                        // SAFETY: n_idx is a valid node index < node_count; visited is sized to node_count bits.
                        let v_word_ptr = unsafe { visited_ptr.add(v_word_idx) };
                        // SAFETY: v_word_ptr is valid (derived from visited_ptr with in-bounds offset above).
                        let v_word = unsafe { *v_word_ptr };
                        if (v_word & v_bit_mask) != 0 {
                            continue;
                        }
                        // SAFETY: v_word_ptr points to a valid visited word (same as the read above).
                        unsafe {
                            *v_word_ptr = v_word | v_bit_mask;
                        }

                        // SAFETY: v_word_idx < deleted_bits word count; deleted_bits covers all node indices.
                        let is_deleted =
                            unsafe { (*deleted_ptr.add(v_word_idx)) & v_bit_mask != 0 };
                        if is_deleted {
                            continue;
                        }

                        // Prefetch the NEXT neighbor's vector data
                        if ni < nlen {
                            // SAFETY: ni < nlen, pointer within neighbors slice.
                            let next_nb = unsafe { (*nptr.add(ni)).0 } as usize;
                            // SAFETY: next_nb is a valid node index; next_nb * dims_bytes is within vectors.
                            let vec_addr = unsafe { vectors_ptr.add(next_nb * dims_bytes) };
                            prefetch_read(vec_addr);
                        }

                        // SAFETY: n_idx < node_count; n_idx * dims_bytes is within the vectors buffer.
                        let v_ptr = unsafe { vectors_ptr.add(n_idx * dims_bytes) as *const f32 };
                        // SAFETY: vectors stores dims f32 values per node; pointer is aligned (system allocator).
                        let v_slice = unsafe { std::slice::from_raw_parts(v_ptr, dims) };
                        let d = match metric {
                            HnswDistanceMetric::L2 => l2_distance_sq_f32(v_slice, query),
                            HnswDistanceMetric::Cosine => cosine_distance_f32(v_slice, query),
                            HnswDistanceMetric::InnerProduct => ip_distance_f32(v_slice, query),
                        };

                        if d < farthest_dist || result_len < ef {
                            scratch.candidates.push(MinEntry {
                                distance: d,
                                node: neighbor,
                            });
                            scratch.result.push(MaxEntry {
                                distance: d,
                                node: neighbor,
                            });
                            result_len += 1;
                            if result_len > ef {
                                scratch.result.pop();
                                result_len -= 1;
                                farthest_dist =
                                    scratch.result.peek().map_or(f32::MAX, |e| e.distance);
                            } else {
                                farthest_dist = farthest_dist.max(d);
                            }
                        }
                    }
                }
            }

            scratch.result.drain().collect()
        })
    }

    /// Greedy descent: walk from entry point to the closest node at the given layer.
    /// Used for upper-layer descent (ef=1) — no heap, no visited set, no allocation.
    /// Equivalent to search_layer(query, &[ep], 1, layer) but ~10x faster:
    /// eliminates BinaryHeap push/pop, visited-set management, and Vec allocation.
    #[inline]
    pub(super) fn greedy_closest(&self, query: &[f32], mut ep: u32, layer: usize) -> u32 {
        let mut ep_dist = self.distance_f32(ep, query);
        loop {
            let mut best_dist = ep_dist;
            let mut best_node = ep;
            let node = &self.nodes[ep as usize];
            if layer < node.neighbors.len() {
                for &(neighbor, _) in &node.neighbors[layer] {
                    if self.is_deleted(neighbor) {
                        continue;
                    }
                    let d = self.distance_f32(neighbor, query);
                    if d < best_dist {
                        best_dist = d;
                        best_node = neighbor;
                    }
                }
            }
            if best_node == ep {
                return ep;
            }
            ep = best_node;
            ep_dist = best_dist;
        }
    }

    /// Search for k nearest neighbors
    pub(super) fn search(&self, query_bytes: &[u8], k: usize, ef_search: usize) -> Vec<(i64, f64)> {
        if self.nodes.is_empty() {
            return Vec::new();
        }

        let ep = match self.entry_point {
            Some(ep) => ep,
            None => return Vec::new(),
        };

        // Convert potentially-unaligned query bytes to aligned f32 (done once per search)
        let query_vec = bytes_to_f32_vec(query_bytes);
        let query = &query_vec;
        let dynamic_ef_floor = if self.nodes.len() >= 1_000_000 {
            768
        } else if self.nodes.len() >= 500_000 {
            640
        } else if self.nodes.len() >= 100_000 {
            512
        } else {
            0
        };
        let ef = ef_search.max(k).max(dynamic_ef_floor);

        // Greedy descent from top layer to layer 1 (fast-path, no heap/allocation)
        let mut cur_ep = ep;
        for l in (1..=self.max_layer).rev() {
            cur_ep = self.greedy_closest(query, cur_ep, l);
        }

        // Search layer 0 with full ef
        let mut results = self.search_layer(query, std::slice::from_ref(&cur_ep), ef, 0);

        // Sort by distance, take top-k, skip deleted
        results.sort_unstable_by(|a, b| a.distance.total_cmp(&b.distance));

        let metric = self.metric;
        results
            .into_iter()
            .filter(|e| !self.is_deleted(e.node))
            .take(k)
            .map(|e| {
                let row_id = self.node_to_row_id[e.node as usize];
                let final_dist = match metric {
                    HnswDistanceMetric::L2 => (e.distance as f64).sqrt(),
                    HnswDistanceMetric::Cosine => e.distance as f64,
                    HnswDistanceMetric::InnerProduct => e.distance as f64,
                };
                (row_id, final_dist)
            })
            .collect()
    }
}
