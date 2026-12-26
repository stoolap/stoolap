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

//! Adding one vector to the graph: its level, its neighbors, and the edges back to it.

use super::distance::{
    bytes_to_f32_vec, cosine_distance_f32, ip_distance_f32, l2_distance_sq_f32, prefetch_read,
};
use super::scratch::{MaxEntry, MinEntry, SearchScratch};
use super::{HnswDistanceMetric, HnswInner, HnswNode};

impl HnswInner {
    /// Select the best M neighbors using the HNSW diversity heuristic (Algorithm 4).
    ///
    /// Instead of simply picking the M closest candidates, this prefers neighbors
    /// that are diverse — a candidate is kept only if it is closer to the query
    /// than to any already-selected neighbor. This produces a more navigable graph
    /// with better recall, especially in clustered data.
    ///
    /// After the diversity pass, remaining slots are filled with the closest
    /// unused candidates to ensure we always return up to M neighbors.
    pub(super) fn select_neighbors(
        &self,
        mut candidates: Vec<MaxEntry>,
        m: usize,
    ) -> Vec<(u32, f32)> {
        if candidates.is_empty() || m == 0 {
            return Vec::new();
        }

        // Sort in-place (no allocation — candidates is owned)
        candidates.sort_unstable_by(|a, b| a.distance.total_cmp(&b.distance));

        let mut selected: Vec<(u32, f32)> = Vec::with_capacity(m);
        let mut pruned: Vec<(u32, f32)> = Vec::with_capacity(candidates.len());

        // Phase 1: Diversity-aware selection (Algorithm 4)
        // Keep a candidate if it is closer to the query than to any already-selected neighbor
        let metric = self.metric;
        for entry in &candidates {
            if selected.len() >= m {
                break;
            }
            let dist_to_query = entry.distance;
            // Hoist entry vector lookup outside inner loop (invariant across selected neighbors)
            let entry_vec = self.vector_f32(entry.node);
            let mut is_diverse = true;
            for &(sel_node, _) in &selected {
                let sel_vec = self.vector_f32(sel_node);
                let dist_to_selected = match metric {
                    HnswDistanceMetric::L2 => l2_distance_sq_f32(entry_vec, sel_vec),
                    HnswDistanceMetric::Cosine => cosine_distance_f32(entry_vec, sel_vec),
                    HnswDistanceMetric::InnerProduct => ip_distance_f32(entry_vec, sel_vec),
                };
                if dist_to_selected < dist_to_query {
                    is_diverse = false;
                    break;
                }
            }
            if is_diverse {
                selected.push((entry.node, entry.distance));
            } else {
                pruned.push((entry.node, entry.distance));
            }
        }

        // Phase 2: Fill remaining slots from pruned candidates (keepPrunedConnections)
        for entry in pruned {
            if selected.len() >= m {
                break;
            }
            selected.push(entry);
        }

        selected
    }

    /// Search a single layer using reusable scratch buffers (for build-time use with &mut self).
    /// Same algorithm as search_layer but avoids per-call allocations.
    pub(super) fn search_layer_mut(
        &mut self,
        query: &[f32],
        entry_points: &[u32],
        ef: usize,
        layer: usize,
    ) -> Vec<MaxEntry> {
        let node_count = self.nodes.len();
        // Extract scratch to allow independent borrowing of self.nodes and scratch
        // (eliminates the neighbor-copy workaround for borrow-checker conflict)
        let mut scratch = std::mem::replace(&mut self.scratch, SearchScratch::new());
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

        // Cache farthest distance and result count in locals to avoid
        // BinaryHeap::peek + Vec::len calls every iteration (saves ~5s from profiling)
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

            // Prefetch the NEXT candidate's node struct while we process this one.
            // Hides the ~100ns L2 latency of the 2-pointer-chase: node -> neighbors Vec -> data.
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

                    // Prefetch the NEXT neighbor's visited bit to hide L2 latency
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
                    let is_deleted = unsafe { (*deleted_ptr.add(v_word_idx)) & v_bit_mask != 0 };
                    if is_deleted {
                        continue;
                    }

                    // Prefetch the NEXT neighbor's vector data while we compute
                    // the current distance -- hides ~100ns of L2/L3 cache miss latency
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
                            // Update cached farthest after eviction
                            farthest_dist = scratch.result.peek().map_or(f32::MAX, |e| e.distance);
                        } else {
                            // Keep farthest in sync while filling up to ef; otherwise break
                            // condition can become too aggressive and terminate exploration early.
                            farthest_dist = farthest_dist.max(d);
                        }
                    }
                }
            }
        }

        let result = scratch.result.drain().collect();
        self.scratch = scratch;
        result
    }

    /// Fast reverse-edge maintenance: dedupe + farthest replacement.
    /// O(M), optimized for bulk batch builds.
    fn update_connection_fast(
        &mut self,
        target: u32,
        new_nb: u32,
        new_dist: f32,
        layer: usize,
        max_conn: usize,
    ) {
        if max_conn == 0 || target == new_nb {
            return;
        }

        let neighbors = &self.nodes[target as usize].neighbors[layer];

        // Duplicate edge: keep the tighter distance.
        if let Some(existing_idx) = neighbors.iter().position(|&(nid, _)| nid == new_nb) {
            if new_dist < neighbors[existing_idx].1 {
                self.nodes[target as usize].neighbors[layer][existing_idx].1 = new_dist;
            }
            return;
        }

        let cur_len = neighbors.len();

        // Room available — just push.
        if cur_len < max_conn {
            self.nodes[target as usize].neighbors[layer].push((new_nb, new_dist));
            return;
        }

        let mut farthest_idx = 0;
        let mut farthest_dist = f32::MIN;
        for (i, &(_, d)) in neighbors.iter().enumerate() {
            if d > farthest_dist {
                farthest_dist = d;
                farthest_idx = i;
            }
        }
        if new_dist < farthest_dist {
            self.nodes[target as usize].neighbors[layer][farthest_idx] = (new_nb, new_dist);
        }
    }

    /// Add a reverse connection from `target` to `new_nb`.
    ///
    /// `prefer_diversity` enables a higher-quality but slower overflow policy on layer 0.
    /// Used for single-row inserts to keep navigability strong without penalizing
    /// high-throughput batch build paths.
    pub(super) fn update_connection(
        &mut self,
        target: u32,
        new_nb: u32,
        new_dist: f32,
        layer: usize,
        max_conn: usize,
        prefer_diversity: bool,
    ) {
        if !prefer_diversity {
            self.update_connection_fast(target, new_nb, new_dist, layer, max_conn);
            return;
        }

        // Upper layers are sparse and inexpensive to maintain with fast replacement.
        if layer > 0 {
            self.update_connection_fast(target, new_nb, new_dist, layer, max_conn);
            return;
        }

        // Past this size, full diversity overflow pruning is too expensive in practice.
        const DIVERSITY_OVERFLOW_MAX_NODES: usize = 200_000;
        if self.nodes.len() > DIVERSITY_OVERFLOW_MAX_NODES {
            self.update_connection_fast(target, new_nb, new_dist, layer, max_conn);
            return;
        }

        if max_conn == 0 || target == new_nb {
            return;
        }
        let neighbors = &self.nodes[target as usize].neighbors[layer];

        if let Some(existing_idx) = neighbors.iter().position(|&(nid, _)| nid == new_nb) {
            if new_dist < neighbors[existing_idx].1 {
                self.nodes[target as usize].neighbors[layer][existing_idx].1 = new_dist;
            }
            return;
        }

        let cur_len = neighbors.len();
        if cur_len < max_conn {
            self.nodes[target as usize].neighbors[layer].push((new_nb, new_dist));
            return;
        }

        // Cheap guard: small improvements do not justify full diversity re-pruning.
        let mut farthest_idx = 0;
        let mut farthest_dist = f32::MIN;
        for (i, &(_, d)) in neighbors.iter().enumerate() {
            if d > farthest_dist {
                farthest_dist = d;
                farthest_idx = i;
            }
        }
        if new_dist >= farthest_dist {
            return;
        }
        if new_dist > farthest_dist * 0.90 {
            self.nodes[target as usize].neighbors[layer][farthest_idx] = (new_nb, new_dist);
            return;
        }

        // Layer 0 is critical for recall. On overflow, run diversity pruning
        // over existing + new candidate (hnswlib-style behavior).
        let mut candidates: Vec<MaxEntry> = Vec::with_capacity(cur_len + 1);
        for &(nid, dist) in neighbors {
            candidates.push(MaxEntry {
                distance: dist,
                node: nid,
            });
        }
        candidates.push(MaxEntry {
            distance: new_dist,
            node: new_nb,
        });

        let pruned = self.select_neighbors(candidates, max_conn);
        self.nodes[target as usize].neighbors[layer] = pruned;
    }

    /// Insert a vector into the graph
    pub(super) fn insert(
        &mut self,
        vector_bytes: &[u8],
        row_id: i64,
        m: usize,
        m0: usize,
        ef_construction: usize,
        ml: f64,
    ) {
        // An existing mapping: the same row again, a changed vector under
        // a live node, or a tombstoned node coming back
        if let Some(&existing_node) = self.row_id_to_node.get(row_id) {
            if !self.is_deleted(existing_node) {
                let offset = existing_node as usize * self.dims_bytes;
                if self.vectors[offset..offset + self.dims_bytes] == *vector_bytes {
                    // The same vector again (a snapshot, a WAL replay)
                    return;
                }
                // The row's vector changed: the old one goes and the new
                // one is connected as a reinsert
                self.set_deleted(existing_node);
                self.unique_map_remove(existing_node);
            }
            {
                // Reinsert: update vector data in place and clear tombstone
                let offset = existing_node as usize * self.dims_bytes;
                self.vectors[offset..offset + self.dims_bytes].copy_from_slice(vector_bytes);
                self.clear_deleted(existing_node);
                self.unique_map_insert(existing_node);
                // Reconnect into graph using the same pattern as fresh insert
                let query_vec = bytes_to_f32_vec(vector_bytes);
                let query = &query_vec;
                let level = self.nodes[existing_node as usize].neighbors.len() - 1;
                if let Some(ep) = self.entry_point {
                    let mut cur_ep = ep;
                    if level < self.max_layer {
                        for l in ((level + 1)..=self.max_layer).rev() {
                            cur_ep = self.greedy_closest(query, cur_ep, l);
                        }
                    }
                    let build_ef = self.effective_ef_construction(ef_construction, m);
                    let mut entry_points: Vec<u32> = vec![cur_ep];
                    let start_layer = level.min(self.max_layer);
                    for l in (0..=start_layer).rev() {
                        let candidates = self.search_layer_mut(query, &entry_points, build_ef, l);
                        let max_conn = if l == 0 { m0 } else { m };
                        let neighbors = self.select_neighbors(candidates, m);
                        for &(neighbor, dist) in &neighbors {
                            if l >= self.nodes[neighbor as usize].neighbors.len() {
                                continue;
                            }
                            self.update_connection(
                                neighbor,
                                existing_node,
                                dist,
                                l,
                                max_conn,
                                true,
                            );
                        }
                        entry_points.clear();
                        entry_points.extend(neighbors.iter().map(|&(n, _)| n));
                        self.nodes[existing_node as usize].neighbors[l] = neighbors;
                    }
                }
                return;
            }
        }
        let node_id = self.nodes.len() as u32;
        let level = random_level(ml);

        // Store vector data
        self.vectors.extend_from_slice(vector_bytes);

        // Create node
        self.nodes.push(HnswNode {
            neighbors: vec![Vec::new(); level + 1],
        });
        self.push_node_alive();

        // Store mappings
        self.node_to_row_id.push(row_id);
        self.row_id_to_node.insert(row_id, node_id);
        self.unique_map_insert(node_id);

        // First node — just set as entry point
        if node_id == 0 {
            self.entry_point = Some(0);
            self.max_layer = level;
            return;
        }

        let ep = match self.entry_point {
            Some(ep) => ep,
            None => return,
        };

        // Convert potentially-unaligned query bytes to aligned f32 (done once per insert)
        let query_vec = bytes_to_f32_vec(vector_bytes);
        let query = &query_vec;

        // Greedy descent from top layer to node's level + 1 (fast-path, no heap/allocation)
        let mut cur_ep = ep;
        if level < self.max_layer {
            for l in ((level + 1)..=self.max_layer).rev() {
                cur_ep = self.greedy_closest(query, cur_ep, l);
            }
        }

        // Entry points for layer insertion (accumulates selected neighbors per layer)
        let mut entry_points: Vec<u32> = Vec::with_capacity(m.max(1));
        entry_points.push(cur_ep);
        let build_ef = self.effective_ef_construction(ef_construction, m);

        // Insert at each layer from min(level, max_layer) down to 0
        let start_layer = level.min(self.max_layer);
        for l in (0..=start_layer).rev() {
            let candidates = self.search_layer_mut(query, &entry_points, build_ef, l);
            let max_conn = if l == 0 { m0 } else { m };

            // hnswlib style: new node gets M diverse neighbors (not M0).
            // Existing nodes can accumulate up to M0 via reverse connections.
            let neighbors = self.select_neighbors(candidates, m);

            // Connect neighbors back to new node (bidirectional, same distance)
            for &(neighbor, dist) in &neighbors {
                if l >= self.nodes[neighbor as usize].neighbors.len() {
                    continue;
                }
                self.update_connection(neighbor, node_id, dist, l, max_conn, true);
            }

            // Update entry points for next layer, then store neighbors
            entry_points.clear();
            entry_points.extend(neighbors.iter().map(|&(n, _)| n));
            self.nodes[node_id as usize].neighbors[l] = neighbors;
        }

        // Update entry point if new node has higher level
        if level > self.max_layer {
            self.max_layer = level;
            self.entry_point = Some(node_id);
        }
    }

    #[inline]
    pub(super) fn effective_ef_construction(&self, requested: usize, m: usize) -> usize {
        let n = self.nodes.len();
        let floor = if n >= 1_000_000 {
            m.saturating_mul(10)
        } else if n >= 300_000 {
            m.saturating_mul(8)
        } else if n >= 100_000 {
            m.saturating_mul(6)
        } else {
            requested
        };
        requested.max(floor).min(requested.saturating_mul(2))
    }
}

/// Generate a random level using the standard HNSW formula: floor(-ln(uniform) * ml)
pub(super) fn random_level(ml: f64) -> usize {
    let r: f64 = rand::random::<f64>().max(1e-15);
    (-r.ln() * ml).floor() as usize
}
