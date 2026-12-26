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

//! Building the graph from a batch of vectors on several threads.

use super::distance::{
    as_f32_slice, cosine_distance_f32, ip_distance_f32, l2_distance_sq_f32, prefetch_read,
};
use super::insert::random_level;
use super::scratch::{MaxEntry, MinEntry, BUILD_SCRATCH};
use super::{HnswDistanceMetric, HnswInner, HnswNode};

impl HnswInner {
    #[cfg(feature = "parallel")]
    #[inline]
    fn parallel_seed_count(total: usize) -> usize {
        // For million-scale builds, sqrt(N) alone under-seeds the graph.
        // Use max(sqrt(N), 0.25% of N), clamped to avoid over-seeding.
        let sqrt_seed = (total as f64).sqrt() as usize;
        let frac_seed = total / 400;
        sqrt_seed.max(frac_seed).clamp(256, 4_000).min(total)
    }

    #[cfg(feature = "parallel")]
    #[inline]
    fn parallel_batch_size(node_count: usize) -> usize {
        if node_count < 100_000 {
            512
        } else if node_count < 400_000 {
            1024
        } else {
            1536
        }
    }

    /// Parallel batch insert: seeds graph sequentially, then inserts remaining nodes
    /// using batched parallel search + sequential connect.
    #[cfg(feature = "parallel")]
    pub(super) fn insert_batch_parallel(
        &mut self,
        entries: &[(&[u8], i64)],
        m: usize,
        m0: usize,
        ef_construction: usize,
        ml: f64,
    ) {
        const PARALLEL_THRESHOLD: usize = 5000;

        if entries.len() < PARALLEL_THRESHOLD {
            for &(vec_bytes, row_id) in entries {
                self.insert(vec_bytes, row_id, m, m0, ef_construction, ml);
            }
            return;
        }

        // Phase 1: Stronger seed improves navigability and recall at 1M+ scale.
        let seed_count = Self::parallel_seed_count(entries.len());
        for &(vec_bytes, row_id) in &entries[..seed_count] {
            self.insert(vec_bytes, row_id, m, m0, ef_construction, ml);
        }

        // Phase 2: Adaptive batches: smaller early for quality, larger later for throughput.
        let mut offset = seed_count;
        while offset < entries.len() {
            let batch_size = Self::parallel_batch_size(self.nodes.len());
            let end = (offset + batch_size).min(entries.len());
            self.insert_batch_inner(&entries[offset..end], m, m0, ef_construction, ml);
            offset = end;
        }
    }

    /// Inner batch insert: register nodes, handle upper layers sequentially,
    /// search layer 0 in parallel, connect sequentially.
    #[cfg(feature = "parallel")]
    fn insert_batch_inner(
        &mut self,
        batch: &[(&[u8], i64)],
        m: usize,
        m0: usize,
        ef_construction: usize,
        ml: f64,
    ) {
        use rayon::prelude::*;

        // Step 1: Register all nodes in batch (sequential)
        // (node_id, level) — vectors are already stored in self.vectors, accessed via vector_f32()
        let mut batch_nodes: Vec<(u32, usize)> = Vec::with_capacity(batch.len());

        for &(vec_bytes, row_id) in batch {
            if let Some(&existing_node) = self.row_id_to_node.get(row_id) {
                let offset = existing_node as usize * self.dims_bytes;
                if !self.is_deleted(existing_node) {
                    if self.vectors[offset..offset + self.dims_bytes] == *vec_bytes {
                        // The same vector again
                        continue;
                    }
                    // The row's vector changed: the old one goes and the
                    // new one is connected as a reinsert, as `insert` does
                    self.set_deleted(existing_node);
                    self.unique_map_remove(existing_node);
                }
                // Reinsert: update vector data in place and clear tombstone
                self.vectors[offset..offset + self.dims_bytes].copy_from_slice(vec_bytes);
                self.clear_deleted(existing_node);
                self.unique_map_insert(existing_node);
                let level = self.nodes[existing_node as usize].neighbors.len() - 1;
                if self.entry_point.is_some() {
                    batch_nodes.push((existing_node, level));
                }
                continue;
            }
            let node_id = self.nodes.len() as u32;
            let level = random_level(ml);

            self.vectors.extend_from_slice(vec_bytes);
            self.nodes.push(HnswNode {
                neighbors: vec![Vec::new(); level + 1],
            });
            self.push_node_alive();
            self.node_to_row_id.push(row_id);
            self.row_id_to_node.insert(row_id, node_id);
            self.unique_map_insert(node_id);

            if self.entry_point.is_none() {
                self.entry_point = Some(node_id);
                self.max_layer = level;
                continue;
            }

            batch_nodes.push((node_id, level));
        }

        let ep = match self.entry_point {
            Some(ep) => ep,
            None => return,
        };
        let fast_bulk_mode = self.nodes.len() >= 300_000;

        // Reusable query buffer — avoids allocating Vec<f32> per node in Steps 2 & 3
        let dims = self.dims_bytes / 4;
        let mut query_buf: Vec<f32> = Vec::with_capacity(dims);
        let build_ef = self.effective_ef_construction(ef_construction, m);
        let build_ef = if self.nodes.len() >= 100_000 {
            build_ef.min(128)
        } else {
            build_ef
        };

        // Step 2: Compute entry points for ALL nodes on the CLEAN graph
        // (before any batch upper-layer connections that would create dead-end routes)
        struct SearchTask {
            node_id: u32,
            level: usize,
            entry_point: u32,
        }

        let mut tasks: Vec<SearchTask> = Vec::with_capacity(batch_nodes.len());
        for &(node_id, level) in &batch_nodes {
            let entry_point = if fast_bulk_mode {
                ep
            } else {
                let mut entry_point = ep;
                // Greedy descent from top layer to layer 1 (fast-path, no heap/allocation)
                // Pass vector_f32 directly — both are &self borrows, no copy needed
                if self.max_layer > 0 {
                    let query = self.vector_f32(node_id);
                    for l in (1..=self.max_layer).rev() {
                        entry_point = self.greedy_closest(query, entry_point, l);
                    }
                }
                entry_point
            };

            tasks.push(SearchTask {
                node_id,
                level,
                entry_point,
            });
        }

        // Step 3: Handle upper-layer connections sequentially (rare nodes, <10%)
        if !fast_bulk_mode {
            for task in &tasks {
                if task.level == 0 {
                    continue;
                }
                let node_id = task.node_id;
                let level = task.level;
                query_buf.clear();
                query_buf.extend_from_slice(self.vector_f32(node_id));

                // Greedy descent from top to level+1 (fast-path, no heap/allocation)
                let mut cur_ep = ep;
                if level < self.max_layer {
                    for l in ((level + 1)..=self.max_layer).rev() {
                        cur_ep = self.greedy_closest(&query_buf, cur_ep, l);
                    }
                }

                let mut entry_points: Vec<u32> = Vec::with_capacity(m.max(1));
                entry_points.push(cur_ep);

                // Connect upper layers (level down to 1)
                let start_layer = level.min(self.max_layer);
                for l in (1..=start_layer).rev() {
                    let candidates = self.search_layer_mut(&query_buf, &entry_points, build_ef, l);
                    let max_conn = m;
                    let neighbors = self.select_neighbors(candidates, max_conn);

                    for &(neighbor, dist) in &neighbors {
                        if l >= self.nodes[neighbor as usize].neighbors.len() {
                            continue;
                        }
                        self.update_connection(neighbor, node_id, dist, l, max_conn, false);
                    }
                    entry_points.clear();
                    entry_points.extend(neighbors.iter().map(|&(n, _)| n));
                    self.nodes[node_id as usize].neighbors[l] = neighbors;
                }

                // Update entry point if this node has higher level
                if level > self.max_layer {
                    self.max_layer = level;
                    self.entry_point = Some(node_id);
                }
            }
        }

        // Step 4: Parallel layer 0 search (using clean entry points from Step 2)
        let batch_ef = build_ef;
        let results: Vec<(u32, Vec<(u32, f32)>)>;
        {
            let nodes = &self.nodes;
            let vectors = &self.vectors;
            let dims_bytes = self.dims_bytes;
            let metric = self.metric;
            let deleted_bits = &self.deleted_bits;

            results = tasks
                .par_iter()
                .map(|task| {
                    let start = task.node_id as usize * dims_bytes;
                    let query = as_f32_slice(&vectors[start..start + dims_bytes]);
                    let candidates = search_layer_shared(
                        nodes,
                        deleted_bits,
                        vectors,
                        dims_bytes,
                        metric,
                        query,
                        std::slice::from_ref(&task.entry_point),
                        batch_ef,
                        0,
                    );
                    // hnswlib style: new node gets M diverse neighbors (not M0)
                    let neighbors =
                        select_neighbors_shared(vectors, dims_bytes, metric, candidates, m);
                    (task.node_id, neighbors)
                })
                .collect();
        } // immutable borrows dropped here

        // Step 5: Sequential layer 0 connect.
        // For each node: first add reverse edges to its forward neighbors,
        // then set its own forward connections. This intentionally overwrites
        // any reverse edges other nodes added to this node — forward connections
        // (from diversity-pruned search) are higher quality than reverse edges.
        for (node_id, neighbors) in results {
            for &(nb, dist) in &neighbors {
                if self.nodes[nb as usize].neighbors.is_empty() {
                    continue;
                }
                self.update_connection(nb, node_id, dist, 0, m0, false);
            }
            self.nodes[node_id as usize].neighbors[0] = neighbors;
        }
    }
}

// ─────────────────────────────────────────────────────────────
// Thread-safe free functions for parallel HNSW build
// ─────────────────────────────────────────────────────────────

#[cfg(feature = "parallel")]
/// Thread-safe search_layer operating on raw slices (no &self needed).
/// Uses bitset-based visited tracking for zero-overhead mark/check.
#[allow(clippy::too_many_arguments)]
fn search_layer_shared(
    nodes: &[HnswNode],
    deleted_bits: &[u64],
    vectors: &[u8],
    dims_bytes: usize,
    metric: HnswDistanceMetric,
    query: &[f32],
    entry_points: &[u32],
    ef: usize,
    layer: usize,
) -> Vec<MaxEntry> {
    BUILD_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        scratch.reset(nodes.len());

        let dims = dims_bytes / 4;
        let vectors_ptr = vectors.as_ptr();
        let visited_ptr = scratch.visited.as_mut_ptr();
        let deleted_ptr = deleted_bits.as_ptr();

        for &ep in entry_points {
            if (ep as usize) >= nodes.len() {
                continue;
            }
            let n_idx = ep as usize;
            // SAFETY: visited is sized to nodes.len() bits; n_idx < nodes.len() (checked above).
            unsafe {
                *visited_ptr.add(n_idx >> 6) |= 1u64 << (n_idx & 63);
            }
            // SAFETY: n_idx < nodes.len(), so n_idx * dims_bytes is within the vectors buffer.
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

        let nodes_ptr = nodes.as_ptr();
        let nodes_len = nodes.len();

        while let Some(MinEntry {
            distance: c_dist,
            node: c_id,
        }) = scratch.candidates.pop()
        {
            if c_dist > farthest_dist && result_len >= ef {
                break;
            }

            // Prefetch the NEXT candidate's node struct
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

                    // Prefetch next neighbor's visited bit
                    if ni < nlen {
                        // SAFETY: ni < nlen, pointer within neighbors slice.
                        let next_nb = unsafe { (*nptr.add(ni)).0 } as usize;
                        let next_v_word = next_nb >> 6;
                        // SAFETY: next_v_word < visited word count since neighbors are valid node indices.
                        prefetch_read(unsafe { visited_ptr.add(next_v_word) } as *const u8);
                    }

                    let v_word_idx = n_idx >> 6;
                    let v_bit_mask = 1u64 << (n_idx & 63);

                    // SAFETY: n_idx is a valid node index < node count; visited is sized to node count bits.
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

                    // Prefetch next neighbor's vector data
                    if ni < nlen {
                        // SAFETY: ni < nlen, pointer within neighbors slice.
                        let next_nb = unsafe { (*nptr.add(ni)).0 } as usize;
                        // SAFETY: next_nb is a valid node index; next_nb * dims_bytes is within vectors.
                        let vec_addr = unsafe { vectors_ptr.add(next_nb * dims_bytes) };
                        prefetch_read(vec_addr);
                    }

                    // SAFETY: n_idx < node count; n_idx * dims_bytes is within the vectors buffer.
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

        scratch.result.drain().collect()
    })
}

#[cfg(feature = "parallel")]
/// Thread-safe neighbor selection with diversity heuristic (free function for parallel use).
fn select_neighbors_shared(
    vectors: &[u8],
    dims_bytes: usize,
    metric: HnswDistanceMetric,
    mut candidates: Vec<MaxEntry>,
    m: usize,
) -> Vec<(u32, f32)> {
    if candidates.is_empty() || m == 0 {
        return Vec::new();
    }

    // Sort in-place (candidates is owned — no allocation)
    candidates.sort_unstable_by(|a, b| a.distance.total_cmp(&b.distance));

    let mut selected: Vec<(u32, f32)> = Vec::with_capacity(m);
    let mut pruned: Vec<(u32, f32)> = Vec::with_capacity(candidates.len());

    // Phase 1: Diversity-aware selection (Algorithm 4)
    for entry in &candidates {
        if selected.len() >= m {
            break;
        }
        let dist_to_query = entry.distance;
        // Hoist entry vector lookup outside inner loop (invariant across selected neighbors)
        let start_a = entry.node as usize * dims_bytes;
        let va = as_f32_slice(&vectors[start_a..start_a + dims_bytes]);
        let mut is_diverse = true;
        for &(sel_node, _) in &selected {
            let start_b = sel_node as usize * dims_bytes;
            let vb = as_f32_slice(&vectors[start_b..start_b + dims_bytes]);
            let dist_to_selected = match metric {
                HnswDistanceMetric::L2 => l2_distance_sq_f32(va, vb),
                HnswDistanceMetric::Cosine => cosine_distance_f32(va, vb),
                HnswDistanceMetric::InnerProduct => ip_distance_f32(va, vb),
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
