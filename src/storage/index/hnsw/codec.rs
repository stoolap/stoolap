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

//! The graph's bytes in a snapshot: writing them, and reading them back with their checks.

use super::scratch::SearchScratch;
use super::{HnswDistanceMetric, HnswInner, HnswNode};
use crate::common::I64Map;

impl HnswInner {
    /// Serialize the HNSW graph to bytes for snapshot persistence.
    ///
    /// Binary format:
    /// ```text
    /// [4B] magic "HNSW"
    /// [4B] version (2)
    /// [1B] metric
    /// [4B] dims_bytes
    /// [4B] node_count
    /// [4B] max_layer
    /// [4B] entry_point (u32::MAX if None)
    /// [node_count * dims_bytes] vectors (contiguous)
    /// [node_count * 8] row_ids (i64 LE)
    /// Per node:
    ///   [1B] deleted flag
    ///   [1B] num_layers
    ///   Per layer:
    ///     [2B] neighbor_count
    ///     [neighbor_count * 4B] neighbor node IDs
    /// ```
    pub(super) fn serialize_graph(&self) -> Vec<u8> {
        let node_count = self.nodes.len();
        // Pre-allocate: header(25) + vectors + row_ids + estimated graph overhead
        let estimated = 25 + self.vectors.len() + node_count * 8 + node_count * 20;
        let mut buf = Vec::with_capacity(estimated);

        // Header
        buf.extend_from_slice(b"HNSW");
        buf.extend_from_slice(&2u32.to_le_bytes()); // version (2: neighbor distances)
        buf.push(self.metric.as_u8());
        buf.extend_from_slice(&(self.dims_bytes as u32).to_le_bytes());
        buf.extend_from_slice(&(node_count as u32).to_le_bytes());
        buf.extend_from_slice(&(self.max_layer as u32).to_le_bytes());
        buf.extend_from_slice(&self.entry_point.unwrap_or(u32::MAX).to_le_bytes());

        // Vectors (contiguous block)
        buf.extend_from_slice(&self.vectors);

        // Row IDs
        for &rid in &self.node_to_row_id {
            buf.extend_from_slice(&rid.to_le_bytes());
        }

        // Graph structure per node (version 2: includes neighbor distances)
        for (i, node) in self.nodes.iter().enumerate() {
            buf.push(self.is_deleted(i as u32) as u8);
            buf.push(node.neighbors.len() as u8);
            for layer in &node.neighbors {
                buf.extend_from_slice(&(layer.len() as u16).to_le_bytes());
                for &(nbr, dist) in layer {
                    buf.extend_from_slice(&nbr.to_le_bytes());
                    buf.extend_from_slice(&dist.to_le_bytes());
                }
            }
        }

        buf
    }

    /// Deserialize an HNSW graph from bytes.
    pub(super) fn deserialize_graph(data: &[u8]) -> std::result::Result<Self, String> {
        if data.len() < 25 {
            return Err("HNSW data too short for header".to_string());
        }
        // Magic
        if &data[0..4] != b"HNSW" {
            return Err("Invalid HNSW magic bytes".to_string());
        }
        let version = u32::from_le_bytes([data[4], data[5], data[6], data[7]]);
        if version != 1 && version != 2 {
            return Err(format!("Unsupported HNSW version: {}", version));
        }
        let metric = HnswDistanceMetric::from_u8(data[8])
            .ok_or_else(|| format!("Invalid HNSW metric: {}", data[8]))?;
        let dims_bytes = u32::from_le_bytes([data[9], data[10], data[11], data[12]]) as usize;
        let node_count = u32::from_le_bytes([data[13], data[14], data[15], data[16]]) as usize;
        let max_layer = u32::from_le_bytes([data[17], data[18], data[19], data[20]]) as usize;
        let ep_raw = u32::from_le_bytes([data[21], data[22], data[23], data[24]]);
        let entry_point = if ep_raw == u32::MAX {
            None
        } else {
            Some(ep_raw)
        };

        let mut pos = 25;

        // Vectors
        let vec_size = node_count * dims_bytes;
        if pos + vec_size > data.len() {
            return Err("HNSW data truncated at vectors".to_string());
        }
        let vectors = data[pos..pos + vec_size].to_vec();
        pos += vec_size;

        // Row IDs
        let rid_size = node_count * 8;
        if pos + rid_size > data.len() {
            return Err("HNSW data truncated at row_ids".to_string());
        }
        let mut node_to_row_id = Vec::with_capacity(node_count);
        let mut row_id_to_node = I64Map::with_capacity(node_count);
        for i in 0..node_count {
            let off = pos + i * 8;
            let rid = i64::from_le_bytes([
                data[off],
                data[off + 1],
                data[off + 2],
                data[off + 3],
                data[off + 4],
                data[off + 5],
                data[off + 6],
                data[off + 7],
            ]);
            node_to_row_id.push(rid);
            row_id_to_node.insert(rid, i as u32);
        }
        pos += rid_size;

        // Graph structure
        let mut nodes = Vec::with_capacity(node_count);
        let deleted_words = (node_count + 63) >> 6;
        let mut deleted_bits = vec![0u64; deleted_words];
        for node_idx in 0..node_count {
            if pos + 2 > data.len() {
                return Err("HNSW data truncated at node header".to_string());
            }
            let deleted = data[pos] != 0;
            if deleted {
                deleted_bits[node_idx >> 6] |= 1u64 << (node_idx & 63);
            }
            let num_layers = data[pos + 1] as usize;
            pos += 2;

            let mut neighbors = Vec::with_capacity(num_layers);
            for _ in 0..num_layers {
                if pos + 2 > data.len() {
                    return Err("HNSW data truncated at layer header".to_string());
                }
                let count = u16::from_le_bytes([data[pos], data[pos + 1]]) as usize;
                pos += 2;
                if version == 2 {
                    // Version 2: each neighbor is (u32 node_id, f32 distance) = 8 bytes
                    if pos + count * 8 > data.len() {
                        return Err("HNSW data truncated at neighbor list".to_string());
                    }
                    let mut layer = Vec::with_capacity(count);
                    for j in 0..count {
                        let off = pos + j * 8;
                        let nid = u32::from_le_bytes([
                            data[off],
                            data[off + 1],
                            data[off + 2],
                            data[off + 3],
                        ]);
                        let dist = f32::from_le_bytes([
                            data[off + 4],
                            data[off + 5],
                            data[off + 6],
                            data[off + 7],
                        ]);
                        layer.push((nid, dist));
                    }
                    pos += count * 8;
                    neighbors.push(layer);
                } else {
                    // Version 1: each neighbor is u32 node_id only — recompute distances
                    if pos + count * 4 > data.len() {
                        return Err("HNSW data truncated at neighbor list".to_string());
                    }
                    let mut layer = Vec::with_capacity(count);
                    for j in 0..count {
                        let off = pos + j * 4;
                        let nid = u32::from_le_bytes([
                            data[off],
                            data[off + 1],
                            data[off + 2],
                            data[off + 3],
                        ]);
                        // Distance will be recomputed below
                        layer.push((nid, 0.0));
                    }
                    pos += count * 4;
                    neighbors.push(layer);
                }
            }
            nodes.push(HnswNode { neighbors });
        }

        // Validate all neighbor IDs are within bounds — corrupt IDs would cause
        // out-of-bounds reads in unsafe pointer arithmetic during search traversal
        let node_count = nodes.len() as u32;
        for (i, node) in nodes.iter().enumerate() {
            for (l, layer) in node.neighbors.iter().enumerate() {
                for &(nid, _) in layer {
                    if nid >= node_count {
                        return Err(format!(
                            "HNSW corrupted: node {} layer {} has neighbor {} but only {} nodes exist",
                            i, l, nid, node_count
                        ));
                    }
                }
            }
        }

        // Validate entry_point is within bounds
        if let Some(ep) = entry_point
            && ep >= node_count
        {
            return Err(format!(
                "HNSW corrupted: entry_point {} but only {} nodes exist",
                ep, node_count
            ));
        }

        let mut inner = Self {
            nodes,
            entry_point,
            max_layer,
            vectors,
            dims_bytes,
            node_to_row_id,
            row_id_to_node,
            metric,
            scratch: SearchScratch::new(),
            deleted_bits,
            unique_map: None,
        };

        // Version 1 didn't store distances — recompute them
        if version == 1 {
            let node_count = inner.nodes.len();
            for i in 0..node_count {
                for l in 0..inner.nodes[i].neighbors.len() {
                    let nb_count = inner.nodes[i].neighbors[l].len();
                    for j in 0..nb_count {
                        let (nid, _) = inner.nodes[i].neighbors[l][j];
                        let dist = inner.distance_between(i as u32, nid);
                        inner.nodes[i].neighbors[l][j].1 = dist;
                    }
                }
            }
        }

        Ok(inner)
    }
}
