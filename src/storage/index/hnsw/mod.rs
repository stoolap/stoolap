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

//! HNSW (Hierarchical Navigable Small World) index for approximate nearest neighbor search
//!
//! Provides O(log N) vector similarity search with configurable recall/speed tradeoff.
//!
//! # Parameters
//! - `m`: Max connections per node per layer (default: 16)
//! - `ef_construction`: Beam width during build (default: 200, higher = better recall)
//! - `ef_search`: Beam width during search (default: 200, higher = better recall)

mod codec;
mod distance;
mod insert;
#[cfg(feature = "parallel")]
mod parallel;
mod scratch;
mod search;

use parking_lot::RwLock;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::Arc;

use crate::common::{I64Map, I64Set};
use crate::core::{DataType, IndexEntry, IndexType, Operator, Result, Value};
use crate::storage::traits::index_trait::Index;

use distance::{as_f32_slice, cosine_distance_f32, ip_distance_f32, l2_distance_sq_f32};
use scratch::SearchScratch;

// ─────────────────────────────────────────────────────────────
// Distance metric
// ─────────────────────────────────────────────────────────────

/// Distance metric for HNSW index construction and search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum HnswDistanceMetric {
    /// Euclidean (L2) distance — default, works well for general embeddings
    L2 = 0,
    /// Cosine distance (1 - cosine_similarity) — for normalized embeddings
    Cosine = 1,
    /// Negative inner product — maximizes dot product similarity
    InnerProduct = 2,
}

impl HnswDistanceMetric {
    pub fn as_u8(self) -> u8 {
        self as u8
    }

    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::L2),
            1 => Some(Self::Cosine),
            2 => Some(Self::InnerProduct),
            _ => None,
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "l2" | "euclidean" => Some(Self::L2),
            "cosine" => Some(Self::Cosine),
            "ip" | "inner_product" | "dot" => Some(Self::InnerProduct),
            _ => None,
        }
    }
}

// ─────────────────────────────────────────────────────────────
// HNSW Graph
// ─────────────────────────────────────────────────────────────

struct HnswNode {
    /// Neighbors at each layer: neighbors[layer] = Vec<(node_id, distance_to_this_node)>
    /// Storing distances avoids recomputation during neighbor pruning (90% of build time).
    neighbors: Vec<Vec<(u32, f32)>>,
}

struct HnswInner {
    /// Graph nodes
    nodes: Vec<HnswNode>,
    /// Entry point node (highest layer)
    entry_point: Option<u32>,
    /// Current maximum layer
    max_layer: usize,
    /// Vector data: contiguous packed LE f32 bytes
    /// Node i's vector is at [i * dims_bytes .. (i+1) * dims_bytes]
    vectors: Vec<u8>,
    /// Dimension in bytes (dims * 4)
    dims_bytes: usize,
    /// Mapping: node_index → row_id
    node_to_row_id: Vec<i64>,
    /// Mapping: row_id → node_index
    row_id_to_node: I64Map<u32>,
    /// Distance metric used for graph construction
    metric: HnswDistanceMetric,
    /// Reusable scratch buffers for build-time search_layer calls
    scratch: SearchScratch,
    /// Deleted tombstone bitset — separated from HnswNode to avoid loading the 24-byte
    /// node struct just to check a bool in the hot search loop. 1 bit per node, ~1.6KB
    /// for 100K nodes, fits L1 cache. Avoids ~100ns cache misses per neighbor check.
    deleted_bits: Vec<u64>,
    /// O(1) exact-duplicate lookup for UNIQUE enforcement.
    /// Maps ahash(raw_vec_bytes) → list of live row_ids with that hash.
    /// `None` when UNIQUE is not enabled; built via `build_unique_map()`.
    unique_map: Option<ahash::AHashMap<u64, Vec<i64>>>,
}

impl HnswInner {
    fn new(dims: usize, metric: HnswDistanceMetric) -> Self {
        Self {
            nodes: Vec::new(),
            entry_point: None,
            max_layer: 0,
            vectors: Vec::new(),
            dims_bytes: dims * 4,
            node_to_row_id: Vec::new(),
            row_id_to_node: I64Map::new(),
            metric,
            scratch: SearchScratch::new(),
            deleted_bits: Vec::new(),
            unique_map: None,
        }
    }

    /// Hash raw vector bytes for the unique_map.
    #[inline]
    fn hash_vec_bytes(bytes: &[u8]) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = ahash::AHasher::default();
        bytes.hash(&mut hasher);
        hasher.finish()
    }

    /// Build the unique_map from all live (non-deleted) vectors.
    fn build_unique_map(&mut self) {
        let mut map: ahash::AHashMap<u64, Vec<i64>> =
            ahash::AHashMap::with_capacity(self.nodes.len());
        for (node_idx, &row_id) in self.node_to_row_id.iter().enumerate() {
            if self.is_deleted(node_idx as u32) {
                continue;
            }
            let offset = node_idx * self.dims_bytes;
            if let Some(vec_bytes) = self.vectors.get(offset..offset + self.dims_bytes) {
                let hash = Self::hash_vec_bytes(vec_bytes);
                map.entry(hash).or_default().push(row_id);
            }
        }
        self.unique_map = Some(map);
    }

    /// Add a node to the unique_map (if it exists).
    #[inline]
    fn unique_map_insert(&mut self, node_id: u32) {
        if let Some(ref mut map) = self.unique_map {
            let row_id = self.node_to_row_id[node_id as usize];
            let offset = node_id as usize * self.dims_bytes;
            let hash = Self::hash_vec_bytes(&self.vectors[offset..offset + self.dims_bytes]);
            map.entry(hash).or_default().push(row_id);
        }
    }

    /// Remove a node from the unique_map (if it exists).
    #[inline]
    fn unique_map_remove(&mut self, node_id: u32) {
        if let Some(ref mut map) = self.unique_map {
            let row_id = self.node_to_row_id[node_id as usize];
            let offset = node_id as usize * self.dims_bytes;
            let hash = Self::hash_vec_bytes(&self.vectors[offset..offset + self.dims_bytes]);
            if let Some(row_ids) = map.get_mut(&hash) {
                row_ids.retain(|&r| r != row_id);
                if row_ids.is_empty() {
                    map.remove(&hash);
                }
            }
        }
    }

    /// Check if a node is deleted (bitset lookup — L1 cache friendly)
    #[inline(always)]
    fn is_deleted(&self, node: u32) -> bool {
        let idx = node as usize;
        // SAFETY: node < nodes.len(), and deleted_bits is sized to cover all nodes via push_node_alive.
        unsafe { (*self.deleted_bits.get_unchecked(idx >> 6) >> (idx & 63)) & 1 != 0 }
    }

    /// Mark a node as deleted in the bitset
    #[inline(always)]
    /// Takes the row's node out of the answers, if the row has one
    fn tombstone_row(&mut self, row_id: i64) {
        if let Some(&node_id) = self.row_id_to_node.get(row_id)
            && !self.is_deleted(node_id)
        {
            self.unique_map_remove(node_id);
            self.set_deleted(node_id);
        }
    }

    fn set_deleted(&mut self, node: u32) {
        let idx = node as usize;
        // SAFETY: node < nodes.len(), and deleted_bits is sized to cover all nodes via push_node_alive.
        unsafe {
            *self.deleted_bits.get_unchecked_mut(idx >> 6) |= 1u64 << (idx & 63);
        }
    }

    /// Clear the deleted flag for a node (used on reinsert)
    #[inline(always)]
    fn clear_deleted(&mut self, node: u32) {
        let idx = node as usize;
        // SAFETY: node < nodes.len(), and deleted_bits is sized to cover all nodes via push_node_alive.
        unsafe {
            *self.deleted_bits.get_unchecked_mut(idx >> 6) &= !(1u64 << (idx & 63));
        }
    }

    /// Extend deleted bitset to accommodate a new node (always undeleted initially)
    #[inline]
    fn push_node_alive(&mut self) {
        let node_count = self.nodes.len(); // already pushed to nodes Vec
        let words_needed = (node_count + 63) >> 6;
        if self.deleted_bits.len() < words_needed {
            self.deleted_bits.resize(words_needed, 0);
        }
        // The new bit is already 0 (alive) from the resize or from previous state
    }

    /// Get the vector bytes for a node
    #[inline]
    fn vector_bytes(&self, node: u32) -> &[u8] {
        let start = node as usize * self.dims_bytes;
        &self.vectors[start..start + self.dims_bytes]
    }

    /// Get the vector as an f32 slice for a node (zero-copy reinterpret)
    #[inline]
    fn vector_f32(&self, node: u32) -> &[f32] {
        as_f32_slice(self.vector_bytes(node))
    }

    /// Compute distance between a node's vector and a query f32 slice
    #[inline]
    fn distance_f32(&self, node: u32, query: &[f32]) -> f32 {
        let v = self.vector_f32(node);
        match self.metric {
            HnswDistanceMetric::L2 => l2_distance_sq_f32(v, query),
            HnswDistanceMetric::Cosine => cosine_distance_f32(v, query),
            HnswDistanceMetric::InnerProduct => ip_distance_f32(v, query),
        }
    }

    /// Compute distance between two nodes using the configured metric
    #[inline]
    fn distance_between(&self, a: u32, b: u32) -> f32 {
        let va = self.vector_f32(a);
        let vb = self.vector_f32(b);
        match self.metric {
            HnswDistanceMetric::L2 => l2_distance_sq_f32(va, vb),
            HnswDistanceMetric::Cosine => cosine_distance_f32(va, vb),
            HnswDistanceMetric::InnerProduct => ip_distance_f32(va, vb),
        }
    }
}

/// Compute default M (max connections per node) based on vector dimensions.
///
/// Higher dimensions need more connections for good recall:
/// - dims <= 64: M=16 (standard, works well for low-dim embeddings)
/// - dims 65-255: M=32 (needed for 128d+ embeddings like SIFT, CLIP)
/// - dims >= 256: M=48 (needed for high-dim embeddings like OpenAI 1536d)
pub fn default_m_for_dims(dims: usize) -> usize {
    if dims >= 256 {
        48
    } else if dims >= 64 {
        32
    } else {
        16
    }
}

/// Adaptive ef_construction based on M.
/// Higher M needs a wider beam to find enough diverse candidates during build.
pub fn default_ef_construction(m: usize) -> usize {
    if m >= 48 {
        256
    } else if m >= 32 {
        200
    } else {
        128
    }
}

/// Adaptive ef_search based on M.
/// Higher M graphs have richer connectivity — wider search beam exploits it.
pub fn default_ef_search(m: usize) -> usize {
    if m >= 48 {
        256
    } else if m >= 32 {
        200
    } else {
        128
    }
}

// ─────────────────────────────────────────────────────────────
// HnswIndex — public API implementing Index trait
// ─────────────────────────────────────────────────────────────

pub struct HnswIndex {
    /// The graph, shared with every object bound to its column
    inner: Arc<RwLock<HnswInner>>,
    name: String,
    table_name: String,
    column_ids: Vec<i32>,
    column_names: Vec<String>,
    data_types: Vec<DataType>,
    dims: usize,
    m: usize,
    m0: usize,
    ef_construction: usize,
    ef_search: usize,
    ml: f64,
    metric: HnswDistanceMetric,
    /// Shared with the graph's other objects; changed under the graph's write lock
    is_unique: Arc<AtomicBool>,
}

impl HnswIndex {
    /// Create a new HNSW index
    ///
    /// # Arguments
    /// * `name` - Index name
    /// * `table_name` - Table this index belongs to
    /// * `column_name` - The vector column name
    /// * `column_id` - The vector column ID
    /// * `dims` - Vector dimensions
    /// * `m` - Max connections per node per layer (default: 16)
    /// * `ef_construction` - Build beam width (default: 200)
    /// * `ef_search` - Search beam width (default: 200)
    /// * `metric` - Distance metric (default: L2)
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: String,
        table_name: String,
        column_name: String,
        column_id: i32,
        dims: usize,
        m: usize,
        ef_construction: usize,
        ef_search: usize,
        metric: HnswDistanceMetric,
    ) -> Self {
        // m must be >= 2: ln(1)=0 → ml=inf → random_level overflows
        let m = if m < 2 { 2 } else { m };
        let ml = 1.0 / (m as f64).ln();
        Self {
            inner: Arc::new(RwLock::new(HnswInner::new(dims, metric))),
            name,
            table_name,
            column_ids: vec![column_id],
            column_names: vec![column_name],
            data_types: vec![DataType::Vector],
            dims,
            m,
            m0: m * 2,
            ef_construction,
            ef_search,
            ml,
            metric,
            is_unique: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Set the uniqueness constraint for this HNSW index.
    /// When enabling uniqueness, builds the O(1) byte-hash lookup map.
    pub fn set_unique(&mut self, unique: bool) {
        let mut inner = self.inner.write();
        if unique {
            inner.build_unique_map();
        } else {
            inner.unique_map = None;
        }
        self.is_unique.store(unique, AtomicOrdering::Release);
    }

    fn unique(&self) -> bool {
        self.is_unique.load(AtomicOrdering::Acquire)
    }

    /// Get the HNSW tuning parameters (m, ef_construction, ef_search, metric).
    pub fn params(&self) -> (usize, usize, usize, HnswDistanceMetric) {
        (self.m, self.ef_construction, self.ef_search, self.metric)
    }

    /// Search for k nearest neighbors to query vector
    ///
    /// Returns (row_id, distance) pairs sorted by distance (ascending).
    /// Distance type depends on metric: L2=euclidean, Cosine=1-similarity, IP=-dot_product.
    pub fn search_nearest(
        &self,
        query_bytes: &[u8],
        k: usize,
        ef_search: usize,
    ) -> Vec<(i64, f64)> {
        if query_bytes.len() != self.dims * 4 {
            return Vec::new();
        }
        let inner = self.inner.read();
        inner.search(query_bytes, k, ef_search)
    }

    /// Extract vector bytes from a Value, returning the payload (without tag byte)
    fn extract_vector_bytes(value: &Value) -> Option<&[u8]> {
        match value {
            Value::Extension(data) if data.first() == Some(&(DataType::Vector as u8)) => {
                Some(&data[1..])
            }
            _ => None,
        }
    }

    /// Find an exact duplicate vector in the index.
    ///
    /// This is used for UNIQUE constraint enforcement and compares raw vector bytes
    /// (not metric distance), so it works consistently across L2/Cosine/IP metrics.
    ///
    /// When the unique_map is built (is_unique=true), uses O(1) hash lookup with
    /// byte verification. Otherwise falls back to O(N) linear scan.
    fn find_exact_duplicate_in_inner(
        inner: &HnswInner,
        vec_bytes: &[u8],
        exclude_row_id: i64,
        ignored_row_ids: Option<&I64Set>,
    ) -> Option<i64> {
        // Fast path: O(1) hash lookup via unique_map
        if let Some(ref map) = inner.unique_map {
            let hash = HnswInner::hash_vec_bytes(vec_bytes);
            if let Some(row_ids) = map.get(&hash) {
                for &candidate_row_id in row_ids {
                    if candidate_row_id == exclude_row_id {
                        continue;
                    }
                    if ignored_row_ids.is_some_and(|ignored| ignored.contains(candidate_row_id)) {
                        continue;
                    }
                    // Verify byte equality (hash collision guard)
                    if let Some(&node_id) = inner.row_id_to_node.get(candidate_row_id)
                        && !inner.is_deleted(node_id)
                    {
                        let offset = node_id as usize * inner.dims_bytes;
                        if let Some(existing_bytes) =
                            inner.vectors.get(offset..offset + inner.dims_bytes)
                            && existing_bytes == vec_bytes
                        {
                            return Some(candidate_row_id);
                        }
                    }
                }
            }
            return None;
        }

        // Slow path: O(N) linear scan (unique_map not yet built)
        for (node_idx, &existing_row_id) in inner.node_to_row_id.iter().enumerate() {
            if existing_row_id == exclude_row_id {
                continue;
            }
            if ignored_row_ids.is_some_and(|ignored| ignored.contains(existing_row_id)) {
                continue;
            }
            if inner.is_deleted(node_idx as u32) {
                continue;
            }
            let offset = node_idx * inner.dims_bytes;
            if let Some(existing_bytes) = inner.vectors.get(offset..offset + inner.dims_bytes)
                && existing_bytes == vec_bytes
            {
                return Some(existing_row_id);
            }
        }
        None
    }

    /// Public exact-duplicate lookup for UNIQUE pre-validation in commit path.
    pub fn find_exact_duplicate(
        &self,
        value: &Value,
        exclude_row_id: i64,
        ignored_row_ids: Option<&I64Set>,
    ) -> Option<i64> {
        let vec_bytes = Self::extract_vector_bytes(value)?;
        if vec_bytes.len() != self.dims * 4 {
            return None;
        }
        let inner = self.inner.read();
        Self::find_exact_duplicate_in_inner(&inner, vec_bytes, exclude_row_id, ignored_row_ids)
    }

    /// Insert prepared (vec_bytes, row_id) entries using parallel or sequential path.
    fn insert_prepared(&self, inner: &mut HnswInner, prepared: &[(&[u8], i64)]) {
        #[cfg(feature = "parallel")]
        {
            inner.insert_batch_parallel(prepared, self.m, self.m0, self.ef_construction, self.ml);
        }

        #[cfg(not(feature = "parallel"))]
        {
            for &(vec_bytes, row_id) in prepared {
                inner.insert(
                    vec_bytes,
                    row_id,
                    self.m,
                    self.m0,
                    self.ef_construction,
                    self.ml,
                );
            }
        }
    }

    /// Serialize the HNSW graph to a file for snapshot persistence.
    pub fn save_graph(&self, path: &std::path::Path) -> std::io::Result<()> {
        let inner = self.inner.read();
        let data = inner.serialize_graph();
        // Atomic write: temp file + rename to prevent partial graph files on crash
        let tmp_path = path.with_extension("bin.tmp");
        std::fs::write(&tmp_path, data)?;
        std::fs::rename(&tmp_path, path)
    }

    /// Load an HNSW graph from file, returning a fully-reconstructed HnswIndex.
    /// Returns `Ok(None)` if the file does not exist.
    #[allow(clippy::too_many_arguments)]
    pub fn load_graph(
        path: &std::path::Path,
        name: String,
        table_name: String,
        column_name: String,
        column_id: i32,
        dims: usize,
        m: usize,
        ef_construction: usize,
        ef_search: usize,
    ) -> std::io::Result<Option<Self>> {
        if !path.exists() {
            return Ok(None);
        }
        let data = std::fs::read(path)?;
        // m must be >= 2: ln(1)=0 → ml=inf → random_level overflows
        let m = if m < 2 { 2 } else { m };
        match HnswInner::deserialize_graph(&data) {
            Ok(inner) => {
                // Validate that the graph's stored dimensions match the expected
                // schema dimensions. A mismatch (e.g., from stale graph files after
                // schema evolution) would cause OOB reads in distance kernels.
                let expected_dims_bytes = dims * 4;
                if inner.dims_bytes != expected_dims_bytes {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!(
                            "HNSW graph dimension mismatch: file has {} bytes/vector ({} dims) \
                             but schema expects {} bytes/vector ({} dims)",
                            inner.dims_bytes,
                            inner.dims_bytes / 4,
                            expected_dims_bytes,
                            dims,
                        ),
                    ));
                }
                let metric = inner.metric;
                let ml = 1.0 / (m as f64).ln();
                Ok(Some(Self {
                    inner: Arc::new(RwLock::new(inner)),
                    name,
                    table_name,
                    column_ids: vec![column_id],
                    column_names: vec![column_name],
                    data_types: vec![DataType::Vector],
                    dims,
                    m,
                    m0: m * 2,
                    ef_construction,
                    ef_search,
                    ml,
                    metric,
                    is_unique: Arc::new(AtomicBool::new(false)),
                }))
            }
            Err(e) => Err(std::io::Error::new(std::io::ErrorKind::InvalidData, e)),
        }
    }

    /// Returns the number of nodes in the graph (for checking if graph is non-empty).
    pub fn node_count(&self) -> usize {
        let inner = self.inner.read();
        inner.nodes.len()
    }
}

impl Index for HnswIndex {
    fn name(&self) -> &str {
        &self.name
    }

    fn add(&self, values: &[Value], row_id: i64, _ref_id: i64) -> Result<()> {
        if values.is_empty() {
            return Ok(());
        }
        let vec_bytes = match Self::extract_vector_bytes(&values[0]) {
            Some(b) if b.len() == self.dims * 4 => b,
            _ => {
                // No graph entry for this value: a row whose vector became
                // NULL, or lost its dimension, leaves the graph
                self.inner.write().tombstone_row(row_id);
                return Ok(());
            }
        };
        let mut inner = self.inner.write();
        // Enforce uniqueness using exact byte equality (metric-independent).
        if self.unique()
            && Self::find_exact_duplicate_in_inner(&inner, vec_bytes, row_id, None).is_some()
        {
            return Err(crate::core::Error::unique_constraint(
                &self.name,
                self.column_names.join(", "),
                crate::core::ConflictValues::Vector {
                    dims: self.dims,
                    holder: None,
                },
            ));
        }
        inner.insert(
            vec_bytes,
            row_id,
            self.m,
            self.m0,
            self.ef_construction,
            self.ml,
        );
        Ok(())
    }

    fn remove(&self, _values: &[Value], row_id: i64, _ref_id: i64) -> Result<()> {
        self.inner.write().tombstone_row(row_id);
        Ok(())
    }

    fn add_batch_slice(&self, entries: &[(i64, &[Value])]) -> Result<()> {
        let mut inner = self.inner.write();
        let dims_bytes = inner.dims_bytes;
        let expected_vec_len = self.dims * 4;

        // Collect valid entries for parallel path; a value with no graph
        // entry takes the row's live node out, once the whole batch is
        // validated, so a refused batch leaves the graph as it was
        let mut prepared: Vec<(&[u8], i64)> = Vec::with_capacity(entries.len());
        let mut leaving: Vec<i64> = Vec::new();
        for &(row_id, values) in entries {
            if values.is_empty() {
                continue;
            }
            match Self::extract_vector_bytes(&values[0]) {
                Some(vec_bytes) if vec_bytes.len() == expected_vec_len => {
                    prepared.push((vec_bytes, row_id));
                }
                _ => leaving.push(row_id),
            }
        }

        // The rows the batch takes out no longer stand in a newcomer's way;
        // the set is built only for a unique index with rows leaving
        let departing: Option<I64Set> =
            (self.unique() && !leaving.is_empty()).then(|| leaving.iter().copied().collect());
        if self.unique() {
            // Pre-validate full batch before mutating the graph so add_batch_slice is atomic.
            let mut seen: ahash::AHashMap<&[u8], i64> =
                ahash::AHashMap::with_capacity(prepared.len());
            for &(vec_bytes, row_id) in &prepared {
                if let Some(&existing_row_id) = seen.get(vec_bytes) {
                    if existing_row_id != row_id {
                        return Err(crate::core::Error::unique_constraint(
                            &self.name,
                            self.column_names.join(", "),
                            crate::core::ConflictValues::Vector {
                                dims: self.dims,
                                holder: None,
                            },
                        ));
                    }
                } else {
                    seen.insert(vec_bytes, row_id);
                }

                if Self::find_exact_duplicate_in_inner(
                    &inner,
                    vec_bytes,
                    row_id,
                    departing.as_ref(),
                )
                .is_some()
                {
                    return Err(crate::core::Error::unique_constraint(
                        &self.name,
                        self.column_names.join(", "),
                        crate::core::ConflictValues::Vector {
                            dims: self.dims,
                            holder: None,
                        },
                    ));
                }
            }
        }

        inner.vectors.reserve(prepared.len() * dims_bytes);
        inner.nodes.reserve(prepared.len());
        inner.node_to_row_id.reserve(prepared.len());
        inner.row_id_to_node.reserve(prepared.len());

        for row_id in leaving {
            inner.tombstone_row(row_id);
        }
        self.insert_prepared(&mut inner, &prepared);
        Ok(())
    }

    fn remove_batch_slice(&self, entries: &[(i64, &[Value])]) -> Result<()> {
        let mut inner = self.inner.write();
        for &(row_id, _) in entries {
            if let Some(&node_id) = inner.row_id_to_node.get(row_id) {
                inner.unique_map_remove(node_id);
                inner.set_deleted(node_id);
            }
        }
        Ok(())
    }

    fn column_ids(&self) -> &[i32] {
        &self.column_ids
    }

    fn column_names(&self) -> &[String] {
        &self.column_names
    }

    fn data_types(&self) -> &[DataType] {
        &self.data_types
    }

    fn rebound(&self, column_names: &[String], column_ids: &[i32]) -> Arc<dyn Index> {
        Arc::new(Self {
            inner: Arc::clone(&self.inner),
            name: self.name.clone(),
            table_name: self.table_name.clone(),
            column_ids: column_ids.to_vec(),
            column_names: column_names.to_vec(),
            data_types: self.data_types.clone(),
            dims: self.dims,
            m: self.m,
            m0: self.m0,
            ef_construction: self.ef_construction,
            ef_search: self.ef_search,
            ml: self.ml,
            metric: self.metric,
            is_unique: Arc::clone(&self.is_unique),
        })
    }

    fn index_type(&self) -> IndexType {
        IndexType::Hnsw
    }

    fn is_unique(&self) -> bool {
        self.unique()
    }

    fn find(&self, _values: &[Value]) -> Result<Vec<IndexEntry>> {
        // HNSW does not support equality lookup
        Ok(Vec::new())
    }

    fn find_range(
        &self,
        _min: &[Value],
        _max: &[Value],
        _min_inclusive: bool,
        _max_inclusive: bool,
    ) -> Result<Vec<IndexEntry>> {
        // HNSW does not support range lookup
        Ok(Vec::new())
    }

    fn find_with_operator(&self, op: Operator, _values: &[Value]) -> Result<Vec<IndexEntry>> {
        Err(crate::core::Error::internal(format!(
            "hnsw index does not support operator {:?}",
            op
        )))
    }

    fn search_nearest(&self, query: &Value, k: usize, ef_search: usize) -> Option<Vec<(i64, f64)>> {
        let query_bytes = Self::extract_vector_bytes(query)?;
        if query_bytes.len() != self.dims * 4 {
            return None;
        }
        // Distances from a non-finite query carry no order to walk: the scan answers
        if !query.vector_f32_iter()?.all(f32::is_finite) {
            return None;
        }
        Some(self.search_nearest(query_bytes, k, ef_search))
    }

    fn hnsw_distance_metric(&self) -> Option<u8> {
        Some(self.metric.as_u8())
    }

    fn hnsw_m(&self) -> Option<u16> {
        Some(self.m as u16)
    }

    fn hnsw_ef_construction(&self) -> Option<u16> {
        Some(self.ef_construction as u16)
    }

    fn default_ef_search(&self) -> Option<usize> {
        Some(self.ef_search)
    }

    fn clear(&self) -> Result<()> {
        let mut inner = self.inner.write();
        *inner = HnswInner::new(self.dims, self.metric);
        if self.unique() {
            inner.unique_map = Some(ahash::AHashMap::new());
        }
        Ok(())
    }

    fn cleanup(&self) -> Result<()> {
        let mut inner = self.inner.write();
        let total = inner.nodes.len();
        if total == 0 {
            return Ok(());
        }

        // Count deleted nodes via popcount on the bitset
        let deleted: usize = inner
            .deleted_bits
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum();
        if deleted == 0 {
            return Ok(());
        }

        // Only compact when >= 20% of nodes are tombstoned
        if deleted * 5 < total {
            return Ok(());
        }

        // Collect live (vec_bytes_range, row_id) pairs
        let dims_bytes = inner.dims_bytes;
        let live_count = total - deleted;
        let mut live_entries: Vec<(usize, i64)> = Vec::with_capacity(live_count);
        for node_idx in 0..total {
            if !inner.is_deleted(node_idx as u32) {
                live_entries.push((node_idx * dims_bytes, inner.node_to_row_id[node_idx]));
            }
        }

        // Build fresh graph from live nodes only
        let mut fresh = HnswInner::new(self.dims, self.metric);
        if !live_entries.is_empty() {
            // Borrow vector data as slices for insert
            let prepared: Vec<(&[u8], i64)> = live_entries
                .iter()
                .map(|&(offset, row_id)| (&inner.vectors[offset..offset + dims_bytes], row_id))
                .collect();

            fresh.vectors.reserve(live_count * dims_bytes);
            fresh.nodes.reserve(live_count);
            fresh.node_to_row_id.reserve(live_count);
            fresh.row_id_to_node.reserve(live_count);

            #[cfg(feature = "parallel")]
            {
                fresh.insert_batch_parallel(
                    &prepared,
                    self.m,
                    self.m0,
                    self.ef_construction,
                    self.ml,
                );
            }

            #[cfg(not(feature = "parallel"))]
            {
                for &(vec_bytes, row_id) in &prepared {
                    fresh.insert(
                        vec_bytes,
                        row_id,
                        self.m,
                        self.m0,
                        self.ef_construction,
                        self.ml,
                    );
                }
            }
        }

        if self.unique() {
            fresh.build_unique_map();
        }

        *inner = fresh;
        Ok(())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests;
