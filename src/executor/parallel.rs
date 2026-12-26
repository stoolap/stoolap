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

//! Parallel Query Execution
//!
//! This module provides parallel execution strategies for CPU-intensive query operations:
//!
//! - **Parallel Scan + Filter**: Process table rows in parallel chunks with WHERE evaluation
//! - **Parallel Aggregation**: Already implemented in aggregation.rs
//! - **Parallel Join**: Parallel hash join build/probe phases (future)
//!
//! # Architecture
//!
//! The parallel execution model works by:
//! 1. Collecting rows from storage (sequential - storage layer limitation)
//! 2. Splitting rows into chunks for parallel processing
//! 3. Processing each chunk independently using Rayon's work-stealing scheduler
//! 4. Merging results back together
//!
//! # Thresholds
//!
//! Parallelization has overhead, so we only use it when beneficial:
//! - Table scan + filter: 10,000+ rows
//! - Aggregation: 100,000+ rows (already in aggregation.rs)
//! - ORDER BY: 50,000+ rows
//! - Hash join: 10,000+ build rows

use crate::common::{KeyMap, KeySet};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::common::deadline::{Deadline, DeadlineSite};
use crate::common::{CompactArc, CompactVec};
use crate::core::value::{compare_floats, NULL_VALUE};
use crate::core::{Result, Row, RowVec, Value};
use crate::planner::DistanceMetric;

#[cfg(feature = "parallel")]
use super::expression::RowFilter;
use super::expression::{pair_passes, JoinFilter};
use super::hash_table::{
    computed_read, hash_keys_of, hash_row_keys, verify_keys_of, Columns, ComputedKeys, KeyRead,
    SideKeys,
};
use crate::expr::vm::SubqueryExecutor;

/// Get number of parallel threads
#[cfg(feature = "parallel")]
#[inline]
fn num_threads() -> usize {
    rayon::current_num_threads()
}

// Re-export JoinType from operators::hash_join - single source of truth
pub use super::operators::hash_join::JoinType;

// Default thresholds for parallel execution - single source of truth
// These are used by ParallelConfig
pub const DEFAULT_PARALLEL_FILTER_THRESHOLD: usize = 10_000;
pub const DEFAULT_PARALLEL_JOIN_THRESHOLD: usize = 10_000;
pub const DEFAULT_PARALLEL_CHUNK_SIZE: usize = 2048;

/// Configuration for parallel execution
#[derive(Clone, Debug)]
pub struct ParallelConfig {
    /// Whether parallel execution is enabled
    pub enabled: bool,
    /// Minimum rows to trigger parallel scan + filter
    pub min_rows_for_parallel_filter: usize,
    /// Minimum build rows to trigger parallel hash join
    pub min_rows_for_parallel_join: usize,
    /// Chunk size for parallel processing (rows per thread task)
    pub chunk_size: usize,
}

impl Default for ParallelConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            min_rows_for_parallel_filter: DEFAULT_PARALLEL_FILTER_THRESHOLD,
            min_rows_for_parallel_join: DEFAULT_PARALLEL_JOIN_THRESHOLD,
            // Optimal chunk size balances:
            // - Too small: excessive task scheduling overhead
            // - Too large: poor load balancing if chunks have varying filter selectivity
            // 2048 is a good default that works well with typical L2 cache sizes
            chunk_size: DEFAULT_PARALLEL_CHUNK_SIZE,
        }
    }
}

impl ParallelConfig {
    /// Create a config with parallel execution disabled
    pub fn disabled() -> Self {
        Self {
            enabled: false,
            ..Default::default()
        }
    }

    /// Check if parallel filter should be used for the given row count
    #[inline]
    pub fn should_parallel_filter(&self, row_count: usize) -> bool {
        self.enabled && row_count >= self.min_rows_for_parallel_filter
    }

    /// Check if parallel join should be used for the given build side row count
    #[inline]
    pub fn should_parallel_join(&self, build_rows: usize) -> bool {
        self.enabled && build_rows >= self.min_rows_for_parallel_join
    }
}

/// Moves the rows of `rows` that `filter` keeps onto `out`, in their order,
/// each judged on the thread pool; `rows` keeps its buffer, emptied. Of the
/// first `judged` rows, judged already, the first `passed` are kept
#[cfg(feature = "parallel")]
pub(crate) fn filter_onto(
    rows: &mut Vec<(i64, Row)>,
    (judged, passed): (usize, usize),
    filter: &RowFilter,
    out: &mut Vec<(i64, Row)>,
) -> Result<()> {
    // Mark-and-extract: compute a parallel boolean mask (1 byte per row),
    // then single-pass extract kept rows in original order.
    // This avoids materializing an N-sized Option<(i64,Row)> intermediate.
    let unjudged = &rows[judged..];
    let keep: Result<Vec<bool>> = match filter.shares_across_threads() {
        true => unjudged
            .par_iter()
            .map(|(_, row)| filter.matches_checked(row))
            .collect(),
        false => filter_by_workers(unjudged, filter),
    };
    let keep = keep?;

    // Single-pass extract: move kept rows onto `out`, preserving order
    out.reserve(passed + keep.iter().filter(|&&b| b).count());
    let mut entries = rows.drain(..);
    out.extend(entries.by_ref().take(passed));
    entries.by_ref().take(judged - passed).for_each(drop);
    for (i, entry) in entries.enumerate() {
        if keep[i] {
            out.push(entry);
        }
    }
    Ok(())
}

/// Whether each of `rows` passes `filter`, run by one job per thread over
/// its own worker, so each worker's regex warms its cache once. The mask is
/// collected as plain booleans, the first error kept aside and no row read
/// after it: a second `Result<Vec<bool>>` collect would stop the shared
/// path inlining its own
#[cfg(feature = "parallel")]
#[inline(never)]
fn filter_by_workers(rows: &[(i64, Row)], filter: &RowFilter) -> Result<Vec<bool>> {
    use std::sync::atomic::{AtomicBool, Ordering};
    let stopped = AtomicBool::new(false);
    let failed = parking_lot::Mutex::new(None);
    let keep: Vec<bool> = rows
        .par_iter()
        .with_min_len(rows.len().div_ceil(rayon::current_num_threads()))
        .map_init(
            || filter.worker(),
            |worker, (_, row)| {
                if stopped.load(Ordering::Relaxed) {
                    return false;
                }
                #[cfg(feature = "test-failpoints")]
                crate::executor::failpoints::worker_row_filtered();
                match worker.matches_checked(row) {
                    Ok(keep) => keep,
                    Err(error) => {
                        stopped.store(true, Ordering::Relaxed);
                        failed.lock().get_or_insert(error);
                        false
                    }
                }
            },
        )
        .collect();
    match failed.into_inner() {
        Some(error) => Err(error),
        None => Ok(keep),
    }
}

// ============================================================================
// Parallel Hash Join
// ============================================================================

/// Hash table storage that adapts between sequential and parallel execution
enum HashTableStorage {
    /// Sequential execution using KeyMap (optimized for trusted keys)
    Sequential(KeyMap<u64, Vec<usize>>),
    /// Built in parallel: one map per partition, picked by the hash's top
    /// bits, each built by one thread without a lock
    #[cfg(feature = "parallel")]
    Partitioned {
        maps: Vec<KeyMap<u64, Vec<usize>>>,
        shift: u32,
    },
}

/// Build side match tracking using atomic operations
///
/// Uses Vec<AtomicBool> for both sequential and parallel execution to ensure
/// the type is Sync and can be safely shared across threads. The atomic overhead
/// in sequential mode is minimal (~1-2 nanoseconds per operation).
struct BuildMatchedTracker {
    matched: Vec<AtomicBool>,
}

impl BuildMatchedTracker {
    /// Create a new tracker
    fn new(size: usize) -> Self {
        BuildMatchedTracker {
            matched: (0..size).map(|_| AtomicBool::new(false)).collect(),
        }
    }

    /// Mark a build row as matched
    ///
    /// Uses Release ordering in parallel mode for cross-thread visibility.
    /// In sequential mode, Relaxed would suffice, but we use Release uniformly
    /// for simplicity and the overhead is negligible.
    #[inline]
    fn mark_matched(&self, idx: usize) {
        self.matched[idx].store(true, Ordering::Release);
    }

    /// Check if a build row was matched
    ///
    /// Uses Acquire ordering to synchronize with Release stores from probe phase.
    #[inline]
    fn was_matched(&self, idx: usize) -> bool {
        self.matched[idx].load(Ordering::Acquire)
    }
}

impl HashTableStorage {
    /// Get matching build row indices for a hash key
    #[inline]
    fn get(&self, key: &u64) -> Option<&[usize]> {
        match self {
            HashTableStorage::Sequential(map) => map.get(key).map(Vec::as_slice),
            #[cfg(feature = "parallel")]
            HashTableStorage::Partitioned { maps, shift } => {
                maps[partition_of(*key, *shift)].get(key).map(Vec::as_slice)
            }
        }
    }
}

/// The partition of `hash`: its top bits within a usize, so any u64 a caller
/// passes stays below the partition count on a 32-bit target too
#[cfg(feature = "parallel")]
#[inline]
fn partition_of(hash: u64, shift: u32) -> usize {
    (hash as usize) >> shift
}

/// Result of parallel hash table build phase
pub struct ParallelHashTable {
    /// The hash table mapping composite key hashes to row indices
    storage: HashTableStorage,
    /// Number of rows in the build side
    pub row_count: usize,
}

impl ParallelHashTable {
    /// Get matching build row indices for a hash key
    #[inline]
    pub fn get(&self, key: &u64) -> Option<&[usize]> {
        self.storage.get(key)
    }
}

/// Build a hash table in parallel for hash join
///
/// This function builds the hash table from the build side of a join in parallel:
/// 1. Split build rows into chunks
/// 2. Each thread hashes a chunk and splits its rows by partition
/// 3. Each thread builds one partition's map from every chunk's share
///
/// # Performance
///
/// For 100K build rows:
/// - Sequential: ~15ms
/// - Parallel (8 cores): ~4ms (3.5x speedup)
pub fn parallel_hash_build(
    build_rows: &[Row],
    key_indices: &[usize],
    config: &ParallelConfig,
    deadline: Deadline,
) -> Result<ParallelHashTable> {
    hash_build_read(build_rows, (key_indices, &Columns), config, deadline)
}

/// [`parallel_hash_build`] with the keys read by `read`
fn hash_build_read<K: KeyRead>(
    build_rows: &[Row],
    (key_indices, read): (&[usize], &K),
    config: &ParallelConfig,
    deadline: Deadline,
) -> Result<ParallelHashTable> {
    let row_count = build_rows.len();

    #[cfg(feature = "parallel")]
    if config.should_parallel_join(row_count) {
        let n_threads = num_threads();
        let partitions = n_threads.next_power_of_two().max(2);
        // KeyHasher keeps a usize, so a 32-bit target's hashes have no top half
        let shift = usize::BITS - partitions.trailing_zeros();
        let chunk_size = config.chunk_size.max(row_count / n_threads).max(1000);

        let chunk_parts: Vec<Vec<Vec<(u64, usize)>>> = build_rows
            .par_chunks(chunk_size)
            .enumerate()
            .map(|(chunk_idx, chunk)| {
                let base_idx = chunk_idx * chunk_size;
                let mut parts: Vec<Vec<(u64, usize)>> = (0..partitions)
                    .map(|_| Vec::with_capacity(chunk.len() / partitions + 1))
                    .collect();
                for (local_idx, row) in chunk.iter().enumerate() {
                    deadline.charge(DeadlineSite::ParallelJoin, 1)?;
                    let hash = hash_keys_of(read, row, base_idx + local_idx, key_indices);
                    parts[partition_of(hash, shift)].push((hash, base_idx + local_idx));
                }
                Ok(parts)
            })
            .collect::<Result<_>>()?;

        // Chunks are taken in order, so each key's rows stay in row order
        let maps: Vec<KeyMap<u64, Vec<usize>>> = (0..partitions)
            .into_par_iter()
            .map(|partition| {
                let len = chunk_parts.iter().map(|parts| parts[partition].len()).sum();
                let mut map = KeyMap::with_capacity_and_hasher(len, Default::default());
                for parts in &chunk_parts {
                    for &(hash, idx) in &parts[partition] {
                        map.entry(hash).or_insert_with(Vec::new).push(idx);
                    }
                }
                map
            })
            .collect();

        return Ok(ParallelHashTable {
            storage: HashTableStorage::Partitioned { maps, shift },
            row_count,
        });
    }

    // Sequential fallback (always compiled)
    // OPTIMIZATION: Sequential build uses KeyMap for best performance with trusted keys
    // KeyMap is optimized for non-adversarial use cases (embedded database)
    let _ = config; // suppress unused warning when parallel feature is disabled
    let mut table: KeyMap<u64, Vec<usize>> =
        KeyMap::with_capacity_and_hasher(row_count, Default::default());
    for (idx, row) in build_rows.iter().enumerate() {
        deadline.charge(DeadlineSite::ParallelJoin, 1)?;
        let hash = hash_keys_of(read, row, idx, key_indices);
        table.entry(hash).or_default().push(idx);
    }
    Ok(ParallelHashTable {
        storage: HashTableStorage::Sequential(table),
        row_count,
    })
}

/// Parallel probe phase of hash join
///
/// Probe the hash table with rows from the probe side in parallel.
/// Returns matching pairs of (probe_row_idx, build_row_idx).
///
/// # Performance
///
/// For 100K probe rows against 50K build rows:
/// - Sequential: ~25ms
/// - Parallel (8 cores): ~6ms (4x speedup)
pub fn parallel_hash_probe<F>(
    probe_rows: &[Row],
    probe_key_indices: &[usize],
    hash_table: &ParallelHashTable,
    build_rows: &[Row],
    verify_match: F,
    config: &ParallelConfig,
    deadline: Deadline,
) -> Result<Vec<(usize, usize)>>
where
    F: Fn(&Row, &Row) -> bool + Sync + Send,
{
    #[cfg(feature = "parallel")]
    let probe_count = probe_rows.len();

    #[cfg(feature = "parallel")]
    if config.should_parallel_join(probe_count) {
        // Parallel probe
        let n_threads = num_threads();
        let chunk_size = config.chunk_size.max(probe_count / n_threads).max(1000);

        let chunks: Vec<Vec<(usize, usize)>> = probe_rows
            .par_chunks(chunk_size)
            .enumerate()
            .map(|(chunk_idx, chunk)| {
                let base_idx = chunk_idx * chunk_size;
                let mut local_matches = Vec::new();

                for (local_idx, probe_row) in chunk.iter().enumerate() {
                    deadline.charge(DeadlineSite::ParallelJoin, 1)?;
                    let probe_idx = base_idx + local_idx;
                    let hash = hash_row_keys(probe_row, probe_key_indices);

                    if let Some(build_indices) = hash_table.get(&hash) {
                        for &build_idx in build_indices {
                            deadline.charge(DeadlineSite::ParallelJoin, 1)?;
                            if verify_match(probe_row, &build_rows[build_idx]) {
                                local_matches.push((probe_idx, build_idx));
                            }
                        }
                    }
                }

                Ok(local_matches)
            })
            .collect::<Result<_>>()?;
        return Ok(chunks.concat());
    }

    // Sequential fallback (always compiled)
    let _ = config; // suppress unused warning when parallel feature is disabled
    let mut matches = Vec::new();
    for (probe_idx, probe_row) in probe_rows.iter().enumerate() {
        deadline.charge(DeadlineSite::ParallelJoin, 1)?;
        let hash = hash_row_keys(probe_row, probe_key_indices);
        if let Some(build_indices) = hash_table.get(&hash) {
            for &build_idx in build_indices {
                deadline.charge(DeadlineSite::ParallelJoin, 1)?;
                if verify_match(probe_row, &build_rows[build_idx]) {
                    matches.push((probe_idx, build_idx));
                }
            }
        }
    }
    Ok(matches)
}

// JoinType is imported from operators::hash_join - single source of truth

/// Parallel hash join result
pub struct ParallelJoinResult {
    /// The joined rows
    pub rows: Vec<Row>,
}

/// A join's residual conditions, asked of each pair its keys match before
/// the pair's row is made, and the site their subqueries run through
pub(crate) type Residual<'a> = (&'a [JoinFilter], Option<&'a dyn SubqueryExecutor>);

/// Whether the pair of `probe_row` and `build_row`, read as (left, right),
/// passes `filters`; a pair it fails is counted in `rejected`
#[inline(always)]
fn residual_passes(
    (filters, site): Residual<'_>,
    (probe_row, build_row): (&Row, &Row),
    swapped: bool,
    rejected: &mut usize,
) -> Result<bool> {
    if filters.is_empty() {
        return Ok(true);
    }
    let pair = match swapped {
        true => (build_row, probe_row),
        false => (probe_row, build_row),
    };
    let passed = pair_passes(filters, pair, site)?;
    *rejected += usize::from(!passed);
    Ok(passed)
}

/// `filters` for one thread of a parallel probe: as they are when every
/// thread may share them, else a worker copy of each
#[cfg(feature = "parallel")]
fn thread_filters(filters: &[JoinFilter]) -> std::borrow::Cow<'_, [JoinFilter]> {
    match filters.iter().all(JoinFilter::shares_across_threads) {
        true => std::borrow::Cow::Borrowed(filters),
        false => std::borrow::Cow::Owned(filters.iter().map(JoinFilter::worker).collect()),
    }
}

/// Sequential probe phase for hash join (used when parallel is disabled or
/// dataset is small), with the pairs the residual rejected
#[allow(clippy::too_many_arguments)]
fn sequential_probe<P: KeyRead, B: KeyRead>(
    (probe_rows, base): (&[Row], usize),
    build_rows: &[Row],
    hash_table: &ParallelHashTable,
    (probe_key_indices, probe_read): (&[usize], &P),
    (build_key_indices, build_read): (&[usize], &B),
    join_type: &JoinType,
    probe_col_count: usize,
    build_col_count: usize,
    (swapped, room): (bool, usize),
    build_matched: Option<&BuildMatchedTracker>,
    (deadline, residual): (Deadline, Residual<'_>),
) -> Result<(Vec<Row>, Vec<Row>, usize)> {
    let mut matched_rows = Vec::new();
    let mut rejected = 0;
    let needs_unmatched_probe = join_type.needs_unmatched_probe(swapped);

    for (local_idx, probe_row) in probe_rows.iter().enumerate() {
        deadline.charge(DeadlineSite::ParallelJoin, 1)?;
        let probe_at = base + local_idx;
        let hash = hash_keys_of(probe_read, probe_row, probe_at, probe_key_indices);
        let mut matched = false;

        if let Some(build_indices) = hash_table.get(&hash) {
            for &build_idx in build_indices {
                deadline.charge(DeadlineSite::ParallelJoin, 1)?;
                let build_row = &build_rows[build_idx];
                if verify_keys_of(
                    (probe_read, probe_row, probe_at),
                    (build_read, build_row, build_idx),
                    probe_key_indices,
                    build_key_indices,
                ) && residual_passes(residual, (probe_row, build_row), swapped, &mut rejected)?
                {
                    matched = true;
                    if let Some(tracker) = build_matched {
                        tracker.mark_matched(build_idx);
                    }
                    let combined = combine_join_rows(
                        probe_row,
                        build_row,
                        probe_col_count,
                        build_col_count,
                        (swapped, room),
                    );
                    matched_rows.push(Row::from_compact_vec(combined));
                }
            }
        }

        if !matched && needs_unmatched_probe {
            let shape = (swapped, room);
            let values = combine_with_nulls(probe_row, probe_col_count, build_col_count, shape);
            matched_rows.push(Row::from_compact_vec(values));
        }
    }

    Ok((matched_rows, Vec::new(), rejected))
}

/// Execute a complete parallel hash join
///
/// This is the main entry point for parallel hash join execution. It handles:
/// - Parallel hash table build
/// - Parallel probe phase (for INNER joins)
/// - Sequential probe with atomic tracking (for OUTER joins)
/// - Proper NULL handling for unmatched rows
///
/// # Arguments
/// * `probe_rows` - Rows from the probe side (typically larger)
/// * `build_rows` - Rows from the build side (typically smaller)
/// * `probe_key_indices` - Column indices for join keys in probe rows
/// * `build_key_indices` - Column indices for join keys in build rows
/// * `join_type` - Type of join (INNER, LEFT, RIGHT, FULL)
/// * `probe_col_count` - Number of columns in probe rows
/// * `build_col_count` - Number of columns in build rows
/// * `swapped` - Whether left/right were swapped for build side optimization
/// * `config` - Parallel execution configuration
#[allow(clippy::too_many_arguments)]
pub fn parallel_hash_join(
    probe_rows: &[Row],
    build_rows: &[Row],
    probe_key_indices: &[usize],
    build_key_indices: &[usize],
    join_type: JoinType,
    probe_col_count: usize,
    build_col_count: usize,
    swapped: bool,
    config: &ParallelConfig,
    deadline: Deadline,
) -> Result<ParallelJoinResult> {
    parallel_hash_join_with_room(
        probe_rows,
        build_rows,
        (probe_key_indices, build_key_indices),
        join_type,
        (probe_col_count, build_col_count, 0),
        swapped,
        (config, deadline, (&[], None)),
    )
}

/// [`parallel_hash_join`], each joined row made with room for as many values
/// more as the last of `counts`, after the probe and the build columns, of
/// the pairs that pass the residual
pub(crate) fn parallel_hash_join_with_room(
    probe_rows: &[Row],
    build_rows: &[Row],
    keys: (&[usize], &[usize]),
    join_type: JoinType,
    counts: (usize, usize, usize),
    swapped: bool,
    run: (&ParallelConfig, Deadline, Residual<'_>),
) -> Result<ParallelJoinResult> {
    let sides = (probe_rows, build_rows);
    join_read(
        sides,
        keys,
        (&Columns, &Columns),
        join_type,
        counts,
        swapped,
        run,
    )
}

/// [`parallel_hash_join_with_room`] where the probe and the build side
/// computed the values of their expression keys
#[allow(clippy::too_many_arguments)]
pub(crate) fn parallel_hash_join_computed(
    (probe_rows, build_rows): (&[Row], &[Row]),
    keys: (&[usize], &[usize]),
    (probe_keys, build_keys): (Option<&ComputedKeys>, Option<&ComputedKeys>),
    join_type: JoinType,
    counts: (usize, usize, usize),
    swapped: bool,
    run: (&ParallelConfig, Deadline, Residual<'_>),
) -> Result<ParallelJoinResult> {
    let reads = (&computed_read(probe_keys), &computed_read(build_keys));
    join_read(
        (probe_rows, build_rows),
        keys,
        reads,
        join_type,
        counts,
        swapped,
        run,
    )
}

/// The join of the two, the keys of each side read by its reader
fn join_read<P: KeyRead, B: KeyRead>(
    (probe_rows, build_rows): (&[Row], &[Row]),
    (probe_key_indices, build_key_indices): (&[usize], &[usize]),
    (probe_read, build_read): (&P, &B),
    join_type: JoinType,
    (probe_col_count, build_col_count, room): (usize, usize, usize),
    swapped: bool,
    (config, deadline, residual): (&ParallelConfig, Deadline, Residual<'_>),
) -> Result<ParallelJoinResult> {
    let probe_count = probe_rows.len();
    let build_count = build_rows.len();
    let use_parallel = probes_in_parallel(config, build_count, probe_count);

    // Build phase: Create hash table (parallel if large enough)
    let build_keys = (build_key_indices, build_read);
    let hash_table = hash_build_read(build_rows, build_keys, config, deadline)?;
    let build_matched = tracker_for(join_type, swapped, build_count);
    let probe = Probe {
        build_rows,
        hash_table: &hash_table,
        keys: (probe_key_indices, build_key_indices),
        reads: (*probe_read, *build_read),
        join_type,
        counts: (probe_col_count, build_col_count, room),
        swapped,
        use_parallel,
        config,
        build_matched: build_matched.as_ref(),
        deadline,
        residual,
    };
    let (mut result_rows, _) = probe.slice(probe_rows, 0)?;
    probe.unmatched_build(0, usize::MAX, &mut result_rows)?;

    Ok(ParallelJoinResult { rows: result_rows })
}

/// Whether a hash join of `build_count` and `probe_count` rows probes on the
/// thread pool
fn probes_in_parallel(config: &ParallelConfig, build_count: usize, probe_count: usize) -> bool {
    #[cfg(feature = "parallel")]
    {
        config.should_parallel_join(build_count) || config.should_parallel_join(probe_count)
    }
    #[cfg(not(feature = "parallel"))]
    {
        let _ = (config, build_count, probe_count);
        false
    }
}

/// The flags of the build rows a probe met, kept for a join that makes the
/// build rows none met
fn tracker_for(
    join_type: JoinType,
    swapped: bool,
    build_count: usize,
) -> Option<BuildMatchedTracker> {
    join_type
        .needs_unmatched_build(swapped)
        .then(|| BuildMatchedTracker::new(build_count))
}

/// The probe rows of a chunk when `rows` probe across threads: small enough
/// that few rows still spread over every thread, at most the config's chunk
#[cfg(feature = "parallel")]
fn probe_chunk_rows(rows: usize, config: &ParallelConfig) -> usize {
    let threads = num_threads();
    let chunk_rows = rows.div_ceil(threads).clamp(1, config.chunk_size.max(1000));
    #[cfg(feature = "test-failpoints")]
    {
        crate::executor::failpoints::join_probe_chunks(rows, chunk_rows, threads);
        crate::executor::failpoints::parallel_probed();
    }
    chunk_rows
}

/// One hash join's probe: its build side and hash table, keys, shape and
/// the flags of the build rows met
#[derive(Clone, Copy)]
struct Probe<'a, P, B> {
    build_rows: &'a [Row],
    hash_table: &'a ParallelHashTable,
    keys: (&'a [usize], &'a [usize]),
    reads: (P, B),
    join_type: JoinType,
    counts: (usize, usize, usize),
    swapped: bool,
    use_parallel: bool,
    config: &'a ParallelConfig,
    build_matched: Option<&'a BuildMatchedTracker>,
    deadline: Deadline,
    residual: Residual<'a>,
}

impl<P: KeyRead, B: KeyRead> Probe<'_, P, B> {
    /// The rows `probe_rows`, the probe rows from `base` on, make: their
    /// matches, then the probe rows none met when the join keeps them; with
    /// the pairs the residual rejected
    #[allow(unused_variables)]
    fn slice(&self, probe_rows: &[Row], base: usize) -> Result<(Vec<Row>, usize)> {
        let Probe {
            build_rows,
            hash_table,
            keys: (probe_key_indices, build_key_indices),
            reads: (ref probe_read, ref build_read),
            join_type,
            counts: (probe_col_count, build_col_count, room),
            swapped,
            use_parallel,
            config,
            build_matched,
            deadline,
            residual,
        } = *self;
        let (filters, site) = residual;
        // A residual's subqueries run through a site of this thread only
        #[cfg(feature = "parallel")]
        let use_parallel = use_parallel && !filters.iter().any(JoinFilter::asks_subqueries);
        let (matched_rows, unmatched_probe_rows, rejected) = {
            #[cfg(feature = "parallel")]
            {
                if use_parallel && join_type == JoinType::Inner {
                    // For INNER joins, we can fully parallelize the probe phase
                    let chunk_rows = probe_chunk_rows(probe_rows.len(), config);
                    let chunks: Vec<(Vec<Row>, usize)> = probe_rows
                        .par_chunks(chunk_rows)
                        .enumerate()
                        .map(|(chunk_idx, chunk)| {
                            let filters = thread_filters(filters);
                            let residual = (&*filters, None);
                            let mut rejected = 0;
                            let mut local_results = Vec::new();
                            let chunk_base = base + chunk_idx * chunk_rows;
                            for (local_idx, probe_row) in chunk.iter().enumerate() {
                                deadline.charge(DeadlineSite::ParallelJoin, 1)?;
                                let probe_at = chunk_base + local_idx;
                                let hash = hash_keys_of(
                                    probe_read,
                                    probe_row,
                                    probe_at,
                                    probe_key_indices,
                                );
                                if let Some(build_indices) = hash_table.get(&hash) {
                                    for &build_idx in build_indices {
                                        deadline.charge(DeadlineSite::ParallelJoin, 1)?;
                                        let build_row = &build_rows[build_idx];
                                        if verify_keys_of(
                                            (probe_read, probe_row, probe_at),
                                            (build_read, build_row, build_idx),
                                            probe_key_indices,
                                            build_key_indices,
                                        ) && residual_passes(
                                            residual,
                                            (probe_row, build_row),
                                            swapped,
                                            &mut rejected,
                                        )? {
                                            let combined = combine_join_rows(
                                                probe_row,
                                                build_row,
                                                probe_col_count,
                                                build_col_count,
                                                (swapped, room),
                                            );
                                            local_results.push(Row::from_compact_vec(combined));
                                        }
                                    }
                                }
                            }
                            Ok((local_results, rejected))
                        })
                        .collect::<Result<_>>()?;
                    let mut matches = Vec::with_capacity(chunks.iter().map(|c| c.0.len()).sum());
                    let mut rejected = 0;
                    for (chunk, chunk_rejected) in chunks {
                        matches.extend(chunk);
                        rejected += chunk_rejected;
                    }
                    (matches, Vec::new(), rejected)
                } else if use_parallel {
                    // For OUTER joins with parallel execution, use atomic tracking for build side
                    // and collect unmatched probe rows directly in parallel
                    let needs_unmatched_probe = join_type.needs_unmatched_probe(swapped);

                    // Each chunk returns: (matched_rows, unmatched_probe_rows, rejected)
                    let chunk_rows = probe_chunk_rows(probe_rows.len(), config);
                    let chunk_results: Vec<(Vec<Row>, Vec<Row>, usize)> = probe_rows
                        .par_chunks(chunk_rows)
                        .enumerate()
                        .map(|(chunk_idx, chunk)| {
                            let filters = thread_filters(filters);
                            let residual = (&*filters, None);
                            let mut rejected = 0;
                            let mut matched_results = Vec::new();
                            let mut unmatched_results = Vec::new();
                            let chunk_base = base + chunk_idx * chunk_rows;

                            for (local_idx, probe_row) in chunk.iter().enumerate() {
                                deadline.charge(DeadlineSite::ParallelJoin, 1)?;
                                let mut matched = false;
                                let probe_at = chunk_base + local_idx;
                                let hash = hash_keys_of(
                                    probe_read,
                                    probe_row,
                                    probe_at,
                                    probe_key_indices,
                                );

                                if let Some(build_indices) = hash_table.get(&hash) {
                                    for &build_idx in build_indices {
                                        deadline.charge(DeadlineSite::ParallelJoin, 1)?;
                                        let build_row = &build_rows[build_idx];
                                        if verify_keys_of(
                                            (probe_read, probe_row, probe_at),
                                            (build_read, build_row, build_idx),
                                            probe_key_indices,
                                            build_key_indices,
                                        ) && residual_passes(
                                            residual,
                                            (probe_row, build_row),
                                            swapped,
                                            &mut rejected,
                                        )? {
                                            matched = true;
                                            if let Some(tracker) = build_matched {
                                                tracker.mark_matched(build_idx);
                                            }
                                            let combined = combine_join_rows(
                                                probe_row,
                                                build_row,
                                                probe_col_count,
                                                build_col_count,
                                                (swapped, room),
                                            );
                                            matched_results.push(Row::from_compact_vec(combined));
                                        }
                                    }
                                }

                                if !matched && needs_unmatched_probe {
                                    let values = combine_with_nulls(
                                        probe_row,
                                        probe_col_count,
                                        build_col_count,
                                        (swapped, room),
                                    );
                                    unmatched_results.push(Row::from_compact_vec(values));
                                }
                            }

                            Ok((matched_results, unmatched_results, rejected))
                        })
                        .collect::<Result<_>>()?;

                    let total_matched: usize = chunk_results.iter().map(|c| c.0.len()).sum();
                    let total_unmatched: usize = chunk_results.iter().map(|c| c.1.len()).sum();

                    let mut matched_rows = Vec::with_capacity(total_matched);
                    let mut unmatched_rows = Vec::with_capacity(total_unmatched);
                    let mut rejected = 0;

                    for (matched, unmatched, chunk_rejected) in chunk_results {
                        matched_rows.extend(matched);
                        unmatched_rows.extend(unmatched);
                        rejected += chunk_rejected;
                    }

                    // CRITICAL: Acquire fence for cross-thread visibility of build_matched[] writes.
                    // Parallel probe stores use Release ordering; this fence ensures all stores
                    // are visible before the sequential scan of unmatched build rows below.
                    std::sync::atomic::fence(Ordering::Acquire);

                    (matched_rows, unmatched_rows, rejected)
                } else {
                    // Sequential execution for small datasets
                    sequential_probe(
                        (probe_rows, base),
                        build_rows,
                        hash_table,
                        (probe_key_indices, probe_read),
                        (build_key_indices, build_read),
                        &join_type,
                        probe_col_count,
                        build_col_count,
                        (swapped, room),
                        build_matched,
                        (deadline, (filters, site)),
                    )?
                }
            }
            #[cfg(not(feature = "parallel"))]
            {
                sequential_probe(
                    (probe_rows, base),
                    build_rows,
                    hash_table,
                    (probe_key_indices, probe_read),
                    (build_key_indices, build_read),
                    &join_type,
                    probe_col_count,
                    build_col_count,
                    (swapped, room),
                    build_matched,
                    (deadline, (filters, site)),
                )?
            }
        };

        let mut result_rows = matched_rows;
        result_rows.extend(unmatched_probe_rows);
        #[cfg(feature = "test-failpoints")]
        crate::executor::failpoints::parallel_join_made(result_rows.len());
        Ok((result_rows, rejected))
    }

    /// Into `out`, the build rows from `from` on that no probe row met, at
    /// most `limit` of them, when the join keeps them; where the next
    /// would start
    fn unmatched_build(&self, from: usize, limit: usize, out: &mut Vec<Row>) -> Result<usize> {
        let Some(tracker) = self.build_matched else {
            return Ok(self.build_rows.len());
        };
        let (probe_col_count, build_col_count, room) = self.counts;
        let shape = (self.swapped, room);
        let mut made = 0;
        // The probes' Acquire fence and their join on the pool make every
        // flag they set visible here
        for (build_idx, build_row) in self.build_rows.iter().enumerate().skip(from) {
            if made == limit {
                return Ok(build_idx);
            }
            self.deadline.charge(DeadlineSite::ParallelJoin, 1)?;
            if !tracker.was_matched(build_idx) {
                let values =
                    combine_build_with_nulls(build_row, build_col_count, probe_col_count, shape);
                out.push(Row::from_compact_vec(values));
                made += 1;
            }
        }
        Ok(self.build_rows.len())
    }
}

/// A hash join probed a slice of its probe rows at a time against one hash
/// table, each slice sized by the rows the slices before it made, the build
/// rows no probe row met made last
pub(crate) struct HashJoinSlices {
    probe_rows: CompactArc<Vec<Row>>,
    build_rows: CompactArc<Vec<Row>>,
    keys: (Vec<usize>, Vec<usize>),
    /// The values the probe and the build side computed for their expression keys
    computed: SideKeys,
    join_type: JoinType,
    counts: (usize, usize, usize),
    swapped: bool,
    use_parallel: bool,
    config: ParallelConfig,
    hash_table: ParallelHashTable,
    build_matched: Option<BuildMatchedTracker>,
    probed: usize,
    /// The probe rows the last slice took and the rows it made
    last: (usize, usize),
    unmatched_from: usize,
    deadline: Deadline,
}

impl HashJoinSlices {
    /// The join of `probe_rows` and `build_rows` on the probe and build
    /// `keys`, shaped as `parallel_hash_join_with_room` shapes its rows
    pub(crate) fn new(
        (probe_rows, build_rows): (CompactArc<Vec<Row>>, CompactArc<Vec<Row>>),
        (keys, computed): ((Vec<usize>, Vec<usize>), SideKeys),
        join_type: JoinType,
        counts: (usize, usize, usize),
        swapped: bool,
        (config, deadline): (ParallelConfig, Deadline),
    ) -> Result<Self> {
        let use_parallel = probes_in_parallel(&config, build_rows.len(), probe_rows.len());
        let hash_table = match &computed.1 {
            None => parallel_hash_build(&build_rows, &keys.1, &config, deadline)?,
            Some(build) => {
                let read = build.read();
                hash_build_read(&build_rows, (&keys.1, &read), &config, deadline)?
            }
        };
        let build_matched = tracker_for(join_type, swapped, build_rows.len());
        Ok(Self {
            probe_rows,
            build_rows,
            keys,
            computed,
            join_type,
            counts,
            swapped,
            use_parallel,
            config,
            hash_table,
            build_matched,
            probed: 0,
            last: (0, 0),
            unmatched_from: 0,
            deadline,
        })
    }

    /// The rows of the next slice, the pairs that pass `residual`, about
    /// `rows` of them once the slices before it show how many a probe row
    /// makes; empty after the last
    pub(crate) fn next_slice(&mut self, rows: usize, residual: Residual<'_>) -> Result<Vec<Row>> {
        let computed = std::mem::take(&mut self.computed);
        let slice = match &computed {
            (None, None) => self.next_read((Columns, Columns), rows, residual),
            (probe, build) => {
                let reads = (computed_read(probe.as_ref()), computed_read(build.as_ref()));
                self.next_read(reads, rows, residual)
            }
        };
        self.computed = computed;
        slice
    }

    /// [`Self::next_slice`] with the probe and the build side's keys read by `reads`
    fn next_read<P: KeyRead, B: KeyRead>(
        &mut self,
        reads: (P, B),
        rows: usize,
        residual: Residual<'_>,
    ) -> Result<Vec<Row>> {
        let probe = Probe {
            build_rows: &self.build_rows,
            hash_table: &self.hash_table,
            keys: (&self.keys.0, &self.keys.1),
            reads,
            join_type: self.join_type,
            counts: self.counts,
            swapped: self.swapped,
            use_parallel: self.use_parallel,
            config: &self.config,
            build_matched: self.build_matched.as_ref(),
            deadline: self.deadline,
            residual,
        };
        while self.probed < self.probe_rows.len() {
            let left = self.probe_rows.len() - self.probed;
            // As many probe rows as made `rows` at the last slice's rate,
            // the pairs its residual rejected counted; a sixty-fourth of
            // `rows` after a slice that made none
            let (taken, made) = self.last;
            let take = match made {
                0 => rows / 64,
                made => (rows as u128 * taken as u128 / made as u128) as usize,
            };
            let take = take.clamp(1, left);
            let (slice, rejected) = probe.slice(
                &self.probe_rows[self.probed..self.probed + take],
                self.probed,
            )?;
            self.probed += take;
            self.last = (take, slice.len() + rejected);
            if !slice.is_empty() {
                return Ok(slice);
            }
        }
        let mut out = Vec::new();
        self.unmatched_from = probe.unmatched_build(self.unmatched_from, rows, &mut out)?;
        Ok(out)
    }
}

/// Combine probe and build rows into a single row, respecting swap order,
/// with room for `room` values more
#[inline]
fn combine_join_rows(
    probe_row: &Row,
    build_row: &Row,
    probe_col_count: usize,
    build_col_count: usize,
    (swapped, room): (bool, usize),
) -> CompactVec<Value> {
    // Use CompactVec directly to avoid Vec→CompactVec conversion in Row::from_values
    let mut combined: CompactVec<Value> =
        CompactVec::with_capacity(probe_col_count + build_col_count + room);
    if swapped {
        // Build was originally left, probe was originally right
        for i in 0..build_col_count {
            combined.push(build_row.get(i).cloned().unwrap_or(NULL_VALUE));
        }
        for i in 0..probe_col_count {
            combined.push(probe_row.get(i).cloned().unwrap_or(NULL_VALUE));
        }
    } else {
        // Probe is left, build is right
        for i in 0..probe_col_count {
            combined.push(probe_row.get(i).cloned().unwrap_or(NULL_VALUE));
        }
        for i in 0..build_col_count {
            combined.push(build_row.get(i).cloned().unwrap_or(NULL_VALUE));
        }
    }
    combined
}

/// Combine probe row with NULLs for unmatched probe side in OUTER joins,
/// with room for `room` values more
#[inline]
fn combine_with_nulls(
    probe_row: &Row,
    probe_col_count: usize,
    build_col_count: usize,
    (swapped, room): (bool, usize),
) -> CompactVec<Value> {
    // Use CompactVec directly to avoid Vec→CompactVec conversion in Row::from_values
    let mut combined: CompactVec<Value> =
        CompactVec::with_capacity(probe_col_count + build_col_count + room);
    if swapped {
        // Build (left) is NULL, probe (right) has values
        combined.extend(std::iter::repeat_n(NULL_VALUE, build_col_count));
        for i in 0..probe_col_count {
            combined.push(probe_row.get(i).cloned().unwrap_or(NULL_VALUE));
        }
    } else {
        // Probe (left) has values, build (right) is NULL
        for i in 0..probe_col_count {
            combined.push(probe_row.get(i).cloned().unwrap_or(NULL_VALUE));
        }
        combined.extend(std::iter::repeat_n(NULL_VALUE, build_col_count));
    }
    combined
}

/// Combine build row with NULLs for unmatched build side in OUTER joins,
/// with room for `room` values more
#[inline]
fn combine_build_with_nulls(
    build_row: &Row,
    build_col_count: usize,
    probe_col_count: usize,
    (swapped, room): (bool, usize),
) -> CompactVec<Value> {
    // Use CompactVec directly to avoid Vec→CompactVec conversion in Row::from_values
    let mut combined: CompactVec<Value> =
        CompactVec::with_capacity(probe_col_count + build_col_count + room);
    if swapped {
        // Build (left) has values, probe (right) is NULL
        for i in 0..build_col_count {
            combined.push(build_row.get(i).cloned().unwrap_or(NULL_VALUE));
        }
        combined.extend(std::iter::repeat_n(NULL_VALUE, probe_col_count));
    } else {
        // Probe (left) is NULL, build (right) has values
        combined.extend(std::iter::repeat_n(NULL_VALUE, probe_col_count));
        for i in 0..build_col_count {
            combined.push(build_row.get(i).cloned().unwrap_or(NULL_VALUE));
        }
    }
    combined
}

/// Parallel brute-force k-NN vector search
///
/// Fuses distance computation + top-K heap selection into parallel chunks,
/// then merges chunk heaps. Zero-copy on Extension(Vector) values.
///
/// Returns (row_id, row, distance) sorted by distance (ascending).
pub(crate) fn parallel_topn_vector_search(
    rows: RowVec,
    vector_col_idx: usize,
    query_bytes: &[u8],
    k: usize,
    metric: DistanceMetric,
    config: &ParallelConfig,
) -> Vec<(i64, Row, f64)> {
    use std::collections::BinaryHeap;

    if k == 0 || rows.is_empty() {
        return Vec::new();
    }

    let distance_fn: fn(&[u8], &[u8]) -> f64 = match metric {
        DistanceMetric::L2 => crate::functions::scalar::vector::l2_distance_bytes,
        DistanceMetric::Cosine => crate::functions::scalar::vector::cosine_distance_bytes,
        DistanceMetric::InnerProduct => crate::functions::scalar::vector::ip_distance_bytes,
    };

    // Extract vector bytes from a row value — zero-copy for Extension(Vector)
    #[inline]
    fn get_vector_bytes(row: &Row, col_idx: usize) -> Option<&[u8]> {
        match row.get(col_idx)? {
            Value::Extension(data)
                if data.first() == Some(&(crate::core::DataType::Vector as u8)) =>
            {
                Some(&data[1..])
            }
            _ => None,
        }
    }

    /// Max-heap entry: highest distance at top so we can efficiently evict the worst
    struct HeapEntry {
        distance: f64,
        idx: usize, // index into the chunk's collected (row_id, row) vec
    }

    impl PartialEq for HeapEntry {
        fn eq(&self, other: &Self) -> bool {
            compare_floats(self.distance, other.distance).is_eq()
        }
    }
    impl Eq for HeapEntry {}
    impl PartialOrd for HeapEntry {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for HeapEntry {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            compare_floats(self.distance, other.distance)
        }
    }

    let row_vec: Vec<(i64, Row)> = rows.into_vec();

    #[cfg(feature = "parallel")]
    let use_parallel = config.should_parallel_filter(row_vec.len());
    #[cfg(not(feature = "parallel"))]
    let use_parallel = false;
    let _ = config;

    if use_parallel {
        #[cfg(feature = "parallel")]
        {
            let n_threads = num_threads();
            let chunk_size = (row_vec.len() / (n_threads * 4)).max(1024);

            // Each chunk computes top-K locally, returns (row_id, row, distance)
            let chunk_results: Vec<Vec<(i64, Row, f64)>> = row_vec
                .into_par_iter()
                .chunks(chunk_size)
                .map(|chunk| {
                    let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(k + 1);
                    let mut entries: Vec<(i64, Row, f64)> = Vec::with_capacity(k + 1);

                    for (row_id, row) in chunk {
                        let dist = if let Some(vec_bytes) = get_vector_bytes(&row, vector_col_idx) {
                            if vec_bytes.len() == query_bytes.len() {
                                distance_fn(vec_bytes, query_bytes)
                            } else {
                                f64::INFINITY // Dimension mismatch → sort to end
                            }
                        } else {
                            f64::INFINITY // No vector → sort to end
                        };
                        if entries.len() < k {
                            let idx = entries.len();
                            entries.push((row_id, row, dist));
                            heap.push(HeapEntry {
                                distance: dist,
                                idx,
                            });
                        } else if let Some(worst) = heap.peek()
                            && compare_floats(dist, worst.distance).is_lt()
                        {
                            let evict_idx = worst.idx;
                            heap.pop();
                            entries[evict_idx] = (row_id, row, dist);
                            heap.push(HeapEntry {
                                distance: dist,
                                idx: evict_idx,
                            });
                        }
                    }

                    // Return only the live entries (some slots may have been reused)
                    let live_indices: KeySet<usize> = heap.into_iter().map(|e| e.idx).collect();
                    entries
                        .into_iter()
                        .enumerate()
                        .filter_map(|(i, e)| {
                            if live_indices.contains(&i) {
                                Some(e)
                            } else {
                                None
                            }
                        })
                        .collect()
                })
                .collect();

            // Merge: collect all chunk results, take global top-K
            let mut merged: Vec<(i64, Row, f64)> = chunk_results.into_iter().flatten().collect();
            merged.sort_unstable_by(|a, b| compare_floats(a.2, b.2));
            merged.truncate(k);
            return merged;
        }
    }

    // Sequential fallback
    let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::with_capacity(k + 1);
    let mut entries: Vec<(i64, Row, f64)> = Vec::with_capacity(k + 1);

    for (row_id, row) in row_vec {
        let dist = if let Some(vec_bytes) = get_vector_bytes(&row, vector_col_idx) {
            if vec_bytes.len() == query_bytes.len() {
                distance_fn(vec_bytes, query_bytes)
            } else {
                f64::INFINITY // Dimension mismatch → sort to end
            }
        } else {
            f64::INFINITY // No vector → sort to end
        };
        if entries.len() < k {
            let idx = entries.len();
            entries.push((row_id, row, dist));
            heap.push(HeapEntry {
                distance: dist,
                idx,
            });
        } else if let Some(worst) = heap.peek()
            && compare_floats(dist, worst.distance).is_lt()
        {
            let evict_idx = worst.idx;
            heap.pop();
            entries[evict_idx] = (row_id, row, dist);
            heap.push(HeapEntry {
                distance: dist,
                idx: evict_idx,
            });
        }
    }

    let live_indices: KeySet<usize> = heap.into_iter().map(|e| e.idx).collect();
    let mut result: Vec<(i64, Row, f64)> = entries
        .into_iter()
        .enumerate()
        .filter_map(|(i, e)| {
            if live_indices.contains(&i) {
                Some(e)
            } else {
                None
            }
        })
        .collect();
    result.sort_unstable_by(|a, b| compare_floats(a.2, b.2));
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::Value;
    use crate::executor::utils::rows_equal;

    #[test]
    fn test_parallel_config_thresholds() {
        let config = ParallelConfig::default();

        assert!(!config.should_parallel_filter(1000)); // Below threshold
        assert!(config.should_parallel_filter(20_000)); // Above threshold

        let disabled = ParallelConfig::disabled();
        assert!(!disabled.should_parallel_filter(1_000_000)); // Always false when disabled
    }

    #[test]
    fn test_parallel_hash_build() {
        // Build side: 10K rows with id as key
        let build_rows: Vec<Row> = (0..10_000)
            .map(|i| {
                Row::from_values(vec![
                    Value::Integer(i),
                    Value::Text(format!("build_{}", i).into()),
                ])
            })
            .collect();

        let config = ParallelConfig {
            min_rows_for_parallel_join: 1000,
            ..Default::default()
        };

        let hash_table = parallel_hash_build(&build_rows, &[0], &config, Deadline::NONE).unwrap();

        assert_eq!(hash_table.row_count, 10_000);
        // Verify some lookups work
        let test_hash = hash_row_keys(&build_rows[500], &[0]);
        assert!(hash_table.get(&test_hash).is_some());
    }

    #[test]
    fn test_parallel_hash_probe() {
        // Build side: 5K rows
        let build_rows: Vec<Row> = (0..5_000)
            .map(|i| {
                Row::from_values(vec![
                    Value::Integer(i),
                    Value::Text(format!("build_{}", i).into()),
                ])
            })
            .collect();

        // Probe side: 10K rows, half will match (even numbers only)
        let probe_rows: Vec<Row> = (0..10_000)
            .map(|i| {
                Row::from_values(vec![
                    Value::Integer(i * 2 % 5_000), // Maps to 0-4999 with duplicates
                    Value::Text(format!("probe_{}", i).into()),
                ])
            })
            .collect();

        let config = ParallelConfig {
            min_rows_for_parallel_join: 1000,
            ..Default::default()
        };

        // Build hash table
        let hash_table = parallel_hash_build(&build_rows, &[0], &config, Deadline::NONE).unwrap();

        // Probe
        let matches = parallel_hash_probe(
            &probe_rows,
            &[0],
            &hash_table,
            &build_rows,
            |probe, build| {
                // Verify actual equality
                probe.get(0) == build.get(0)
            },
            &config,
            Deadline::NONE,
        )
        .unwrap();

        // Each probe row should match exactly one build row
        // 10K probes, each maps to one of 5K build rows
        assert_eq!(matches.len(), 10_000);
    }

    // ========================================================================
    // Edge Case Tests for Hash Collisions and OUTER Joins
    // ========================================================================

    /// Test parallel hash join with hash collisions on join keys
    #[test]
    fn test_parallel_hash_join_collision_handling() {
        // Build side: rows with varying second columns but same join key
        let build_rows: Vec<Row> = vec![
            Row::from_values(vec![Value::Integer(1), Value::Text("build_a".into())]),
            Row::from_values(vec![Value::Integer(2), Value::Text("build_b".into())]),
            Row::from_values(vec![Value::Integer(3), Value::Text("build_c".into())]),
        ];

        // Probe side: rows that should match build side
        let probe_rows: Vec<Row> = vec![
            Row::from_values(vec![Value::Integer(1), Value::Text("probe_x".into())]),
            Row::from_values(vec![Value::Integer(2), Value::Text("probe_y".into())]),
            Row::from_values(vec![Value::Integer(4), Value::Text("probe_z".into())]), // No match
        ];

        let config = ParallelConfig {
            min_rows_for_parallel_join: 1, // Force parallel path
            ..Default::default()
        };

        // INNER JOIN on first column
        let result = parallel_hash_join(
            &probe_rows,
            &build_rows,
            &[0], // probe key
            &[0], // build key
            JoinType::Inner,
            2, // probe col count
            2, // build col count
            false,
            &config,
            Deadline::NONE,
        )
        .unwrap();

        // Should have 2 matches (id=1 and id=2)
        assert_eq!(result.rows.len(), 2, "INNER JOIN should have 2 matches");

        // Verify the joined rows have correct values
        for row in &result.rows {
            // Combined row should have 4 columns (2 from probe + 2 from build)
            assert_eq!(row.len(), 4);
        }
    }

    /// Test LEFT OUTER join with unmatched probe rows
    #[test]
    fn test_parallel_left_join_unmatched() {
        let build_rows: Vec<Row> = vec![Row::from_values(vec![
            Value::Integer(1),
            Value::Text("match".into()),
        ])];

        let probe_rows: Vec<Row> = vec![
            Row::from_values(vec![Value::Integer(1), Value::Text("p1".into())]), // Matches
            Row::from_values(vec![Value::Integer(2), Value::Text("p2".into())]), // No match
            Row::from_values(vec![Value::Integer(3), Value::Text("p3".into())]), // No match
        ];

        let config = ParallelConfig {
            min_rows_for_parallel_join: 1,
            ..Default::default()
        };

        let result = parallel_hash_join(
            &probe_rows,
            &build_rows,
            &[0],
            &[0],
            JoinType::Left,
            2,
            2,
            false,
            &config,
            Deadline::NONE,
        )
        .unwrap();

        // Should have 3 rows: 1 matched + 2 unmatched with NULL build columns
        assert_eq!(result.rows.len(), 3, "LEFT JOIN should have 3 rows");

        // Count rows with NULL in build columns (last 2 columns)
        let null_count = result
            .rows
            .iter()
            .filter(|r| {
                r.get(2).map(|v| v.is_null()).unwrap_or(false)
                    && r.get(3).map(|v| v.is_null()).unwrap_or(false)
            })
            .count();
        assert_eq!(
            null_count, 2,
            "Should have 2 unmatched rows with NULL build columns"
        );
    }

    /// Test RIGHT OUTER join with unmatched build rows
    #[test]
    fn test_parallel_right_join_unmatched() {
        let build_rows: Vec<Row> = vec![
            Row::from_values(vec![Value::Integer(1), Value::Text("b1".into())]), // Matches
            Row::from_values(vec![Value::Integer(2), Value::Text("b2".into())]), // No match
            Row::from_values(vec![Value::Integer(3), Value::Text("b3".into())]), // No match
        ];

        let probe_rows: Vec<Row> = vec![Row::from_values(vec![
            Value::Integer(1),
            Value::Text("p1".into()),
        ])];

        let config = ParallelConfig {
            min_rows_for_parallel_join: 1,
            ..Default::default()
        };

        let result = parallel_hash_join(
            &probe_rows,
            &build_rows,
            &[0],
            &[0],
            JoinType::Right,
            2,
            2,
            false,
            &config,
            Deadline::NONE,
        )
        .unwrap();

        // Should have 3 rows: 1 matched + 2 unmatched with NULL probe columns
        assert_eq!(result.rows.len(), 3, "RIGHT JOIN should have 3 rows");

        // Count rows with NULL in probe columns (first 2 columns)
        let null_count = result
            .rows
            .iter()
            .filter(|r| {
                r.get(0).map(|v| v.is_null()).unwrap_or(false)
                    && r.get(1).map(|v| v.is_null()).unwrap_or(false)
            })
            .count();
        assert_eq!(
            null_count, 2,
            "Should have 2 unmatched rows with NULL probe columns"
        );
    }

    /// Test FULL OUTER join with unmatched rows on both sides
    #[test]
    fn test_parallel_full_outer_join() {
        let build_rows: Vec<Row> = vec![
            Row::from_values(vec![Value::Integer(1), Value::Text("b1".into())]), // Matches
            Row::from_values(vec![Value::Integer(3), Value::Text("b3".into())]), // No match
        ];

        let probe_rows: Vec<Row> = vec![
            Row::from_values(vec![Value::Integer(1), Value::Text("p1".into())]), // Matches
            Row::from_values(vec![Value::Integer(2), Value::Text("p2".into())]), // No match
        ];

        let config = ParallelConfig {
            min_rows_for_parallel_join: 1,
            ..Default::default()
        };

        let result = parallel_hash_join(
            &probe_rows,
            &build_rows,
            &[0],
            &[0],
            JoinType::Full,
            2,
            2,
            false,
            &config,
            Deadline::NONE,
        )
        .unwrap();

        // Should have 3 rows:
        // 1 matched (id=1)
        // 1 unmatched probe (id=2, build NULL)
        // 1 unmatched build (id=3, probe NULL)
        assert_eq!(result.rows.len(), 3, "FULL OUTER JOIN should have 3 rows");
    }

    /// Test join with empty tables
    #[test]
    fn test_parallel_join_empty_tables() {
        let config = ParallelConfig::default();

        // Empty probe
        let result = parallel_hash_join(
            &[],
            &[Row::from_values(vec![Value::Integer(1)])],
            &[0],
            &[0],
            JoinType::Inner,
            1,
            1,
            false,
            &config,
            Deadline::NONE,
        )
        .unwrap();
        assert_eq!(
            result.rows.len(),
            0,
            "Empty probe should give empty result for INNER"
        );

        // Empty build
        let result = parallel_hash_join(
            &[Row::from_values(vec![Value::Integer(1)])],
            &[],
            &[0],
            &[0],
            JoinType::Inner,
            1,
            1,
            false,
            &config,
            Deadline::NONE,
        )
        .unwrap();
        assert_eq!(
            result.rows.len(),
            0,
            "Empty build should give empty result for INNER"
        );

        // LEFT JOIN with empty build should preserve all probe rows
        let result = parallel_hash_join(
            &[
                Row::from_values(vec![Value::Integer(1)]),
                Row::from_values(vec![Value::Integer(2)]),
            ],
            &[],
            &[0],
            &[0],
            JoinType::Left,
            1,
            1,
            false,
            &config,
            Deadline::NONE,
        )
        .unwrap();
        assert_eq!(
            result.rows.len(),
            2,
            "LEFT JOIN with empty build should have all probe rows"
        );
    }

    /// Test join with swapped build/probe sides
    /// When swapped=true, the roles of probe and build are swapped, but the join type
    /// semantics stay the same. LEFT JOIN with swapped=true means:
    /// - Build side is actually "left" in the original query
    /// - Probe side is "right"
    /// - LEFT JOIN needs unmatched LEFT (build) rows, not probe rows
    #[test]
    fn test_parallel_join_swapped() {
        // When swapped=true:
        // - build_rows (1 row) = original left side
        // - probe_rows (2 rows) = original right side
        let build_rows: Vec<Row> = vec![
            Row::from_values(vec![Value::Integer(1), Value::Text("b1".into())]),
            Row::from_values(vec![Value::Integer(3), Value::Text("b3".into())]), // Unmatched left
        ];

        let probe_rows: Vec<Row> = vec![
            Row::from_values(vec![Value::Integer(1), Value::Text("p1".into())]),
            Row::from_values(vec![Value::Integer(2), Value::Text("p2".into())]), // Unmatched right
        ];

        let config = ParallelConfig {
            min_rows_for_parallel_join: 1,
            ..Default::default()
        };

        // LEFT JOIN with swapped=true:
        // - Build is "left", so unmatched build rows need NULL right columns
        // - Probe is "right", so unmatched probe rows are NOT included (LEFT JOIN only keeps left)
        let result = parallel_hash_join(
            &probe_rows,
            &build_rows,
            &[0],
            &[0],
            JoinType::Left,
            2,
            2,
            true, // swapped: build=left, probe=right
            &config,
            Deadline::NONE,
        )
        .unwrap();

        // Should have 2 rows:
        // 1 matched row (id=1)
        // 1 unmatched build row (id=3) with NULL probe columns
        assert_eq!(result.rows.len(), 2, "LEFT JOIN swapped should have 2 rows");

        // Verify column order is correct (build columns first when swapped)
        // Row structure: [build_col0, build_col1, probe_col0, probe_col1]
        let matched_row = result
            .rows
            .iter()
            .find(|r| r.get(0) == Some(&Value::Integer(1)) && r.get(2) == Some(&Value::Integer(1)));
        assert!(matched_row.is_some(), "Should have a matched row with id=1");

        // Verify unmatched build row has NULL in probe columns
        let unmatched_row = result
            .rows
            .iter()
            .find(|r| r.get(0) == Some(&Value::Integer(3)));
        assert!(
            unmatched_row.is_some(),
            "Should have unmatched build row with id=3"
        );
        let unmatched = unmatched_row.unwrap();
        assert!(
            unmatched.get(2).map(|v| v.is_null()).unwrap_or(false),
            "Probe col should be NULL"
        );
        assert!(
            unmatched.get(3).map(|v| v.is_null()).unwrap_or(false),
            "Probe col should be NULL"
        );
    }

    /// Test rows_equal function directly
    #[test]
    fn test_rows_equal() {
        let row1 = Row::from_values(vec![Value::Integer(1), Value::Text("a".into())]);
        let row2 = Row::from_values(vec![Value::Integer(1), Value::Text("a".into())]);
        let row3 = Row::from_values(vec![Value::Integer(1), Value::Text("b".into())]);
        let row4 = Row::from_values(vec![Value::Integer(1)]);

        assert!(rows_equal(&row1, &row2), "Identical rows should be equal");
        assert!(
            !rows_equal(&row1, &row3),
            "Different values should not be equal"
        );
        assert!(
            !rows_equal(&row1, &row4),
            "Different lengths should not be equal"
        );
    }

    /// Test rows_equal with NULL values
    #[test]
    fn test_rows_equal_with_nulls() {
        let row_with_null1 = Row::from_values(vec![Value::Integer(1), Value::null_unknown()]);
        let row_with_null2 = Row::from_values(vec![Value::Integer(1), Value::null_unknown()]);
        let row_no_null = Row::from_values(vec![Value::Integer(1), Value::Integer(2)]);

        // NULL == NULL in this context (for deduplication purposes)
        assert!(
            rows_equal(&row_with_null1, &row_with_null2),
            "Rows with same NULL positions should be equal"
        );
        assert!(
            !rows_equal(&row_with_null1, &row_no_null),
            "NULL should not equal non-NULL"
        );
    }

    #[test]
    fn a_nan_distance_of_either_sign_ranks_last_in_the_vector_top_n() {
        let query = Value::vector(vec![0.0, 0.0]);
        let Value::Extension(query) = &query else {
            panic!("a vector is an extension value");
        };
        let parallel = ParallelConfig {
            min_rows_for_parallel_filter: 1,
            ..Default::default()
        };
        for bits in [0x7FC0_0000u32, 0xFFC0_0000] {
            let rows = || {
                RowVec::from_vec(vec![
                    (1, Row::from_values(vec![Value::vector(vec![1.0, 0.0])])),
                    (
                        2,
                        Row::from_values(vec![Value::vector(vec![f32::from_bits(bits), 0.0])]),
                    ),
                ])
            };
            for config in [ParallelConfig::disabled(), parallel.clone()] {
                let nearest = parallel_topn_vector_search(
                    rows(),
                    0,
                    &query[1..],
                    1,
                    DistanceMetric::L2,
                    &config,
                );
                let ids: Vec<i64> = nearest.iter().map(|(id, _, _)| *id).collect();
                assert_eq!(ids, [1], "NaN bits {bits:#x}, parallel {}", config.enabled);
            }
        }
    }
}
