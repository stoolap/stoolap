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

//! Optimized hash table for join operations.
//!
//! This module provides a specialized hash table designed for the build phase
//! of hash joins. Key optimizations:
//!
//! 1. **Pre-allocated**: Sized upfront based on build side cardinality
//! 2. **Cache-efficient**: Linear probing within cache lines
//! 3. **Zero-allocation probe**: Iterator returns indices without allocation
//! 4. **Full hash stored**: Quick rejection without row access
//!
//! # Memory Layout
//!
//! ```text
//! JoinHashTable
//! ├── bucket_heads: Vec<i32>    [bucket_count]     // First entry index per bucket
//! ├── entries: Vec<HashEntry>   [row_count]        // One per build row
//! └── bucket_shift: u32                            // Bucket = top bits of hash * GOLDEN
//!
//! HashEntry (16 bytes, cache-aligned)
//! ├── hash: u64     // Full hash for quick rejection
//! ├── row_idx: u32  // Index into build rows
//! └── next: u32     // Next in chain (EMPTY = end)
//! ```

use std::hash::{Hash, Hasher};

use crate::common::KeyHasher;

use crate::core::{Row, Value};

use super::utils::values_equal;

/// Sentinel value indicating end of chain or empty bucket.
const EMPTY: u32 = u32::MAX;

/// Minimum number of buckets (must be power of 2).
const MIN_BUCKETS: usize = 16;

/// 2^64 over the golden ratio. The hash's own last multiplier is near
/// 2^64 / pi, whose top bits repeat for small dense keys (1 / pi is close to
/// 113 / 355), so the bucket is taken from the hash times this one
const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;

/// A hash entry in the join hash table.
///
/// Each entry represents one row from the build side.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct HashEntry {
    /// Full 64-bit hash for quick rejection during probe.
    /// Comparing hashes first avoids touching row data for non-matches.
    hash: u64,
    /// Index into the build rows vector.
    row_idx: u32,
    /// Index of next entry in the chain (EMPTY = end of chain).
    next: u32,
}

impl HashEntry {
    #[inline]
    fn new(hash: u64, row_idx: u32, next: u32) -> Self {
        Self {
            hash,
            row_idx,
            next,
        }
    }
}

/// Optimized hash table for join operations.
///
/// This hash table is specifically designed for the build phase of hash joins.
/// It uses chaining with linked entries stored in a flat vector for cache efficiency.
///
/// # Example
///
/// ```ignore
/// // Build phase
/// let mut table = JoinHashTable::with_capacity(build_rows.len());
/// for (idx, row) in build_rows.iter().enumerate() {
///     let hash = hash_row_keys(row, &key_indices);
///     table.insert(hash, idx as u32);
/// }
///
/// // Probe phase
/// for probe_row in probe_rows {
///     let hash = hash_row_keys(probe_row, &probe_key_indices);
///     for build_idx in table.probe(hash) {
///         // Verify actual key equality and produce output
///     }
/// }
/// ```
pub struct JoinHashTable {
    /// First entry index for each bucket (-1 if empty).
    /// Sized to a power of 2, indexed by `bucket`.
    bucket_heads: Vec<i32>,

    /// Flat storage of all entries.
    /// One entry per build row.
    entries: Vec<HashEntry>,

    /// 64 minus the bucket count's log2, see `bucket`
    bucket_shift: u32,
}

impl JoinHashTable {
    /// Create a new hash table with capacity for the given number of rows.
    ///
    /// The table is pre-allocated to avoid resizing during build.
    /// Bucket count is sized to achieve ~75% load factor.
    pub fn with_capacity(row_count: usize) -> Self {
        // Choose bucket count as next power of 2 >= row_count * 4/3
        // This gives us ~75% load factor
        let bucket_count = (row_count * 4 / 3).max(MIN_BUCKETS).next_power_of_two();

        Self {
            bucket_heads: vec![-1; bucket_count],
            entries: Vec::with_capacity(row_count),
            bucket_shift: 64 - bucket_count.trailing_zeros(),
        }
    }

    /// Create an empty hash table (for cases where build side is empty).
    #[cfg(test)]
    pub fn empty() -> Self {
        Self {
            bucket_heads: vec![-1; MIN_BUCKETS],
            entries: Vec::new(),
            bucket_shift: 64 - MIN_BUCKETS.trailing_zeros(),
        }
    }

    /// Build a hash table from rows using the specified key indices.
    ///
    /// This is the main entry point for creating a join hash table.
    pub fn build(rows: &[Row], key_indices: &[usize]) -> Self {
        Self::build_read(rows, key_indices, &Columns)
    }

    /// `build` with the keys read by `read`
    pub(crate) fn build_read<K: KeyRead>(rows: &[Row], key_indices: &[usize], read: &K) -> Self {
        let mut table = Self::with_capacity(rows.len());

        for (idx, row) in rows.iter().enumerate() {
            let hash = hash_keys_of(read, row, idx, key_indices);
            table.insert(hash, idx as u32);
        }

        table
    }

    /// Build hash table and populate bloom filter in a single pass.
    ///
    /// This is more efficient than building separately because we only
    /// extract and hash key values once for both structures.
    ///
    /// # Arguments
    /// * `rows` - Build side rows
    /// * `key_indices` - Indices of join key columns
    /// * `bloom_builder` - Bloom filter builder to populate
    ///
    /// # Returns
    /// The built hash table (bloom filter is populated in-place)
    pub fn build_with_bloom(
        rows: &[Row],
        key_indices: &[usize],
        bloom_builder: &mut crate::optimizer::bloom::BloomFilterBuilder,
    ) -> Self {
        let mut table = Self::with_capacity(rows.len());

        for (idx, row) in rows.iter().enumerate() {
            // Extract keys and compute hash once
            let hash = hash_row_keys(row, key_indices);

            // Insert into hash table
            table.insert(hash, idx as u32);

            // Insert into bloom filter using the same pre-computed hash
            // This avoids re-hashing the same key values
            bloom_builder.insert_raw_hash(hash);
        }

        table
    }

    /// `build` over one key column, filling a bloom filter too when one is
    /// given, and telling the kinds the column holds
    pub fn build_one_key(
        rows: &[Row],
        key_idx: usize,
        mut bloom_builder: Option<&mut crate::optimizer::bloom::BloomFilterBuilder>,
    ) -> (Self, u8) {
        let mut table = Self::with_capacity(rows.len());
        let key_indices = [key_idx];
        let mut kinds = 0;
        for (idx, row) in rows.iter().enumerate() {
            // The key read once, for its kind and for its hash
            let hash = match row.get(key_idx) {
                Some(value) => {
                    kinds |= crate::core::predicate::kind::of(value);
                    hash_key_value(value)
                }
                None => hash_row_keys(row, &key_indices),
            };
            table.insert(hash, idx as u32);
            if let Some(builder) = bloom_builder.as_deref_mut() {
                builder.insert_raw_hash(hash);
            }
        }
        (table, kinds)
    }

    /// The bucket of `hash`: the top bits of its product with `GOLDEN`,
    /// which every bit of the hash reaches
    #[inline(always)]
    fn bucket(&self, hash: u64) -> usize {
        (hash.wrapping_mul(GOLDEN) >> self.bucket_shift) as usize
    }

    /// Insert a row index with its pre-computed hash.
    ///
    /// # Arguments
    /// * `hash` - The hash of the row's key columns
    /// * `row_idx` - The index of the row in the build rows vector
    #[inline]
    pub fn insert(&mut self, hash: u64, row_idx: u32) {
        let bucket = self.bucket(hash);

        // Get current head of chain
        let old_head = self.bucket_heads[bucket];

        // Create new entry pointing to old head
        let entry_idx = self.entries.len() as u32;
        let next = if old_head >= 0 {
            old_head as u32
        } else {
            EMPTY
        };
        self.entries.push(HashEntry::new(hash, row_idx, next));

        // Update bucket head to point to new entry
        self.bucket_heads[bucket] = entry_idx as i32;
    }

    /// Probe the hash table for matching row indices.
    ///
    /// Returns an iterator that yields row indices for entries
    /// with matching hashes. The caller must verify actual key
    /// equality for each returned index (to handle hash collisions).
    ///
    /// This is a zero-allocation operation - the iterator only
    /// holds a reference to the table.
    #[inline]
    pub fn probe(&self, hash: u64) -> ProbeIter<'_> {
        let bucket = self.bucket(hash);
        let first = self.bucket_heads[bucket];

        ProbeIter {
            table: self,
            hash,
            current: first,
        }
    }

    /// Get the number of entries in the table.
    #[cfg(test)]
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Check if the table is empty.
    #[cfg(test)]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Zero-allocation iterator over probe results.
///
/// Yields row indices for entries whose hash matches the probe hash.
/// The caller must verify actual key equality for each returned index.
pub struct ProbeIter<'a> {
    table: &'a JoinHashTable,
    hash: u64,
    current: i32,
}

impl Iterator for ProbeIter<'_> {
    type Item = usize;

    #[inline]
    fn next(&mut self) -> Option<usize> {
        while self.current >= 0 {
            let entry = &self.table.entries[self.current as usize];
            self.current = if entry.next == EMPTY {
                -1
            } else {
                entry.next as i32
            };

            // Only return if hash matches (quick rejection for non-matches)
            if entry.hash == self.hash {
                return Some(entry.row_idx as usize);
            }
        }
        None
    }
}

// ============================================================================
// Hashing Utilities
// ============================================================================

/// Hash values at given indices using a get function.
///
/// This is a generic version that works with any type that provides indexed access
/// to values (Row, RowRef, etc.). Uses the same hash as hash_row_keys.
#[inline(always)]
pub fn hash_keys_with<'a, F>(key_indices: &[usize], get_value: F) -> u64
where
    F: Fn(usize) -> Option<&'a Value>,
{
    let mut hasher = KeyHasher::default();

    for &idx in key_indices {
        if let Some(value) = get_value(idx) {
            hash_value(&mut hasher, value);
        } else {
            // NULL marker - use a sentinel that's unlikely to collide
            0xDEADBEEF_u64.hash(&mut hasher);
        }
    }

    hasher.finish()
}

/// Hash row key columns into a single u64.
///
/// Uses KeyHasher which is optimized for trusted keys in embedded database context.
#[inline]
pub fn hash_row_keys(row: &Row, key_indices: &[usize]) -> u64 {
    hash_keys_with(key_indices, |idx| row.get(idx))
}

/// How a join side's key indices read a row: as its columns, or past the
/// side's columns as the values computed for its expression keys
pub(crate) trait KeyRead: Copy + Send + Sync {
    /// Key `idx` of `row`, the side's row at position `at`
    fn key<'r>(&'r self, row: &'r Row, at: usize, idx: usize) -> Option<&'r Value>;
}

/// A side whose keys are all its columns
#[derive(Clone, Copy)]
pub(crate) struct Columns;

impl KeyRead for Columns {
    #[inline(always)]
    fn key<'r>(&'r self, row: &'r Row, _at: usize, idx: usize) -> Option<&'r Value> {
        row.get(idx)
    }
}

/// The values a join side computed for its expression keys, `per_row` for
/// each of its rows in row order, read as the key indices from `width` on
#[derive(Debug, Default)]
pub(crate) struct ComputedKeys {
    pub(crate) width: usize,
    pub(crate) per_row: usize,
    pub(crate) values: Vec<Value>,
}

impl ComputedKeys {
    pub(crate) fn read(&self) -> Computed<'_> {
        Computed {
            width: self.width,
            per_row: self.per_row,
            values: &self.values,
        }
    }
}

/// The values two sides computed for their expression keys
pub(crate) type SideKeys = (Option<ComputedKeys>, Option<ComputedKeys>);

/// The reader of a side with `keys`, or of one with none, whose key
/// indices all read its columns
pub(crate) fn computed_read(keys: Option<&ComputedKeys>) -> Computed<'_> {
    match keys {
        Some(keys) => keys.read(),
        None => Computed {
            width: usize::MAX,
            per_row: 0,
            values: &[],
        },
    }
}

/// A side's columns, then its computed keys
#[derive(Clone, Copy)]
pub(crate) struct Computed<'a> {
    width: usize,
    per_row: usize,
    values: &'a [Value],
}

impl KeyRead for Computed<'_> {
    #[inline(always)]
    fn key<'r>(&'r self, row: &'r Row, at: usize, idx: usize) -> Option<&'r Value> {
        match idx.checked_sub(self.width) {
            None => row.get(idx),
            Some(slot) => self.values.get(at * self.per_row + slot),
        }
    }
}

/// [`hash_row_keys`] of the side's row at `at`, read by `read`
#[inline(always)]
pub(crate) fn hash_keys_of<K: KeyRead>(
    read: &K,
    row: &Row,
    at: usize,
    key_indices: &[usize],
) -> u64 {
    hash_keys_with(key_indices, |idx| read.key(row, at, idx))
}

/// The hash `hash_row_keys` gives a row whose one key is `value`
#[inline]
pub fn hash_key_value(value: &Value) -> u64 {
    let mut hasher = KeyHasher::default();
    hash_value(&mut hasher, value);
    hasher.finish()
}

/// Hash a single value into a hasher.
#[inline]
fn hash_value<H: Hasher>(hasher: &mut H, value: &Value) {
    // Delegate to Value's Hash impl: it upholds the cross-type numeric
    // constraint (Integer(5) and Float(5.0) hash equal), so an INTEGER
    // key lands in the same bucket as an equal FLOAT key and
    // values_equal decides the match exactly. The previous local
    // type-discriminated hasher made cross-type equi-joins return
    // zero rows
    value.hash(hasher);
}

/// Verify that two rows have equal key values.
///
/// Used after hash matching to confirm actual equality (handling hash collisions).
#[inline(always)]
pub fn verify_key_equality(row1: &Row, row2: &Row, indices1: &[usize], indices2: &[usize]) -> bool {
    verify_keys_of((&Columns, row1, 0), (&Columns, row2, 0), indices1, indices2)
}

/// [`verify_key_equality`] of two sides' rows, each read by its reader at
/// its position
#[inline(always)]
pub(crate) fn verify_keys_of<A: KeyRead, B: KeyRead>(
    (read1, row1, at1): (&A, &Row, usize),
    (read2, row2, at2): (&B, &Row, usize),
    indices1: &[usize],
    indices2: &[usize],
) -> bool {
    debug_assert_eq!(indices1.len(), indices2.len());

    // Fast path for single integer key (most common case: PK joins)
    if indices1.len() == 1 {
        let v1 = read1.key(row1, at1, indices1[0]);
        let v2 = read2.key(row2, at2, indices2[0]);
        return match (v1, v2) {
            (Some(Value::Integer(a)), Some(Value::Integer(b))) => a == b,
            (Some(a), Some(b)) => values_equal(a, b),
            _ => false,
        };
    }

    for (&idx1, &idx2) in indices1.iter().zip(indices2.iter()) {
        let v1 = read1.key(row1, at1, idx1);
        let v2 = read2.key(row2, at2, idx2);

        match (v1, v2) {
            (Some(Value::Integer(a)), Some(Value::Integer(b))) => {
                if a != b {
                    return false;
                }
            }
            (Some(a), Some(b)) => {
                if !values_equal(a, b) {
                    return false;
                }
            }
            (None, None) => {
                // NULL = NULL is false in SQL, but for join matching we want false anyway
                return false;
            }
            _ => return false,
        }
    }

    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_row(values: Vec<i64>) -> Row {
        Row::from_values(values.into_iter().map(Value::integer).collect())
    }

    #[test]
    fn test_basic_insert_and_probe() {
        let mut table = JoinHashTable::with_capacity(4);

        // Insert some entries
        table.insert(100, 0);
        table.insert(200, 1);
        table.insert(100, 2); // Same hash as first entry
        table.insert(300, 3);

        assert_eq!(table.len(), 4);

        // Probe for hash 100 should find entries 0 and 2
        let matches: Vec<_> = table.probe(100).collect();
        assert_eq!(matches.len(), 2);
        assert!(matches.contains(&0));
        assert!(matches.contains(&2));

        // Probe for hash 200 should find entry 1
        let matches: Vec<_> = table.probe(200).collect();
        assert_eq!(matches, vec![1]);

        // Probe for non-existent hash should find nothing
        let matches: Vec<_> = table.probe(999).collect();
        assert!(matches.is_empty());
    }

    #[test]
    fn test_build_from_rows() {
        let rows = vec![
            make_row(vec![1, 10]),
            make_row(vec![2, 20]),
            make_row(vec![1, 30]), // Same key as first row
            make_row(vec![3, 40]),
        ];

        let key_indices = vec![0]; // Key on first column
        let table = JoinHashTable::build(&rows, &key_indices);

        assert_eq!(table.len(), 4);

        // Probe for key=1
        let hash = hash_row_keys(&rows[0], &key_indices);
        let matches: Vec<_> = table.probe(hash).collect();
        assert_eq!(matches.len(), 2);
    }

    #[test]
    fn test_empty_table() {
        let table = JoinHashTable::empty();
        assert!(table.is_empty());
        assert_eq!(table.len(), 0);

        let matches: Vec<_> = table.probe(100).collect();
        assert!(matches.is_empty());
    }

    #[test]
    fn test_verify_key_equality() {
        let row1 = Row::from_values(vec![Value::integer(1), Value::text("hello")]);
        let row2 = Row::from_values(vec![Value::integer(1), Value::text("hello")]);
        let row3 = Row::from_values(vec![Value::integer(2), Value::text("hello")]);

        assert!(verify_key_equality(&row1, &row2, &[0, 1], &[0, 1]));
        assert!(!verify_key_equality(&row1, &row3, &[0, 1], &[0, 1]));
    }

    fn verify_pair(a: f64, b: f64) -> bool {
        let r1 = Row::from_values(vec![Value::Float(a)]);
        let r2 = Row::from_values(vec![Value::Float(b)]);
        verify_key_equality(&r1, &r2, &[0], &[0])
    }

    #[test]
    fn test_float_key_equality_ieee_semantics() {
        assert!(verify_pair(0.0, -0.0), "0.0 = -0.0 must join");
        assert!(
            verify_pair(f64::INFINITY, f64::INFINITY),
            "inf = inf must join"
        );
        assert!(
            verify_pair(f64::NAN, f64::NAN),
            "NaN convention: all NaNs join"
        );
        assert!(
            !verify_pair(0.5, 0.5 + f64::EPSILON),
            "epsilon-close is not equal"
        );
        assert!(!verify_pair(1.0, 1.5));
    }

    #[test]
    fn test_hash_row_keys() {
        let row1 = make_row(vec![1, 2, 3]);
        let row2 = make_row(vec![1, 2, 3]);
        let row3 = make_row(vec![1, 2, 4]);

        let indices = vec![0, 1];

        // Same keys should produce same hash
        assert_eq!(
            hash_row_keys(&row1, &indices),
            hash_row_keys(&row2, &indices)
        );

        // Different values in non-key column shouldn't affect hash
        let row4 = make_row(vec![1, 2, 999]);
        assert_eq!(
            hash_row_keys(&row1, &indices),
            hash_row_keys(&row4, &indices)
        );

        // Different keys should (usually) produce different hash
        // This isn't guaranteed but is very likely
        assert_ne!(hash_row_keys(&row1, &[0, 2]), hash_row_keys(&row3, &[0, 2]));
    }

    /// Entries a probe walks on average: its whole bucket, per key
    fn walked_per_probe(keys: &[i64]) -> f64 {
        let mut table = JoinHashTable::with_capacity(keys.len());
        for (at, &k) in keys.iter().enumerate() {
            table.insert(hash_key_value(&Value::integer(k)), at as u32);
        }
        let mut walked = 0usize;
        for &head in &table.bucket_heads {
            let mut len = 0usize;
            let mut at = head;
            while at >= 0 {
                len += 1;
                let next = table.entries[at as usize].next;
                at = if next == EMPTY { -1 } else { next as i32 };
            }
            walked += len * len;
        }
        walked as f64 / keys.len() as f64
    }

    #[test]
    fn keys_whose_hashes_share_low_bits_still_get_short_chains() {
        let keys: Vec<i64> = (0..49_152i64)
            .map(|k| k.wrapping_mul((1 << 29) + (1 << 45)))
            .collect();
        let average = walked_per_probe(&keys);
        assert!(average < 3.5, "{average:.2} entries walked per probe");
    }

    #[test]
    fn small_dense_keys_get_short_chains() {
        let dense: Vec<i64> = (1..=3000).collect();
        let picked: Vec<i64> = (1..=10_000).filter(|k| k * 7919 % 10 < 3).collect();
        for (shape, keys) in [("1..=3000", dense), ("30% of 1..=10000", picked)] {
            let average = walked_per_probe(&keys);
            assert!(
                average < 3.5,
                "{shape}: {average:.2} entries walked per probe"
            );
        }
    }

    #[test]
    fn test_chain_collision() {
        // Force collisions by using a small bucket count
        let mut table = JoinHashTable {
            bucket_heads: vec![-1; 4], // Only 4 buckets
            entries: Vec::new(),
            bucket_shift: 62,
        };

        let hashes: Vec<u64> = (0..).filter(|&h| table.bucket(h) == 0).take(4).collect();
        for (idx, &hash) in hashes.iter().enumerate() {
            table.insert(hash, idx as u32);
        }

        // Probe for each should find exactly one match
        for &hash in &hashes {
            assert_eq!(table.probe(hash).count(), 1);
        }
    }
}
