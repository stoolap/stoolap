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

//! Multi-Column Index implementation for composite key queries
//!
//! This module provides an optimized multi-column index that combines:
//! - Hash index for O(1) exact lookups
//! - Lazy BTree for range queries (built on first range query)
//! - Lazy prefix indexes for partial key queries (built on demand)
//!
//! ## Performance characteristics (100K rows benchmark):
//! - INSERT: ~134ms (lazy - only updates hash index)
//! - DELETE: ~243ms (lazy - only updates built indexes)
//! - FIND exact: ~1.1ms (O(1) hash lookup) - BEST
//! - FIND partial: ~47ms (includes one-time prefix index build)
//! - RANGE: ~30ms (includes one-time BTree build)
//!
//! ## Design
//!
//! The index uses lazy building strategy:
//! - `value_to_rows` hash is always maintained (for exact lookups)
//! - `sorted_values` BTree is built on first range query
//! - `prefix_indexes` are built on first partial query per prefix length

use parking_lot::RwLock;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Bound;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::Arc;

use crate::common::KeyMap;

use super::id_list::IdList;
use crate::core::{DataType, Error, IndexEntry, IndexType, Operator, Result, Value};
use crate::storage::traits::Index;

// ============================================================================
// CompositeKey - Ordered key for BTreeMap
// ============================================================================

/// A removed row's key, as the caller gave it, with the row's id
type RemovedRow<'a> = (&'a [Value], i64);

#[cfg(test)]
thread_local! {
    /// Walk orders built on this thread
    static ORDER_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Composite key for BTreeMap ordering
/// Wraps `Vec<Value>` with proper Ord implementation
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompositeKey(pub Vec<Value>);

impl PartialOrd for CompositeKey {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CompositeKey {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Compare element by element
        for (a, b) in self.0.iter().zip(other.0.iter()) {
            match a.cmp(b) {
                std::cmp::Ordering::Equal => continue,
                ord => return ord,
            }
        }
        // If all compared elements are equal, shorter is less
        self.0.len().cmp(&other.0.len())
    }
}

/// The least value past NULL: every value but NULL sorts at or after it
const PAST_NULL: Value = Value::Boolean(false);

/// The keys from `low` on, below `upper` when given
fn from_below<'k>(
    low: &'k CompositeKey,
    upper: Option<&'k CompositeKey>,
) -> (Bound<&'k CompositeKey>, Bound<&'k CompositeKey>) {
    (
        Bound::Included(low),
        upper.map_or(Bound::Unbounded, Bound::Excluded),
    )
}

/// A walk of the sorted keys in the order of their first
/// `nulls_first.len()` columns, each column's NULL keys first or last
struct KeyOrder<'a> {
    keys: &'a BTreeMap<CompositeKey, IdList>,
    ascending: bool,
    nulls_first: &'a [bool],
    /// The most rows tied across further columns that are gathered to be
    /// read by row id; past it the walk ends, declined
    tied_most: usize,
    declined: std::cell::Cell<bool>,
}

impl KeyOrder<'_> {
    /// Walks the keys starting with `prefix`, below `upper` when given, from
    /// the column after `prefix` on; false once `visit` stops
    fn walk(
        &self,
        prefix: &mut Vec<Value>,
        upper: Option<&CompositeKey>,
        visit: &mut dyn FnMut(i64, &[Value]) -> bool,
    ) -> bool {
        let Some(&nulls_first) = self.nulls_first.get(prefix.len()) else {
            return self.rows(prefix, upper, visit);
        };
        self.part(prefix, upper, nulls_first, visit)
            && self.part(prefix, upper, !nulls_first, visit)
    }

    /// Every row of the keys that start with `prefix`, below `upper`: they
    /// tie on the ordered columns, so they are read by row id. A lone key
    /// holds its ids in that order; several keys hold theirs apart, read
    /// together
    fn rows(
        &self,
        prefix: &[Value],
        upper: Option<&CompositeKey>,
        visit: &mut dyn FnMut(i64, &[Value]) -> bool,
    ) -> bool {
        let start = CompositeKey(prefix.to_vec());
        let mut range = self
            .keys
            .range((
                Bound::Included(&start),
                upper.map_or(Bound::Unbounded, Bound::Excluded),
            ))
            .take_while(|(key, _)| key.0.starts_with(prefix));
        let Some(first) = range.next() else {
            return true;
        };
        let Some(second) = range.next() else {
            return first.1.iter().all(|id| visit(id, &first.0 .0));
        };
        let mut tied: Vec<(i64, &[Value])> = Vec::new();
        for (key, rows) in [first, second].into_iter().chain(range) {
            if tied.len() + rows.len() > self.tied_most {
                self.declined.set(true);
                return false;
            }
            tied.extend(rows.iter().map(|id| (id, &key.0[..])));
        }
        tied.sort_unstable_by_key(|&(id, _)| id);
        tied.into_iter().all(|(id, key)| visit(id, key))
    }

    /// The keys starting with `prefix` whose next column is NULL when
    /// `null`, else the others, each value of that column in turn
    fn part(
        &self,
        prefix: &mut Vec<Value>,
        upper: Option<&CompositeKey>,
        null: bool,
        visit: &mut dyn FnMut(i64, &[Value]) -> bool,
    ) -> bool {
        let level = prefix.len();
        prefix.push(PAST_NULL);
        let past_null = CompositeKey(prefix.clone());
        prefix.pop();
        if null {
            prefix.push(Value::null_unknown());
            let walked = self.walk(prefix, Some(&past_null), visit);
            prefix.pop();
            return walked;
        }
        if self.ascending {
            let mut next = self.keys.range(from_below(&past_null, upper)).next();
            while let Some((key, _)) = next.filter(|(key, _)| key.0.starts_with(prefix)) {
                prefix.push(key.0[level].clone());
                let group = CompositeKey(prefix.clone());
                let walked = self.walk(prefix, upper, visit);
                // The next value: the first key past the group
                next = walked
                    .then(|| {
                        self.keys
                            .range(&group..)
                            .find(|(key, _)| !key.0.starts_with(prefix))
                    })
                    .flatten();
                prefix.pop();
                if !walked {
                    return false;
                }
            }
            return true;
        }
        // Descending, each group's keys lie below the group read before it
        let mut below = upper.cloned();
        while let Some((key, _)) = self
            .keys
            .range(from_below(&past_null, below.as_ref()))
            .next_back()
            .filter(|(key, _)| key.0.starts_with(prefix))
        {
            prefix.push(key.0[level].clone());
            let group = CompositeKey(prefix.clone());
            let walked = self.walk(prefix, below.as_ref(), visit);
            prefix.pop();
            if !walked {
                return false;
            }
            below = Some(group);
        }
        true
    }
}

impl std::hash::Hash for CompositeKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        for v in &self.0 {
            v.hash(state);
        }
    }
}

// ============================================================================
// MultiColumnIndex - Optimized multi-column index with lazy building
// ============================================================================

/// Multi-Column Index with lazy BTree and prefix index building
///
/// Combines hash index (always maintained) with lazy BTree (for range queries)
/// and lazy prefix indexes (for partial key queries).
///
/// ## Key features:
/// - O(1) exact lookups via hash index
/// - Lazy BTree building on first range query
/// - Lazy prefix index building on first partial query
/// - Fast INSERT/DELETE (only updates hash index until queries trigger builds)
///
/// ## Implementation:
/// - `value_to_rows`: KeyMap<CompositeKey, IdList> for exact lookups (always maintained)
/// - `sorted_values`: BTreeMap for RANGE queries (lazy built)
/// - `prefix_indexes`: Vec of KeyMaps for partial queries (lazy built)
pub struct MultiColumnIndex {
    name: String,
    table_name: String,
    column_names: Vec<String>,
    column_ids: Vec<i32>,
    data_types: Vec<DataType>,
    is_unique: bool,
    /// What the index holds, shared with every object bound to its columns
    data: Arc<MultiColumnData>,
}

/// A multi-column index's data and the state that changes with it
pub struct MultiColumnData {
    closed: AtomicBool,

    /// Main BTree index for range queries - LAZY built on first range query
    sorted_values: RwLock<BTreeMap<CompositeKey, IdList>>,
    btree_built: AtomicBool,

    /// Hash index for exact lookups (full key) - always maintained
    value_to_rows: RwLock<KeyMap<CompositeKey, IdList>>,

    /// Prefix indexes: LAZY built on first partial query
    /// Index 0 = first column, Index 1 = first two columns, etc.
    prefix_indexes: Vec<RwLock<KeyMap<CompositeKey, IdList>>>,
    prefix_built: Vec<AtomicBool>,

    /// Per prefix group, its rows ordered by the column after the prefix:
    /// built when a walk first asks for the group, kept up to date by adds and
    /// removes of any size, dropped by a large batch add and rebuilt on a walk.
    /// Writers touch it last, after the sorted keys a build reads, and a
    /// build holds its write lock from that read to the insert, so a row is
    /// either in the group when it is built or added to it afterwards.
    walk_orders: RwLock<WalkOrders>,
}

type WalkOrders = KeyMap<CompositeKey, BTreeSet<(Value, i64)>>;

impl std::ops::Deref for MultiColumnIndex {
    type Target = MultiColumnData;

    fn deref(&self) -> &MultiColumnData {
        &self.data
    }
}

impl std::fmt::Debug for MultiColumnIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MultiColumnIndex")
            .field("name", &self.name)
            .field("table_name", &self.table_name)
            .field("column_names", &self.column_names)
            .field("column_ids", &self.column_ids)
            .field("is_unique", &self.is_unique)
            .field(
                "btree_built",
                &self.btree_built.load(AtomicOrdering::Relaxed),
            )
            .field("closed", &self.closed.load(AtomicOrdering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl MultiColumnIndex {
    pub fn new(
        name: String,
        table_name: String,
        column_names: Vec<String>,
        column_ids: Vec<i32>,
        data_types: Vec<DataType>,
        is_unique: bool,
        expected_rows: usize,
    ) -> Self {
        let num_cols = column_names.len();
        let mut prefix_indexes = Vec::with_capacity(num_cols);
        let mut prefix_built = Vec::with_capacity(num_cols);
        for _ in 0..num_cols {
            prefix_indexes.push(RwLock::new(KeyMap::default()));
            prefix_built.push(AtomicBool::new(false));
        }

        Self {
            name,
            table_name,
            column_names,
            column_ids,
            data_types,
            is_unique,
            data: Arc::new(MultiColumnData {
                closed: AtomicBool::new(false),
                sorted_values: RwLock::new(BTreeMap::new()),
                btree_built: AtomicBool::new(false),
                value_to_rows: RwLock::new(if expected_rows > 0 {
                    KeyMap::with_capacity_and_hasher(expected_rows, Default::default())
                } else {
                    KeyMap::default()
                }),
                prefix_indexes,
                prefix_built,
                walk_orders: RwLock::new(KeyMap::default()),
            }),
        }
    }

    /// An add batch this large drops the built walk orders; they come back on
    /// the next walk, cheaper than updating them row by row
    const WALK_ORDER_BATCH_DROP: usize = 1024;

    /// Rows removed per lock acquisition in a batch removal
    const REMOVE_CHUNK_ROWS: usize = 8192;

    /// Enter `row_id` into the built order of every prefix group of `values`
    fn order_insert(&self, values: &[Value], row_id: i64) {
        Self::order_insert_in(&mut self.walk_orders.write(), values, row_id);
    }

    fn order_insert_in(orders: &mut WalkOrders, values: &[Value], row_id: i64) {
        let mut prefix = CompositeKey(Vec::with_capacity(values.len()));
        for prefix_len in 1..values.len() {
            prefix.0.push(values[prefix_len - 1].clone());
            if let Some(order) = orders.get_mut(&prefix) {
                order.insert((values[prefix_len].clone(), row_id));
            }
        }
    }

    fn order_remove(&self, values: &[Value], row_id: i64) {
        Self::order_remove_in(&mut self.walk_orders.write(), values, row_id);
    }

    fn order_remove_in(orders: &mut WalkOrders, values: &[Value], row_id: i64) {
        let mut prefix = CompositeKey(Vec::with_capacity(values.len()));
        for prefix_len in 1..values.len() {
            prefix.0.push(values[prefix_len - 1].clone());
            if let Some(order) = orders.get_mut(&prefix) {
                order.remove(&(values[prefix_len].clone(), row_id));
            }
        }
    }

    fn orders_built(&self) -> bool {
        !self.walk_orders.read().is_empty()
    }

    /// Build BTree index lazily from hash index (on first range query)
    fn ensure_btree_built(&self) {
        if self.btree_built.load(AtomicOrdering::Acquire) {
            return;
        }

        // Acquire both locks to prevent race condition:
        // We need to ensure no inserts happen between reading hash and setting btree_built
        let value_to_rows = self.value_to_rows.read();
        let mut sorted_values = self.sorted_values.write();

        // Double-check after acquiring write lock
        if self.btree_built.load(AtomicOrdering::Acquire) {
            return;
        }

        // Build BTree from hash index (holding read lock prevents concurrent inserts)
        for (key, rows) in value_to_rows.iter() {
            sorted_values.insert(key.clone(), rows.clone());
        }

        // Set flag before releasing locks - subsequent inserts will see btree_built=true
        // and will add to the BTree themselves
        self.btree_built.store(true, AtomicOrdering::Release);
    }

    /// Build prefix index lazily from main hash index (on first partial query)
    fn ensure_prefix_built(&self, prefix_len: usize) {
        if prefix_len == 0 || prefix_len > self.prefix_built.len() {
            return;
        }

        let idx = prefix_len - 1;
        if self.prefix_built[idx].load(AtomicOrdering::Acquire) {
            return;
        }

        // Acquire both locks to prevent race condition:
        // Holding value_to_rows read lock blocks concurrent inserts (which need write lock)
        let value_to_rows = self.value_to_rows.read();
        let mut prefix_index = self.prefix_indexes[idx].write();

        // Double-check after acquiring write lock
        if self.prefix_built[idx].load(AtomicOrdering::Acquire) {
            return;
        }

        // Build prefix index from the full keys (read lock prevents concurrent inserts).
        // Gather each prefix's row ids unsorted, then sort once: a sorted insert per
        // row is quadratic in the rows per key.
        let mut gathered: KeyMap<CompositeKey, Vec<i64>> = KeyMap::default();
        for (key, rows) in value_to_rows.iter() {
            if key.0.len() >= prefix_len {
                let prefix_key = CompositeKey(key.0[..prefix_len].to_vec());
                gathered.entry(prefix_key).or_default().extend(rows.iter());
            }
        }
        for (prefix_key, mut rows) in gathered {
            rows.sort_unstable();
            rows.dedup();
            prefix_index.insert(prefix_key, IdList::from_sorted(rows));
        }

        // Set flag before releasing locks - subsequent inserts will see prefix_built=true
        self.prefix_built[idx].store(true, AtomicOrdering::Release);
    }

    /// Removes each entry's row from every structure a key at a time. The
    /// keys are sorted with the ids and looked up through one reused key:
    /// nothing is allocated per row.
    fn remove_entries(&self, entries: &[(i64, &[Value])]) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        if self.closed.load(AtomicOrdering::Acquire) {
            return Err(Error::IndexClosed);
        }
        let num_cols = self.column_ids.len();
        let by_key = |a: &RemovedRow, b: &RemovedRow| a.0.cmp(b.0).then(a.1.cmp(&b.1));
        let mut removed: Vec<RemovedRow> = entries
            .iter()
            .filter(|(_, values)| values.len() == num_cols)
            .map(|&(row_id, values)| (values, row_id))
            .collect();
        let mut scratch = CompositeKey(Vec::with_capacity(num_cols));
        let mut ids: Vec<i64> = Vec::with_capacity(removed.len());

        // The locks are taken per chunk so a reader waits for one chunk of
        // a seal's removal, not for all of it
        for part in removed.chunks_mut(Self::REMOVE_CHUNK_ROWS) {
            part.sort_unstable_by(by_key);
            let mut value_to_rows = self.value_to_rows.write();
            for run in part.chunk_by(|a, b| a.0 == b.0) {
                Self::fill_key(&mut scratch, run[0].0);
                ids.clear();
                ids.extend(run.iter().map(|(_, row_id)| *row_id));
                if let Some(rows) = value_to_rows.get_mut(&scratch) {
                    rows.remove_sorted(&ids);
                    if rows.is_empty() {
                        value_to_rows.remove(&scratch);
                    }
                }
            }
        }
        if removed.is_empty() {
            return Ok(());
        }
        removed.sort_unstable_by(by_key);

        if self.btree_built.load(AtomicOrdering::Acquire) {
            let mut sorted_values = self.sorted_values.write();
            for run in removed.chunk_by(|a, b| a.0 == b.0) {
                Self::fill_key(&mut scratch, run[0].0);
                ids.clear();
                ids.extend(run.iter().map(|(_, row_id)| *row_id));
                if let Some(rows) = sorted_values.get_mut(&scratch) {
                    rows.remove_sorted(&ids);
                    if rows.is_empty() {
                        sorted_values.remove(&scratch);
                    }
                }
            }
        }

        for prefix_len in 1..num_cols {
            let idx = prefix_len - 1;
            if !self.prefix_built[idx].load(AtomicOrdering::Acquire) {
                continue;
            }
            let mut prefix_index = self.prefix_indexes[idx].write();
            let same_prefix =
                |a: &RemovedRow, b: &RemovedRow| a.0[..prefix_len] == b.0[..prefix_len];
            for run in removed.chunk_by(same_prefix) {
                Self::fill_key(&mut scratch, &run[0].0[..prefix_len]);
                ids.clear();
                ids.extend(run.iter().map(|(_, row_id)| *row_id));
                // Sorted by the full key first: a prefix's ids come in runs
                ids.sort_unstable();
                if let Some(rows) = prefix_index.get_mut(&scratch) {
                    rows.remove_sorted(&ids);
                    if rows.is_empty() {
                        prefix_index.remove(&scratch);
                    }
                }
            }
        }

        // The built orders stay: each prefix's order is looked up once for the
        // rows of that prefix, which `removed` holds together
        if self.orders_built() {
            let mut orders = self.walk_orders.write();
            for prefix_len in 1..num_cols {
                let same_prefix =
                    |a: &RemovedRow, b: &RemovedRow| a.0[..prefix_len] == b.0[..prefix_len];
                for run in removed.chunk_by(same_prefix) {
                    Self::fill_key(&mut scratch, &run[0].0[..prefix_len]);
                    if let Some(order) = orders.get_mut(&scratch) {
                        for (key, row_id) in run {
                            order.remove(&(key[prefix_len].clone(), *row_id));
                        }
                        if order.is_empty() {
                            orders.remove(&scratch);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// `key` as the lookup key `scratch`, reusing its buffer
    fn fill_key(scratch: &mut CompositeKey, key: &[Value]) {
        scratch.0.clear();
        scratch.0.extend_from_slice(key);
    }

    /// Refuses the entries if a unique key among them is held by a row
    /// other than its own that `given_up` does not take out, or is put in
    /// twice; called under the write lock of `value_to_rows`
    fn check_added(
        &self,
        value_to_rows: &KeyMap<CompositeKey, IdList>,
        entries: &[(i64, &[Value])],
        given_up: &mut super::GivenUp<'_>,
    ) -> Result<()> {
        // Pre-check unique constraints if this is a unique index
        if self.is_unique {
            // Build a set of keys in this batch for intra-batch duplicate detection
            let mut batch_keys: KeyMap<CompositeKey, i64> =
                KeyMap::with_capacity_and_hasher(entries.len(), Default::default());

            for &(row_id, values) in entries {
                // Skip if any value is NULL (NULL doesn't violate uniqueness)
                let has_null = values.iter().any(|v| v.is_null());
                if has_null {
                    continue;
                }

                let key = CompositeKey(values.to_vec());

                // Check intra-batch duplicates
                if let Some(&existing_row_id) = batch_keys.get(&key)
                    && existing_row_id != row_id
                {
                    return Err(Error::unique_constraint(
                        &self.name,
                        self.column_names.join(", "),
                        values.to_vec(),
                    ));
                }

                // Check against existing index
                if let Some(existing_rows) = value_to_rows.get(&key)
                    && existing_rows
                        .iter()
                        .any(|id| id != row_id && !given_up.gives_up(id, values))
                {
                    return Err(Error::unique_constraint(
                        &self.name,
                        self.column_names.join(", "),
                        values.to_vec(),
                    ));
                }

                batch_keys.insert(key, row_id);
            }
        }
        Ok(())
    }

    /// Check uniqueness constraint (must be called while holding write lock on value_to_rows)
    fn check_unique_constraint_locked(
        &self,
        key: &CompositeKey,
        row_id: i64,
        value_to_rows: &KeyMap<CompositeKey, IdList>,
    ) -> Result<()> {
        if !self.is_unique {
            return Ok(());
        }
        // NULL values don't violate uniqueness
        for v in &key.0 {
            if v.is_null() {
                return Ok(());
            }
        }

        if let Some(rows) = value_to_rows.get(key)
            && !rows.is_empty()
            && !rows.contains(row_id)
        {
            return Err(Error::unique_constraint(
                &self.name,
                self.column_names.join(", "),
                key.0.to_vec(),
            ));
        }
        Ok(())
    }
}

impl Index for MultiColumnIndex {
    fn name(&self) -> &str {
        &self.name
    }

    fn add(&self, values: &[Value], row_id: i64, _ref_id: i64) -> Result<()> {
        if self.closed.load(AtomicOrdering::Acquire) {
            return Err(Error::IndexClosed);
        }

        let num_cols = self.column_ids.len();
        if values.len() != num_cols {
            return Err(Error::internal(format!(
                "expected {} values, got {}",
                num_cols,
                values.len()
            )));
        }

        let key = CompositeKey(values.to_vec());

        let mut value_to_rows = self.value_to_rows.write();

        // Check uniqueness while holding write lock (atomic check + insert)
        self.check_unique_constraint_locked(&key, row_id, &value_to_rows)?;

        // Check if BTree needs update before we move key
        let btree_needs_update = self.btree_built.load(AtomicOrdering::Acquire);

        // Add to hash index (for exact lookups) - ALWAYS maintained
        // Clone key once for hash index, keep original for BTree
        // Insert in sorted order for O(N+M) merge operations
        let key_for_hash = key.clone();
        let hash_rows = value_to_rows.entry(key_for_hash).or_default();
        hash_rows.insert(row_id);

        // Release the main lock BEFORE acquiring BTree/prefix locks
        // This ensures consistent lock ordering across all code paths
        drop(value_to_rows);

        // Update BTree only if it was already built
        if btree_needs_update {
            let mut sorted_values = self.sorted_values.write();
            let btree_rows = sorted_values.entry(key).or_default();
            btree_rows.insert(row_id);
        }

        // Update prefix indexes only if they were already built
        // Insert in sorted order for O(N+M) merge operations
        for prefix_len in 1..num_cols {
            let idx = prefix_len - 1;
            if self.prefix_built[idx].load(AtomicOrdering::Acquire) {
                let mut prefix_index = self.prefix_indexes[idx].write();
                let prefix_key = CompositeKey(values[..prefix_len].to_vec());
                let prefix_rows = prefix_index.entry(prefix_key).or_default();
                prefix_rows.insert(row_id);
            }
        }

        if self.orders_built() {
            self.order_insert(values, row_id);
        }

        Ok(())
    }

    fn remove(&self, values: &[Value], row_id: i64, _ref_id: i64) -> Result<()> {
        if self.closed.load(AtomicOrdering::Acquire) {
            return Err(Error::IndexClosed);
        }

        let key = CompositeKey(values.to_vec());

        // LAZY: Only update the hash index here
        {
            let mut value_to_rows = self.value_to_rows.write();

            // Remove from hash index (row_ids are sorted, use binary search)
            if let Some(rows) = value_to_rows.get_mut(&key) {
                rows.remove(row_id);
                if rows.is_empty() {
                    value_to_rows.remove(&key);
                }
            }
        }

        // Only update BTree if it was built (row_ids are sorted, use binary search)
        if self.btree_built.load(AtomicOrdering::Acquire) {
            let mut sorted_values = self.sorted_values.write();
            if let Some(rows) = sorted_values.get_mut(&key) {
                rows.remove(row_id);
                if rows.is_empty() {
                    sorted_values.remove(&key);
                }
            }
        }

        // Only update prefix indexes if they were built (row_ids are sorted, use binary search)
        for prefix_len in 1..values.len() {
            let idx = prefix_len - 1;
            if self.prefix_built[idx].load(AtomicOrdering::Acquire) {
                let prefix_key = CompositeKey(values[..prefix_len].to_vec());
                let mut prefix_index = self.prefix_indexes[idx].write();
                if let Some(rows) = prefix_index.get_mut(&prefix_key) {
                    rows.remove(row_id);
                    if rows.is_empty() {
                        prefix_index.remove(&prefix_key);
                    }
                }
            }
        }

        if self.orders_built() {
            self.order_remove(values, row_id);
        }

        Ok(())
    }

    fn add_batch_slice(&self, entries: &[(i64, &[Value])]) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }

        if self.closed.load(AtomicOrdering::Acquire) {
            return Err(Error::IndexClosed);
        }

        let num_cols = self.column_ids.len();

        // Validate all entries first
        for &(_row_id, values) in entries {
            if values.len() != num_cols {
                return Err(Error::internal(format!(
                    "expected {} values, got {}",
                    num_cols,
                    values.len()
                )));
            }
        }

        // Acquire the write lock ONCE for the entire batch
        let mut value_to_rows = self.value_to_rows.write();

        // Reserve capacity to reduce reallocations
        value_to_rows.reserve(entries.len());

        // Check if BTree needs update
        let btree_needs_update = self.btree_built.load(AtomicOrdering::Acquire);

        self.check_added(&value_to_rows, entries, &mut super::GivenUp::new(&[]))?;

        // Now add all entries
        for &(row_id, values) in entries {
            let key = CompositeKey(values.to_vec());

            // Add to hash index - insert in sorted order
            let hash_rows = value_to_rows.entry(key).or_default();
            hash_rows.insert(row_id);
        }

        // Release the main lock before updating BTree/prefix indexes
        drop(value_to_rows);

        // Update BTree only if it was already built
        if btree_needs_update {
            let mut sorted_values = self.sorted_values.write();
            for &(row_id, values) in entries {
                let key = CompositeKey(values.to_vec());
                let btree_rows = sorted_values.entry(key).or_default();
                btree_rows.insert(row_id);
            }
        }

        // Update prefix indexes only if they were already built
        for prefix_len in 1..num_cols {
            let idx = prefix_len - 1;
            if self.prefix_built[idx].load(AtomicOrdering::Acquire) {
                let mut prefix_index = self.prefix_indexes[idx].write();
                for &(row_id, values) in entries {
                    let prefix_key = CompositeKey(values[..prefix_len].to_vec());
                    let prefix_rows = prefix_index.entry(prefix_key).or_default();
                    prefix_rows.insert(row_id);
                }
            }
        }

        if self.orders_built() {
            if entries.len() >= Self::WALK_ORDER_BATCH_DROP {
                self.walk_orders.write().clear();
            } else {
                for &(row_id, values) in entries {
                    self.order_insert(values, row_id);
                }
            }
        }

        Ok(())
    }

    fn remove_batch_slice(&self, entries: &[(i64, &[Value])]) -> Result<()> {
        self.remove_entries(entries)
    }

    /// Each part of the index takes the entries out and in under its own
    /// lock: a row whose key moves within a prefix stays in the prefix
    fn replace_batch_slice(
        &self,
        removed: &[(i64, &[Value])],
        added: &[(i64, &[Value])],
    ) -> Result<()> {
        // Only one of the two: nothing passes between rows
        if added.is_empty() {
            return self.remove_entries(removed);
        }
        if removed.is_empty() {
            return self.add_batch_slice(added);
        }
        if self.closed.load(AtomicOrdering::Acquire) {
            return Err(Error::IndexClosed);
        }
        let num_cols = self.column_ids.len();
        if let Some(&(_, values)) = added.iter().find(|(_, values)| values.len() != num_cols) {
            return Err(Error::internal(format!(
                "expected {} values, got {}",
                num_cols,
                values.len()
            )));
        }
        let removed: Vec<(i64, &[Value])> = (removed.iter().copied())
            .filter(|(_, values)| values.len() == num_cols)
            .collect();
        let mut scratch = CompositeKey(Vec::with_capacity(num_cols));
        // One hashed part, its keys `key_len` long: `removed` out, then
        // `added` in
        let swap_keyed =
            |map: &mut KeyMap<CompositeKey, IdList>, key_len: usize, scratch: &mut CompositeKey| {
                for &(row_id, values) in &removed {
                    Self::fill_key(scratch, &values[..key_len]);
                    if let Some(rows) = map.get_mut(&*scratch) {
                        rows.remove(row_id);
                        if rows.is_empty() {
                            map.remove(&*scratch);
                        }
                    }
                }
                for &(row_id, values) in added {
                    let key = CompositeKey(values[..key_len].to_vec());
                    map.entry(key).or_default().insert(row_id);
                }
            };

        let mut value_to_rows = self.value_to_rows.write();
        self.check_added(&value_to_rows, added, &mut super::GivenUp::new(&removed))?;
        swap_keyed(&mut value_to_rows, num_cols, &mut scratch);
        drop(value_to_rows);

        if self.btree_built.load(AtomicOrdering::Acquire) {
            let mut sorted_values = self.sorted_values.write();
            for &(row_id, values) in &removed {
                Self::fill_key(&mut scratch, values);
                if let Some(rows) = sorted_values.get_mut(&scratch) {
                    rows.remove(row_id);
                    if rows.is_empty() {
                        sorted_values.remove(&scratch);
                    }
                }
            }
            for &(row_id, values) in added {
                let key = CompositeKey(values.to_vec());
                sorted_values.entry(key).or_default().insert(row_id);
            }
        }

        for prefix_len in 1..num_cols {
            if self.prefix_built[prefix_len - 1].load(AtomicOrdering::Acquire) {
                swap_keyed(
                    &mut self.prefix_indexes[prefix_len - 1].write(),
                    prefix_len,
                    &mut scratch,
                );
            }
        }

        if self.orders_built() {
            let mut orders = self.walk_orders.write();
            // As an add batch this large does
            if removed.len().max(added.len()) >= Self::WALK_ORDER_BATCH_DROP {
                orders.clear();
            } else {
                for &(row_id, values) in &removed {
                    Self::order_remove_in(&mut orders, values, row_id);
                }
                for &(row_id, values) in added {
                    Self::order_insert_in(&mut orders, values, row_id);
                }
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
            name: self.name.clone(),
            table_name: self.table_name.clone(),
            column_names: column_names.to_vec(),
            column_ids: column_ids.to_vec(),
            data_types: self.data_types.clone(),
            is_unique: self.is_unique,
            data: Arc::clone(&self.data),
        })
    }

    fn index_type(&self) -> IndexType {
        IndexType::MultiColumn
    }

    fn is_unique(&self) -> bool {
        self.is_unique
    }

    fn find(&self, values: &[Value]) -> Result<Vec<IndexEntry>> {
        if self.closed.load(AtomicOrdering::Acquire) {
            return Err(Error::IndexClosed);
        }

        if values.is_empty() || values.len() > self.column_ids.len() {
            return Err(Error::internal("invalid value count"));
        }

        let key = CompositeKey(values.to_vec());

        if values.len() == self.column_ids.len() {
            // Exact match - use full key hash index (O(1))
            let value_to_rows = self.value_to_rows.read();
            if let Some(row_ids) = value_to_rows.get(&key) {
                return Ok(row_ids
                    .iter()
                    .map(|row_id| IndexEntry { row_id, ref_id: 0 })
                    .collect());
            }
            return Ok(vec![]);
        }

        // Partial match - LAZY build prefix index if needed
        self.ensure_prefix_built(values.len());

        let prefix_index = self.prefix_indexes[values.len() - 1].read();
        if let Some(row_ids) = prefix_index.get(&key) {
            return Ok(row_ids
                .iter()
                .map(|row_id| IndexEntry { row_id, ref_id: 0 })
                .collect());
        }
        Ok(vec![])
    }

    fn find_range(
        &self,
        min: &[Value],
        max: &[Value],
        min_inclusive: bool,
        max_inclusive: bool,
    ) -> Result<Vec<IndexEntry>> {
        if self.closed.load(AtomicOrdering::Acquire) {
            return Err(Error::IndexClosed);
        }

        // LAZY build BTree if needed
        self.ensure_btree_built();

        let sorted_values = self.sorted_values.read();
        let mut results = Vec::new();
        let min_key = CompositeKey(min.to_vec());
        let max_key = CompositeKey(max.to_vec());

        // Determine range bounds
        let start = if min.is_empty() {
            Bound::Unbounded
        } else if min_inclusive {
            Bound::Included(min_key.clone())
        } else {
            Bound::Excluded(min_key.clone())
        };

        let end = if max.is_empty() {
            Bound::Unbounded
        } else if max_inclusive {
            Bound::Included(max_key.clone())
        } else {
            Bound::Excluded(max_key.clone())
        };

        for (key, row_ids) in sorted_values.range((start, Bound::Unbounded)) {
            if super::btree::past_end(key, &end) {
                break;
            }
            let mut matches = true;

            // Post-check for PARTIAL key bounds only.
            // When bounds have fewer elements than the stored composite key,
            // the BTree range over-includes keys that share the prefix but
            // don't satisfy column-wise semantics. E.g., Excluded([1]) includes
            // [1,5] (composite [1,5] > [1]), but for `col1 > 1` we need col1 strictly > 1.
            //
            // When bounds have the same number of elements as the key (full key),
            // the BTree's CompositeKey::Ord already gives correct results and
            // no post-filtering is needed.

            // Check min bounds (only for partial key prefix)
            if !min.is_empty() && min.len() < key.0.len() {
                for (i, min_val) in min.iter().enumerate() {
                    let cmp = key.0[i].cmp(min_val);
                    if min_inclusive {
                        if cmp == std::cmp::Ordering::Less {
                            matches = false;
                            break;
                        }
                    } else if cmp != std::cmp::Ordering::Greater {
                        matches = false;
                        break;
                    }
                }
            }

            // Check max bounds (only for partial key prefix)
            if matches && !max.is_empty() && max.len() < key.0.len() {
                for (i, max_val) in max.iter().enumerate() {
                    let cmp = key.0[i].cmp(max_val);
                    if max_inclusive {
                        if cmp == std::cmp::Ordering::Greater {
                            matches = false;
                            break;
                        }
                    } else if cmp != std::cmp::Ordering::Less {
                        matches = false;
                        break;
                    }
                }
            }

            if matches {
                for row_id in row_ids.iter() {
                    results.push(IndexEntry { row_id, ref_id: 0 });
                }
            }
        }

        Ok(results)
    }

    fn find_with_operator(&self, op: Operator, values: &[Value]) -> Result<Vec<IndexEntry>> {
        match op {
            Operator::Eq => self.find(values),
            Operator::Lt => self.find_range(&[], values, false, false),
            Operator::Lte => self.find_range(&[], values, false, true),
            Operator::Gt => self.find_range(values, &[], false, false),
            Operator::Gte => self.find_range(values, &[], true, false),
            _ => Err(Error::internal(format!("unsupported operator {:?}", op))),
        }
    }

    fn walk_prefix_ordered(
        &self,
        prefix: &[Value],
        lower: Option<(&Value, bool)>,
        upper: Option<(&Value, bool)>,
        ascending: bool,
        visit: &mut dyn FnMut(i64, &Value) -> bool,
    ) -> bool {
        let walked = prefix.len();
        if self.closed.load(AtomicOrdering::Acquire)
            || walked == 0
            || walked >= self.column_ids.len()
        {
            return false;
        }
        let group = CompositeKey(prefix.to_vec());
        // The sorted keys are built outside the order lock: their build
        // takes the key map's lock too
        self.ensure_btree_built();
        // A built group is read under the shared lock; a missing one is built
        // under the exclusive lock, checked again once that is held
        let orders = {
            let orders = self.walk_orders.read();
            if orders.contains_key(&group) {
                orders
            } else {
                drop(orders);
                let mut orders = self.walk_orders.write();
                if !orders.contains_key(&group) {
                    #[cfg(test)]
                    ORDER_BUILDS.with(|b| b.set(b.get() + 1));
                    // The group's keys sort together, from the prefix on
                    let sorted_values = self.sorted_values.read();
                    let mut entries: Vec<(Value, i64)> = Vec::new();
                    for (key, rows) in sorted_values.range(group.clone()..) {
                        if !key.0.starts_with(prefix) {
                            break;
                        }
                        entries.extend(rows.iter().map(|row_id| (key.0[walked].clone(), row_id)));
                    }
                    drop(sorted_values);
                    entries.sort_unstable();
                    orders.insert(group.clone(), entries.into_iter().collect());
                }
                parking_lot::RwLockWriteGuard::downgrade(orders)
            }
        };
        let Some(order) = orders.get(&group) else {
            return true;
        };
        let start = match lower {
            Some((value, true)) => Bound::Included((value.clone(), i64::MIN)),
            Some((value, false)) => Bound::Excluded((value.clone(), i64::MAX)),
            None => Bound::Unbounded,
        };
        let end = match upper {
            Some((value, true)) => Bound::Included((value.clone(), i64::MAX)),
            Some((value, false)) => Bound::Excluded((value.clone(), i64::MIN)),
            None => Bound::Unbounded,
        };
        // Bounds that cross, or meet with one side open, hold nothing
        if let (
            Bound::Included(low) | Bound::Excluded(low),
            Bound::Included(high) | Bound::Excluded(high),
        ) = (&start, &end)
        {
            let open = matches!(start, Bound::Excluded(_)) || matches!(end, Bound::Excluded(_));
            if low > high || (low == high && open) {
                return true;
            }
        }
        if ascending {
            for (value, row_id) in order.range((start, end)) {
                if !visit(*row_id, value) {
                    break;
                }
            }
            return true;
        }
        // Keys from the highest, the ids of one key from the oldest
        let mut range = order.range((start.clone(), end)).rev().peekable();
        while let Some((value, row_id)) = range.next() {
            if range.peek().is_none_or(|(next, _)| next != value) {
                if !visit(*row_id, value) {
                    break;
                }
                continue;
            }
            let run = (
                Bound::Included((value.clone(), i64::MIN)),
                Bound::Included((value.clone(), *row_id)),
            );
            for (value, row_id) in order.range(run) {
                if !visit(*row_id, value) {
                    return true;
                }
            }
            let below = Bound::Excluded((value.clone(), i64::MIN));
            range = order.range((start.clone(), below)).rev().peekable();
        }
        true
    }

    fn walk_keys_ordered(
        &self,
        ascending: bool,
        nulls_first: &[bool],
        tied_most: usize,
        visit: &mut dyn FnMut(i64, &[Value]) -> bool,
    ) -> bool {
        if self.closed.load(AtomicOrdering::Acquire)
            || nulls_first.is_empty()
            || nulls_first.len() > self.column_ids.len()
        {
            return false;
        }
        self.ensure_btree_built();
        let sorted_values = self.sorted_values.read();
        let order = KeyOrder {
            keys: &sorted_values,
            ascending,
            nulls_first,
            tied_most,
            declined: std::cell::Cell::new(false),
        };
        order.walk(&mut Vec::with_capacity(nulls_first.len()), None, visit);
        !order.declined.get()
    }

    fn get_row_ids_equal_into(&self, values: &[Value], buffer: &mut Vec<i64>) {
        if self.closed.load(AtomicOrdering::Acquire) {
            return;
        }

        if values.is_empty() || values.len() > self.column_ids.len() {
            return;
        }

        let key = CompositeKey(values.to_vec());

        if values.len() == self.column_ids.len() {
            // Exact match - use full key hash index (O(1))
            let value_to_rows = self.value_to_rows.read();
            if let Some(row_ids) = value_to_rows.get(&key) {
                // extend_from_slice uses memcpy for efficient bulk copy
                row_ids.copy_into(buffer);
            }
            return;
        }

        // Partial match - LAZY build prefix index if needed
        self.ensure_prefix_built(values.len());

        let prefix_index = self.prefix_indexes[values.len() - 1].read();
        if let Some(row_ids) = prefix_index.get(&key) {
            row_ids.copy_into(buffer);
        }
    }

    /// A key of every column only: its list's length is read before a copy
    fn get_row_ids_equal_capped_into(
        &self,
        values: &[Value],
        max: usize,
        buffer: &mut Vec<i64>,
    ) -> Option<crate::storage::traits::CappedEqual> {
        use crate::storage::traits::CappedEqual;
        if values.len() != self.column_ids.len() {
            return None;
        }
        if self.closed.load(AtomicOrdering::Acquire) {
            return Some(CappedEqual::Copied);
        }
        let key = CompositeKey(values.to_vec());
        let value_to_rows = self.value_to_rows.read();
        if let Some(row_ids) = value_to_rows.get(&key) {
            if row_ids.len() > max {
                return Some(CappedEqual::OverCap);
            }
            row_ids.copy_into(buffer);
        }
        Some(CappedEqual::Copied)
    }

    // Uses default trait implementation: get_row_ids_in_range delegates to get_row_ids_in_range_into

    fn clear(&self) -> Result<()> {
        self.walk_orders.write().clear();
        self.sorted_values.write().clear();
        self.btree_built.store(false, AtomicOrdering::Release);
        self.value_to_rows.write().clear();
        for (prefix_index, built_flag) in self.prefix_indexes.iter().zip(self.prefix_built.iter()) {
            prefix_index.write().clear();
            built_flag.store(false, AtomicOrdering::Release);
        }
        Ok(())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_keys_walk_places_each_columns_nulls_where_it_is_asked() {
        let index = MultiColumnIndex::new(
            "idx".into(),
            "t".into(),
            vec!["a".into(), "b".into(), "c".into()],
            vec![0, 1, 2],
            vec![DataType::Integer; 3],
            false,
            0,
        );
        let value = |v: i64| match v {
            0 => Value::null_unknown(),
            v => Value::Integer(v),
        };
        let mut id = 0;
        let mut rows: Vec<Vec<Value>> = Vec::new();
        for a in [2, 0, 1, 3] {
            for b in [0, 2, 1] {
                for c in [1, 0] {
                    for _ in 0..2 {
                        id += 1;
                        let key = vec![value(a), value(b), value(c)];
                        index.add(&key, id, id).unwrap();
                        rows.push(key);
                    }
                }
            }
        }
        // NULL is 0 above: first or last as asked, the rest by value
        let rank = |v: &Value, ascending: bool, nulls_first: bool| match v {
            Value::Integer(v) if ascending => (1, *v),
            Value::Integer(v) => (1, -*v),
            _ if nulls_first => (0, 0),
            _ => (2, 0),
        };
        for columns in 1..=3usize {
            for ascending in [true, false] {
                for pattern in 0..(1 << columns) {
                    let nulls_first: Vec<bool> =
                        (0..columns).map(|i| pattern & (1 << i) != 0).collect();
                    let mut want: Vec<Vec<Value>> =
                        rows.iter().map(|key| key[..columns].to_vec()).collect();
                    want.sort_by_key(|key| {
                        key.iter()
                            .zip(&nulls_first)
                            .map(|(v, &first)| rank(v, ascending, first))
                            .collect::<Vec<_>>()
                    });
                    let mut got = Vec::new();
                    assert!(index.walk_keys_ordered(
                        ascending,
                        &nulls_first,
                        usize::MAX,
                        &mut |_, key| {
                            got.push(key[..columns].to_vec());
                            true
                        }
                    ));
                    assert_eq!(
                        got, want,
                        "{columns} columns, ascending {ascending}, {nulls_first:?}"
                    );
                    let mut visited = 0;
                    index.walk_keys_ordered(ascending, &nulls_first, usize::MAX, &mut |_, _| {
                        visited += 1;
                        visited < 5
                    });
                    assert_eq!(visited, 5, "a walk stops when asked");
                }
            }
        }
        assert!(!index.walk_keys_ordered(true, &[true; 4], usize::MAX, &mut |_, _| true));
        assert!(!index.walk_keys_ordered(true, &[], usize::MAX, &mut |_, _| true));
        // Rows tied on the first column across the others, past the most
        // gathered, decline the walk
        assert!(!index.walk_keys_ordered(true, &[true], 1, &mut |_, _| true));
    }

    #[test]
    fn a_lone_key_past_the_tied_most_is_walked_by_its_own_ids() {
        let index = MultiColumnIndex::new(
            "idx".into(),
            "t".into(),
            vec!["a".into(), "b".into()],
            vec![0, 1],
            vec![DataType::Integer; 2],
            false,
            0,
        );
        let key = |a: i64, b: i64| vec![Value::Integer(a), Value::Integer(b)];
        for id in [5, 3, 4] {
            index.add(&key(1, 1), id, id).unwrap();
        }
        index.add(&key(2, 1), 2, 2).unwrap();
        index.add(&key(2, 2), 1, 1).unwrap();
        // `a = 1` holds one key, read as it is; `a = 2` two, gathered
        let mut got = Vec::new();
        assert!(index.walk_keys_ordered(true, &[true], 3, &mut |id, _| {
            got.push(id);
            true
        }));
        assert_eq!(got, [3, 4, 5, 1, 2]);
        // A group past the most declines before it gathers its keys
        assert!(!index.walk_keys_ordered(true, &[true], 1, &mut |_, _| true));
    }

    #[test]
    fn a_removal_that_empties_a_group_drops_its_walk_order() {
        let index = MultiColumnIndex::new(
            "idx".into(),
            "t".into(),
            vec!["g".into(), "v".into()],
            vec![0, 1],
            vec![DataType::Text, DataType::Integer],
            false,
            0,
        );
        for cycle in 0..5i64 {
            let ids: Vec<i64> = (cycle * 2_000 + 1..=(cycle + 1) * 2_000).collect();
            for &id in &ids {
                let key = [
                    Value::text(format!("a distinct long text prefix for row {id:08}")),
                    Value::Integer(id),
                ];
                index.add(&key, id, id).unwrap();
                assert!(index.walk_prefix_ordered(&key[..1], None, None, true, &mut |_, _| false));
            }
            let keys: Vec<[Value; 2]> = ids
                .iter()
                .map(|&id| {
                    [
                        Value::text(format!("a distinct long text prefix for row {id:08}")),
                        Value::Integer(id),
                    ]
                })
                .collect();
            let entries: Vec<(i64, &[Value])> = ids
                .iter()
                .zip(&keys)
                .map(|(&id, key)| (id, key.as_slice()))
                .collect();
            index.remove_batch_slice(&entries).unwrap();
        }
        assert!(index.value_to_rows.read().is_empty());
        assert_eq!(
            index.walk_orders.read().len(),
            0,
            "an emptied group keeps no walk order"
        );
    }

    #[test]
    fn a_seal_sized_removal_keeps_the_built_walk_orders() {
        let index = MultiColumnIndex::new(
            "g_h_t".to_string(),
            "t".to_string(),
            vec!["g".to_string(), "h".to_string(), "t".to_string()],
            vec![0, 1, 2],
            vec![DataType::Integer, DataType::Text, DataType::Integer],
            false,
            0,
        );
        let h = |id: i64| format!("a group name longer than inline {:02}", id % 2);
        for id in 1..=6_000i64 {
            let key = [
                Value::Integer(id % 3),
                Value::text(h(id)),
                Value::Integer(id),
            ];
            index.add(&key, id, id).unwrap();
        }
        let prefixes: Vec<Vec<Value>> = (0..3i64)
            .flat_map(|g| {
                let one = vec![Value::Integer(g)];
                let two = (0..2i64).map(move |k| vec![Value::Integer(g), Value::text(h(k))]);
                std::iter::once(one).chain(two)
            })
            .collect();
        let walk = |prefix: &[Value]| {
            let mut ids = Vec::new();
            assert!(
                index.walk_prefix_ordered(prefix, None, None, true, &mut |id, _| {
                    ids.push(id);
                    true
                })
            );
            ids
        };
        for prefix in &prefixes {
            walk(prefix);
        }
        let builds = || ORDER_BUILDS.with(|b| b.get());
        let before = builds();
        let removed: Vec<i64> = (1..=2_000).collect();
        let keys: Vec<[Value; 3]> = removed
            .iter()
            .map(|&id| {
                [
                    Value::Integer(id % 3),
                    Value::text(h(id)),
                    Value::Integer(id),
                ]
            })
            .collect();
        let entries: Vec<(i64, &[Value])> = removed
            .iter()
            .zip(&keys)
            .map(|(&id, key)| (id, key.as_slice()))
            .collect();
        index.remove_batch_slice(&entries).unwrap();
        for prefix in &prefixes {
            let g = match prefix[0] {
                Value::Integer(g) => g,
                _ => unreachable!(),
            };
            let mut expected: Vec<(String, i64)> = (2_001..=6_000i64)
                .filter(|id| id % 3 == g && (prefix.len() == 1 || Value::text(h(*id)) == prefix[1]))
                .map(|id| {
                    (
                        if prefix.len() == 1 {
                            h(id)
                        } else {
                            String::new()
                        },
                        id,
                    )
                })
                .collect();
            expected.sort();
            let expected: Vec<i64> = expected.into_iter().map(|(_, id)| id).collect();
            assert_eq!(walk(prefix), expected, "prefix of {} columns", prefix.len());
        }
        assert_eq!(builds() - before, 0, "the removal dropped the built orders");
    }

    #[test]
    fn test_multi_column_index_basic() {
        let index = MultiColumnIndex::new(
            "test_idx".to_string(),
            "test_table".to_string(),
            vec!["col1".to_string(), "col2".to_string()],
            vec![0, 1],
            vec![DataType::Integer, DataType::Text],
            false,
            0,
        );

        // Add some values
        index
            .add(&[Value::Integer(1), Value::Text("a".into())], 100, 0)
            .unwrap();
        index
            .add(&[Value::Integer(1), Value::Text("b".into())], 101, 0)
            .unwrap();
        index
            .add(&[Value::Integer(2), Value::Text("a".into())], 102, 0)
            .unwrap();

        // Exact match
        let results = index
            .find(&[Value::Integer(1), Value::Text("a".into())])
            .unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].row_id, 100);

        // Partial match (first column only)
        let results = index.find(&[Value::Integer(1)]).unwrap();
        assert_eq!(results.len(), 2);
    }

    #[test]
    fn a_capped_probe_copies_nothing_of_a_key_past_the_cap() {
        use crate::storage::traits::CappedEqual;
        let index = MultiColumnIndex::new(
            "capped_idx".to_string(),
            "capped_table".to_string(),
            vec!["col1".to_string(), "col2".to_string()],
            vec![0, 1],
            vec![DataType::Integer, DataType::Integer],
            false,
            0,
        );
        for row_id in 0..3 {
            index
                .add(&[Value::Integer(1), Value::Integer(2)], row_id, 0)
                .unwrap();
        }
        let key = [Value::Integer(1), Value::Integer(2)];
        let mut buffer = vec![-1];
        assert_eq!(
            index.get_row_ids_equal_capped_into(&key, 2, &mut buffer),
            Some(CappedEqual::OverCap)
        );
        assert_eq!(buffer, [-1], "an over-cap key appended ids");
        assert_eq!(
            index.get_row_ids_equal_capped_into(&key, 3, &mut buffer),
            Some(CappedEqual::Copied)
        );
        buffer[1..].sort_unstable();
        assert_eq!(buffer, [-1, 0, 1, 2]);
        assert_eq!(
            index.get_row_ids_equal_capped_into(&key[..1], 3, &mut buffer),
            None,
            "a prefix is not answered capped"
        );
    }

    #[test]
    fn test_multi_column_index_range() {
        let index = MultiColumnIndex::new(
            "test_idx".to_string(),
            "test_table".to_string(),
            vec!["amount".to_string()],
            vec![0],
            vec![DataType::Integer],
            false,
            0,
        );

        // Add values
        for i in 0..100 {
            index.add(&[Value::Integer(i)], i, 0).unwrap();
        }

        // Range query
        let results = index
            .find_range(&[Value::Integer(10)], &[Value::Integer(20)], true, true)
            .unwrap();
        assert_eq!(results.len(), 11); // 10 to 20 inclusive
    }

    #[test]
    fn test_multi_column_index_unique() {
        let index = MultiColumnIndex::new(
            "test_idx".to_string(),
            "test_table".to_string(),
            vec!["id".to_string()],
            vec![0],
            vec![DataType::Integer],
            true, // unique
            0,
        );

        // First insert should succeed
        index.add(&[Value::Integer(1)], 100, 0).unwrap();

        // Duplicate should fail
        let result = index.add(&[Value::Integer(1)], 101, 0);
        assert!(result.is_err());
    }

    #[test]
    fn test_multi_column_index_remove() {
        let index = MultiColumnIndex::new(
            "test_idx".to_string(),
            "test_table".to_string(),
            vec!["col1".to_string()],
            vec![0],
            vec![DataType::Integer],
            false,
            0,
        );

        // Add and remove
        index.add(&[Value::Integer(1)], 100, 0).unwrap();
        let results = index.find(&[Value::Integer(1)]).unwrap();
        assert_eq!(results.len(), 1);

        index.remove(&[Value::Integer(1)], 100, 0).unwrap();
        let results = index.find(&[Value::Integer(1)]).unwrap();
        assert_eq!(results.len(), 0);
    }

    /// Building the prefix index and removing a batch stay linear in the rows
    /// per key. Left out of the default nextest profile as a timing test.
    #[test]
    fn test_prefix_build_and_batch_removal_scale() {
        let index = MultiColumnIndex::new(
            "scale_idx".to_string(),
            "scale_table".to_string(),
            vec!["k".to_string(), "t".to_string()],
            vec![0, 1],
            vec![DataType::Integer, DataType::Integer],
            true,
            0,
        );
        let per_key = 400_000i64;
        let mut all: Vec<(i64, Vec<Value>)> = Vec::new();
        for k in 0..1 {
            for t in 0..per_key {
                let row_id = k * per_key + t;
                let values = vec![Value::Integer(k), Value::Integer(t)];
                index.add(&values, row_id, 0).unwrap();
                all.push((row_id, values));
            }
        }

        let start = std::time::Instant::now();
        let hits = index.find(&[Value::Integer(0)]).unwrap();
        assert!(
            start.elapsed().as_secs() < 15,
            "prefix build took {:?}",
            start.elapsed()
        );
        assert_eq!(hits.len(), per_key as usize);
        assert!(hits.windows(2).all(|w| w[0].row_id < w[1].row_id));

        // Taking the newest two rows off the group leaves the rest untouched
        let newest: Vec<(i64, &[Value])> = all[all.len() - 2..]
            .iter()
            .map(|(row_id, values)| (*row_id, values.as_slice()))
            .collect();
        index.remove_batch_slice(&newest).unwrap();
        let hits = index.find(&[Value::Integer(0)]).unwrap();
        assert_eq!(hits.len(), per_key as usize - 2);
        assert_eq!(hits.last().map(|h| h.row_id), Some(per_key - 3));
        all.truncate(all.len() - 2);

        // Range use builds the sorted structure too
        assert_eq!(
            index
                .find_range(
                    &[Value::Integer(0), Value::Integer(0)],
                    &[Value::Integer(0), Value::Integer(9)],
                    true,
                    true
                )
                .unwrap()
                .len(),
            10
        );

        let half: Vec<(i64, &[Value])> = all
            .iter()
            .filter(|(row_id, _)| row_id % 2 == 0)
            .map(|(row_id, values)| (*row_id, values.as_slice()))
            .collect();
        let start = std::time::Instant::now();
        index.remove_batch_slice(&half).unwrap();
        assert!(
            start.elapsed().as_secs() < 15,
            "batch removal took {:?}",
            start.elapsed()
        );
        let hits = index.find(&[Value::Integer(0)]).unwrap();
        assert_eq!(hits.len(), all.len() - half.len());
        assert!(hits.iter().all(|h| h.row_id % 2 == 1));

        let rest: Vec<(i64, &[Value])> = all
            .iter()
            .filter(|(row_id, _)| row_id % 2 == 1)
            .map(|(row_id, values)| (*row_id, values.as_slice()))
            .collect();
        index.remove_batch_slice(&rest).unwrap();
        assert!(index.find(&[Value::Integer(0)]).unwrap().is_empty());
    }

    #[test]
    fn test_composite_key_ordering() {
        let k1 = CompositeKey(vec![Value::Integer(1), Value::Integer(2)]);
        let k2 = CompositeKey(vec![Value::Integer(1), Value::Integer(3)]);
        let k3 = CompositeKey(vec![Value::Integer(2), Value::Integer(1)]);

        assert!(k1 < k2);
        assert!(k2 < k3);
        assert!(k1 < k3);
    }

    /// A group built while an add is between the sorted keys and the prefix
    /// index must still end up holding the added row: the add enters it
    /// into the group once it gets to the orders, which come last
    #[test]
    fn test_walk_order_built_during_an_add_keeps_the_added_row() {
        use std::sync::Arc;
        use std::time::{Duration, Instant};
        let index = Arc::new(MultiColumnIndex::new(
            "idx".into(),
            "c".into(),
            vec!["g".into(), "k".into(), "t".into()],
            vec![0, 1, 2],
            vec![DataType::Integer; 3],
            false,
            0,
        ));
        let row = |t: i64| vec![Value::Integer(1), Value::Integer(2), Value::Integer(t)];
        index.add(&row(10), 1, 0).unwrap();
        index.ensure_btree_built();
        index.ensure_prefix_built(2);

        // The writer stops at the prefix update while this reader holds the
        // prefix index, after it updated the sorted keys
        let prefix_reader = index.prefix_indexes[1].read();
        let writer_index = Arc::clone(&index);
        let writer = std::thread::spawn(move || {
            writer_index.add(&row(20), 2, 0).unwrap();
        });
        let deadline = Instant::now() + Duration::from_secs(5);
        let added = CompositeKey(row(20));
        while !index.sorted_values.read().contains_key(&added) {
            if Instant::now() > deadline {
                drop(prefix_reader);
                writer.join().unwrap();
                panic!("the writer did not reach the sorted keys");
            }
            std::thread::yield_now();
        }
        let prefix = [Value::Integer(1), Value::Integer(2)];
        assert!(index.walk_prefix_ordered(&prefix, None, None, true, &mut |_, _| true));
        drop(prefix_reader);
        writer.join().unwrap();

        let mut ordered = Vec::new();
        assert!(
            index.walk_prefix_ordered(&prefix, None, None, true, &mut |id, _| {
                ordered.push(id);
                true
            })
        );
        assert_eq!(ordered, vec![1, 2]);
    }
}
