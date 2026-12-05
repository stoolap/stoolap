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

//! Index implementations for Stoolap
//!
//! This module provides all index structures used by the storage engine:
//!
//! - [`BTreeIndex`] - B-tree index for range queries and sorted access
//! - [`HashIndex`] - Hash index for O(1) equality lookups
//! - [`BitmapIndex`] - Bitmap index for low-cardinality columns
//! - [`HnswIndex`] - HNSW index for approximate nearest neighbor search
//! - [`MultiColumnIndex`] - Composite index for multi-column queries
//! - [`PkIndex`] - Primary key index (virtual, auto-created)

pub mod bitmap;
pub mod btree;
pub mod hash;
pub mod hnsw;
pub mod id_list;
pub mod multi_column;
pub mod pk;
pub(crate) mod value_tree;

// Re-export main types
pub use bitmap::BitmapIndex;
pub use btree::BTreeIndex;
pub use hash::HashIndex;
pub use hnsw::{
    default_ef_construction, default_ef_search, default_m_for_dims, HnswDistanceMetric, HnswIndex,
};
pub use multi_column::{CompositeKey, MultiColumnIndex};
pub use pk::PkIndex;

/// The entries a replace takes out, which a unique index's check of the
/// keys it puts in does not count as holders: a key one row gives up and
/// another takes in the same replace passes between them
pub(crate) struct GivenUp<'a> {
    removed: &'a [(i64, &'a [crate::core::Value])],
    /// Built at the first holder asked about: most replaces meet none
    by_row: Option<GivenUpKeys<'a>>,
}

type GivenUpKeys<'a> = ahash::AHashMap<i64, smallvec::SmallVec<[&'a [crate::core::Value]; 1]>>;

impl<'a> GivenUp<'a> {
    pub(crate) fn new(removed: &'a [(i64, &'a [crate::core::Value])]) -> Self {
        Self {
            removed,
            by_row: None,
        }
    }

    /// Whether the replace takes `row_id`'s entry for `key` out
    pub(crate) fn gives_up(&mut self, row_id: i64, key: &[crate::core::Value]) -> bool {
        if self.removed.is_empty() {
            return false;
        }
        let removed = self.removed;
        let by_row = self.by_row.get_or_insert_with(|| {
            let mut by_row = GivenUpKeys::with_capacity(removed.len());
            for &(row_id, key) in removed {
                by_row.entry(row_id).or_default().push(key);
            }
            by_row
        });
        by_row.get(&row_id).is_some_and(|keys| keys.contains(&key))
    }
}

/// Calls `copy` for each found entry in the members' order, skipping one an
/// earlier member found: members an index reads as one key find the same
/// entry, named by the pair's first field (its address under the read lock)
pub(crate) fn each_entry_once<K: Ord + Copy, T: Copy>(found: &[(K, T)], mut copy: impl FnMut(T)) {
    let mut order: smallvec::SmallVec<[u32; 16]> = (0..found.len() as u32).collect();
    order.sort_unstable_by_key(|&i| (found[i as usize].0, i));
    let mut repeated: smallvec::SmallVec<[bool; 16]> = smallvec::smallvec![false; found.len()];
    for pair in order.windows(2) {
        if found[pair[0] as usize].0 == found[pair[1] as usize].0 {
            repeated[pair[1] as usize] = true;
        }
    }
    for (&(_, entry), repeated) in found.iter().zip(repeated) {
        if !repeated {
            copy(entry);
        }
    }
}

#[cfg(test)]
mod in_list_tests {
    use super::seal_removal_tests::indexes;
    use crate::core::Value;

    #[test]
    fn an_in_list_appends_each_row_once_after_the_buffer() {
        let members: Vec<Value> = (0..24)
            .map(|i| Value::Integer([2, 0, 5, 9][i % 4] + if i == 23 { 50 } else { 0 }))
            .collect();
        for (name, index) in indexes() {
            let key = |id: i64| if name == "pk" { id } else { id % 10 };
            for id in 1..=60 {
                let values = match name {
                    "multi_column" => vec![Value::Integer(key(id)), Value::Integer(id)],
                    _ => vec![Value::Integer(key(id))],
                };
                index.add(&values, id, id).unwrap();
            }
            let mut buffer = vec![-1, -1];
            index.get_row_ids_in_into(&mut members.iter(), &mut buffer);
            let mut rows = buffer.split_off(2);
            assert_eq!(buffer, vec![-1, -1], "{name}: the buffer's rows are kept");
            rows.sort_unstable();
            let mut want: Vec<i64> = (1..=60)
                .filter(|&id| members.iter().any(|m| *m == Value::Integer(key(id))))
                .collect();
            want.sort_unstable();
            assert_eq!(rows, want, "{name}: each matching row once");
        }
    }
}

#[cfg(test)]
mod seal_removal_tests {
    use super::*;
    use crate::common::i64_map::slot_visits;
    use crate::core::{DataType, Value};
    use crate::storage::traits::Index;

    /// Past the PK index's bitset, so its rows sit in the overflow set
    const FIRST: i64 = 10_000_000;
    const ROWS: i64 = 200_000;

    pub(super) fn indexes() -> Vec<(&'static str, Box<dyn Index>)> {
        let cols = || (vec!["k".to_string()], vec![1], vec![DataType::Integer]);
        let (hn, hi, ht) = cols();
        let (bn, bi, bt) = cols();
        vec![
            (
                "btree",
                Box::new(BTreeIndex::new(
                    "i".into(),
                    "t".into(),
                    1,
                    "k".into(),
                    DataType::Integer,
                    false,
                )),
            ),
            (
                "hash",
                Box::new(HashIndex::new("i".into(), "t".into(), hn, hi, ht, false, 0)),
            ),
            (
                "bitmap",
                Box::new(BitmapIndex::new("i".into(), "t".into(), bn, bi, bt, false)),
            ),
            (
                "multi_column",
                Box::new(MultiColumnIndex::new(
                    "i".into(),
                    "t".into(),
                    vec!["k".into(), "id".into()],
                    vec![1, 0],
                    vec![DataType::Integer, DataType::Integer],
                    false,
                    0,
                )),
            ),
            (
                "pk",
                Box::new(PkIndex::new("i".into(), "t".into(), 0, "id".into())),
            ),
        ]
    }

    #[test]
    fn a_seal_removal_keeps_capacity_and_releases_an_emptied_map() {
        let index = PkIndex::new("i".into(), "t".into(), 0, "id".into());
        for id in FIRST..FIRST + ROWS {
            index.add(&[Value::Integer(id)], id, id).unwrap();
        }
        let ids: Vec<i64> = (FIRST..FIRST + ROWS).collect();
        let mut buffers = index.removal_buffers(2_000).unwrap();
        let before = slot_visits();
        let mut next = 0usize;
        for left in [4_096usize, 1, 0] {
            let upto = ids.len() - left;
            for chunk in ids[next..upto].chunks(2_000) {
                index
                    .remove_batch_ids(chunk, &mut buffers)
                    .unwrap()
                    .unwrap();
            }
            next = upto;
            assert_eq!(slot_visits() - before, 0, "{left} rows left");
        }
        let set = buffers.downcast_ref::<crate::common::I64Set>().unwrap();
        assert!(
            set.capacity() >= ROWS as usize,
            "the buffers hold the old set"
        );
        let id = FIRST + ROWS;
        index.add(&[Value::Integer(id)], id, id).unwrap();
        assert_eq!(
            index
                .get_row_ids_equal(&[Value::Integer(id)])
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            vec![id],
            "works after"
        );
    }
}

#[cfg(test)]
mod replace_tests {
    use super::*;
    use crate::core::{DataType, Value};
    use crate::storage::traits::Index;

    /// Unique indexes of each kind on `k`; the multi-column one on `(k, b)`
    fn unique_indexes() -> Vec<(&'static str, Box<dyn Index>)> {
        let cols = || (vec!["k".to_string()], vec![1], vec![DataType::Integer]);
        let (hn, hi, ht) = cols();
        let (bn, bi, bt) = cols();
        vec![
            (
                "btree",
                Box::new(BTreeIndex::new(
                    "u".into(),
                    "t".into(),
                    1,
                    "k".into(),
                    DataType::Integer,
                    true,
                )),
            ),
            (
                "hash",
                Box::new(HashIndex::new("u".into(), "t".into(), hn, hi, ht, true, 0)),
            ),
            (
                "bitmap",
                Box::new(BitmapIndex::new("u".into(), "t".into(), bn, bi, bt, true)),
            ),
            (
                "multi_column",
                Box::new(MultiColumnIndex::new(
                    "u".into(),
                    "t".into(),
                    vec!["k".into(), "b".into()],
                    vec![1, 2],
                    vec![DataType::Integer, DataType::Integer],
                    true,
                    0,
                )),
            ),
        ]
    }

    /// Key `k` of the index `name`: the multi-column one's with `b = 0`
    fn key(name: &str, k: i64) -> Vec<Value> {
        match name {
            "multi_column" => vec![Value::Integer(k), Value::Integer(0)],
            _ => vec![Value::Integer(k)],
        }
    }

    fn holders(index: &dyn Index, key: &[Value]) -> Vec<i64> {
        let mut ids: Vec<i64> = index.get_row_ids_equal(key).iter().copied().collect();
        ids.sort_unstable();
        ids
    }

    #[test]
    fn a_key_passes_from_one_row_to_another_in_one_replace() {
        for (name, index) in unique_indexes() {
            let (seven, eight) = (key(name, 7), key(name, 8));
            index.add(&seven, 1, 1).unwrap();
            index.add(&eight, 2, 2).unwrap();
            // Row 1's key to row 4, row 2's to row 1
            index
                .replace_batch_slice(&[(1, &seven), (2, &eight)], &[(4, &seven), (1, &eight)])
                .unwrap();
            assert_eq!(holders(&*index, &seven), [4], "{name}");
            assert_eq!(holders(&*index, &eight), [1], "{name}");
            // And back, as an undo puts it
            index
                .replace_batch_slice(&[(4, &seven), (1, &eight)], &[(1, &seven), (2, &eight)])
                .unwrap();
            assert_eq!(holders(&*index, &seven), [1], "{name}");
            assert_eq!(holders(&*index, &eight), [2], "{name}");
        }
    }

    #[test]
    fn a_replace_refused_changes_nothing() {
        for (name, index) in unique_indexes() {
            let (seven, eight, nine) = (key(name, 7), key(name, 8), key(name, 9));
            index.add(&seven, 1, 1).unwrap();
            index.add(&eight, 2, 2).unwrap();
            index.add(&nine, 3, 3).unwrap();
            // Row 2 gives up 8, not 7, which row 1 holds
            let refused = index.replace_batch_slice(&[(2, &eight)], &[(4, &seven)]);
            assert!(refused.is_err(), "{name}");
            // Two rows take 9, which row 3 gives up
            let refused = index.replace_batch_slice(&[(3, &nine)], &[(4, &nine), (5, &nine)]);
            assert!(refused.is_err(), "{name}");
            assert_eq!(holders(&*index, &seven), [1], "{name}");
            assert_eq!(holders(&*index, &eight), [2], "{name}");
            assert_eq!(holders(&*index, &nine), [3], "{name}");
        }
    }

    /// A unique key kept for a row while the row's new key is in too goes
    /// with the new key taken in again: a prefix both share keeps the row
    #[test]
    fn a_row_whose_key_moves_within_a_prefix_stays_in_the_prefix() {
        let (_, index) = unique_indexes().pop().unwrap();
        let old = [Value::Integer(7), Value::Integer(10)];
        let new = [Value::Integer(7), Value::Integer(20)];
        index.add(&old, 1, 1).unwrap();
        index
            .add(&[Value::Integer(8), Value::Integer(1)], 2, 2)
            .unwrap();
        let prefix = [Value::Integer(7)];
        // Built by the first read of the prefix
        assert_eq!(holders(&*index, &prefix), [1]);
        index.add(&new, 1, 1).unwrap();
        index
            .replace_batch_slice(&[(1, &old)], &[(1, &new)])
            .unwrap();
        assert_eq!(holders(&*index, &prefix), [1]);
        assert_eq!(holders(&*index, &old), Vec::<i64>::new());
        assert_eq!(holders(&*index, &new), [1]);
        // The way back: the new key out, the kept one in again
        index.add(&old, 1, 1).unwrap();
        index
            .replace_batch_slice(&[(1, &new)], &[(1, &old)])
            .unwrap();
        assert_eq!(holders(&*index, &prefix), [1]);
        assert_eq!(holders(&*index, &old), [1]);
    }
}
