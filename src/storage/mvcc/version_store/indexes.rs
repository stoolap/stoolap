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

use std::sync::atomic::Ordering;
use std::sync::Arc;

use crate::common::names::eq_names;
use crate::common::{KeyMap, KeySet};
use crate::core::{Error, Schema, Value};
use crate::storage::held::HeldLock;
use crate::storage::volume::side_index::SideIndexDef;
use crate::storage::Index;
use smallvec::SmallVec;

use super::{unique_beside_key, unique_on, UniqueIndexes, VersionStore};

/// An index of a store and its definition's identity: the LSN of the WAL
/// record that created it, None until the catalog issues it. A side file
/// column is served only while it matches; the removal history names keys by it
pub(crate) struct IndexEntry {
    pub(crate) index: Arc<dyn Index>,
    identity: Option<u64>,
}

/// A store's indexes and, at the same positions, their identities
pub(super) type IndexesWithIdentities = (SmallVec<[Arc<dyn Index>; 4]>, SmallVec<[Option<u64>; 4]>);

impl IndexEntry {
    pub(super) fn new(index: Arc<dyn Index>) -> Self {
        Self {
            index,
            identity: None,
        }
    }
}

/// The dimension and graph parameters of the HNSW index `meta` describes,
/// the dimension from its column in `schema`; None when it has none
fn hnsw_parameters(
    meta: &crate::storage::mvcc::persistence::IndexMetadata,
    schema: &Schema,
) -> Option<(usize, usize, usize, usize)> {
    let dims = schema
        .find_column(meta.column_names.first()?)
        .map(|(_, col)| col.vector_dimensions as usize)
        .unwrap_or(0);
    if dims == 0 {
        return None;
    }
    let m = meta
        .hnsw_m
        .map(|v| v as usize)
        .unwrap_or_else(|| crate::storage::index::default_m_for_dims(dims));
    let ef_construction = meta
        .hnsw_ef_construction
        .map(|v| v as usize)
        .unwrap_or_else(|| crate::storage::index::default_ef_construction(m));
    let ef_search = meta
        .hnsw_ef_search
        .map(|v| v as usize)
        .unwrap_or_else(|| crate::storage::index::default_ef_search(m));
    Some((dims, m, ef_construction, ef_search))
}

impl VersionStore {
    /// Check if an index exists
    pub fn index_exists(&self, index_name: &str) -> bool {
        let indexes = self.indexes.read();
        indexes.contains_key(index_name)
    }

    /// The stored name a statement's `name` refers to: the exact name, else
    /// the one name equal to it under the schema's case fold. Two such names,
    /// left by a release that accepted both, are ambiguous
    pub fn resolve_index_name(&self, name: &str) -> Result<Option<String>, Error> {
        let indexes = self.indexes.read();
        if indexes.contains_key(name) {
            return Ok(Some(name.to_string()));
        }
        let folded = name.to_lowercase();
        let mut found = indexes
            .keys()
            .filter(|stored| stored.to_lowercase() == folded);
        match (found.next(), found.next()) {
            (None, _) => Ok(None),
            (Some(stored), None) => Ok(Some(stored.clone())),
            (Some(_), Some(_)) => Err(Error::InvalidArgument(format!(
                "index name '{}' matches more than one index; name it exactly",
                name
            ))),
        }
    }

    /// List all indexes
    pub fn list_indexes(&self) -> Vec<String> {
        let indexes = self.indexes.read();
        indexes
            .iter()
            .filter(|(_, entry)| entry.index.index_type() != crate::core::IndexType::PrimaryKey)
            .map(|(name, _)| name.clone())
            .collect()
    }

    /// Iterate over all indexes, calling the provided function for each with
    /// its definition's identity, under the index map's read lock: `f` must
    /// not take that lock again, as a writer queued behind it would wait on it
    /// OPTIMIZATION: Avoids collecting index names and allows early exit on error
    pub fn for_each_index<F>(&self, mut f: F) -> crate::core::Result<()>
    where
        F: FnMut(&Arc<dyn Index>, Option<u64>) -> crate::core::Result<()>,
    {
        let indexes = self.indexes.read();
        let _held = HeldLock::enter();
        for entry in indexes.values() {
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::mvcc::index_visited();
            f(&entry.index, entry.identity)?;
        }
        Ok(())
    }

    /// Whether a writer holds the index map or waits for it: no new reader
    /// may take it then
    #[cfg(feature = "test-failpoints")]
    pub fn index_map_writer_queued(&self) -> bool {
        self.indexes.try_read().is_none()
    }

    /// Iterate over unique indexes only, calling the provided function for each
    /// OPTIMIZATION: Avoids collecting index names and allows early exit on error
    pub fn for_each_unique_index<F>(&self, mut f: F) -> crate::core::Result<()>
    where
        F: FnMut(&str, &Arc<dyn Index>) -> crate::core::Result<()>,
    {
        let indexes = self.indexes.read();
        let _held = HeldLock::enter();
        for (name, entry) in indexes.iter() {
            if entry.index.is_unique() {
                f(name, &entry.index)?;
            }
        }
        Ok(())
    }

    /// Whether a unique index of `column` alone exists
    pub(crate) fn has_unique_index_on(&self, column: usize) -> bool {
        self.indexes
            .read()
            .values()
            .any(|entry| unique_on(&entry.index, column))
    }

    /// The hot row the unique index of `column` alone holds for `value`:
    /// None without such an index, Some(None) when it holds no row
    pub(crate) fn unique_row_id(&self, column: usize, value: &Value) -> Option<Option<i64>> {
        let indexes = self.indexes.read();
        let index = indexes
            .values()
            .map(|entry| &entry.index)
            .find(|index| unique_on(index, column))?;
        Some(
            index
                .get_row_ids_equal(std::slice::from_ref(value))
                .first()
                .copied(),
        )
    }

    /// Acquire the per-table upsert mutex. Returns an owned guard.
    /// Only used for ON CONFLICT statements to serialize check+insert+commit.
    #[inline]
    pub fn acquire_upsert_lock(&self) -> parking_lot::ArcMutexGuard<parking_lot::RawMutex, ()> {
        parking_lot::Mutex::lock_arc(&self.upsert_mutex)
    }

    /// Notes whether `indexes`, held under their write lock, hold a unique
    /// index that is not the primary key's own
    pub(super) fn note_unique_set(&self, indexes: &KeyMap<String, IndexEntry>) {
        let unique = indexes.values().any(|entry| {
            entry.index.is_unique()
                && entry.index.index_type() != crate::core::IndexType::PrimaryKey
        });
        self.unique_beside_key.store(unique, Ordering::Release);
        self.unique_generation.fetch_add(1, Ordering::AcqRel);
    }

    /// Moved by each change of the indexes that may change the unique ones
    pub(crate) fn unique_generation(&self) -> u64 {
        self.unique_generation.load(Ordering::Acquire)
    }

    /// Whether a unique index other than the primary key's may be in the
    /// map: a transaction tracks the keys its writes give when one is
    pub(crate) fn may_hold_unique_beside_key(&self) -> bool {
        self.unique_beside_key.load(Ordering::Acquire)
    }

    /// The unique indexes beside the key, with the generation they were
    /// read at
    pub(super) fn unique_indexes_beside_key(&self) -> (u64, UniqueIndexes) {
        let generation = self.unique_generation.load(Ordering::Acquire);
        let key = self.schema().pk_column_index();
        let indexes = self.indexes.read();
        let unique = (indexes.values())
            .map(|entry| &entry.index)
            .filter(|index| unique_beside_key(&***index, key))
            .cloned()
            .collect();
        (generation, unique)
    }

    /// Add an index, with no identity until the catalog issues one
    pub fn add_index(&self, name: String, index: Arc<dyn Index>) {
        let mut indexes = self.indexes.write();
        indexes.insert(name, IndexEntry::new(index));
        self.note_unique_set(&indexes);
        // Built from the newest rows: a view that misses a commit before it
        // does not find its rows by it
        self.note_index_removal();
        self.index_epoch.fetch_add(2, Ordering::SeqCst);
    }

    /// Remove an index
    pub fn remove_index(&self, name: &str) -> Option<Arc<dyn Index>> {
        let mut indexes = self.indexes.write();
        let removed = indexes.remove(name).map(|entry| entry.index);
        self.note_unique_set(&indexes);
        removed
    }

    /// Records the identity the catalog issued to `name`'s definition,
    /// under the name exactly as the index map keys it; an index not in the
    /// map, as one whose build failed, takes none
    pub fn set_index_identity(&self, name: &str, identity: u64) {
        if let Some(entry) = self.indexes.write().get_mut(name) {
            entry.identity = Some(identity);
        }
    }

    /// The identity of `name`'s definition, None for an index the catalog
    /// has not issued one to yet
    pub fn index_identity(&self, name: &str) -> Option<u64> {
        self.indexes.read().get(name)?.identity
    }

    /// The name the removal history gives `index`'s keys: its identity, or
    /// one fixed name for the primary key, which no rename or cast reaches
    pub(crate) fn history_identity(&self, index: &dyn Index) -> Option<u64> {
        Self::history_name_of(index, || self.index_identity(index.name()))
    }

    /// [`Self::history_identity`] with the map's identity for `index` given
    pub(super) fn history_name_of(
        index: &dyn Index,
        identity: impl FnOnce() -> Option<u64>,
    ) -> Option<u64> {
        if index.index_type() == crate::core::IndexType::PrimaryKey {
            return Some(u64::MAX);
        }
        identity()
    }

    /// Binds every index on column `old` to its new name `new`, each keeping
    /// its data, position and identity. A reader that trusts an index's
    /// order stands down across the swap, as across a commit's publication
    pub fn rename_index_column(&self, old: &str, new: &str) {
        // Matched as the schema resolves a column name
        let old = old.to_lowercase();
        let is_old = |column: &String| column.to_lowercase() == old;
        let mut indexes = self.indexes.write();
        let renamed: Vec<(String, Arc<dyn Index>)> = indexes
            .iter()
            .filter(|(_, entry)| entry.index.column_names().iter().any(is_old))
            .map(|(name, entry)| {
                let index = &entry.index;
                let columns: Vec<String> = index
                    .column_names()
                    .iter()
                    .map(|column| {
                        if is_old(column) {
                            new.to_string()
                        } else {
                            column.clone()
                        }
                    })
                    .collect();
                (name.clone(), index.rebound(&columns, index.column_ids()))
            })
            .collect();
        if renamed.is_empty() {
            return;
        }
        self.publishing.fetch_add(1, Ordering::SeqCst);
        for (name, index) in renamed {
            if let Some(entry) = indexes.get_mut(&name) {
                entry.index = index;
            }
        }
        // An index a transaction took before names the old column
        self.unique_generation.fetch_add(1, Ordering::AcqRel);
        self.publish_epoch.fetch_add(1, Ordering::SeqCst);
        self.index_epoch.fetch_add(2, Ordering::SeqCst);
        self.publishing.fetch_sub(1, Ordering::SeqCst);
    }

    /// Get an index by name
    pub fn get_index(&self, name: &str) -> Option<Arc<dyn Index>> {
        let indexes = self.indexes.read();
        indexes.get(name).map(|entry| Arc::clone(&entry.index))
    }

    /// The index of the column at `column` alone, found by position
    pub(crate) fn index_on(&self, column: usize) -> Option<Arc<dyn Index>> {
        self.indexes
            .read()
            .values()
            .find(|entry| entry.index.column_ids() == [column as i32])
            .map(|entry| Arc::clone(&entry.index))
    }

    /// Get an index by column name (single-column indexes only)
    pub fn get_index_by_column(&self, column_name: &str) -> Option<Arc<dyn Index>> {
        let indexes = self.indexes.read();
        for entry in indexes.values() {
            let column_names = entry.index.column_names();
            if column_names.len() == 1 && eq_names(&column_names[0], column_name) {
                return Some(Arc::clone(&entry.index));
            }
        }
        None
    }

    /// Find the best multi-column index that matches a set of predicate columns.
    /// Returns the index if predicate columns cover a prefix of the index columns (leftmost prefix rule).
    /// For example, an index on (a, b, c) can be used for queries that include (a), (a, b), or (a, b, c).
    /// The predicate columns don't need to be in the same order as the index columns.
    pub fn get_multi_column_index(
        &self,
        predicate_columns: &[&str],
    ) -> Option<(Arc<dyn Index>, usize)> {
        if predicate_columns.is_empty() {
            return None;
        }

        let indexes = self.indexes.read();
        let mut best_match: Option<(Arc<dyn Index>, usize)> = None;

        // Create a set of predicate columns for O(1) lookup
        let pred_set: KeySet<&str> = predicate_columns.iter().copied().collect();

        for index in indexes.values().map(|entry| &entry.index) {
            let index_columns = index.column_names();
            if index_columns.len() < 2 {
                continue; // Skip single-column indexes
            }

            // Count how many of the leading index columns are in the predicate set.
            // This implements the leftmost prefix rule: we can only use the index
            // if we have predicates on a contiguous prefix of the index columns.
            let mut matched = 0;
            for idx_col in index_columns.iter() {
                if pred_set.contains(idx_col.as_str()) {
                    matched += 1;
                } else {
                    // Stop at the first index column not in predicates
                    break;
                }
            }

            // Use composite index if predicate covers a leftmost prefix
            if matched >= 1 {
                // Prefer index with more matching columns
                if best_match.is_none() || matched > best_match.as_ref().unwrap().1 {
                    best_match = Some((index.clone(), matched));
                }
            }
        }

        best_match
    }

    /// Get all indexes as Arc clones - avoids String allocation and repeated lookups
    /// OPTIMIZATION: Arc clones are cheap (atomic increment), uses SmallVec for ≤4 indexes
    #[inline]
    pub fn get_all_indexes(&self) -> SmallVec<[Arc<dyn Index>; 4]> {
        let indexes = self.indexes.read();
        indexes
            .values()
            .map(|entry| Arc::clone(&entry.index))
            .collect()
    }

    /// Every index and, at the same position, its definition's identity,
    /// read under the one lock that holds both
    pub(super) fn indexes_with_identities(&self) -> IndexesWithIdentities {
        let indexes = self.indexes.read();
        let mut out = (SmallVec::new(), SmallVec::new());
        for entry in indexes.values() {
            out.0.push(Arc::clone(&entry.index));
            out.1.push(entry.identity);
        }
        out
    }

    /// Borrow the indexes map under a read lock — no Arc clones, no allocations.
    #[inline]
    pub(crate) fn indexes_read(
        &self,
    ) -> parking_lot::RwLockReadGuard<'_, KeyMap<String, IndexEntry>> {
        self.indexes.read()
    }

    /// Get column indices and names for all non-PK unique indexes.
    /// Used by commit-time cold revalidation.
    pub fn get_unique_non_pk_index_columns(&self) -> Vec<(Vec<usize>, Vec<String>)> {
        let key = self.schema().pk_column_index();
        let indexes = self.indexes.read();
        (indexes.values())
            .filter(|entry| unique_beside_key(&*entry.index, key))
            .map(|entry| {
                let idx = &entry.index;
                let at = idx.column_ids().iter().map(|&id| id as usize).collect();
                (at, idx.column_names().to_vec())
            })
            .collect()
    }

    /// The indexes a volume's side file holds entries for, as `kind_for`
    /// admits them, other than the primary key, by identity. An index the
    /// catalog has not issued an identity to is left out: nothing can be
    /// built or served for it.
    pub fn side_index_defs(&self) -> Vec<SideIndexDef> {
        let mut result = Vec::new();
        self.side_index_defs_into(&mut result);
        result
    }

    /// The same definitions, into a buffer the caller keeps
    pub fn side_index_defs_into(&self, result: &mut Vec<SideIndexDef>) {
        result.clear();
        self.side_index_defs_in(result);
        result.sort_unstable_by_key(|def| def.identity);
    }

    /// The same definitions handed to `each` one at a time, in no order,
    /// once the index locks are let go; a table of four such indexes or
    /// fewer collects them on the stack
    pub fn for_each_side_index_def(&self, mut each: impl FnMut(SideIndexDef)) {
        let mut defs: smallvec::SmallVec<[SideIndexDef; 4]> = smallvec::SmallVec::new();
        self.side_index_defs_in(&mut defs);
        for def in defs {
            each(def);
        }
    }

    /// The definitions, added to `out` under the index locks
    fn side_index_defs_in(&self, out: &mut impl Extend<SideIndexDef>) {
        use crate::core::types::IndexType;
        use crate::storage::volume::side_index::{kind_for, Component, Domain};
        let schema = self.schema();
        let pk = schema.pk_column_index();
        let indexes = self.indexes.read();
        'indexes: for entry in indexes.values() {
            let idx = &entry.index;
            let index_type = idx.index_type();
            if !matches!(
                index_type,
                IndexType::BTree | IndexType::Hash | IndexType::MultiColumn
            ) {
                continue;
            }
            let Some(identity) = entry.identity else {
                continue;
            };
            let mut components: smallvec::SmallVec<[Component; 4]> = smallvec::SmallVec::new();
            for name in idx.column_names() {
                let Some(column) = schema.columns.iter().position(|c| eq_names(&c.name, name))
                else {
                    continue 'indexes;
                };
                let Some(domain) = Domain::of(schema.columns[column].data_type) else {
                    continue 'indexes;
                };
                components.push(Component {
                    column: column as u32,
                    domain,
                });
            }
            if components.len() == 1 && pk == Some(components[0].column as usize) {
                continue;
            }
            let Some(kind) = kind_for(index_type, &components) else {
                continue;
            };
            out.extend(std::iter::once(SideIndexDef {
                identity,
                components,
                kind,
                index_type,
            }));
        }
    }

    /// Drop an index by name (alias for remove_index)
    pub fn drop_index(&self, name: &str) -> Option<Arc<dyn Index>> {
        self.remove_index(name)
    }

    /// Create an index from persisted metadata, optionally loading HNSW graph from disk.
    /// `hnsw_graph_path` is the full path to the HNSW graph file (timestamped to match the
    /// loaded data snapshot, ensuring consistency during fallback recovery).
    pub fn create_index_from_metadata_with_graph(
        &self,
        meta: &crate::storage::mvcc::persistence::IndexMetadata,
        skip_population: bool,
        hnsw_graph_path: Option<&std::path::Path>,
    ) -> crate::core::Result<()> {
        use crate::core::IndexType;

        // Check if we have the required column information
        if meta.column_names.is_empty() {
            return Err(crate::core::Error::internal(
                "index metadata must have at least one column",
            ));
        }

        // Check if index already exists
        if self.index_exists(&meta.name) {
            return Ok(()); // Already recovered, skip
        }

        // Skip if a PkIndex already covers this single column
        if meta.column_names.len() == 1
            && let Some(existing) = self.get_index_by_column(&meta.column_names[0])
            && existing.index_type() == IndexType::PrimaryKey
        {
            return Ok(()); // PK column covered by PkIndex
        }

        // Get row count for capacity hint
        // No need to clone tree just for len()
        let expected_rows = self.versions.read().len();

        if meta.column_names.len() == 1 {
            let column_id = meta.column_ids.first().copied().unwrap_or(0);
            let loaded = hnsw_graph_path.and_then(|path| self.load_hnsw_graph(meta, path));
            let index = match loaded {
                Some(index) => index,
                None => match self.index_object(meta, &self.schema(), expected_rows) {
                    Some(index) => index,
                    None => return Ok(()),
                },
            };

            // Populate the index with existing data unless deferred
            // Uses batch_slice for better performance
            if !skip_population {
                let col_idx = column_id as usize;
                let versions = self.versions.read().clone();
                let mut entries: Vec<(i64, Vec<crate::core::Value>)> = Vec::new();
                for (&row_id, version_chain) in versions.iter() {
                    let version = &version_chain.version;
                    if !version.is_deleted()
                        && let Some(value) = version.data.get(col_idx)
                    {
                        entries.push((row_id, vec![value.clone()]));
                    }
                }
                if !entries.is_empty() {
                    let entry_refs: Vec<(i64, &[crate::core::Value])> = entries
                        .iter()
                        .map(|(row_id, values)| (*row_id, values.as_slice()))
                        .collect();
                    let _ = index.add_batch_slice(&entry_refs);
                }
            }

            self.add_index(meta.name.clone(), index);
        } else {
            let Some(index) = self.index_object(meta, &self.schema(), expected_rows) else {
                return Ok(());
            };

            // Populate the index with existing data unless deferred
            // Uses batch_slice for better performance
            if !skip_population {
                let col_indices: Vec<usize> =
                    meta.column_ids.iter().map(|&id| id as usize).collect();
                let versions = self.versions.read().clone();
                let mut entries: Vec<(i64, Vec<crate::core::Value>)> = Vec::new();
                for (&row_id, version_chain) in versions.iter() {
                    let version = &version_chain.version;
                    if !version.is_deleted() {
                        let values: Vec<crate::core::Value> =
                            col_indices
                                .iter()
                                .map(|&idx| {
                                    version.data.get(idx).cloned().unwrap_or(
                                        crate::core::Value::Null(crate::core::DataType::Null),
                                    )
                                })
                                .collect();
                        entries.push((row_id, values));
                    }
                }
                if !entries.is_empty() {
                    let entry_refs: Vec<(i64, &[crate::core::Value])> = entries
                        .iter()
                        .map(|(row_id, values)| (*row_id, values.as_slice()))
                        .collect();
                    let _ = index.add_batch_slice(&entry_refs);
                }
            }

            self.add_index(meta.name.clone(), index);
        }

        Ok(())
    }

    /// The HNSW index `meta` describes, read from its saved graph at `path`;
    /// None when it is not HNSW or the graph cannot be loaded
    fn load_hnsw_graph(
        &self,
        meta: &crate::storage::mvcc::persistence::IndexMetadata,
        path: &std::path::Path,
    ) -> Option<Arc<dyn crate::storage::Index>> {
        if meta.index_type != crate::core::IndexType::Hnsw {
            return None;
        }
        let column_name = meta.column_names.first()?;
        let column_id = meta.column_ids.first().copied().unwrap_or(0);
        let (dims, m, ef_construction, ef_search) = hnsw_parameters(meta, &self.schema())?;
        let mut loaded = crate::storage::index::HnswIndex::load_graph(
            path,
            meta.name.clone(),
            meta.table_name.clone(),
            column_name.clone(),
            column_id,
            dims,
            m,
            ef_construction,
            ef_search,
        )
        .ok()
        .flatten()?;
        loaded.set_unique(meta.is_unique);
        Some(Arc::new(loaded))
    }

    /// A new, empty index object for `meta` under `schema`, not added to the
    /// store; None for a primary key, which the schema creates, and for an
    /// HNSW index whose column has no dimension
    pub(crate) fn index_object(
        &self,
        meta: &crate::storage::mvcc::persistence::IndexMetadata,
        schema: &Schema,
        expected_rows: usize,
    ) -> Option<Arc<dyn crate::storage::Index>> {
        use crate::core::IndexType;
        use crate::storage::index::{BitmapIndex, HashIndex};
        if meta.column_names.len() != 1 {
            return Some(Arc::new(crate::storage::index::MultiColumnIndex::new(
                meta.name.clone(),
                meta.table_name.clone(),
                meta.column_names.clone(),
                meta.column_ids.clone(),
                meta.data_types.clone(),
                meta.is_unique,
                expected_rows,
            )));
        }
        let column_name = &meta.column_names[0];
        let column_id = meta.column_ids.first().copied().unwrap_or(0);
        let data_type = meta
            .data_types
            .first()
            .copied()
            .unwrap_or(crate::core::DataType::Null);
        let index: Arc<dyn crate::storage::Index> = match meta.index_type {
            IndexType::Hash => {
                let idx = HashIndex::new(
                    meta.name.clone(),
                    meta.table_name.clone(),
                    vec![column_name.clone()],
                    vec![column_id],
                    vec![data_type],
                    meta.is_unique,
                    expected_rows,
                );
                Arc::new(idx)
            }
            IndexType::Bitmap => {
                let idx = BitmapIndex::new(
                    meta.name.clone(),
                    meta.table_name.clone(),
                    vec![column_name.clone()],
                    vec![column_id],
                    vec![data_type],
                    meta.is_unique,
                );
                Arc::new(idx)
            }
            IndexType::BTree => {
                // BTree uses BTreeIndex implementation
                let idx = crate::storage::index::BTreeIndex::new(
                    meta.name.clone(),
                    meta.table_name.clone(),
                    column_id,
                    column_name.clone(),
                    data_type,
                    meta.is_unique,
                );
                Arc::new(idx)
            }
            IndexType::MultiColumn => {
                // MultiColumn uses MultiColumnIndex implementation
                let idx = crate::storage::index::MultiColumnIndex::new(
                    meta.name.clone(),
                    meta.table_name.clone(),
                    meta.column_names.clone(),
                    meta.column_ids.clone(),
                    meta.data_types.clone(),
                    meta.is_unique,
                    expected_rows,
                );
                Arc::new(idx)
            }
            IndexType::PrimaryKey => return None,
            IndexType::Hnsw => {
                let (dims, m, ef_construction, ef_search) = hnsw_parameters(meta, schema)?;
                let mut idx = crate::storage::index::HnswIndex::new(
                    meta.name.clone(),
                    meta.table_name.clone(),
                    column_name.clone(),
                    column_id,
                    dims,
                    m,
                    ef_construction,
                    ef_search,
                    crate::storage::index::HnswDistanceMetric::from_u8(
                        meta.hnsw_distance_metric.unwrap_or(0),
                    )
                    .unwrap_or(crate::storage::index::HnswDistanceMetric::L2),
                );
                idx.set_unique(meta.is_unique);
                Arc::new(idx)
            }
        };
        Some(index)
    }

    /// Populate all indexes in a single pass over the version store
    ///
    /// This is O(N + M) where N = number of rows and M = number of indexes,
    /// compared to O(N * M) when populating each index separately.
    ///
    /// OPTIMIZATION: Uses batch_slice operations to reduce lock acquisitions
    /// from O(rows × indexes) to O(indexes).
    ///
    /// Call this after WAL replay completes with skip_population=true.
    pub fn populate_all_indexes(&self) {
        let indexes = self.indexes.read();
        if indexes.is_empty() {
            return;
        }

        // Collect index info: (column_ids as Vec<usize>, index_arc)
        // Supports both single-column and multi-column indexes
        // HNSW indexes loaded from graph are included — HnswInner::insert skips duplicate row_ids
        let index_infos: Vec<(Vec<usize>, Arc<dyn Index>)> = indexes
            .values()
            .map(|entry| &entry.index)
            .filter_map(|idx| {
                let col_ids = idx.column_ids();
                if col_ids.is_empty() {
                    return None;
                }
                let col_indices: Vec<usize> = col_ids.iter().map(|&id| id as usize).collect();
                Some((col_indices, Arc::clone(idx)))
            })
            .collect();

        drop(indexes); // Release lock before iteration

        if index_infos.is_empty() {
            return;
        }

        // Pre-allocate per-index batch vectors
        let num_indexes = index_infos.len();
        let mut batches: Vec<Vec<(i64, Vec<crate::core::Value>)>> =
            (0..num_indexes).map(|_| Vec::new()).collect();

        // First pass: Collect all entries per index
        let versions = self.versions.read().clone();
        for (&row_id, version_chain) in versions.iter() {
            let version = &version_chain.version;

            if version.is_deleted() {
                continue;
            }

            // Collect entries for each index
            for (idx, (col_indices, _)) in index_infos.iter().enumerate() {
                if col_indices.len() == 1 {
                    // Single-column index
                    if let Some(value) = version.data.get(col_indices[0]) {
                        batches[idx].push((row_id, vec![value.clone()]));
                    }
                } else {
                    // Multi-column index
                    let values: Vec<crate::core::Value> =
                        col_indices
                            .iter()
                            .map(|&col_idx| {
                                version.data.get(col_idx).cloned().unwrap_or(
                                    crate::core::Value::Null(crate::core::DataType::Null),
                                )
                            })
                            .collect();
                    batches[idx].push((row_id, values));
                }
            }
        }

        // Second pass: Apply batch operations per index
        // This reduces lock acquisitions from O(rows × indexes) to O(indexes)
        for (idx, (_, index)) in index_infos.iter().enumerate() {
            if !batches[idx].is_empty() {
                let entry_refs: Vec<(i64, &[crate::core::Value])> = batches[idx]
                    .iter()
                    .map(|(row_id, values)| (*row_id, values.as_slice()))
                    .collect();
                let _ = index.add_batch_slice(&entry_refs);
            }
        }
    }
}
