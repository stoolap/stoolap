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

use super::index::{write_access, WriteAccess};
use super::*;

/// Given the index entries found for a key, the index's columns and the
/// key, the row of an entry that still holds the key
type UniqueHolder<'a> = dyn FnMut(&[crate::core::IndexEntry], &[i32], &[Value]) -> Option<i64> + 'a;

/// A delete of rows found earlier: the ids deleted unless every id was, the
/// versions taken as found, and the rows changed since, handed back in place
type FoundDelete<'a> = (
    &'a mut Option<I64Set>,
    &'a FoundVersions,
    &'a mut Vec<(i64, Row, VersionMark)>,
);

impl MVCCTable {
    /// Deletes `row_ids`. With `found` None an id no version of this
    /// transaction or of the store holds is a sealed row, deleted by a
    /// marker so the log records it; with `found` given such an id is a row
    /// gone since the ids were found, left alone, a version not taken as
    /// found holds every row back and is handed to the rows changed, and
    /// the set receives the ids deleted unless every id was.
    pub(super) fn delete_rows_by_id(
        &mut self,
        row_ids: &[i64],
        found: Option<FoundDelete<'_>>,
    ) -> Result<i32> {
        let schema = &self.cached_schema;
        // Step 1: Check local versions first
        // Use get_local_version to distinguish "no local version" from "locally deleted"
        let mut local_deletes = RowVec::with_capacity(row_ids.len() / 4);
        let mut remaining_row_ids: Vec<i64> = Vec::with_capacity(row_ids.len());
        // An id named twice is one row; one id names one
        let mut seen = (row_ids.len() > 1).then(I64Set::new);

        {
            let txn_versions = self.local();
            for &row_id in row_ids {
                if seen.as_mut().is_some_and(|seen| !seen.insert(row_id)) {
                    continue;
                }
                if let Some(local) = txn_versions.get_local_version(row_id) {
                    if !local.is_deleted() {
                        let row = self.normalize_row_to_schema(local.data.clone(), schema);
                        local_deletes.push((row_id, row));
                    }
                    // Already locally deleted — skip, don't fall through
                } else {
                    remaining_row_ids.push(row_id);
                }
            }
        }

        // Step 2: Batch fetch remaining from version store
        let mut rows_with_originals = match remaining_row_ids.is_empty() {
            true => Vec::new(),
            false => self.version_store.get_visible_versions_for_update(
                &remaining_row_ids,
                self.txn_id,
                Deadline::NONE,
            )?,
        };
        for (_, row, _) in &mut rows_with_originals {
            *row = self.normalize_row_to_schema(std::mem::take(row), schema);
        }
        self.check_read()?;

        // Cold-only row_ids: not in local versions and not in the hot version store.
        // Create phantom delete markers so the WAL records the deletion, enabling
        // tombstone recovery on restart.
        let cold_only_ids: Vec<i64> = match found {
            Some((deleted, found, changed)) => {
                let same = |row_id: i64, version: &RowVersion| {
                    found.hot(row_id, version.txn_id, version.create_time)
                };
                // One version not the one found holds the whole delete back
                if rows_with_originals
                    .iter()
                    .any(|(row_id, _, version)| !same(*row_id, version))
                {
                    for (row_id, row, version) in rows_with_originals {
                        if !same(row_id, &version) {
                            changed.push((row_id, row, VersionMark::Hot(version.txn_id)));
                        }
                    }
                    return Ok(0);
                }
                if local_deletes.len() + rows_with_originals.len() != row_ids.len() {
                    let local = local_deletes.iter().map(|(row_id, _)| *row_id);
                    let hot = rows_with_originals.iter().map(|(row_id, ..)| *row_id);
                    *deleted = Some(local.chain(hot).collect());
                }
                Vec::new()
            }
            // Every remaining id has a hot version: the store returns one per id
            None if rows_with_originals.len() == remaining_row_ids.len() => Vec::new(),
            None => {
                let found_ids: I64Set = rows_with_originals.iter().map(|(id, ..)| *id).collect();
                remaining_row_ids
                    .iter()
                    .filter(|id| !found_ids.contains(**id))
                    .copied()
                    .collect()
            }
        };

        // Step 3: Claim cold-only rows before acquiring txn_versions lock.
        // Prevents concurrent DELETE + UPDATE from both committing (lost update).
        // The claim is tracked in write_set via track_external_claim.
        for row_id in &cold_only_ids {
            self.try_claim_row(*row_id)?;
        }
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::storage::failpoints::mvcc::cold_only_rows_claimed();

        // Step 4: Batch delete all rows
        let delete_count =
            (local_deletes.len() + rows_with_originals.len() + cold_only_ids.len()) as i32;
        if !local_deletes.is_empty() || !rows_with_originals.is_empty() || !cold_only_ids.is_empty()
        {
            let mut txn_versions = self.writes()?;
            for (row_id, row) in local_deletes {
                txn_versions.put(row_id, row, true)?;
            }
            for (row_id, row, orig) in rows_with_originals {
                txn_versions.put_with_original(row_id, row, orig, true)?;
            }
            for row_id in cold_only_ids {
                txn_versions.put(row_id, Row::new(), true)?;
            }
        }

        Ok(delete_count)
    }

    /// Refuses a unique `index` this transaction's own rows break, against
    /// the committed rows the index holds as the transaction left them and
    /// against each other; the rows' keys are entered among its own. The
    /// index holds committed rows, and the commit enters these as any write
    pub(super) fn check_local_unique(
        &self,
        index: &dyn Index,
        col_indices: &[usize],
    ) -> Result<()> {
        if !index.is_unique() || !self.local().has_local_changes() {
            return Ok(());
        }
        let mut store = self.writes()?;
        let keys: Vec<(i64, SmallVec<[Value; 4]>)> = store
            .iter_local()
            .filter(|(_, version)| !version.is_deleted())
            .filter_map(|(row_id, version)| {
                let key: Option<SmallVec<[Value; 4]>> = (col_indices.iter())
                    .map(|&at| version.data.get(at).filter(|v| !v.is_null()).cloned())
                    .collect();
                Some((row_id, key?))
            })
            .collect();
        for (row_id, key) in keys {
            if let Some(holder) = store.claim_key(index, &key, row_id)? {
                return Err((store.open_holder(holder, Some((index, &key))))
                    .unwrap_or_else(|| unique_error(index, &key, holder)));
            }
        }
        Ok(())
    }

    /// Validates and coerces a row against the schema; a row that needs no
    /// coercion, holds no refused NULL, no TIMESTAMP outside the stored range
    /// and no leap second is valid as is
    #[inline(always)]
    pub(super) fn validate_and_coerce_row(&self, row: &mut Row) -> Result<()> {
        let columns = &self.cached_schema.columns;
        // A row begins at its commit: none it is written from passes its own on
        if let Some(at) = self.cached_schema.versioning_index() {
            let _ = row.set(at, Value::null(DataType::Timestamp));
        }
        if row.len() == columns.len()
            && columns
                .iter()
                .zip(row.as_slice())
                .all(|(col, value)| match value {
                    Value::Null(of) => col.nullable && *of == col.data_type,
                    Value::Timestamp(t) => {
                        col.data_type == DataType::Timestamp
                            && crate::core::value::timestamp_fits(t)
                            && t.timestamp_subsec_nanos() < 1_000_000_000
                    }
                    Value::Extension(_) if col.data_type == DataType::Vector => {
                        value.data_type() == DataType::Vector
                            && value
                                .check_vector_column(&col.name, col.vector_dimensions, true)
                                .is_ok()
                    }
                    _ => value.data_type() == col.data_type,
                })
        {
            return Ok(());
        }
        self.coerce_row(row)
    }

    /// Validates and coerces a row against the schema
    /// Returns the coerced row if successful
    #[cold]
    #[inline(never)]
    fn coerce_row(&self, row: &mut Row) -> Result<()> {
        // OPTIMIZATION: Use cached_schema instead of version_store.schema() to avoid clone
        let schema = &self.cached_schema;

        // Check column count
        if row.len() != schema.columns.len() {
            return Err(Error::internal(format!(
                "invalid column count: expected {}, got {}",
                schema.columns.len(),
                row.len()
            )));
        }

        // Validate and coerce each column
        for (i, col) in schema.columns.iter().enumerate() {
            // A leap second is stored as the next minute plus its fraction, as its text reads
            if let Some(Value::Timestamp(t)) = row.get(i)
                && t.timestamp_subsec_nanos() >= 1_000_000_000
            {
                let folded = crate::core::value::without_leap_second(*t);
                let _ = row.set(i, Value::Timestamp(folded));
            }
            let value = row.get(i).ok_or_else(|| {
                Error::internal(format!("nil value at index {} (column '{}')", i, col.name))
            })?;

            // Check NULL constraint
            if !col.nullable && value.is_null() {
                return Err(Error::not_null_constraint(&col.name));
            }

            // A NULL is stored as its column's, as a sealed row reads it
            if let Value::Null(of) = value
                && *of != col.data_type
            {
                let _ = row.set(i, Value::null(col.data_type));
                continue;
            }

            // A TIMESTAMP the engine cannot store is refused, not wrapped
            if let Value::Timestamp(t) = value {
                crate::core::value::timestamp_in_range(*t)?;
            }

            // Check type compatibility for non-NULL values
            if !value.is_null() {
                let actual_type = value.data_type();
                if actual_type != col.data_type {
                    // Allow implicit type coercions (standard SQL behavior)
                    if actual_type == DataType::Text && col.data_type == DataType::Json {
                        // Coerce Text to Json
                        if let Some(text_str) = value.as_str() {
                            let _ = row.set(i, Value::json(text_str));
                        }
                    } else if actual_type == DataType::Integer && col.data_type == DataType::Float {
                        // Coerce Integer to Float
                        if let Value::Integer(n) = value {
                            let _ = row.set(i, Value::Float(*n as f64));
                        }
                    } else if actual_type == DataType::Float && col.data_type == DataType::Integer {
                        // Coerce Float to Integer (truncate)
                        if let Value::Float(f) = value {
                            let converted = crate::core::integer::integer_from_float(*f)?;
                            let _ = row.set(i, Value::Integer(converted));
                        }
                    } else if actual_type == DataType::Integer && col.data_type == DataType::Boolean
                    {
                        // Coerce Integer to Boolean (0 = false, non-zero = true)
                        if let Value::Integer(n) = value {
                            let _ = row.set(i, Value::Boolean(*n != 0));
                        }
                    } else if actual_type == DataType::Text && col.data_type == DataType::Vector {
                        // Coerce Text to Extension(Vector) binary format
                        if let Value::Text(s) = value {
                            match crate::core::value::parse_vector_str(s.as_ref()) {
                                Some(floats) => {
                                    let _ = row.set(i, Value::vector(floats));
                                }
                                None => {
                                    return Err(Error::internal(format!(
                                        "cannot parse vector value in column '{}': '{}'",
                                        col.name, s
                                    )));
                                }
                            }
                        }
                    } else {
                        return Err(Error::internal(format!(
                            "type mismatch in column '{}': expected {:?}, got {:?}",
                            col.name, col.data_type, actual_type
                        )));
                    }
                }
            }

            // A VECTOR column holds its count of finite components
            if col.data_type == DataType::Vector
                && let Some(value) = row.get(i)
            {
                value.check_vector_column(&col.name, col.vector_dimensions, true)?;
            }
        }

        Ok(())
    }

    /// Extracts the primary key value from a row
    /// OPTIMIZATION: Uses cached_schema and pk_column_index to avoid iteration
    fn extract_row_pk(&self, row: &Row) -> i64 {
        // Fast path: use cached PK index if available
        if let Some(pk_idx) = self.cached_schema.pk_column_index()
            && let Some(value) = row.get(pk_idx)
            && let Some(pk) = value.as_int64()
        {
            return pk;
        }

        // Fallback: If no primary key or not an integer, generate a synthetic row ID
        // Synthetic row id for non-integer primary keys; the caller
        // rejects the exhausted case via prepare_insert
        self.version_store
            .try_next_auto_increment_id()
            .unwrap_or(i64::MIN)
    }

    /// Finds the primary key column index
    /// OPTIMIZATION: Uses cached pk_column_index from schema
    #[inline]
    fn find_pk_column_index(&self) -> Option<usize> {
        self.cached_schema.pk_column_index()
    }

    /// Check unique index constraints for a row being inserted. A
    /// transaction that tracks its keys also finds its own rows holding
    /// one, and enters the row's keys among them
    fn check_unique_constraints(&self, row: &Row, row_id: i64) -> Result<()> {
        let unique = self.unique_indexes()?;
        if unique.is_empty() {
            return Ok(());
        }
        let tracks = self.version_store.may_hold_unique_beside_key()
            && (self.local_store()?.read()).tracks_keys();
        if tracks {
            let key = self.cached_schema.pk_column_index();
            let mut store = self.writes()?;
            for index in unique
                .iter()
                .filter(|index| unique_beside_key(&***index, key))
            {
                let values: Option<SmallVec<[Value; 4]>> = (index.column_ids().iter())
                    .map(|&id| row.get(id as usize).filter(|v| !v.is_null()).cloned())
                    .collect();
                let Some(values) = values else {
                    continue;
                };
                if let Some(holder) = store.claim_key(&**index, &values, row_id)? {
                    // The row is not written: its keys of the indexes before go
                    store.release_keys(row_id);
                    return Err((store.open_holder(holder, Some((&**index, &values))))
                        .unwrap_or_else(|| unique_error(&**index, &values, holder)));
                }
            }
            return Ok(());
        }
        self.find_unique_conflict(row, &unique, &mut |entries, column_ids, values| {
            let txn_versions = self.local();
            entries
                .iter()
                .find(|entry| {
                    let latest = txn_versions.get_latest_local(entry.row_id);
                    Self::local_holds(latest, column_ids, values)
                })
                .map(|entry| entry.row_id)
        })
    }

    /// Taken out of the index map before the transaction's rows are read:
    /// a commit of the same transaction holds those rows while it takes the map
    fn unique_indexes(&self) -> Result<smallvec::SmallVec<[Arc<dyn Index>; 8]>> {
        let mut unique = smallvec::SmallVec::<[Arc<dyn Index>; 8]>::new();
        self.version_store.for_each_unique_index(|_, index| {
            unique.push(Arc::clone(index));
            Ok(())
        })?;
        // The indexes taken bind the positions of this handle's row
        self.version_store.check_layout(Some(self.layout))?;
        Ok(unique)
    }

    /// The index holds the committed rows. A row this transaction has
    /// deleted no longer holds the value against it, and one it has
    /// rewritten holds only what its latest version says
    fn local_holds(latest: Option<&RowVersion>, column_ids: &[i32], values: &[Value]) -> bool {
        match latest {
            None => true,
            Some(version) if version.is_deleted() => false,
            Some(version) => super::version_store::row_holds(&version.data, column_ids, values),
        }
    }

    /// Refuses `row` when a unique index holds one of its keys for a row
    /// `taken` says still holds it
    fn find_unique_conflict(
        &self,
        row: &Row,
        unique: &[Arc<dyn Index>],
        taken: &mut UniqueHolder<'_>,
    ) -> Result<()> {
        let schema = &self.cached_schema;
        for index in unique {
            let index_name = index.name();
            let column_ids = index.column_ids();
            if column_ids.is_empty() {
                continue;
            }
            let values: Vec<Value> = column_ids
                .iter()
                .filter_map(|&col_id| row.get(col_id as usize).cloned())
                .collect();
            if values.len() != column_ids.len() {
                continue;
            }
            if values.iter().any(|v| v.is_null()) {
                continue;
            }
            // A failed commit that ends its removals between the two reads
            // has put the key back: read again
            let holder = loop {
                let ended = self.version_store.removals_ended();
                let mut entries = index.find(&values)?;
                #[cfg(feature = "test-failpoints")]
                crate::storage::failpoints::mvcc::unique_index_found();
                // A commit not yet visible took the key out: its row holds it
                if let Some(row_id) = self.version_store.removed_key_holder(&**index, &values, 0) {
                    entries.push(crate::core::IndexEntry {
                        row_id,
                        ref_id: row_id,
                    });
                }
                let holder = taken(&entries, column_ids, &values);
                if holder.is_some() || self.version_store.removals_ended() == ended {
                    break holder;
                }
            };
            if let Some(row_id) = holder {
                let key = Some((&**index, values.as_slice()));
                if let Some(conflict) = self.local_store()?.read().open_holder(row_id, key) {
                    return Err(conflict);
                }
                let col_names: Vec<&str> = column_ids
                    .iter()
                    .map(|&col_id| {
                        schema
                            .columns
                            .get(col_id as usize)
                            .map(|c| c.name.as_str())
                            .unwrap_or("unknown")
                    })
                    .collect();
                return Err(Error::UniqueConstraint {
                    index: index_name.to_string(),
                    column: col_names.join(", "),
                    value: values.into(),
                    row_id,
                });
            }
        }
        Ok(())
    }

    /// Inserts a row for a statement already admitted
    pub(super) fn insert_admitted(&mut self, mut row: Row) -> Result<i64> {
        let row_id = self.prepare_insert(&mut row)?;
        self.put_inserted(row_id, row)?;
        Ok(row_id)
    }

    /// Writes the row `prepare_insert` admitted; a write that fails takes
    /// the keys its check entered back out
    pub(super) fn put_inserted(&self, row_id: i64, row: Row) -> Result<()> {
        let mut store = self.writes()?;
        let put = store.put_new(row_id, row);
        if put.is_err() {
            store.release_keys(row_id);
        }
        put
    }

    /// Prepares a row for insertion: handles auto-increment, validates, and checks constraints.
    /// Returns the row_id on success. The row is modified in-place with auto-increment values.
    #[inline]
    pub(super) fn prepare_insert(&mut self, row: &mut Row) -> Result<i64> {
        let row_id = self.admit_row(row)?;
        self.check_new_row_keys(row, row_id)?;
        Ok(row_id)
    }

    /// Checks the keys of a row `admit_row` admitted as `row_id`
    #[inline]
    pub(super) fn check_new_row_keys(&self, row: &Row, row_id: i64) -> Result<()> {
        // Check if row already exists in local versions. A row this
        // transaction has deleted is gone for it, whatever the global
        // store still holds, so the key may be taken again
        let deleted_locally = {
            let txn_versions = self.local_store()?.read();
            if txn_versions.has_locally_seen(row_id) && txn_versions.get(row_id).is_some() {
                return Err(Error::primary_key_constraint(row_id));
            }
            txn_versions
                .get_latest_local(row_id)
                .is_some_and(|version| version.is_deleted())
        };

        // A row this reader sees holds the key unless its newest write is a
        // delete committed since: that frees the key, and the commit then
        // conflicts on the row
        if !deleted_locally
            && self.version_store.quick_check_row_existence(row_id)
            && self
                .version_store
                .get_visible_version(row_id, self.reader())
                .is_some()
        {
            self.version_store.check_seen_key(row_id, self.txn_id)?;
        }

        // Check unique index constraints (READ lock).
        self.check_unique_constraints(row, row_id)
    }

    /// The row as the table stores it, its id taken: the auto-increment id
    /// given, the row validated and coerced; no key is checked
    #[inline]
    pub(super) fn admit_row(&mut self, row: &mut Row) -> Result<i64> {
        // Before any id is taken: a lowering of the counter waits or sees it
        if !self.inserting {
            (self.local_store()?.read()).note_inserting();
            self.inserting = true;
        }
        // Handle auto-increment for primary key BEFORE validation
        // This allows inserting without specifying the primary key (only if AUTO_INCREMENT)
        if let Some(pk_idx) = self.find_pk_column_index() {
            let pk_col = &self.cached_schema.columns[pk_idx];
            let is_auto_increment = pk_col.auto_increment;

            if let Some(value) = row.get(pk_idx) {
                if value.is_null() {
                    if is_auto_increment {
                        // Generate new ID for NULL primary key
                        let next_id =
                            self.version_store
                                .try_next_auto_increment_id()
                                .ok_or_else(|| {
                                    Error::invalid_argument(format!(
                                        "AUTO_INCREMENT counter exhausted for column '{}'",
                                        pk_col.name
                                    ))
                                })?;
                        let _ = row.set(pk_idx, Value::Integer(next_id));
                    } else {
                        return Err(Error::not_null_constraint(&pk_col.name));
                    }
                } else if let Some(pk_val) = value.as_int64() {
                    // Track max row_id for ORDER BY contiguous iteration optimization.
                    // Uses the auto-increment counter as a convenient max-row-id tracker.
                    let current = self.version_store.get_auto_increment_counter();
                    if pk_val > current {
                        self.version_store.set_auto_increment_counter(pk_val);
                    }
                }
            }
        }

        // Validate and coerce row AFTER auto-increment has filled in the primary key
        self.validate_and_coerce_row(row)?;

        // Extract row ID
        let row_id = self.extract_row_pk(row);

        // An INTEGER PRIMARY KEY doubles as the row id. The row-id maps
        // now store i64::MIN, but it is still the arena's and the
        // segment layer's "no row" marker, so the value stays outside
        // the addressable id space and is reported rather than accepted.
        if row_id == i64::MIN {
            return Err(Error::invalid_argument(format!(
                "PRIMARY KEY value {} is out of range (reserved) for column '{}'",
                i64::MIN,
                self.cached_schema
                    .pk_column_index()
                    .map(|i| self.cached_schema.columns[i].name.as_str())
                    .unwrap_or("?"),
            )));
        }
        Ok(row_id)
    }

    /// Keeps the handle's changes with its transaction: the transaction's
    /// commit publishes them with their WAL records, its rollback drops them
    pub fn commit(&mut self) -> Result<()> {
        Ok(())
    }

    /// Commits the local changes under a publication the caller counted, as
    /// a transaction's commit counts its tables in `begin_publish`
    ///
    /// Index updates are handled by TransactionVersionStore::commit() using batch
    /// operations to reduce lock acquisitions from O(rows × indexes) to O(indexes).
    pub(crate) fn commit_published(&mut self) -> Result<()> {
        // Commit versions to the version store (this also updates indexes)
        match &self.txn_versions {
            Some(store) => store.write_store().commit(),
            None => Ok(()),
        }
    }

    /// The version read for a row read from the transaction's own
    /// versions: its txn id, its data and its `create_time`
    fn local_read(&self, local: &RowVersion) -> RowVersion {
        RowVersion {
            txn_id: self.txn_id,
            deleted_at_txn_id: 0,
            data: local.data.clone(),
            create_time: local.create_time,
        }
    }

    /// Runs the setter on the planned hot rows from `start` on, in order,
    /// keeping the rows it changed, each validated as an insert is; a
    /// committed row it left as it is moves to `hot_same`
    fn set_planned(
        &self,
        plan: &mut PlannedUpdate,
        start: usize,
        setter: &mut RowSetter<'_>,
    ) -> Result<()> {
        let mut kept = start;
        for i in start..plan.hot.len() {
            let id = plan.hot[i].0;
            let (row, set) = setter(id, std::mem::take(&mut plan.hot[i].1))?;
            match set {
                SetRow::Skipped => {}
                SetRow::Same if plan.hot[i].2.txn_id == self.txn_id => {
                    plan.own_same.push((id, plan.hot[i].2.create_time));
                }
                SetRow::Same => {
                    // The entry is dropped with the rows not kept
                    let read = std::mem::replace(
                        &mut plan.hot[i].2,
                        RowVersion::new_with_timestamp(0, Row::new(), 0),
                    );
                    plan.hot_same.push((id, read));
                }
                SetRow::Changed => {
                    let mut row = row;
                    self.validate_and_coerce_row(&mut row)?;
                    plan.hot[i].1 = row;
                    plan.hot.swap(kept, i);
                    kept += 1;
                }
            }
        }
        plan.hot.truncate(kept);
        Ok(())
    }

    /// The rows `update` sets, except the ids in `skip`, planned. The
    /// setter runs with no lock of the transaction's rows held, so it may
    /// write through another handle
    pub(super) fn plan_rows(
        &self,
        access: ScanAccess<'_>,
        where_expr: Option<&dyn Expression>,
        setter: &mut RowSetter<'_>,
        skip: Option<&KeyMap<i64, u64>>,
        plan: &mut PlannedUpdate,
        deadline: Deadline,
    ) -> Result<()> {
        let schema = &self.cached_schema;
        let skipped = |row_id: i64| skip.is_some_and(|skip| skip.contains_key(&row_id));
        let start = plan.hot.len();
        plan.deadline = deadline;
        let fallible = where_expr.is_some_and(|expr| expr.can_fail());

        if let Some(expr) = where_expr {
            let access = write_access(schema, access, Some(expr));
            if matches!(access, WriteAccess::Key(_) | WriteAccess::KeyRange(..)) {
                read_by(true);
            }
            // The row the key names
            if let WriteAccess::Key(pk_id) = access {
                if skipped(pk_id) {
                    return Ok(());
                }
                // get_local_version keeps a local delete, which txn_versions.get()
                // would hide behind the committed row
                let read = {
                    let txn_versions = self.local();
                    if let Some(local) = txn_versions.get_local_version(pk_id) {
                        (!local.is_deleted()).then(|| (local.data.clone(), self.local_read(local)))
                    } else {
                        match deadline.is_none() {
                            true => self.version_store.get_visible_version(pk_id, self.reader()),
                            false => self.version_store.get_visible_version_charged(
                                pk_id,
                                self.reader(),
                                (deadline, &mut 0),
                            )?,
                        }
                        .filter(|version| !version.is_deleted())
                        .map(|version| (version.data.clone(), version))
                    }
                };
                self.check_read()?;
                if let Some((row, read)) = read {
                    let row = self.normalize_row_to_schema(row, schema);
                    if passes(expr, fallible, &row)? {
                        plan.hot.push((pk_id, row, read));
                        self.set_planned(plan, start, setter)?;
                    }
                }
                return Ok(());
            }

            // Every key of the range: a row's id is its key
            if let WriteAccess::KeyRange(low, high) = access {
                let keys = usize::try_from(high.saturating_sub(low).saturating_add(1)).unwrap_or(0);
                plan.hot.reserve_exact(keys);
                let mut remaining_row_ids: Vec<i64> = Vec::with_capacity(keys);
                {
                    let txn_versions = self.local();
                    self.check_read()?;
                    for row_id in low..=high {
                        deadline.charge(DeadlineSite::StorageUpdate, 1)?;
                        if skipped(row_id) {
                            continue;
                        }
                        if let Some(local) = txn_versions.get_local_version(row_id) {
                            if !local.is_deleted() {
                                let row = self.normalize_row_to_schema(local.data.clone(), schema);
                                plan.hot.push((row_id, row, self.local_read(local)));
                            }
                        } else {
                            remaining_row_ids.push(row_id);
                        }
                    }
                }
                self.set_planned(plan, start, setter)?;
                if !remaining_row_ids.is_empty() {
                    let batch_rows = self.version_store.get_visible_versions_for_update(
                        &remaining_row_ids,
                        self.txn_id,
                        deadline,
                    )?;
                    self.check_read()?;
                    let stored = plan.hot.len();
                    for (row_id, row, version) in batch_rows {
                        deadline.charge(DeadlineSite::StorageUpdate, 1)?;
                        let row = self.normalize_row_to_schema(row, schema);
                        plan.hot.push((row_id, row, version));
                    }
                    self.set_planned(plan, stored, setter)?;
                }
                return Ok(());
            }

            // The rows the indexes give, unless they cannot answer for the read
            let indexed = match &access {
                WriteAccess::Index(index) => {
                    self.read_indexes(index, expr).map(|ids| (ids, *index))
                }
                _ => None,
            };
            if let Some((mut filtered_row_ids, index)) = indexed {
                read_by(true);
                filtered_row_ids.extend(self.local_ids_missing_from(
                    index,
                    expr,
                    &filtered_row_ids,
                ));
                plan.hot.reserve_exact(filtered_row_ids.len());
                let mut remaining_row_ids: Vec<i64> = Vec::with_capacity(filtered_row_ids.len());
                {
                    let txn_versions = self.local();
                    for &row_id in &filtered_row_ids {
                        deadline.charge(DeadlineSite::StorageUpdate, 1)?;
                        if skipped(row_id) {
                            continue;
                        }
                        if let Some(local) = txn_versions.get_local_version(row_id) {
                            if !local.is_deleted() {
                                let row = self.normalize_row_to_schema(local.data.clone(), schema);
                                plan.hot.push((row_id, row, self.local_read(local)));
                            }
                        } else {
                            remaining_row_ids.push(row_id);
                        }
                    }
                }
                // The index may match in part
                let kept = keep_passing(
                    &mut plan.hot,
                    start,
                    |(_, row, _)| row,
                    expr,
                    fallible,
                    deadline,
                    DeadlineSite::StorageUpdate,
                )?;
                plan.hot.truncate(kept);
                if !remaining_row_ids.is_empty() {
                    let batch_rows = self.version_store.get_visible_versions_for_update(
                        &remaining_row_ids,
                        self.txn_id,
                        deadline,
                    )?;
                    for (row_id, row, original) in batch_rows {
                        deadline.charge(DeadlineSite::StorageUpdate, 1)?;
                        let row = self.normalize_row_to_schema(row, schema);
                        if passes(expr, fallible, &row)? {
                            plan.hot.push((row_id, row, original));
                        }
                    }
                }
                self.check_read()?;
                return self.set_planned(plan, start, setter);
            }
        }

        read_by(false);
        // Full scan: the filter is applied before rows are cloned. One that
        // can fail is not asked of a row already planned, and an error on
        // the committed copy of a row the transaction wrote is not the
        // statement's, since its own version stands for it
        let written = |row_id: i64| self.local().get_latest_local(row_id).is_some();
        let committed = match where_expr {
            Some(expr) if fallible => self
                .version_store
                .get_all_visible_rows_for_update_filtered(
                    self.txn_id,
                    expr,
                    skipped,
                    written,
                    deadline,
                )?,
            Some(expr) => self
                .version_store
                .get_all_visible_rows_for_update_filtered(
                    self.txn_id,
                    expr,
                    |_| false,
                    |_| false,
                    deadline,
                )?,
            None => self
                .version_store
                .get_all_visible_rows_for_update(self.txn_id, deadline)?,
        };
        // Collected in place, in the buffer the store returned
        let committed: Vec<_> = committed
            .into_iter()
            .filter(|(row_id, ..)| !skipped(*row_id))
            .map(|(row_id, row, original)| {
                (row_id, self.normalize_row_to_schema(row, schema), original)
            })
            .collect();
        if plan.hot.is_empty() {
            plan.hot = smallvec::SmallVec::from_vec(committed);
        } else {
            plan.hot.extend(committed);
        }
        self.check_read()?;

        // The transaction's own versions overlay the committed rows: a row
        // it deleted leaves, a row it rewrote is read as it wrote it, and a
        // row only it inserted joins. With a WHERE, a committed row it wrote
        // leaves too, and its own version is judged with the rows it inserted
        let joined;
        {
            let txn_versions = self.local();
            if txn_versions.has_local_changes() {
                let mut kept = start;
                for i in start..plan.hot.len() {
                    let row_id = plan.hot[i].0;
                    if let Some(local) = txn_versions.get_latest_local(row_id) {
                        if local.is_deleted() || where_expr.is_some() {
                            continue;
                        }
                        plan.hot[i].1 = self.normalize_row_to_schema(local.data.clone(), schema);
                        plan.hot[i].2 = self.local_read(local);
                    }
                    plan.hot.swap(kept, i);
                    kept += 1;
                }
                plan.hot.truncate(kept);
            }
            joined = plan.hot.len();
            for (row_id, version) in txn_versions.iter_local() {
                deadline.charge(DeadlineSite::StorageUpdate, 1)?;
                if skipped(row_id)
                    || version.is_deleted()
                    || (where_expr.is_none()
                        && self.version_store.quick_check_row_existence(row_id))
                {
                    continue;
                }
                let row = self.normalize_row_to_schema(version.data.clone(), schema);
                plan.hot.push((row_id, row, self.local_read(version)));
            }
        }
        if let Some(expr) = where_expr {
            let kept = keep_passing(
                &mut plan.hot,
                joined,
                |(_, row, _)| row,
                expr,
                fallible,
                deadline,
                DeadlineSite::StorageUpdate,
            )?;
            plan.hot.truncate(kept);
        }
        self.set_planned(plan, start, setter)
    }

    /// The rows `update_by_row_ids` sets, planned, with the setter run as in
    /// `plan_rows`
    pub(super) fn plan_rows_by_id(
        &self,
        row_ids: &[i64],
        setter: &mut RowSetter<'_>,
        plan: &mut PlannedUpdate,
        deadline: Deadline,
    ) -> Result<()> {
        let schema = &self.cached_schema;
        let start = plan.hot.len();
        plan.deadline = deadline;
        plan.hot.reserve_exact(row_ids.len());
        let mut remaining_row_ids: Vec<i64> = Vec::with_capacity(row_ids.len());
        {
            let txn_versions = self.local();
            self.check_read()?;
            for &row_id in row_ids {
                if let Some(local) = txn_versions.get_local_version(row_id) {
                    if !local.is_deleted() {
                        let row = self.normalize_row_to_schema(local.data.clone(), schema);
                        plan.hot.push((row_id, row, self.local_read(local)));
                    }
                } else {
                    remaining_row_ids.push(row_id);
                }
            }
        }
        self.set_planned(plan, start, setter)?;
        if !remaining_row_ids.is_empty() {
            let batch_rows = self.version_store.get_visible_versions_for_update(
                &remaining_row_ids,
                self.txn_id,
                deadline,
            )?;
            self.check_read()?;
            let stored = plan.hot.len();
            for (row_id, row, version) in batch_rows {
                let row = self.normalize_row_to_schema(row, schema);
                plan.hot.push((row_id, row, version));
            }
            self.set_planned(plan, stored, setter)?;
        }
        Ok(())
    }

    /// Writes `plan` under one hold of the transaction's rows: every row is
    /// checked, the unique keys of every new sealed row (validated when it
    /// was set) checked, and the committed rows claimed, before the first write
    pub(super) fn publish(&self, plan: &mut PlannedUpdate) -> Result<i32> {
        let count = plan.len() as i32;
        if count == 0 {
            return Ok(0);
        }
        if plan.compare_hot_keys && !plan.hot.is_empty() {
            plan.hot_keys_changed = self.hot_unique_keys_changed(plan);
        }
        #[cfg(feature = "test-failpoints")]
        if !plan.hot_same.is_empty() || !plan.own_same.is_empty() {
            crate::storage::failpoints::mvcc::same_rows_holding();
        }
        let mut txn_versions = self.writes()?;
        let layout = txn_versions.check_planned(plan)?;
        let taken = self.hold_same(&mut txn_versions, plan)?;
        let committed = plan
            .hot
            .iter()
            .filter_map(|(row_id, _, read)| (read.txn_id != self.txn_id).then_some(*row_id));
        if let Err(e) = self
            .version_store
            .claim_rows_all_or_none(committed, self.txn_id)
        {
            for row_id in taken {
                txn_versions.release_held(row_id);
            }
            return Err(e);
        }
        txn_versions.publish_planned(plan, layout);
        Ok(count)
    }

    /// Holds the claims of the committed rows the statement left as they
    /// are, each checked under its claim to be the version it read, and
    /// returns the holds it took. A row changed since, or the deadline
    /// passing, refuses the statement, which gives them back. No seal moves a row meanwhile: only a persistent
    /// database seals, and its UPDATE holds the seal fence from its read
    /// to here
    fn hold_same(
        &self,
        txn_versions: &mut TransactionVersionStore,
        plan: &mut PlannedUpdate,
    ) -> Result<Vec<i64>> {
        let mut taken: Vec<i64> = Vec::with_capacity(plan.hot_same.len());
        let deadline = plan.deadline;
        let mut held = || -> Result<()> {
            for (row_id, read) in std::mem::take(&mut plan.hot_same) {
                deadline.charge(DeadlineSite::StorageUpdate, 1)?;
                if txn_versions.hold_claim(row_id, false)? {
                    taken.push(row_id);
                }
                let head = self.version_store.newest_change_of(row_id, deadline)?;
                if head != Some(read.txn_id) {
                    return Err(self.version_store.held_read_changed(row_id, head));
                }
            }
            Ok(())
        };
        match held() {
            Ok(()) => Ok(taken),
            Err(e) => {
                for row_id in taken {
                    txn_versions.release_held(row_id);
                }
                Err(e)
            }
        }
    }

    /// Whether a planned hot row's new row differs from the version read in
    /// a column of a unique index other than the primary key
    fn hot_unique_keys_changed(&self, plan: &PlannedUpdate) -> bool {
        let pk = self.cached_schema.pk_column_index();
        let indexes = self.version_store.indexes_read();
        indexes
            .values()
            .map(|entry| &entry.index)
            .filter(|index| index.is_unique())
            .any(|index| {
                let column_ids = index.column_ids();
                if let [only] = column_ids
                    && pk == Some(*only as usize)
                {
                    return false;
                }
                plan.hot.iter().any(|(_, row, read)| {
                    column_ids
                        .iter()
                        .any(|&col_id| row.get(col_id as usize) != read.data.get(col_id as usize))
                })
            })
    }
    /// [`Self::delete_key`] charged, compiled apart so the untimed read holds
    /// no charge
    #[inline(never)]
    pub(super) fn delete_key_timed(
        &self,
        pk_id: i64,
        expr: &dyn Expression,
        fallible: bool,
        deadline: Deadline,
    ) -> Result<i32> {
        self.delete_key::<true>(pk_id, expr, fallible, deadline)
    }

    /// The DELETE of the row the key `pk_id` names when `expr` keeps it;
    /// `TIMED` charges `deadline` each run of older versions its read passes
    #[inline(always)]
    pub(super) fn delete_key<const TIMED: bool>(
        &self,
        pk_id: i64,
        expr: &dyn Expression,
        fallible: bool,
        deadline: Deadline,
    ) -> Result<i32> {
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::key_delete_read();
        // Direct O(1) lookup by primary key
        // Use get_local_version to preserve delete signal. txn_versions.get()
        // swallows deletes as None, causing fallback to committed store and
        // missing uncommitted deletes in the current transaction.
        let row_with_original = {
            let txn_versions = self.local();
            if let Some(local) = txn_versions.get_local_version(pk_id) {
                if local.is_deleted() {
                    None // Already locally deleted — don't double-count
                } else {
                    // Local version - no need to track original (already in write-set)
                    Some((local.data.clone(), None))
                }
            } else if let Some(version) = match TIMED {
                false => self.version_store.get_visible_version(pk_id, self.reader()),
                true => self.version_store.get_visible_version_charged(
                    pk_id,
                    self.reader(),
                    (deadline, &mut 0),
                )?,
            } {
                if !version.is_deleted() {
                    let data = version.data.clone();
                    Some((data, Some(version)))
                } else {
                    None
                }
            } else {
                None
            }
        };
        self.check_read()?;

        if let Some((row, original_version)) = row_with_original {
            if !passes(expr, fallible, &row)? {
                return Ok(0);
            }
            if let Some(orig) = original_version {
                // Use optimized put that skips redundant get_visible_version
                self.writes()?.put_with_original(pk_id, row, orig, true)?;
            } else {
                // Local version - use regular put
                self.writes()?.put(pk_id, row, true)?;
            }
            return Ok(1);
        }
        Ok(0)
    }
}
