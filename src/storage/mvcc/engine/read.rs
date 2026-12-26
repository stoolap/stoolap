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

use super::*;

impl MVCCEngine {
    /// Gets a version store for a table
    pub fn get_version_store(&self, name: &str) -> Result<Arc<VersionStore>> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }

        let table_name = to_lowercase_cow(name);

        let stores = self.version_stores.read();
        stores
            .get(table_name.as_ref())
            .cloned()
            .ok_or_else(|| Error::TableNotFound(table_name.as_ref().to_string()))
    }

    /// About how many committed rows table `name` holds, hot and sealed,
    /// read without a transaction or a table; None for a table it does not hold
    pub(crate) fn row_count_hint(&self, name: &str) -> Option<usize> {
        let store = self.get_version_store(name).ok()?;
        Some(self.rows_with_volumes(name, &store)?.0)
    }

    /// `row_count_hint` of table `name`, whose hot rows `store` holds, with
    /// the volumes it has sealed when it has any
    pub(crate) fn rows_with_volumes(
        &self,
        name: &str,
        store: &VersionStore,
    ) -> Option<(
        usize,
        Option<Arc<crate::storage::volume::manifest::SegmentManager>>,
    )> {
        let hot = store.committed_row_count();
        let sealed = self.segment_managers.read().get(name).cloned();
        Some(match sealed.filter(|mgr| mgr.has_segments()) {
            Some(mgr) => (
                mgr.total_row_count() + hot.saturating_sub(mgr.seal_overlap()),
                Some(mgr),
            ),
            None => (hot, None),
        })
    }

    /// The rows `row_ids` name in the latest committed state, None unless no
    /// commit published to the table across the read: a commit that has
    /// published its rows or tombstones and is not visible yet would leave a
    /// row half read. A sealed row reads only the columns `needed` marks,
    /// the others null
    pub(crate) fn fetch_rows_by_ids_settled(
        &self,
        table_name: &str,
        row_ids: &[i64],
        token: crate::storage::mvcc::version_store::LayoutToken,
        needed: Option<&[bool]>,
    ) -> Result<Option<crate::core::RowVec>> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }
        let store = self.get_version_store(table_name)?;
        self.check_cold_available(table_name, &store)?;
        let epoch = store.publish_epoch_if_quiet();
        self.fetch_rows_by_ids_in(table_name, &store, row_ids, token, epoch, needed)
    }

    /// [`Self::fetch_rows_by_ids_settled`] from `store`, found by
    /// `table_name`, whose publish epoch the caller read as `epoch`
    #[inline(always)]
    fn fetch_rows_by_ids_in(
        &self,
        table_name: &str,
        store: &Arc<VersionStore>,
        row_ids: &[i64],
        token: crate::storage::mvcc::version_store::LayoutToken,
        epoch: Option<u64>,
        needed: Option<&[bool]>,
    ) -> Result<Option<crate::core::RowVec>> {
        if epoch.is_none() {
            return Ok(None);
        }
        let read_txn_id = INVALID_TRANSACTION_ID + 1;
        let mut result = store.get_visible_versions_batch(row_ids, read_txn_id.into());

        // Fall back to cold segments for rows not found in hot
        if result.len() < row_ids.len() {
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::mvcc::pk_hot_rows_fetched();
            let mgr = self.get_or_create_segment_manager(table_name);
            // Hot rows found before the truncate count are read again after
            // it, and a truncate around the cold read is waited out and retried,
            // as is a seal around it, which removes the hot rows before it
            // clears their tombstones
            let mut stale = !result.is_empty();
            loop {
                let begun = mgr.destructions_begun();
                if mgr.is_destruction_in_progress() {
                    while mgr.is_destruction_in_progress() {
                        #[cfg(feature = "test-failpoints")]
                        crate::storage::failpoints::volume::destruction_waited();
                        std::thread::yield_now();
                    }
                    stale = true;
                    continue;
                }
                let generation = mgr.settled_seal_generation();
                if stale {
                    result = store.get_visible_versions_batch(row_ids, read_txn_id.into());
                }
                stale = true;
                if mgr.has_segments() {
                    let found_ids: crate::common::KeySet<i64> =
                        result.iter().map(|(id, _)| *id).collect();
                    // Only the volumes of complete commits hold committed rows
                    let cut = self.registry.commit_cut();
                    let cold_ids = row_ids.iter().copied().filter(|id| !found_ids.contains(id));
                    mgr.get_cold_rows_normalized(cold_ids, needed, &cut, &mut result)?;
                }
                if !mgr.is_destruction_in_progress()
                    && mgr.destructions_begun() == begun
                    && mgr.seal_generation() == generation
                {
                    break;
                }
            }
            // The manager was found by name: the table under it must still
            // be the store the schema came from
            if !Arc::ptr_eq(&self.get_version_store(table_name)?, store) {
                return Err(Error::SchemaChanged {
                    table: table_name.to_string(),
                });
            }
        }
        // The rows were captured in the layout the caller resolved for
        store.check_token(token)?;
        if store.publish_epoch_if_quiet() != epoch {
            return Ok(None);
        }
        Ok(Some(result))
    }

    /// An error when the open left one of `store`'s listed volumes unloaded:
    /// a read without a table handle refuses the table as a statement does
    #[inline]
    fn check_cold_available(&self, table_name: &str, store: &VersionStore) -> Result<()> {
        if store.is_cold_unavailable() {
            self.get_or_create_segment_manager(table_name)
                .check_available()?;
        }
        self.ddl.check_reserved(store)
    }

    /// Row `row_id` in the latest committed state: its hot version as the
    /// chain holds it whatever publishes, one row being read whole; a row
    /// not hot is read settled with the volumes, only its columns `needed`
    /// marks. None sends the caller to a view
    pub(crate) fn fetch_latest_row(
        &self,
        table_name: &str,
        row_id: i64,
        token: crate::storage::mvcc::version_store::LayoutToken,
        needed: Option<&[bool]>,
    ) -> Result<Option<crate::core::KeyRows>> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }
        let store = self.get_version_store(table_name)?;
        self.fetch_latest_row_in(table_name, &store, row_id, token, needed)
    }

    /// [`Self::fetch_latest_row`] from `store`, the table `table_name` names
    pub(crate) fn fetch_latest_row_in(
        &self,
        table_name: &str,
        store: &Arc<VersionStore>,
        row_id: i64,
        token: crate::storage::mvcc::version_store::LayoutToken,
        needed: Option<&[bool]>,
    ) -> Result<Option<crate::core::KeyRows>> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }
        self.check_cold_available(table_name, store)?;
        if let Some(hot) = store.get_visible_version(row_id, (INVALID_TRANSACTION_ID + 1).into()) {
            store.check_token(token)?;
            return Ok(Some(crate::core::KeyRows::One(row_id, hot.data)));
        }
        let epoch = store.publish_epoch_if_quiet();
        if epoch.is_none() {
            return Ok(None);
        }
        let rows = self.fetch_rows_by_ids_in(table_name, store, &[row_id], token, epoch, needed)?;
        Ok(rows.map(crate::core::KeyRows::Many))
    }

    /// The latest committed row whose `column` the unique index of that
    /// column alone holds `value` in: the hot index and the row's version,
    /// else the volumes as one snapshot holds them, all read between two
    /// equal publish epochs, since a commit changes the index before its
    /// versions. None when the index is gone or a commit published around
    /// the read. The caller asks the row its WHERE again
    pub(crate) fn fetch_latest_unique_in(
        &self,
        table_name: &str,
        store: &Arc<VersionStore>,
        (column, value): (usize, &Value),
        token: crate::storage::mvcc::version_store::LayoutToken,
        needed: Option<&[bool]>,
    ) -> Result<Option<crate::core::KeyRows>> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }
        self.check_cold_available(table_name, store)?;
        let Some(epoch) = store.publish_epoch_if_quiet() else {
            return Ok(None);
        };
        let Some(hot_row) = store.unique_row_id(column, value) else {
            return Ok(None);
        };
        let latest = (INVALID_TRANSACTION_ID + 1).into();
        let hot = hot_row.and_then(|row_id| {
            store
                .get_visible_version(row_id, latest)
                .map(|version| crate::core::KeyRows::One(row_id, version.data))
        });
        let rows = match hot {
            Some(rows) => Some(rows),
            None => {
                self.cold_unique_row(table_name, store, (column, value), token, epoch, needed)?
            }
        };
        if store.publish_epoch_if_quiet() != Some(epoch) {
            return Ok(None);
        }
        store.check_token(token)?;
        Ok(rows)
    }

    /// The rows holding `value` at `column` by the column's own index, or,
    /// `INSTEAD`, a key of the `instead` keys, each taken by its position
    /// when asked, whose index holds fewer ids, the fewest, in the latest
    /// committed state of one quiet publish epoch, in row id order while the
    /// table has no sealed rows; None when it has and `INSTEAD`, more than
    /// `cap` rows may hold every key, an index cannot answer or the table
    /// publishes or seals meanwhile. A sealed row is read as `sealed` asks
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fetch_latest_equal_in<const INSTEAD: bool>(
        &self,
        table_name: &str,
        store: &Arc<VersionStore>,
        (column, value): (usize, &Value),
        instead: InsteadKeys<'_>,
        cap: usize,
        token: crate::storage::mvcc::version_store::LayoutToken,
        sealed: SealedRead<'_>,
    ) -> Result<Option<crate::core::RowVec>> {
        use crate::storage::traits::CappedEqual;
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }
        // An unloaded volume is the normal path's to report; no manager is made by name
        if store.is_cold_unavailable() {
            return Ok(None);
        }
        self.ddl.check_reserved(store)?;
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::before_index_get_manager();
        // Taken before the name is checked, so a write the table takes under
        // another name after the check ends the read
        let Some(epoch) = store.publish_epoch_if_quiet() else {
            return Ok(None);
        };
        // Taken by name, none made; a rename after the check below moves this one
        let renames = self.renames.load(Ordering::Acquire);
        let mgrs = self.segment_managers.read();
        let mgr = mgrs.get(table_name).cloned();
        drop(mgrs);
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::index_get_manager_taken();
        if !self
            .get_version_store(table_name)
            .is_ok_and(|named| Arc::ptr_eq(&named, store))
        {
            return Ok(None);
        }
        // The manager is the store's while no rename ran across taking them
        // both, whether it holds volumes or not
        if self.renames.load(Ordering::Acquire) != renames {
            return Ok(None);
        }
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::index_get_name_checked();
        // Ids taken in a settled state; only a persisting database seals
        let generation = match &mgr {
            Some(mgr) => {
                let generation = mgr.settled_seal_generation();
                if mgr.has_segments() {
                    if INSTEAD {
                        return Ok(None);
                    }
                    let (key, held) = ((column, value), (cap, token, epoch));
                    return self.fetch_sealed_equal(store, mgr, key, held, sealed());
                }
                Some(generation)
            }
            None if self.persistence.is_some() => return Ok(None),
            None => None,
        };
        let schema = store.schema();
        let (Some(index), Some(name)) = (
            store.index_on(column),
            schema.columns.get(column).map(|c| c.name.as_str()),
        ) else {
            return Ok(None);
        };
        let mut ids = crate::core::RowIdVec::new();
        let found = crate::storage::mvcc::table::index_equality_candidates(
            &*index, &schema, name, value, cap, &mut ids,
        )?;
        // A first key holding more than one id leaves the others asked
        let taken = match found {
            Some(CappedEqual::Copied) if !INSTEAD || ids.len() <= 1 => true,
            Some(CappedEqual::Copied) => {
                let held = ids.len();
                Self::read_fewer_ids(store, &schema, instead, held, &mut ids)?.is_some()
            }
            Some(CappedEqual::OverCap) if INSTEAD => {
                Self::read_fewer_ids(store, &schema, instead, cap + 1, &mut ids)?.unwrap_or(false)
            }
            _ => false,
        };
        if !taken {
            return Ok(None);
        }
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::index_get_ids_taken();
        // The rows are hot as their ids were; one gone, sealed or deleted, ends the read
        let rows = store.get_visible_versions_batch(&ids, (INVALID_TRANSACTION_ID + 1).into());
        if rows.len() < ids.len()
            || store.publish_epoch_if_quiet() != Some(epoch)
            || mgr.map(|mgr| mgr.seal_generation()) != generation
        {
            return Ok(None);
        }
        store.check_token(token)?;
        Ok(Some(rows))
    }

    /// [`Self::fetch_latest_equal_in`]'s read of a table with sealed rows:
    /// the ids the volumes' side files and the hot index hold for `value`,
    /// each row read as it is now from `store` and its manager `mgr`. A
    /// volume keeps an updated row's old copy until compaction, so only the
    /// rows that hold `value` now are kept, before the caller asks any its
    /// WHERE. None when the probe declines or more than `cap` ids hold the
    /// key, or the table publishes after `epoch`
    #[cold]
    #[inline(never)]
    fn fetch_sealed_equal(
        &self,
        store: &Arc<VersionStore>,
        mgr: &Arc<crate::storage::volume::manifest::SegmentManager>,
        (column, value): (usize, &Value),
        (cap, token, epoch): (usize, crate::storage::mvcc::version_store::LayoutToken, u64),
        (needed, deadline): (Option<&[bool]>, crate::common::deadline::Deadline),
    ) -> Result<Option<crate::core::RowVec>> {
        use crate::storage::expression::{ComparisonExpr, Expression};
        use crate::storage::traits::{CappedEqual, ProbeScratch};
        let schema = store.schema();
        let Some(name) = schema.columns.get(column).map(|c| c.name.as_str()) else {
            return Ok(None);
        };
        // A latest committed handle on the store and manager the plan holds,
        // as a read committed statement without a view opens one; an
        // unloaded volume is the normal path's to report
        let generation = mgr.schema_generation();
        let hot = MVCCTable::new_for_read(INVALID_TRANSACTION_ID + 1, Arc::clone(store));
        if mgr.check_available().is_err()
            || hot.admit_local_rows().is_err()
            || !mgr.schema_generation_is(generation)
        {
            return Ok(None);
        }
        let table = crate::storage::volume::table::SegmentedTable::from_captured_schema(
            Box::new(hot),
            Arc::clone(mgr),
            None,
            generation,
        );
        // A declined read's side file decisions are the plan's to count
        let held = crate::storage::volume::secondary::HeldReads::new();
        let mut ids = Vec::new();
        let mut scratch = ProbeScratch {
            deadline,
            side_ids: Some(Vec::new()),
            ..ProbeScratch::default()
        };
        let found = table.equality_candidates_in(
            &[name],
            std::slice::from_ref(value),
            cap,
            &mut ids,
            &mut scratch,
        )?;
        if found != Some(CappedEqual::Copied) {
            return Ok(None);
        }
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::index_get_ids_taken();
        let key = ComparisonExpr::eq(name, value.clone()).with_column_index(column);
        let mut rows = crate::core::RowVec::with_capacity(ids.len());
        table.fetch_rows_needed_into(
            &ids,
            (&key as &dyn Expression, needed),
            &mut rows,
            deadline,
        )?;
        if store.publish_epoch_if_quiet() != Some(epoch) {
            return Ok(None);
        }
        store.check_token(token)?;
        // The rows the side files answered: those they named that hold the key
        let mut named = scratch.side_ids.unwrap_or_default();
        named.sort_unstable();
        let kept = (rows.iter())
            .filter(|(id, _)| named.binary_search(id).is_ok())
            .count();
        held.release(kept as u64);
        Ok(Some(rows))
    }

    /// Whether a key of `keys` whose index holds fewer than `held` ids, the
    /// fewest of them, each counted in one lookup without copying one, was
    /// read into `ids` in place of what they held: false when none holds
    /// fewer, `ids` untouched; None when that key's read did not fit its
    /// count, `ids` left empty
    #[inline(never)]
    fn read_fewer_ids(
        store: &VersionStore,
        schema: &crate::core::Schema,
        (keys, key_at): InsteadKeys<'_>,
        held: usize,
        ids: &mut Vec<i64>,
    ) -> Result<Option<bool>> {
        use crate::storage::traits::CappedEqual;
        let mut fewest: Option<(usize, usize, Value)> = None;
        for at in 0..keys {
            let Some((column, value)) = key_at(at) else {
                continue;
            };
            let (Some(index), Some(name)) = (
                store.index_on(column),
                schema.columns.get(column).map(|c| c.name.as_str()),
            ) else {
                continue;
            };
            let below = fewest.as_ref().map_or(held, |(count, ..)| *count);
            let count = crate::storage::mvcc::table::index_equality_count(
                &*index,
                schema,
                name,
                &value,
                below.saturating_sub(1),
            );
            if let Some(count) = count.filter(|&count| count < below) {
                fewest = Some((count, column, value));
            }
        }
        let Some((count, column, value)) = fewest else {
            return Ok(Some(false));
        };
        let value = &value;
        let (Some(index), Some(name)) = (
            store.index_on(column),
            schema.columns.get(column).map(|c| c.name.as_str()),
        ) else {
            return Ok(Some(false));
        };
        ids.clear();
        let found = crate::storage::mvcc::table::index_equality_candidates(
            &*index, schema, name, value, count, ids,
        )?;
        Ok(matches!(found, Some(CappedEqual::Copied)).then_some(true))
    }

    /// The row the volumes of `table_name` hold `value` in at `column`, the
    /// volumes read through the owners one snapshot captured, so a
    /// compaction after it cannot hide the row; no row as an empty answer
    fn cold_unique_row(
        &self,
        table_name: &str,
        store: &Arc<VersionStore>,
        (column, value): (usize, &Value),
        token: crate::storage::mvcc::version_store::LayoutToken,
        epoch: u64,
        needed: Option<&[bool]>,
    ) -> Result<Option<crate::core::KeyRows>> {
        let mgr = self.get_or_create_segment_manager(table_name);
        // A seal removes its hot rows before it clears their tombstones: the
        // value is looked up in a settled state, and one a seal moved is let go
        let generation = mgr.settled_seal_generation();
        let found = match mgr.has_segments() {
            true => {
                let default = (store.schema().columns.get(column))
                    .map_or(Value::null_unknown(), super::table::absent_cell);
                let snapshot = mgr.cold_snapshot();
                #[cfg(feature = "test-failpoints")]
                crate::storage::failpoints::mvcc::unique_read_cold_snapshot_taken();
                let loads = crate::storage::volume::manifest::ColdLoads::default();
                let found = mgr.find_row_id_by_values_with_snapshot(
                    &snapshot,
                    Some(&loads),
                    &[column],
                    &[value],
                    std::slice::from_ref(&default),
                );
                mgr.publish_loaded(loads.take());
                found?
            }
            false => None,
        };
        let rows = match found {
            Some(row_id) => {
                self.fetch_rows_by_ids_in(table_name, store, &[row_id], token, Some(epoch), needed)?
            }
            None => Some(crate::core::RowVec::new()),
        };
        if mgr.seal_generation() != generation {
            return Ok(None);
        }
        Ok(rows.map(crate::core::KeyRows::Many))
    }

    /// The rows `row_ids` name as `view` sees them in the hot store; None
    /// when one is not there, so the caller reads the cold rows too;
    /// `deadline` is charged each older version a chain walk passes
    pub(crate) fn fetch_hot_rows_at(
        &self,
        table_name: &str,
        row_ids: &[i64],
        token: crate::storage::mvcc::version_store::LayoutToken,
        view: &crate::storage::mvcc::registry::StatementView,
        deadline: crate::common::deadline::Deadline,
    ) -> Result<Option<crate::core::RowVec>> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }
        let store = self.get_version_store(table_name)?;
        self.check_cold_available(table_name, &store)?;
        let reader = crate::storage::mvcc::version_store::Reader {
            txn_id: INVALID_TRANSACTION_ID + 1,
            view: Some(view),
        };
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::volume::note_read("engine.fetch_hot_rows_at");
        let result = match deadline.is_none() {
            true => store.get_visible_versions_batch(row_ids, reader),
            false => store.get_visible_versions_batch_charged(row_ids, reader, deadline)?,
        };
        if result.len() < row_ids.len() {
            return Ok(None);
        }
        store.check_token(token)?;
        Ok(Some(result))
    }

    /// The table `name` read as `view` sees it, by a reader that writes
    /// nothing and so needs no transaction of its own
    pub(crate) fn read_table_in_view(
        &self,
        name: &str,
        view: &crate::storage::mvcc::registry::StatementView,
    ) -> Result<Box<dyn Table>> {
        if !self.is_open() {
            return Err(Error::EngineNotOpen);
        }
        self.operations().get_table_for_transaction(
            INVALID_TRANSACTION_ID + 1,
            name,
            None,
            Some(view.clone()),
            TableUse::Read,
        )
    }
}
