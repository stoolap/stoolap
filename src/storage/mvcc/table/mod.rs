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

//! MVCC Table implementation
//!
//! Provides MVCC isolation for table operations.
//!

use crate::common::{KeyMap, KeySet};
use smallvec::SmallVec;
use std::sync::Arc;

use crate::common::deadline::{Deadline, DeadlineSite, CHARGE_BEAT};
use crate::common::names::eq_names;
use crate::common::{CompactArc, I64Set};
use crate::core::{DataType, Error, IndexType, Result, Row, RowIdVec, RowVec, Schema, Value};
use crate::storage::expression::logical::OrExpr;
use crate::storage::expression::{passes, Expression};
use crate::storage::index::id_list::GroupIds;
use crate::storage::index::{BTreeIndex, BitmapIndex, HashIndex, HnswIndex, MultiColumnIndex};
use crate::storage::mvcc::commit_log::ReadPoint;
use crate::storage::mvcc::index_plan::{self, IndexPlan, Read};
use crate::storage::mvcc::registry::{CommitCut, StatementView};
use crate::storage::mvcc::scanner::{HotScanner, MVCCScanner};
use crate::storage::mvcc::txn_gate::{Admission, GateRef, TxnGate};
use crate::storage::mvcc::version_store::IndexBuildHold;
use crate::storage::mvcc::version_store::LayoutToken;
use crate::storage::mvcc::version_store::Reader;
use crate::storage::mvcc::version_store::TxnStoreWrite;
use crate::storage::mvcc::version_store::EVERY_WRITE;
use crate::storage::mvcc::version_store::{unique_beside_key, unique_error};
use crate::storage::mvcc::RowVersion;
use crate::storage::mvcc::{TransactionVersionStore, TxnTableStore, VersionStore};
use crate::storage::traits::{
    row_setter, FoundVersions, Index, IndexJudge, InsertCheck, PlannedUpdate, QueryResult,
    RowSetter, ScanAccess, Scanner, SetRow, Table, VersionMark,
};
use crate::storage::volume::side_index::{resolve_all, Domain, Resolved};
use crate::storage::MemoryResult;

mod index;
mod operations;
mod reads;
mod writes;

use super::{engine, version_store};
pub(crate) use index::{
    index_equality_candidates, index_equality_count, pk_conjunct_id, pk_equality_id, pk_list_ids,
    HistoryProbe,
};

/// What an index is filled from: every committed row as it stands, with
/// commits held off. The transaction building it adds its own rows as it
/// commits them, and a snapshot it reads at would miss later commits
const NEWEST_COMMITTED: Reader<'static> = Reader {
    txn_id: crate::storage::mvcc::registry::INVALID_TRANSACTION_ID + 1,
    view: None,
};

/// MVCC Table wrapper that provides MVCC isolation for tables
pub struct MVCCTable {
    /// Transaction ID
    txn_id: i64,
    /// Reference to the version store
    version_store: Arc<VersionStore>,
    /// Transaction-local version store (shared between multiple MVCCTable instances for same txn+table);
    /// None for a read handle of a table the transaction holds no rows of
    txn_versions: Option<Arc<TxnTableStore>>,
    /// Cached schema for returning references (Arc clone from version_store - O(1) instead of cloning)
    cached_schema: CompactArc<Schema>,
    /// The rows' layout when the cached schema was taken: what the rows
    /// this handle writes are laid out under
    layout: u64,
    /// The transaction's gate, which admits this handle's statements; None
    /// for a handle another owns and admits for
    gate: Option<GateRef>,
    /// The statement view this handle's reads are held to; None reads the
    /// newest committed state, as writes do
    view: Option<StatementView>,
    /// The write order the transaction's rows are read at: a block of a
    /// statement reads them as they stood before the statement wrote
    cut: i64,
    /// Whether this handle has had its store counted among the inserters
    inserting: bool,
    /// Whether the table holds another's history, which no statement writes
    history: bool,
    /// Scans that fell through to the full visible-row walk
    #[cfg(test)]
    full_scans: std::sync::atomic::AtomicU64,
}

/// The transaction's rows of a table as a read sees them: none through a
/// read handle, which has no store, and those written by the cut through a
/// handle that reads at one
struct LocalRows<'a>(
    Option<parking_lot::RwLockReadGuard<'a, TransactionVersionStore>>,
    i64,
);

impl LocalRows<'_> {
    /// Conservative under a cut: true while any row is held
    fn has_local_changes(&self) -> bool {
        self.0.as_ref().is_some_and(|rows| rows.has_local_changes())
    }

    fn get_local_version(&self, row_id: i64) -> Option<&RowVersion> {
        self.0.as_ref()?.local_version_at(row_id, self.1)
    }

    fn get_latest_local(&self, row_id: i64) -> Option<&RowVersion> {
        self.0.as_ref()?.local_version_at(row_id, self.1)
    }

    fn get(&self, row_id: i64) -> Option<Row> {
        self.0.as_ref()?.get_at(row_id, self.1)
    }

    fn iter_local(&self) -> impl Iterator<Item = (i64, &RowVersion)> {
        let cut = self.1;
        self.0.iter().flat_map(move |rows| rows.iter_local_at(cut))
    }

    /// The rows whose newest version holds `key` in `columns`; None under a
    /// cut, which reads older versions than the keys are of
    fn keyed(&self, layout: u64, columns: &[i32], key: &[&Value]) -> Option<Vec<i64>> {
        if self.1 != EVERY_WRITE {
            return None;
        }
        self.0.as_ref()?.local_rows_keyed(layout, columns, key)
    }

    fn values(&self, column: usize, out: &mut Vec<(Value, i64)>, written: &mut I64Set) {
        if let Some(rows) = &self.0 {
            rows.local_values(column, self.1, out, written);
        }
    }
}

/// Keeps, in order, the entries of `entries` from `start` on whose row
/// `filter` keeps, and returns how many entries are left, charging `site` a
/// run of entries at a time. Run with no guard on the transaction's rows
/// held: a filter may write through another handle
fn keep_passing<T>(
    entries: &mut [T],
    start: usize,
    row: impl Fn(&T) -> &Row,
    filter: &dyn Expression,
    fallible: bool,
    deadline: Deadline,
    site: DeadlineSite,
) -> Result<usize> {
    let mut kept = start;
    let mut from = start;
    while from < entries.len() {
        let to = (from + CHARGE_BEAT).min(entries.len());
        deadline.charge(site, to - from)?;
        for i in from..to {
            if passes(filter, fallible, row(&entries[i]))? {
                entries.swap(kept, i);
                kept += 1;
            }
        }
        from = to;
    }
    Ok(kept)
}

/// Notes the read the table's rows took: the keys or an index, or every row
#[inline]
fn read_by(index: bool) {
    use crate::storage::scan_path::ScanPath;
    match index {
        true => ScanPath::Index.taken(),
        false => ScanPath::Seq.taken(),
    }
}

/// `row` as a row of `schema` after ALTER TABLE ADD or DROP COLUMN: the
/// default value, or NULL, for a column it lacks; one past the schema's
/// last column dropped
pub(crate) fn normalize_row_to_schema(mut row: Row, schema: &Schema) -> Row {
    let schema_cols = schema.columns.len();
    let row_cols = row.len();
    if row_cols < schema_cols {
        for col in &schema.columns[row_cols..] {
            row.push(absent_cell(col));
        }
    } else if row_cols > schema_cols {
        row.truncate(schema_cols);
    }
    row
}

/// The value of `column` in a row written before the column was added
#[inline]
pub(crate) fn absent_cell(column: &crate::core::SchemaColumn) -> Value {
    match &column.default_value {
        Some(default_val) => default_val.clone(),
        None => Value::null(column.data_type),
    }
}

impl MVCCTable {
    /// Creates a new MVCC table with an owned transaction version store
    /// (wraps it in a shared `TxnTableStore` internally)
    pub fn new(
        txn_id: i64,
        version_store: Arc<VersionStore>,
        txn_versions: TransactionVersionStore,
    ) -> Self {
        // CompactArc clone - O(1) reference count increment, not full schema clone
        let (cached_schema, layout) = version_store.schema_and_layout();
        Self {
            txn_id,
            version_store,
            txn_versions: Some(Arc::new(TxnTableStore::new(txn_versions))),
            #[cfg(test)]
            full_scans: std::sync::atomic::AtomicU64::new(0),
            cached_schema,
            layout,
            gate: None,
            view: None,
            cut: EVERY_WRITE,
            inserting: false,
            history: false,
        }
    }

    /// Creates a new MVCC table with a shared transaction version store
    /// (used by the engine's get_table_for_transaction to share stores)
    pub fn new_with_shared_store(
        txn_id: i64,
        version_store: Arc<VersionStore>,
        txn_versions: Arc<TxnTableStore>,
    ) -> Self {
        // CompactArc clone - O(1) reference count increment, not full schema clone
        let (cached_schema, layout) = version_store.schema_and_layout();
        Self {
            txn_id,
            version_store,
            txn_versions: Some(txn_versions),
            #[cfg(test)]
            full_scans: std::sync::atomic::AtomicU64::new(0),
            cached_schema,
            layout,
            gate: None,
            view: None,
            cut: EVERY_WRITE,
            inserting: false,
            history: false,
        }
    }

    /// A handle for reading a table its transaction holds no rows of and
    /// does not write while the handle lives: nothing is registered for it
    pub(crate) fn new_for_read(txn_id: i64, version_store: Arc<VersionStore>) -> Self {
        let (cached_schema, layout) = version_store.schema_and_layout();
        Self {
            txn_id,
            version_store,
            txn_versions: None,
            #[cfg(test)]
            full_scans: std::sync::atomic::AtomicU64::new(0),
            cached_schema,
            layout,
            gate: None,
            view: None,
            cut: EVERY_WRITE,
            inserting: false,
            history: false,
        }
    }

    /// The handle's table is a history table when `history`: the handle
    /// refuses every write and change of it
    pub(crate) fn with_history(mut self, history: bool) -> Self {
        self.history = history;
        self
    }

    /// An error of `what` on a history table
    pub(crate) fn refuse_history(&self, what: &str) -> Result<()> {
        match self.history {
            true => Err(engine::history_refused(
                &self.cached_schema.table_name_lower,
                what,
            )),
            false => Ok(()),
        }
    }

    /// An error of `what` on a history table or a table that keeps one
    fn refuse_versioned(&self, what: &str) -> Result<()> {
        self.refuse_history(what)?;
        match self.cached_schema.is_versioned() {
            true => Err(engine::versioned_refused(
                &self.cached_schema.table_name,
                what,
            )),
            false => Ok(()),
        }
    }

    /// Admits a statement that writes, through the transaction's gate
    fn admit_write(&self) -> Result<Option<Admission>> {
        self.refuse_history("a write")?;
        TxnGate::admit_for(&self.gate)
    }

    /// The handle admits its statements through `gate`: it is handed to a
    /// caller as it is, not owned by a wrapper that admits for it
    pub(crate) fn with_txn_gate(mut self, gate: Option<GateRef>) -> Self {
        self.gate = gate;
        self
    }

    /// The handle's reads see `view`: the commits complete when it was
    /// taken, and this transaction's own writes
    pub(crate) fn with_view(mut self, view: Option<StatementView>) -> Self {
        self.view = view;
        self
    }

    /// The handle reads the transaction's rows as they stood at the write
    /// order `cut`; it writes nothing
    pub(crate) fn with_cut(mut self, cut: i64) -> Self {
        self.cut = cut;
        self
    }

    /// Who reads through this handle
    #[inline]
    fn reader(&self) -> Reader<'_> {
        Reader {
            txn_id: self.txn_id,
            view: self.view.as_ref(),
        }
    }

    /// Holds new commits off the table while an index is filled and added,
    /// once the commits publishing now are done; a write conflict when they
    /// are not, or another build holds the table, within 2 s. Refused when
    /// this transaction published rows here before its commit: the fill
    /// would leave them out, and the index would miss them once it commits
    fn hold_commits_for_index(&self) -> Result<IndexBuildHold<'_>> {
        use crate::common::time_compat::Instant;
        self.refuse_history("CREATE INDEX")?;
        let deadline = Instant::now() + std::time::Duration::from_secs(2);
        let hold = self
            .version_store
            .hold_commits_for_index(deadline)
            .ok_or_else(|| {
                Error::write_conflict(
                    self.name(),
                    None,
                    None,
                    "the table kept committing while an index waited for it",
                )
            })?;
        if self.version_store.published_early_by(self.txn_id) {
            return Err(Error::NotSupported(
                "an index on a table this transaction published rows to before its commit"
                    .to_string(),
            ));
        }
        // Another transaction's rows published before its commit are in no
        // committed state the fill reads, and its commit adds them to no index
        if self.version_store.published_early_by_any() {
            return Err(Error::write_conflict(
                self.name(),
                None,
                None,
                "another transaction published rows to the table before its commit",
            ));
        }
        Ok(hold)
    }

    /// Admits this handle to the transaction's rows it shares with earlier
    /// handles: they must be held in the layout this handle reads with
    pub(crate) fn admit_local_rows(&self) -> Result<()> {
        match &self.txn_versions {
            Some(store) => store.admit(&self.version_store, self.layout),
            None => Ok(()),
        }
    }

    /// The transaction's rows of this table, held for reading
    fn local(&self) -> LocalRows<'_> {
        let rows = self.txn_versions.as_ref().map(|store| store.read());
        LocalRows(rows, self.cut)
    }

    /// The layout this handle reads with
    pub(crate) fn layout(&self) -> u64 {
        self.layout
    }

    /// Rows captured through this handle were held in its layout when the
    /// live layout is still the handle's and open: layouts only increase.
    /// The transaction's own rows too: a newer handle wrote them only if the
    /// layout moved on, and admission refuses rows of an older one
    fn check_read(&self) -> Result<()> {
        self.version_store.check_layout(Some(self.layout))
    }

    /// The schema as the store holds it now, and the layout that goes with
    /// it: what a handle takes after changing the columns itself
    fn take_schema(&mut self) {
        (self.cached_schema, self.layout) = self.version_store.schema_and_layout();
    }

    /// Adds a column through this handle, whole at once: the statement path
    /// records the change first and lays the rows out after
    fn create_column_with_default_value(
        &mut self,
        name: &str,
        column_type: DataType,
        nullable: bool,
        default_expr: Option<String>,
        mut default_value: Option<Value>,
    ) -> Result<()> {
        self.refuse_versioned("ADD COLUMN")?;
        crate::core::check_column_name(name)?;
        // The rows take the default as a write of it would store it
        if let Some(Value::Timestamp(t)) = &mut default_value {
            use crate::core::value::{timestamp_in_range, without_leap_second};
            *t = timestamp_in_range(without_leap_second(*t))?;
        }
        let next_id = self.version_store.schema().columns.len();
        let column = crate::core::SchemaColumn::with_default_value(
            next_id,
            name,
            column_type,
            nullable,
            false,
            false,
            default_expr,
            default_value,
            None,
        );
        self.version_store.add_column(column)?;
        self.version_store.lay_out_rows();
        self.take_schema();
        Ok(())
    }

    /// The transaction's local store for a write: the rows it writes now
    /// are laid out as this handle's schema says
    fn writes(&self) -> Result<TxnStoreWrite<'_>> {
        debug_assert_eq!(self.cut, EVERY_WRITE, "a handle reading at a cut wrote");
        self.local_store().map(|store| store.write_for(self.layout))
    }

    /// The transaction's local store of this table: a read handle has none
    /// and takes no write
    fn local_store(&self) -> Result<&TxnTableStore> {
        self.txn_versions
            .as_deref()
            .ok_or_else(|| Error::internal("a read handle of a table took a write"))
    }

    /// Returns a reference to the shared transaction version store; None
    /// for a read handle
    pub fn txn_versions(&self) -> Option<&Arc<TxnTableStore>> {
        self.txn_versions.as_ref()
    }

    /// Auto-selects the optimal index type based on column data types
    ///
    /// # Type-Based Index Selection Rules:
    /// - TEXT columns → BTree index (ranges, prefixes, ordering, MIN/MAX)
    /// - JSON columns → Hash index (equality only)
    /// - BOOLEAN columns → Bitmap index (only 2 values, fast AND/OR operations)
    /// - INTEGER/FLOAT/TIMESTAMP columns → BTree index (supports range queries)
    /// - Mixed types → BTree as safe default
    ///
    /// For multi-column indexes, the first column's type determines the index type
    /// unless there's a BOOLEAN (which always gets Bitmap for AND/OR optimization).
    /// The type an index over columns of `data_types` takes, `requested`
    /// when one was asked for: a multi-column index is always MultiColumn
    /// (hash+btree hybrid)
    pub(crate) fn index_type_for(
        data_types: &[DataType],
        requested: Option<IndexType>,
    ) -> IndexType {
        if data_types.len() > 1 {
            IndexType::MultiColumn
        } else {
            requested.unwrap_or_else(|| Self::auto_select_index_type(data_types))
        }
    }

    fn auto_select_index_type(data_types: &[DataType]) -> IndexType {
        if data_types.is_empty() {
            return IndexType::BTree;
        }

        // Check if any column is BOOLEAN - use Bitmap for fast AND/OR
        let has_boolean = data_types.iter().any(|dt| matches!(dt, DataType::Boolean));
        if has_boolean && data_types.len() == 1 {
            return IndexType::Bitmap;
        }

        // Check the primary (first) column type
        match data_types[0] {
            // TEXT - BTree, for ranges, prefixes, ordering and MIN/MAX as well
            DataType::Text => IndexType::BTree,

            // JSON - Hash, as its order serves no query
            DataType::Json => IndexType::Hash,

            // BOOLEAN - use Bitmap for fast AND/OR/NOT operations
            DataType::Boolean => IndexType::Bitmap,

            // Numeric types - use BTree for range query support
            DataType::Integer | DataType::Float | DataType::Timestamp => IndexType::BTree,

            // Vector columns - use HNSW for approximate nearest neighbor search
            DataType::Vector => IndexType::Hnsw,

            // NULL type - use BTree as safe default
            DataType::Null => IndexType::BTree,
        }
    }

    /// Normalize a row to match the current schema
    fn normalize_row_to_schema(&self, row: Row, schema: &Schema) -> Row {
        normalize_row_to_schema(row, schema)
    }
}

#[cfg(test)]
impl MVCCTable {
    /// Scans that walked every visible row instead of probing an index
    pub(crate) fn full_scans(&self) -> u64 {
        self.full_scans.load(std::sync::atomic::Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests;
