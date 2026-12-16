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
use crate::storage::mvcc::txn_gate::{GateRef, TxnGate};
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

/// What an index is filled from: every committed row as it stands, with
/// commits held off. The transaction building it adds its own rows as it
/// commits them, and a snapshot it reads at would miss later commits
const NEWEST_COMMITTED: Reader<'static> = Reader {
    txn_id: crate::storage::mvcc::registry::INVALID_TRANSACTION_ID + 1,
    view: None,
};

/// Given the index entries found for a key, the index's columns and the
/// key, the row of an entry that still holds the key
type UniqueHolder<'a> = dyn FnMut(&[crate::core::IndexEntry], &[i32], &[Value]) -> Option<i64> + 'a;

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

/// The ids of the transaction's own rows, deletes among them: each hides
/// the committed copy of its row
struct LocalIds {
    ids: I64Set,
    min: bool,
}

impl LocalIds {
    fn hides(&self, row_id: i64) -> bool {
        if row_id == i64::MIN {
            self.min
        } else {
            self.ids.contains(row_id)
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

/// Where a WHERE conjunction sits on a multi-column index: equalities on the
/// leading columns and the bounds on the column after them
struct PrefixPlan {
    index: Arc<dyn crate::storage::traits::Index>,
    prefix: Vec<Value>,
    lower: Option<(Value, bool)>,
    upper: Option<(Value, bool)>,
}

/// The removed entries an index lookup under a statement view adds to each
/// index answer, read after that answer. A decline sends the lookup to the
/// scan: an answer it marks may lack rows the view sees
pub(crate) struct HistoryProbe<'a> {
    store: &'a VersionStore,
    view: &'a StatementView,
    declined: std::cell::Cell<bool>,
}

impl<'a> HistoryProbe<'a> {
    pub(crate) fn new(store: &'a VersionStore, view: &'a StatementView) -> Self {
        Self {
            store,
            view,
            declined: std::cell::Cell::new(false),
        }
    }

    pub(crate) fn declined(&self) -> bool {
        self.declined.get()
    }

    /// Hands `found` the rows whose key in `index` satisfies `matches` and
    /// left it in a commit the view does not see
    pub(crate) fn add_to(
        &self,
        index: &dyn crate::storage::traits::Index,
        matches: &dyn Fn(&[Value]) -> bool,
        found: &mut dyn FnMut(i64),
    ) {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::removal_history_read_next();
        let mut removals = smallvec::SmallVec::new();
        if !self.store.removals_unseen(self.view, &mut removals) {
            self.declined.set(true);
            return;
        }
        if removals.is_empty() {
            return;
        }
        let Some(identity) = self.store.history_identity(index) else {
            self.declined.set(true);
            return;
        };
        for removals in &removals {
            removals.each_matching(identity, matches, found);
        }
    }

    /// `add_to` into an index answer, kept sorted and unique by row id once
    /// it grows, as the lookup's intersections need
    fn merge(
        &self,
        index: &dyn crate::storage::traits::Index,
        ids: &mut RowIdVec,
        matches: &dyn Fn(&[Value]) -> bool,
    ) {
        let before = ids.len();
        self.add_to(index, matches, &mut |row_id| ids.push(row_id));
        if ids.len() > before {
            ids.sort_unstable();
            ids.dedup();
        }
    }
}

/// Whether a key's first value equals `value`, as the indexes order values
fn first_equals(key: &[Value], value: &Value) -> bool {
    key.first()
        .is_some_and(|first| first.cmp(value) == std::cmp::Ordering::Equal)
}

/// A bound on a column's values with its inclusiveness, None for no bound
type KeyBound<'a> = Option<(&'a Value, bool)>;

/// A multi-column index and, for each of its columns, the position of that
/// column's value in a key
type TupleIndex = (Arc<dyn Index>, SmallVec<[usize; 4]>);

/// A delete of rows found earlier: the ids deleted unless every id was, the
/// versions taken as found, and the rows changed since, handed back in place
type FoundDelete<'a> = (
    &'a mut Option<I64Set>,
    &'a FoundVersions,
    &'a mut Vec<(i64, Row, VersionMark)>,
);

/// Whether `value` lies within the bounds
fn within(value: &Value, lower: KeyBound<'_>, upper: KeyBound<'_>) -> bool {
    use std::cmp::Ordering;
    let above = lower.is_none_or(|(bound, inclusive)| match value.cmp(bound) {
        Ordering::Greater => true,
        Ordering::Equal => inclusive,
        Ordering::Less => false,
    });
    let below = upper.is_none_or(|(bound, inclusive)| match value.cmp(bound) {
        Ordering::Less => true,
        Ordering::Equal => inclusive,
        Ordering::Greater => false,
    });
    above && below
}

/// Whether a key's leading values equal `prefix`
fn starts_with(key: &[Value], prefix: &[Value]) -> bool {
    key.len() >= prefix.len()
        && key
            .iter()
            .zip(prefix)
            .all(|(value, wanted)| value.cmp(wanted) == std::cmp::Ordering::Equal)
}

/// The bounds a single comparison sets on a column
fn operator_bounds(operator: crate::core::Operator, value: &Value) -> (KeyBound<'_>, KeyBound<'_>) {
    use crate::core::Operator;
    match operator {
        Operator::Gt => (Some((value, false)), None),
        Operator::Gte => (Some((value, true)), None),
        Operator::Lt => (None, Some((value, false))),
        Operator::Lte => (None, Some((value, true))),
        _ => (Some((value, true)), Some((value, true))),
    }
}

/// The comparisons of an AND tree; false when a leaf is not a comparison
fn collect_conjuncts<'a>(
    expr: &'a dyn Expression,
    out: &mut Vec<(&'a str, crate::core::Operator, &'a Value)>,
) -> bool {
    if let Some(children) = expr.get_and_operands() {
        return children
            .iter()
            .all(|child| collect_conjuncts(child.as_ref(), out));
    }
    match expr.get_comparison_info() {
        Some(leaf) => {
            out.push(leaf);
            true
        }
        None => false,
    }
}

/// The primary key value when `expr` is `pk = <integer>` on a single-column
/// integer PK; anything else takes the general path
pub(crate) fn pk_equality_id(expr: &dyn Expression, schema: &Schema) -> Option<i64> {
    use crate::core::Operator;

    let pk_indices = schema.primary_key_indices();
    if pk_indices.len() != 1 {
        return None;
    }
    let pk_col = &schema.columns[pk_indices[0]];
    let (col_name, operator, value) = expr.get_comparison_info()?;
    if !eq_names(col_name, &pk_col.name) || operator != Operator::Eq {
        return None;
    }
    match value {
        Value::Integer(i) => Some(*i),
        _ => None,
    }
}

/// The primary key value when `expr` is `pk = <integer>` or an AND with
/// such a conjunct: a row's id is its key, so it names at most one row,
/// which the rest of `expr` still judges
pub(crate) fn pk_conjunct_id(expr: &dyn Expression, schema: &Schema) -> Option<i64> {
    match expr.get_and_operands() {
        Some(operands) => operands
            .iter()
            .find_map(|operand| pk_conjunct_id(operand.as_ref(), schema)),
        None => pk_equality_id(expr, schema),
    }
}

/// The row ids a primary key IN list among `scope` names, ascending and
/// once each, a NULL member left out; None without such a list, and with a
/// member that is not an integer, which leaves the list to the scan
pub(crate) fn pk_list_ids(scope: &[&dyn Expression], schema: &Schema) -> Option<RowIdVec> {
    let pk = &schema.columns[schema.pk_column_index()?].name;
    let list = scope.iter().find_map(|c| {
        c.as_any()
            .downcast_ref::<crate::storage::expression::InListExpr>()
            .filter(|list| {
                !list.is_not() && list.get_column_name().is_some_and(|n| eq_names(n, pk))
            })
    })?;
    let mut row_ids = RowIdVec::with_capacity(list.get_values().len());
    for value in list.get_values() {
        match value {
            Value::Integer(id) => row_ids.push(*id),
            Value::Null(_) => {}
            _ => return None,
        }
    }
    row_ids.sort_unstable();
    row_ids.dedup();
    Some(row_ids)
}

/// How an UPDATE or DELETE reaches the hot rows its WHERE names
enum WriteAccess<'a> {
    /// The row a primary key equality names, judged by the WHERE again
    Key(i64),
    /// Every key of a primary key index range that is the whole WHERE
    KeyRange(i64, i64),
    /// The rows an index plan gives, each judged by the WHERE again
    Index(&'a IndexPlan),
    /// Every row
    Scan,
}

/// Notes the read the table's rows took: the keys or an index, or every row
#[inline]
fn read_by(index: bool) {
    use crate::executor::prepared_select::ScanPath;
    match index {
        true => ScanPath::Index.taken(),
        false => ScanPath::Seq.taken(),
    }
}

/// `access`, decided for `where_expr` over a table of `schema`, with the
/// keys a key plan or a primary key range names taken from the WHERE; a
/// plan whose keys it does not hold, or a mixed one, reads every row
fn write_access<'a>(
    schema: &Schema,
    access: ScanAccess<'a>,
    where_expr: Option<&dyn Expression>,
) -> WriteAccess<'a> {
    let (ScanAccess::Index(plan), Some(expr)) = (access, where_expr) else {
        return WriteAccess::Scan;
    };
    match plan {
        IndexPlan::Key => pk_conjunct_id(expr, schema).map_or(WriteAccess::Scan, WriteAccess::Key),
        IndexPlan::Read {
            index,
            read: Read::Range,
        } if index.index_type() == IndexType::PrimaryKey => key_range(expr, schema)
            .map_or(WriteAccess::Index(plan), |(low, high)| {
                WriteAccess::KeyRange(low, high)
            }),
        IndexPlan::Mixed(_) => WriteAccess::Scan,
        plan => WriteAccess::Index(plan),
    }
}

/// The keys of a WHERE of comparisons on the primary key alone, row ids all;
/// None when another conjunct joins them, or the range is too wide to list
fn key_range(expr: &dyn Expression, schema: &Schema) -> Option<(i64, i64)> {
    let pk = &schema.columns[schema.pk_column_index()?].name;
    let mut leaves = Vec::new();
    if !collect_conjuncts(expr, &mut leaves)
        || !leaves.iter().all(|(column, _, _)| eq_names(column, pk))
    {
        return None;
    }
    let (start, end) = match resolve_all(
        Domain::Integer,
        leaves.iter().map(|(_, op, value)| (*op, *value)),
    ) {
        Resolved::Key(k) => (k, k),
        Resolved::Range(low, high) => (low, high),
        // No key: a range that lists none
        Resolved::Empty => (1, 0),
        Resolved::Fallback => return None,
    };
    // A wider range is read by the index, so its keys are never all listed
    const MAX_PK_RANGE_SIZE: i64 = 100_000;
    let range_size = end.saturating_sub(start).saturating_add(1);
    (range_size <= MAX_PK_RANGE_SIZE).then_some((start, end))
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
        }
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

    /// Deletes `row_ids`. With `found` None an id no version of this
    /// transaction or of the store holds is a sealed row, deleted by a
    /// marker so the log records it; with `found` given such an id is a row
    /// gone since the ids were found, left alone, a version not taken as
    /// found holds every row back and is handed to the rows changed, and
    /// the set receives the ids deleted unless every id was.
    fn delete_rows_by_id(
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
        crate::test_failpoints::cold_only_rows_claimed();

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

    /// Try to use an index to filter row IDs
    ///
    /// Returns Some(row_ids) if an index can be used, None otherwise
    /// Returns a pooled RowIdVec for efficient memory reuse.
    #[allow(clippy::only_used_in_recursion)]
    /// Row ids the committed index cannot know about: rows this transaction
    /// inserted or re-keyed. They are handed to the caller unfiltered, so the
    /// expression runs exactly once, in the caller's own per-id handling, as
    /// it does for rows the index returned.
    /// An equality `plan` reads takes only the rows whose keys match it
    fn local_ids_missing_from(
        &self,
        plan: &IndexPlan,
        expr: &dyn Expression,
        indexed: &[i64],
    ) -> Vec<i64> {
        let txn_versions = self.local();
        if !txn_versions.has_local_changes() {
            return Vec::new();
        }
        let present: I64Set = indexed.iter().copied().collect();
        let mut scope = SmallVec::new();
        index_plan::conjuncts(expr, &self.cached_schema, &mut scope);
        let ids: Vec<i64> = match self.local_keyed(&txn_versions, plan, &scope) {
            Some(keyed) => keyed
                .into_iter()
                .filter(|row_id| !present.contains(*row_id))
                .collect(),
            None => txn_versions
                .iter_local()
                .filter(|(row_id, version)| !version.is_deleted() && !present.contains(*row_id))
                .map(|(row_id, _)| row_id)
                .collect(),
        };
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::local_rows_add(ids.len());
        ids
    }

    /// The transaction's rows `plan` may name for the conjuncts in `scope`,
    /// by their keys; None when the plan is not equalities the keys answer
    fn local_keyed(
        &self,
        local: &LocalRows<'_>,
        plan: &IndexPlan,
        scope: &[&dyn Expression],
    ) -> Option<Vec<i64>> {
        use crate::core::Operator;
        let schema = &*self.cached_schema;
        // A value of another type than the column's is compared converted,
        // which the keys' hashes are not
        let keyed = |column: i32, value: &Value| {
            let held = schema.columns.get(column as usize)?.data_type;
            let asked = value.data_type();
            let numeric = |t: DataType| matches!(t, DataType::Integer | DataType::Float);
            (value.is_null()
                || asked == held
                    && matches!(
                        held,
                        DataType::Integer
                            | DataType::Float
                            | DataType::Text
                            | DataType::Boolean
                            | DataType::Timestamp
                    )
                || numeric(asked) && numeric(held))
            .then_some(())
        };
        let equal = |column: i32| {
            let name = schema.columns.get(column as usize)?.name.as_str();
            scope.iter().find_map(|c| match c.get_comparison_info() {
                Some((n, Operator::Eq, value)) if eq_names(n, name) => Some(value),
                _ => None,
            })
        };
        match plan {
            IndexPlan::Read {
                index,
                read: Read::Equal,
            } => {
                let column = *index.column_ids().first()?;
                let value = equal(column)?;
                keyed(column, value)?;
                local.keyed(self.layout, &[column], &[value])
            }
            IndexPlan::Read {
                index,
                read: Read::In,
            } => {
                let column = *index.column_ids().first()?;
                let name = schema.columns.get(column as usize)?.name.as_str();
                let list = scope.iter().find_map(|c| {
                    c.as_any()
                        .downcast_ref::<crate::storage::expression::InListExpr>()
                        .filter(|list| {
                            !list.is_not()
                                && list.get_column_name().is_some_and(|n| eq_names(n, name))
                        })
                })?;
                let mut rows = Vec::new();
                for value in list.get_values() {
                    keyed(column, value)?;
                    rows.extend(local.keyed(self.layout, &[column], &[value])?);
                }
                rows.sort_unstable();
                rows.dedup();
                Some(rows)
            }
            IndexPlan::Prefix {
                index,
                equal: count,
                ranged: false,
            } if *count == index.column_ids().len() => {
                let columns = index.column_ids();
                let mut values = SmallVec::<[&Value; 4]>::new();
                for &column in columns {
                    let value = equal(column)?;
                    keyed(column, value)?;
                    values.push(value);
                }
                local.keyed(self.layout, columns, &values)
            }
            // Every read narrows the rows: any one's keys hold them all
            IndexPlan::Intersect(reads) => reads
                .iter()
                .find_map(|read| self.local_keyed(local, read, scope)),
            IndexPlan::Union(reads) => scope
                .iter()
                .filter(|c| c.get_or_operands().is_some())
                .find_map(|&or| {
                    let mut operands = SmallVec::new();
                    index_plan::disjuncts(or, schema, &mut operands);
                    if operands.len() != reads.len() {
                        return None;
                    }
                    let mut rows = Vec::new();
                    for (read, &operand) in reads.iter().zip(&operands) {
                        let mut scope = SmallVec::new();
                        index_plan::conjuncts(operand, schema, &mut scope);
                        rows.extend(self.local_keyed(local, read, &scope)?);
                    }
                    rows.sort_unstable();
                    rows.dedup();
                    Some(rows)
                }),
            _ => None,
        }
    }

    /// Refuses a unique `index` this transaction's own rows break, against
    /// the committed rows the index holds as the transaction left them and
    /// against each other; the rows' keys are entered among its own. The
    /// index holds committed rows, and the commit enters these as any write
    fn check_local_unique(&self, index: &dyn Index, col_indices: &[usize]) -> Result<()> {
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

    /// The keys a `top_k_walk` plan, `walk`, walks for `expr`: the prefix
    /// its equalities give and the bounds on the walked column; a walk of a
    /// column's own index starts past the NULL keys. None when a key is NULL
    fn walk_keys(&self, walk: &IndexPlan, expr: &dyn Expression) -> Option<PrefixPlan> {
        use crate::core::Operator;
        let mut leaves = Vec::new();
        if !collect_conjuncts(expr, &mut leaves) {
            return None;
        }
        let (index, equal) = match walk {
            IndexPlan::Prefix { index, equal, .. } => (index, *equal),
            IndexPlan::Read { index, .. } => (index, 0),
            _ => return None,
        };
        let columns = index.column_names();
        let mut prefix = Vec::with_capacity(equal);
        for column in &columns[..equal] {
            let (_, _, value) = leaves.iter().find(|(name, op, value)| {
                *op == Operator::Eq && !value.is_null() && eq_names(name, column)
            })?;
            prefix.push((*value).clone());
        }
        let walked = columns.get(equal)?;
        let mut lower = None;
        let mut upper = None;
        for (name, op, value) in &leaves {
            if !eq_names(name, walked) {
                continue;
            }
            if value.is_null() {
                return None;
            }
            match op {
                Operator::Gt => lower = Some(((*value).clone(), false)),
                Operator::Gte => lower = Some(((*value).clone(), true)),
                Operator::Lt => upper = Some(((*value).clone(), false)),
                Operator::Lte => upper = Some(((*value).clone(), true)),
                _ => {}
            }
        }
        if equal == 0 {
            lower = lower.or(Some((Value::Null(DataType::Null), false)));
        }
        Some(PrefixPlan {
            index: Arc::clone(index),
            prefix,
            lower,
            upper,
        })
    }

    /// The ids `plan` reads for `expr`; an index read only while it names
    /// every committed row the reader sees: no snapshot older than the
    /// index, no change meanwhile the epoch or, under a view, the removal
    /// history does not cover. Every caller reads the rows through its
    /// snapshot, adds its own rows and applies `expr` again
    fn read_indexes(&self, plan: &IndexPlan, expr: &dyn Expression) -> Option<RowIdVec> {
        if plan.names_keys() {
            return self.read_plan(plan, expr, None);
        }
        let epoch = self.committed_candidate_epoch()?;
        let history = self
            .view
            .as_ref()
            .map(|view| HistoryProbe::new(&self.version_store, view));
        let row_ids = self.read_plan(plan, expr, history.as_ref())?;
        if history.as_ref().is_some_and(HistoryProbe::declined)
            || self.committed_candidate_epoch() != Some(epoch)
        {
            return None;
        }
        #[cfg(feature = "test-failpoints")]
        if history.is_some() {
            crate::test_failpoints::view_index_lookup_answered();
        }
        Some(row_ids)
    }

    /// The ids `plan` reads for `expr`, each read taking its values from
    /// `expr`'s conjuncts; None when a read the answer needs cannot answer,
    /// which leaves the rows to the scan
    fn read_plan(
        &self,
        plan: &IndexPlan,
        expr: &dyn Expression,
        history: Option<&HistoryProbe<'_>>,
    ) -> Option<RowIdVec> {
        let mut scope = SmallVec::new();
        index_plan::conjuncts(expr, &self.cached_schema, &mut scope);
        self.read_scope(plan, &scope, history)
    }

    fn read_scope(
        &self,
        plan: &IndexPlan,
        scope: &[&dyn Expression],
        history: Option<&HistoryProbe<'_>>,
    ) -> Option<RowIdVec> {
        use crate::core::Operator;
        let schema = &*self.cached_schema;
        match plan {
            IndexPlan::Key => {
                let pk = &schema.columns[schema.pk_column_index()?].name;
                let id = scope.iter().find_map(|c| match c.get_comparison_info() {
                    Some((column, Operator::Eq, Value::Integer(id))) if eq_names(column, pk) => {
                        Some(*id)
                    }
                    _ => None,
                })?;
                let mut row_ids = RowIdVec::new();
                row_ids.push(id);
                Some(row_ids)
            }
            IndexPlan::Keys => pk_list_ids(scope, schema),
            // An unindexed operand leaves the rows to a scan
            IndexPlan::Mixed(_) => None,
            IndexPlan::Read { index, read } => {
                let row_ids = self.read_column(&**index, *read, scope, history);
                #[cfg(feature = "test-failpoints")]
                crate::test_failpoints::hot_index_ids_add(
                    row_ids.as_ref().map_or(0, |ids| ids.len()),
                );
                row_ids
            }
            IndexPlan::Prefix {
                index,
                equal,
                ranged,
            } => {
                let row_ids = self.read_prefix(&**index, *equal, *ranged, scope, history);
                #[cfg(feature = "test-failpoints")]
                crate::test_failpoints::hot_index_ids_add(
                    row_ids.as_ref().map_or(0, |ids| ids.len()),
                );
                row_ids
            }
            IndexPlan::Intersect(reads) => self.read_fewest_first(reads, scope, history),
            // Any OR of the scope the reads answer, operand by operand
            IndexPlan::Union(reads) => scope
                .iter()
                .filter(|c| c.get_or_operands().is_some())
                .find_map(|&or| {
                    let mut operands = SmallVec::new();
                    index_plan::disjuncts(or, schema, &mut operands);
                    if operands.len() != reads.len() {
                        return None;
                    }
                    let answers: Option<Vec<RowIdVec>> = reads
                        .iter()
                        .zip(&operands)
                        .map(|(read, &operand)| {
                            let mut scope = SmallVec::new();
                            index_plan::conjuncts(operand, schema, &mut scope);
                            self.read_scope(read, &scope, history)
                        })
                        .collect();
                    answers.map(union_ids)
                }),
        }
    }

    /// The ids every read of an intersection names, read from the one whose
    /// keys hold the fewest ids: a further key read counted at more than
    /// `NARROWS` times the ids held so far is not read, nor a range holding
    /// more than them, whose count walks about as far as its read; their
    /// conjuncts are left to the WHERE every caller applies again to the
    /// rows. A read that cannot count is read
    fn read_fewest_first(
        &self,
        reads: &[IndexPlan],
        scope: &[&dyn Expression],
        history: Option<&HistoryProbe<'_>>,
    ) -> Option<RowIdVec> {
        // Equalities count in one lookup each, so they set the cap a range's
        // walk stops at
        let mut counted: SmallVec<[(usize, usize, bool); 4]> = SmallVec::new();
        let mut fewest = usize::MAX;
        for ranged in [false, true] {
            for (at, read) in reads.iter().enumerate() {
                let IndexPlan::Read { index, read: how } = read else {
                    if !ranged {
                        counted.push((usize::MAX, at, false));
                    }
                    continue;
                };
                if matches!(how, Read::Range | Read::LikePrefix { .. } | Read::NotEqual) != ranged {
                    continue;
                }
                let cap = if ranged { fewest } else { usize::MAX };
                let count = count_column(&**index, *how, scope, cap).unwrap_or(usize::MAX);
                fewest = fewest.min(count);
                counted.push((count, at, ranged));
            }
        }
        counted.sort_unstable();
        let mut held: Option<RowIdVec> = None;
        for (count, at, ranged) in counted {
            if let Some(ids) = &held {
                let most = if ranged { 1 } else { NARROWS };
                if ids.is_empty() {
                    break;
                }
                if count != usize::MAX && count > ids.len().saturating_mul(most) {
                    continue;
                }
            }
            let Some(ids) = self.read_scope(&reads[at], scope, history) else {
                continue;
            };
            held = Some(match held {
                Some(held) => intersect_ids(vec![held, ids]),
                None => ids,
            });
        }
        held
    }

    /// The ids `index` gives for its column's conjuncts in `scope`, read as
    /// `read` says
    fn read_column(
        &self,
        index: &dyn Index,
        read: Read,
        scope: &[&dyn Expression],
        history: Option<&HistoryProbe<'_>>,
    ) -> Option<RowIdVec> {
        use crate::core::Operator;
        let column = index.column_names()[0].as_str();
        let named = |name: &str| eq_names(name, column);
        match read {
            Read::Equal => {
                let value = equal_value(column, scope)?;
                self.query_index_with_operator(index, Operator::Eq, value, history)
            }
            Read::In => {
                let values = in_members(column, scope)?;
                let mut row_ids = index.get_row_ids_in(values);
                let probed = row_ids.len();
                if let Some(history) = history {
                    history.add_to(
                        index,
                        &|key| values.iter().any(|value| first_equals(key, value)),
                        &mut |row_id| row_ids.push(row_id),
                    );
                }
                // The index names each row once; a row kept in the
                // history may be named again, and the rows keep their order
                if row_ids.len() > probed {
                    let mut seen =
                        KeySet::with_capacity_and_hasher(row_ids.len(), Default::default());
                    row_ids.retain(|id| seen.insert(*id));
                }
                Some(row_ids)
            }
            Read::LikePrefix { .. } => {
                let (prefix, end) = scope.iter().find_map(|c| match c.get_like_prefix_info() {
                    Some((name, prefix, false)) if named(name) => {
                        let end = crate::core::pattern::Pattern::prefix_range_end(&prefix)?;
                        Some((prefix, end))
                    }
                    _ => None,
                })?;
                let (min, max) = (Value::text(&prefix), Value::text(&end));
                let entries = index
                    .find_range(
                        std::slice::from_ref(&min),
                        std::slice::from_ref(&max),
                        true,
                        false,
                    )
                    .ok()?;
                let mut row_ids = RowIdVec::with_capacity(entries.len());
                for entry in entries {
                    row_ids.push(entry.row_id);
                }
                if let Some(history) = history {
                    history.merge(index, &mut row_ids, &|key| {
                        key.first().is_some_and(|first| {
                            within(first, Some((&min, true)), Some((&max, false)))
                        })
                    });
                }
                Some(row_ids)
            }
            Read::Range => match column_bounds(column, scope) {
                (Some((min, min_inclusive)), Some((max, max_inclusive))) => {
                    let mut row_ids = index.get_row_ids_in_range(
                        std::slice::from_ref(min),
                        std::slice::from_ref(max),
                        min_inclusive,
                        max_inclusive,
                    );
                    if let Some(history) = history {
                        history.merge(index, &mut row_ids, &|key| {
                            key.first().is_some_and(|first| {
                                within(
                                    first,
                                    Some((min, min_inclusive)),
                                    Some((max, max_inclusive)),
                                )
                            })
                        });
                    }
                    Some(row_ids)
                }
                (Some((value, inclusive)), None) => {
                    let operator = if inclusive {
                        Operator::Gte
                    } else {
                        Operator::Gt
                    };
                    self.query_index_with_operator(index, operator, value, history)
                }
                (None, Some((value, inclusive))) => {
                    let operator = if inclusive {
                        Operator::Lte
                    } else {
                        Operator::Lt
                    };
                    self.query_index_with_operator(index, operator, value, history)
                }
                (None, None) => None,
            },
            // The two ranges are read only while the value holds at least
            // as many rows: past that a scan reads fewer
            Read::NotEqual => {
                use std::ops::Bound;
                let value = apart_value(column, scope).filter(|v| !v.is_null())?;
                let held = index.count_capped(
                    Bound::Included(value),
                    Bound::Included(value),
                    usize::MAX,
                )?;
                if apart_count(index, value, held)? > held {
                    return None;
                }
                let below = self.query_index_with_operator(index, Operator::Lt, value, history)?;
                let above = self.query_index_with_operator(index, Operator::Gt, value, history)?;
                Some(union_ids(vec![below, above]))
            }
        }
    }

    /// The ids a multi-column index gives for equalities on its first
    /// `equal` columns and, when `ranged`, the bounds on the next one
    fn read_prefix(
        &self,
        index: &dyn Index,
        equal: usize,
        ranged: bool,
        scope: &[&dyn Expression],
        history: Option<&HistoryProbe<'_>>,
    ) -> Option<RowIdVec> {
        use crate::core::Operator;
        let columns = index.column_names();
        let mut values: Vec<Value> = Vec::with_capacity(equal + 1);
        for column in &columns[..equal] {
            let value = scope.iter().find_map(|c| match c.get_comparison_info() {
                Some((name, Operator::Eq, value)) if eq_names(name, column) => Some(value),
                _ => None,
            })?;
            values.push(value.clone());
        }
        let bounds = match ranged {
            true => column_bounds(&columns[equal], scope),
            false => (None, None),
        };
        let mut row_ids = match bounds {
            (lower, Some((max, max_inclusive))) => {
                let mut min_key = values.clone();
                let mut max_key = values.clone();
                let min_inclusive = match lower {
                    Some((min, inclusive)) => {
                        min_key.push(min.clone());
                        inclusive
                    }
                    None => true,
                };
                max_key.push(max.clone());
                match index.find_range(&min_key, &max_key, min_inclusive, max_inclusive) {
                    Ok(entries) => entries.into_iter().map(|entry| entry.row_id).collect(),
                    Err(_) => index.get_row_ids_equal(&values),
                }
            }
            _ => index.get_row_ids_equal(&values),
        };
        // The prefix's removed rows cover the trailing range's too
        if let Some(history) = history {
            history.merge(index, &mut row_ids, &|key| starts_with(key, &values));
        }
        Some(row_ids)
    }
}

/// The bounds `scope`'s comparisons and BETWEENs set on `column`, the last
/// one on each side kept
fn column_bounds<'a>(column: &str, scope: &[&'a dyn Expression]) -> (KeyBound<'a>, KeyBound<'a>) {
    use crate::core::Operator;
    let mut bounds = (None, None);
    let mut bound = |operator: Operator, value: &'a Value| match operator {
        Operator::Gt => bounds.0 = Some((value, false)),
        Operator::Gte => bounds.0 = Some((value, true)),
        Operator::Lt => bounds.1 = Some((value, false)),
        Operator::Lte => bounds.1 = Some((value, true)),
        _ => {}
    };
    for &conjunct in scope {
        if let Some((name, operator, value)) = conjunct.get_comparison_info() {
            if eq_names(name, column) {
                bound(operator, value);
            }
        } else if let Some(between) = conjunct
            .as_any()
            .downcast_ref::<crate::storage::expression::BetweenExpr>()
            .filter(|b| b.get_column_name().is_some_and(|n| eq_names(n, column)))
        {
            for (_, operator, value) in between.collect_comparisons() {
                bound(operator, value);
            }
        }
    }
    bounds
}

/// How many times the ids held so far a further read of an intersection may
/// name and still be read
const NARROWS: usize = 4;

/// How many ids `index` holds for its column's conjuncts in `scope`, read as
/// `read` says, counted no further than `max`; None when it cannot count
fn count_column(
    index: &dyn Index,
    read: Read,
    scope: &[&dyn Expression],
    max: usize,
) -> Option<usize> {
    use std::ops::Bound;
    let column = index.column_names()[0].as_str();
    fn bound(side: KeyBound<'_>) -> std::ops::Bound<&Value> {
        match side {
            Some((value, true)) => std::ops::Bound::Included(value),
            Some((value, false)) => std::ops::Bound::Excluded(value),
            None => std::ops::Bound::Unbounded,
        }
    }
    match read {
        Read::Equal => {
            let value = equal_value(column, scope)?;
            index.count_capped(Bound::Included(value), Bound::Included(value), max)
        }
        Read::In => {
            let mut total = 0usize;
            for value in in_members(column, scope)? {
                let left = max.saturating_sub(total);
                total +=
                    index.count_capped(Bound::Included(value), Bound::Included(value), left)?;
                if total > max {
                    break;
                }
            }
            Some(total.min(max.saturating_add(1)))
        }
        Read::Range => match column_bounds(column, scope) {
            (None, None) => None,
            (lower, upper) => index.count_capped(bound(lower), bound(upper), max),
        },
        Read::LikePrefix { .. } => None,
        // Counted no further than the value's own rows, the most a read of
        // the two ranges takes; a run that would not take them is not counted
        Read::NotEqual => {
            let value = apart_value(column, scope).filter(|v| !v.is_null())?;
            let held = index.count_capped(Bound::Included(value), Bound::Included(value), max)?;
            let apart = apart_count(index, value, held.min(max))?;
            (apart <= held).then_some(apart)
        }
    }
}

/// How many ids `index` holds on either side of `value`, NULL keys left
/// out, counted no further than `max`
fn apart_count(index: &dyn Index, value: &Value, max: usize) -> Option<usize> {
    use std::ops::Bound;
    let below = index.count_capped(Bound::Unbounded, Bound::Excluded(value), max)?;
    let left = max.saturating_sub(below);
    let above = index.count_capped(Bound::Excluded(value), Bound::Unbounded, left)?;
    Some((below + above).min(max.saturating_add(1)))
}

/// The value `scope` compares `column` not equal to
fn apart_value<'a>(column: &str, scope: &[&'a dyn Expression]) -> Option<&'a Value> {
    scope.iter().find_map(|c| match c.get_comparison_info() {
        Some((name, crate::core::Operator::Ne, value)) if eq_names(name, column) => Some(value),
        _ => None,
    })
}

/// The value `scope` compares `column` equal to
fn equal_value<'a>(column: &str, scope: &[&'a dyn Expression]) -> Option<&'a Value> {
    scope.iter().find_map(|c| match c.get_comparison_info() {
        Some((name, crate::core::Operator::Eq, value)) if eq_names(name, column) => Some(value),
        _ => None,
    })
}

/// The members of `scope`'s IN list on `column`
fn in_members<'a>(column: &str, scope: &[&'a dyn Expression]) -> Option<&'a [Value]> {
    scope.iter().find_map(|c| {
        c.as_any()
            .downcast_ref::<crate::storage::expression::InListExpr>()
            .filter(|list| {
                !list.is_not() && list.get_column_name().is_some_and(|n| eq_names(n, column))
            })
            .map(|list| list.get_values())
    })
}

/// The ids every answer names
fn intersect_ids(mut answers: Vec<RowIdVec>) -> RowIdVec {
    if answers.len() == 1 {
        return answers.swap_remove(0);
    }
    // Bitset intersection: build a bitset from the larger list for O(1) lookups,
    // then retain only matching elements from the smaller list.
    // Cap at MAX_BITSET_WORDS (~1MB) to prevent OOM with large/sparse row IDs.
    // Negative row IDs skip the bitset path (id as usize wraps).
    const MAX_BITSET_WORDS: usize = 131_072;
    answers.sort_by_key(|v| v.len());
    let mut result = answers.swap_remove(0); // smallest
    for other in &answers {
        let mut max_id = 0i64;
        let mut min_id = 0i64;
        for &id in other.iter() {
            if id > max_id {
                max_id = id;
            }
            if id < min_id {
                min_id = id;
            }
        }
        let num_words = (max_id as usize / 64) + 1;
        if min_id >= 0 && num_words <= MAX_BITSET_WORDS {
            // Fast bitset path
            let mut bits = vec![0u64; num_words];
            for &id in other.iter() {
                let idx = id as usize;
                bits[idx / 64] |= 1u64 << (idx % 64);
            }
            result.retain(|id| {
                let idx = *id as usize;
                idx < num_words * 64 && (bits[idx / 64] & (1u64 << (idx % 64))) != 0
            });
        } else {
            // Fallback: I64Set-based intersection for large/sparse row IDs
            let mut set = I64Set::with_capacity(other.len());
            let mut has_i64_min = false;
            for &id in other.iter() {
                if id == i64::MIN {
                    has_i64_min = true;
                } else {
                    set.insert(id);
                }
            }
            result.retain(|id| {
                if *id == i64::MIN {
                    has_i64_min
                } else {
                    set.contains(*id)
                }
            });
        }
        if result.is_empty() {
            break;
        }
    }
    result
}

/// The ids any answer names, each once
fn union_ids(answers: Vec<RowIdVec>) -> RowIdVec {
    let mut answers = answers;
    if answers.len() == 1 {
        return answers.swap_remove(0);
    }
    // Bitset union: build a bitset for deduplication, collect unique row IDs
    // Cap at 131072 words (~1MB) to prevent OOM with large/sparse row IDs.
    // Negative row IDs (from user-specified PKs) cannot use the bitset path
    // because `id as usize` wraps to a huge value.
    const MAX_BITSET_WORDS: usize = 131_072;
    let mut max_id = 0i64;
    let mut min_id = 0i64;
    for ids in &answers {
        for &id in ids.iter() {
            if id > max_id {
                max_id = id;
            }
            if id < min_id {
                min_id = id;
            }
        }
    }
    let num_words = (max_id as usize / 64) + 1;
    let total_len: usize = answers.iter().map(|v| v.len()).sum();
    let mut result = RowIdVec::with_capacity(total_len);
    if min_id >= 0 && num_words <= MAX_BITSET_WORDS {
        // Fast bitset path
        let mut bits = vec![0u64; num_words];
        for ids in &answers {
            for &id in ids.iter() {
                let idx = id as usize;
                let word = idx / 64;
                let mask = 1u64 << (idx % 64);
                if (bits[word] & mask) == 0 {
                    bits[word] |= mask;
                    result.push(id);
                }
            }
        }
    } else {
        // Fallback: I64Set-based union for large/sparse row IDs
        let mut seen = I64Set::with_capacity(total_len);
        let mut has_i64_min = false;
        for ids in &answers {
            for &id in ids.iter() {
                if id == i64::MIN {
                    if !has_i64_min {
                        has_i64_min = true;
                        result.push(id);
                    }
                } else if seen.insert(id) {
                    result.push(id);
                }
            }
        }
    }
    result
}

impl MVCCTable {
    /// Query an index with a specific operator
    /// Returns a pooled RowIdVec for efficient memory reuse.
    fn query_index_with_operator(
        &self,
        index: &dyn crate::storage::traits::Index,
        operator: crate::core::Operator,
        value: &Value,
        history: Option<&HistoryProbe<'_>>,
    ) -> Option<RowIdVec> {
        use crate::core::Operator;

        match operator {
            Operator::Eq => {
                let mut row_ids = index.get_row_ids_equal(std::slice::from_ref(value));
                if let Some(history) = history {
                    history.merge(index, &mut row_ids, &|key| first_equals(key, value));
                }
                Some(row_ids)
            }
            Operator::Gt | Operator::Gte | Operator::Lt | Operator::Lte => {
                let mut row_ids = RowIdVec::new();
                if !index.get_row_ids_with_operator_into(operator, value, &mut row_ids) {
                    return None;
                }
                if let Some(history) = history {
                    let (lower, upper) = operator_bounds(operator, value);
                    history.merge(index, &mut row_ids, &|key| {
                        key.first().is_some_and(|first| within(first, lower, upper))
                    });
                }
                Some(row_ids)
            }
            _ => None,
        }
    }

    /// Fast path for index-based row fetching when there are no local transaction changes.
    /// Returns Some(rows) if we can serve from index, None if we should fall through to full path.
    /// Takes RowIdVec for efficient pooled memory reuse; `deadline` is
    /// charged a run of ids at a time.
    #[inline]
    fn try_fetch_from_index(
        &self,
        row_ids: RowIdVec,
        expr: &dyn Expression,
        schema: &Schema,
        limit: usize,
        offset: usize,
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        if limit == 0 {
            return Ok(Some(RowVec::new()));
        }

        if self.local().has_local_changes() {
            return Ok(None); // Fall through to full path
        }

        // No local changes - use for_each_visible for single lock acquisition + early termination
        let mut result = RowVec::with_capacity(limit.min(row_ids.len()));
        let mut skipped = 0usize;
        let fallible = expr.can_fail();
        let mut failed = None;

        self.version_store.for_each_visible(
            &row_ids,
            self.reader(),
            deadline,
            |row_id, row_data| {
                // Re-apply filter (index may return superset for complex expressions)
                let row = self.normalize_row_to_schema(row_data, schema);
                match passes(expr, fallible, &row) {
                    Ok(true) => {
                        if skipped < offset {
                            skipped += 1;
                        } else {
                            result.push((row_id, row));
                            if result.len() >= limit {
                                return false; // Stop: LIMIT reached
                            }
                        }
                    }
                    Ok(false) => {}
                    Err(e) => {
                        failed = Some(e);
                        return false;
                    }
                }
                true // Continue
            },
        )?;
        match failed {
            Some(e) => Err(e),
            None => Ok(Some(result)),
        }
    }

    /// Up to `limit` rows past `offset` that the OR `expr` keeps, read as an
    /// `IndexPlan::Mixed` of `reads` says: the rows its indexed operands
    /// name, then a scan asking the other operands of the rows left; both
    /// charge `deadline` as they read
    fn mixed_rows_with_limit(
        &self,
        reads: &[Option<IndexPlan>],
        expr: &dyn Expression,
        limit: usize,
        offset: usize,
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        if limit == 0 {
            return Ok(Some(RowVec::new()));
        }
        let schema = &*self.cached_schema;
        let mut operands = SmallVec::new();
        index_plan::disjuncts(expr, schema, &mut operands);
        if operands.len() != reads.len() {
            return Ok(None);
        }

        // An operand whose read declines joins the scanned ones
        let mut indexed_row_ids: Vec<RowIdVec> = Vec::new();
        let mut unindexed_operands: Vec<Box<dyn Expression>> = Vec::new();
        for (read, &operand) in reads.iter().zip(&operands) {
            match read
                .as_ref()
                .and_then(|plan| self.read_indexes(plan, operand))
            {
                Some(row_ids) => indexed_row_ids.push(row_ids),
                None => unindexed_operands.push(operand.clone_box()),
            }
        }

        // Only useful when we have BOTH indexed and non-indexed operands
        if indexed_row_ids.is_empty() || unindexed_operands.is_empty() {
            return Ok(None);
        }

        // Bail if there are local transaction changes (complex merge needed)
        let txn_versions = self.local();
        if txn_versions.has_local_changes() {
            return Ok(None);
        }
        drop(txn_versions);

        read_by(true);
        // Phase 1: Fetch rows matching indexed branches
        // Build a bitset/set of indexed row IDs for dedup
        const MAX_BITSET_WORDS: usize = 131_072;
        let mut max_id = 0i64;
        let mut min_id = 0i64;
        let total_indexed: usize = indexed_row_ids.iter().map(|v| v.len()).sum();
        for ids in &indexed_row_ids {
            for &id in ids.iter() {
                if id > max_id {
                    max_id = id;
                }
                if id < min_id {
                    min_id = id;
                }
            }
        }

        // Deduplicate indexed row IDs into a single RowIdVec + build lookup set
        let num_words = if max_id >= 0 {
            (max_id as usize / 64) + 1
        } else {
            0
        };
        let use_bitset = min_id >= 0 && num_words <= MAX_BITSET_WORDS;

        let mut deduped_ids = RowIdVec::with_capacity(total_indexed);
        let mut bitset = if use_bitset {
            vec![0u64; num_words]
        } else {
            vec![]
        };
        let mut id_set = if !use_bitset {
            I64Set::with_capacity(total_indexed)
        } else {
            I64Set::new()
        };

        for ids in &indexed_row_ids {
            for &id in ids.iter() {
                if use_bitset {
                    let idx = id as usize;
                    let word = idx / 64;
                    let mask = 1u64 << (idx % 64);
                    if (bitset[word] & mask) == 0 {
                        bitset[word] |= mask;
                        deduped_ids.push(id);
                    }
                } else if id_set.insert(id) {
                    deduped_ids.push(id);
                }
            }
        }

        // Fetch indexed rows
        let mut result = RowVec::with_capacity(limit.min(total_indexed + 64));
        let mut skipped = 0usize;
        let fallible = expr.can_fail();
        let mut failed = None;

        self.version_store.for_each_visible(
            &deduped_ids,
            self.reader(),
            deadline,
            |row_id, row_data| {
                let row = self.normalize_row_to_schema(row_data, schema);
                // Re-apply full OR filter to ensure correctness (index may return superset)
                match passes(expr, fallible, &row) {
                    Ok(true) => {
                        if skipped < offset {
                            skipped += 1;
                        } else {
                            result.push((row_id, row));
                            if result.len() >= limit {
                                return false;
                            }
                        }
                    }
                    Ok(false) => {}
                    Err(e) => {
                        failed = Some(e);
                        return false;
                    }
                }
                true
            },
        )?;
        if let Some(e) = failed {
            return Err(e);
        }

        if result.len() >= limit {
            return Ok(Some(result));
        }

        read_by(false);
        // Phase 2: Scan for rows matching non-indexed branches (skip already-found rows)
        // Build filter from non-indexed operands only
        let mut unindexed_filter: Box<dyn Expression> = if unindexed_operands.len() == 1 {
            unindexed_operands.into_iter().next().unwrap()
        } else {
            Box::new(OrExpr::new(unindexed_operands))
        };
        unindexed_filter.prepare_for_schema(schema);

        let remaining_offset = offset.saturating_sub(skipped);
        let mut scan_skipped = 0usize;

        // Rows phase 1 answered, left out before the filter is asked of them
        let already_found = |row_id: i64| {
            if use_bitset {
                let idx = row_id as usize;
                idx / 64 < bitset.len() && (bitset[idx / 64] & (1u64 << (idx % 64))) != 0
            } else {
                id_set.contains(row_id)
            }
        };

        // Streaming scan: filter + dedup + limit inline, no bulk materialization
        self.version_store.for_each_visible_filtered(
            self.reader(),
            unindexed_filter.as_ref(),
            already_found,
            deadline,
            |row_id, row_data| {
                let row = self.normalize_row_to_schema(row_data, schema);
                if scan_skipped < remaining_offset {
                    scan_skipped += 1;
                } else {
                    result.push((row_id, row));
                    if result.len() >= limit {
                        return false; // stop
                    }
                }
                true // continue
            },
        )?;

        Ok(Some(result))
    }

    /// Validates and coerces a row against the schema; a row that needs no
    /// coercion, holds no refused NULL, no TIMESTAMP outside the stored range
    /// and no leap second is valid as is
    #[inline(always)]
    fn validate_and_coerce_row(&self, row: &mut Row) -> Result<()> {
        let columns = &self.cached_schema.columns;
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
                crate::test_failpoints::unique_index_found();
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
    fn insert_admitted(&mut self, mut row: Row) -> Result<i64> {
        let row_id = self.prepare_insert(&mut row)?;
        self.put_inserted(row_id, row)?;
        Ok(row_id)
    }

    /// Writes the row `prepare_insert` admitted; a write that fails takes
    /// the keys its check entered back out
    fn put_inserted(&self, row_id: i64, row: Row) -> Result<()> {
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
    fn prepare_insert(&mut self, row: &mut Row) -> Result<i64> {
        let row_id = self.admit_row(row)?;
        self.check_new_row_keys(row, row_id)?;
        Ok(row_id)
    }

    /// Checks the keys of a row `admit_row` admitted as `row_id`
    #[inline]
    fn check_new_row_keys(&self, row: &Row, row_id: i64) -> Result<()> {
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
    fn admit_row(&mut self, row: &mut Row) -> Result<i64> {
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

    /// Returns the row count visible to this transaction
    ///
    /// OPTIMIZATION: Uses single-pass counting instead of per-row visibility checks.
    /// Reduces lock acquisitions from O(N) to O(1) for the global store.
    pub fn row_count(&self, deadline: Deadline) -> Result<usize> {
        // Count global visible versions in single pass (O(1) lock instead of O(N))
        let mut count = self
            .version_store
            .count_visible_rows(self.reader(), deadline)?;

        // Adjust for local changes (uncommitted in this transaction)
        let txn_versions = self.local();
        let mut unpaid = 0;
        for (row_id, version) in txn_versions.iter_local() {
            unpaid += 1;
            if unpaid == CHARGE_BEAT {
                unpaid = 0;
                deadline.charge(DeadlineSite::StorageRead, CHARGE_BEAT)?;
            }
            // Check if this row exists in global store
            let exists_in_global = self.version_store.quick_check_row_existence(row_id);

            if version.is_deleted() {
                // If deleted locally and existed in global, subtract from count
                if exists_in_global {
                    count = count.saturating_sub(1);
                }
            } else {
                // If inserted locally and not in global, add to count
                if !exists_in_global {
                    count += 1;
                }
            }
        }

        Ok(count)
    }

    /// Fast O(1) row count for COUNT(*) queries without local changes
    ///
    /// Returns Some(count) if the fast path can be used (no local changes),
    /// Returns None if the caller should fall back to the full row_count() method.
    ///
    /// OPTIMIZATION: This uses the pre-computed committed_row_count which is O(1)
    /// instead of iterating all rows with visibility checks.
    #[inline]
    pub fn fast_row_count(&self) -> Option<usize> {
        // Check if there are any local changes
        let txn_versions = self.local();
        if txn_versions.has_local_changes() {
            return None;
        }
        // A commit moves the count as it publishes, before it is visible,
        // and the count includes rows a snapshot does not see. Under a view
        // only commits that add or remove rows move it
        if self.version_store.needs_snapshot_isolation(self.txn_id) {
            return None;
        }
        let token = || match self.view.as_ref() {
            Some(view) => self.version_store.membership_token(view),
            None => self.version_store.publish_epoch_if_quiet(),
        };
        let quiet = token()?;
        let count = self.version_store.committed_row_count();
        (token() == Some(quiet)).then_some(count)
    }

    /// `ids`, sorted, with the transaction's own inserts in `txn_versions`
    /// added and its deletes taken out; `TIMED` charges `deadline` a run of
    /// its rows at a time, and the committed ids before they are sorted
    #[inline(always)]
    fn merge_local_ids<const TIMED: bool>(
        txn_versions: &LocalRows<'_>,
        ids: &mut Vec<i64>,
        deadline: Deadline,
    ) -> Result<()> {
        let mut deleted = crate::common::I64Set::new();
        let mut inserted = Vec::new();
        let mut unpaid = 0usize;
        for (row_id, version) in txn_versions.iter_local() {
            if TIMED {
                deadline.charge_one(DeadlineSite::StorageRead, &mut unpaid)?;
            }
            if version.is_deleted() {
                deleted.insert(row_id);
            } else {
                inserted.push(row_id);
            }
        }
        if TIMED {
            deadline.charge(DeadlineSite::StorageRead, ids.len())?;
        }
        ids.retain(|id| !deleted.contains(*id));
        ids.extend(inserted);
        ids.sort_unstable();
        ids.dedup();
        Ok(())
    }

    /// [`Self::merge_local_ids`] charged, compiled apart so the untimed
    /// loop holds no charge
    #[inline(never)]
    fn merge_local_ids_timed(
        txn_versions: &LocalRows<'_>,
        ids: &mut Vec<i64>,
        deadline: Deadline,
    ) -> Result<()> {
        Self::merge_local_ids::<true>(txn_versions, ids, deadline)
    }

    /// The ids of the transaction's own rows in `txn_versions`; `TIMED`
    /// charges `deadline` a run of them at a time
    #[inline(always)]
    fn local_ids<const TIMED: bool>(
        txn_versions: &LocalRows<'_>,
        deadline: Deadline,
    ) -> Result<LocalIds> {
        let mut ids = LocalIds {
            ids: I64Set::new(),
            min: false,
        };
        let mut unpaid = 0usize;
        for (row_id, _) in txn_versions.iter_local() {
            if TIMED {
                deadline.charge_one(DeadlineSite::StorageRead, &mut unpaid)?;
            }
            if row_id == i64::MIN {
                ids.min = true;
            } else {
                ids.ids.insert(row_id);
            }
        }
        Ok(ids)
    }

    /// The transaction's own rows in `txn_versions` it did not delete, as
    /// the schema reads them; the guard goes with them, so a filter asked of
    /// them runs without it. `TIMED` charges `deadline` a run of them at a
    /// time
    #[inline(always)]
    fn local_rows<const TIMED: bool>(
        &self,
        txn_versions: LocalRows<'_>,
        deadline: Deadline,
    ) -> Result<RowVec> {
        let mut rows = RowVec::new();
        let mut unpaid = 0usize;
        for (row_id, version) in txn_versions.iter_local() {
            if TIMED {
                deadline.charge_one(DeadlineSite::StorageRead, &mut unpaid)?;
            }
            if version.is_deleted() {
                continue;
            }
            let row = self.normalize_row_to_schema(version.data.clone(), &self.cached_schema);
            rows.push((row_id, row));
        }
        Ok(rows)
    }

    /// Collect all visible rows, optionally filtered
    ///
    /// Optimized to use batch fetch even when there are local changes,
    /// then merge the results.
    /// Returns RowVec for zero-allocation reuse across queries.
    #[inline]
    fn collect_visible_rows(
        &self,
        filter: Option<&dyn Expression>,
        deadline: Deadline,
    ) -> Result<RowVec> {
        let txn_versions = self.local();
        let schema = &self.cached_schema;

        // Check if we have local versions (uncommitted changes in this transaction)
        let has_local = txn_versions.has_local_changes();

        if !has_local {
            drop(txn_versions);
            // No local versions - use thread-local cached Vec for zero-allocation reuse
            // Arena storage provides 50x+ faster scans via contiguous memory access
            if let Some(expr) = filter {
                // Use filtered version - returns RowVec directly
                return self.version_store.get_all_visible_rows_filtered(
                    self.reader(),
                    expr,
                    deadline,
                );
            }

            // Use cached version for unfiltered scans (main optimization)
            let raw_rows = self
                .version_store
                .get_all_visible_rows_cached(self.reader(), deadline)?;

            // OPTIMIZATION: Skip normalization if first row matches schema column count
            // This is the common case when no ALTER TABLE ADD/DROP COLUMN has occurred
            let schema_cols = schema.columns.len();
            if raw_rows
                .first()
                .is_none_or(|(_, row)| row.len() == schema_cols)
            {
                // Fast path: all rows should have same column count, skip normalization
                return Ok(raw_rows);
            }

            // Slow path: need to normalize rows for schema evolution
            // Iterate over cached vec (drains it), collect into RowVec
            return Ok(raw_rows
                .into_iter()
                .map(|(row_id, row)| (row_id, self.normalize_row_to_schema(row, schema)))
                .collect());
        }
        let fallible = filter.is_some_and(|expr| expr.can_fail());

        // Has local versions - use batch fetch then merge
        // Step 1: Get all global rows in one batch (single lock acquisition)
        // Uses thread-local cached Vec for zero-allocation reuse
        let global_rows = self
            .version_store
            .get_all_visible_rows_cached(self.reader(), deadline)?;

        // Step 2: The local rows and their ids, the guard let go
        let (local_ids, local_rows) = match deadline.is_none() {
            true => (
                Self::local_ids::<false>(&txn_versions, deadline)?,
                self.local_rows::<false>(txn_versions, deadline)?,
            ),
            false => (
                Self::local_ids::<true>(&txn_versions, deadline)?,
                self.local_rows::<true>(txn_versions, deadline)?,
            ),
        };

        // Step 3: Pre-allocate result
        let mut rows = RowVec::with_capacity(global_rows.len() + local_rows.len());

        // Step 4: Add global rows that don't have local overrides
        for (row_id, row) in global_rows {
            deadline.charge(DeadlineSite::StorageRead, 1)?;
            if local_ids.hides(row_id) {
                continue; // Local version takes precedence
            }
            // Normalize row to match current schema (handles ALTER TABLE ADD/DROP COLUMN)
            let row = self.normalize_row_to_schema(row, schema);
            if let Some(expr) = filter
                && !passes(expr, fallible, &row)?
            {
                continue;
            }
            rows.push((row_id, row));
        }

        // Step 5: Add local versions (both updates and inserts)
        for (row_id, row) in local_rows {
            deadline.charge(DeadlineSite::StorageRead, 1)?;
            if let Some(expr) = filter
                && !passes(expr, fallible, &row)?
            {
                continue;
            }
            rows.push((row_id, row));
        }

        Ok(rows)
    }

    /// Collect visible rows with early termination when limit is reached
    /// This is the LIMIT pushdown optimization
    fn collect_visible_rows_with_limit(
        &self,
        access: ScanAccess<'_>,
        filter: Option<&dyn Expression>,
        limit: usize,
        offset: usize,
    ) -> Result<RowVec> {
        let none = Deadline::NONE;
        if let Some(rows) = self.access_rows_with_limit(access, filter, limit, offset, none)? {
            return Ok(rows);
        }
        read_by(false);
        self.visible_rows_with_limit(filter, limit, offset, none)
    }

    /// Up to `limit` visible rows past `offset` that `filter` keeps, in row
    /// order, read without the indexes; `deadline` is charged as rows are
    /// read
    fn visible_rows_with_limit(
        &self,
        filter: Option<&dyn Expression>,
        limit: usize,
        offset: usize,
        deadline: Deadline,
    ) -> Result<RowVec> {
        // The merge below checks the limit after taking a row
        if limit == 0 {
            return Ok(RowVec::new());
        }
        let schema = &self.cached_schema;
        let txn_versions = self.local();

        // Check if we have local versions (uncommitted changes in this transaction)
        let has_local = txn_versions.has_local_changes();

        if !has_local {
            drop(txn_versions);
            // No local versions - use optimized path with true LIMIT pushdown
            let raw_rows = if let Some(expr) = filter {
                // With filter + limit: use filtered limit pushdown
                // This early-terminates when limit is reached after filtering
                self.version_store.get_visible_rows_filtered_with_limit(
                    self.reader(),
                    expr,
                    limit,
                    offset,
                    deadline,
                )?
            } else {
                // No filter: use simple LIMIT pushdown
                // This avoids scanning all 10K rows for LIMIT 10 queries - ~30x speedup
                self.version_store.get_visible_rows_with_limit(
                    self.reader(),
                    limit,
                    offset,
                    deadline,
                )?
            };

            // Keep row IDs in RowVec
            return Ok(raw_rows
                .into_iter()
                .map(|(row_id, row)| (row_id, self.normalize_row_to_schema(row, schema)))
                .collect());
        }
        let bounds = (limit, offset);
        match deadline.is_none() {
            true => self.merged_rows_with_limit::<false>(txn_versions, filter, bounds, deadline),
            false => self.merged_rows_with_limit::<true>(txn_versions, filter, bounds, deadline),
        }
    }

    /// [`Self::visible_rows_with_limit`] in a transaction with rows of its
    /// own, merged over the committed ones; `TIMED` charges `deadline` a run
    /// of the rows gathered and asked at a time. Each copy stays out of its
    /// caller
    #[inline(never)]
    fn merged_rows_with_limit<const TIMED: bool>(
        &self,
        txn_versions: LocalRows<'_>,
        filter: Option<&dyn Expression>,
        (limit, offset): (usize, usize),
        deadline: Deadline,
    ) -> Result<RowVec> {
        let schema = &self.cached_schema;
        let fallible = filter.is_some_and(|expr| expr.can_fail());

        // Has local versions - use batch fetch then merge with early termination
        // Uses thread-local cached Vec for zero-allocation reuse
        let global_rows = self
            .version_store
            .get_all_visible_rows_cached(self.reader(), deadline)?;

        // A filter is asked of the local rows as they stood before it ran,
        // copied and the guard let go; with none the guard stays, and a row
        // the limit does not reach is not cloned
        let local_ids = Self::local_ids::<TIMED>(&txn_versions, deadline)?;
        let (txn_versions, local_rows) = match filter {
            Some(_) => (None, self.local_rows::<TIMED>(txn_versions, deadline)?),
            None => (Some(txn_versions), RowVec::new()),
        };

        // A user-supplied limit can be i64::MAX; only pre-allocate what
        // can actually be returned
        let mut result = RowVec::with_capacity(limit.min(4096));
        let mut count = 0;
        let mut unpaid = 0usize;

        // Add global rows that don't have local overrides
        for (row_id, row) in global_rows {
            if TIMED {
                deadline.charge_one(DeadlineSite::StorageRead, &mut unpaid)?;
            }
            if local_ids.hides(row_id) {
                continue; // Local version takes precedence
            }
            let row = self.normalize_row_to_schema(row, schema);
            if let Some(expr) = filter
                && !passes(expr, fallible, &row)?
            {
                continue;
            }
            if count >= offset {
                result.push((row_id, row));
                if result.len() >= limit {
                    return Ok(result);
                }
            }
            count += 1;
        }

        // Add local versions (both updates and inserts)
        if let Some(txn_versions) = txn_versions {
            for (row_id, version) in txn_versions.iter_local() {
                if TIMED {
                    deadline.charge_one(DeadlineSite::StorageRead, &mut unpaid)?;
                }
                if version.is_deleted() {
                    continue;
                }
                if count >= offset {
                    let row = self.normalize_row_to_schema(version.data.clone(), schema);
                    result.push((row_id, row));
                    if result.len() >= limit {
                        return Ok(result);
                    }
                }
                count += 1;
            }
            return Ok(result);
        }
        for (row_id, row) in local_rows {
            if TIMED {
                deadline.charge_one(DeadlineSite::StorageRead, &mut unpaid)?;
            }
            if let Some(expr) = filter
                && !passes(expr, fallible, &row)?
            {
                continue;
            }
            if count >= offset {
                result.push((row_id, row));
                if result.len() >= limit {
                    return Ok(result);
                }
            }
            count += 1;
        }

        Ok(result)
    }

    /// Collect visible rows with LIMIT without guaranteeing deterministic order.
    /// This is an optimization for queries with LIMIT but without ORDER BY.
    /// Since SQL doesn't guarantee order for LIMIT without ORDER BY, we can
    /// skip sorting and return rows in arbitrary order, enabling true early termination.
    fn collect_visible_rows_with_limit_unordered(
        &self,
        access: ScanAccess<'_>,
        filter: Option<&dyn Expression>,
        limit: usize,
        offset: usize,
        deadline: Deadline,
    ) -> Result<RowVec> {
        if let Some(rows) = self.access_rows_with_limit(access, filter, limit, offset, deadline)? {
            return Ok(rows);
        }
        read_by(false);
        self.limited_rows_unordered(filter, limit, offset, deadline)
    }

    /// Up to `limit` rows past `offset` that `access` reads and `filter`
    /// keeps; None when it reads every row, or declines to. `deadline` is
    /// charged as rows are read
    fn access_rows_with_limit(
        &self,
        access: ScanAccess<'_>,
        filter: Option<&dyn Expression>,
        limit: usize,
        offset: usize,
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        let (ScanAccess::Index(plan), Some(filter)) = (access, filter) else {
            return Ok(None);
        };
        match plan {
            IndexPlan::Mixed(reads) => {
                return self.mixed_rows_with_limit(reads, filter, limit, offset, deadline)
            }
            // The one row a key names is past an offset or under no limit
            IndexPlan::Key => {
                let mut rows = self.key_rows(filter, deadline)?;
                if rows.is_some() {
                    read_by(true);
                }
                if offset > 0 || limit == 0 {
                    rows.iter_mut().for_each(|rows| rows.clear());
                }
                return Ok(rows);
            }
            IndexPlan::Read {
                index,
                read: Read::Range,
            } if index.index_type() == IndexType::BTree => {
                if let Some(rows) =
                    self.walk_range_with_limit(&**index, filter, limit, offset, deadline)?
                {
                    crate::executor::prepared_select::ScanPath::IndexWalked.taken();
                    return Ok(Some(rows));
                }
            }
            _ => {}
        }
        let Some(row_ids) = self.read_indexes(plan, filter) else {
            return Ok(None);
        };
        // A key list names the transaction's own rows, read by their ids
        if plan.names_keys() && self.local().has_local_changes() {
            read_by(true);
            let rows = self.fetch_rows_by_ids(&row_ids, filter, deadline)?;
            return Ok(Some(rows.into_iter().skip(offset).take(limit).collect()));
        }
        let schema = &self.cached_schema;
        let rows = self.try_fetch_from_index(row_ids, filter, schema, limit, offset, deadline)?;
        if rows.is_some() {
            read_by(true);
        }
        Ok(rows)
    }

    /// The fewest ids a LIMIT read walks before it may give up a thinned walk
    const THINNED_WALK: usize = 960;

    /// [`Self::access_rows_with_limit`] for a range of one column `index`
    /// reads, walked in chunks of ids whose rows are read before the next
    /// chunk is taken, stopping once `limit` rows past `offset` are read.
    /// None, the rows read dropped, when it cannot walk: no statement view,
    /// local changes, a filter that can fail, an index that does not walk,
    /// a filter that keeps too few of the rows walked, or a commit that
    /// took a key out of the range while it walked
    fn walk_range_with_limit(
        &self,
        index: &dyn Index,
        filter: &dyn Expression,
        limit: usize,
        offset: usize,
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        let Some(view) = self.view.as_ref() else {
            return Ok(None);
        };
        if limit == 0 || filter.can_fail() || self.local().has_local_changes() {
            return Ok(None);
        }
        let Some(epoch) = self.committed_candidate_epoch() else {
            return Ok(None);
        };
        let mut scope = SmallVec::new();
        index_plan::conjuncts(filter, &self.cached_schema, &mut scope);
        let (lower, upper) = column_bounds(index.column_names()[0].as_str(), &scope);
        if lower.is_none() && upper.is_none() {
            return Ok(None);
        }
        // NULL, the first key, is below no value
        let null = Value::Null(DataType::Null);
        let walked_lower = lower.or(Some((&null, false)));
        let schema = &self.cached_schema;
        let mut rows = RowVec::with_capacity(limit.min(64));
        let mut skipped = 0usize;
        let mut batch: Vec<i64> = Vec::with_capacity(64);
        let mut room = 64usize;
        let mut failed = None;
        let mut unpaid = 0;
        // The rows of a batch of ids, false once `limit` rows are read
        let mut read = |batch: &[i64], rows: &mut RowVec, skipped: &mut usize| -> Result<bool> {
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::hot_index_rows_add(batch.len());
            // Room for the batch's rows before the version locks are taken
            let wanted = batch.len().min(limit - rows.len());
            rows.reserve(wanted);
            let capacity = rows.capacity();
            self.version_store.for_each_visible_with_charge(
                batch,
                self.reader(),
                deadline,
                &mut unpaid,
                |row_id, row| {
                    let row = self.normalize_row_to_schema(row, schema);
                    if !filter.evaluate_fast(&row) {
                        return true;
                    }
                    if *skipped < offset {
                        *skipped += 1;
                        return true;
                    }
                    rows.push((row_id, row));
                    rows.len() < limit
                },
            )?;
            debug_assert_eq!(rows.capacity(), capacity);
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::hot_ids_stepped();
            Ok(rows.len() < limit)
        };
        // A walk whose filter kept under half the rows it read gives up
        // past `Self::THINNED_WALK` ids: a key walked costs more than one
        // collected
        let (mut walked, mut thinned) = (0usize, false);
        let walks = index.walk_prefix_ordered(&[], walked_lower, upper, true, &mut |row_id, _| {
            batch.push(row_id);
            if batch.len() < room {
                return true;
            }
            walked += batch.len();
            let more = read(&batch, &mut rows, &mut skipped).unwrap_or_else(|error| {
                failed = Some(error);
                false
            });
            batch.clear();
            room = (room * 2).min(CHARGE_BEAT);
            thinned = more && walked >= Self::THINNED_WALK && (rows.len() + skipped) * 2 < walked;
            more && !thinned
        });
        if let Some(error) = failed {
            return Err(error);
        }
        if !walks || thinned {
            return Ok(None);
        }
        if !batch.is_empty() && rows.len() < limit {
            read(&batch, &mut rows, &mut skipped)?;
        }
        // A key taken out of the range while it walked may have moved a row
        // to a key walked later, or one passed
        let history = HistoryProbe::new(&self.version_store, view);
        let mut removed = false;
        history.add_to(
            index,
            &|key| key.first().is_some_and(|first| within(first, lower, upper)),
            &mut |_| removed = true,
        );
        if removed || history.declined() || self.committed_candidate_epoch() != Some(epoch) {
            return Ok(None);
        }
        Ok(Some(rows))
    }

    /// Up to `limit` visible rows past `offset` that `filter` keeps, read
    /// in no order and stopping once that many are read; `deadline` is
    /// charged as rows are read
    fn limited_rows_unordered(
        &self,
        filter: Option<&dyn Expression>,
        limit: usize,
        offset: usize,
        deadline: Deadline,
    ) -> Result<RowVec> {
        #[cfg(test)]
        self.full_scans
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let schema = &self.cached_schema;
        let txn_versions = self.local();

        // Check if we have local versions (uncommitted changes in this transaction)
        let has_local = txn_versions.has_local_changes();

        if !has_local {
            drop(txn_versions);
            // No local versions - use optimized unordered path with true early termination
            let raw_rows = if let Some(expr) = filter {
                self.version_store
                    .get_visible_rows_filtered_with_limit_unordered(
                        self.reader(),
                        expr,
                        limit,
                        offset,
                        deadline,
                    )?
            } else {
                self.version_store.get_visible_rows_with_limit_unordered(
                    self.reader(),
                    limit,
                    offset,
                    deadline,
                )?
            };

            // Keep row IDs in RowVec
            return Ok(raw_rows
                .into_iter()
                .map(|(row_id, row)| (row_id, self.normalize_row_to_schema(row, schema)))
                .collect());
        }

        // Has local versions - use same path as ordered (local changes are rare)
        // Early termination is already implemented in visible_rows_with_limit
        // when there are local changes
        drop(txn_versions);
        self.visible_rows_with_limit(filter, limit, offset, deadline)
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
    fn plan_rows(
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
    fn plan_rows_by_id(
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
    fn publish(&self, plan: &mut PlannedUpdate) -> Result<i32> {
        let count = plan.len() as i32;
        if count == 0 {
            return Ok(0);
        }
        if plan.compare_hot_keys && !plan.hot.is_empty() {
            plan.hot_keys_changed = self.hot_unique_keys_changed(plan);
        }
        #[cfg(feature = "test-failpoints")]
        if !plan.hot_same.is_empty() || !plan.own_same.is_empty() {
            crate::test_failpoints::same_rows_holding();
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
}

/// `key` as `index`, on `column` of `schema`, matches it: as it is for a
/// B-tree, in the column's type for an index matching stored values
/// exactly; `Err(())` when no stored value equals it, None when the types
/// do not meet or the index matches no key so
fn stored_key<'k>(
    index: &dyn Index,
    schema: &Schema,
    column: &str,
    key: &'k Value,
) -> Option<std::result::Result<std::borrow::Cow<'k, Value>, ()>> {
    use std::borrow::Cow;
    match index.index_type() {
        IndexType::BTree => Some(Ok(Cow::Borrowed(key))),
        IndexType::Hash | IndexType::Bitmap | IndexType::PrimaryKey => {
            let data_type = schema
                .columns
                .iter()
                .find(|c| eq_names(&c.name_lower, column))
                .map(|c| c.data_type)?;
            Some(match (data_type, key) {
                (DataType::Integer, Value::Float(f)) => {
                    crate::executor::Executor::lossless_float_key(*f)
                        .map(|i| Cow::Owned(Value::Integer(i)))
                        .ok_or(())
                }
                (DataType::Float, Value::Integer(i)) => {
                    crate::core::value::lossless_f64_from_i64(*i)
                        .map(|f| Cow::Owned(Value::Float(f)))
                        .ok_or(())
                }
                (data_type, key) if key.data_type() == data_type => Ok(Cow::Borrowed(key)),
                _ => return None,
            })
        }
        _ => None,
    }
}

/// How many ids `index`, on `column` of `schema`, holds for `key`, counted
/// without copying one and no further than `max`; None when it cannot count
pub(crate) fn index_equality_count(
    index: &dyn Index,
    schema: &Schema,
    column: &str,
    key: &Value,
    max: usize,
) -> Option<usize> {
    use std::ops::Bound;
    match stored_key(index, schema, column, key)? {
        Ok(stored) => index.count_capped(Bound::Included(&stored), Bound::Included(&stored), max),
        Err(()) => Some(0),
    }
}

/// The ids `index`, on `column` of `schema`, itself holds for `key`, under
/// `equality_candidates`'s cap
pub(crate) fn index_equality_candidates(
    index: &dyn Index,
    schema: &Schema,
    column: &str,
    key: &Value,
    max: usize,
    out: &mut Vec<i64>,
) -> Result<Option<crate::storage::traits::CappedEqual>> {
    match index.index_type() {
        IndexType::BTree => {
            #[cfg(feature = "test-failpoints")]
            let start = out.len();
            let found = index.get_row_ids_equal_capped_into(std::slice::from_ref(key), max, out);
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::equality_candidate_ids_copied(out.len() - start);
            Ok(found)
        }
        IndexType::Hash | IndexType::Bitmap | IndexType::PrimaryKey => {
            // These match the stored value exactly, so the key takes the column's type
            let stored = match stored_key(index, schema, column, key) {
                Some(Ok(stored)) => stored,
                Some(Err(())) => return Ok(Some(crate::storage::traits::CappedEqual::Copied)),
                None => return Ok(None),
            };
            // An index that caps before it copies answers here
            let stored = std::slice::from_ref(&*stored);
            let start = out.len();
            if let Some(found) = index.get_row_ids_equal_capped_into(stored, max, out) {
                #[cfg(feature = "test-failpoints")]
                crate::test_failpoints::equality_candidate_ids_copied(out.len() - start);
                return Ok(Some(found));
            }
            index.get_row_ids_equal_into(stored, out);
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::equality_candidate_ids_copied(out.len() - start);
            if out.len() - start > max {
                out.truncate(start);
                return Ok(Some(crate::storage::traits::CappedEqual::OverCap));
            }
            Ok(Some(crate::storage::traits::CappedEqual::Copied))
        }
        _ => Ok(None),
    }
}

#[cfg(test)]
impl MVCCTable {
    /// Scans that walked every visible row instead of probing an index
    pub(crate) fn full_scans(&self) -> u64 {
        self.full_scans.load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl MVCCTable {
    /// The multi-column index over exactly `columns`, with the position in
    /// a key over `columns` of each of its own columns
    fn tuple_index(&self, columns: &[&str]) -> Option<TupleIndex> {
        self.version_store
            .get_all_indexes()
            .into_iter()
            .find_map(|index| {
                let names = index.column_names();
                if index.index_type() != IndexType::MultiColumn || names.len() != columns.len() {
                    return None;
                }
                let order = (names.iter())
                    .map(|name| columns.iter().position(|column| eq_names(column, name)))
                    .collect::<Option<SmallVec<[usize; 4]>>>()?;
                Some((index, order))
            })
    }

    /// The ids `tuple`, a `tuple_index`, holds for `key`, at most `max`,
    /// appended to `out`. None for a value not of its column's type or a
    /// FLOAT column, as the index's hash misses an equal value of another
    /// kind, and for a view whose removals the index history declines
    fn tuple_equality_candidates(
        &self,
        (index, order): &TupleIndex,
        key: &[Value],
        max: usize,
        out: &mut Vec<i64>,
    ) -> Result<Option<crate::storage::traits::CappedEqual>> {
        use crate::storage::traits::CappedEqual;
        let ordered: SmallVec<[Value; 4]> = order.iter().map(|&at| key[at].clone()).collect();
        let types = index.data_types();
        let exact = (ordered.iter().zip(types)).all(|(value, &data_type)| {
            value.data_type() == data_type && data_type != DataType::Float
        });
        if !exact {
            return Ok(None);
        }
        let start = out.len();
        match index.get_row_ids_equal_capped_into(&ordered, max, out) {
            Some(CappedEqual::Copied) => {}
            other => return Ok(other),
        }
        if let Some(view) = self.view.as_ref() {
            let history = HistoryProbe::new(&self.version_store, view);
            history.add_to(&**index, &|stored| stored == &ordered[..], &mut |id| {
                out.push(id)
            });
            if history.declined() {
                out.truncate(start);
                return Ok(None);
            }
        }
        if out.len() - start > max {
            out.truncate(start);
            return Ok(Some(CappedEqual::OverCap));
        }
        Ok(Some(CappedEqual::Copied))
    }

    /// The rows `access` reads, this transaction's own rows among them, that
    /// `filter` keeps; None for a scan of every row
    fn access_rows(
        &self,
        access: ScanAccess<'_>,
        filter: Option<&dyn Expression>,
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        let (ScanAccess::Index(plan), Some(filter)) = (access, filter) else {
            return Ok(None);
        };
        if let IndexPlan::Key = plan {
            let rows = self.key_rows(filter, deadline)?;
            self.check_read()?;
            if rows.is_some() {
                read_by(true);
            }
            return Ok(rows);
        }
        let Some(mut row_ids) = self.read_indexes(plan, filter) else {
            return Ok(None);
        };
        read_by(true);
        if !plan.names_keys() {
            row_ids.extend(self.local_ids_missing_from(plan, filter, &row_ids));
        }
        let mut rows = RowVec::with_capacity(row_ids.len());
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::hot_index_rows_add(row_ids.len());
        self.fetch_rows_charged(&row_ids, filter, &mut rows, deadline)?;
        Ok(Some(rows))
    }

    /// The rows of `row_ids` that `filter` keeps, the transaction's own
    /// versions first, added to `rows`; `deadline` is charged a run of ids
    /// at a time. Untimed, the store's rows are read in one batch
    fn fetch_rows_charged(
        &self,
        row_ids: &[i64],
        filter: &dyn Expression,
        rows: &mut RowVec,
        deadline: Deadline,
    ) -> Result<()> {
        let txn_versions = self.local();
        let schema = &self.cached_schema;
        let fallible = filter.can_fail();

        // Without local changes every id reads the global store, as given
        let mut global_row_ids = Vec::new();
        let global_ids: &[i64] = if txn_versions.has_local_changes() {
            // Don't pre-allocate based on row_ids.len() — for volume-backed tables,
            // indexes may contain row_ids that exist in frozen volumes but not in
            // the version store. Most lookups will be misses, so pre-allocating
            // for all of them wastes memory.
            global_row_ids.reserve(row_ids.len().min(4096));

            // Step 1: Check local versions first (uncommitted changes in this transaction)
            let start = rows.len();
            for ids in row_ids.chunks(CHARGE_BEAT) {
                deadline.charge(DeadlineSite::StorageRead, ids.len())?;
                for &row_id in ids {
                    if let Some(version) = txn_versions.get_local_version(row_id) {
                        if !version.is_deleted() {
                            // Normalize row to match current schema (handles ALTER TABLE ADD/DROP COLUMN)
                            let row = self.normalize_row_to_schema(version.data.clone(), schema);
                            rows.push((row_id, row));
                        }
                        // Skip global lookup - local version takes precedence
                    } else {
                        // Need to fetch from global store
                        global_row_ids.push(row_id);
                    }
                }
            }
            drop(txn_versions);
            let kept = keep_passing(
                rows.as_mut_slice(),
                start,
                |(_, row)| row,
                filter,
                fallible,
                deadline,
                DeadlineSite::StorageRead,
            )?;
            rows.truncate(kept);
            &global_row_ids
        } else {
            drop(txn_versions);
            row_ids
        };

        // Step 2: Batch fetch from global store (single lock acquisition)
        if !global_ids.is_empty() {
            if !deadline.is_none() {
                return self.fetch_global_timed(global_ids, filter, rows, deadline);
            }
            let global_rows = self
                .version_store
                .get_visible_versions_batch(global_ids, self.reader());
            self.check_read()?;

            // Apply filter to fetched rows
            for (row_id, row) in global_rows {
                // Normalize row to match current schema (handles ALTER TABLE ADD/DROP COLUMN)
                let row = self.normalize_row_to_schema(row, schema);
                if passes(filter, fallible, &row)? {
                    rows.push((row_id, row));
                }
            }
            return Ok(());
        }
        self.check_read()
    }

    /// The store's rows of [`Self::fetch_rows_charged`], a run of ids at a
    /// time, read as `for_each_visible` charges them: the run, and each run
    /// of older versions a chain walk passes. The filter is asked after the
    /// store's locks are let go. Compiled apart so the untimed loop holds no
    /// charge, which costs it registers
    #[inline(never)]
    fn fetch_global_timed(
        &self,
        global_ids: &[i64],
        filter: &dyn Expression,
        rows: &mut RowVec,
        deadline: Deadline,
    ) -> Result<()> {
        let fallible = filter.can_fail();
        for ids in global_ids.chunks(CHARGE_BEAT) {
            let mut batch = self.version_store.get_visible_versions_batch_charged(
                ids,
                self.reader(),
                deadline,
            )?;
            self.check_read()?;
            for (row_id, row) in batch.iter_mut() {
                let row = self.normalize_row_to_schema(std::mem::take(row), &self.cached_schema);
                if passes(filter, fallible, &row)? {
                    rows.push((*row_id, row));
                }
            }
        }
        Ok(())
    }

    /// [`Self::delete_key`] charged, compiled apart so the untimed read holds
    /// no charge
    #[inline(never)]
    fn delete_key_timed(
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
    fn delete_key<const TIMED: bool>(
        &self,
        pk_id: i64,
        expr: &dyn Expression,
        fallible: bool,
        deadline: Deadline,
    ) -> Result<i32> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::key_delete_read();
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

    /// The committed rows of `row_ids` this transaction sees, added to `rows`
    #[inline(always)]
    fn visible_rows_of(&self, row_ids: &[i64], rows: &mut RowVec) {
        for &row_id in row_ids.iter() {
            if let Some(version) = self
                .version_store
                .get_visible_version(row_id, self.reader())
                && !version.is_deleted()
            {
                rows.push((row_id, version.data.clone()));
            }
        }
    }

    /// [`Self::visible_rows_of`] a run of ids at a time, each charged to
    /// `deadline` before it is read; compiled apart so the untimed loop
    /// holds no charge
    #[inline(never)]
    fn visible_rows_timed(
        &self,
        row_ids: &[i64],
        rows: &mut RowVec,
        deadline: Deadline,
    ) -> Result<()> {
        for ids in row_ids.chunks(CHARGE_BEAT) {
            deadline.charge(DeadlineSite::StorageRead, ids.len())?;
            self.visible_rows_of(ids, rows);
        }
        Ok(())
    }

    /// The row an `IndexPlan::Key` names in `filter`, the transaction's own
    /// version before the committed one, when `filter` keeps it; None when
    /// the key is not an integer, which leaves the rows to the scan. A timed
    /// read charges `deadline` the older versions it passes
    fn key_rows(&self, filter: &dyn Expression, deadline: Deadline) -> Result<Option<RowVec>> {
        let schema = &self.cached_schema;
        // A filter that is the key equality alone keeps the row it names
        let whole = pk_equality_id(filter, schema);
        let Some(id) = whole.or_else(|| pk_conjunct_id(filter, schema)) else {
            return Ok(None);
        };
        // get_local_version keeps a local delete, which txn_versions.get()
        // would hide behind the committed row
        let row = {
            let txn_versions = self.local();
            match txn_versions.get_local_version(id) {
                Some(local) => (!local.is_deleted()).then(|| local.data.clone()),
                None => match deadline.is_none() {
                    true => self.version_store.get_visible_version(id, self.reader()),
                    false => self.version_store.get_visible_version_charged(
                        id,
                        self.reader(),
                        (deadline, &mut 0),
                    )?,
                }
                .filter(|version| !version.is_deleted())
                .map(|version| version.data.clone()),
            }
        };
        let mut rows = RowVec::new();
        if let Some(row) = row {
            let row = self.normalize_row_to_schema(row, schema);
            if whole.is_some() || passes(filter, filter.can_fail(), &row)? {
                rows.push((id, row));
            }
        }
        Ok(Some(rows))
    }

    /// Every visible row `where_expr` keeps, read through the statement's
    /// view when it has one
    fn scan_every(
        &self,
        schema: CompactArc<Schema>,
        column_indices: &[usize],
        where_expr: Option<&dyn Expression>,
        deadline: Deadline,
    ) -> Result<Box<dyn Scanner>> {
        // Fall back to full scan - use MVCCScanner with RowVec for cache reuse
        #[cfg(test)]
        self.full_scans
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // Through a statement view the rows read later are the ones read now
        let shared = !self.local().has_local_changes();
        if let Some(view) = self.view.as_ref().filter(|_| shared) {
            let Some(rows) = self.version_store.hot_rows() else {
                return Ok(Box::new(MVCCScanner::empty(column_indices.to_vec())));
            };
            self.check_read()?;
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::hot_scan_checked();
            return Ok(Box::new(HotScanner::new(
                rows,
                self.reader(),
                view.clone(),
                where_expr,
                schema,
                column_indices,
                deadline,
            )));
        }
        let rows = self.collect_visible_rows(where_expr, deadline)?;
        self.check_read()?;
        let scanner = MVCCScanner::from_rows(rows, schema, column_indices.to_vec());
        Ok(Box::new(scanner))
    }
}

impl Table for MVCCTable {
    fn name(&self) -> &str {
        self.version_store.table_name()
    }

    fn schema(&self) -> &Schema {
        &self.cached_schema
    }

    fn txn_id(&self) -> i64 {
        self.txn_id
    }

    fn cold_row_holds(
        &self,
        row_id: i64,
        columns: &[usize],
        values: &[&Value],
        deleted: &dyn Fn() -> bool,
    ) -> bool {
        match &self.txn_versions {
            Some(store) => store
                .read()
                .cold_row_holds(row_id, columns, values, deleted),
            None => !deleted(),
        }
    }

    fn committing_at(&self, commit_seq: u64) -> Option<i64> {
        self.version_store.committing_at(commit_seq)
    }

    fn layout_token(&self) -> LayoutToken {
        self.version_store.token_for(self.layout)
    }

    fn schema_arc(&self) -> CompactArc<Schema> {
        self.cached_schema.clone()
    }

    /// Fetch rows by their IDs, applying filter
    ///
    /// Fetch rows into a reusable RowVec buffer.
    /// Optimized to use batch fetch for global store rows,
    /// reducing lock contention from O(n) to O(1).
    fn fetch_rows_by_ids_into(
        &self,
        row_ids: &[i64],
        filter: &dyn Expression,
        rows: &mut RowVec,
        deadline: Deadline,
    ) -> Result<()> {
        self.fetch_rows_charged(row_ids, filter, rows, deadline)
    }

    fn create_column(&mut self, name: &str, column_type: DataType, nullable: bool) -> Result<()> {
        self.create_column_with_default_value(name, column_type, nullable, None, None)
    }

    fn drop_column(&mut self, name: &str) -> Result<()> {
        self.version_store.drop_column_at_once(name)?;
        self.take_schema();
        Ok(())
    }

    fn insert_with_id(&mut self, mut row: Row) -> Result<(i64, Row)> {
        let _admitted = TxnGate::admit_for(&self.gate)?;
        let row_id = self.prepare_insert(&mut row)?;
        let inserted_row = row.clone();
        self.put_inserted(row_id, row)?;
        Ok((row_id, inserted_row))
    }

    fn insert_discard(&mut self, row: Row) -> Result<i64> {
        let _admitted = TxnGate::admit_for(&self.gate)?;
        self.insert_admitted(row)
    }

    fn insert_batch(&mut self, rows: Vec<Row>) -> Result<()> {
        let _admitted = TxnGate::admit_for(&self.gate)?;
        // Each row goes in as insert_discard puts it, under the one admission
        #[cfg(feature = "test-failpoints")]
        let mut written = 0;
        for row in rows {
            self.insert_admitted(row)?;
            #[cfg(feature = "test-failpoints")]
            {
                written += 1;
                crate::test_failpoints::batch_rows_written(written);
            }
        }
        Ok(())
    }

    fn update(
        &mut self,
        access: ScanAccess<'_>,
        where_expr: Option<&dyn Expression>,
        setter: &mut dyn FnMut(i64, Row) -> Result<(Row, bool)>,
        deadline: Deadline,
    ) -> Result<i32> {
        self.update_holding(access, where_expr, &mut row_setter(setter), deadline)
    }

    fn update_holding(
        &mut self,
        access: ScanAccess<'_>,
        where_expr: Option<&dyn Expression>,
        setter: &mut RowSetter<'_>,
        deadline: Deadline,
    ) -> Result<i32> {
        let _admitted = TxnGate::admit_for(&self.gate)?;
        let mut plan = PlannedUpdate::default();
        self.plan_rows(access, where_expr, setter, None, &mut plan, deadline)?;
        self.publish(&mut plan)
    }

    fn update_by_row_ids(
        &mut self,
        row_ids: &[i64],
        setter: &mut dyn FnMut(i64, Row) -> Result<(Row, bool)>,
    ) -> Result<i32> {
        self.update_by_row_ids_with_deadline(row_ids, setter, Deadline::NONE)
    }

    fn update_by_row_ids_with_deadline(
        &mut self,
        row_ids: &[i64],
        setter: &mut dyn FnMut(i64, Row) -> Result<(Row, bool)>,
        deadline: Deadline,
    ) -> Result<i32> {
        self.update_holding_by_row_ids(row_ids, &mut row_setter(setter), deadline)
    }

    fn update_holding_by_row_ids(
        &mut self,
        row_ids: &[i64],
        setter: &mut RowSetter<'_>,
        deadline: Deadline,
    ) -> Result<i32> {
        let _admitted = TxnGate::admit_for(&self.gate)?;
        let mut plan = PlannedUpdate::default();
        self.plan_rows_by_id(row_ids, setter, &mut plan, deadline)?;
        self.publish(&mut plan)
    }

    fn plan_update(
        &mut self,
        access: ScanAccess<'_>,
        where_expr: Option<&dyn Expression>,
        setter: &mut RowSetter<'_>,
        skip: Option<&KeyMap<i64, u64>>,
        plan: &mut PlannedUpdate,
        deadline: Deadline,
    ) -> Result<()> {
        let _admitted = TxnGate::admit_for(&self.gate)?;
        self.plan_rows(access, where_expr, setter, skip, plan, deadline)
    }

    fn plan_update_by_row_ids(
        &mut self,
        row_ids: &[i64],
        setter: &mut RowSetter<'_>,
        plan: &mut PlannedUpdate,
    ) -> Result<()> {
        self.plan_update_by_row_ids_with_deadline(row_ids, setter, plan, Deadline::NONE)
    }

    fn plan_update_by_row_ids_with_deadline(
        &mut self,
        row_ids: &[i64],
        setter: &mut RowSetter<'_>,
        plan: &mut PlannedUpdate,
        deadline: Deadline,
    ) -> Result<()> {
        let _admitted = TxnGate::admit_for(&self.gate)?;
        self.plan_rows_by_id(row_ids, setter, plan, deadline)
    }

    fn validate_row(&self, row: &mut Row) -> Result<()> {
        self.validate_and_coerce_row(row)
    }

    fn admit_loaded_row(&mut self, row: &mut Row) -> Result<i64> {
        let _admitted = TxnGate::admit_for(&self.gate)?;
        self.admit_row(row)
    }

    fn insert_checked(&mut self, mut row: Row, checked: &mut InsertCheck<'_>) -> Result<i64> {
        let _admitted = TxnGate::admit_for(&self.gate)?;
        let row_id = self.admit_row(&mut row)?;
        let new_key = |id: i64| self.version_store.check_new_keys(&[id], self.txn_id);
        checked.check_keys(&*self, &row, &new_key)?;
        self.check_new_row_keys(&row, row_id)?;
        checked.keep(&row);
        self.put_inserted(row_id, row)?;
        Ok(row_id)
    }

    fn publish_update(&mut self, plan: &mut PlannedUpdate) -> Result<i32> {
        let _admitted = TxnGate::admit_for(&self.gate)?;
        self.publish(plan)
    }

    fn delete_by_row_ids(&mut self, row_ids: &[i64]) -> Result<i32> {
        let _admitted = TxnGate::admit_for(&self.gate)?;
        self.delete_rows_by_id(row_ids, None)
    }

    fn delete_found(
        &mut self,
        row_ids: &mut Vec<i64>,
        found: &FoundVersions,
        changed: &mut Vec<(i64, Row, VersionMark)>,
        _deadline: Deadline,
    ) -> Result<i32> {
        let _admitted = TxnGate::admit_for(&self.gate)?;
        let mut deleted = None;
        let count = self.delete_rows_by_id(row_ids, Some((&mut deleted, found, changed)))?;
        if let Some(deleted) = deleted {
            row_ids.retain(|id| deleted.contains(*id));
        }
        Ok(count)
    }

    fn get_active_row_ids(&self, deadline: Deadline) -> Result<Vec<i64>> {
        // Only the keys this transaction sees: a committed delete stays in
        // the version tree until it is collected, but it is not a row
        let mut ids = self.version_store.visible_row_ids_excluding(
            self.reader(),
            &crate::common::I64Set::new(),
            usize::MAX,
            deadline,
        )?;
        // The transaction's own inserts and deletes are part of what it sees
        let txn_versions = self.local();
        if txn_versions.has_local_changes() {
            match deadline.is_none() {
                true => Self::merge_local_ids::<false>(&txn_versions, &mut ids, deadline)?,
                false => Self::merge_local_ids_timed(&txn_versions, &mut ids, deadline)?,
            }
        }
        Ok(ids)
    }

    fn visible_row_ids_excluding(
        &self,
        exclude: &crate::common::I64Set,
        limit: usize,
        deadline: Deadline,
    ) -> Result<Vec<i64>> {
        // A transaction with writes of its own reads the whole key list
        if self.local().has_local_changes() {
            let excluding = crate::storage::traits::table::active_ids_excluding;
            return excluding(self, exclude, limit, deadline);
        }
        self.version_store
            .visible_row_ids_excluding(self.reader(), exclude, limit, deadline)
    }

    fn collect_hot_row_ids_into(&self, dest: &mut crate::common::KeySet<i64>) {
        // Only a hot version the reader sees hides a sealed copy: one a
        // commit still publishes leaves the copy it replaces shown
        if self.view.is_some() {
            self.version_store
                .collect_seen_row_ids_into(self.reader(), dest);
        } else {
            self.version_store
                .collect_decided_row_ids_into(self.reader(), dest);
        }
    }

    fn collect_committed_row_ids_into(&self, dest: &mut crate::common::KeySet<i64>) {
        (self.version_store).collect_seen_row_ids_into(NEWEST_COMMITTED, dest);
    }

    fn collect_seen_row_ids_into(
        &self,
        dest: &mut crate::common::KeySet<i64>,
        deadline: Deadline,
    ) -> Result<bool> {
        let store = &self.version_store;
        store.insert_seen_row_ids(self.reader(), dest, deadline)?;
        Ok(true)
    }

    fn has_row_id(&self, row_id: i64) -> Result<bool> {
        Ok(self.version_store.has_committed_row(row_id))
    }

    fn has_decided_row(&self, row_id: i64) -> Result<bool> {
        // As `collect_hot_row_ids_into` decides: under a view, by what it sees
        Ok(self
            .version_store
            .has_decided_row(|| self.reader(), row_id, self.view.is_some()))
    }

    fn has_visible_row(&self, row_id: i64, deadline: Deadline) -> Result<bool> {
        let txn_versions = self.local();
        if txn_versions.get_local_version(row_id).is_some() {
            return Ok(true);
        }
        drop(txn_versions);
        // A row with no committed version here, the case of every sealed row
        // no one changed, has nothing visible: one lookup instead of the walk
        if !self.version_store.has_committed_row(row_id) {
            return Ok(false);
        }
        let store = &self.version_store;
        Ok(store
            .has_any_visible_version(&[row_id], self.reader(), deadline)?
            .is_some())
    }

    fn try_claim_row(&self, row_id: i64) -> Result<()> {
        let _admitted = TxnGate::admit_for(&self.gate)?;
        // The claim and its write set entry change together, so a failed
        // statement's release cannot fall between them
        let mut writes = self.writes()?;
        self.version_store.try_claim_row(row_id, self.txn_id)?;
        // Track this claim in TransactionVersionStore's write_set so that
        // commit/rollback releases it. Without this, claims made directly
        // on VersionStore (for cold row UPDATE/DELETE) are never released
        // because TransactionVersionStore::commit() only drains write_set.
        writes.track_external_claim(row_id);
        Ok(())
    }

    fn release_claim(&self, row_id: i64) {
        // A closed transaction's finish releases every claim
        let Ok(_admitted) = TxnGate::admit_for(&self.gate) else {
            return;
        };
        // A read handle holds no claim
        if let Ok(mut writes) = self.writes() {
            writes.release_external_claim(row_id);
        }
    }

    fn hold_claim_row(&self, row_id: i64) -> Result<bool> {
        let _admitted = TxnGate::admit_for(&self.gate)?;
        self.writes()?.hold_claim(row_id, true)
    }

    fn release_held_claim(&self, row_id: i64) {
        let Ok(_admitted) = TxnGate::admit_for(&self.gate) else {
            return;
        };
        if let Ok(mut writes) = self.writes() {
            writes.release_held(row_id);
        }
    }

    fn delete(
        &mut self,
        access: ScanAccess<'_>,
        where_expr: Option<&dyn Expression>,
        deadline: Deadline,
    ) -> Result<i32> {
        let _admitted = TxnGate::admit_for(&self.gate)?;
        // OPTIMIZATION: Borrow schema instead of cloning - saves allocation per delete
        let schema = &self.cached_schema;
        let fallible = where_expr.is_some_and(|expr| expr.can_fail());
        let verify_version =
            where_expr.is_some() && !self.version_store.needs_snapshot_isolation(self.txn_id);

        if let Some(expr) = where_expr {
            let access = write_access(schema, access, Some(expr));
            if matches!(access, WriteAccess::Key(_) | WriteAccess::KeyRange(..)) {
                read_by(true);
            }
            if let WriteAccess::Key(pk_id) = access {
                return match deadline.is_none() {
                    true => self.delete_key::<false>(pk_id, expr, fallible, deadline),
                    false => self.delete_key_timed(pk_id, expr, fallible, deadline),
                };
            }

            // Every key of the range: PK IS the row_id
            if let WriteAccess::KeyRange(low, high) = access {
                let keys = usize::try_from(high.saturating_sub(low).saturating_add(1)).unwrap_or(0);
                // OPTIMIZATION: Track original versions to avoid redundant lookups
                let mut local_rows = RowVec::with_capacity(keys / 4);
                let mut rows_with_originals: Vec<(i64, Row, crate::storage::mvcc::RowVersion)> =
                    Vec::with_capacity(keys);

                // Step 1: Check local versions first (single lock acquisition)
                // Use get_local_version to distinguish "no local version" from "locally deleted"
                let mut remaining_row_ids: Vec<i64> = Vec::with_capacity(keys);
                {
                    let txn_versions = self.local();
                    for row_id in low..=high {
                        deadline.charge(DeadlineSite::StorageDelete, 1)?;
                        if let Some(local) = txn_versions.get_local_version(row_id) {
                            if !local.is_deleted() {
                                local_rows.push((row_id, local.data.clone()));
                            }
                            // Already locally deleted — skip, don't fall through
                        } else {
                            remaining_row_ids.push(row_id);
                        }
                    }
                }

                // Step 2: Batch fetch remaining from version store (1 lock for N rows)
                if !remaining_row_ids.is_empty() {
                    let batch_rows = self.version_store.get_visible_versions_for_update(
                        &remaining_row_ids,
                        self.txn_id,
                        deadline,
                    )?;
                    for (row_id, row, version) in batch_rows {
                        deadline.charge(DeadlineSite::StorageDelete, 1)?;
                        rows_with_originals.push((row_id, row, version));
                    }
                }
                self.check_read()?;

                let delete_count = (local_rows.len() + rows_with_originals.len()) as i32;
                if !local_rows.is_empty() || !rows_with_originals.is_empty() {
                    let mut txn_versions = self.writes()?;
                    if !local_rows.is_empty() {
                        txn_versions.put_batch_deleted(local_rows)?;
                    }
                    if !rows_with_originals.is_empty() {
                        txn_versions.put_batch_deleted_with_originals(rows_with_originals)?;
                    }
                }
                return Ok(delete_count);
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
                let mut rows_to_delete = RowVec::with_capacity(filtered_row_ids.len());

                // Step 1: Check local versions first (single lock acquisition)
                // Use get_local_version to distinguish "no local version" from "locally deleted"
                let mut remaining_row_ids: Vec<i64> = Vec::with_capacity(filtered_row_ids.len());
                {
                    let txn_versions = self.local();
                    for ids in filtered_row_ids.chunks(CHARGE_BEAT) {
                        deadline.charge(DeadlineSite::StorageDelete, ids.len())?;
                        for &row_id in ids {
                            if let Some(local) = txn_versions.get_local_version(row_id) {
                                if !local.is_deleted() {
                                    rows_to_delete.push((row_id, local.data.clone()));
                                }
                                // Already locally deleted — skip, don't fall through
                            } else {
                                remaining_row_ids.push(row_id);
                            }
                        }
                    }
                }
                // Re-apply filter (index may be partial match)
                let kept = keep_passing(
                    rows_to_delete.as_mut_slice(),
                    0,
                    |(_, row)| row,
                    expr,
                    fallible,
                    deadline,
                    DeadlineSite::StorageDelete,
                )?;
                rows_to_delete.truncate(kept);

                // Append hot rows after the local prefix and reuse candidate cells for writers.
                let hot_start = rows_to_delete.len();
                if !remaining_row_ids.is_empty() {
                    let store = &self.version_store;
                    match deadline.is_none() {
                        true => store.read_delete_batch::<false>(
                            &mut remaining_row_ids,
                            self.reader(),
                            &mut rows_to_delete,
                            deadline,
                        )?,
                        false => store.read_delete_batch::<true>(
                            &mut remaining_row_ids,
                            self.reader(),
                            &mut rows_to_delete,
                            deadline,
                        )?,
                    }
                    let hot_rows = &mut rows_to_delete.as_mut_slice()[hot_start..];
                    let mut kept = 0;
                    for from in (0..hot_rows.len()).step_by(CHARGE_BEAT) {
                        let to = (from + CHARGE_BEAT).min(hot_rows.len());
                        deadline.charge(DeadlineSite::StorageDelete, to - from)?;
                        for i in from..to {
                            if passes(expr, fallible, &hot_rows[i].1)? {
                                remaining_row_ids[kept] = remaining_row_ids[i];
                                hot_rows.swap(kept, i);
                                kept += 1;
                            }
                        }
                    }
                    rows_to_delete.truncate(hot_start + kept);
                    remaining_row_ids.truncate(kept);
                }
                self.check_read()?;

                let delete_count = rows_to_delete.len() as i32;
                if !rows_to_delete.is_empty() {
                    #[cfg(feature = "test-failpoints")]
                    if hot_start < rows_to_delete.len() {
                        crate::test_failpoints::delete_rows_passed();
                    }
                    #[cfg(feature = "test-failpoints")]
                    for (&(row_id, _), writer) in rows_to_delete.as_slice()[hot_start..]
                        .iter()
                        .zip(remaining_row_ids.iter_mut())
                    {
                        *writer = crate::test_failpoints::delete_writer_read(row_id, *writer);
                    }
                    let mut writes = self.writes()?;
                    let payloads = rows_to_delete
                        .as_mut_slice()
                        .iter_mut()
                        .map(|(id, row)| (*id, std::mem::take(row)));
                    // Each hot row is checked against the writer read for it
                    // before it is written
                    let read = verify_version.then_some((
                        hot_start,
                        remaining_row_ids.as_slice(),
                        deadline,
                    ));
                    writes.put_batch_deleted_iter(payloads, read)?;
                }
                return Ok(delete_count);
            }
        }

        read_by(false);
        // Fall back to full scan
        let mut delete_count = 0;

        // Get all visible rows
        let row_ids = self.version_store.get_all_row_ids();
        // One count of passed versions across every row the walk reads
        let mut unpaid = 0usize;

        for row_id in row_ids {
            deadline.charge(DeadlineSite::StorageDelete, 1)?;
            // OPTIMIZATION: Check filter BEFORE cloning to avoid wasted allocations
            // For DELETE with selective WHERE, this can save 90%+ of clones

            // First, check local versions
            // Use get_local_version to distinguish "no local version" from "locally deleted"
            let local_version = {
                let txn_versions = self.local();
                txn_versions
                    .get_local_version(row_id)
                    .map(|v| (v.is_deleted(), v.data.clone()))
            };

            if let Some((is_deleted, row)) = local_version {
                if is_deleted {
                    continue; // Already locally deleted — skip
                }
                // Apply filter on local row
                if let Some(expr) = where_expr
                    && !passes(expr, fallible, &row)?
                {
                    continue;
                }
                // Mark as deleted
                self.writes()?.put(row_id, row, true)?;
                delete_count += 1;
            } else if let Some(version) = match deadline.is_none() {
                true => self
                    .version_store
                    .get_visible_version(row_id, self.reader()),
                false => self.version_store.get_visible_version_charged(
                    row_id,
                    self.reader(),
                    (deadline, &mut unpaid),
                )?,
            } {
                if version.is_deleted() {
                    continue;
                }

                // Apply filter BEFORE cloning - evaluate on reference
                if let Some(expr) = where_expr
                    && !passes(expr, fallible, &version.data)?
                {
                    continue; // Skip clone entirely!
                }

                #[cfg(feature = "test-failpoints")]
                crate::test_failpoints::delete_rows_passed();
                #[cfg(feature = "test-failpoints")]
                let version = crate::storage::mvcc::RowVersion {
                    txn_id: crate::test_failpoints::delete_writer_read(row_id, version.txn_id),
                    ..version
                };
                let mut writes = self.writes()?;
                match verify_version {
                    true => {
                        writes.put_deleted_read(row_id, version.data, version.txn_id, deadline)?
                    }
                    false => writes.put(row_id, version.data, true)?,
                }
                delete_count += 1;
            }
        }
        self.check_read()?;

        // Also check local inserts that might not be in global store
        let local_ids: Vec<i64> = {
            let txn_versions = self.local();
            txn_versions.iter_local().map(|(id, _)| id).collect()
        };
        for row_id in local_ids {
            deadline.charge(DeadlineSite::StorageDelete, 1)?;
            // Skip if already processed
            if self.version_store.quick_check_row_existence(row_id) {
                continue;
            }

            let row = {
                let txn_versions = self.local();
                txn_versions.get(row_id)
            };
            if let Some(row) = row {
                // Apply filter
                if let Some(expr) = where_expr
                    && !passes(expr, fallible, &row)?
                {
                    continue;
                }

                // Row is already owned from txn_versions.get(), no extra clone needed
                self.writes()?.put(row_id, row, true)?;
                delete_count += 1;
            }
        }

        Ok(delete_count)
    }

    fn truncate(&mut self) -> Result<i32> {
        // Fast path: drop all storage directly, bypassing per-row MVCC versioning.
        // This is O(1) instead of O(N) for delete-all.
        // Fails if other transactions have uncommitted writes on this table.
        let _admitted = TxnGate::admit_for(&self.gate)?;
        self.version_store.truncate_all()
    }

    fn truncate_after_check(&mut self, after_check: &mut dyn FnMut()) -> Result<i32> {
        let _admitted = TxnGate::admit_for(&self.gate)?;
        self.version_store.truncate_all_then(after_check)
    }

    fn scan(
        &self,
        column_indices: &[usize],
        where_expr: Option<&dyn Expression>,
        deadline: Deadline,
    ) -> Result<Box<dyn Scanner>> {
        // CompactArc clone - O(1) reference count increment instead of full Schema clone
        let schema = self.cached_schema.clone();
        self.scan_every(schema, column_indices, where_expr, deadline)
    }

    fn index_plan(&self, where_expr: &dyn Expression) -> Option<IndexPlan> {
        index_plan::decide(&self.version_store, &self.cached_schema, where_expr, false)
    }

    fn limited_index_plan(&self, where_expr: &dyn Expression) -> Option<IndexPlan> {
        index_plan::decide(&self.version_store, &self.cached_schema, where_expr, true)
    }

    fn reads_store(&self, store: &std::sync::Weak<VersionStore>) -> bool {
        std::ptr::eq(Arc::as_ptr(&self.version_store), store.as_ptr())
    }

    fn scan_access(
        &self,
        access: ScanAccess<'_>,
        column_indices: &[usize],
        _needed: Option<&[bool]>,
        where_expr: Option<&dyn Expression>,
        deadline: Deadline,
    ) -> Result<Box<dyn Scanner>> {
        let schema = self.cached_schema.clone();
        if let Some(rows) = self.access_rows(access, where_expr, deadline)? {
            let scanner = MVCCScanner::from_rows(rows, schema, column_indices.to_vec());
            return Ok(Box::new(scanner));
        }
        read_by(false);
        self.scan_every(schema, column_indices, where_expr, deadline)
    }

    fn scan_access_streamed(
        &self,
        access: ScanAccess<'_>,
        column_indices: &[usize],
        needed: Option<&[bool]>,
        where_expr: Option<&dyn Expression>,
        deadline: Deadline,
    ) -> Result<Box<dyn Scanner>> {
        // Through a statement view the rows of an index's ids are read
        // from the root taken now, as the reader asks for them; a filter
        // that can fail is asked of every row first, as `scan_access` does
        let lazy = match (access, where_expr, self.view.as_ref()) {
            (ScanAccess::Index(plan), Some(filter), Some(view))
                if !matches!(plan, IndexPlan::Key)
                    && !filter.can_fail()
                    && !self.local().has_local_changes() =>
            {
                Some((plan, filter, view))
            }
            _ => None,
        };
        let Some((plan, filter, view)) = lazy else {
            return self.scan_access(access, column_indices, needed, where_expr, deadline);
        };
        let schema = self.cached_schema.clone();
        let Some(row_ids) = self.read_indexes(plan, filter) else {
            read_by(false);
            return self.scan_every(schema, column_indices, where_expr, deadline);
        };
        crate::executor::prepared_select::ScanPath::IndexStreamed.taken();
        let Some(ids) = self.version_store.hot_ids(row_ids) else {
            return Ok(Box::new(MVCCScanner::empty(column_indices.to_vec())));
        };
        self.check_read()?;
        Ok(Box::new(HotScanner::of_ids(
            ids,
            self.reader(),
            view.clone(),
            filter,
            schema,
            column_indices,
            deadline,
        )))
    }

    fn collect_access_rows(
        &self,
        access: ScanAccess<'_>,
        where_expr: Option<&dyn Expression>,
        deadline: Deadline,
    ) -> Result<RowVec> {
        let rows = match self.access_rows(access, where_expr, deadline)? {
            Some(rows) => rows,
            None => {
                read_by(false);
                let rows = self.collect_visible_rows(where_expr, deadline)?;
                self.check_read()?;
                rows
            }
        };
        // An unfiltered read takes the hot rows at once, under the store's guards
        deadline.charge(DeadlineSite::StorageRead, rows.len())?;
        Ok(rows)
    }

    /// Answered by walking a multi-column index whose leading columns the
    /// WHERE pins with equalities and whose next column is the order column:
    /// the rows come out in key order and the walk stops at the limit
    fn top_k_walk(&self, where_expr: &dyn Expression, column_name: &str) -> Option<IndexPlan> {
        index_plan::top_k_walk(
            &self.version_store,
            &self.cached_schema,
            where_expr,
            column_name,
        )
    }

    fn scan_top_k(
        &self,
        walk: Option<&IndexPlan>,
        _walked_only: bool,
        where_expr: Option<&dyn Expression>,
        column_name: &str,
        ascending: bool,
        nulls_first: bool,
        limit: usize,
        offset: usize,
        _columns: Option<&[bool]>,
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        let needed = limit.saturating_add(offset);
        if needed == 0 {
            return Ok(Some(RowVec::new()));
        }
        // Rows this transaction wrote are not in the shared indexes yet
        if self.local().has_local_changes() {
            return Ok(None);
        }
        let (Some(walk), Some(expr)) = (walk, where_expr) else {
            return Ok(None);
        };
        let Some(plan) = self.walk_keys(walk, expr) else {
            return Ok(None);
        };
        if !eq_names(&plan.index.column_names()[plan.prefix.len()], column_name) {
            return Ok(None);
        }
        let schema = &self.cached_schema;
        let column_lower = column_name.to_lowercase();
        let Some(col_idx) = schema
            .columns
            .iter()
            .position(|c| c.name_lower == column_lower)
        else {
            return Ok(None);
        };
        let column = &schema.columns[col_idx];
        // NaN sorts by rules the key order does not follow
        if column.data_type == DataType::Float {
            return Ok(None);
        }
        // The index orders the NULL keys first: a column that may hold one
        // here is walked in two parts, the NULL keys where the query puts them
        let nulls = column.nullable && !index_plan::excludes_null(expr, schema, column_name);
        let null = Value::null_unknown();
        let keys = (
            plan.lower
                .as_ref()
                .map(|(value, inclusive)| (value, *inclusive))
                .or(nulls.then_some((&null, false))),
            plan.upper
                .as_ref()
                .map(|(value, inclusive)| (value, *inclusive)),
        );
        let null_keys = (Some((&null, true)), Some((&null, true)));
        let parts = match (nulls, nulls_first) {
            (false, _) => [Some(keys), None],
            (true, true) => [Some(null_keys), Some(keys)],
            (true, false) => [Some(keys), Some(null_keys)],
        };

        // A commit updates the indexes before its versions are visible, and
        // a key moved by it may sit anywhere in the walk: the walk stands
        // down while one changes an entry, or if one did meanwhile. A
        // snapshot, or a view that misses such a commit, may see older
        // versions than the keys the index holds
        let Some(epoch) = self.committed_index_epoch() else {
            return Ok(None);
        };
        let mut rows = RowVec::with_capacity(needed.min(1024));
        // A row whose visible order value differs from its key was changed
        // between the index and the version this transaction sees: the walk
        // order does not hold for it, and the full scan answers instead
        let mut stale = false;
        let fallible = expr.can_fail();
        let mut failed = None;
        let mut walked = true;
        let timed = !deadline.is_none();
        let mut unpaid = 0;
        for (lower, upper) in parts.into_iter().flatten() {
            if !walked || stale || failed.is_some() || rows.len() >= needed {
                break;
            }
            walked = plan.index.walk_prefix_ordered(
                &plan.prefix,
                lower,
                upper,
                ascending,
                &mut |row_id, key_value| {
                    #[cfg(feature = "test-failpoints")]
                    crate::test_failpoints::hot_top_k_visited();
                    if timed {
                        unpaid += 1;
                        if unpaid == CHARGE_BEAT {
                            unpaid = 0;
                            let charged = deadline.charge(DeadlineSite::StorageRead, CHARGE_BEAT);
                            if let Err(e) = charged {
                                failed = Some(e);
                                return false;
                            }
                        }
                    }
                    // A version comes back only when it is visible and its
                    // deletion, if any, is not: the raw deleted flag may belong
                    // to an aborted or unfinished transaction
                    if let Some(version) = self
                        .version_store
                        .get_visible_version(row_id, self.reader())
                    {
                        let row = self.normalize_row_to_schema(version.data, schema);
                        if row.get(col_idx) != Some(key_value) {
                            stale = true;
                            return false;
                        }
                        // The index may be ahead of this transaction's view of
                        // the row, so the whole WHERE is checked on the row
                        match passes(expr, fallible, &row) {
                            Ok(true) => rows.push((row_id, row)),
                            Ok(false) => {}
                            Err(e) => {
                                failed = Some(e);
                                return false;
                            }
                        }
                    }
                    rows.len() < needed
                },
            );
        }
        if let Some(e) = failed {
            return Err(e);
        }
        deadline.charge(DeadlineSite::StorageRead, unpaid)?;
        if !walked || stale || self.committed_index_epoch() != Some(epoch) {
            return Ok(None);
        }
        self.check_read()?;
        Ok(Some(rows.into_iter().skip(offset).take(limit).collect()))
    }

    fn collect_all_rows(&self, where_expr: Option<&dyn Expression>) -> Result<RowVec> {
        // Return cached row vector directly - caller iterates (i64, Row) tuples
        let rows = self.collect_visible_rows(where_expr, Deadline::NONE)?;
        self.check_read()?;
        Ok(rows)
    }

    fn collect_rows_by_ids(&self, row_ids: &[i64]) -> Result<RowVec> {
        let mut rows = RowVec::with_capacity(row_ids.len());
        for &row_id in row_ids {
            if let Some(version) = self
                .version_store
                .get_visible_version(row_id, self.reader())
                && !version.is_deleted()
            {
                rows.push((row_id, version.data.clone()));
            }
        }
        self.check_read()?;
        Ok(rows)
    }

    fn collect_rows_with_limit(
        &self,
        where_expr: Option<&dyn Expression>,
        limit: usize,
        offset: usize,
    ) -> Result<RowVec> {
        self.collect_access_rows_with_limit(ScanAccess::Seq, where_expr, limit, offset)
    }

    fn collect_access_rows_with_limit(
        &self,
        access: ScanAccess<'_>,
        where_expr: Option<&dyn Expression>,
        limit: usize,
        offset: usize,
    ) -> Result<RowVec> {
        let rows = self.collect_visible_rows_with_limit(access, where_expr, limit, offset)?;
        self.check_read()?;
        Ok(rows)
    }

    fn collect_rows_with_limit_unordered(
        &self,
        where_expr: Option<&dyn Expression>,
        limit: usize,
        offset: usize,
    ) -> Result<RowVec> {
        let none = Deadline::NONE;
        self.collect_access_rows_with_limit_unordered(
            ScanAccess::Seq,
            where_expr,
            limit,
            offset,
            none,
        )
    }

    fn collect_access_rows_with_limit_unordered(
        &self,
        access: ScanAccess<'_>,
        where_expr: Option<&dyn Expression>,
        limit: usize,
        offset: usize,
        deadline: Deadline,
    ) -> Result<RowVec> {
        let rows = self.collect_visible_rows_with_limit_unordered(
            access, where_expr, limit, offset, deadline,
        )?;
        self.check_read()?;
        Ok(rows)
    }

    fn close(&mut self) -> Result<()> {
        // The transaction's end lets its rows and their claims go
        Ok(())
    }

    fn commit(&mut self) -> Result<()> {
        MVCCTable::commit(self)
    }

    fn rollback(&mut self) {
        // The transaction's end lets its rows and their claims go: a
        // transaction left open keeps every row it wrote or held claimed
    }

    fn rollback_to_timestamp_with_pending(&self, timestamp: i64, pending: &[i64]) {
        let Ok(_admitted) = TxnGate::admit_for(&self.gate) else {
            return;
        };
        if let Some(store) = &self.txn_versions {
            store
                .write_store()
                .rollback_to_timestamp_with_pending(timestamp, pending);
        }
    }

    fn has_local_changes(&self) -> bool {
        self.local().has_local_changes()
    }

    fn index_view_epoch(&self) -> Option<u64> {
        let epoch = self.committed_index_epoch()?;
        if self.local().has_local_changes() {
            return None;
        }
        Some(epoch)
    }

    fn committed_index_epoch(&self) -> Option<u64> {
        if self.version_store.needs_snapshot_isolation(self.txn_id) {
            return None;
        }
        // Under a view only the commits that changed an entry matter: the
        // rows the indexes name are read through the view
        match self.view.as_ref() {
            Some(view) => self.version_store.index_token(view),
            None => self.version_store.publish_epoch_if_quiet(),
        }
    }

    fn candidate_view_epoch(&self) -> Option<u64> {
        let epoch = self.committed_candidate_epoch()?;
        (!self.has_local_changes()).then_some(epoch)
    }

    fn committed_candidate_epoch(&self) -> Option<u64> {
        if self.version_store.needs_snapshot_isolation(self.txn_id) {
            return None;
        }
        match self.view.as_ref() {
            Some(view) => self.version_store.candidate_token(view),
            None => self.version_store.publish_epoch_if_quiet(),
        }
    }

    fn add_removed_equal(&self, index: &dyn Index, key: &Value, out: &mut Vec<i64>) -> bool {
        let Some(view) = self.view.as_ref() else {
            return true;
        };
        let history = HistoryProbe::new(&self.version_store, view);
        let before = out.len();
        history.add_to(index, &|stored| first_equals(stored, key), &mut |row_id| {
            out.push(row_id)
        });
        if out.len() > before {
            out.sort_unstable();
            out.dedup();
        }
        !history.declined()
    }

    fn publish_epoch_if_quiet(&self) -> Option<u64> {
        self.version_store.publish_epoch_if_quiet()
    }

    #[inline]
    fn sees_newest(&self) -> bool {
        !self.version_store.needs_snapshot_isolation(self.txn_id)
            && self
                .view
                .as_ref()
                .is_none_or(|view| self.version_store.view_sees_newest(view))
    }

    fn commit_cut(&self) -> CommitCut {
        self.version_store.commit_cut()
    }

    fn walk_btree_groups(
        &self,
        column: &str,
        _max_rows: usize,
        _max_bytes: usize,
        f: &mut dyn FnMut(&Value, GroupIds<'_>) -> Result<bool>,
    ) -> Result<Option<()>> {
        let Some(epoch) = self.index_view_epoch() else {
            return Ok(None);
        };
        let Some(index) = self.get_index_on_column(column) else {
            return Ok(None);
        };
        if index.index_type() != IndexType::BTree && index.index_type() != IndexType::PrimaryKey {
            return Ok(None);
        }
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("tbl.walk_btree_groups");
        // No volume can ever move a row out of this table's index, so the walk
        // reads it directly and the callback runs under the index lock
        match index.for_each_group(f) {
            Some(Ok(())) => {}
            Some(Err(e)) => return Err(e),
            None => return Ok(None),
        }
        // A commit publishes its index update before its versions become
        // visible, so one that ran during the walk may have moved a key
        if self.index_view_epoch() != Some(epoch) {
            return Ok(None);
        }
        Ok(Some(()))
    }

    fn local_column_values(
        &self,
        column: usize,
        out: &mut Vec<(Value, i64)>,
        written: &mut crate::common::I64Set,
    ) {
        self.local().values(column, out, written);
    }

    fn get_pending_versions(&self) -> Vec<(i64, Row, bool, i64)> {
        let txn_versions = self.local();
        txn_versions
            .iter_local()
            .map(|(row_id, version)| {
                (
                    row_id,
                    version.data.clone(),
                    version.is_deleted(),
                    version.txn_id,
                )
            })
            .collect()
    }

    fn create_index(&self, name: &str, columns: &[&str], is_unique: bool) -> Result<()> {
        // Delegate to create_index_with_type with auto-selection
        self.create_index_with_type(name, columns, is_unique, None)
    }

    fn create_index_with_type(
        &self,
        name: &str,
        columns: &[&str],
        is_unique: bool,
        index_type: Option<IndexType>,
    ) -> Result<()> {
        self.create_index_beside(name, columns, is_unique, index_type, None)
    }

    fn create_index_beside(
        &self,
        name: &str,
        columns: &[&str],
        is_unique: bool,
        index_type: Option<IndexType>,
        beside: Option<&str>,
    ) -> Result<()> {
        self.create_index_judged(
            name,
            columns,
            is_unique,
            index_type,
            beside,
            &mut IndexJudge::new(&mut |_| Ok(()), false),
        )
    }

    fn create_index_judged(
        &self,
        name: &str,
        columns: &[&str],
        is_unique: bool,
        index_type: Option<IndexType>,
        beside: Option<&str>,
        judge: &mut IndexJudge<'_>,
    ) -> Result<()> {
        if columns.is_empty() {
            return Err(Error::internal("index must have at least one column"));
        }
        let _hold = self.hold_commits_for_index()?;

        let schema = self.version_store.schema();

        // Collect column info
        let mut column_names = Vec::with_capacity(columns.len());
        let mut column_ids = Vec::with_capacity(columns.len());
        let mut data_types = Vec::with_capacity(columns.len());
        let mut col_indices = Vec::with_capacity(columns.len());

        for col_name in columns {
            let (col_idx, col) = schema
                .find_column(col_name)
                .ok_or(Error::ColumnNotFound(col_name.to_string()))?;
            column_names.push(col.name.clone());
            column_ids.push(col.id as i32);
            data_types.push(col.data_type);
            col_indices.push(col_idx);
        }

        // Determine index type: use explicit type or auto-select based on column types
        let chosen_type = Self::index_type_for(&data_types, index_type);
        super::engine::check_index_name(name, chosen_type)?;

        // Check if index with same name already exists
        if self.version_store.index_exists(name) {
            return Err(Error::IndexAlreadyExists(name.to_string()));
        }

        // Check if an index already exists on the same column(s)
        // For single-column indexes, use get_index_by_column
        // For multi-column indexes, check all existing indexes
        if columns.len() == 1 {
            if let Some(existing_idx) = self
                .version_store
                .get_index_by_column(columns[0])
                .filter(|existing| Some(existing.name()) != beside)
            {
                // If the existing index is a PkIndex, silently skip -
                // the PK column is already covered
                if existing_idx.index_type() == IndexType::PrimaryKey {
                    return Ok(());
                }
                if is_unique && !existing_idx.is_unique() {
                    return Err(Error::internal(format!(
                        "cannot create unique index on column '{}': a non-unique index already exists",
                        columns[0]
                    )));
                } else if !is_unique && existing_idx.is_unique() {
                    return Err(Error::internal(format!(
                        "cannot create non-unique index on column '{}': a unique index already exists",
                        columns[0]
                    )));
                }
                // Same type of index on same column - also reject
                return Err(Error::internal(format!(
                    "an index already exists on column '{}'",
                    columns[0]
                )));
            }
        } else {
            // For multi-column indexes, check if any existing index has the exact same columns
            for existing_idx in self.version_store.get_all_indexes() {
                let existing_cols = existing_idx.column_names();
                if existing_cols.len() == columns.len() {
                    let same_cols = existing_cols
                        .iter()
                        .zip(columns.iter())
                        .all(|(a, b)| a == *b);
                    if same_cols {
                        if is_unique && !existing_idx.is_unique() {
                            return Err(Error::internal(format!(
                                "cannot create unique index on columns {:?}: a non-unique index already exists",
                                columns
                            )));
                        } else if !is_unique && existing_idx.is_unique() {
                            return Err(Error::internal(format!(
                                "cannot create non-unique index on columns {:?}: a unique index already exists",
                                columns
                            )));
                        }
                        return Err(Error::internal(format!(
                            "an index already exists on columns {:?}",
                            columns
                        )));
                    }
                }
            }
        }

        // Get row count for capacity hint
        let expected_rows = self.version_store.row_count();

        // Create the appropriate index type with capacity hint
        let index: Arc<dyn Index> = match chosen_type {
            IndexType::Hash => Arc::new(HashIndex::new(
                name.to_string(),
                self.name().to_string(),
                column_names,
                column_ids,
                data_types,
                is_unique,
                expected_rows,
            )),
            IndexType::Bitmap => Arc::new(BitmapIndex::new(
                name.to_string(),
                self.name().to_string(),
                column_names,
                column_ids,
                data_types,
                is_unique,
            )),
            IndexType::BTree => {
                // For single-column BTree, use BTreeIndex
                // For multi-column, use MultiColumnIndex
                if columns.len() == 1 {
                    Arc::new(BTreeIndex::new(
                        name.to_string(),
                        self.name().to_string(),
                        column_ids[0],
                        column_names[0].clone(),
                        data_types[0],
                        is_unique,
                    ))
                } else {
                    Arc::new(MultiColumnIndex::new(
                        name.to_string(),
                        self.name().to_string(),
                        column_names,
                        column_ids,
                        data_types,
                        is_unique,
                        expected_rows,
                    ))
                }
            }
            IndexType::MultiColumn => {
                // MultiColumn always uses MultiColumnIndex
                Arc::new(MultiColumnIndex::new(
                    name.to_string(),
                    self.name().to_string(),
                    column_names,
                    column_ids,
                    data_types,
                    is_unique,
                    expected_rows,
                ))
            }
            IndexType::PrimaryKey => {
                // PrimaryKey indexes are auto-created, users cannot CREATE INDEX with this type
                return Err(Error::internal(
                    "cannot explicitly create a primary key index; use PRIMARY KEY constraint instead".to_string(),
                ));
            }
            IndexType::Hnsw => {
                // HNSW only supports single-column vector indexes
                if columns.len() != 1 {
                    return Err(Error::internal(
                        "HNSW index must be on a single vector column".to_string(),
                    ));
                }
                if data_types[0] != DataType::Vector {
                    return Err(Error::internal(format!(
                        "HNSW index requires a VECTOR column, got {:?}",
                        data_types[0]
                    )));
                }
                // Get vector dimensions from schema column
                let (_, col) = schema
                    .find_column(columns[0])
                    .ok_or(Error::ColumnNotFound(columns[0].to_string()))?;
                let dims = col.vector_dimensions as usize;
                if dims == 0 {
                    return Err(Error::internal(
                        "HNSW index requires a VECTOR column with specified dimensions".to_string(),
                    ));
                }
                let default_m = crate::storage::index::default_m_for_dims(dims);
                let mut hnsw = HnswIndex::new(
                    name.to_string(),
                    self.name().to_string(),
                    column_names[0].clone(),
                    column_ids[0],
                    dims,
                    default_m,
                    crate::storage::index::default_ef_construction(default_m),
                    crate::storage::index::default_ef_search(default_m),
                    crate::storage::index::HnswDistanceMetric::L2,
                );
                hnsw.set_unique(is_unique);
                Arc::new(hnsw)
            }
        };

        // Populate the index with existing data using batch_slice for better performance
        // Collect all entries first, then add in a single batch operation
        let mut entries: Vec<(i64, Vec<Value>)> = Vec::new();

        for row_id in self.version_store.get_all_visible_row_ids(NEWEST_COMMITTED) {
            if let Some(version) = self
                .version_store
                .get_visible_version(row_id, NEWEST_COMMITTED)
                && !version.is_deleted()
            {
                let values: Vec<Value> = col_indices
                    .iter()
                    .map(|&idx| {
                        version
                            .data
                            .get(idx)
                            .cloned()
                            .unwrap_or(Value::Null(DataType::Null))
                    })
                    .collect();
                entries.push((row_id, values));
            }
        }

        // Add all entries in a single batch operation
        if !entries.is_empty() {
            let entry_refs: Vec<(i64, &[Value])> = entries
                .iter()
                .map(|(row_id, values)| (*row_id, values.as_slice()))
                .collect();
            index.add_batch_slice(&entry_refs)?;
        }
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::index_filled();
        judge.fill(&*index)?;
        self.check_local_unique(&*index, &col_indices)?;
        judge.judge(&entries)?;

        // Add to version store
        self.version_store.add_index(name.to_string(), index);

        Ok(())
    }

    fn create_hnsw_index(
        &self,
        name: &str,
        column: &str,
        is_unique: bool,
        m: usize,
        ef_construction: usize,
        ef_search: usize,
        metric: crate::storage::index::HnswDistanceMetric,
    ) -> Result<()> {
        self.create_hnsw_index_judged(
            name,
            column,
            is_unique,
            m,
            ef_construction,
            ef_search,
            metric,
            &mut IndexJudge::new(&mut |_| Ok(()), false),
        )
    }

    fn create_hnsw_index_judged(
        &self,
        name: &str,
        column: &str,
        is_unique: bool,
        m: usize,
        ef_construction: usize,
        ef_search: usize,
        metric: crate::storage::index::HnswDistanceMetric,
        judge: &mut IndexJudge<'_>,
    ) -> Result<()> {
        super::engine::check_index_name(name, IndexType::Hnsw)?;
        let _hold = self.hold_commits_for_index()?;
        let schema = self.version_store.schema();
        let (col_idx, col) = schema
            .find_column(column)
            .ok_or(Error::ColumnNotFound(column.to_string()))?;

        if col.data_type != DataType::Vector {
            return Err(Error::internal(format!(
                "HNSW index requires a VECTOR column, got {:?}",
                col.data_type
            )));
        }
        let dims = col.vector_dimensions as usize;
        if dims == 0 {
            return Err(Error::internal(
                "HNSW index requires a VECTOR column with specified dimensions".to_string(),
            ));
        }

        // Check for duplicate
        if self.version_store.index_exists(name) {
            return Err(Error::IndexAlreadyExists(name.to_string()));
        }
        if let Some(existing_idx) = self.version_store.get_index_by_column(column) {
            if existing_idx.index_type() == IndexType::PrimaryKey {
                return Ok(());
            }
            return Err(Error::internal(format!(
                "an index already exists on column '{}'",
                column
            )));
        }

        let mut hnsw = HnswIndex::new(
            name.to_string(),
            self.name().to_string(),
            col.name.clone(),
            col.id as i32,
            dims,
            m,
            ef_construction,
            ef_search,
            metric,
        );
        hnsw.set_unique(is_unique);
        let index: Arc<dyn Index> = Arc::new(hnsw);

        // Populate with existing data
        let mut entries: Vec<(i64, Vec<Value>)> = Vec::new();
        for row_id in self.version_store.get_all_visible_row_ids(NEWEST_COMMITTED) {
            if let Some(version) = self
                .version_store
                .get_visible_version(row_id, NEWEST_COMMITTED)
                && !version.is_deleted()
            {
                let val = version
                    .data
                    .get(col_idx)
                    .cloned()
                    .unwrap_or(Value::Null(DataType::Null));
                entries.push((row_id, vec![val]));
            }
        }
        if !entries.is_empty() {
            let entry_refs: Vec<(i64, &[Value])> = entries
                .iter()
                .map(|(row_id, values)| (*row_id, values.as_slice()))
                .collect();
            index.add_batch_slice(&entry_refs)?;
        }
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::index_filled();
        judge.fill(&*index)?;
        self.check_local_unique(&*index, &[col_idx])?;

        self.version_store.add_index(name.to_string(), index);
        Ok(())
    }

    fn check_local_rows_unique(&self, name: &str) -> Result<()> {
        let Some(index) = self.version_store.get_index(name) else {
            return Ok(());
        };
        let schema = self.version_store.schema();
        let col_indices = index
            .column_names()
            .iter()
            .map(|c| schema.find_column(c).map(|(i, _)| i))
            .collect::<Option<Vec<usize>>>()
            .ok_or_else(|| Error::internal(format!("index '{name}' names a missing column")))?;
        self.check_local_unique(&*index, &col_indices)
    }

    fn drop_index(&self, name: &str) -> Result<()> {
        // Check if index exists
        if !self.version_store.index_exists(name) {
            return Err(Error::IndexNotFound(name.to_string()));
        }

        // Remove from version store
        self.version_store.remove_index(name);
        Ok(())
    }

    fn has_index_on_column(&self, column_name: &str) -> bool {
        self.version_store
            .get_index_by_column(column_name)
            .is_some()
    }

    fn get_index_on_column(&self, column_name: &str) -> Option<std::sync::Arc<dyn Index>> {
        self.version_store.get_index_by_column(column_name)
    }

    fn equality_candidates(
        &self,
        column: &str,
        key: &Value,
        max: usize,
        out: &mut Vec<i64>,
        _scratch: &mut crate::storage::traits::ProbeScratch,
    ) -> Result<Option<crate::storage::traits::CappedEqual>> {
        use crate::storage::traits::CappedEqual;
        let Some(index) = self.version_store.get_index_by_column(column) else {
            return Ok(None);
        };
        let start = out.len();
        let found = index_equality_candidates(&*index, &self.cached_schema, column, key, max, out)?;
        let (Some(view), Some(CappedEqual::Copied)) = (self.view.as_ref(), found) else {
            return Ok(found);
        };
        // A lossless conversion of the key is equal to it as the indexes order values
        let history = HistoryProbe::new(&self.version_store, view);
        let mut removed: Vec<i64> = Vec::new();
        history.add_to(
            &*index,
            &|stored| first_equals(stored, key),
            &mut |row_id| removed.push(row_id),
        );
        if history.declined() {
            out.truncate(start);
            return Ok(None);
        }
        if removed.is_empty() {
            return Ok(found);
        }
        removed.extend_from_slice(&out[start..]);
        removed.sort_unstable();
        removed.dedup();
        out.truncate(start);
        if removed.len() > max {
            return Ok(Some(CappedEqual::OverCap));
        }
        out.extend_from_slice(&removed);
        Ok(found)
    }

    /// A key of several columns read from the multi-column index over
    /// exactly them; one column is asked key by key, through
    /// `equality_candidates`
    fn equality_candidates_in(
        &self,
        columns: &[&str],
        keys: &[Value],
        max: usize,
        out: &mut Vec<i64>,
        _scratch: &mut crate::storage::traits::ProbeScratch,
    ) -> Result<Option<crate::storage::traits::CappedEqual>> {
        use crate::storage::traits::CappedEqual;
        let [_, _, ..] = columns else {
            return Ok(None);
        };
        if !keys.len().is_multiple_of(columns.len()) {
            return Ok(None);
        }
        let Some(tuple) = self.tuple_index(columns) else {
            return Ok(None);
        };
        // The indexes name every row the view sees under a key only while
        // this epoch holds
        let Some(epoch) = self.candidate_view_epoch() else {
            return Ok(None);
        };
        let start = out.len();
        for key in keys.chunks(columns.len()) {
            if key.iter().any(Value::is_null) {
                continue;
            }
            let left = max.saturating_sub(out.len() - start);
            match self.tuple_equality_candidates(&tuple, key, left, out)? {
                Some(CappedEqual::Copied) => {}
                other => {
                    out.truncate(start);
                    return Ok(other);
                }
            }
        }
        if self.candidate_view_epoch() != Some(epoch) {
            out.truncate(start);
            return Ok(None);
        }
        out[start..].sort_unstable();
        let mut kept = start;
        for at in start..out.len() {
            if at == start || out[at] != out[kept - 1] {
                out[kept] = out[at];
                kept += 1;
            }
        }
        out.truncate(kept);
        Ok(Some(CappedEqual::Copied))
    }

    fn count_equal_candidates(
        &self,
        row_ids: &[i64],
        column: usize,
        key: &Value,
        limit: usize,
        epoch: Option<u64>,
    ) -> Result<usize> {
        if epoch.is_none() {
            return crate::storage::traits::table::count_equal_by_reading(
                self, row_ids, column, key, limit,
            );
        }
        // An id the whole-truth indexes give for the key is a row holding
        // it, so only its visibility is read
        let chunk = if limit < row_ids.len() {
            16
        } else {
            row_ids.len().max(1)
        };
        let mut count = 0;
        for ids in row_ids.chunks(chunk) {
            count += self
                .version_store
                .count_visible_versions_batch(ids, self.reader());
            if count >= limit {
                break;
            }
        }
        // The ids bind this handle's column positions only in its layout
        self.check_read()?;
        Ok(count.min(limit))
    }

    fn side_index_defs(&self) -> Vec<crate::storage::volume::side_index::SideIndexDef> {
        self.version_store.side_index_defs()
    }

    fn for_each_side_index_def(
        &self,
        each: &mut dyn FnMut(crate::storage::volume::side_index::SideIndexDef),
    ) {
        self.version_store.for_each_side_index_def(each)
    }

    fn side_index_defs_into(
        &self,
        out: &mut Vec<crate::storage::volume::side_index::SideIndexDef>,
    ) {
        self.version_store.side_index_defs_into(out)
    }

    fn mark_sealed_original(&mut self, row_id: i64, old_row: Row) -> Result<()> {
        let _admitted = TxnGate::admit_for(&self.gate)?;
        self.writes()?.mark_sealed_original(row_id, old_row)
    }

    fn get_index(&self, name: &str) -> Option<std::sync::Arc<dyn Index>> {
        self.version_store.get_index(name)
    }

    fn unseen_row_conflict(&self, row_id: i64) -> Error {
        (self.txn_versions.as_ref())
            .and_then(|store| store.read().open_holder(row_id, None))
            .unwrap_or_else(|| {
                crate::storage::traits::table::row_changed_unseen(
                    &self.version_store.name_now(),
                    row_id,
                )
            })
    }

    fn for_each_unique_non_pk_index(
        &self,
        f: &mut dyn FnMut(&dyn Index) -> Result<()>,
    ) -> Result<()> {
        let key = self.cached_schema.pk_column_index();
        let unique: smallvec::SmallVec<[Arc<dyn Index>; 4]> = (self.version_store.indexes_read())
            .values()
            .filter(|entry| unique_beside_key(&*entry.index, key))
            .map(|entry| Arc::clone(&entry.index))
            .collect();
        for idx in unique {
            f(&*idx)?;
        }
        Ok(())
    }

    fn has_unique_non_pk_indexes(&self) -> bool {
        let key = self.cached_schema.pk_column_index();
        (self.version_store.indexes_read())
            .values()
            .any(|entry| unique_beside_key(&*entry.index, key))
    }

    fn unique_generation(&self) -> Option<u64> {
        Some(self.version_store.unique_generation())
    }

    fn acquire_upsert_lock(&self) -> Option<Box<dyn std::any::Any>> {
        Some(Box::new(self.version_store.acquire_upsert_lock()))
    }

    fn create_btree_index(
        &self,
        column_name: &str,
        is_unique: bool,
        custom_name: Option<&str>,
    ) -> Result<()> {
        let mut accept = |_: &[(i64, Vec<Value>)]| Ok(());
        let judge = &mut IndexJudge::new(&mut accept, false);
        self.create_btree_index_judged(column_name, is_unique, custom_name, judge)
    }

    fn create_btree_index_judged(
        &self,
        column_name: &str,
        is_unique: bool,
        custom_name: Option<&str>,
        judge: &mut IndexJudge<'_>,
    ) -> Result<()> {
        let _hold = self.hold_commits_for_index()?;
        // Find the column
        let schema = self.version_store.schema();
        let (col_idx, col) = schema
            .find_column(column_name)
            .ok_or_else(|| Error::ColumnNotFound(column_name.to_string()))?;

        // Generate index name
        let index_name = custom_name
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("idx_{}_{}_btree", self.name(), column_name));
        super::engine::check_index_name(&index_name, IndexType::BTree)?;

        // Check if index with same name already exists
        if self.version_store.index_exists(&index_name) {
            return Err(Error::internal(format!(
                "index already exists: {}",
                index_name
            )));
        }

        // Check if an index already exists on this column
        if let Some(existing_index) = self.version_store.get_index_by_column(column_name) {
            let existing_is_unique = existing_index.is_unique();
            if existing_is_unique && !is_unique {
                return Err(Error::internal(format!(
                    "cannot create non-unique index on column '{}': a unique index already exists",
                    column_name
                )));
            } else if !existing_is_unique && is_unique {
                return Err(Error::internal(format!(
                    "cannot create unique index on column '{}': a non-unique index already exists",
                    column_name
                )));
            } else {
                return Err(Error::internal(format!(
                    "an index already exists on column '{}'",
                    column_name
                )));
            }
        }

        let index = BTreeIndex::new(
            index_name.clone(),
            self.name().to_string(),
            col.id as i32,
            column_name.to_string(),
            col.data_type,
            is_unique,
        );

        // Populate the index with existing data using batch_slice
        let mut entries: Vec<(i64, Vec<Value>)> = Vec::new();

        // Scan all visible rows
        for row_id in self.version_store.get_all_visible_row_ids(NEWEST_COMMITTED) {
            if let Some(version) = self
                .version_store
                .get_visible_version(row_id, NEWEST_COMMITTED)
                && !version.is_deleted()
                && let Some(value) = version.data.get(col_idx)
            {
                entries.push((row_id, vec![value.clone()]));
            }
        }

        // Add all entries in a single batch operation
        if !entries.is_empty() {
            let entry_refs: Vec<(i64, &[Value])> = entries
                .iter()
                .map(|(row_id, values)| (*row_id, values.as_slice()))
                .collect();
            index.add_batch_slice(&entry_refs)?;
        }
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::index_filled();
        self.check_local_unique(&index, &[col_idx])?;
        judge.judge(&entries)?;

        // Add to version store
        self.version_store.add_index(index_name, Arc::new(index));

        Ok(())
    }

    fn get_multi_column_index(
        &self,
        predicate_columns: &[&str],
    ) -> Option<(std::sync::Arc<dyn Index>, usize)> {
        self.version_store.get_multi_column_index(predicate_columns)
    }

    fn get_index_min_value(&self, column_name: &str) -> Option<Value> {
        // Try to find an index on this column and get its minimum value
        if let Some(index) = self.version_store.get_index_by_column(column_name) {
            return index.get_min_value();
        }
        None
    }

    fn get_index_max_value(&self, column_name: &str) -> Option<Value> {
        // Try to find an index on this column and get its maximum value
        if let Some(index) = self.version_store.get_index_by_column(column_name) {
            return index.get_max_value();
        }
        None
    }

    fn row_count(&self, deadline: Deadline) -> Result<usize> {
        // Try O(1) fast path first
        if let Some(count) = MVCCTable::fast_row_count(self) {
            return Ok(count);
        }
        // Fall back to optimized single-pass counting
        MVCCTable::row_count(self, deadline)
    }

    fn row_count_hint(&self) -> usize {
        // O(1) - just return the committed row count without any lock checks
        self.version_store.committed_row_count()
    }

    fn fast_row_count(&self) -> Result<Option<usize>> {
        Ok(MVCCTable::fast_row_count(self))
    }

    fn collect_rows_ordered_by_index(
        &self,
        column_name: &str,
        ascending: bool,
        nulls_first: bool,
        limit: usize,
        offset: usize,
        _needed: Option<&[bool]>,
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        // If transaction has local changes (inserts/updates/deletes), fall back to
        // the regular path which correctly merges local changes via collect_visible_rows.
        // This optimization only reads from the global version store and indexes.
        {
            let txn_versions = self.local();
            if txn_versions.has_local_changes() {
                return Ok(None);
            }
        }
        // The walks below check the limit after taking a row
        if limit == 0 {
            return Ok(Some(RowVec::new()));
        }

        // OPTIMIZATION: Handle PRIMARY KEY column specially
        // For INTEGER PRIMARY KEY, the row_id IS the value, so we can iterate
        // directly in order without any sorting using skip/take semantics.
        if let Some(pk_idx) = self.cached_schema.pk_column_index() {
            let pk_col = &self.cached_schema.columns[pk_idx];
            if pk_col.name_lower == column_name.to_lowercase() {
                let store = &self.version_store;
                let rows = match deadline.is_none() {
                    true => store.collect_rows_pk_ordered(self.reader(), ascending, limit, offset),
                    false => {
                        let bounds = (limit, offset);
                        let reader = self.reader();
                        let rows = store
                            .collect_rows_pk_ordered_charged(reader, ascending, bounds, deadline)?;
                        // A read whose last charge read no clock is checked once more
                        deadline.check()?;
                        rows
                    }
                };
                self.check_read()?;
                return Ok(rows);
            }
        }

        // The index order holds for the rows only while the index holds what
        // this statement sees
        let Some(epoch) = self.index_view_epoch() else {
            return Ok(None);
        };

        // Check if column has an index
        let Some(index) = self.version_store.get_index_by_column(column_name) else {
            return Ok(None);
        };

        // Try using the efficient ordered iteration method (available in B-tree indexes)
        // We request more row IDs than needed to account for invisible rows
        // Request extra to handle filtered rows. Saturating: an unbounded
        // LIMIT arrives as usize::MAX and would overflow (a debug panic,
        // a silent wrap in release)
        let batch_size = limit
            .saturating_add(offset)
            .saturating_mul(2)
            .saturating_add(100);

        if let Some(ordered_row_ids) =
            index.get_row_ids_ordered(ascending, nulls_first, batch_size, 0)
        {
            // Fast path: B-tree index supports ordered iteration
            let mut rows = RowVec::with_capacity(limit.min(100));
            let mut skipped = 0;

            for row_id in ordered_row_ids {
                deadline.charge(DeadlineSite::StorageRead, 1)?;
                // Check visibility and get row
                if let Some(version) = self
                    .version_store
                    .get_visible_version(row_id, self.reader())
                {
                    if version.is_deleted() {
                        continue;
                    }

                    // Handle offset
                    if skipped < offset {
                        skipped += 1;
                        continue;
                    }

                    rows.push((row_id, version.data.clone()));

                    // Check if we've reached the limit
                    if rows.len() >= limit {
                        break;
                    }
                }
            }

            // If we got all needed rows, return them
            // If not, we may need to fetch more (rare case with many invisible rows)
            if !rows.is_empty() {
                if self.index_view_epoch() != Some(epoch) {
                    return Ok(None);
                }
                self.check_read()?;
                return Ok(Some(rows));
            }
        }

        // Copying and sorting every distinct value costs more than the scan
        // the caller falls back to once they pass a sixth of the rows
        if let Some(distinct) = index.distinct_keys_hint()
            && distinct.saturating_mul(6) > self.version_store.committed_row_count()
        {
            return Ok(None);
        }

        // Fallback path: Get all values and sort (for non-B-tree indexes)
        let Some(all_values) = index.get_all_values(deadline)? else {
            return Ok(None);
        };
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::ordered_values_sorted(all_values.len());

        // No value leaves ORDER BY + LIMIT to the regular query execution path
        if all_values.is_empty() {
            return Ok(None);
        }

        // Sort values in the total order of Value, which the column's values,
        // all of one type, share with SQL; NULL goes where the query puts it
        let mut sorted_values = all_values;
        sorted_values.sort_by(|a, b| match (a.is_null(), b.is_null()) {
            (true, true) => std::cmp::Ordering::Equal,
            (true, false) if nulls_first => std::cmp::Ordering::Less,
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) if nulls_first => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            (false, false) if ascending => a.cmp(b),
            (false, false) => b.cmp(a),
        });

        // Collect rows by iterating through sorted values
        let mut rows = RowVec::with_capacity(limit.min(100));
        let mut skipped = 0;
        let mut row_ids = Vec::new();

        for value in sorted_values {
            // Get all row IDs for this value - reuse buffer to avoid allocation per iteration
            row_ids.clear();
            index.get_row_ids_equal_into(&[value], &mut row_ids);

            for row_id in &row_ids {
                deadline.charge(DeadlineSite::StorageRead, 1)?;
                let row_id = *row_id;
                // Check visibility and get row
                if let Some(version) = self
                    .version_store
                    .get_visible_version(row_id, self.reader())
                {
                    if version.is_deleted() {
                        continue;
                    }

                    // Handle offset
                    if skipped < offset {
                        skipped += 1;
                        continue;
                    }

                    rows.push((row_id, version.data.clone()));

                    // Check if we've reached the limit
                    if rows.len() >= limit {
                        break;
                    }
                }
            }
            if rows.len() >= limit {
                break;
            }
        }

        if self.index_view_epoch() != Some(epoch) {
            return Ok(None);
        }
        self.check_read()?;
        Ok(Some(rows))
    }

    fn collect_rows_ordered_by_index_keys(
        &self,
        keys: &[(&str, bool)],
        ascending: bool,
        (limit, offset): (usize, usize),
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        let needed = limit.saturating_add(offset);
        if needed == 0 {
            return Ok(Some(RowVec::new()));
        }
        // Each row walked costs about twice a row sorted: past a quarter of
        // the rows the sort answers sooner
        if needed.saturating_mul(4) > self.version_store.committed_row_count() {
            return Ok(None);
        }
        // The index order holds for the rows only while the index holds what
        // this statement sees
        let Some(epoch) = self.index_view_epoch() else {
            return Ok(None);
        };
        let schema = &self.cached_schema;
        let mut columns: SmallVec<[usize; 4]> = SmallVec::with_capacity(keys.len());
        let mut names: SmallVec<[&str; 4]> = SmallVec::with_capacity(keys.len());
        for &(name, _) in keys {
            let Some(at) = schema.columns.iter().position(|c| eq_names(&c.name, name)) else {
                return Ok(None);
            };
            // NaN sorts by rules the key order does not follow
            if schema.columns[at].data_type == DataType::Float {
                return Ok(None);
            }
            columns.push(at);
            names.push(name);
        }
        let Some(index) = index_plan::keys_order_index(&self.version_store, &names) else {
            return Ok(None);
        };
        let nulls_first: SmallVec<[bool; 4]> = keys.iter().map(|&(_, first)| first).collect();
        let mut rows = RowVec::with_capacity(needed.min(1024));
        // A row whose visible values differ from its key was changed between
        // the index and the version this statement sees: the full sort answers
        let mut stale = false;
        // A cancel is seen every hundred rows, and raised once the walk has
        // let the index go
        let (mut visits, mut cancel) = (0usize, false);
        // Rows tied across the index's further columns are gathered before
        // the first is read: past a quarter of the rows, the sort too
        let tied_most = self.version_store.committed_row_count() / 4;
        let walked =
            index.walk_keys_ordered(ascending, &nulls_first, tied_most, &mut |row_id, key| {
                #[cfg(feature = "test-failpoints")]
                crate::test_failpoints::hot_top_k_visited();
                visits += 1;
                if visits % 100 == 0 && deadline.charge(DeadlineSite::IndexWalk, 100).is_err() {
                    cancel = true;
                    return false;
                }
                if let Some(version) = self
                    .version_store
                    .get_visible_version(row_id, self.reader())
                    .filter(|version| !version.is_deleted())
                {
                    let row = self.normalize_row_to_schema(version.data, schema);
                    if columns
                        .iter()
                        .zip(key)
                        .any(|(&at, key)| row.get(at) != Some(key))
                    {
                        stale = true;
                        return false;
                    }
                    rows.push((row_id, row));
                }
                rows.len() < needed
            });
        if cancel {
            return Err(Error::QueryCancelled);
        }
        if !walked || stale || self.index_view_epoch() != Some(epoch) {
            return Ok(None);
        }
        self.check_read()?;
        Ok(Some(rows.into_iter().skip(offset).take(limit).collect()))
    }

    fn collect_rows_pk_keyset(
        &self,
        start_after: Option<i64>,
        start_from: Option<i64>,
        ascending: bool,
        limit: usize,
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        // Only works if table has a single-column INTEGER PRIMARY KEY
        if self.cached_schema.pk_column_index().is_none() {
            return Ok(None);
        }

        // If transaction has local changes, fall back to regular path
        {
            let txn_versions = self.local();
            if txn_versions.has_local_changes() {
                return Ok(None);
            }
        }

        // Use the efficient keyset iteration from version store
        // Returns RowVec with (row_id, Row) tuples
        let rows = self.version_store.collect_rows_keyset(
            self.reader(),
            start_after,
            start_from,
            ascending,
            limit,
            deadline,
        )?;
        // Rows of another layout: the regular path reports the change
        if self.check_read().is_err() {
            return Ok(None);
        }
        Ok(Some(rows))
    }

    fn collect_rows_grouped_by_partition(
        &self,
        column_name: &str,
        _needed: Option<&[bool]>,
        deadline: Deadline,
    ) -> Result<Option<Vec<(Value, RowVec)>>> {
        // The index keys group the rows only while it holds what this
        // statement sees
        let Some(epoch) = self.index_view_epoch() else {
            return Ok(None);
        };

        // Check if column has an index
        let Some(index) = self.version_store.get_index_by_column(column_name) else {
            return Ok(None);
        };

        // Get all unique values from the index (partition keys)
        let Some(all_values) = index.get_all_values(deadline)? else {
            return Ok(None);
        };
        if all_values.is_empty() {
            return Ok(Some(Vec::new()));
        }

        // Collect rows grouped by partition value
        let mut result: Vec<(Value, RowVec)> = Vec::with_capacity(all_values.len());
        let mut row_ids = Vec::new();

        for partition_value in all_values {
            // Get all row IDs for this partition value - reuse buffer to avoid allocation per iteration
            row_ids.clear();
            index.get_row_ids_equal_into(std::slice::from_ref(&partition_value), &mut row_ids);

            // Collect visible rows for this partition
            let mut partition_rows = RowVec::with_capacity(row_ids.len());
            for &row_id in &row_ids {
                deadline.charge(DeadlineSite::StorageRead, 1)?;
                if let Some(version) = self
                    .version_store
                    .get_visible_version(row_id, self.reader())
                    && !version.is_deleted()
                {
                    partition_rows.push((row_id, version.data.clone()));
                }
            }

            if !partition_rows.is_empty() {
                result.push((partition_value, partition_rows));
            }
        }

        if self.index_view_epoch() != Some(epoch) {
            return Ok(None);
        }
        self.check_read()?;
        Ok(Some(result))
    }

    fn get_partition_values(
        &self,
        column_name: &str,
        deadline: Deadline,
    ) -> Result<Option<Vec<Value>>> {
        // The index keys are the values only while it holds what this
        // statement sees; a commit that moved it during the read reads again
        loop {
            let Some(epoch) = self.index_view_epoch() else {
                return Ok(None);
            };
            let Some(index) = self.version_store.get_index_by_column(column_name) else {
                return Ok(None);
            };
            let values = index.get_all_values(deadline)?;
            if self.index_view_epoch() == Some(epoch) {
                return Ok(values);
            }
        }
    }

    fn get_partition_count(&self, column_name: &str, _deadline: Deadline) -> Result<Option<usize>> {
        // The index keys are the values only while it holds what this
        // statement sees
        let Some(epoch) = self.index_view_epoch() else {
            return Ok(None);
        };

        // Get index for the column
        let Some(index) = self.version_store.get_index_by_column(column_name) else {
            return Ok(None);
        };
        // Return count of distinct non-null values without cloning
        let count = index.get_distinct_count_excluding_null();
        Ok(count.filter(|_| self.index_view_epoch() == Some(epoch)))
    }

    fn get_rows_for_partition_value(
        &self,
        column_name: &str,
        partition_value: &Value,
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        // The index names the partition's rows only while it holds what this
        // statement sees
        let Some(epoch) = self.index_view_epoch() else {
            return Ok(None);
        };

        // Get index for the column
        let index = match self.version_store.get_index_by_column(column_name) {
            Some(idx) => idx,
            None => return Ok(None),
        };

        // Get row IDs for this partition value
        let row_ids = index.get_row_ids_equal(std::slice::from_ref(partition_value));

        // Collect visible rows for this partition
        let mut rows = RowVec::with_capacity(row_ids.len());
        if deadline.is_none() {
            self.visible_rows_of(&row_ids, &mut rows);
        } else {
            self.visible_rows_timed(&row_ids, &mut rows, deadline)?;
        }

        if self.index_view_epoch() != Some(epoch) {
            return Ok(None);
        }
        self.check_read()?;
        Ok(Some(rows))
    }

    fn rename_column(&mut self, old_name: &str, new_name: &str) -> Result<()> {
        crate::core::check_column_name(new_name)?;
        // The version store's schema is the truth; the cached copy follows
        // it whole, since another statement may have changed it meanwhile
        {
            let mut schema_guard = self.version_store.schema_mut();
            CompactArc::make_mut(&mut *schema_guard).rename_column(old_name, new_name)?;
        }
        self.take_schema();
        Ok(())
    }

    fn select(
        &self,
        columns: &[&str],
        expr: Option<&dyn Expression>,
    ) -> Result<Box<dyn QueryResult>> {
        // Convert column names to indices
        let column_indices: Vec<usize> = columns
            .iter()
            .filter_map(|name| self.cached_schema.find_column(name).map(|(idx, _)| idx))
            .collect();

        // Scan and collect results
        let plan = expr.and_then(|expr| self.index_plan(expr));
        let access = plan.as_ref().map_or(ScanAccess::Seq, ScanAccess::Index);
        let mut scanner = self.scan_access(access, &column_indices, None, expr, Deadline::NONE)?;
        let mut rows = Vec::new();

        while scanner.next() {
            rows.push(scanner.take_row());
        }

        scanner.close()?;

        // Create result
        let result_columns: Vec<String> = columns.iter().map(|s| s.to_string()).collect();
        let result = MemoryResult::with_rows(result_columns, rows);

        Ok(Box::new(result))
    }

    fn rows_at(
        &self,
        point: &ReadPoint,
        authority: Option<&mut KeySet<i64>>,
        deadline: Deadline,
    ) -> Result<RowVec> {
        let mut rows = self.version_store.rows_at(point, authority, deadline)?;
        self.check_read()?;
        // The handle's schema: a column change since raised the mark the read
        // checked, so every row read predates it
        for (_, row) in rows.iter_mut() {
            *row = normalize_row_to_schema(std::mem::take(row), &self.cached_schema);
        }
        Ok(rows)
    }

    fn check_history(&self, point: &ReadPoint) -> Result<()> {
        self.version_store.check_history(point)
    }

    fn set_zone_maps(&self, zone_maps: crate::storage::mvcc::zonemap::TableZoneMap) {
        self.version_store.set_zone_maps(zone_maps, self.layout);
    }

    fn get_zone_maps(&self) -> Option<std::sync::Arc<crate::storage::mvcc::zonemap::TableZoneMap>> {
        self.version_store.get_zone_maps()
    }

    fn sum_column(
        &self,
        col_idx: usize,
        deadline: Deadline,
    ) -> Result<Option<crate::core::SumAccumulator>> {
        // Only use deferred aggregation if no uncommitted local changes
        // (local changes are in txn_versions, not the main version_store)
        let txn_versions = self.local();
        if txn_versions.has_local_changes() {
            return Ok(None);
        }
        drop(txn_versions);

        let sum = self
            .version_store
            .sum_column(self.reader(), col_idx, deadline)?;
        self.check_read()?;
        Ok(Some(sum))
    }

    fn min_column(&self, col_idx: usize, deadline: Deadline) -> Result<Option<Option<Value>>> {
        // Only use deferred aggregation if no uncommitted local changes
        let txn_versions = self.local();
        if txn_versions.has_local_changes() {
            return Ok(None);
        }
        drop(txn_versions);

        let min = self
            .version_store
            .min_column(self.reader(), col_idx, deadline)?;
        self.check_read()?;
        Ok(Some(min))
    }

    fn max_column(&self, col_idx: usize, deadline: Deadline) -> Result<Option<Option<Value>>> {
        // Only use deferred aggregation if no uncommitted local changes
        let txn_versions = self.local();
        if txn_versions.has_local_changes() {
            return Ok(None);
        }
        drop(txn_versions);

        let max = self
            .version_store
            .max_column(self.reader(), col_idx, deadline)?;
        self.check_read()?;
        Ok(Some(max))
    }

    fn compute_grouped_aggregates(
        &self,
        keys: &[crate::storage::mvcc::version_store::GroupBy],
        aggregates: &[crate::storage::mvcc::version_store::AggregateCall],
        filter: Option<&dyn Expression>,
        deadline: Deadline,
    ) -> Result<Option<crate::functions::aggregate::GroupedAggregates>> {
        // The rows a WHERE passes are the scan's to read
        if filter.is_some() {
            return Ok(None);
        }
        // Only use storage-level aggregation if no uncommitted local changes
        let txn_versions = self.local();
        if txn_versions.has_local_changes() {
            return Ok(None);
        }
        drop(txn_versions);

        let groups = self.version_store.compute_grouped_aggregates(
            self.reader(),
            keys,
            aggregates,
            deadline,
        )?;
        self.check_read()?;
        // A pass whose last charge read no clock is checked once more
        deadline.check()?;
        Ok(groups)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::SchemaBuilder;

    fn test_schema() -> Schema {
        SchemaBuilder::new("test_table")
            .column("id", DataType::Integer, false, true)
            .column("name", DataType::Text, true, false)
            .build()
    }

    fn simple_schema() -> Schema {
        SchemaBuilder::new("test_table")
            .column("id", DataType::Integer, false, true)
            .build()
    }

    #[test]
    fn test_mvcc_table_creation() {
        let schema = test_schema();

        let version_store = Arc::new(VersionStore::new("test_table".to_string(), schema));
        let txn_id = 1;

        let txn_versions = TransactionVersionStore::new(Arc::clone(&version_store), txn_id);

        let table = MVCCTable::new(txn_id, version_store, txn_versions);

        assert_eq!(table.name(), "test_table");
        assert_eq!(table.schema().columns.len(), 2);
    }

    #[test]
    fn an_added_column_whose_default_no_table_stores_is_refused() {
        let version_store = Arc::new(VersionStore::new("test_table".to_string(), test_schema()));
        let txn_versions = TransactionVersionStore::new(Arc::clone(&version_store), 1);
        let mut table = MVCCTable::new(1, version_store, txn_versions);
        let far = crate::core::parse_timestamp("1453-05-29 10:00:00.1234567").unwrap();
        let added = table.create_column_with_default_value(
            "far",
            DataType::Timestamp,
            true,
            Some("'1453-05-29 10:00:00.1234567'".to_string()),
            Some(Value::Timestamp(far)),
        );
        assert!(
            added.is_err_and(|e| e.to_string().contains("below a microsecond")),
            "the default was accepted"
        );
        assert_eq!(table.schema().columns.len(), 2, "the column was added");
    }

    #[test]
    fn test_mvcc_table_insert_and_scan() {
        let schema = test_schema();

        let version_store = Arc::new(VersionStore::new("test_table".to_string(), schema));
        let txn_id = 1;

        let txn_versions = TransactionVersionStore::new(Arc::clone(&version_store), txn_id);

        let mut table = MVCCTable::new(txn_id, version_store, txn_versions);

        // Insert a row
        let row = Row::from_values(vec![Value::Integer(1), Value::text("Alice")]);
        table.insert(row).unwrap();

        // Scan to verify
        let mut scanner = table.scan(&[0, 1], None, Deadline::NONE).unwrap();

        assert!(scanner.next());
        let row = scanner.row();
        assert_eq!(row.get(0), Some(&Value::Integer(1)));
        assert_eq!(row.get(1), Some(&Value::text("Alice")));

        assert!(!scanner.next());
        scanner.close().unwrap();
    }

    /// A NULL handed to the table without its column's type is stored as
    /// the column's NULL
    #[test]
    fn a_null_is_stored_as_its_column_s() {
        let version_store = Arc::new(VersionStore::new("test_table".to_string(), test_schema()));
        let txn_versions = TransactionVersionStore::new(Arc::clone(&version_store), 1);
        let mut table = MVCCTable::new(1, version_store, txn_versions);
        for (id, name) in [
            (1, Value::null_unknown()),
            (2, Value::null(DataType::Integer)),
        ] {
            table
                .insert(Row::from_values(vec![Value::Integer(id), name]))
                .unwrap();
        }
        let mut scanner = table.scan(&[0, 1], None, Deadline::NONE).unwrap();
        let mut seen = 0;
        while scanner.next() {
            let cell = scanner.row().get(1).cloned();
            assert!(
                matches!(cell, Some(Value::Null(DataType::Text))),
                "{cell:?}"
            );
            seen += 1;
        }
        scanner.close().unwrap();
        assert_eq!(seen, 2);
    }

    /// A table of `rows` committed rows with an index on `k`, read by a
    /// later transaction of the same registry
    fn indexed_table(rows: i64) -> (Arc<VersionStore>, MVCCTable) {
        let (registry, version_store) = indexed_store(rows);
        let (reader_txn, _) = registry.begin_transaction();
        let reader = MVCCTable::new(
            reader_txn,
            Arc::clone(&version_store),
            TransactionVersionStore::new(Arc::clone(&version_store), reader_txn),
        );
        (version_store, reader)
    }

    /// `rows` committed rows `(i, i * 10)` of a table indexed on `k`
    fn indexed_store(
        rows: i64,
    ) -> (
        Arc<crate::storage::mvcc::registry::TransactionRegistry>,
        Arc<VersionStore>,
    ) {
        let schema = SchemaBuilder::new("t")
            .column("id", DataType::Integer, false, true)
            .column("k", DataType::Integer, true, false)
            .build();
        let registry = Arc::new(crate::storage::mvcc::registry::TransactionRegistry::new());
        let version_store = Arc::new(VersionStore::with_visibility_checker(
            "t".to_string(),
            schema,
            Arc::clone(&registry)
                as Arc<dyn crate::storage::mvcc::version_store::VisibilityChecker>,
        ));
        let (writer_txn, _) = registry.begin_transaction();
        let mut writer = MVCCTable::new(
            writer_txn,
            Arc::clone(&version_store),
            TransactionVersionStore::new(Arc::clone(&version_store), writer_txn),
        );
        writer.create_index("idx_k", &["k"], false).unwrap();
        for i in 1..=rows {
            writer
                .insert(Row::from_values(vec![
                    Value::Integer(i),
                    Value::Integer(i * 10),
                ]))
                .unwrap();
        }
        writer.commit_published().unwrap();
        registry.commit_transaction(writer_txn);
        (registry, version_store)
    }

    fn equals(table: &MVCCTable, k: i64) -> crate::storage::expression::ComparisonExpr {
        let mut expr = crate::storage::expression::ComparisonExpr::new(
            "k",
            crate::core::Operator::Eq,
            Value::Integer(k),
        );
        expr.prepare_for_schema(table.schema());
        expr
    }

    /// `table`'s scan of `expr` by the access the rule decides for it
    fn decided_scan(table: &MVCCTable, expr: &dyn Expression) -> Box<dyn Scanner> {
        let plan = table.index_plan(expr);
        let access = plan.as_ref().map_or(ScanAccess::Seq, ScanAccess::Index);
        table
            .scan_access(access, &[0, 1], None, Some(expr), Deadline::NONE)
            .unwrap()
    }

    #[test]
    fn an_absent_key_is_answered_by_the_index_without_a_scan() {
        let (_store, table) = indexed_table(100);
        let mut scanner = decided_scan(&table, &equals(&table, 555));
        assert!(!scanner.next());
        assert_eq!(
            table.full_scans(),
            0,
            "an empty probe must not fall through to a scan"
        );
        let mut scanner = decided_scan(&table, &equals(&table, 70));
        assert!(scanner.next());
        assert_eq!(scanner.row().get(0), Some(&Value::Integer(7)));
        assert!(!scanner.next());
        assert_eq!(table.full_scans(), 0);
    }

    #[test]
    fn a_transaction_with_local_writes_finds_its_row_for_a_key_the_index_lacks() {
        let (_store, mut table) = indexed_table(100);
        table
            .insert(Row::from_values(vec![
                Value::Integer(1000),
                Value::Integer(555),
            ]))
            .unwrap();
        let mut scanner = decided_scan(&table, &equals(&table, 555));
        assert!(scanner.next());
        assert_eq!(scanner.row().get(0), Some(&Value::Integer(1000)));
        assert!(!scanner.next());
        assert_eq!(
            table.full_scans(),
            0,
            "the empty probe and the local rows answer without a scan"
        );
    }

    /// The rows of `table` holding 1 in the column `x` added after the
    /// transaction wrote 64 rows, read by key once before when `read_first`
    fn rows_with_an_added_default(read_first: bool) -> usize {
        let (_store, mut table) = indexed_table(0);
        for i in 1..=64 {
            table
                .insert(Row::from_values(vec![
                    Value::Integer(i),
                    Value::Integer(i * 10),
                ]))
                .unwrap();
        }
        if read_first {
            assert!(decided_scan(&table, &equals(&table, 10)).next());
        }
        table
            .create_column_with_default_value(
                "x",
                DataType::Integer,
                true,
                Some("1".to_string()),
                Some(Value::Integer(1)),
            )
            .unwrap();
        table.create_index("idx_x", &["x"], false).unwrap();
        let mut expr = crate::storage::expression::ComparisonExpr::new(
            "x",
            crate::core::Operator::Eq,
            Value::Integer(1),
        );
        expr.prepare_for_schema(table.schema());
        let mut scanner = decided_scan(&table, &expr);
        let mut found = 0;
        while scanner.next() {
            found += 1;
        }
        found
    }

    #[test]
    fn a_read_by_key_finds_rows_written_before_a_column_was_added() {
        assert_eq!(rows_with_an_added_default(false), 64);
        assert_eq!(rows_with_an_added_default(true), 64, "keys read before");
    }

    #[test]
    fn a_key_read_through_a_view_reads_its_keys_where_an_index_read_declines() {
        use crate::core::{IsolationLevel, Operator};
        use crate::storage::expression::{ComparisonExpr, InListExpr};
        let (registry, store) = indexed_store(100);
        let (txn, _) = registry.begin_transaction_at(IsolationLevel::SnapshotIsolation);
        let table = MVCCTable::new(
            txn,
            Arc::clone(&store),
            TransactionVersionStore::new(Arc::clone(&store), txn),
        )
        .with_view(Some(registry.capture_view()));
        let ids = |scanner: &mut Box<dyn Scanner>| {
            let mut ids = Vec::new();
            while scanner.next() {
                ids.push(scanner.current_row_id());
            }
            ids
        };
        assert_eq!(ids(&mut decided_scan(&table, &equals(&table, 70))), vec![7]);
        assert_eq!(
            table.full_scans(),
            1,
            "an index read under the snapshot scans"
        );
        let mut key = ComparisonExpr::new("id", Operator::Eq, Value::Integer(7));
        key.prepare_for_schema(table.schema());
        assert_eq!(ids(&mut decided_scan(&table, &key)), vec![7]);
        let mut keys = InListExpr::new("id", vec![Value::Integer(3), Value::Integer(7)]);
        keys.prepare_for_schema(table.schema());
        let mut read = ids(&mut decided_scan(&table, &keys));
        read.sort_unstable();
        assert_eq!(read, vec![3, 7]);
        assert_eq!(table.full_scans(), 1, "a key read scanned");
    }

    #[test]
    fn a_limited_key_read_in_a_transaction_with_local_writes_reads_its_keys() {
        use crate::core::Operator;
        use crate::storage::expression::{ComparisonExpr, InListExpr};
        let (_store, mut table) = indexed_table(100);
        table
            .insert(Row::from_values(vec![
                Value::Integer(1000),
                Value::Integer(555),
            ]))
            .unwrap();
        let limited = |table: &MVCCTable, expr: &dyn Expression| {
            let plan = table.index_plan(expr).unwrap();
            let rows = table
                .collect_access_rows_with_limit_unordered(
                    ScanAccess::Index(&plan),
                    Some(expr),
                    5,
                    0,
                    Deadline::NONE,
                )
                .unwrap();
            let mut ids: Vec<i64> = rows.into_iter().map(|(id, _)| id).collect();
            ids.sort_unstable();
            ids
        };
        let mut key = ComparisonExpr::new("id", Operator::Eq, Value::Integer(7));
        key.prepare_for_schema(table.schema());
        assert_eq!(limited(&table, &key), vec![7]);
        let mut keys = InListExpr::new("id", vec![Value::Integer(7), Value::Integer(1000)]);
        keys.prepare_for_schema(table.schema());
        assert_eq!(limited(&table, &keys), vec![7, 1000]);
        assert_eq!(table.full_scans(), 0, "a limited key read scanned");
    }

    #[test]
    fn test_mvcc_table_duplicate_key_error() {
        let schema = simple_schema();

        let version_store = Arc::new(VersionStore::new("test_table".to_string(), schema));
        let txn_id = 1;

        let txn_versions = TransactionVersionStore::new(Arc::clone(&version_store), txn_id);

        let mut table = MVCCTable::new(txn_id, version_store, txn_versions);

        // Insert first row
        let row1 = Row::from_values(vec![Value::Integer(1)]);
        table.insert(row1).unwrap();

        // Try to insert duplicate
        let row2 = Row::from_values(vec![Value::Integer(1)]);
        let result = table.insert(row2);

        assert!(result.is_err());
    }

    #[test]
    fn test_mvcc_table_delete() {
        let schema = simple_schema();

        let version_store = Arc::new(VersionStore::new("test_table".to_string(), schema));
        let txn_id = 1;

        let txn_versions = TransactionVersionStore::new(Arc::clone(&version_store), txn_id);

        let mut table = MVCCTable::new(txn_id, version_store, txn_versions);

        // Insert rows
        table
            .insert(Row::from_values(vec![Value::Integer(1)]))
            .unwrap();
        table
            .insert(Row::from_values(vec![Value::Integer(2)]))
            .unwrap();
        table
            .insert(Row::from_values(vec![Value::Integer(3)]))
            .unwrap();

        // Delete all rows (no filter)
        let deleted = table.delete(ScanAccess::Seq, None, Deadline::NONE).unwrap();
        assert_eq!(deleted, 3);

        // Verify no rows remain
        let mut scanner = table.scan(&[0], None, Deadline::NONE).unwrap();
        assert!(!scanner.next());
        scanner.close().unwrap();
    }

    #[test]
    fn test_mvcc_table_update() {
        let schema = SchemaBuilder::new("test_table")
            .column("id", DataType::Integer, false, true)
            .column("value", DataType::Integer, true, false)
            .build();

        let version_store = Arc::new(VersionStore::new("test_table".to_string(), schema));
        let txn_id = 1;

        let txn_versions = TransactionVersionStore::new(Arc::clone(&version_store), txn_id);

        let mut table = MVCCTable::new(txn_id, version_store, txn_versions);

        // Insert row
        table
            .insert(Row::from_values(vec![
                Value::Integer(1),
                Value::Integer(10),
            ]))
            .unwrap();

        // Update the row
        let updated = table
            .update(
                ScanAccess::Seq,
                None,
                &mut |_, row| {
                    let mut new_row = row.clone();
                    let _ = new_row.set(1, Value::Integer(20));
                    Ok((new_row, true))
                },
                Deadline::NONE,
            )
            .unwrap();

        assert_eq!(updated, 1);

        // Verify update
        let mut scanner = table.scan(&[0, 1], None, Deadline::NONE).unwrap();
        assert!(scanner.next());
        let row = scanner.row();
        assert_eq!(row.get(1), Some(&Value::Integer(20)));
        scanner.close().unwrap();
    }

    #[test]
    fn test_mvcc_table_validation_error() {
        let schema = SchemaBuilder::new("test_table")
            .column("id", DataType::Integer, false, false)
            .column("name", DataType::Text, false, false) // NOT NULL
            .build();

        let version_store = Arc::new(VersionStore::new("test_table".to_string(), schema));
        let txn_id = 1;

        let txn_versions = TransactionVersionStore::new(Arc::clone(&version_store), txn_id);

        let mut table = MVCCTable::new(txn_id, version_store, txn_versions);

        // Try to insert with NULL in non-nullable column
        let row = Row::from_values(vec![Value::Integer(1), Value::Null(DataType::Text)]);
        let result = table.insert(row);

        assert!(result.is_err());
    }

    #[test]
    fn test_mvcc_table_row_count() {
        let schema = simple_schema();

        let version_store = Arc::new(VersionStore::new("test_table".to_string(), schema));
        let txn_id = 1;

        let txn_versions = TransactionVersionStore::new(Arc::clone(&version_store), txn_id);

        let mut table = MVCCTable::new(txn_id, version_store, txn_versions);

        assert_eq!(table.row_count(Deadline::NONE).unwrap(), 0);

        table
            .insert(Row::from_values(vec![Value::Integer(1)]))
            .unwrap();
        table
            .insert(Row::from_values(vec![Value::Integer(2)]))
            .unwrap();

        assert_eq!(table.row_count(Deadline::NONE).unwrap(), 2);
    }

    #[test]
    fn test_validate_coerce_integer_to_float() {
        let schema = SchemaBuilder::new("test_table")
            .column("id", DataType::Integer, false, true)
            .column("score", DataType::Float, true, false)
            .build();

        let version_store = Arc::new(VersionStore::new("test_table".to_string(), schema));
        let txn_id = 1;
        let txn_versions = TransactionVersionStore::new(Arc::clone(&version_store), txn_id);
        let mut table = MVCCTable::new(txn_id, version_store, txn_versions);

        // Insert Integer into Float column — should coerce
        let row = Row::from_values(vec![Value::Integer(1), Value::Integer(42)]);
        table.insert(row).unwrap();

        let mut scanner = table.scan(&[0, 1], None, Deadline::NONE).unwrap();
        assert!(scanner.next());
        assert_eq!(scanner.row().get(1), Some(&Value::Float(42.0)));
        scanner.close().unwrap();
    }

    #[test]
    fn test_validate_coerce_float_to_integer() {
        let schema = SchemaBuilder::new("test_table")
            .column("id", DataType::Integer, false, true)
            .column("count", DataType::Integer, true, false)
            .build();

        let version_store = Arc::new(VersionStore::new("test_table".to_string(), schema));
        let txn_id = 1;
        let txn_versions = TransactionVersionStore::new(Arc::clone(&version_store), txn_id);
        let mut table = MVCCTable::new(txn_id, version_store, txn_versions);

        // Insert Float into Integer column — should truncate
        let row = Row::from_values(vec![Value::Integer(1), Value::Float(9.7)]);
        table.insert(row).unwrap();

        let mut scanner = table.scan(&[0, 1], None, Deadline::NONE).unwrap();
        assert!(scanner.next());
        assert_eq!(scanner.row().get(1), Some(&Value::Integer(9)));
        scanner.close().unwrap();

        let row = Row::from_values(vec![Value::Integer(2), Value::Float(1e30)]);
        assert!(table.insert(row).is_err());
    }

    #[test]
    fn test_validate_coerce_integer_to_boolean() {
        let schema = SchemaBuilder::new("test_table")
            .column("id", DataType::Integer, false, true)
            .column("active", DataType::Boolean, true, false)
            .build();

        let version_store = Arc::new(VersionStore::new("test_table".to_string(), schema));
        let txn_id = 1;
        let txn_versions = TransactionVersionStore::new(Arc::clone(&version_store), txn_id);
        let mut table = MVCCTable::new(txn_id, version_store, txn_versions);

        // 0 -> false
        let row = Row::from_values(vec![Value::Integer(1), Value::Integer(0)]);
        table.insert(row).unwrap();

        // non-zero -> true
        let row = Row::from_values(vec![Value::Integer(2), Value::Integer(5)]);
        table.insert(row).unwrap();

        let mut results: Vec<(i64, bool)> = Vec::new();
        let mut scanner = table.scan(&[0, 1], None, Deadline::NONE).unwrap();
        while scanner.next() {
            let id = match scanner.row().get(0) {
                Some(Value::Integer(v)) => *v,
                _ => panic!("expected integer id"),
            };
            let active = match scanner.row().get(1) {
                Some(Value::Boolean(v)) => *v,
                _ => panic!("expected boolean active"),
            };
            results.push((id, active));
        }
        scanner.close().unwrap();

        results.sort_by_key(|(id, _)| *id);
        assert_eq!(results, vec![(1, false), (2, true)]);
    }

    #[test]
    fn test_validate_coerce_type_mismatch_error() {
        let schema = SchemaBuilder::new("test_table")
            .column("id", DataType::Integer, false, true)
            .column("name", DataType::Text, true, false)
            .build();

        let version_store = Arc::new(VersionStore::new("test_table".to_string(), schema));
        let txn_id = 1;
        let txn_versions = TransactionVersionStore::new(Arc::clone(&version_store), txn_id);
        let mut table = MVCCTable::new(txn_id, version_store, txn_versions);

        // Boolean into Text column — not a supported coercion, should error
        let row = Row::from_values(vec![Value::Integer(1), Value::Boolean(true)]);
        assert!(table.insert(row).is_err());
    }

    #[test]
    fn a_not_equal_counts_no_further_than_its_value_holds() {
        use crate::core::Operator;
        use crate::storage::expression::ComparisonExpr;
        let index = BTreeIndex::new(
            "t_a".to_string(),
            "t".to_string(),
            0,
            "a".to_string(),
            DataType::Integer,
            false,
        );
        // 1..=1000 once each, and 7 held by 2000 more rows
        for id in 1..=1000 {
            index.add(&[Value::Integer(id)], id, 0).unwrap();
        }
        for id in 1001..=3000 {
            index.add(&[Value::Integer(7)], id, 0).unwrap();
        }
        let count = |value: i64, max: usize| {
            let apart = ComparisonExpr::new("a", Operator::Ne, Value::Integer(value));
            let scope: [&dyn Expression; 1] = [&apart];
            count_column(&index, Read::NotEqual, &scope, max)
        };
        // A value no row holds: no run reads the ranges, so none are counted
        assert_eq!(count(0, usize::MAX), None);
        // A value one row holds, 2999 around it: refused as well
        assert_eq!(count(500, usize::MAX), None);
        // 7 holds 2001 rows, 999 around it: counted, and capped
        assert_eq!(count(7, usize::MAX), Some(999));
        assert_eq!(count(7, 100), Some(101));
    }
}
