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

//! Table trait for database tables
//!

use crate::common::{KeyMap, KeySet};
use std::fmt;

use crate::common::deadline::{Deadline, DeadlineSite};
use crate::common::CompactArc;
use crate::core::{DataType, Error, IndexType, Result, Row, RowVec, Schema, Value};
use crate::functions::aggregate::GroupedAggregates;
use crate::storage::expression::{ComparisonExpr, Expression};
use crate::storage::index::id_list::GroupIds;
use crate::storage::mvcc::commit_log::ReadPoint;
use crate::storage::mvcc::index_plan::IndexPlan;
use crate::storage::mvcc::registry::CommitCut;
use crate::storage::mvcc::version_store::{AggregateCall, GroupBy, LayoutToken};
use crate::storage::mvcc::VersionStore;
use crate::storage::traits::{CappedEqual, Index, QueryResult, Scanner};

/// A table as a trait object, which a default method hands on
pub trait AsTable {
    fn as_table(&self) -> &dyn Table;
}

impl<T: Table> AsTable for T {
    fn as_table(&self) -> &dyn Table {
        self
    }
}

/// The rows of one key past a time: INTEGER column `key.0` is `key.1`, and
/// TIMESTAMP column `past.0`, which rises with the row id among the rows of
/// one key, is after `past.1`. The TIMESTAMP column `began` also rises with
/// the row id of one key. Rows that began after `past.1` may be left out.
/// Only the crate builds one
#[derive(Clone, Copy)]
pub struct KeyPast {
    pub(crate) key: (usize, i64),
    pub(crate) past: (usize, chrono::DateTime<chrono::Utc>),
    pub(crate) began: usize,
}

impl KeyPast {
    pub(crate) fn has_key(&self, row: &Row) -> bool {
        matches!(row.get(self.key.0), Some(Value::Integer(key)) if *key == self.key.1)
    }

    pub(crate) fn is_past(&self, row: &Row) -> bool {
        matches!(row.get(self.past.0), Some(Value::Timestamp(at)) if *at > self.past.1)
    }

    /// The row asked for, of `rows` that hold every row of the key
    pub(crate) fn first_of(&self, rows: RowVec, deadline: Deadline) -> Result<Option<(i64, Row)>> {
        let mut first: Option<(i64, Row)> = None;
        let mut unpaid = 0;
        for (id, row) in rows {
            deadline.charge_one(DeadlineSite::StorageRead, &mut unpaid)?;
            let below = first.as_ref().is_none_or(|(first, _)| id < *first);
            if below && self.has_key(&row) && self.is_past(&row) {
                first = Some((id, row));
            }
        }
        Ok(first)
    }

    /// The key's rows alone, whatever their time
    pub(crate) fn key_filter(&self, schema: &Schema) -> ComparisonExpr {
        let name = schema.columns[self.key.0].name.as_str();
        let mut filter = ComparisonExpr::eq(name, Value::Integer(self.key.1));
        filter.prepare_for_schema(schema);
        filter
    }
}

/// What an index build hands the rows it filled the index with, as (row
/// id, key), and the filled index, before the index is added; an error
/// refuses the index. Only the crate builds one. A table that overrides a
/// judged build calls [`Self::fill`] and [`Self::judge`] with commits
/// held off its rows, then adds the index
pub struct IndexJudge<'a> {
    check: &'a mut JudgeRows<'a>,
    /// The table has sealed rows the filled rows are judged against
    sealed: bool,
    /// Adds the sealed rows to the filled index, before it is added
    fill: Option<&'a mut FillIndex<'a>>,
}

type JudgeRows<'a> = dyn FnMut(&[(i64, Vec<Value>)]) -> Result<()> + 'a;
type FillIndex<'a> = dyn FnMut(&dyn Index) -> Result<()> + 'a;

impl<'a> IndexJudge<'a> {
    pub(crate) fn new(check: &'a mut JudgeRows<'a>, sealed: bool) -> Self {
        Self {
            check,
            sealed,
            fill: None,
        }
    }

    /// The judge with `fill` adding the sealed rows to the index
    pub(crate) fn filling(self, fill: &'a mut FillIndex<'a>) -> Self {
        Self {
            fill: Some(fill),
            ..self
        }
    }

    /// Judges the rows the index was filled with
    pub fn judge(&mut self, rows: &[(i64, Vec<Value>)]) -> Result<()> {
        (self.check)(rows)
    }

    /// Adds the sealed rows to `index`, filled from the hot rows and not
    /// yet added
    pub fn fill(&mut self, index: &dyn Index) -> Result<()> {
        match &mut self.fill {
            Some(fill) => fill(index),
            None => Ok(()),
        }
    }

    /// For a table that cannot fill an index it has not added yet: the
    /// sealed rows go into `name` once it is made, and an error drops it
    fn fill_made(&mut self, table: &(impl Table + ?Sized), name: &str) -> Result<()> {
        let Some(index) = table.get_index(name) else {
            return Ok(());
        };
        let filled = self
            .fill(&*index)
            .and_then(|()| table.check_local_rows_unique(name));
        if filled.is_err() {
            let _ = table.drop_index(name);
        }
        filled
    }

    /// For a table that cannot hand over its rows: refused when there are
    /// sealed rows to judge them against
    pub(crate) fn without_rows(&self) -> Result<()> {
        match self.sealed {
            true => Err(Error::NotSupported(
                "a unique index over sealed rows on this table".to_string(),
            )),
            false => Ok(()),
        }
    }
}

/// The volume key check a segmented table runs inside its hot table's
/// insert, and what it keeps of the row; only the crate builds one
pub struct InsertCheck<'a> {
    check: &'a mut dyn FnMut(&dyn Table, &Row, NewKey<'_>) -> Result<()>,
    kept: &'a mut dyn FnMut(&Row),
}

/// Whether the inserting transaction may publish a new row at a row id, as
/// its commit judges it: another transaction's committed live row there
/// takes the key, and one whose write is open conflicts with it
pub(crate) type NewKey<'b> = &'b dyn Fn(i64) -> Result<()>;

impl<'a> InsertCheck<'a> {
    pub(crate) fn new(
        check: &'a mut dyn FnMut(&dyn Table, &Row, NewKey<'_>) -> Result<()>,
        kept: &'a mut dyn FnMut(&Row),
    ) -> Self {
        Self { check, kept }
    }

    /// Judges `row` as `table` admitted it, before the table checks its keys;
    /// a key a volume row deleted since held conflicts as a write
    pub fn check(&mut self, table: &dyn Table, row: &Row) -> Result<()> {
        (self.check)(table, row, &|_| Ok(()))
    }

    /// `check` with `new_key` judging such a key as the table's commit does
    pub(crate) fn check_keys(
        &mut self,
        table: &dyn Table,
        row: &Row,
        new_key: NewKey<'_>,
    ) -> Result<()> {
        (self.check)(table, row, new_key)
    }

    /// Keeps `row` as stored, once its keys passed
    pub fn keep(&mut self, row: &Row) {
        (self.kept)(row)
    }
}

/// How a scan finds its rows, as the statement's plan chose it
#[derive(Clone, Copy)]
pub enum ScanAccess<'a> {
    /// Every row
    Seq,
    /// The rows the plan's indexes give, their values read from the scan's
    /// condition
    Index(&'a IndexPlan),
}

/// Describes the access method that will be used for a table scan
///
/// This is used by EXPLAIN to show users how their queries will be executed.
#[derive(Debug, Clone)]
pub enum ScanPlan {
    /// Sequential scan - reads all rows and applies filter in memory
    SeqScan {
        table: String,
        filter: Option<String>,
    },
    /// Parallel sequential scan - reads all rows and filters in parallel across workers
    ParallelSeqScan {
        table: String,
        filter: Option<String>,
        workers: usize,
    },
}

impl fmt::Display for ScanPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ScanPlan::SeqScan { table, filter } => {
                write!(f, "Seq Scan on {}", table)?;
                if let Some(flt) = filter {
                    write!(f, "\n  Filter: {}", flt)?;
                }
                Ok(())
            }
            ScanPlan::ParallelSeqScan {
                table,
                filter,
                workers,
            } => {
                write!(f, "Parallel Seq Scan on {} (workers={})", table, workers)?;
                if let Some(flt) = filter {
                    write!(f, "\n  Filter: {}", flt)?;
                }
                Ok(())
            }
        }
    }
}

/// What a caller that probes a table's index key after key keeps between
/// probes, so a table reuses it instead of allocating per probe
#[derive(Default)]
pub struct ProbeScratch {
    pub(crate) defs: Vec<crate::storage::volume::side_index::SideIndexDef>,
    pub(crate) reader: crate::storage::volume::secondary::ReaderSpace,
    /// A probe's ordered-bytes key followed by its successor
    pub(crate) key: crate::storage::volume::secondary::KeyBuffer,
    /// Whether a key's probe prunes each volume, kept between keys
    pub(crate) pruned: Vec<bool>,
    /// What each volume a probe reads the side file of is charged against
    pub(crate) deadline: crate::common::deadline::Deadline,
    /// When asked for, the ids the volumes' side files name, added to
    pub(crate) side_ids: Option<Vec<i64>>,
}

/// `Table::visible_row_ids_excluding` from every active row id, sorted
pub(crate) fn active_ids_excluding<T: Table + ?Sized>(
    table: &T,
    exclude: &crate::common::I64Set,
    limit: usize,
    deadline: Deadline,
) -> Result<Vec<i64>> {
    #[cfg(feature = "test-failpoints")]
    crate::storage::failpoints::mvcc::active_ids_gathered();
    let mut ids = table.get_active_row_ids(deadline)?;
    ids.sort_unstable();
    Ok(ids
        .into_iter()
        .filter(|id| !exclude.contains(*id))
        .take(limit)
        .collect())
}

/// The write conflict at `row_id` of `table`, a row a statement met by its
/// key that is gone or changed when the statement reads it
pub(crate) fn row_changed_unseen(table: &str, row_id: i64) -> Error {
    Error::write_conflict(
        table,
        Some(row_id),
        None,
        format!("row {row_id} of table '{table}' was changed by another transaction while the statement read it"),
    )
}

/// The write conflict with `writer`, whose commit deleted the sealed row
/// `row_id` of `table` and is not yet visible: the row holds its keys until
/// it is
#[cold]
pub(crate) fn cold_holder_conflict(table: &str, row_id: i64, writer: i64) -> Error {
    Error::write_conflict(
        table,
        Some(row_id),
        Some(writer),
        format!(
            "row {row_id} of table '{table}' has uncommitted changes from transaction {writer}"
        ),
    )
}

/// `Table::count_equal_candidates` by reading each row and checking its key
pub(crate) fn count_equal_by_reading<T: Table + ?Sized>(
    table: &T,
    row_ids: &[i64],
    column: usize,
    key: &Value,
    limit: usize,
) -> Result<usize> {
    const CHUNK: usize = 16;
    let all = crate::storage::expression::ConstBoolExpr::true_expr();
    let mut rows = RowVec::new();
    let mut count = 0;
    for ids in row_ids.chunks(CHUNK) {
        rows.clear();
        table.fetch_rows_by_ids_into(ids, &all, &mut rows, Deadline::NONE)?;
        count += rows
            .iter()
            .filter(|(_, row)| row.get(column) == Some(key))
            .count();
        if count >= limit {
            return Ok(limit);
        }
    }
    Ok(count)
}

/// Table represents a database table
///
/// This trait defines the interface for interacting with a table,
/// including schema management, data manipulation (CRUD), and scanning.
///
/// # Example
///
/// ```ignore
/// let table = transaction.get_table("users")?;
/// println!("Table: {}", table.name());
/// println!("Schema: {:?}", table.schema());
///
/// // Insert a row
/// let row = Row::from_values(vec![Value::Integer(1), Value::text("Alice")]);
/// table.insert(row)?;
///
/// // Scan all rows
/// let scanner = table.scan(&[0, 1], None, Deadline::NONE)?;
/// while scanner.next() {
///     println!("{:?}", scanner.row());
/// }
/// ```
/// Groups of an index taken while the table could answer for every visible
/// row: keys in index order, each with the row ids it holds.
///
/// A table that holds volumes takes the capture under the index's own lock
/// and the caller reads it after that lock is released, so the rows fetched
/// from the ids never wait on the index lock and the seal never waits on a
/// reader that is fetching.
pub struct CapturedGroups {
    keys: Vec<Value>,
    /// Row ids in group order; `ranges[i]` slices the ids of `keys[i]`.
    ids: Vec<i64>,
    ranges: Vec<(usize, usize)>,
    /// The walk reached the end of the index.
    complete: bool,
}

impl CapturedGroups {
    pub(crate) fn new(keys: Vec<Value>, ids: Vec<i64>, ranges: Vec<(usize, usize)>) -> Self {
        Self {
            keys,
            ids,
            ranges,
            complete: false,
        }
    }

    /// Each key with its row ids, in index order.
    pub fn groups(&self) -> impl Iterator<Item = (&Value, &[i64])> {
        self.keys
            .iter()
            .zip(&self.ranges)
            .map(|(key, (start, end))| (key, &self.ids[*start..*end]))
    }

    /// Whether the capture holds every group the index held.
    pub fn is_complete(&self) -> bool {
        self.complete
    }

    pub(crate) fn mark_complete(&mut self) {
        self.complete = true;
    }
}

/// A sealed row an UPDATE set, with the volume's copy it replaces
pub struct ColdChange {
    pub row_id: i64,
    pub old_row: Row,
    pub new_row: Row,
}

/// What an UPDATE's setter did with a row it was given
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SetRow {
    /// The row does not match: it is not written
    Skipped,
    /// The row matches and its stored values stay as they are: it is
    /// claimed until the transaction ends, not written
    Same,
    /// The row matches and is written
    Changed,
}

impl From<bool> for SetRow {
    fn from(changed: bool) -> Self {
        match changed {
            true => SetRow::Changed,
            false => SetRow::Skipped,
        }
    }
}

/// The setter of an UPDATE that may answer [`SetRow::Same`]
pub type RowSetter<'a> = dyn FnMut(i64, Row) -> Result<(Row, SetRow)> + 'a;

/// A setter answering whether it changed the row, as one answering
/// [`SetRow::Changed`] or [`SetRow::Skipped`]
pub fn row_setter(
    setter: &mut dyn FnMut(i64, Row) -> Result<(Row, bool)>,
) -> impl FnMut(i64, Row) -> Result<(Row, SetRow)> + '_ {
    move |row_id, row| setter(row_id, row).map(|(row, changed)| (row, changed.into()))
}

/// What one UPDATE statement set and has not written yet
#[derive(Default)]
pub struct PlannedUpdate {
    pub cold: Vec<ColdChange>,
    /// Sealed rows the statement matched and left as they are, each with
    /// the volume's copy it read: claimed, not written
    pub cold_same: Vec<(i64, Row)>,
    /// Hot rows in the order the setter ran on them, with the new row and
    /// the version read: the committed one, or for a row read from the
    /// transaction's own versions its txn id, data and `create_time`
    pub hot: smallvec::SmallVec<[(i64, Row, crate::storage::mvcc::RowVersion); 1]>,
    /// Committed hot rows the statement matched and left as they are,
    /// each with the version read: claimed, not written
    pub hot_same: Vec<(i64, crate::storage::mvcc::RowVersion)>,
    /// Rows of the transaction's own the statement matched and left as
    /// they are, each with the `create_time` of the version read: already
    /// its own, nothing to claim or write
    pub own_same: Vec<(i64, i64)>,
    /// The statement's deadline, which the holds of the rows left as they
    /// are charge
    pub deadline: Deadline,
    /// Set by the caller: the publish compares the hot rows' unique keys
    /// with the versions read
    pub compare_hot_keys: bool,
    /// Set by the publish: a hot row's new unique key, never checked
    /// against the volumes
    pub hot_keys_changed: bool,
}

impl PlannedUpdate {
    /// The rows the statement matched
    pub fn len(&self) -> usize {
        self.cold.len()
            + self.hot.len()
            + self.cold_same.len()
            + self.hot_same.len()
            + self.own_same.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A version of a row by what identifies it: the transaction that wrote a
/// hot one, the volume that holds a sealed one
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VersionMark {
    Hot(i64),
    Sealed(u64),
}

/// The versions a delete of rows found earlier takes as the ones found
pub struct FoundVersions {
    /// The commits complete before the rows were found
    pub cut: CommitCut,
    /// The sealed volumes the table held then, sorted
    pub volumes: Vec<u64>,
    /// The version each row judged since was judged in
    pub judged: KeyMap<i64, VersionMark>,
}

impl FoundVersions {
    pub fn new(cut: CommitCut, mut volumes: Vec<u64>) -> Self {
        volumes.sort_unstable();
        Self {
            cut,
            volumes,
            judged: KeyMap::default(),
        }
    }

    /// Whether a hot version made by `txn_id`, stamped `stamp`, is the one found
    pub fn hot(&self, row_id: i64, txn_id: i64, stamp: i64) -> bool {
        match self.judged.get(&row_id) {
            Some(mark) => *mark == VersionMark::Hot(txn_id),
            None => self.cut.sees(stamp),
        }
    }

    /// Whether a sealed row of volume `seg_id` is the one found; `covered`
    /// says whether every commit the volume holds was complete at the cut
    pub fn sealed(&self, row_id: i64, seg_id: u64, covered: impl FnOnce() -> bool) -> bool {
        match self.judged.get(&row_id) {
            Some(mark) => *mark == VersionMark::Sealed(seg_id),
            None => self.volumes.binary_search(&seg_id).is_ok() || covered(),
        }
    }
}

pub trait Table: Send + Sync + AsTable {
    /// Returns the name of the table
    fn name(&self) -> &str;

    /// Returns the schema of the table
    fn schema(&self) -> &Schema;

    /// Returns the transaction ID this table handle belongs to.
    /// Used by FK enforcement to participate in the caller's transaction.
    fn txn_id(&self) -> i64;

    /// Whether the volume row `row_id` holds the key `values` in `columns`
    /// as this handle's transaction sees it; `deleted` says whether the
    /// transaction deleted the row
    fn cold_row_holds(
        &self,
        row_id: i64,
        columns: &[usize],
        values: &[&Value],
        deleted: &dyn Fn() -> bool,
    ) -> bool {
        let _ = (row_id, columns, values);
        !deleted()
    }

    /// The transaction whose commit took `commit_seq` and is not yet
    /// visible: a volume row its tombstone names still holds its keys
    fn committing_at(&self, commit_seq: u64) -> Option<i64> {
        let _ = commit_seq;
        None
    }

    /// The table instance and row layout this handle's schema describes:
    /// positions resolved from `schema()` are valid against this token only
    fn layout_token(&self) -> LayoutToken;

    /// The schema this handle reads with, as a shared reference
    fn schema_arc(&self) -> CompactArc<Schema>;

    /// Creates a new column in the table
    fn create_column(&mut self, name: &str, column_type: DataType, nullable: bool) -> Result<()>;

    /// Drops a column from the table
    fn drop_column(&mut self, name: &str) -> Result<()>;

    /// Inserts a single row into the table
    ///
    /// # Arguments
    /// * `row` - The row to insert
    ///
    /// # Returns
    /// The inserted row (with AUTO_INCREMENT values applied)
    fn insert(&mut self, row: Row) -> Result<Row> {
        self.insert_with_id(row).map(|(_, row)| row)
    }

    /// Inserts a single row, returning the row id it was given with the row
    /// as inserted
    fn insert_with_id(&mut self, row: Row) -> Result<(i64, Row)>;

    /// Inserts a single row without returning it (avoids clone overhead),
    /// returning the row id it was given
    ///
    /// Use this when the RETURNING clause is not needed.
    /// This is ~7ms faster per 1000 rows by avoiding Row::clone().
    ///
    /// # Arguments
    /// * `row` - The row to insert
    fn insert_discard(&mut self, row: Row) -> Result<i64> {
        self.insert_with_id(row).map(|(row_id, _)| row_id)
    }

    /// Inserts multiple rows into the table in a single batch operation
    ///
    /// This is more efficient than calling `insert` multiple times.
    ///
    /// # Arguments
    /// * `rows` - The rows to insert
    fn insert_batch(&mut self, rows: Vec<Row>) -> Result<()>;

    /// Updates rows matching the given expression
    ///
    /// # Arguments
    /// * `access` - How the rows are found, decided by the caller
    /// * `where_expr` - Expression to filter rows to update (None means all rows)
    /// * `setter` - Function that transforms a row, given with its row id,
    ///   returns true if changed
    /// * `deadline` - The statement's deadline, charged per row judged
    ///
    /// # Returns
    /// The number of rows updated
    fn update(
        &mut self,
        access: ScanAccess<'_>,
        where_expr: Option<&dyn Expression>,
        setter: &mut dyn FnMut(i64, Row) -> Result<(Row, bool)>,
        deadline: Deadline,
    ) -> Result<i32>;

    /// Updates rows by their row IDs directly (O(k) lookup instead of O(n) scan).
    ///
    /// This is an optimization for UPDATE with IN subquery on INTEGER PRIMARY KEY.
    /// Instead of scanning all rows and filtering, we directly look up the specific row IDs.
    ///
    /// # Arguments
    /// * `row_ids` - The row IDs to update (should be sorted for cache locality)
    /// * `setter` - Function that transforms a row, given with its row id,
    ///   returns true if changed
    ///
    /// # Returns
    /// The number of rows updated
    fn update_by_row_ids(
        &mut self,
        row_ids: &[i64],
        setter: &mut dyn FnMut(i64, Row) -> Result<(Row, bool)>,
    ) -> Result<i32>;

    /// Like `update_by_row_ids`, with a deadline. The default checks it
    /// before calling the implementation's untimed method.
    fn update_by_row_ids_with_deadline(
        &mut self,
        row_ids: &[i64],
        setter: &mut dyn FnMut(i64, Row) -> Result<(Row, bool)>,
        deadline: Deadline,
    ) -> Result<i32> {
        deadline.check()?;
        self.update_by_row_ids(row_ids, setter)
    }

    /// `update` for an UPDATE or an upsert, whose setter may answer that a row it
    /// matched stays as it is: such a row is claimed until the transaction
    /// ends and not written. The default writes it
    fn update_holding(
        &mut self,
        access: ScanAccess<'_>,
        where_expr: Option<&dyn Expression>,
        setter: &mut RowSetter<'_>,
        deadline: Deadline,
    ) -> Result<i32> {
        let mut writes = |id, row| setter(id, row).map(|(row, set)| (row, set != SetRow::Skipped));
        self.update(access, where_expr, &mut writes, deadline)
    }

    /// `update_by_row_ids_with_deadline` as `update_holding` is `update`
    fn update_holding_by_row_ids(
        &mut self,
        row_ids: &[i64],
        setter: &mut RowSetter<'_>,
        deadline: Deadline,
    ) -> Result<i32> {
        let mut writes = |id, row| setter(id, row).map(|(row, set)| (row, set != SetRow::Skipped));
        self.update_by_row_ids_with_deadline(row_ids, &mut writes, deadline)
    }

    /// Runs the setter on the rows `update` sets, except the ids in `skip`,
    /// and adds what it set to `plan` without writing it
    fn plan_update(
        &mut self,
        _access: ScanAccess<'_>,
        _where_expr: Option<&dyn Expression>,
        _setter: &mut RowSetter<'_>,
        _skip: Option<&KeyMap<i64, u64>>,
        _plan: &mut PlannedUpdate,
        _deadline: Deadline,
    ) -> Result<()> {
        Err(Error::NotSupported("plan_update".to_string()))
    }

    /// Runs the setter on the rows `update_by_row_ids` sets and adds what
    /// it set to `plan` without writing it
    fn plan_update_by_row_ids(
        &mut self,
        _row_ids: &[i64],
        _setter: &mut RowSetter<'_>,
        _plan: &mut PlannedUpdate,
    ) -> Result<()> {
        Err(Error::NotSupported("plan_update_by_row_ids".to_string()))
    }

    /// Like `plan_update_by_row_ids`, with a deadline. The default checks it
    /// before calling the implementation's untimed method.
    fn plan_update_by_row_ids_with_deadline(
        &mut self,
        row_ids: &[i64],
        setter: &mut RowSetter<'_>,
        plan: &mut PlannedUpdate,
        deadline: Deadline,
    ) -> Result<()> {
        deadline.check()?;
        self.plan_update_by_row_ids(row_ids, setter, plan)
    }

    /// Validates and coerces a row an UPDATE set, as an insert stores it
    fn validate_row(&self, _row: &mut Row) -> Result<()> {
        Err(Error::NotSupported("validate_row".to_string()))
    }

    /// The row as an insert stores it, and its id, with no key checked: for
    /// a load that checks its ids when it is published
    fn admit_loaded_row(&mut self, _row: &mut Row) -> Result<i64> {
        Err(Error::NotSupported("admit_loaded_row".to_string()))
    }

    /// Inserts `row` as `insert_discard` does, with `checked` judging it
    /// before its keys are checked here and keeping the row as stored. A
    /// store that admits rows runs the check after the admission
    fn insert_checked(&mut self, row: Row, checked: &mut InsertCheck<'_>) -> Result<i64> {
        checked.check(self.as_table(), &row)?;
        let (row_id, row) = self.insert_with_id(row)?;
        checked.keep(&row);
        Ok(row_id)
    }

    /// Writes `plan`, every check done before the first write, so an error
    /// leaves none of it. The rows are taken out; the row ids stay
    fn publish_update(&mut self, plan: &mut PlannedUpdate) -> Result<i32> {
        if plan.is_empty() {
            return Ok(0);
        }
        Err(Error::NotSupported("publish_update".to_string()))
    }

    /// Deletes rows by their row IDs directly (O(k) lookup instead of O(n) scan).
    ///
    /// This is an optimization for DELETE with IN subquery on INTEGER PRIMARY KEY.
    ///
    /// # Arguments
    /// * `row_ids` - The row IDs to delete (should be sorted for cache locality)
    ///
    /// # Returns
    /// The number of rows deleted
    fn delete_by_row_ids(&mut self, row_ids: &[i64]) -> Result<i32>;

    /// Deletes the rows of `row_ids` when each still holds the version
    /// `found` takes as found: one this transaction wrote, or one
    /// [`FoundVersions::hot`] or [`FoundVersions::sealed`] accepts. Otherwise
    /// nothing is deleted, `row_ids` is left as given, and the other rows go
    /// to `changed` as they are now with their marks, for the caller to judge
    /// outside this call. A row deleted since is neither deleted nor handed
    /// back. On a delete `row_ids` holds the ids deleted, in the order given.
    fn delete_found(
        &mut self,
        row_ids: &mut Vec<i64>,
        found: &FoundVersions,
        changed: &mut Vec<(i64, Row, VersionMark)>,
        deadline: Deadline,
    ) -> Result<i32>;

    /// The ids of the sealed volumes this table holds now; empty for a table
    /// without any, which a delete then judges by the commit cut alone
    fn sealed_volume_ids(&self) -> Vec<u64> {
        Vec::new()
    }

    /// Returns all active row IDs visible to the current transaction.
    /// Used for NOT IN (anti-join) optimization. `deadline` is charged a
    /// run of the ids read at a time.
    fn get_active_row_ids(&self, deadline: Deadline) -> Result<Vec<i64>>;

    /// The row ids the current transaction sees, in key order, leaving
    /// out the ones in `exclude` and stopping after `limit` of them;
    /// `deadline` is charged a run of the ids read at a time
    fn visible_row_ids_excluding(
        &self,
        exclude: &crate::common::I64Set,
        limit: usize,
        deadline: Deadline,
    ) -> Result<Vec<i64>> {
        active_ids_excluding(self, exclude, limit, deadline)
    }

    /// Populate a KeySet with all hot row_ids. Avoids the intermediate Vec
    /// allocation of get_active_row_ids() when building skip sets. Required
    /// (no default): implementations must stay infallible for hot data.
    fn collect_hot_row_ids_into(&self, dest: &mut crate::common::KeySet<i64>);

    /// Adds the ids of the hot rows a committed version decides, a delete
    /// included, whatever this handle sees: a version published before its
    /// transaction commits does not decide its row, as a rollback takes it
    /// back. By default the rows [`Self::collect_hot_row_ids_into`] adds
    fn collect_committed_row_ids_into(&self, dest: &mut crate::common::KeySet<i64>) {
        self.collect_hot_row_ids_into(dest);
    }

    /// Adds the ids of the hot rows a version this handle's reader sees
    /// decides, a delete included: under a snapshot, none committed since
    /// it began; `deadline` is charged the versions passed. `Ok(false)`
    /// when this table cannot gather them, as by default: each row is then
    /// asked by [`Self::has_visible_row`]
    fn collect_seen_row_ids_into(
        &self,
        _dest: &mut crate::common::KeySet<i64>,
        _deadline: Deadline,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Check whether a row ID exists, propagating failures from cold identity reads.
    fn has_row_id(&self, _row_id: i64) -> Result<bool> {
        Ok(false)
    }

    /// Whether a version this transaction sees here decides the row: its own
    /// change, a delete included, or a committed live version visible to it.
    /// A committed delete is not counted; tombstones decide sealed copies.
    /// `deadline` is charged each older version the read passes.
    fn has_visible_row(&self, row_id: i64, deadline: Deadline) -> Result<bool>;

    /// Whether the row's sealed copy is hidden by a version here, as the ids
    /// `collect_hot_row_ids_into` adds are: a version a commit still
    /// publishes hides nothing yet
    fn has_decided_row(&self, row_id: i64) -> Result<bool> {
        self.has_row_id(row_id)
    }

    /// Claim a row for update to prevent concurrent cold-row modifications.
    /// When two transactions update the same cold row, both write it into hot
    /// under its id. Without claiming, neither detects the other because
    /// the row starts absent from hot. This method uses the VersionStore's
    /// uncommitted_writes map to serialize access.
    fn try_claim_row(&self, _row_id: i64) -> Result<()> {
        Ok(())
    }

    /// Lets go of a claim `try_claim_row` took; the row stays claimed while
    /// another claim of the transaction on it stands or it was written since
    fn release_claim(&self, _row_id: i64) {}

    /// Claims a sealed row an UPDATE matched and left as it is, held until
    /// the transaction ends with no write; true when a hold was taken, also
    /// on a row held before: a statement that fails gives back each hold
    /// that answered true with one `release_held_claim`
    fn hold_claim_row(&self, _row_id: i64) -> Result<bool> {
        Ok(false)
    }

    /// Gives back one hold `hold_claim_row` took; the last one given back
    /// lets the claim go
    fn release_held_claim(&self, _row_id: i64) {}

    /// Deletes rows matching the given expression
    ///
    /// # Arguments
    /// * `access` - How the rows are found, decided by the caller
    /// * `where_expr` - Expression to filter rows to delete (None means all rows)
    /// * `deadline` - The statement's deadline, charged per row judged
    ///
    /// # Returns
    /// The number of rows deleted
    fn delete(
        &mut self,
        access: ScanAccess<'_>,
        where_expr: Option<&dyn Expression>,
        deadline: Deadline,
    ) -> Result<i32>;

    /// Truncates the table, removing all rows efficiently.
    /// Unlike DELETE, this drops storage directly instead of creating delete versions.
    /// Default implementation falls back to delete(None).
    fn truncate(&mut self) -> Result<i32> {
        self.delete(ScanAccess::Seq, None, Deadline::NONE)
    }

    /// `truncate`, running `after_check` once nothing refuses it and before
    /// any row goes; a table that cannot promise that order refuses
    fn truncate_after_check(&mut self, _after_check: &mut dyn FnMut()) -> Result<i32> {
        Err(Error::NotSupported("truncate_after_check".to_string()))
    }

    /// Scans the table and returns a scanner over matching rows
    ///
    /// # Arguments
    /// * `column_indices` - Indices of columns to include in the scan
    /// * `where_expr` - Expression to filter rows (None means all rows)
    /// * `deadline` - Charged with the rows the filter reads, kept or not
    ///
    /// # Returns
    /// A scanner that iterates over the matching rows
    fn scan(
        &self,
        column_indices: &[usize],
        where_expr: Option<&dyn Expression>,
        deadline: Deadline,
    ) -> Result<Box<dyn Scanner>>;

    /// The index plan the one access rule, `index_plan::decide`, picks for
    /// `where_expr` over this table's indexes; None for a scan of every row
    fn index_plan(&self, where_expr: &dyn Expression) -> Option<IndexPlan> {
        let _ = where_expr;
        None
    }

    /// `index_plan` for a read that stops at a count of rows
    fn limited_index_plan(&self, where_expr: &dyn Expression) -> Option<IndexPlan> {
        self.index_plan(where_expr)
    }

    /// Whether this table reads the rows and indexes `store` holds, the
    /// store an access decided earlier was decided over
    fn reads_store(&self, store: &std::sync::Weak<VersionStore>) -> bool {
        let _ = store;
        false
    }

    /// `scan` reading the rows `access` finds, each kept only when
    /// `where_expr` holds for it, `scan_needed` when `needed` marks the
    /// columns read; a table that cannot read by the access chooses its own
    fn scan_access(
        &self,
        access: ScanAccess<'_>,
        column_indices: &[usize],
        needed: Option<&[bool]>,
        where_expr: Option<&dyn Expression>,
        deadline: Deadline,
    ) -> Result<Box<dyn Scanner>> {
        let _ = access;
        match needed {
            Some(needed) => self.scan_needed(column_indices, needed, where_expr, deadline),
            None => self.scan(column_indices, where_expr, deadline),
        }
    }

    /// `scan_access` for a reader that may stop early: a table may read the
    /// rows of an index's ids as they are asked for instead of at once
    fn scan_access_streamed(
        &self,
        access: ScanAccess<'_>,
        column_indices: &[usize],
        needed: Option<&[bool]>,
        where_expr: Option<&dyn Expression>,
        deadline: Deadline,
    ) -> Result<Box<dyn Scanner>> {
        self.scan_access(access, column_indices, needed, where_expr, deadline)
    }

    /// Whether a scan can leave the columns the caller does not read
    /// unmaterialized: see `scan_needed`
    fn narrows_scans(&self) -> bool {
        false
    }

    /// `scan` with every column the statement reads marked in `needed`,
    /// by schema position, the filter's included; rows keep their width,
    /// and a column not marked may come back as a typed NULL
    fn scan_needed(
        &self,
        column_indices: &[usize],
        needed: &[bool],
        where_expr: Option<&dyn Expression>,
        deadline: Deadline,
    ) -> Result<Box<dyn Scanner>> {
        let _ = needed;
        self.scan(column_indices, where_expr, deadline)
    }

    /// Collects all rows matching the expression without intermediate cloning
    ///
    /// This is more efficient than using scan() when you need all rows at once,
    /// as it avoids the double-clone overhead of the scanner interface.
    ///
    /// # Arguments
    /// * `where_expr` - Expression to filter rows (None means all rows)
    ///
    /// # Returns
    /// Cached row vector - returns to cache on drop for reuse
    fn collect_all_rows(&self, where_expr: Option<&dyn Expression>) -> Result<RowVec>;

    /// `collect_all_rows` reading the rows `access` finds, charging the
    /// statement's `deadline` per row read
    fn collect_access_rows(
        &self,
        access: ScanAccess<'_>,
        where_expr: Option<&dyn Expression>,
        deadline: Deadline,
    ) -> Result<RowVec> {
        let _ = access;
        let rows = self.collect_all_rows(where_expr)?;
        deadline.charge(DeadlineSite::StorageRead, rows.len())?;
        Ok(rows)
    }

    /// Collects rows with an optional limit (LIMIT pushdown optimization)
    ///
    /// This enables early termination when only a limited number of rows are needed,
    /// avoiding the cost of scanning the entire table.
    ///
    /// # Arguments
    /// * `where_expr` - Optional filter expression
    /// * `limit` - Maximum number of rows to return
    /// * `offset` - Number of rows to skip before returning
    ///
    /// # Returns
    /// A RowVec containing rows up to the limit (after offset) with row IDs
    fn collect_rows_with_limit(
        &self,
        where_expr: Option<&dyn Expression>,
        limit: usize,
        offset: usize,
    ) -> Result<RowVec> {
        // Default implementation: collect all and apply limit/offset
        let all_rows = self.collect_all_rows(where_expr)?;
        Ok(all_rows.into_iter().skip(offset).take(limit).collect())
    }

    /// `collect_rows_with_limit` reading the rows `access` finds
    fn collect_access_rows_with_limit(
        &self,
        access: ScanAccess<'_>,
        where_expr: Option<&dyn Expression>,
        limit: usize,
        offset: usize,
    ) -> Result<RowVec> {
        let _ = access;
        self.collect_rows_with_limit(where_expr, limit, offset)
    }

    /// Collects rows with LIMIT/OFFSET without guaranteeing deterministic order.
    ///
    /// This is an optimization for queries with LIMIT but without ORDER BY.
    /// Since SQL doesn't guarantee order for LIMIT without ORDER BY, we can
    /// skip sorting and return rows in arbitrary order. This provides significant
    /// speedup by enabling true early termination.
    ///
    /// # Arguments
    /// * `where_expr` - Optional filter expression
    /// * `limit` - Maximum number of rows to return
    /// * `offset` - Number of rows to skip before returning
    ///
    /// # Returns
    /// A RowVec containing rows up to the limit (after offset), in arbitrary order
    fn collect_rows_with_limit_unordered(
        &self,
        where_expr: Option<&dyn Expression>,
        limit: usize,
        offset: usize,
    ) -> Result<RowVec> {
        // Default implementation: delegate to ordered version
        self.collect_rows_with_limit(where_expr, limit, offset)
    }

    /// `collect_rows_with_limit_unordered` reading the rows `access` finds,
    /// charging the statement's `deadline` per row read
    fn collect_access_rows_with_limit_unordered(
        &self,
        access: ScanAccess<'_>,
        where_expr: Option<&dyn Expression>,
        limit: usize,
        offset: usize,
        deadline: Deadline,
    ) -> Result<RowVec> {
        let _ = access;
        let rows = self.collect_rows_with_limit_unordered(where_expr, limit, offset)?;
        deadline.charge(DeadlineSite::StorageRead, rows.len())?;
        Ok(rows)
    }

    /// Collects rows for specific row IDs.
    ///
    /// Used by HNSW index search to fetch rows after approximate nearest neighbor lookup.
    /// The returned rows preserve the order of the input row_ids.
    fn collect_rows_by_ids(&self, _row_ids: &[i64]) -> Result<RowVec> {
        Err(Error::NotSupported(
            "collect_rows_by_ids not implemented".to_string(),
        ))
    }

    /// Closes the table handle
    ///
    /// The table's pending changes, the rows it claimed and a sealed
    /// table's pending deletions stay with its transaction, whose commit
    /// or rollback settles them.
    fn close(&mut self) -> Result<()>;

    /// Leaves the table's pending changes with its transaction
    ///
    /// The transaction's commit publishes them, with their WAL records, and
    /// makes them visible to other transactions; its rollback, or a rollback
    /// to an earlier savepoint, drops them.
    fn commit(&mut self) -> Result<()>;

    /// Leaves the table's pending changes with its transaction
    ///
    /// It undoes nothing: the changes, the rows it claimed and a sealed
    /// table's pending deletions stay, and the transaction's commit still
    /// writes them. The transaction's rollback undoes them and lets the
    /// rows go; until it ends, other transactions conflict on those rows.
    fn rollback(&mut self);

    /// Rolls back changes to a specific timestamp (for savepoint support)
    ///
    /// Discards all local changes with timestamps greater than the specified timestamp.
    /// This is used by ROLLBACK TO SAVEPOINT to partially undo transaction changes.
    ///
    /// # Arguments
    /// * `timestamp` - The write order to roll back to, from `last_write_order`
    fn rollback_to_timestamp(&self, timestamp: i64) {
        self.rollback_to_timestamp_with_pending(timestamp, &[]);
    }

    /// Roll back local versions while retaining sorted pending cold-row claims.
    fn rollback_to_timestamp_with_pending(&self, timestamp: i64, pending: &[i64]);

    /// Returns true if this table has uncommitted local changes
    ///
    /// This is used by the transaction to determine if the two-phase commit
    /// protocol needs to be executed.
    fn has_local_changes(&self) -> bool;

    /// Appends the `column` value and the id of every uncommitted row of
    /// this transaction that holds a value there, and adds the id of every
    /// row the transaction wrote, deleted ones included, to `written`. The
    /// transaction's version of a row is the truth about it, whatever key
    /// the shared index holds it under: a probe of the index inside the
    /// transaction takes these once, drops the written rows from what the
    /// index names, and adds the ones under the probed key.
    fn local_column_values(
        &self,
        column: usize,
        out: &mut Vec<(Value, i64)>,
        written: &mut crate::common::I64Set,
    ) {
        let _ = (column, out, written);
    }

    /// The publish epoch of the shared indexes, when this statement may read
    /// them as the whole truth of what it sees: no local changes (they join
    /// the indexes at commit), no snapshot older than the keys they hold (a
    /// commit moves a key out of them while the snapshot still sees the row
    /// under the old one), and no commit publishing right now (it updates the
    /// indexes before its versions are visible).
    ///
    /// A caller that walks an index on this answer asks again before it
    /// returns: a changed epoch means the walk may have missed a moved key.
    fn index_view_epoch(&self) -> Option<u64> {
        None
    }

    /// `index_view_epoch` for a probe whose rows are read through the
    /// statement's view and checked against the key again: the indexes name
    /// every row it sees under a key, maybe with rows it does not
    fn candidate_view_epoch(&self) -> Option<u64> {
        None
    }

    /// The committed store's publish epoch while no commit is publishing;
    /// equal values before and after a read mean no version was published
    /// in between. None when the table cannot tell
    fn publish_epoch_if_quiet(&self) -> Option<u64> {
        None
    }

    /// Whether this handle sees the newest committed state: no snapshot, and
    /// no statement view or one that sees every commit the table published.
    /// Holds for a read between two equal `publish_epoch_if_quiet` answers
    /// when asked after the first. False when the table cannot tell
    fn sees_newest(&self) -> bool {
        false
    }

    /// The commits complete now, taken before a read of this table that a
    /// read of the volumes follows. Every commit when the table cannot tell
    fn commit_cut(&self) -> CommitCut {
        CommitCut::every()
    }

    /// The publish epoch while the shared indexes hold the committed keys
    /// this handle sees: `publish_epoch_if_quiet` when `sees_newest` holds.
    /// The transaction's own writes are the caller's to merge. A probe made
    /// under it answers when the same epoch holds after it
    fn committed_index_epoch(&self) -> Option<u64> {
        None
    }

    /// `committed_index_epoch` for a probe whose rows are checked against
    /// the key again, as `candidate_view_epoch` is
    fn committed_candidate_epoch(&self) -> Option<u64> {
        None
    }

    /// Adds to `out`, after a probe of `index` for `key`, the rows a commit
    /// the statement's view does not see took out under that key, keeping
    /// `out` sorted and unique once it grows; false when the table cannot
    /// give them all, and the probe answers nothing
    fn add_removed_equal(&self, index: &dyn Index, key: &Value, out: &mut Vec<i64>) -> bool {
        let _ = (index, key, out);
        false
    }

    /// Runs `f` over the groups of a B-tree or primary-key index on
    /// `column`, in key order, while the table can answer for every visible
    /// row. None when there is no such index or the table cannot answer that
    /// way, and the caller scans instead.
    ///
    /// `max_rows` and `max_bytes` bound what a table holding volumes captures
    /// under the index lock; a table holding none walks its own index and
    /// ignores both. The bounds count payload, not the capacity the capture's
    /// buffers reserve, so the index lock covers a bounded amount of work but
    /// not a bounded allocation.
    ///
    /// What `f` builds is speculative: a None return means the walk cannot
    /// answer for this statement and the caller must discard it.
    fn walk_btree_groups(
        &self,
        column: &str,
        max_rows: usize,
        max_bytes: usize,
        f: &mut dyn FnMut(&Value, GroupIds<'_>) -> Result<bool>,
    ) -> Result<Option<()>> {
        let _ = (column, max_rows, max_bytes, f);
        Ok(None)
    }

    /// Returns the pending versions to be committed for WAL logging
    ///
    /// Returns a list of (row_id, row_data, is_deleted, txn_id) tuples representing
    /// all uncommitted changes in this table. This is called before commit()
    /// to capture changes for WAL persistence.
    ///
    /// # Returns
    /// Vec of (row_id, row_data, is_deleted, txn_id) tuples
    fn get_pending_versions(&self) -> Vec<(i64, Row, bool, i64)> {
        Vec::new() // Default implementation returns empty - override in concrete tables
    }

    // ---- Index Operations ----

    /// Creates an index on the table
    ///
    /// # Arguments
    /// * `name` - The name of the index
    /// * `columns` - The column names to include in the index
    /// * `is_unique` - Whether this is a unique index
    fn create_index(&self, name: &str, columns: &[&str], is_unique: bool) -> Result<()>;

    /// Creates an index on the table with a specific index type
    ///
    /// # Arguments
    /// * `name` - The name of the index
    /// * `columns` - The column names to include in the index
    /// * `is_unique` - Whether this is a unique index
    /// * `index_type` - Optional index type (Hash, BTree, Bitmap). If None, auto-selects based on column types.
    ///
    /// # Type-Based Index Selection (when index_type is None):
    /// - TEXT/JSON columns → Hash index (avoids O(strlen) comparisons)
    /// - BOOLEAN columns → Bitmap index (only 2 values, fast AND/OR)
    /// - INTEGER/FLOAT/TIMESTAMP columns → BTree index (supports range queries)
    fn create_index_with_type(
        &self,
        name: &str,
        columns: &[&str],
        is_unique: bool,
        index_type: Option<IndexType>,
    ) -> Result<()> {
        // Default implementation calls create_index (ignores index_type)
        let _ = index_type;
        self.create_index(name, columns, is_unique)
    }

    /// Creates an index as [`Self::create_index_with_type`] does, where the
    /// index `beside` may already cover the same column; the caller drops it
    fn create_index_beside(
        &self,
        name: &str,
        columns: &[&str],
        is_unique: bool,
        index_type: Option<IndexType>,
        beside: Option<&str>,
    ) -> Result<()> {
        let _ = (name, columns, is_unique, index_type, beside);
        Err(Error::NotSupported("create_index_beside".to_string()))
    }

    /// Creates an index as [`Self::create_index_beside`] does, handing
    /// `judge` the rows it was filled with, as (row id, key), before it is
    /// added; an error from `judge` leaves no index behind. A table that
    /// cannot hand its rows over is refused one over sealed rows, and
    /// otherwise creates it as [`Self::create_index`] or
    /// [`Self::create_index_beside`] does
    fn create_index_judged(
        &self,
        name: &str,
        columns: &[&str],
        is_unique: bool,
        index_type: Option<IndexType>,
        beside: Option<&str>,
        judge: &mut IndexJudge<'_>,
    ) -> Result<()> {
        judge.without_rows()?;
        match (index_type, beside) {
            (None, None) => self.create_index(name, columns, is_unique)?,
            _ => self.create_index_beside(name, columns, is_unique, index_type, beside)?,
        }
        judge.fill_made(self, name)
    }

    /// Creates an HNSW index with custom parameters
    ///
    /// # Arguments
    /// * `name` - The name of the index
    /// * `column` - The vector column to index
    /// * `is_unique` - Whether this is a unique index
    /// * `m` - Max connections per node per layer
    /// * `ef_construction` - Build-time beam width
    /// * `ef_search` - Search-time beam width
    /// * `metric` - Distance metric (L2, Cosine, InnerProduct)
    #[allow(clippy::too_many_arguments)]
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
        let _ = (
            name,
            column,
            is_unique,
            m,
            ef_construction,
            ef_search,
            metric,
        );
        Err(crate::core::Error::internal(
            "HNSW index not supported by this storage engine".to_string(),
        ))
    }

    /// Creates an HNSW index as [`Self::create_hnsw_index`] does, judged
    /// as [`Self::create_index_judged`] judges
    #[allow(clippy::too_many_arguments)]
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
        judge.without_rows()?;
        self.create_hnsw_index(
            name,
            column,
            is_unique,
            m,
            ef_construction,
            ef_search,
            metric,
        )?;
        judge.fill_made(self, name)
    }

    /// Refuses the unique index `name` when this transaction's own new rows
    /// break it against what the index holds now, as after a later fill
    fn check_local_rows_unique(&self, name: &str) -> Result<()> {
        let _ = name;
        Ok(())
    }

    /// Drops an index from the table
    ///
    /// # Arguments
    /// * `name` - The name of the index to drop
    fn drop_index(&self, name: &str) -> Result<()>;

    /// Creates a btree index on a column, named `custom_name` or after the
    /// table and the column
    fn create_btree_index(
        &self,
        column_name: &str,
        is_unique: bool,
        custom_name: Option<&str>,
    ) -> Result<()>;

    /// Creates a btree index as [`Self::create_btree_index`] does, judged
    /// as [`Self::create_index_judged`] judges
    fn create_btree_index_judged(
        &self,
        column_name: &str,
        is_unique: bool,
        custom_name: Option<&str>,
        judge: &mut IndexJudge<'_>,
    ) -> Result<()> {
        judge.without_rows()?;
        self.create_btree_index(column_name, is_unique, custom_name)
    }

    /// Checks if an index exists on a specific column
    ///
    /// # Arguments
    /// * `column_name` - The column to check for an index
    ///
    /// # Returns
    /// true if an index exists on the column, false otherwise
    fn has_index_on_column(&self, column_name: &str) -> bool {
        let _ = column_name;
        false // Default implementation - override in concrete tables
    }

    /// Gets the index on a specific column (if any exists)
    ///
    /// # Arguments
    /// * `column_name` - The column to get the index for
    ///
    /// # Returns
    /// Some(index) if an index exists on the column, None otherwise
    fn get_index_on_column(&self, column_name: &str) -> Option<std::sync::Arc<dyn Index>> {
        let _ = column_name;
        None // Default implementation - override in concrete tables
    }

    /// The indexes a volume's side file may serve for this table, by the
    /// identity the catalog issued to each: empty for a table without such
    /// indexes
    fn side_index_defs(&self) -> Vec<crate::storage::volume::side_index::SideIndexDef> {
        Vec::new()
    }

    /// The same definitions, into a buffer the caller keeps
    fn side_index_defs_into(
        &self,
        out: &mut Vec<crate::storage::volume::side_index::SideIndexDef>,
    ) {
        out.clear();
    }

    /// The same definitions handed to `each` one at a time, in no order,
    /// with no lock of the table held
    fn for_each_side_index_def(
        &self,
        each: &mut dyn FnMut(crate::storage::volume::side_index::SideIndexDef),
    ) {
        let _ = each;
    }

    /// Gives this transaction's local version of `row_id` a volume's copy
    /// of the row as the version it replaces, so the commit removes the old
    /// keys from the indexes that keep sealed rows and a failed commit puts
    /// them back. A table that holds volumes asks its hot store; a store
    /// that keeps no original takes the copy and drops it, and the undo of
    /// its commits has none to put back.
    fn mark_sealed_original(&mut self, row_id: i64, old_row: Row) -> Result<()> {
        let _ = (row_id, old_row);
        Ok(())
    }

    /// An index on `column_name` whose row ids cover every visible row of
    /// the table, so the executor may probe it by equality directly. A table
    /// that keeps part of its rows outside the index, or an HNSW index,
    /// which finds neighbours and no equal keys, returns None and the
    /// executor scans instead.
    fn lookup_index_on_column(&self, column_name: &str) -> Option<std::sync::Arc<dyn Index>> {
        self.get_index_on_column(column_name)
            .filter(|index| index.index_type() != IndexType::Hnsw)
    }

    /// Whether the table holds rows sealed out of its hot store
    fn has_sealed_rows(&self) -> bool {
        false
    }

    /// The row ids the B-tree index on `column` holds for `key` (an in-memory
    /// table also answers from a hash, bitmap or primary-key index), appended to
    /// `out` when the index covers every visible row and holds at most `max`
    /// of them for the key; an absent key is `Copied` with nothing appended.
    /// None when the table cannot answer this way for this statement: no
    /// such index, rows it cannot serve, a read the index cache refuses, or
    /// the index moving while the ids were taken. A caller building on
    /// earlier answers then joins another way from the start. A read that
    /// fails is the statement's error, not a None.
    ///
    /// `scratch` is the caller's, kept across its probes
    fn equality_candidates(
        &self,
        column: &str,
        key: &Value,
        max: usize,
        out: &mut Vec<i64>,
        scratch: &mut ProbeScratch,
    ) -> Result<Option<CappedEqual>> {
        let _ = (column, key, max, out, scratch);
        Ok(None)
    }

    /// `equality_candidates` for every key of `keys` under one capture of
    /// the table: at most `max` ids in all, sorted and distinct, or None
    /// and `out` as it was. A key is a value of each of `columns` in turn,
    /// `keys` the keys one after another; one with a NULL equals nothing
    /// and adds no id, and keys ending in a part of a key answer None. Keys
    /// of more than one column are asked of an index over exactly those
    /// columns. The ids are candidates: a caller reads each row and checks
    /// its values
    fn equality_candidates_in(
        &self,
        columns: &[&str],
        keys: &[Value],
        max: usize,
        out: &mut Vec<i64>,
        scratch: &mut ProbeScratch,
    ) -> Result<Option<CappedEqual>> {
        let _ = (columns, keys, max, out, scratch);
        Ok(None)
    }

    /// How many of `row_ids`, candidates `equality_candidates` gave for
    /// `key`, are rows this statement sees holding `key` in column `column`,
    /// counted up to `limit`. `epoch` is the `index_view_epoch` the caller
    /// read before taking the candidates and checks again after this call;
    /// with it the indexes are the whole truth and need not be read past
    fn count_equal_candidates(
        &self,
        row_ids: &[i64],
        column: usize,
        key: &Value,
        limit: usize,
        epoch: Option<u64>,
    ) -> Result<usize> {
        let _ = epoch;
        count_equal_by_reading(self, row_ids, column, key, limit)
    }

    /// Finds a conflicting row ID for a unique-key lookup.
    ///
    /// Volume-backed tables can override this to probe cold storage directly
    /// after the hot index path misses, avoiding a full table scan on upserts.
    fn find_unique_conflict_row_id(
        &self,
        _index_name: &str,
        _column_name: &str,
        _row_values: &[Value],
    ) -> Result<Option<i64>> {
        Ok(None)
    }

    /// The write conflict at `row_id`, a key an index holds for a row this
    /// statement cannot see: another transaction's open write, as its holder
    /// when the table knows it, or a row gone since
    fn unseen_row_conflict(&self, row_id: i64) -> Error {
        row_changed_unseen(&self.schema().table_name_lower, row_id)
    }

    /// Iterate unique non-PK indexes by reference, avoiding per-call String allocations.
    ///
    /// The callback receives each index, whose `column_ids` are its columns'
    /// schema positions.
    fn for_each_unique_non_pk_index(
        &self,
        f: &mut dyn FnMut(&dyn Index) -> Result<()>,
    ) -> Result<()>;

    /// Check if the table has any unique indexes that are NOT the PK column.
    /// Used as a fast bail-out to avoid allocating get_unique_indexes().
    fn has_unique_non_pk_indexes(&self) -> bool {
        false // Default: no
    }

    /// A count moved by each change that may change the unique indexes;
    /// None for a table that keeps none
    fn unique_generation(&self) -> Option<u64> {
        None
    }

    /// Acquire per-table upsert mutex for ON CONFLICT serialization.
    fn acquire_upsert_lock(&self) -> Option<Box<dyn std::any::Any>> {
        None
    }

    /// Gets an index by name
    ///
    /// # Arguments
    /// * `name` - The name of the index
    ///
    /// # Returns
    /// Some(index) if found, None otherwise
    fn get_index(&self, name: &str) -> Option<std::sync::Arc<dyn Index>> {
        let _ = name;
        None // Default implementation - override in concrete tables
    }

    /// Find the best multi-column index that matches a set of predicate columns.
    /// Returns the index if it covers a prefix of the given columns.
    /// For example, an index on (a, b, c) can be used for queries on (a), (a, b), or (a, b, c).
    ///
    /// # Arguments
    /// * `predicate_columns` - The columns used in WHERE clause predicates
    ///
    /// # Returns
    /// Some((index, matched_columns)) if found, None otherwise
    fn get_multi_column_index(
        &self,
        predicate_columns: &[&str],
    ) -> Option<(std::sync::Arc<dyn Index>, usize)> {
        let _ = predicate_columns;
        None // Default implementation - override in concrete tables
    }

    /// Gets the minimum value from an indexed column (O(1) or O(log n) instead of O(n) scan)
    ///
    /// # Arguments
    /// * `column_name` - The column to get the minimum value from
    ///
    /// # Returns
    /// Some(Value) if the column has an index with min/max support, None otherwise
    fn get_index_min_value(&self, column_name: &str) -> Option<Value> {
        let _ = column_name;
        None // Default implementation - override in concrete tables
    }

    /// Gets the maximum value from an indexed column (O(1) or O(log n) instead of O(n) scan)
    ///
    /// # Arguments
    /// * `column_name` - The column to get the maximum value from
    ///
    /// # Returns
    /// Some(Value) if the column has an index with min/max support, None otherwise
    fn get_index_max_value(&self, column_name: &str) -> Option<Value> {
        let _ = column_name;
        None // Default implementation - override in concrete tables
    }

    /// Gets the count of rows in the table (COUNT(*) pushdown optimization)
    ///
    /// This enables O(1) row counting instead of O(n) scan for `SELECT COUNT(*) FROM table`
    /// without WHERE clause.
    ///
    /// # Returns
    /// The number of visible rows in the table
    ///
    /// # Errors
    /// Returns a storage error if visible rows cannot be read.
    fn row_count(&self, deadline: Deadline) -> Result<usize> {
        let _ = deadline;
        Ok(0) // Default implementation - override in concrete tables
    }

    /// Fast O(1) row count hint for optimizer decisions
    ///
    /// Returns an upper bound estimate without expensive visibility checks.
    /// Use for cache eligibility and similar decisions where exact count isn't needed.
    fn row_count_hint(&self) -> usize {
        usize::MAX // Unknown cardinality, without loading table data
    }

    /// Fast O(1) exact row count for COUNT(*) queries
    ///
    /// Returns Some(count) if the fast path can be used (no local changes, sees all committed data),
    /// Returns None if the caller should fall back to the full row_count() method.
    ///
    /// This is different from row_count_hint() because it returns the EXACT count,
    /// not an estimate. It's designed for COUNT(*) without WHERE clause.
    fn fast_row_count(&self) -> Result<Option<usize>> {
        Ok(None)
    }

    /// Collects rows sorted by an indexed column with limit (ORDER BY + LIMIT pushdown)
    ///
    /// For queries like `SELECT * FROM table ORDER BY col LIMIT 10`, this uses the
    /// index to get rows in sorted order, stopping after the limit is reached.
    /// This is O(limit) instead of O(n log n) for full sort.
    ///
    /// # Arguments
    /// * `column_name` - The indexed column to order by
    /// * `ascending` - True for ASC, false for DESC
    /// * `nulls_first` - Whether the column's NULLs come before its values
    /// * `limit` - Maximum number of rows to return
    /// * `offset` - Number of rows to skip
    /// * `needed` - The columns a row decoded from a volume reads, the others
    ///   typed NULLs; every column when None
    ///
    /// # Returns
    /// Some(RowVec) if the column has an index, None otherwise
    #[allow(clippy::too_many_arguments)]
    fn collect_rows_ordered_by_index(
        &self,
        column_name: &str,
        ascending: bool,
        nulls_first: bool,
        limit: usize,
        offset: usize,
        needed: Option<&[bool]>,
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        let _ = (column_name, ascending, nulls_first, limit, offset, needed);
        let _ = deadline;
        Ok(None) // Default implementation - override in concrete tables
    }

    /// Up to `limit` rows past `offset` in the order of `keys`, each a column
    /// and whether its NULLs come before its values, all ascending or all
    /// descending, read by walking the index whose leading columns they are.
    /// None when the table cannot read them so, which leaves them to a sort.
    /// The walk charges `deadline` as it goes and, once it has passed, stops
    /// and fails with `QueryCancelled` after letting the index go
    fn collect_rows_ordered_by_index_keys(
        &self,
        keys: &[(&str, bool)],
        ascending: bool,
        (limit, offset): (usize, usize),
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        let _ = (keys, ascending, limit, offset, deadline);
        Ok(None)
    }

    /// The index walk `index_plan::top_k_walk` picks for a top-k read of
    /// `column_name` under `where_expr`; None when no index walks it
    fn top_k_walk(&self, where_expr: &dyn Expression, column_name: &str) -> Option<IndexPlan> {
        let _ = (where_expr, column_name);
        None
    }

    /// The first `limit` rows after `offset` in the order of `column_name`,
    /// NULLs first when `nulls_first`, with `where_expr` applied, from a
    /// table that can find them without reading every row, its hot rows by
    /// `walk`. `needed` marks the columns the statement reads as
    /// `scan_needed` takes them; a column not marked may come back as a
    /// typed NULL. None when the table cannot answer in that order and the
    /// caller must sort a full scan; with `walked_only`, None too where hot
    /// rows are left that `walk` cannot read and would be read whole.
    #[allow(clippy::too_many_arguments)]
    fn scan_top_k(
        &self,
        walk: Option<&IndexPlan>,
        walked_only: bool,
        where_expr: Option<&dyn Expression>,
        column_name: &str,
        ascending: bool,
        nulls_first: bool,
        limit: usize,
        offset: usize,
        needed: Option<&[bool]>,
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        let _ = (
            walk,
            walked_only,
            where_expr,
            column_name,
            ascending,
            nulls_first,
            limit,
            offset,
            needed,
            deadline,
        );
        Ok(None)
    }

    /// Keyset pagination optimization for PRIMARY KEY columns
    ///
    /// For queries like `WHERE id > X ORDER BY id LIMIT Y`, this uses the PK's
    /// natural ordering to start iteration from X and return only Y rows.
    /// This provides O(limit) complexity instead of O(n) for full table scans.
    ///
    /// # Arguments
    /// * `start_after` - For `id > X` (exclusive bound)
    /// * `start_from` - For `id >= X` (inclusive bound)
    /// * `ascending` - True for ASC, false for DESC
    /// * `limit` - Maximum number of rows to return
    ///
    /// # Returns
    /// Some(RowVec) if the table has an INTEGER PRIMARY KEY, None otherwise
    fn collect_rows_pk_keyset(
        &self,
        start_after: Option<i64>,
        start_from: Option<i64>,
        ascending: bool,
        limit: usize,
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        let _ = (start_after, start_from, ascending, limit, deadline);
        Ok(None) // Default implementation - override in concrete tables
    }

    /// Collects rows grouped by an indexed partition column (PARTITION BY optimization)
    ///
    /// For window functions with `PARTITION BY col` where col is indexed, this uses the
    /// index to iterate through unique values and collect rows already grouped by partition.
    /// This avoids O(n) hash-based grouping in window function execution.
    ///
    /// # Arguments
    /// * `column_name` - The indexed column to partition by
    /// * `needed` - The columns a row decoded from a volume reads, the others
    ///   typed NULLs; every column when None
    ///
    /// # Returns
    /// Some(Vec<(Value, RowVec)>) where each tuple is (partition_value, rows_in_partition)
    /// Returns None if the column has no index
    fn collect_rows_grouped_by_partition(
        &self,
        column_name: &str,
        needed: Option<&[bool]>,
        deadline: Deadline,
    ) -> Result<Option<Vec<(Value, RowVec)>>> {
        let _ = (column_name, needed, deadline);
        Ok(None) // Default implementation - override in concrete tables
    }

    /// Get distinct partition values from an indexed column.
    /// Used for LIMIT pushdown in window functions - allows fetching partitions one at a time.
    ///
    /// # Arguments
    /// * `column_name` - The indexed column to get partition values from
    ///
    /// # Returns
    /// `Some(Vec<Value>)` with distinct values, or None if column has no index
    fn get_partition_values(
        &self,
        column_name: &str,
        deadline: Deadline,
    ) -> Result<Option<Vec<Value>>> {
        let _ = (column_name, deadline);
        Ok(None) // Default implementation - override in concrete tables
    }

    /// Get the count of distinct non-null values from an indexed column.
    /// Used for COUNT(DISTINCT col) optimization without cloning all values.
    ///
    /// # Arguments
    /// * `column_name` - The indexed column to count distinct values from
    ///
    /// # Returns
    /// Some(count) excluding NULL values, or None if column has no index
    fn get_partition_count(&self, column_name: &str, deadline: Deadline) -> Result<Option<usize>> {
        let _ = (column_name, deadline);
        Ok(None) // Default implementation - override in concrete tables
    }

    /// Get rows for a specific partition value.
    /// Used for LIMIT pushdown in window functions - fetches only one partition at a time.
    ///
    /// # Arguments
    /// * `column_name` - The indexed column
    /// * `partition_value` - The specific partition value to fetch rows for
    /// * `deadline` - The statement's deadline, charged a run of rows at a time
    ///
    /// # Returns
    /// Some(RowVec) with rows matching the partition value, or None if column has no index
    fn get_rows_for_partition_value(
        &self,
        column_name: &str,
        partition_value: &Value,
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        let _ = (column_name, partition_value, deadline);
        Ok(None) // Default implementation - override in concrete tables
    }

    /// Fetch rows by their row IDs with an optional filter.
    ///
    /// # Arguments
    /// * `row_ids` - The row IDs to fetch
    /// * `filter` - Filter expression to apply to fetched rows
    /// * `deadline` - The statement's deadline, charged a run of ids at a time
    ///
    /// # Returns
    /// RowVec of (row_id, Row) pairs for visible, non-deleted rows that pass the filter
    fn fetch_rows_by_ids(
        &self,
        row_ids: &[i64],
        filter: &dyn Expression,
        deadline: Deadline,
    ) -> Result<RowVec> {
        let mut results = RowVec::with_capacity(row_ids.len());
        self.fetch_rows_by_ids_into(row_ids, filter, &mut results, deadline)?;
        Ok(results)
    }

    /// Fetch rows into a reusable RowVec buffer
    fn fetch_rows_by_ids_into(
        &self,
        row_ids: &[i64],
        filter: &dyn Expression,
        buffer: &mut RowVec,
        deadline: Deadline,
    ) -> Result<()> {
        let _ = (row_ids, filter, buffer, deadline);
        // Default implementation does nothing
        Ok(())
    }

    /// The row of smallest id among those `asks` names, whole but for the
    /// columns `needed` does not mark, which may be a NULL
    fn first_row_past(
        &self,
        asks: &KeyPast,
        needed: Option<&[bool]>,
        deadline: Deadline,
    ) -> Result<Option<(i64, Row)>> {
        let _ = needed;
        let filter = asks.key_filter(self.schema());
        let plan = self.index_plan(&filter);
        let access = plan.as_ref().map_or(ScanAccess::Seq, ScanAccess::Index);
        let rows = self.collect_access_rows(access, Some(&filter), deadline)?;
        asks.first_of(rows, deadline)
    }

    // ---- Additional Column Operations ----

    /// Renames a column in the table
    ///
    /// # Arguments
    /// * `old_name` - Current column name
    /// * `new_name` - New column name
    fn rename_column(&mut self, old_name: &str, new_name: &str) -> Result<()>;

    // ---- Query Operations ----

    /// Executes a SELECT query on the table
    ///
    /// # Arguments
    /// * `columns` - Column names to include in the result
    /// * `expr` - Optional filter expression
    ///
    /// # Returns
    /// A QueryResult with the matching rows
    fn select(
        &self,
        columns: &[&str],
        expr: Option<&dyn Expression>,
    ) -> Result<Box<dyn QueryResult>>;

    /// Every row as it stood at `point`, every column in the table's order.
    /// `authority` collects the rows whose hot chain decides them at the
    /// point, a delete included. Fails when the table no longer holds what
    /// the point needs
    fn rows_at(
        &self,
        _point: &ReadPoint,
        _authority: Option<&mut KeySet<i64>>,
        _deadline: Deadline,
    ) -> Result<RowVec> {
        Err(Error::internal("this table keeps no history"))
    }

    /// Whether the table still holds everything `point` needs: asked again
    /// once a read at the point has read everything
    fn check_history(&self, _point: &ReadPoint) -> Result<()> {
        Err(Error::internal("this table keeps no history"))
    }

    // ---- Zone Map Operations (Statistics for Segment Pruning) ----

    /// Sets the zone maps for this table
    ///
    /// Zone maps contain min/max statistics per segment, enabling the query
    /// executor to skip entire segments when predicates fall outside the range.
    /// This is typically called by ANALYZE.
    ///
    /// # Arguments
    /// * `zone_maps` - The zone map statistics for the table
    fn set_zone_maps(&self, _zone_maps: crate::storage::mvcc::zonemap::TableZoneMap) {
        // Default implementation does nothing - override in concrete tables
    }

    /// Gets the zone maps for this table
    ///
    /// Returns None if zone maps have not been built (ANALYZE not run)
    /// Uses Arc to avoid expensive cloning on high QPS workloads
    fn get_zone_maps(&self) -> Option<std::sync::Arc<crate::storage::mvcc::zonemap::TableZoneMap>> {
        None // Default implementation - override in concrete tables
    }

    // ---- Deferred Aggregation Methods ----
    // These methods enable aggregation pushdown to avoid full row materialization.
    // For `SELECT SUM(col) FROM table`, we can compute SUM directly from arena data
    // without cloning any rows.

    /// Compute SUM of a column without materializing rows (deferred aggregation)
    ///
    /// Returns the exact sum, which SUM and AVG read their result from.
    /// Returns None if the optimization is not available.
    ///
    /// # Arguments
    /// * `col_idx` - Column index to sum
    fn sum_column(
        &self,
        _col_idx: usize,
        _deadline: Deadline,
    ) -> Result<Option<crate::core::SumAccumulator>> {
        Ok(None) // Default implementation - override in concrete tables
    }

    /// Compute AVG of a column without materializing rows (deferred aggregation)
    ///
    /// Returns the exact sum, which AVG divides by its count.
    /// Returns None if the optimization is not available.
    ///
    /// # Arguments
    /// * `col_idx` - Column index to average
    fn avg_column(
        &self,
        _col_idx: usize,
        deadline: Deadline,
    ) -> Result<Option<crate::core::SumAccumulator>> {
        // Default: use sum_column if available
        self.sum_column(_col_idx, deadline)
    }

    /// Compute MIN of a column without materializing rows (deferred aggregation)
    ///
    /// Returns the minimum value, or None if no non-NULL values exist.
    /// Returns None for the outer Option if the optimization is not available.
    ///
    /// # Arguments
    /// * `col_idx` - Column index to find minimum
    fn min_column(&self, _col_idx: usize, _deadline: Deadline) -> Result<Option<Option<Value>>> {
        Ok(None) // Default implementation - override in concrete tables
    }

    /// Compute MAX of a column without materializing rows (deferred aggregation)
    ///
    /// Returns the maximum value, or None if no non-NULL values exist.
    /// Returns None for the outer Option if the optimization is not available.
    ///
    /// # Arguments
    /// * `col_idx` - Column index to find maximum
    fn max_column(&self, _col_idx: usize, _deadline: Deadline) -> Result<Option<Option<Value>>> {
        Ok(None) // Default implementation - override in concrete tables
    }

    /// The groups of `aggregates`, each an operation and what it reads, over the
    /// rows `filter` passes, by `keys`: none for the one group of an
    /// aggregation without GROUP BY. None when the table cannot answer and
    /// the rows are read instead
    fn compute_grouped_aggregates(
        &self,
        _keys: &[GroupBy],
        _aggregates: &[AggregateCall],
        _filter: Option<&dyn Expression>,
        _deadline: Deadline,
    ) -> Result<Option<GroupedAggregates>> {
        Ok(None) // Default: not supported
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Verify trait is object-safe
    fn _assert_object_safe(_: &dyn Table) {}

    /// The rows of a key are gone through within the deadline, and the one
    /// of smallest id is the answer in whatever order they come
    #[test]
    #[cfg(feature = "test-failpoints")]
    fn the_first_of_a_keys_rows_is_looked_for_within_the_deadline() {
        use crate::common::deadline::CHARGE_BEAT;
        use crate::common::failpoints::{an_hour_away, keep_deadlines, pass_deadline_at_here};
        let _guard = crate::storage::failpoints::guard();
        let time = chrono::DateTime::from_timestamp_nanos;
        let asks = KeyPast {
            key: (0, 1),
            past: (1, time(100)),
            began: 1,
        };
        let first = || {
            let mut rows = RowVec::new();
            rows.extend((1..=CHARGE_BEAT as i64).rev().map(|id| {
                let values = vec![Value::Integer(1), Value::Timestamp(time(id))];
                (id, Row::from_values(values))
            }));
            asks.first_of(rows, an_hour_away())
        };
        pass_deadline_at_here(DeadlineSite::StorageRead);
        let stopped = first();
        keep_deadlines();
        assert_eq!(stopped, Err(Error::QueryCancelled));
        assert_eq!(first().unwrap().map(|(id, _)| id), Some(101));
    }

    // ScanPlan Display tests

    #[test]
    fn test_seq_scan_display_without_filter() {
        let plan = ScanPlan::SeqScan {
            table: "users".to_string(),
            filter: None,
        };
        let display = format!("{}", plan);
        assert_eq!(display, "Seq Scan on users");
    }

    #[test]
    fn test_seq_scan_display_with_filter() {
        let plan = ScanPlan::SeqScan {
            table: "orders".to_string(),
            filter: Some("amount > 100".to_string()),
        };
        let display = format!("{}", plan);
        assert!(display.contains("Seq Scan on orders"));
        assert!(display.contains("Filter: amount > 100"));
    }

    #[test]
    fn test_parallel_seq_scan_display_without_filter() {
        let plan = ScanPlan::ParallelSeqScan {
            table: "products".to_string(),
            filter: None,
            workers: 4,
        };
        let display = format!("{}", plan);
        assert_eq!(display, "Parallel Seq Scan on products (workers=4)");
    }

    #[test]
    fn test_parallel_seq_scan_display_with_filter() {
        let plan = ScanPlan::ParallelSeqScan {
            table: "items".to_string(),
            filter: Some("price < 50".to_string()),
            workers: 8,
        };
        let display = format!("{}", plan);
        assert!(display.contains("Parallel Seq Scan on items (workers=8)"));
        assert!(display.contains("Filter: price < 50"));
    }

    #[test]
    fn test_scan_plan_debug() {
        let plan = ScanPlan::SeqScan {
            table: "test".to_string(),
            filter: Some("x > 1".to_string()),
        };
        let debug = format!("{:?}", plan);
        assert!(debug.contains("SeqScan"));
        assert!(debug.contains("test"));
    }

    #[test]
    fn test_parallel_seq_scan_single_worker() {
        let plan = ScanPlan::ParallelSeqScan {
            table: "small".to_string(),
            filter: None,
            workers: 1,
        };
        let display = format!("{}", plan);
        assert_eq!(display, "Parallel Seq Scan on small (workers=1)");
    }
}
