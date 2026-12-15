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

//! Execution Result Types
//!
//! This module provides result types for SQL query execution.

use crate::common::CompactArc;
use crate::common::{HashedMap, KeyHasher, KeyMap};
use crate::core::{Result, Row, RowVec, Value};
use crate::storage::traits::QueryResult;

use super::expression::{ExecuteContext, ExprVM, Program, RowFilter};
use super::projection::Projection;
use crate::common::deadline::{Deadline, DeadlineSite};

pub(crate) fn discard_rows(result: &mut dyn QueryResult) -> Result<()> {
    while result.next() {}
    result.last_error().map_or(Ok(()), Err)
}

/// Execution result for DML operations (INSERT, UPDATE, DELETE)
///
/// This result type tracks the number of rows affected and the last insert ID
/// for auto-increment columns.
///
/// OPTIMIZATION: Uses static empty values for columns and empty_row to avoid
/// allocations on every DML operation (was causing 40K+ allocations per benchmark).
pub struct ExecResult {
    /// Number of rows affected
    affected: i64,
    /// Of those, the rows an UPDATE changed
    changed: i64,
}

/// Static empty columns for ExecResult (avoids Vec allocation)
static EMPTY_COLUMNS: &[String] = &[];

/// Static empty row for ExecResult (avoids Row allocation)
static EMPTY_ROW: std::sync::OnceLock<Row> = std::sync::OnceLock::new();

#[inline]
fn get_empty_row() -> &'static Row {
    EMPTY_ROW.get_or_init(Row::new)
}

impl ExecResult {
    /// Create a new execution result
    #[inline]
    pub fn new(rows_affected: i64) -> Self {
        Self {
            affected: rows_affected,
            changed: rows_affected,
        }
    }

    /// An UPDATE's result: the rows it matched, of which it changed `changed`
    #[inline]
    pub fn with_rows_changed(rows_affected: i64, changed: i64) -> Self {
        Self {
            changed,
            ..Self::new(rows_affected)
        }
    }

    /// Create an empty result (for DDL statements)
    #[inline]
    pub fn empty() -> Self {
        Self::new(0)
    }

    /// Create a result with just rows affected
    #[inline]
    pub fn with_rows_affected(rows_affected: i64) -> Self {
        Self::new(rows_affected)
    }
}

impl QueryResult for ExecResult {
    fn columns(&self) -> &[String] {
        EMPTY_COLUMNS
    }

    fn next(&mut self) -> bool {
        // DML results have no rows
        false
    }

    fn row(&self) -> &Row {
        get_empty_row()
    }

    fn close(&mut self) -> Result<()> {
        Ok(())
    }

    fn rows_affected(&self) -> i64 {
        self.affected
    }

    fn rows_changed(&self) -> i64 {
        self.changed
    }
}

/// Memory-based result for SELECT queries
///
/// This result type stores all rows in memory, suitable for
/// small to medium result sets.
/// Storage for result rows - either owned (pooled) or shared via Arc
enum RowStorage {
    /// Owned rows - pooled, returns to thread-local cache on drop
    Owned(RowVec),
    /// Shared rows from cache - read-only, clone on take
    Shared(CompactArc<Vec<Row>>),
}

impl RowStorage {
    #[inline]
    fn len(&self) -> usize {
        match self {
            RowStorage::Owned(rv) => rv.len(),
            RowStorage::Shared(rows) => rows.len(),
        }
    }

    #[inline]
    fn get(&self, index: usize) -> Option<&Row> {
        match self {
            RowStorage::Owned(rv) => rv.get(index).map(|(_, row)| row),
            RowStorage::Shared(rows) => rows.get(index),
        }
    }

    #[inline]
    fn take(&mut self, index: usize) -> Row {
        match self {
            RowStorage::Owned(rv) => std::mem::take(&mut rv[index].1),
            // For shared storage, we must clone since we can't take ownership
            RowStorage::Shared(rows) => rows[index].clone(),
        }
    }
}

pub struct ExecutorResult {
    /// Column names (Arc for zero-copy sharing with API layer)
    columns: CompactArc<Vec<String>>,
    /// Result rows - either owned or shared
    rows: RowStorage,
    /// Cached row count to avoid repeated match in next()
    len: usize,
    /// Current row index (None before first next())
    current_index: Option<usize>,
    /// Whether the result is closed
    closed: bool,
    /// Rows affected (0 for SELECT)
    affected: i64,
    /// The call's deadline, charged each row, for rows read ahead for it
    deadline: Deadline,
    /// The rows stopped at their deadline
    cancelled: bool,
}

impl ExecutorResult {
    /// Create a new memory result with columns and pooled rows
    pub fn new(columns: Vec<String>, rows: RowVec) -> Self {
        let len = rows.len();
        Self {
            columns: CompactArc::new(columns),
            rows: RowStorage::Owned(rows),
            len,
            current_index: None,
            closed: false,
            affected: 0,
            deadline: Deadline::NONE,
            cancelled: false,
        }
    }

    /// Create a new memory result with Arc columns (zero-copy)
    pub fn with_arc_columns(columns: CompactArc<Vec<String>>, rows: RowVec) -> Self {
        let len = rows.len();
        Self {
            columns,
            rows: RowStorage::Owned(rows),
            len,
            current_index: None,
            closed: false,
            affected: 0,
            deadline: Deadline::NONE,
            cancelled: false,
        }
    }

    /// Create a new memory result with Arc columns and shared rows (zero-copy for both)
    pub fn with_arc_columns_shared_rows(
        columns: CompactArc<Vec<String>>,
        rows: CompactArc<Vec<Row>>,
    ) -> Self {
        let len = rows.len();
        Self {
            columns,
            rows: RowStorage::Shared(rows),
            len,
            current_index: None,
            closed: false,
            affected: 0,
            deadline: Deadline::NONE,
            cancelled: false,
        }
    }

    /// Create with columns only (no rows yet)
    pub fn with_columns(columns: Vec<String>) -> Self {
        Self::new(columns, RowVec::new())
    }

    /// Stop the rows with a cancel error once `deadline` has passed, as the
    /// read they came from would
    pub(crate) fn with_deadline(mut self, deadline: Deadline) -> Self {
        self.deadline = deadline;
        self
    }

    /// No more rows: those given within a charge's beat still end at the
    /// deadline
    #[cold]
    #[inline(never)]
    fn end(&mut self) -> bool {
        self.closed = true;
        self.cancelled = self.deadline.check().is_err();
        false
    }
}

impl QueryResult for ExecutorResult {
    fn columns(&self) -> &[String] {
        &self.columns
    }

    fn columns_arc(&self) -> Option<CompactArc<Vec<String>>> {
        Some(CompactArc::clone(&self.columns))
    }

    #[inline]
    fn next(&mut self) -> bool {
        if self.closed {
            return false;
        }

        let next_index = match self.current_index {
            None => 0,
            Some(i) => i + 1,
        };

        if next_index < self.len {
            if self.deadline.charge(DeadlineSite::Result, 1).is_err() {
                self.cancelled = true;
                self.closed = true;
                return false;
            }
            self.current_index = Some(next_index);
            true
        } else {
            self.end()
        }
    }

    fn row(&self) -> &Row {
        match self.current_index {
            Some(i) => self
                .rows
                .get(i)
                .expect("row() called without successful next()"),
            _ => panic!("row() called without successful next()"),
        }
    }

    fn take_row(&mut self) -> Row {
        match self.current_index {
            Some(i) if i < self.rows.len() => self.rows.take(i),
            _ => panic!("take_row() called without successful next()"),
        }
    }

    fn close(&mut self) -> Result<()> {
        self.closed = true;
        Ok(())
    }

    fn last_error(&mut self) -> Option<crate::core::Error> {
        self.cancelled.then_some(crate::core::Error::QueryCancelled)
    }

    fn rows_affected(&self) -> i64 {
        self.affected
    }

    fn exact_len(&self) -> Option<usize> {
        self.current_index.is_none().then_some(self.len)
    }

    fn try_into_arc_rows(&mut self) -> Option<CompactArc<Vec<Row>>> {
        // Take ownership of rows and return as Arc
        let rows = std::mem::replace(&mut self.rows, RowStorage::Owned(RowVec::new()));
        self.closed = true; // Mark as consumed
        match rows {
            RowStorage::Owned(mut rv) => Some(CompactArc::new(rv.drain_rows().collect())),
            RowStorage::Shared(arc) => Some(arc),
        }
    }
}

/// The rows `held`, already read from `inner`, then the rest of `inner`
pub(crate) struct PrefixedResult {
    /// The rows read ahead, charged to the call's deadline as they are
    /// given; dropped once given or closed
    held: Option<ExecutorResult>,
    inner: Box<dyn QueryResult>,
    deadline: Deadline,
    /// Closed, exhausted, or stopped at the deadline: no more rows
    closed: bool,
    cancelled: bool,
    /// `inner`'s estimate before the rows were read ahead
    estimate: Option<usize>,
}

impl PrefixedResult {
    pub(crate) fn new(
        held: RowVec,
        inner: Box<dyn QueryResult>,
        estimate: Option<usize>,
        deadline: Deadline,
    ) -> Self {
        // The rows' columns are `inner`'s, never asked of `held`
        static NO_COLUMNS: std::sync::OnceLock<CompactArc<Vec<String>>> =
            std::sync::OnceLock::new();
        let columns = NO_COLUMNS.get_or_init(|| CompactArc::new(Vec::new()));
        let held = ExecutorResult::with_arc_columns(CompactArc::clone(columns), held);
        Self {
            held: Some(held.with_deadline(deadline)),
            inner,
            deadline,
            closed: false,
            cancelled: false,
            estimate,
        }
    }
}

impl QueryResult for PrefixedResult {
    fn columns(&self) -> &[String] {
        self.inner.columns()
    }

    fn columns_arc(&self) -> Option<CompactArc<Vec<String>>> {
        self.inner.columns_arc()
    }

    fn next(&mut self) -> bool {
        if self.closed {
            return false;
        }
        if let Some(held) = &mut self.held {
            if held.next() {
                return true;
            }
            self.cancelled = held.cancelled;
            self.closed = self.cancelled;
            self.held = None;
            if self.cancelled {
                return false;
            }
        }
        if self.inner.next() {
            if self.deadline.charge(DeadlineSite::Result, 1).is_ok() {
                return true;
            }
            self.cancelled = true;
        } else {
            self.cancelled = self.deadline.check().is_err();
        }
        self.closed = true;
        false
    }

    fn row(&self) -> &Row {
        match &self.held {
            Some(held) => held.row(),
            None => self.inner.row(),
        }
    }

    fn take_row(&mut self) -> Row {
        match &mut self.held {
            Some(held) => held.take_row(),
            None => self.inner.take_row(),
        }
    }

    fn close(&mut self) -> Result<()> {
        self.closed = true;
        self.held = None;
        self.inner.close()
    }

    fn estimated_count(&self) -> Option<usize> {
        self.estimate
    }

    fn last_error(&mut self) -> Option<crate::core::Error> {
        match self.cancelled {
            true => Some(crate::core::Error::QueryCancelled),
            false => self.inner.last_error(),
        }
    }
}

/// The rows of a cached answer that `filter` keeps, judged as they are
/// read: a reader that stops early judges no row past its last
pub(crate) struct NarrowedResult {
    columns: CompactArc<Vec<String>>,
    rows: CompactArc<Vec<Row>>,
    filter: Program,
    vm: ExprVM,
    /// The next row to judge
    next: usize,
    /// The row given
    current: Option<usize>,
    /// The rows kept, once every row was judged: given by position
    kept: Option<Vec<usize>>,
    /// The call's deadline, charged each row judged or given and checked at
    /// the end
    deadline: Deadline,
    /// Closed, or stopped at an error: no more rows
    closed: bool,
    error: Option<crate::core::Error>,
}

impl NarrowedResult {
    /// The `rows` that `filter`, compiled over their columns, keeps, shown
    /// as `columns`
    pub(crate) fn new(
        columns: CompactArc<Vec<String>>,
        rows: CompactArc<Vec<Row>>,
        filter: Program,
        deadline: Deadline,
    ) -> Self {
        Self {
            columns,
            rows,
            filter,
            vm: ExprVM::new(),
            next: 0,
            current: None,
            kept: None,
            deadline,
            closed: false,
            error: None,
        }
    }

    /// Every row judged before one is given: a reader of them all is told of
    /// the filter's error, or of the deadline, here
    pub(crate) fn judged(mut self) -> Result<Self> {
        let mut kept = Vec::new();
        while self.next() {
            kept.push(self.next - 1);
        }
        if let Some(error) = self.error.take() {
            return Err(error);
        }
        self.kept = Some(kept);
        self.next = 0;
        self.closed = false;
        Ok(self)
    }

    fn stop(&mut self, error: crate::core::Error) -> bool {
        self.error = Some(error);
        self.closed = true;
        false
    }
}

impl QueryResult for NarrowedResult {
    fn columns(&self) -> &[String] {
        &self.columns
    }

    fn columns_arc(&self) -> Option<CompactArc<Vec<String>>> {
        Some(CompactArc::clone(&self.columns))
    }

    fn next(&mut self) -> bool {
        self.current = None;
        if self.closed {
            return false;
        }
        if let Some(&at) = self.kept.as_ref().and_then(|kept| kept.get(self.next)) {
            if let Err(error) = self.deadline.charge(DeadlineSite::Result, 1) {
                return self.stop(error);
            }
            self.next += 1;
            self.current = Some(at);
            return true;
        }
        while self.kept.is_none() && self.next < self.rows.len() {
            if let Err(error) = self.deadline.charge(DeadlineSite::Result, 1) {
                return self.stop(error);
            }
            let row = &self.rows[self.next];
            self.next += 1;
            match self
                .vm
                .execute_bool_checked(&self.filter, &ExecuteContext::new(row))
            {
                Ok(true) => {
                    self.current = Some(self.next - 1);
                    return true;
                }
                Ok(false) => {}
                Err(error) => return self.stop(error),
            }
        }
        self.closed = true;
        match self.deadline.check() {
            Ok(()) => false,
            Err(error) => self.stop(error),
        }
    }

    fn row(&self) -> &Row {
        match self.current {
            Some(i) => &self.rows[i],
            None => panic!("row() called without successful next()"),
        }
    }

    fn close(&mut self) -> Result<()> {
        self.closed = true;
        Ok(())
    }

    fn last_error(&mut self) -> Option<crate::core::Error> {
        self.error.take()
    }
}

/// Filtered result that applies a WHERE clause to an underlying result
///
/// This struct owns a pre-compiled RowFilter, avoiding per-row compilation.
/// The filter is compiled once during construction and reused for every row.
pub struct FilteredResult {
    /// Underlying result
    inner: Box<dyn QueryResult>,
    /// Pre-compiled row filter (thread-safe, reusable)
    filter: RowFilter,
    /// Current row (cached after filter passes)
    current_row: Option<Row>,
    /// Columns cached
    columns: Vec<String>,
    /// Pending error from filter evaluation (e.g. invalid REGEXP pattern)
    pending_error: Option<crate::core::Error>,
}

// SAFETY: FilteredResult is Send because all fields are Send:
// - Box<dyn QueryResult> is Send (trait bound)
// - RowFilter is Send+Sync (uses Arc internally)
// - Option<Row> and Vec<String> are Send
unsafe impl Send for FilteredResult {}

impl FilteredResult {
    /// Create from a pre-built RowFilter
    ///
    /// Use this when you have a RowFilter that was constructed with specific
    /// context (e.g., with_context for correlated subqueries).
    pub fn from_filter(inner: Box<dyn QueryResult>, filter: RowFilter) -> Self {
        let columns = inner.columns().to_vec();
        Self {
            inner,
            filter,
            current_row: None,
            columns,
            pending_error: None,
        }
    }
}

impl QueryResult for FilteredResult {
    fn columns(&self) -> &[String] {
        &self.columns
    }

    fn next(&mut self) -> bool {
        // Keep advancing until we find a row that passes the filter
        while self.inner.next() {
            let row = self.inner.row();
            // Use checked filter to propagate runtime errors (e.g. invalid REGEXP)
            match self.filter.matches_checked(row) {
                Ok(true) => {
                    self.current_row = Some(self.inner.take_row());
                    return true;
                }
                Ok(false) => continue,
                Err(e) => {
                    self.pending_error = Some(e);
                    self.current_row = None;
                    return false;
                }
            }
        }
        self.current_row = None;
        false
    }

    fn row(&self) -> &Row {
        self.current_row
            .as_ref()
            .expect("row() called without successful next()")
    }

    fn take_row(&mut self) -> Row {
        self.current_row
            .take()
            .expect("take_row() called without successful next()")
    }

    fn close(&mut self) -> Result<()> {
        self.inner.close()
    }

    fn rows_affected(&self) -> i64 {
        self.inner.rows_affected()
    }

    fn rows_changed(&self) -> i64 {
        self.inner.rows_changed()
    }

    fn last_error(&mut self) -> Option<crate::core::Error> {
        // Return own error first, then check inner for nested FilteredResult chains
        self.pending_error
            .take()
            .or_else(|| self.inner.last_error())
    }
}

/// A streaming SELECT list over another result, see `Projection`
pub struct ProjectionResult {
    inner: Box<dyn QueryResult>,
    projection: Projection,
    vm: super::expression::ExprVM,
    /// The output row, its storage kept across rows while no caller takes it
    current_row: Row,
    output_columns: Vec<String>,
    /// The statement's parameters and transaction, for the programs
    params: Option<crate::common::CompactArc<crate::ParamVec>>,
    transaction_id: Option<u64>,
    /// Pending error from a program, reported by `last_error`
    pending_error: Option<crate::core::Error>,
    /// The output is the input's first columns, written as `prefix_row`
    /// writes them
    prefix: bool,
}

impl ProjectionResult {
    /// `projection` of `inner`'s rows, its output named `output_columns`
    pub(crate) fn new(
        inner: Box<dyn QueryResult>,
        projection: Projection,
        output_columns: Vec<String>,
    ) -> Self {
        let prefix = projection
            .column_indices()
            .is_some_and(|columns| columns.iter().enumerate().all(|(i, &c)| i == c));
        Self {
            prefix,
            current_row: Row::with_capacity(projection.width()),
            inner,
            projection,
            vm: super::expression::ExprVM::new(),
            output_columns,
            params: None,
            transaction_id: None,
            pending_error: None,
        }
    }

    /// The programs bound to `ctx`'s parameters and run in its transaction
    pub(crate) fn with_context(mut self, ctx: &super::context::ExecutionContext) -> Self {
        self.projection.bind(ctx.params());
        self.params = (!ctx.params().is_empty()).then(|| ctx.params_arc().clone());
        self.transaction_id = ctx.transaction_id();
        self
    }
}

impl QueryResult for ProjectionResult {
    fn columns(&self) -> &[String] {
        &self.output_columns
    }

    fn next(&mut self) -> bool {
        use super::expression::ExecuteContext;

        if self.inner.next() {
            if self.prefix {
                prefix_row(
                    &mut *self.inner,
                    self.projection.width(),
                    &mut self.current_row,
                );
                return true;
            }
            let source_row = self.inner.row();
            // Storage comes back only after a caller took the last row
            self.current_row.reserve_inline(self.projection.width());
            self.current_row.clear_inline();
            let params = self.params.as_ref().map_or(&[][..], |params| &params[..]);
            let exec = ExecuteContext::new(source_row).with_run(params, self.transaction_id, None);
            if let Err(e) = self
                .projection
                .project_into(&mut self.vm, &exec, &mut self.current_row)
            {
                self.pending_error = Some(e);
                return false;
            }
            true
        } else {
            false
        }
    }

    fn row(&self) -> &Row {
        &self.current_row
    }

    fn take_row(&mut self) -> Row {
        // Don't pre-allocate here - let next() do lazy initialization
        // This eliminates one allocation per row when the caller drops the row
        std::mem::take(&mut self.current_row)
    }

    fn close(&mut self) -> Result<()> {
        self.inner.close()
    }

    fn rows_affected(&self) -> i64 {
        0
    }

    fn last_error(&mut self) -> Option<crate::core::Error> {
        self.pending_error
            .take()
            .or_else(|| self.inner.last_error())
    }
}

/// Limited result that applies LIMIT and OFFSET to an underlying result
pub struct LimitedResult {
    /// Underlying result
    inner: Box<dyn QueryResult>,
    /// Maximum number of rows to return
    limit: Option<usize>,
    /// Number of rows to skip
    offset: usize,
    /// Number of rows returned so far
    returned_count: usize,
    /// Whether we've skipped the offset rows
    offset_applied: bool,
    /// Columns cached
    columns: Vec<String>,
}

impl LimitedResult {
    /// Create a new limited result
    pub fn new(inner: Box<dyn QueryResult>, limit: Option<usize>, offset: usize) -> Self {
        let columns = inner.columns().to_vec();
        Self {
            inner,
            limit,
            offset,
            returned_count: 0,
            offset_applied: false,
            columns,
        }
    }

    /// Create with just a limit
    pub fn with_limit(inner: Box<dyn QueryResult>, limit: usize) -> Self {
        Self::new(inner, Some(limit), 0)
    }

    /// Create with just an offset
    pub fn with_offset(inner: Box<dyn QueryResult>, offset: usize) -> Self {
        Self::new(inner, None, offset)
    }
}

impl QueryResult for LimitedResult {
    fn exact_len(&self) -> Option<usize> {
        if self.offset_applied || self.returned_count > 0 {
            return None;
        }
        let inner = self.inner.exact_len()?.saturating_sub(self.offset);
        Some(self.limit.map_or(inner, |limit| inner.min(limit)))
    }

    fn columns(&self) -> &[String] {
        &self.columns
    }

    fn next(&mut self) -> bool {
        // Apply offset first (skip rows)
        if !self.offset_applied {
            for _ in 0..self.offset {
                if !self.inner.next() {
                    self.offset_applied = true;
                    return false;
                }
            }
            self.offset_applied = true;
        }

        // Check limit
        if let Some(limit) = self.limit
            && self.returned_count >= limit
        {
            return false;
        }

        // Get next row
        if self.inner.next() {
            self.returned_count += 1;
            true
        } else {
            false
        }
    }

    fn row(&self) -> &Row {
        self.inner.row()
    }

    fn take_row(&mut self) -> Row {
        self.inner.take_row()
    }

    fn close(&mut self) -> Result<()> {
        self.inner.close()
    }

    fn rows_affected(&self) -> i64 {
        self.inner.rows_affected()
    }

    fn rows_changed(&self) -> i64 {
        self.inner.rows_changed()
    }

    fn last_error(&mut self) -> Option<crate::core::Error> {
        self.inner.last_error()
    }
}

/// Ordered result that sorts rows by ORDER BY expressions
pub struct OrderedResult {
    /// Materialized and sorted rows
    inner: ExecutorResult,
}

/// Order specification for radix sort
#[derive(Clone, Copy)]
pub struct RadixOrderSpec {
    /// Column index to sort by
    pub col_idx: usize,
    /// Whether to sort ascending
    pub ascending: bool,
    /// NULLS FIRST/LAST specification
    /// None = default (NULLS LAST for ASC, NULLS FIRST for DESC)
    /// Some(true) = NULLS FIRST
    /// Some(false) = NULLS LAST
    pub nulls_first: Option<bool>,
}

impl OrderedResult {
    /// Create a new ordered result by materializing and sorting the inner result
    pub fn new<F>(mut inner: Box<dyn QueryResult>, compare: F, deadline: Deadline) -> Result<Self>
    where
        F: Fn(&Row, &Row) -> std::cmp::Ordering,
    {
        let columns = inner.columns().to_vec();

        // Materialize all rows into RowVec
        let mut rows = RowVec::new();
        let mut idx = 0i64;
        while inner.next() {
            deadline.charge(DeadlineSite::Sort, 1)?;
            rows.push((idx, inner.take_row()));
            idx += 1;
        }
        if let Some(err) = inner.last_error() {
            return Err(err);
        }

        // Sort rows, a tie kept in the order the rows came
        deadline.charge(DeadlineSite::Sort, rows.len())?;
        rows.sort_by(|(_, a), (_, b)| compare(a, b));
        // A sort runs to its end; a deadline it outlasted fails it after
        deadline.check()?;

        // Create memory result
        let memory_result = ExecutorResult::new(columns, rows);

        Ok(Self {
            inner: memory_result,
        })
    }

    /// Create an ordered result using radix sort for integer columns
    ///
    /// This is O(n) instead of O(n log n) for comparison-based sort.
    /// For 10K rows, this can be 2-5x faster. For 1M rows, 5-20x faster.
    ///
    /// # Arguments
    /// * `inner` - Source result to materialize and sort
    /// * `order_specs` - Column indices and sort directions (must be integer columns)
    /// * `fallback_compare` - Fallback comparison function if radix sort fails
    pub fn new_radix<F>(
        mut inner: Box<dyn QueryResult>,
        order_specs: &[RadixOrderSpec],
        fallback_compare: F,
        deadline: Deadline,
    ) -> Result<Self>
    where
        F: Fn(&Row, &Row) -> std::cmp::Ordering,
    {
        let columns = inner.columns().to_vec();

        // Materialize all rows into RowVec
        let mut rows = RowVec::new();
        let mut idx = 0i64;
        while inner.next() {
            deadline.charge(DeadlineSite::Sort, 1)?;
            rows.push((idx, inner.take_row()));
            idx += 1;
        }
        if let Some(err) = inner.last_error() {
            return Err(err);
        }
        deadline.charge(DeadlineSite::Sort, rows.len())?;

        // Try radix sort for single integer column (most common case)
        if order_specs.len() == 1 {
            let spec = &order_specs[0];
            let nulls_first = crate::core::value::nulls_first(spec.ascending, spec.nulls_first);
            if Self::try_radix_sort_single_int(&mut rows, spec.col_idx, spec.ascending, nulls_first)
            {
                deadline.check()?;
                return Ok(Self {
                    inner: ExecutorResult::new(columns, rows),
                });
            }
        }

        // Try radix sort for multiple integer columns
        if order_specs.len() <= 4 && Self::try_radix_sort_multi_int(&mut rows, order_specs) {
            deadline.check()?;
            return Ok(Self {
                inner: ExecutorResult::new(columns, rows),
            });
        }

        // Fallback to comparison sort (use sort_unstable_by for better performance)
        rows.sort_by(|(_, a), (_, b)| fallback_compare(a, b));
        deadline.check()?;

        Ok(Self {
            inner: ExecutorResult::new(columns, rows),
        })
    }

    /// Try to sort by a single integer column using radix sort
    /// Returns true if successful, false if column is not all integers
    fn try_radix_sort_single_int(
        rows: &mut RowVec,
        col_idx: usize,
        ascending: bool,
        nulls_first: bool,
    ) -> bool {
        // Check if all values in this column are integers
        for (_, row) in rows.iter() {
            match row.get(col_idx) {
                Some(Value::Integer(_)) => continue,
                Some(Value::Null(_)) => continue, // NULLs are OK, we handle them
                _ => return false,                // Non-integer found
            }
        }

        // NULL rows are set apart: a sentinel key would collide with real
        // i64::MIN/MAX values
        let mut nulls = RowVec::new();
        let mut non_nulls = RowVec::with_capacity(rows.len());
        for pair in rows.drain(..) {
            let is_null = pair.1.get(col_idx).map(|v| v.is_null()).unwrap_or(true);
            if is_null {
                nulls.push(pair);
            } else {
                non_nulls.push(pair);
            }
        }

        // radsort handles negative numbers correctly; for descending we
        // apply the monotone-decreasing map -i - 1 (radix is ascending
        // only)
        if ascending {
            radsort::sort_by_key(&mut non_nulls, |(_, row)| match row.get(col_idx) {
                Some(Value::Integer(i)) => *i,
                _ => 0,
            });
        } else {
            radsort::sort_by_key(&mut non_nulls, |(_, row)| match row.get(col_idx) {
                Some(Value::Integer(i)) => i.wrapping_neg().wrapping_sub(1),
                _ => 0,
            });
        }

        if nulls_first {
            rows.extend(nulls);
            rows.extend(non_nulls);
        } else {
            rows.extend(non_nulls);
            rows.extend(nulls);
        }

        true
    }

    /// Try to sort by multiple integer columns using radix sort
    /// This uses a composite key approach for up to 4 columns
    fn try_radix_sort_multi_int(rows: &mut RowVec, order_specs: &[RadixOrderSpec]) -> bool {
        // First verify all columns are integers
        for (_, row) in rows.iter() {
            for spec in order_specs {
                match row.get(spec.col_idx) {
                    Some(Value::Integer(_)) => continue,
                    // NULLs need a placement the composite sentinel keys
                    // cannot express; the comparison sort places them
                    Some(Value::Null(_)) => return false,
                    _ => return false,
                }
            }
        }

        // For multi-column sort, we need to sort in reverse order of priority
        // (least significant column first, most significant last)
        // This is stable, so later sorts preserve order from earlier ones
        for spec in order_specs.iter().rev() {
            if spec.ascending {
                radsort::sort_by_key(rows, |(_, row)| match row.get(spec.col_idx) {
                    Some(Value::Integer(i)) => *i,
                    _ => i64::MIN,
                });
            } else {
                radsort::sort_by_key(rows, |(_, row)| match row.get(spec.col_idx) {
                    Some(Value::Integer(i)) => i.wrapping_neg().wrapping_sub(1),
                    _ => i64::MAX,
                });
            }
        }

        true
    }
}

impl QueryResult for OrderedResult {
    fn columns(&self) -> &[String] {
        self.inner.columns()
    }

    fn next(&mut self) -> bool {
        self.inner.next()
    }

    fn row(&self) -> &Row {
        self.inner.row()
    }

    fn take_row(&mut self) -> Row {
        self.inner.take_row()
    }

    fn close(&mut self) -> Result<()> {
        self.inner.close()
    }

    fn rows_affected(&self) -> i64 {
        0
    }
}

/// A row in the top-N heap, ordered by the sort's compare, then by its tie:
/// its row id, or the order it was pushed in
struct HeapRow<F: Fn(&Row, &Row) -> std::cmp::Ordering> {
    row: Row,
    tie: i64,
    compare: std::sync::Arc<F>,
}

impl<F: Fn(&Row, &Row) -> std::cmp::Ordering> PartialEq for HeapRow<F> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}

impl<F: Fn(&Row, &Row) -> std::cmp::Ordering> Eq for HeapRow<F> {}

impl<F: Fn(&Row, &Row) -> std::cmp::Ordering> PartialOrd for HeapRow<F> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl<F: Fn(&Row, &Row) -> std::cmp::Ordering> Ord for HeapRow<F> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // The worst row kept is the heap's top, the one a better row
        // replaces: of rows that compare equal, the one of the highest tie
        (self.compare)(&self.row, &other.row).then(self.tie.cmp(&other.tie))
    }
}

/// Every path that chooses the rows an ORDER BY with a LIMIT or OFFSET
/// keeps. Each notes, under test-failpoints, that it chose them, for the
/// equivalence test against the whole sort, and for an EXPLAIN ANALYZE run
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum OrderLimitPath {
    /// `TopNResult` over the statement's rows, keys read from columns
    TopN,
    /// The statement's sort over keys an evaluator computes per row
    ComputedKeys,
    /// Nearest vectors by distance, through HNSW or by brute force
    VectorSearch,
    /// An index nested loop join sorting its joined rows itself
    JoinIndexSort,
    /// A CTE grouped for a join, cut to the rows the main ORDER BY keeps
    CteOrderLimitPushdown,
    /// A prepared statement's rows read in the order of an index or the key
    PreparedIndexOrdered,
    /// A prepared statement's key rows read from the WHERE's lower bound
    PreparedKeyset,
    /// A prepared statement's rows read by the table's top-k scan
    PreparedTopK,
    /// A prepared statement's top-N over source rows, keys being columns
    PreparedTopRows,
    /// A prepared statement's top-N over computed keys, items computed after
    PreparedProjectFirst,
    /// A prepared subquery block keeping the rows its ORDER BY LIMIT keeps
    PreparedBlockCut,
    /// A prepared statement's rows read in the order of several columns, by
    /// walking the index they lead
    PreparedIndexKeys,
    /// A prepared subquery call's rows read by the table's top-k scan
    PreparedBlockTopK,
}

impl OrderLimitPath {
    #[inline]
    pub(crate) fn taken(self) {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::order_limit_path_taken(self as usize);
        super::path_trace::note("order_limit", self.name());
    }

    pub(crate) const fn name(self) -> &'static str {
        match self {
            OrderLimitPath::TopN => "top_n",
            OrderLimitPath::ComputedKeys => "computed_keys",
            OrderLimitPath::VectorSearch => "vector_search",
            OrderLimitPath::JoinIndexSort => "join_index_sort",
            OrderLimitPath::CteOrderLimitPushdown => "cte_order_limit_pushdown",
            OrderLimitPath::PreparedIndexOrdered => "prepared_index_ordered",
            OrderLimitPath::PreparedKeyset => "prepared_keyset",
            OrderLimitPath::PreparedTopK => "prepared_top_k",
            OrderLimitPath::PreparedTopRows => "prepared_top_rows",
            OrderLimitPath::PreparedProjectFirst => "prepared_project_first",
            OrderLimitPath::PreparedBlockCut => "prepared_block_cut",
            OrderLimitPath::PreparedIndexKeys => "prepared_index_keys",
            OrderLimitPath::PreparedBlockTopK => "prepared_block_top_k",
        }
    }
}

#[cfg(any(test, feature = "test-failpoints"))]
impl OrderLimitPath {
    pub(crate) const ALL: [OrderLimitPath; 13] = [
        OrderLimitPath::TopN,
        OrderLimitPath::ComputedKeys,
        OrderLimitPath::VectorSearch,
        OrderLimitPath::JoinIndexSort,
        OrderLimitPath::CteOrderLimitPushdown,
        OrderLimitPath::PreparedIndexOrdered,
        OrderLimitPath::PreparedKeyset,
        OrderLimitPath::PreparedTopK,
        OrderLimitPath::PreparedTopRows,
        OrderLimitPath::PreparedProjectFirst,
        OrderLimitPath::PreparedBlockCut,
        OrderLimitPath::PreparedIndexKeys,
        OrderLimitPath::PreparedBlockTopK,
    ];
}

/// The first `limit + offset` rows by `compare` of the rows pushed, in a
/// bounded max-heap: a row only replaces a worse one, so of rows that
/// compare equal those of the lowest ties are kept, and come out in that
/// order. A row pushed by [`Self::push`] ties by the order it was pushed
/// in; one pushed by [`Self::push_at`], by the tie it is given
pub(crate) struct TopN<F: Fn(&Row, &Row) -> std::cmp::Ordering> {
    heap: std::collections::BinaryHeap<HeapRow<F>>,
    compare: std::sync::Arc<F>,
    capacity: usize,
    offset: usize,
    pushed: i64,
}

impl<F: Fn(&Row, &Row) -> std::cmp::Ordering> TopN<F> {
    pub(crate) fn new(compare: F, limit: usize, offset: usize) -> Self {
        let capacity = limit.saturating_add(offset);
        Self {
            // The capacity saturates for an unbounded LIMIT; the heap grows on demand
            heap: std::collections::BinaryHeap::with_capacity(capacity.saturating_add(1).min(4096)),
            compare: std::sync::Arc::new(compare),
            capacity,
            offset,
            pushed: 0,
        }
    }

    /// Whether `push` would keep `row`
    #[inline]
    pub(crate) fn admits(&self, row: &Row) -> bool {
        self.admits_at(row, self.pushed.saturating_add(1))
    }

    /// Whether `push_at` would keep `row` of `tie`
    #[inline]
    pub(crate) fn admits_at(&self, row: &Row, tie: i64) -> bool {
        self.heap.len() < self.capacity
            || self.heap.peek().is_some_and(|worst| {
                (self.compare)(row, &worst.row).then(tie.cmp(&worst.tie))
                    == std::cmp::Ordering::Less
            })
    }

    /// Offers `row`; gives back the row the heap does not keep, `row` or
    /// the one it replaced, so its storage can serve the next row
    pub(crate) fn push(&mut self, row: Row) -> Option<Row> {
        self.pushed += 1;
        self.push_at(row, self.pushed)
    }

    /// [`Self::push`] for a row that ties by `tie`, its row id
    pub(crate) fn push_at(&mut self, row: Row, tie: i64) -> Option<Row> {
        if self.heap.len() < self.capacity {
            self.heap.push(HeapRow {
                row,
                tie,
                compare: std::sync::Arc::clone(&self.compare),
            });
            return None;
        }
        match self.heap.peek_mut() {
            // Replaced in place: one sift-down on drop
            Some(mut worst)
                if (self.compare)(&row, &worst.row).then(tie.cmp(&worst.tie))
                    == std::cmp::Ordering::Less =>
            {
                worst.tie = tie;
                Some(std::mem::replace(&mut worst.row, row))
            }
            _ => Some(row),
        }
    }

    /// The rows kept past the offset, in order
    pub(crate) fn into_rows(self) -> Vec<Row> {
        let sorted = self.heap.into_sorted_vec();
        let mut rows: Vec<Row> = sorted.into_iter().map(|hr| hr.row).collect();
        if self.offset >= rows.len() {
            rows.clear();
        } else {
            rows.drain(..self.offset);
        }
        rows
    }

    /// [`Self::into_rows`], each row numbered by its place
    pub(crate) fn into_row_vec(self) -> RowVec {
        self.into_rows()
            .into_iter()
            .enumerate()
            .map(|(i, row)| (i as i64, row))
            .collect()
    }
}

/// Top-N result using a bounded heap for ORDER BY + LIMIT optimization
///
/// This is O(n log k) instead of O(n log n) for full sort, where k = limit.
/// For large datasets with small limits (e.g., 1M rows, LIMIT 10), this can be 5-50x faster.
pub struct TopNResult {
    /// Materialized top-N rows
    inner: ExecutorResult,
}

impl TopNResult {
    /// Create a new top-N result using BinaryHeap for bounded sorting
    ///
    /// Uses a max-heap of size k (limit + offset) to efficiently find top-k elements.
    /// Only keeps k rows in memory at any time, making it memory-efficient for small limits.
    ///
    /// # Arguments
    /// * `inner` - Source result to process
    /// * `compare` - Comparison function for ordering (returns Less if a should come before b)
    /// * `limit` - Maximum number of rows to return
    /// * `offset` - Number of rows to skip (we need limit + offset rows in heap)
    pub fn new<F>(
        mut inner: Box<dyn QueryResult>,
        compare: F,
        limit: usize,
        offset: usize,
        deadline: Deadline,
    ) -> Result<Self>
    where
        F: Fn(&Row, &Row) -> std::cmp::Ordering + Clone,
    {
        let columns = inner.columns().to_vec();

        // If no limit, fall back to empty result
        if limit.saturating_add(offset) == 0 {
            return Ok(Self {
                inner: ExecutorResult::new(columns, RowVec::new()),
            });
        }

        let mut top = TopN::new(compare, limit, offset);
        while inner.next() {
            deadline.charge(DeadlineSite::Sort, 1)?;
            top.push(inner.take_row());
        }
        if let Some(err) = inner.last_error() {
            return Err(err);
        }
        let rows = top.into_row_vec();
        deadline.check()?;

        Ok(Self {
            inner: ExecutorResult::new(columns, rows),
        })
    }
}

impl QueryResult for TopNResult {
    fn columns(&self) -> &[String] {
        self.inner.columns()
    }

    fn next(&mut self) -> bool {
        self.inner.next()
    }

    fn row(&self) -> &Row {
        self.inner.row()
    }

    fn take_row(&mut self) -> Row {
        self.inner.take_row()
    }

    fn close(&mut self) -> Result<()> {
        self.inner.close()
    }

    fn rows_affected(&self) -> i64 {
        0
    }
}

/// The paths that answer a DISTINCT
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DistinctPath {
    /// `DistinctResult` over the statement's rows
    Rows,
    /// The distinct values the table keeps for the one column
    Values,
    /// The runner keeping each new row as its scan reads it, for an output
    /// that asks a block
    Scan,
    /// The groups of the GROUP BY of the selected columns, which takes the
    /// grouped reads
    Grouped,
}

impl DistinctPath {
    #[inline]
    pub(crate) fn taken(self) {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::distinct_path_taken(self as usize);
        super::path_trace::note("distinct", self.name());
    }

    pub(crate) const fn name(self) -> &'static str {
        match self {
            DistinctPath::Rows => "rows",
            DistinctPath::Values => "values",
            DistinctPath::Scan => "scan",
            DistinctPath::Grouped => "grouped",
        }
    }
}

#[cfg(any(test, feature = "test-failpoints"))]
impl DistinctPath {
    pub(crate) const ALL: [DistinctPath; 4] = [
        DistinctPath::Rows,
        DistinctPath::Values,
        DistinctPath::Scan,
        DistinctPath::Grouped,
    ];
}

/// The rows a DISTINCT has passed, by the values of their first columns: the
/// one rule of which rows DISTINCT keeps, the first of each in the order read
pub(crate) struct DistinctRows {
    /// Number of columns to consider for distinctness
    /// (may be less than total columns when ORDER BY adds extra columns)
    distinct_column_count: usize,
    /// Seen rows for deduplication: hash -> list of row values (for collision handling)
    /// We only store the distinct columns, not the full row
    seen: HashedMap<Vec<Vec<Value>>>,
}

impl DistinctRows {
    pub(crate) fn new(distinct_column_count: usize) -> Self {
        Self {
            distinct_column_count,
            seen: HashedMap::default(),
        }
    }

    /// Whether `row` is the first row with its values, kept as seen if so
    pub(crate) fn is_new(&mut self, row: &Row) -> bool {
        use std::hash::{Hash, Hasher};
        let mut hasher = KeyHasher::default();
        for value in row.iter().take(self.distinct_column_count) {
            value.hash(&mut hasher);
        }
        let hash = hasher.finish();
        // Compare by reference so duplicate rows allocate nothing
        let prefix_len = row.len().min(self.distinct_column_count);
        let is_dup = self.seen.get(&hash).is_some_and(|seen_rows| {
            seen_rows.iter().any(|seen| {
                seen.len() == prefix_len
                    && seen
                        .iter()
                        .zip(row.iter().take(self.distinct_column_count))
                        .all(|(a, b)| a == b)
            })
        });
        if !is_dup {
            let values = row
                .iter()
                .take(self.distinct_column_count)
                .cloned()
                .collect();
            self.seen.entry(hash).or_default().push(values);
        }
        !is_dup
    }
}

/// Streaming distinct result that removes duplicate rows on-the-fly
///
/// This streams rows and only stores seen row values for deduplication. This enables:
/// - Early termination with LIMIT (no need to scan all rows)
/// - Lower latency to first row
/// - Streaming output
pub struct DistinctResult {
    /// Underlying result source
    inner: Box<dyn QueryResult>,
    /// Columns from inner result
    columns: Vec<String>,
    /// The rows passed so far
    seen: DistinctRows,
    /// Current row (stored for row() method)
    current_row: Row,
    /// Whether we have a valid current row
    has_current: bool,
}

impl DistinctResult {
    /// Create a new streaming distinct result
    pub fn new(inner: Box<dyn QueryResult>) -> Self {
        Self::with_column_count(inner, None)
    }

    /// Create a distinct result that only considers the first `distinct_columns` columns
    /// for uniqueness comparison. This is used when ORDER BY references columns not in SELECT.
    ///
    /// For example: SELECT DISTINCT a FROM t ORDER BY b
    /// - The result has columns [a, b] for sorting
    /// - But distinctness should only compare column `[a]`
    pub fn with_column_count(inner: Box<dyn QueryResult>, distinct_columns: Option<usize>) -> Self {
        let columns = inner.columns().to_vec();
        let distinct_column_count = distinct_columns.unwrap_or(columns.len());
        DistinctPath::Rows.taken();

        Self {
            inner,
            columns,
            seen: DistinctRows::new(distinct_column_count),
            current_row: Row::new(),
            has_current: false,
        }
    }
}

impl QueryResult for DistinctResult {
    fn columns(&self) -> &[String] {
        &self.columns
    }

    fn next(&mut self) -> bool {
        // Keep getting rows until we find a non-duplicate
        while self.inner.next() {
            if self.seen.is_new(self.inner.row()) {
                // New unique row found - take ownership
                self.current_row = self.inner.take_row();
                self.has_current = true;
                return true;
            }
            // Duplicate - continue to next row
        }

        // No more rows
        self.has_current = false;
        false
    }

    fn row(&self) -> &Row {
        &self.current_row
    }

    fn take_row(&mut self) -> Row {
        self.has_current = false;
        std::mem::take(&mut self.current_row)
    }

    fn close(&mut self) -> Result<()> {
        self.inner.close()
    }

    fn rows_affected(&self) -> i64 {
        0
    }

    fn last_error(&mut self) -> Option<crate::core::Error> {
        self.inner.last_error()
    }
}

/// DISTINCT ON result — keeps only the first row per unique combination
/// of the specified key columns. Uses hash-based deduplication so the input
/// does not need to be sorted by the key columns (ORDER BY controls which
/// row is "first" because the input stream preserves ORDER BY order).
/// Memory usage is O(groups) where groups is the number of unique key
/// combinations, not total rows.
pub struct DistinctOnResult {
    inner: Box<dyn QueryResult>,
    columns: Vec<String>,
    /// Column indices that form the DISTINCT ON key
    key_indices: Vec<usize>,
    /// Seen keys: hash -> list of key values (for collision handling)
    seen: HashedMap<Vec<Vec<Value>>>,
    current_row: Row,
    has_current: bool,
}

impl DistinctOnResult {
    pub fn new(inner: Box<dyn QueryResult>, key_indices: Vec<usize>) -> Self {
        let columns = inner.columns().to_vec();
        Self {
            inner,
            columns,
            key_indices,
            seen: HashedMap::default(),
            current_row: Row::new(),
            has_current: false,
        }
    }

    fn extract_key(&self, row: &Row) -> Vec<Value> {
        self.key_indices
            .iter()
            .map(|&i| row.get(i).cloned().unwrap_or_else(Value::null_unknown))
            .collect()
    }

    fn hash_key_from_row(&self, row: &Row) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = KeyHasher::default();
        for &i in &self.key_indices {
            match row.get(i) {
                Some(v) => v.hash(&mut hasher),
                None => Value::null_unknown().hash(&mut hasher),
            }
        }
        hasher.finish()
    }

    /// Reference comparison against a stored key, matching extract_key's
    /// null_unknown fallback for missing indices
    fn row_matches_key(&self, row: &Row, key: &[Value]) -> bool {
        key.len() == self.key_indices.len()
            && self
                .key_indices
                .iter()
                .zip(key.iter())
                .all(|(&i, kv)| match row.get(i) {
                    Some(v) => v == kv,
                    None => Value::null_unknown() == *kv,
                })
    }
}

impl QueryResult for DistinctOnResult {
    fn columns(&self) -> &[String] {
        &self.columns
    }

    fn next(&mut self) -> bool {
        while self.inner.next() {
            let row = self.inner.row();
            let hash = self.hash_key_from_row(row);

            // Compare by reference so duplicate rows allocate nothing
            let is_dup = if let Some(seen_keys) = self.seen.get(&hash) {
                seen_keys.iter().any(|k| self.row_matches_key(row, k))
            } else {
                false
            };

            if is_dup {
                continue; // already emitted a row for this group
            }

            self.current_row = self.inner.take_row();
            let key = self.extract_key(&self.current_row);
            self.seen.entry(hash).or_default().push(key);
            self.has_current = true;
            return true;
        }
        self.has_current = false;
        false
    }

    fn row(&self) -> &Row {
        &self.current_row
    }

    fn take_row(&mut self) -> Row {
        self.has_current = false;
        std::mem::take(&mut self.current_row)
    }

    fn close(&mut self) -> Result<()> {
        self.seen.clear();
        self.inner.close()
    }

    fn rows_affected(&self) -> i64 {
        0
    }

    fn last_error(&mut self) -> Option<crate::core::Error> {
        self.inner.last_error()
    }
}

/// Aliased result that renames columns
pub struct AliasedResult {
    /// Underlying result
    inner: Box<dyn QueryResult>,
    /// Cached aliased columns
    aliased_columns: Vec<String>,
}

impl AliasedResult {
    /// Create a new aliased result
    pub fn new(inner: Box<dyn QueryResult>, aliases: KeyMap<String, String>) -> Self {
        let original_columns = inner.columns().to_vec();
        let aliased_columns = original_columns
            .iter()
            .map(|col| {
                // Find if this column has an alias (reverse lookup)
                for (alias, original) in &aliases {
                    if col == original {
                        return alias.clone();
                    }
                }
                col.clone()
            })
            .collect();

        Self {
            inner,
            aliased_columns,
        }
    }

    /// `inner` with its columns named `columns`, by position
    pub fn renamed(inner: Box<dyn QueryResult>, columns: Vec<String>) -> Self {
        Self {
            inner,
            aliased_columns: columns,
        }
    }
}

impl QueryResult for AliasedResult {
    fn columns(&self) -> &[String] {
        &self.aliased_columns
    }

    fn next(&mut self) -> bool {
        self.inner.next()
    }

    fn row(&self) -> &Row {
        self.inner.row()
    }

    fn take_row(&mut self) -> Row {
        self.inner.take_row()
    }

    fn close(&mut self) -> Result<()> {
        self.inner.close()
    }

    fn rows_affected(&self) -> i64 {
        self.inner.rows_affected()
    }

    fn rows_changed(&self) -> i64 {
        self.inner.rows_changed()
    }

    fn last_error(&mut self) -> Option<crate::core::Error> {
        self.inner.last_error()
    }

    fn try_into_arc_rows(&mut self) -> Option<CompactArc<Vec<Row>>> {
        self.inner.try_into_arc_rows()
    }

    fn estimated_count(&self) -> Option<usize> {
        self.inner.estimated_count()
    }

    fn exact_len(&self) -> Option<usize> {
        self.inner.exact_len()
    }
}

/// The first `keep` values of `inner`'s current row, written as `out`. An
/// owned row at most twice as wide is taken and cut in place: a caller
/// keeping the rows keeps at most twice their values. A shared, a wider
/// or a shorter row has its prefix copied into `out`'s own storage, kept
/// across the rows a caller reads in place
fn prefix_row(inner: &mut dyn QueryResult, keep: usize, out: &mut Row) {
    let row = inner.row();
    if !row.is_shared() && row.len() >= keep && row.len() <= keep.saturating_mul(2) {
        let mut row = inner.take_row();
        row.truncate(keep);
        *out = row;
        return;
    }
    out.reserve_inline(keep);
    out.clear_inline();
    let row = inner.row();
    for i in 0..keep {
        out.push_inline(row.get(i).cloned().unwrap_or(Value::null_unknown()));
    }
}

/// Projected result that removes extra columns (e.g., ORDER BY columns not in SELECT)
///
/// This result type projects rows to only include the first N columns,
/// removing any extra columns that were added for sorting purposes.
pub struct ProjectedResult {
    inner: Box<dyn QueryResult>,
    /// Number of columns to keep
    keep_columns: usize,
    /// Cached projected columns
    projected_columns: Vec<String>,
    /// Cached projected row
    current_row: Row,
}

impl ProjectedResult {
    /// Create a new projected result
    pub fn new(inner: Box<dyn QueryResult>, keep_columns: usize) -> Self {
        let projected_columns: Vec<String> =
            inner.columns().iter().take(keep_columns).cloned().collect();

        // Pre-allocate Inline storage - no Arc overhead for intermediate results
        Self {
            inner,
            keep_columns,
            projected_columns,
            current_row: Row::with_capacity(keep_columns),
        }
    }
}

impl QueryResult for ProjectedResult {
    fn columns(&self) -> &[String] {
        &self.projected_columns
    }

    fn next(&mut self) -> bool {
        if self.inner.next() {
            prefix_row(&mut *self.inner, self.keep_columns, &mut self.current_row);
            true
        } else {
            false
        }
    }

    fn row(&self) -> &Row {
        &self.current_row
    }

    fn take_row(&mut self) -> Row {
        std::mem::take(&mut self.current_row)
    }

    fn close(&mut self) -> Result<()> {
        self.inner.close()
    }

    fn rows_affected(&self) -> i64 {
        0
    }

    fn last_error(&mut self) -> Option<crate::core::Error> {
        self.inner.last_error()
    }
}

/// Result that wraps a Scanner and implements QueryResult for streaming
///
/// This allows scanners to be used with the streaming filter/limit wrappers
/// without materializing all rows upfront.
pub struct ScannerResult {
    /// The underlying scanner
    scanner: Box<dyn crate::storage::traits::Scanner>,
    /// Column names (shared with the schema cache, not cloned per statement)
    columns: CompactArc<Vec<String>>,
    /// Current row (cloned from scanner since scanner.row() returns a reference)
    current_row: Row,
    /// Whether we have a valid current row
    has_current: bool,
    /// The call's deadline, charged each row and checked at the end
    deadline: Deadline,
    /// The read stopped at its deadline
    cancelled: bool,
}

impl ScannerResult {
    /// Create a new scanner result
    pub fn new(
        scanner: Box<dyn crate::storage::traits::Scanner>,
        columns: CompactArc<Vec<String>>,
    ) -> Self {
        Self {
            scanner,
            columns,
            current_row: Row::new(),
            has_current: false,
            deadline: Deadline::NONE,
            cancelled: false,
        }
    }

    /// Stop the read with a cancel error once `deadline` has passed
    pub(crate) fn with_deadline(mut self, deadline: Deadline) -> Self {
        self.deadline = deadline;
        self
    }
}

impl QueryResult for ScannerResult {
    fn columns(&self) -> &[String] {
        &self.columns
    }

    fn next(&mut self) -> bool {
        self.has_current = false;
        if self.cancelled {
            return false;
        }
        if !self.scanner.next() {
            self.cancelled = self.deadline.check().is_err();
            return false;
        }
        if self.deadline.charge(DeadlineSite::Result, 1).is_err() {
            self.cancelled = true;
            return false;
        }
        self.current_row = self.scanner.take_row();
        self.has_current = true;
        true
    }

    fn row(&self) -> &Row {
        if !self.has_current {
            panic!("row() called without successful next()");
        }
        &self.current_row
    }

    fn take_row(&mut self) -> Row {
        if !self.has_current {
            panic!("take_row() called without successful next()");
        }
        // Move out the current row, replace with empty
        std::mem::take(&mut self.current_row)
    }

    fn close(&mut self) -> Result<()> {
        self.scanner.close()
    }

    fn last_error(&mut self) -> Option<crate::core::Error> {
        if self.cancelled {
            return Some(crate::core::Error::QueryCancelled);
        }
        self.scanner.err().cloned()
    }

    fn rows_affected(&self) -> i64 {
        0
    }

    fn estimated_count(&self) -> Option<usize> {
        self.scanner.estimated_count()
    }
}

/// Columnar result that stores data column-major and materializes rows lazily.
///
/// This is optimized for window functions and other operations that naturally
/// produce column-major output. Instead of allocating millions of Row objects
/// upfront, it stores data as `Vec<Value>` per column and materializes rows
/// on-demand during iteration.
///
/// Key benefits:
/// - Reduces allocations from O(num_rows) to O(num_columns)
/// - Reuses a single Row buffer during iteration (zero per-row allocation)
/// - Natural fit for window function results
///
/// The returned row from `row()` is valid only until the next `next()` call.
pub struct ColumnarResult {
    /// Column names
    columns: CompactArc<Vec<String>>,
    /// Column-major storage: data[col_idx][row_idx]
    data: Vec<Vec<Value>>,
    /// Number of rows (cached for fast access)
    num_rows: usize,
    /// Current row index (None before first next())
    current_index: Option<usize>,
    /// Reusable row buffer - avoids allocation per row
    current_row: Row,
    /// Whether the result is closed
    closed: bool,
}

impl ColumnarResult {
    /// Create a new columnar result from column-major data
    ///
    /// # Arguments
    /// * `columns` - Column names (must match data.len())
    /// * `data` - Column-major data where `data[col_idx]` contains all values for that column
    ///
    /// # Panics
    /// Panics if columns.len() != data.len() or if columns have different lengths
    pub fn new(columns: Vec<String>, data: Vec<Vec<Value>>) -> Self {
        debug_assert!(
            columns.len() == data.len(),
            "columns.len() ({}) != data.len() ({})",
            columns.len(),
            data.len()
        );

        let num_rows = data.first().map(|c| c.len()).unwrap_or(0);

        // Verify all columns have the same length
        #[cfg(debug_assertions)]
        for (i, col) in data.iter().enumerate() {
            debug_assert!(
                col.len() == num_rows,
                "column {} has {} rows but expected {}",
                i,
                col.len(),
                num_rows
            );
        }

        // Pre-allocate the row buffer with capacity for all columns
        let num_cols = columns.len();

        Self {
            columns: CompactArc::new(columns),
            data,
            num_rows,
            current_index: None,
            current_row: Row::with_capacity(num_cols),
            closed: false,
        }
    }

    /// Create with CompactArc columns (zero-copy)
    pub fn with_arc_columns(columns: CompactArc<Vec<String>>, data: Vec<Vec<Value>>) -> Self {
        let num_rows = data.first().map(|c| c.len()).unwrap_or(0);
        let num_cols = columns.len();

        Self {
            columns,
            data,
            num_rows,
            current_index: None,
            current_row: Row::with_capacity(num_cols),
            closed: false,
        }
    }

    /// Get the number of rows
    #[inline]
    pub fn row_count(&self) -> usize {
        self.num_rows
    }

    /// Get the number of columns
    #[inline]
    pub fn column_count(&self) -> usize {
        self.data.len()
    }
}

impl QueryResult for ColumnarResult {
    fn columns(&self) -> &[String] {
        &self.columns
    }

    fn columns_arc(&self) -> Option<CompactArc<Vec<String>>> {
        Some(CompactArc::clone(&self.columns))
    }

    #[inline]
    fn next(&mut self) -> bool {
        if self.closed {
            return false;
        }

        let next_idx = match self.current_index {
            None => 0,
            Some(i) => i + 1,
        };

        if next_idx >= self.num_rows {
            return false;
        }

        self.current_index = Some(next_idx);

        // OPTIMIZATION: Lazy capacity reservation - only allocate when Row was taken
        self.current_row.reserve_inline(self.data.len());
        // Materialize row from column data - clear_inline preserves capacity
        self.current_row.clear_inline();
        for col_data in &mut self.data {
            // Iteration is forward-only and close() clears the buffers,
            // so each cell moves out instead of cloning
            self.current_row
                .push_inline(std::mem::take(&mut col_data[next_idx]));
        }

        true
    }

    #[inline]
    fn row(&self) -> &Row {
        &self.current_row
    }

    fn take_row(&mut self) -> Row {
        // Don't pre-allocate here - let next() do lazy initialization
        // This eliminates one allocation per row when the caller drops the Row
        std::mem::take(&mut self.current_row)
    }

    fn close(&mut self) -> Result<()> {
        self.closed = true;
        // Clear data to free memory
        self.data.clear();
        Ok(())
    }

    fn rows_affected(&self) -> i64 {
        0
    }

    fn estimated_count(&self) -> Option<usize> {
        Some(self.num_rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::row_vec::RowVec;

    /// Helper to create RowVec from Vec<Row> for tests
    fn make_rows(rows: Vec<Row>) -> RowVec {
        let mut rv = RowVec::with_capacity(rows.len());
        for (i, row) in rows.into_iter().enumerate() {
            rv.push((i as i64, row));
        }
        rv
    }

    #[test]
    fn test_exec_result() {
        let result = ExecResult::new(5);
        assert_eq!(result.rows_affected(), 5);
        assert_eq!(result.columns().len(), 0);
    }

    #[test]
    fn test_exec_result_empty() {
        let result = ExecResult::empty();
        assert_eq!(result.rows_affected(), 0);
    }

    #[test]
    fn test_memory_result() {
        let columns = vec!["id".to_string(), "name".to_string()];
        let rows = make_rows(vec![
            Row::from_values(vec![Value::Integer(1), Value::text("Alice")]),
            Row::from_values(vec![Value::Integer(2), Value::text("Bob")]),
        ]);

        let mut result = ExecutorResult::new(columns, rows);
        assert_eq!(result.columns().len(), 2);
        assert_eq!(result.exact_len(), Some(2));

        // First row
        assert!(result.next());
        assert_eq!(result.row().get(0), Some(&Value::Integer(1)));

        // Second row
        assert!(result.next());
        assert_eq!(result.row().get(0), Some(&Value::Integer(2)));

        // No more rows
        assert!(!result.next());
    }

    #[test]
    fn test_filtered_result() {
        let columns = vec!["id".to_string(), "value".to_string()];
        let rows = make_rows(vec![
            Row::from_values(vec![Value::Integer(1), Value::Integer(10)]),
            Row::from_values(vec![Value::Integer(2), Value::Integer(20)]),
            Row::from_values(vec![Value::Integer(3), Value::Integer(30)]),
        ]);

        let inner = Box::new(ExecutorResult::new(columns, rows));

        // Filter for value > 15 using Expression
        use crate::executor::utils::dummy_token;
        use crate::parser::ast::{
            Expression, Identifier, InfixExpression, InfixOperator, IntegerLiteral,
        };
        use crate::parser::token::TokenType;

        let filter_expr = Expression::Infix(InfixExpression {
            token: dummy_token(">", TokenType::Operator),
            left: Box::new(Expression::Identifier(Identifier {
                value: "value".into(),
                value_lower: "value".into(),
                position: Default::default(),
                quoted: false,
            })),
            operator: ">".into(),
            op_type: InfixOperator::GreaterThan,
            right: Box::new(Expression::IntegerLiteral(IntegerLiteral {
                token: dummy_token("15", TokenType::Integer),
                value: 15,
            })),
        });

        let program = crate::executor::aggregation::compile_over_slots(
            &filter_expr,
            inner.columns(),
            crate::functions::registry::global_registry(),
            None,
            false,
            None,
        );
        let filter = RowFilter::from_program(program.unwrap());
        let mut result = FilteredResult::from_filter(inner, filter);

        // Should get rows with value 20 and 30
        assert!(result.next());
        assert_eq!(result.row().get(0), Some(&Value::Integer(2)));

        assert!(result.next());
        assert_eq!(result.row().get(0), Some(&Value::Integer(3)));

        assert!(!result.next());
    }

    #[test]
    fn test_limited_result() {
        let columns = vec!["id".to_string()];
        let rows = make_rows(vec![
            Row::from_values(vec![Value::Integer(1)]),
            Row::from_values(vec![Value::Integer(2)]),
            Row::from_values(vec![Value::Integer(3)]),
            Row::from_values(vec![Value::Integer(4)]),
            Row::from_values(vec![Value::Integer(5)]),
        ]);

        let inner = Box::new(ExecutorResult::new(columns, rows));
        let mut result = LimitedResult::new(inner, Some(2), 1);

        // Skip first row (offset 1), then take 2 rows
        assert!(result.next());
        assert_eq!(result.row().get(0), Some(&Value::Integer(2)));

        assert!(result.next());
        assert_eq!(result.row().get(0), Some(&Value::Integer(3)));

        assert!(!result.next()); // Limit reached
    }

    #[test]
    fn test_ordered_result() {
        let columns = vec!["id".to_string(), "value".to_string()];
        let rows = make_rows(vec![
            Row::from_values(vec![Value::Integer(3), Value::Integer(30)]),
            Row::from_values(vec![Value::Integer(1), Value::Integer(10)]),
            Row::from_values(vec![Value::Integer(2), Value::Integer(20)]),
        ]);

        let inner = Box::new(ExecutorResult::new(columns, rows));

        // Sort by id ascending
        let mut result = OrderedResult::new(
            inner,
            |a, b| {
                let a_id = a.get(0).and_then(|v| v.as_int64()).unwrap_or(0);
                let b_id = b.get(0).and_then(|v| v.as_int64()).unwrap_or(0);
                a_id.cmp(&b_id)
            },
            Deadline::NONE,
        )
        .unwrap();

        assert!(result.next());
        assert_eq!(result.row().get(0), Some(&Value::Integer(1)));

        assert!(result.next());
        assert_eq!(result.row().get(0), Some(&Value::Integer(2)));

        assert!(result.next());
        assert_eq!(result.row().get(0), Some(&Value::Integer(3)));

        assert!(!result.next());
    }

    #[test]
    fn test_distinct_result() {
        let columns = vec!["name".to_string()];
        let rows = make_rows(vec![
            Row::from_values(vec![Value::text("Alice")]),
            Row::from_values(vec![Value::text("Bob")]),
            Row::from_values(vec![Value::text("Alice")]), // Duplicate
            Row::from_values(vec![Value::text("Charlie")]),
        ]);

        let inner = Box::new(ExecutorResult::new(columns, rows));
        let mut result = DistinctResult::new(inner);

        let mut names = Vec::new();
        while result.next() {
            if let Some(Value::Text(name)) = result.row().get(0) {
                names.push(name.to_string());
            }
        }

        assert_eq!(names.len(), 3);
        assert!(names.contains(&"Alice".to_string()));
        assert!(names.contains(&"Bob".to_string()));
        assert!(names.contains(&"Charlie".to_string()));
    }

    #[test]
    fn test_aliased_result() {
        let columns = vec!["id".to_string(), "name".to_string()];
        let rows = make_rows(vec![Row::from_values(vec![
            Value::Integer(1),
            Value::text("Alice"),
        ])]);

        let inner = Box::new(ExecutorResult::new(columns, rows));

        let mut aliases = KeyMap::default();
        aliases.insert("user_name".to_string(), "name".to_string());

        let mut result = AliasedResult::new(inner, aliases);

        assert_eq!(result.columns(), &["id", "user_name"]);

        assert!(result.next());
        assert_eq!(result.row().get(1), Some(&Value::text("Alice")));
    }

    #[test]
    fn a_renamed_result_hands_on_its_shared_rows_and_length() {
        let rows = CompactArc::new(vec![Row::from_values(vec![Value::Integer(1)])]);
        let inner = ExecutorResult::with_arc_columns_shared_rows(
            CompactArc::new(vec!["a".to_string()]),
            rows.clone(),
        );
        let mut result = AliasedResult::renamed(Box::new(inner), vec!["b".to_string()]);
        assert_eq!(result.columns(), &["b"]);
        assert_eq!(result.exact_len(), Some(1));
        let taken = result.try_into_arc_rows().expect("the inner result's rows");
        assert!(CompactArc::ptr_eq(&taken, &rows), "the same shared rows");
    }

    #[test]
    fn an_answer_read_ahead_past_the_limit_keeps_the_estimate_it_had() {
        let rows = (0..11_500)
            .map(|i| Row::from_values(vec![Value::Integer(i)]))
            .collect();
        let inner = crate::storage::traits::MemoryResult::with_rows(vec!["a".to_string()], rows);
        let read =
            super::super::Executor::semantic_read_ahead(Box::new(inner), 10_000, Deadline::NONE);
        let Ok(super::super::query::ReadAhead::Over(result)) = read else {
            panic!("11,500 rows go past 10,000");
        };
        assert_eq!(result.estimated_count(), Some(11_500));
    }
}
