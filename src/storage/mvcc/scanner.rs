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

//! MVCC Scanner implementations
//!
//! Provides scanner implementations for MVCC query results.
//!

use crate::common::cow_btree::MAX_KEYS;
use crate::common::deadline::Deadline;
use crate::common::CompactArc;
use crate::core::{Result, Row, RowVec, Schema};
use crate::storage::expression::Expression;
use crate::storage::mvcc::registry::StatementView;
use crate::storage::mvcc::table::normalize_row_to_schema;
use crate::storage::mvcc::version_store::{HotIds, HotRows, Reader, ScanFilter};
use crate::storage::traits::Scanner;

/// MVCC Scanner for iterating over versioned rows
pub struct MVCCScanner {
    /// Source rows with their IDs (cached - returns to pool on drop)
    rows: RowVec,
    /// Current index in the rows vector
    current_index: isize,
    /// Column indices to include in projection
    column_indices: Vec<usize>,
    /// Any error that occurred
    error: Option<crate::core::Error>,
    /// Whether the scanner has been closed
    closed: bool,
}

impl MVCCScanner {
    /// Creates scanner from RowVec
    #[inline]
    pub fn from_rows(rows: RowVec, schema: CompactArc<Schema>, column_indices: Vec<usize>) -> Self {
        let cut = projection(&schema, &column_indices);
        let needs_projection = !cut.is_empty();

        // Project rows upfront if needed
        let projected_rows: RowVec = if needs_projection {
            rows.into_iter()
                .map(|(id, row)| (id, projected(&row, &cut)))
                .collect()
        } else {
            rows
        };

        Self {
            rows: projected_rows,
            current_index: -1,
            column_indices: if needs_projection {
                vec![]
            } else {
                column_indices
            }, // Clear if already projected
            error: None,
            closed: false,
        }
    }

    /// Creates an empty scanner
    #[inline]
    pub fn empty(column_indices: Vec<usize>) -> Self {
        Self {
            rows: RowVec::new(),
            current_index: -1,
            column_indices,
            error: None,
            closed: false,
        }
    }
}

impl Scanner for MVCCScanner {
    fn next(&mut self) -> bool {
        if self.closed || self.error.is_some() {
            return false;
        }

        self.current_index += 1;

        (self.current_index as usize) < self.rows.len()
    }

    fn row(&self) -> &Row {
        if self.current_index < 0 || (self.current_index as usize) >= self.rows.len() {
            // Return a static empty row for safety
            static EMPTY_ROW: std::sync::OnceLock<Row> = std::sync::OnceLock::new();
            return EMPTY_ROW.get_or_init(|| Row::from_values(vec![]));
        }

        let (_, ref source_row) = self.rows[self.current_index as usize];

        // If no column projection, return the row directly
        if self.column_indices.is_empty() {
            return source_row;
        }

        // We need to return a reference to a projected row
        // This is tricky because we need to modify projected_row
        // For now, return the source row if indices match all columns
        if self.column_indices.len() == source_row.len() {
            let all_match = self
                .column_indices
                .iter()
                .enumerate()
                .all(|(i, &idx)| i == idx);
            if all_match {
                return source_row;
            }
        }

        // Otherwise return source row - projection handled in caller
        source_row
    }

    fn err(&self) -> Option<&crate::core::Error> {
        self.error.as_ref()
    }

    fn close(&mut self) -> Result<()> {
        self.closed = true;
        self.rows.clear();
        Ok(())
    }

    fn take_row(&mut self) -> Row {
        if self.current_index < 0 || (self.current_index as usize) >= self.rows.len() {
            return Row::new();
        }

        // Swap out the row with an empty one to avoid cloning
        let idx = self.current_index as usize;
        std::mem::take(&mut self.rows[idx].1)
    }

    fn current_row_id(&self) -> i64 {
        if self.current_index < 0 || (self.current_index as usize) >= self.rows.len() {
            return 0;
        }
        self.rows[self.current_index as usize].0
    }

    fn estimated_count(&self) -> Option<usize> {
        Some(self.rows.len())
    }
}

/// The rows the first step of a hot scan reads at least; each step reads
/// twice as many as the one before, up to `MAX_STEP_ROWS`
const FIRST_STEP_ROWS: usize = 64;
const MAX_STEP_ROWS: usize = 4096;

/// A scan of the hot rows a statement view sees, read in steps from the
/// rows taken when the scan began, so a reader that stops early reads no
/// further
pub(crate) struct HotScanner {
    /// The rows taken and the view that reads them, let go on close
    source: Option<(HotSource, StatementView)>,
    txn_id: i64,
    filter: Option<ScanFilter>,
    deadline: Deadline,
    schema: CompactArc<Schema>,
    /// The columns each row is cut to, empty for the whole row
    projection: Vec<usize>,
    /// Whether a read without a filter normalizes its rows, which its
    /// first row decides, as the store's whole read decides it
    normalize: Option<bool>,
    rows: RowVec,
    /// One past the current row of `rows`
    at: usize,
    step: usize,
    /// The source ran out, or a step failed
    finished: bool,
    error: Option<crate::core::Error>,
}

/// What a hot scan reads: every row in id order, or the rows of an index
/// read's ids in their order
enum HotSource {
    Rows(HotRows),
    Ids(HotIds),
}

impl HotScanner {
    /// A scan of `source` through `view`, its filter read as `schema`, the
    /// schema of the rows taken
    pub(crate) fn new(
        source: HotRows,
        reader: Reader<'_>,
        view: StatementView,
        filter: Option<&dyn Expression>,
        schema: CompactArc<Schema>,
        column_indices: &[usize],
        deadline: Deadline,
    ) -> Self {
        // A step stops at the end of a leaf, so it may read a leaf more
        let rows = RowVec::with_capacity((MAX_STEP_ROWS + MAX_KEYS).min(source.held()));
        let source = HotSource::Rows(source);
        Self::over(
            source,
            rows,
            reader,
            view,
            filter,
            schema,
            column_indices,
            deadline,
        )
    }

    /// A scan of the rows of `ids`, read as [`Self::new`] reads its rows,
    /// each normalized to `schema` before `filter` is asked of it
    pub(crate) fn of_ids(
        ids: HotIds,
        reader: Reader<'_>,
        view: StatementView,
        filter: &dyn Expression,
        schema: CompactArc<Schema>,
        column_indices: &[usize],
        deadline: Deadline,
    ) -> Self {
        let rows = RowVec::with_capacity(FIRST_STEP_ROWS.min(ids.held()));
        let source = HotSource::Ids(ids);
        let filter = Some(filter);
        Self::over(
            source,
            rows,
            reader,
            view,
            filter,
            schema,
            column_indices,
            deadline,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn over(
        source: HotSource,
        rows: RowVec,
        reader: Reader<'_>,
        view: StatementView,
        filter: Option<&dyn Expression>,
        schema: CompactArc<Schema>,
        column_indices: &[usize],
        deadline: Deadline,
    ) -> Self {
        Self {
            source: Some((source, view)),
            txn_id: reader.txn_id,
            filter: filter.map(|filter| ScanFilter::new(&schema, filter)),
            deadline,
            projection: projection(&schema, column_indices),
            schema,
            normalize: None,
            rows,
            at: 0,
            step: FIRST_STEP_ROWS,
            finished: false,
            error: None,
        }
    }

    /// Reads the next step into `rows`, as the scan hands them on: a
    /// filtered read's as the store holds them
    fn read_step(&mut self) -> Result<()> {
        self.rows.clear();
        self.at = 0;
        let Some((source, view)) = &mut self.source else {
            self.finished = true;
            return Ok(());
        };
        let reader = Reader {
            txn_id: self.txn_id,
            view: Some(view),
        };
        let deadline = self.deadline;
        let (rows, step) = (&mut self.rows, self.step);
        let more = match (source, &self.filter) {
            (HotSource::Rows(source), None) => source.fill(reader, rows, step, deadline, |_| {
                stepped();
                Ok(true)
            })?,
            (HotSource::Rows(source), Some(filter)) => {
                source.fill(reader, rows, step, deadline, |row| {
                    stepped();
                    filter.passes(row)
                })?
            }
            (HotSource::Ids(ids), filter) => {
                let more = ids.fill(reader, &self.schema, rows, step, deadline, |row| {
                    stepped();
                    filter
                        .as_ref()
                        .map_or(Ok(true), |filter| filter.passes(row))
                })?;
                #[cfg(feature = "test-failpoints")]
                crate::storage::failpoints::mvcc::hot_ids_stepped();
                more
            }
        };
        self.finished = !more;
        self.step = (self.step * 2).min(MAX_STEP_ROWS);
        let columns = self.schema.columns.len();
        if let Some((_, first)) = self.rows.first()
            && self.filter.is_none()
            && *self.normalize.get_or_insert(first.len() != columns)
        {
            for (_, row) in self.rows.iter_mut() {
                *row = normalize_row_to_schema(std::mem::take(row), &self.schema);
            }
        }
        if !self.projection.is_empty() {
            for (_, row) in self.rows.iter_mut() {
                *row = projected(row, &self.projection);
            }
        }
        Ok(())
    }

    /// Reads steps until one holds a row: false once the rows run out or
    /// a step failed
    #[inline(never)]
    fn refill(&mut self) -> bool {
        while !self.finished {
            if let Err(error) = self.read_step() {
                self.error = Some(error);
                self.finished = true;
                return false;
            }
            if !self.rows.is_empty() {
                self.at = 1;
                return true;
            }
        }
        false
    }
}

#[inline(always)]
fn stepped() {
    #[cfg(feature = "test-failpoints")]
    crate::storage::failpoints::mvcc::hot_scan_stepped();
}

impl Scanner for HotScanner {
    fn next(&mut self) -> bool {
        self.at += 1;
        self.at <= self.rows.len() || self.refill()
    }

    fn row(&self) -> &Row {
        &self.rows[self.at - 1].1
    }

    fn err(&self) -> Option<&crate::core::Error> {
        self.error.as_ref()
    }

    fn close(&mut self) -> Result<()> {
        self.finished = true;
        self.source = None;
        self.rows.clear();
        self.at = 0;
        Ok(())
    }

    fn take_row(&mut self) -> Row {
        std::mem::take(&mut self.rows[self.at - 1].1)
    }

    fn current_row_id(&self) -> i64 {
        self.rows[self.at - 1].0
    }

    fn estimated_count(&self) -> Option<usize> {
        match (&self.filter, &self.source) {
            (None, Some((HotSource::Rows(source), _))) => Some(source.held()),
            // The rows of the step and the ids left, an upper bound of the
            // rows; before the first row, the ids read
            (_, Some((HotSource::Ids(ids), _))) => Some(self.rows.len() + ids.held()),
            _ => None,
        }
    }
}

/// The columns `column_indices` cuts a row of `schema` to, empty when it
/// keeps the whole row in order
fn projection(schema: &Schema, column_indices: &[usize]) -> Vec<usize> {
    let cuts = !column_indices.is_empty()
        && column_indices.len() < schema.columns.len()
        && !column_indices.iter().enumerate().all(|(i, &idx)| i == idx);
    if cuts {
        column_indices.to_vec()
    } else {
        Vec::new()
    }
}

/// `row` cut to the columns `projection` names, NULL for one it lacks
fn projected(row: &Row, projection: &[usize]) -> Row {
    Row::from_values(
        projection
            .iter()
            .map(|&idx| {
                row.get(idx)
                    .cloned()
                    .unwrap_or_else(crate::core::Value::null_unknown)
            })
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{DataType, SchemaBuilder, Value};

    fn test_schema() -> CompactArc<Schema> {
        CompactArc::new(
            SchemaBuilder::new("test")
                .column("id", DataType::Integer, false, false)
                .build(),
        )
    }

    #[test]
    fn test_mvcc_scanner_empty() {
        let mut scanner = MVCCScanner::empty(vec![0]);

        assert!(!scanner.next());
    }

    #[test]
    fn test_mvcc_scanner_multiple_rows() {
        let schema = test_schema();

        let mut rows = RowVec::new();
        rows.push((1, Row::from_values(vec![Value::Integer(1)])));
        rows.push((2, Row::from_values(vec![Value::Integer(2)])));
        rows.push((3, Row::from_values(vec![Value::Integer(3)])));

        let mut scanner = MVCCScanner::from_rows(rows, schema, vec![0]);

        // Check all rows
        assert!(scanner.next());
        assert_eq!(scanner.row().get(0), Some(&Value::Integer(1)));

        assert!(scanner.next());
        assert_eq!(scanner.row().get(0), Some(&Value::Integer(2)));

        assert!(scanner.next());
        assert_eq!(scanner.row().get(0), Some(&Value::Integer(3)));

        assert!(!scanner.next());
    }

    #[test]
    fn test_mvcc_scanner_close() {
        let schema = test_schema();

        let mut rows = RowVec::new();
        rows.push((1, Row::from_values(vec![Value::Integer(1)])));

        let mut scanner = MVCCScanner::from_rows(rows, schema, vec![0]);

        assert!(scanner.next());
        assert!(scanner.close().is_ok());

        // After close, next should return false
        assert!(!scanner.next());
    }
}
