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

//! What a run reads besides its program: rows, parameters and subquery blocks.

use crate::common::CompactArc;
use crate::core::{Error, Result, Row, Value};
use crate::expr::members::KeptMembers;
use crate::expr::ops::CompareOp;
use crate::expr::program::Program;

/// The parameters a statement's programs read: its `blocks`' when they have
/// them, which hold the parameters past the statement's own, else `params`
#[inline(always)]
pub(crate) fn run_params<'a>(
    params: &'a [Value],
    blocks: Option<&'a dyn SubqueryExecutor>,
) -> &'a [Value] {
    blocks.and_then(|blocks| blocks.params()).unwrap_or(params)
}

/// Execution context for the VM
///
/// Contains all the data needed to evaluate an expression:
/// - Current row
/// - Optional second row (for joins)
/// - Outer row context (for correlated subqueries)
/// - Query parameters
pub struct ExecuteContext<'a> {
    /// Primary row data
    pub row: &'a Row,

    /// Second row for joins (optional)
    pub row2: Option<&'a Row>,

    /// Parameter values, by slot
    pub params: &'a [Value],

    /// Subquery executor (for scalar subqueries, EXISTS, etc.)
    /// This is a callback that can execute subqueries
    pub subquery_executor: Option<&'a dyn SubqueryExecutor>,

    /// Current transaction ID (for CURRENT_TRANSACTION_ID())
    pub transaction_id: Option<u64>,

    /// Slots whose value failed to compute, each NULL in `params`; reading
    /// one raises its error
    pub failed: &'a [(usize, Error)],
}

impl<'a> ExecuteContext<'a> {
    /// Create a simple context with just a row
    #[inline]
    pub fn new(row: &'a Row) -> Self {
        Self {
            row,
            row2: None,
            params: &[],
            subquery_executor: None,
            transaction_id: None,
            failed: &[],
        }
    }

    /// Create context for join evaluation
    pub fn for_join(row1: &'a Row, row2: &'a Row) -> Self {
        Self {
            row: row1,
            row2: Some(row2),
            params: &[],
            subquery_executor: None,
            transaction_id: None,
            failed: &[],
        }
    }

    /// What a statement's run gives every program it runs: its parameters,
    /// or those of its `blocks` when they have them, its transaction, and
    /// `blocks` for its subqueries
    #[inline(always)]
    pub fn with_run(
        mut self,
        params: &'a [Value],
        transaction_id: Option<u64>,
        blocks: Option<&'a dyn SubqueryExecutor>,
    ) -> Self {
        self.params = run_params(params, blocks);
        self.transaction_id = transaction_id;
        match blocks {
            Some(blocks) => self.with_subquery_executor(blocks),
            None => self,
        }
    }

    /// Add the slots whose value failed to compute
    pub fn with_failed(mut self, failed: &'a [(usize, Error)]) -> Self {
        self.failed = failed;
        self
    }

    /// Add subquery executor, with the slots whose value failed in its run
    pub fn with_subquery_executor(mut self, executor: &'a dyn SubqueryExecutor) -> Self {
        self.subquery_executor = Some(executor);
        self.failed = executor.failed_slots();
        self
    }

    /// Parameter slot `index`, zero-based; a slot without a value, or one
    /// whose value failed to compute, is an error
    #[inline]
    pub fn param_ref(&self, index: usize) -> Result<&'a Value> {
        match self.params.get(index) {
            Some(value) if self.failed.is_empty() => Ok(value),
            Some(value) => read_failed(self.failed, index, value),
            None => Err(missing_parameter(index, self.params.len())),
        }
    }
}

/// `value`, slot `index`'s, or the error the slot failed with; a failed
/// slot holds NULL, so a value that is not NULL never searches `failed`
#[cold]
#[inline(never)]
fn read_failed<'a>(failed: &[(usize, Error)], index: usize, value: &'a Value) -> Result<&'a Value> {
    if !value.is_null() {
        return Ok(value);
    }
    match failed.iter().find(|(slot, _)| *slot == index) {
        Some((_, e)) => Err(e.clone()),
        None => Ok(value),
    }
}

#[cold]
pub(super) fn missing_parameter(index: usize, provided: usize) -> Error {
    Error::invalid_argument(format!(
        "Query requires {} parameters but only {} provided",
        index + 1,
        provided
    ))
}

/// Runs a prepared plan's subquery blocks for the context being evaluated,
/// whose row or pair of rows a correlated block reads; a `None` answer is
/// UNKNOWN, and an error is the statement's error
pub trait SubqueryExecutor {
    /// Tells the blocks how many rows will ask them, before the first does:
    /// a grouped statement's groups, known only once it has aggregated
    fn rows_asking(&self, _rows: usize) {}

    /// The scalar block's value
    fn execute_scalar(&self, subquery_index: u16, ctx: &ExecuteContext) -> Result<Value>;

    /// Whether a row passes the block's WHERE
    fn execute_exists(&self, subquery_index: u16, ctx: &ExecuteContext) -> Result<bool>;

    /// `value IN (block)`
    fn execute_in(
        &self,
        subquery_index: u16,
        value: &Value,
        ctx: &ExecuteContext,
    ) -> Result<Option<bool>>;

    /// `value op ALL (block)` when `all`, else `value op ANY (block)`
    fn execute_quantified(
        &self,
        subquery_index: u16,
        value: &Value,
        op: CompareOp,
        all: bool,
        ctx: &ExecuteContext,
    ) -> Result<Option<bool>>;

    /// `row` tested against a row block's members by the test it answers
    fn execute_row_members(
        &self,
        _subquery_index: u16,
        _row: &[Value],
        _ctx: &ExecuteContext,
    ) -> Result<Option<bool>> {
        Err(no_subquery_executor())
    }

    /// An uncorrelated block's members once this run has read them, which
    /// the VM tests in place of calling the block
    fn kept_members(&self, _subquery_index: u16) -> Option<&KeptMembers> {
        None
    }

    /// Whether the block reads a row of the statement that calls it
    fn reads_parent(&self, _subquery_index: u16) -> bool {
        true
    }

    /// The parameters the statement's programs read beside these blocks:
    /// its own, then the values its run computed once; None when the
    /// caller's own parameters are all there are
    fn params(&self) -> Option<&[Value]> {
        None
    }

    /// The slots of [`Self::params`] whose value failed to compute in this
    /// run, each with its error, which a read of the slot raises
    fn failed_slots(&self) -> &[(usize, Error)] {
        &[]
    }

    /// The error of a named window's slot that failed to compute in this
    /// run, which its window raises once it runs over a row
    fn window_failure(&self) -> Option<&Error> {
        None
    }

    /// `program` with every block it tests members of read once and tested
    /// as that set in place; None when it calls a block another way
    fn bind_members(&self, _program: &CompactArc<Program>) -> Option<CompactArc<Program>> {
        None
    }
}

/// A subquery op compiles only into a prepared plan, which runs with its executor
pub(super) fn no_subquery_executor() -> crate::core::Error {
    crate::core::Error::internal("a subquery ran outside its prepared plan")
}
