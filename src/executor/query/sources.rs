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

use std::sync::Arc;

use crate::common::deadline::{Deadline, DeadlineSite};
use crate::common::SmartString;
use crate::core::{Error, Result, Row, Value};
use crate::executor::as_of::{time_of_value, AsOfAnswer, SourceAsks};
use crate::executor::context::ExecutionContext;
use crate::executor::query_cache::CachedPlanRef;
use crate::executor::result::AliasedResult;
use crate::executor::utils::extract_and_conditions;
use crate::executor::volatility::statement_constant;
use crate::executor::Executor;
use crate::functions::global_registry;
use crate::parser::ast::*;
use crate::parser::comparison::{flip_operator, infix_to_operator};
use crate::storage::mvcc::commit_log::{HistoricalCut, ReadPoint};
use crate::storage::mvcc::engine::ViewDefinition;
use crate::storage::traits::{Engine, QueryResult};
use crate::storage::volume::side_index::{resolve_known, Domain, Resolved};

use super::join_plan::true_for_no_row;
use super::semantic::CacheReadAhead;
use super::MAX_VIEW_DEPTH;

/// A table function's rows as a result: each made when it is read, into
/// the row the one before it left, and charged against the deadline
pub(in crate::executor) struct FunctionRows {
    columns: Vec<String>,
    /// None once the result is closed
    made: Option<Box<dyn crate::functions::tvf::TvfRows>>,
    row: Row,
    deadline: Deadline,
    unpaid: usize,
    error: Option<Error>,
    /// The rows read, by which a sort's ties keep their order
    read: i64,
}

impl crate::storage::traits::Scanner for FunctionRows {
    fn next(&mut self) -> bool {
        let made = QueryResult::next(self);
        self.read += i64::from(made);
        made
    }

    fn row(&self) -> &Row {
        &self.row
    }

    fn take_row(&mut self) -> Row {
        std::mem::take(&mut self.row)
    }

    fn current_row_id(&self) -> i64 {
        self.read
    }

    fn err(&self) -> Option<&Error> {
        self.error.as_ref()
    }

    fn close(&mut self) -> Result<()> {
        self.made = None;
        Ok(())
    }
}

impl FunctionRows {
    pub(super) fn new(
        columns: Vec<String>,
        made: Box<dyn crate::functions::tvf::TvfRows>,
        deadline: Deadline,
    ) -> Self {
        Self {
            columns,
            made: Some(made),
            row: Row::new(),
            deadline,
            unpaid: 0,
            error: None,
            read: 0,
        }
    }
}

impl QueryResult for FunctionRows {
    fn columns(&self) -> &[String] {
        &self.columns
    }

    #[inline]
    fn next(&mut self) -> bool {
        let Some(made) = self.made.as_mut() else {
            return false;
        };
        let next = (self.deadline)
            .charge_one(DeadlineSite::Tvf, &mut self.unpaid)
            .and_then(|()| made.next_into(&mut self.row));
        match next {
            Ok(made) => {
                #[cfg(feature = "test-failpoints")]
                crate::executor::failpoints::tvf_rows_generated(usize::from(made));
                made
            }
            Err(error) => {
                self.error = Some(error);
                false
            }
        }
    }

    fn row(&self) -> &Row {
        &self.row
    }

    fn take_row(&mut self) -> Row {
        std::mem::take(&mut self.row)
    }

    fn close(&mut self) -> Result<()> {
        self.made = None;
        Ok(())
    }

    fn last_error(&mut self) -> Option<Error> {
        self.error.take()
    }
}

#[cold]
fn view_parameters() -> Error {
    Error::InvalidArgument(crate::parser::parser::VIEW_TAKES_NO_PARAMETERS.to_string())
}

/// A view's query reads no table AS OF
fn check_view_reads_now(statement: &Statement) -> Result<()> {
    match statement {
        Statement::Select(select) if super::prepared_select::holds_as_of(select) => Err(
            Error::invalid_argument("a view's query cannot read a table AS OF"),
        ),
        _ => Ok(()),
    }
}

impl Executor {
    /// The rows, made as they are read, and columns a TVF source gives a
    /// statement whose WHERE is `where_clause`: none when it holds for no
    /// row, else the range its conjuncts on the TVF's column allow, up to
    /// `limit`
    pub(in crate::executor) fn tvf_rows(
        &self,
        tvf_source: &FunctionTableSource,
        arguments: Option<&dyn Fn() -> Result<Vec<Value>>>,
        where_clause: Option<&Expression>,
        limit: Option<usize>,
        ctx: &ExecutionContext,
    ) -> Result<(Box<dyn QueryResult>, Vec<String>)> {
        // Short-circuit: if WHERE is a constant-false expression (e.g., 1=0),
        // skip TVF generation entirely and return empty result.
        if let Some(where_clause) = where_clause
            && true_for_no_row(where_clause, ctx, global_registry())
        {
            let columns = Self::tvf_columns(tvf_source)?;
            let none = Box::new(crate::functions::tvf::HeldRows::new(Vec::new()));
            let rows = FunctionRows::new(columns.clone(), none, ctx.deadline_of_call());
            return Ok((Box::new(rows), columns));
        }

        // Extract range bounds from WHERE clause to narrow TVF generation range.
        // This avoids materializing millions of rows when a selective predicate exists.
        let range_hint = where_clause.and_then(|where_clause| {
            // Determine the TVF value column name (from alias or default "value")
            let col_name: SmartString = if !tvf_source.column_aliases.is_empty() {
                tvf_source.column_aliases[0].value_lower.clone()
            } else {
                SmartString::from("value")
            };
            Self::tvf_range_hint(
                where_clause,
                |expr| Self::is_tvf_column(expr, &col_name),
                |expr| {
                    if !statement_constant(expr, global_registry()) {
                        return None;
                    }
                    super::expression::evaluate_once(expr, Some(ctx)).ok()
                },
            )
        });

        let (rows, columns) =
            Self::evaluate_tvf_with_range(tvf_source, arguments, ctx, limit, range_hint)?;
        Ok((Box::new(rows), columns))
    }

    /// The integers the conjuncts of `filter` on the TVF's column allow it to
    /// generate. A hint: the filter runs on every row generated, so a conjunct
    /// the keys cannot answer narrows nothing; None when none can
    pub(in crate::executor) fn tvf_range_hint(
        filter: &Expression,
        is_column: impl Fn(&Expression) -> bool,
        mut constant: impl FnMut(&Expression) -> Option<Value>,
    ) -> Option<Resolved> {
        let mut comparisons = smallvec::SmallVec::<[_; 2]>::new();
        for conjunct in extract_and_conditions(filter) {
            match conjunct {
                Expression::Infix(infix) => {
                    let Some(op) = infix_to_operator(infix.op_type) else {
                        continue;
                    };
                    let (op, value) = if is_column(&infix.left) {
                        (op, &*infix.right)
                    } else if is_column(&infix.right) {
                        (flip_operator(op), &*infix.left)
                    } else {
                        continue;
                    };
                    comparisons.extend(constant(value).map(|value| (op, value)));
                }
                Expression::Between(between) if !between.not && is_column(&between.expr) => {
                    let (gte, lte) = (crate::core::Operator::Gte, crate::core::Operator::Lte);
                    comparisons.extend(constant(&between.lower).map(|v| (gte, v)));
                    comparisons.extend(constant(&between.upper).map(|v| (lte, v)));
                }
                _ => {}
            }
        }
        resolve_known(
            Domain::Integer,
            comparisons.iter().map(|(op, value)| (*op, value)),
        )
    }

    /// Check if an expression refers to the TVF's output column.
    fn is_tvf_column(expr: &Expression, col_name: &str) -> bool {
        match expr {
            Expression::Identifier(id) => id.value_lower.eq_ignore_ascii_case(col_name),
            Expression::QualifiedIdentifier(qi) => {
                qi.name.value_lower.eq_ignore_ascii_case(col_name)
            }
            _ => false,
        }
    }

    /// Evaluate a TVF with optional range clamping on start/stop args.
    /// The table-valued function a TVF source calls
    pub(in crate::executor) fn tvf_of(
        tvf_source: &FunctionTableSource,
    ) -> Result<Box<dyn crate::functions::tvf::TableValuedFunction>> {
        let func_name = &tvf_source.function.value;
        crate::functions::global_registry()
            .get_tvf(func_name)
            .ok_or_else(|| {
                Error::NotSupported(format!("Unknown table-valued function: {}", func_name))
            })
    }

    /// The columns a TVF source gives: its aliases, or the function's own
    pub(in crate::executor) fn tvf_columns(
        tvf_source: &FunctionTableSource,
    ) -> Result<Vec<String>> {
        Ok(Self::tvf_source_columns(
            tvf_source,
            &*Self::tvf_of(tvf_source)?,
        ))
    }

    pub(super) fn tvf_source_columns(
        tvf_source: &FunctionTableSource,
        tvf: &dyn crate::functions::tvf::TableValuedFunction,
    ) -> Vec<String> {
        if !tvf_source.column_aliases.is_empty() {
            tvf_source
                .column_aliases
                .iter()
                .map(|id| id.value.to_string())
                .collect()
        } else {
            tvf.column_names()
        }
    }

    /// The rows of `tvf_source` over the values `arguments` computes, or
    /// over its arguments as written
    pub(in crate::executor) fn evaluate_tvf_with_range(
        tvf_source: &FunctionTableSource,
        arguments: Option<&dyn Fn() -> Result<Vec<Value>>>,
        ctx: &ExecutionContext,
        limit: Option<usize>,
        range_hint: Option<Resolved>,
    ) -> Result<(FunctionRows, Vec<String>)> {
        let tvf = Self::tvf_of(tvf_source)?;

        let mut arg_values = match arguments {
            Some(compute) => compute()?,
            None => Self::tvf_arguments(tvf_source, ctx)?,
        };
        Self::narrow_tvf_arguments(&*tvf, &mut arg_values, range_hint);
        Self::generate_tvf(tvf_source, &*tvf, &arg_values, ctx, limit)
    }

    /// `args` narrowed by `tvf` to the range of `range_hint`
    pub(in crate::executor) fn narrow_tvf_arguments(
        tvf: &dyn crate::functions::tvf::TableValuedFunction,
        args: &mut Vec<Value>,
        range_hint: Option<Resolved>,
    ) {
        if let Some(range) = range_hint {
            // An empty range narrows past both ends
            let (low, high) = match range {
                Resolved::Key(k) => (k, k),
                Resolved::Range(low, high) => (low, high),
                Resolved::Empty => (i64::MAX, i64::MIN),
                Resolved::Fallback => (i64::MIN, i64::MAX),
            };
            tvf.narrow(args, low, high);
        }
    }

    /// The rows and columns `tvf` makes for `tvf_source` over `args`
    pub(in crate::executor) fn generate_tvf(
        tvf_source: &FunctionTableSource,
        tvf: &dyn crate::functions::tvf::TableValuedFunction,
        args: &[Value],
        ctx: &ExecutionContext,
        limit: Option<usize>,
    ) -> Result<(FunctionRows, Vec<String>)> {
        let made = tvf.generate(args, limit)?;
        let columns = Self::tvf_source_columns(tvf_source, tvf);
        let mut rows = FunctionRows::new(columns.clone(), made, ctx.deadline_of_call());
        if limit == Some(0) {
            rows.close()?;
        }
        Ok((rows, columns))
    }

    pub(in crate::executor) fn tvf_arguments(
        tvf_source: &FunctionTableSource,
        ctx: &ExecutionContext,
    ) -> Result<Vec<Value>> {
        tvf_source
            .arguments
            .iter()
            .map(|arg| super::expression::evaluate_once(arg, Some(ctx)))
            .collect()
    }

    /// Parse a view's SQL query and return its cached plan.
    /// Uses the query cache to avoid re-parsing the same view query multiple times.
    /// The plan's statement is a SELECT - caller should extract it via pattern match.
    pub(in crate::executor) fn parse_view_statement(
        &self,
        view_query: &str,
    ) -> Result<CachedPlanRef> {
        // Try to get from cache first (cheap Arc clone, no Statement clone)
        if let Some(cached) = self.query_cache.get(view_query) {
            // Validate it's a SELECT statement
            if !matches!(cached.statement.as_ref(), Statement::Select(_)) {
                return Err(Error::InvalidArgument(
                    "View definition is not a SELECT statement".to_string(),
                ));
            }
            if cached.params.count > 0 {
                return Err(view_parameters());
            }
            check_view_reads_now(&cached.statement)?;
            return Ok(cached);
        }

        // Text past a user's nesting limits parses without them, kept out of the cache users read
        let (statements, cached) = match crate::parser::parse_sql(view_query) {
            Ok(statements) => (statements, true),
            Err(_) => (
                crate::parser::parse_written_sql(view_query).map_err(|e| {
                    Error::InvalidArgument(format!("Failed to parse view query: {}", e))
                })?,
                false,
            ),
        };

        // The view query should be a single SELECT statement
        if statements.len() != 1 {
            return Err(Error::InvalidArgument(
                "View definition must contain exactly one statement".to_string(),
            ));
        }

        // Validate it's a SELECT statement
        if !matches!(&statements[0], Statement::Select(_)) {
            return Err(Error::InvalidArgument(
                "View definition is not a SELECT statement".to_string(),
            ));
        }

        if statements[0].param_count() > 0 {
            return Err(view_parameters());
        }
        check_view_reads_now(&statements[0])?;

        // Wrap in Arc and cache (single allocation, no clone)
        let stmt_arc = Arc::new(statements.into_iter().next().unwrap());

        // Cache the parsed statement for future use
        Ok(match cached {
            true => self
                .query_cache
                .put(view_query, stmt_arc, ParamSlots::default()),
            false => CachedPlanRef::new(stmt_arc, ParamSlots::default()),
        })
    }

    /// Refuse a view read one view too deep, before its nesting overflows the stack
    pub(in crate::executor) fn check_view_depth(ctx: &ExecutionContext) -> Result<()> {
        if ctx.view_depth() >= MAX_VIEW_DEPTH {
            return Err(Error::InvalidArgument(format!(
                "Maximum view nesting depth ({}) exceeded",
                MAX_VIEW_DEPTH
            )));
        }
        Ok(())
    }

    /// The rows of a view's own query, one view deeper than `ctx`
    pub(in crate::executor) fn execute_view_body(
        &self,
        view_def: &ViewDefinition,
        ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        Self::check_view_depth(ctx)?;

        // Parse the view's query using cache (an Arc clone of its plan, no clone)
        let view_plan = self.parse_view_statement(&view_def.query)?;
        let view_select = match view_plan.statement.as_ref() {
            Statement::Select(s) => s,
            _ => unreachable!("parse_view_statement validates this is a SELECT"),
        };

        // Execute the view's query with incremented depth, under its own plan;
        // its reader may stop early, as CREATE VIEW reads no row of it
        let nested_ctx = ctx.with_incremented_view_depth();
        let result = self.execute_source_statement(
            view_select,
            &nested_ctx,
            Some(&view_plan.classification),
            Some(&view_plan.compiled),
            CacheReadAhead::Off,
        )?;
        let columns = match view_def.columns() {
            Some(columns) => columns,
            None => view_def.record_columns(result.columns().to_vec()),
        };
        if columns.len() != result.columns().len() {
            return Err(Error::InvalidArgument(format!(
                "view '{}' has {} columns but its query now gives {}: create the view again",
                view_def.original_name,
                columns.len(),
                result.columns().len()
            )));
        }
        if columns == result.columns() {
            return Ok(result);
        }
        Ok(Box::new(AliasedResult::renamed(result, columns.to_vec())))
    }

    /// The column names of a VALUES source
    pub(in crate::executor) fn values_columns(values_source: &ValuesTableSource) -> Vec<String> {
        // Determine column names
        let num_columns = if values_source.rows.is_empty() {
            0
        } else {
            values_source.rows[0].len()
        };

        if !values_source.column_aliases.is_empty() {
            // Use provided column aliases
            values_source
                .column_aliases
                .iter()
                .map(|id| id.value.to_string())
                .collect()
        } else {
            // Generate default column names: column1, column2, ...
            (1..=num_columns).map(|i| format!("column{}", i)).collect()
        }
    }

    /// The rows of table `name` read AS OF, every column in the table's
    /// order, at the point `as_of` names under the statement's cut: every
    /// row, read through the statement's transaction, or a system-versioned
    /// table's at a time, where those `asks` has no use for may be missing
    pub(crate) fn as_of_rows(
        &self,
        name: &str,
        as_of: &AsOfClause,
        asks: SourceAsks<'_>,
        ctx: &ExecutionContext,
    ) -> Result<(Vec<String>, AsOfAnswer)> {
        // A statement entered without a cut, through a caller's own plan, takes its own
        let own;
        let cut = match ctx.historical_cut() {
            Some(cut) => cut,
            None => {
                own = self.statement_cut(&[(name, as_of)], ctx)?;
                &own
            }
        };
        let point = match cut.time_of(name, as_of)? {
            Some(read) => {
                let time = read.time.clone()?;
                #[cfg(feature = "test-failpoints")]
                crate::executor::failpoints::as_of_resolving();
                match (read.versioned, self.engine.is_versioned_table(name)) {
                    (_, true) => return self.versioned_rows(name, time, asks, ctx),
                    (true, false) => {
                        return Err(Error::SchemaChanged {
                            table: name.to_string(),
                        })
                    }
                    (false, false) => {
                        (self.engine.registry_ref()).point_at_time(time, cut.bounds())?
                    }
                }
            }
            None => self.as_of_point(as_of, cut.bounds(), ctx)?,
        };
        let columns = self
            .engine
            .get_table_schema(name)
            .map_err(|e| match e {
                Error::TableNotFound(_) => Error::TableOrViewNotFound(name.to_string()),
                other => other,
            })?
            .column_names_owned()
            .to_vec();
        let active = self.active_transaction.lock();
        let deadline = ctx.deadline_of_call();
        let mut rows = match (active.as_ref(), ctx.statement_snapshot()) {
            (Some(tx), _) => tx.transaction.rows_at(name, &point, deadline)?,
            (None, Some(snapshot)) => {
                drop(active);
                snapshot.rows_at(name, &point, deadline)?
            }
            (None, None) => {
                drop(active);
                self.begin_transaction()?.rows_at(name, &point, deadline)?
            }
        };
        // A read whose last charge read no clock is checked once more
        deadline.check()?;
        // The rows come in row id order, which an ORDER BY's ties keep
        if !rows.is_sorted_by_key(|(id, _)| *id) {
            rows.sort_unstable_by_key(|(id, _)| *id);
        }
        Ok((columns, AsOfAnswer::Rows(rows, false)))
    }

    /// The error for AS OF on `name`, a view or a CTE: AS OF reads a table
    pub(crate) fn as_of_not_a_table(name: &str) -> Error {
        Error::invalid_argument(format!(
            "AS OF reads a table, and '{name}' is a view or a CTE"
        ))
    }

    /// The point an AS OF value names, resolved against the bounds `cut`
    fn as_of_point(
        &self,
        as_of: &AsOfClause,
        cut: HistoricalCut,
        ctx: &ExecutionContext,
    ) -> Result<ReadPoint> {
        let value = super::expression::evaluate_once(&as_of.value, Some(ctx))?;
        #[cfg(feature = "test-failpoints")]
        crate::executor::failpoints::as_of_resolving();
        let registry = self.engine.registry();
        match as_of.as_of_type.to_uppercase().as_str() {
            "TRANSACTION" => match value {
                Value::Integer(txn_id) => registry.point_of_transaction(txn_id, cut),
                _ => Err(Error::invalid_argument(
                    "AS OF TRANSACTION requires integer value",
                )),
            },
            "TIMESTAMP" => registry.point_at_time(time_of_value(value)?, cut),
            _ => Err(Error::invalid_argument(format!(
                "Unsupported AS OF type: {}",
                as_of.as_of_type
            ))),
        }
    }
}
