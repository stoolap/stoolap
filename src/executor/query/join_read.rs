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
use crate::common::names::eq_names;
use crate::common::CompactArc;
use crate::core::{Error, Result, Row, RowVec, Value};
use crate::executor::context::{ExecutionContext, StatementSnapshot};
use crate::executor::expression::RowFilter;
use crate::executor::index_optimizer::IN_CANDIDATE_CAP;
use crate::executor::join_executor::StatementRun;
use crate::executor::operators::index_nested_loop::IndexLookupStrategy;
use crate::executor::prepared_select::SideRows;
use crate::executor::query_cache::{CompiledExecution, NestedPlan};
use crate::executor::query_classification::get_classification;
use crate::executor::result::FilteredResult;
use crate::executor::utils::{
    bare_name, combine_predicates_with_and, find_sole_column, get_table_alias_from_expr,
};
use crate::executor::Executor;
use crate::expr::compiler::{CompileContext, CompileError, ExprCompiler};
use crate::expr::vm::ExprVM;
use crate::functions::global_registry;
use crate::parser::ast::*;
use crate::parser::reads::mentions_subquery;
use crate::parser::text::{dummy_token, qualified};
use crate::parser::token::TokenType;
use crate::storage::mvcc::version_store::LayoutToken;
use crate::storage::traits::result::ExecutorResult;
use crate::storage::traits::transaction::{StatementTable, TableUse};
use crate::storage::traits::QueryResult;

use super::join::{JoinReadMode, LeftWindow};
use super::join_columns::side_column;
use super::join_plan::true_for_no_row;
use super::semantic::CacheReadAhead;

/// An outer side fetched for a join: the result, its qualified columns,
/// whether the limit and offset were applied, and the layout of a table
type OuterFetch<'a> = (SideRows<'a>, Vec<String>, bool, Option<LayoutToken>);

/// How a join reads one of its sides: its conditions as the WHERE gives
/// them, and the statement's run with the side's number when the blocks
/// hold those conditions
#[derive(Clone, Copy)]
pub(super) struct SideRead<'p, 'a> {
    pub(super) filter: Option<&'p Expression>,
    pub(super) run: Option<(StatementRun<'a>, usize)>,
    /// The join's plan of the side, when the side runs as a statement
    pub(super) plan: Option<&'p NestedPlan>,
    /// The join's plan of the side run as a statement without `filter`
    pub(super) bare: Option<&'p NestedPlan>,
    /// A side that is a join keeps both columns of a pair it merges
    pub(super) apart: bool,
    pub(super) zero_tvf_rows: bool,
    pub(super) read_ahead: CacheReadAhead,
}

/// The most rows an outer side may hold for a join without a LIMIT to
/// narrow its inner side by the inner table's candidates
pub(in crate::executor) const SMALL_OUTER_ROWS: usize = 1024;

/// Inner rows a table without sealed rows must hold per row of the largest
/// small outer before a small outer narrows it: a key read costs about what
/// its scan pays for 17 rows, 45 under a pushed filter
pub(in crate::executor) const HOT_INNER_ROWS_PER_KEY: usize = 64;

/// A small outer side the join ran and handed on to the standard join
pub(super) struct PreparedSide<'a> {
    pub(super) rows: PreparedRows<'a>,
    pub(super) columns: Vec<String>,
    /// The side is the join's right side
    pub(super) is_right: bool,
}

/// A prepared side's rows: unread, read in part with the rest still in
/// its result, or held for more than one reader
pub(super) enum PreparedRows<'a> {
    Unread(SideRows<'a>),
    Partial(Vec<Row>, SideRows<'a>),
    Shared(CompactArc<Vec<Row>>),
}

impl<'a> PreparedRows<'a> {
    /// The rows of `result` held when there are at most `SMALL_OUTER_ROWS`,
    /// else the result as far as it was read. A result that knows its length
    /// is taken whole or not at all; any other is read one row past the cap
    pub(super) fn read_small(mut result: SideRows<'a>) -> Result<Self> {
        if let SideRows::Plain(plain) = &mut result
            && let Some(len) = plain.exact_len()
        {
            if len <= SMALL_OUTER_ROWS
                && let Some(rows) = plain.try_into_arc_rows()
            {
                return Ok(PreparedRows::Shared(rows));
            }
            return Ok(PreparedRows::Unread(result));
        }
        let mut head = Vec::new();
        while head.len() <= SMALL_OUTER_ROWS {
            let Some(row) = result.next_row()? else { break };
            head.push(row);
        }
        if head.len() <= SMALL_OUTER_ROWS {
            Ok(PreparedRows::Shared(CompactArc::new(head)))
        } else {
            Ok(PreparedRows::Partial(head, result))
        }
    }

    pub(super) fn into_rows(self, deadline: Deadline) -> Result<CompactArc<Vec<Row>>> {
        match self {
            PreparedRows::Unread(result) => result.into_arc(deadline, None),
            PreparedRows::Partial(mut rows, mut rest) => {
                while let Some(row) = rest.next_row()? {
                    deadline.charge(DeadlineSite::Result, 1)?;
                    rows.push(row);
                }
                Ok(CompactArc::new(rows))
            }
            PreparedRows::Shared(rows) => Ok(rows),
        }
    }
}

impl SideRows<'_> {
    pub(super) fn into_arc(
        self,
        deadline: Deadline,
        cap: Option<usize>,
    ) -> Result<CompactArc<Vec<Row>>> {
        match self {
            Self::Plain(result) => match cap {
                Some(cap) => Executor::first_rows(result, cap),
                None => Executor::materialize_result_arc(result, deadline),
            },
            Self::Filtered(mut source) => {
                let mut rows = Vec::new();
                while cap.is_none_or(|cap| rows.len() < cap) {
                    let Some(row) = source.next_row()? else { break };
                    rows.push(row);
                }
                Ok(CompactArc::new(rows))
            }
        }
    }
}

impl Executor {
    /// The statement a joined side runs as: a SELECT * of its join, with
    /// `filter` as its WHERE
    fn joined_side_statement(
        join: &JoinTableSource,
        filter: Option<&Expression>,
    ) -> SelectStatement {
        SelectStatement {
            param_count: 0,
            token: dummy_token("SELECT", TokenType::Keyword),
            distinct: false,
            distinct_on: vec![],
            columns: vec![Expression::Star(StarExpression {
                token: dummy_token("*", TokenType::Punctuator),
            })],
            with: None,
            table_expr: Some(Box::new(Expression::JoinSource(Box::new(join.clone())))),
            where_clause: filter.cloned().map(Box::new),
            group_by: GroupByClause::default(),
            having: None,
            window_defs: vec![],
            order_by: vec![],
            limit: None,
            offset: None,
            set_operations: vec![],
            prepared: None,
        }
    }

    /// The rows of `join`, a side that is itself a join, each table's columns
    /// in turn: a SELECT * of it where `filter` holds, held in `compiled`
    /// when it has a plan. Read `apart`, a NATURAL or USING join in it keeps
    /// both columns of a pair
    fn joined_side_rows(
        &self,
        join: &JoinTableSource,
        ctx: &ExecutionContext,
        filter: Option<&Expression>,
        compiled: Option<&parking_lot::RwLock<CompiledExecution>>,
        mode: JoinReadMode,
    ) -> Result<(Box<dyn QueryResult>, Vec<String>)> {
        let select_all = Self::joined_side_statement(join, filter);
        let classification = get_classification(&select_all);
        let (result, columns, _, _) =
            self.execute_join_source(join, &select_all, ctx, &classification, compiled, mode)?;
        Ok((result, columns.to_vec()))
    }

    /// Execute a table expression with optional filter pushdown
    /// This is used by JOIN to push WHERE predicates to individual table scans
    pub(crate) fn execute_table_expression_with_filter(
        &self,
        expr: &Expression,
        ctx: &ExecutionContext,
        filter: Option<&Expression>,
    ) -> Result<(Box<dyn QueryResult>, Vec<String>)> {
        match expr {
            Expression::TableSource(ts) => {
                // Check if this is a CTE from context (for subqueries referencing outer CTEs)
                let table_name = &ts.name.value_lower;
                if let Some((columns, rows)) = ctx.get_cte_by_lower(table_name) {
                    if ts.as_of.is_some() {
                        return Err(Self::as_of_not_a_table(table_name));
                    }
                    // Get the alias for column prefixing
                    let table_alias = ts
                        .alias
                        .as_ref()
                        .map(|a| a.value.clone())
                        .unwrap_or_else(|| ts.name.value.clone());
                    let qualified_columns: Vec<String> = columns
                        .iter()
                        .map(|col| qualified(&table_alias, col))
                        .collect();

                    // Apply filter to CTE data if present, or convert to RowVec
                    let result: Box<dyn QueryResult> = if let Some(filter_expr) = filter {
                        // Need to clone matching rows
                        // Must apply execution context for parameter support
                        // Use qualified_columns for filter column resolution since WHERE clause
                        // has qualified names like "ds.avg_salary" not just "avg_salary"
                        let row_filter = Self::side_filter(filter_expr, &qualified_columns, ctx)?;
                        // CTE stores CompactArc<Vec<(i64, Row)>>, filter on the Row part
                        let mut filtered_rows = RowVec::with_capacity(rows.len());
                        for (id, row) in rows.iter() {
                            if row_filter.matches_checked(row)? {
                                filtered_rows.push((*id, row.clone()));
                            }
                        }
                        Box::new(ExecutorResult::new(columns.to_vec(), filtered_rows))
                    } else {
                        // Convert CTE CompactArc<Vec<(i64, Row)>> to RowVec
                        let rows_vec = RowVec::from_vec((**rows).clone());
                        Box::new(ExecutorResult::new(columns.to_vec(), rows_vec))
                    };

                    return Ok((result, qualified_columns));
                }

                // Check if this is actually a view (for JOINs that reference views)
                if let Some(view_def) = self.engine.get_view_lowercase(table_name)? {
                    if ts.as_of.is_some() {
                        return Err(Self::as_of_not_a_table(table_name));
                    }
                    let result = self.execute_view_body(&view_def, ctx)?;
                    let columns = result.columns().to_vec();

                    // Prefix column names with view alias (or view name if no alias)
                    let table_alias = ts
                        .alias
                        .as_ref()
                        .map(|a| a.value.clone())
                        .unwrap_or_else(|| ts.name.value.clone());
                    let qualified_columns: Vec<String> = columns
                        .iter()
                        .map(|col| qualified(&table_alias, col))
                        .collect();
                    // The filter pushed to this side applies to the view's
                    // rows the way it does to a CTE's
                    let result: Box<dyn QueryResult> = match filter {
                        Some(filter_expr) => {
                            let row_filter =
                                Self::side_filter(filter_expr, &qualified_columns, ctx)?;
                            Box::new(FilteredResult::from_filter(result, row_filter))
                        }
                        None => result,
                    };
                    return Ok((result, qualified_columns));
                }
                Err(Self::side_without_blocks())
            }
            _ => Err(Self::side_without_blocks()),
        }
    }

    /// A join side over a table, VALUES list or table function is read
    /// through the join's blocks
    #[cold]
    fn side_without_blocks() -> Error {
        Error::internal("a join side over a source was read without its blocks")
    }

    /// A filter over a join side's `columns`, compiled from `filter`
    fn side_filter(
        filter: &Expression,
        columns: &[String],
        ctx: &ExecutionContext,
    ) -> Result<RowFilter> {
        let program = super::aggregation::compile_over_slots(
            filter,
            columns,
            global_registry(),
            None,
            false,
            None,
        )?;
        Ok(RowFilter::from_program(program).with_context(ctx))
    }

    /// The `window` of a GROUP BY + LIMIT join's left side `expr`. Unless
    /// read `consistent`, its boundary row is read again first, and a commit
    /// that moved it gives None
    pub(super) fn left_chunk<'a>(
        &self,
        expr: &Expression,
        ctx: &ExecutionContext,
        side: SideRead<'_, 'a>,
        window: &LeftWindow,
        consistent: bool,
    ) -> Result<Option<OuterFetch<'a>>> {
        if consistent || window.offset == 0 {
            let read = Some(window.cap);
            return self
                .read_join_side(expr, ctx, side, None, read, window.offset)
                .map(Some);
        }
        let Some(boundary) = &window.boundary else {
            return Ok(None);
        };
        let read = Some(window.cap.saturating_add(1));
        let (mut more, columns, bounded, token) =
            self.read_join_side(expr, ctx, side, None, read, window.offset - 1)?;
        let unmoved = more
            .next_row()?
            .is_some_and(|row| row.as_slice() == boundary.as_slice());
        Ok(unmoved.then_some((more, columns, bounded, token)))
    }

    /// Execute a table expression with optional filter, row limit and row offset.
    /// The flag says whether the limit and offset were applied: only a plain
    /// table takes them; a CTE, a view, a subquery or a table function comes
    /// back whole and cannot be fetched again from an offset. A plain table
    /// also gives the layout its rows were read in.
    /// A join side's rows with the `extra` conditions the join adds: read
    /// through the statement's blocks when they hold the side's conditions,
    /// else with its filter, from the `offset`-th up to `limit` rows
    pub(super) fn read_join_side<'a>(
        &self,
        expr: &Expression,
        ctx: &ExecutionContext,
        side: SideRead<'_, 'a>,
        extra: Option<&Expression>,
        limit: Option<usize>,
        offset: usize,
    ) -> Result<OuterFetch<'a>> {
        let zero = side.zero_tvf_rows && matches!(expr, Expression::FunctionTableSource(_));
        // A side the blocks read as rows is read by the one read below, as the
        // general path reads it, with its conditions without a block; the
        // ones with a block that it keeps are asked of the rows as they come,
        // which the read's limit cannot count
        let rows = side
            .run
            .filter(|(run, index)| run.blocks.rows_sides()[*index]);
        let side = match rows {
            Some(_) => SideRead { run: None, ..side },
            None => side,
        };
        let (limit, offset) = match rows.filter(|(run, index)| run.blocks.side_asks(*index)) {
            Some(_) => (None, 0),
            None => (limit, offset),
        };
        // A side read from the source the blocks prepared; the conditions the
        // join adds to this read are asked of its rows, which no cut reads
        // before them
        if let Some((run, index)) = rows {
            let alias = get_table_alias_from_expr(expr);
            let cut = match (zero, extra) {
                (true, _) => (Some(0), 0),
                (false, Some(_)) => (None, 0),
                (false, None) => (limit, offset),
            };
            let read = self.join_sourced_side_rows(
                run.blocks,
                run.run,
                index,
                (alias.as_deref().unwrap_or_default(), ctx),
                cut,
            )?;
            if let Some((result, bounded)) = read {
                let columns: Vec<String> = (result.columns().iter())
                    .map(|c| match &alias {
                        Some(alias) => qualified(alias, c),
                        None => c.clone(),
                    })
                    .collect();
                let Some(extra) = extra else {
                    return Ok((SideRows::Plain(result), columns, bounded, None));
                };
                let filter = Self::side_filter(extra, &columns, ctx)?;
                let result = Box::new(FilteredResult::from_filter(result, filter));
                return Ok((SideRows::Plain(result), columns, false, None));
            }
        }
        if zero && let Expression::FunctionTableSource(function) = expr {
            let alias = &function.alias.as_ref().unwrap_or(&function.function).value;
            let (result, columns) = if Self::side_with_subquery(expr).is_some() {
                let bare = NestedPlan::default();
                let (result, columns, _) = self.statement_side_rows(
                    (expr, Some(alias)),
                    ctx,
                    (None, None),
                    (Some(0), 0),
                    side.bare.unwrap_or(&bare),
                )?;
                (result, columns)
            } else {
                let (result, columns) = self.tvf_rows(function, None, None, Some(0), ctx)?;
                let columns = columns.iter().map(|name| qualified(alias, name)).collect();
                (result, columns)
            };
            if let Some(filter) = side.filter {
                let scope = CompileContext::new(&columns, global_registry());
                ExprCompiler::new(&scope)
                    .compile(filter)
                    .map_err(|err| match err {
                        CompileError::ColumnNotFound(name) => Error::ColumnNotFound(name),
                        CompileError::Ambiguous(name) => {
                            super::prepared_select::ambiguous_column(&name)
                        }
                        err => Error::internal(format!("Compile error: {err}")),
                    })?;
            }
            if let Some(filter) = extra {
                Self::side_filter(filter, &columns, ctx)?;
            }
            let result = if let Some((run, index)) = rows {
                self.join_source_side_rows(run.blocks, run.run, index, (expr, result), ctx)?
            } else {
                SideRows::Plain(result)
            };
            return Ok((result, columns, true, None));
        }
        // Any other side the blocks hold is a table they scan
        if let Some((run, index)) = side.run {
            let (Some(where_), Expression::TableSource(ts)) = (run.blocks.table_where(index), expr)
            else {
                return Err(Error::internal("a join side read without its schema"));
            };
            let alias = ts.alias.as_ref().unwrap_or(&ts.name).value.as_str();
            let table = (ts.name.value_lower.as_str(), alias);
            let read = (
                ctx,
                side.filter,
                side.read_ahead == CacheReadAhead::Whole,
                side.read_ahead.first_rows(),
            );
            let side = (index, where_);
            let (result, token) =
                self.join_side_rows(run.blocks, run.run, side, table, read, extra, limit, offset)?;
            let columns = result
                .columns()
                .iter()
                .map(|c| qualified(alias, c))
                .collect();
            return Ok((result, columns, limit.is_some(), Some(token)));
        }
        let both;
        let filter = match (side.filter, extra) {
            (Some(filter), Some(extra)) => {
                both = combine_predicates_with_and(vec![filter.clone(), extra.clone()]);
                both.as_ref()
            }
            (filter, extra) => filter.or(extra),
        };
        // A joined side runs as a join of its own, under the plan it holds,
        // both columns of a pair it merges kept as the blocks read them
        let nested = match (rows, expr) {
            (Some(_), Expression::JoinSource(join)) => Some((join, true)),
            (None, Expression::JoinSource(join)) => Some((join, side.apart)),
            _ => None,
        };
        // A derived table runs under the plan it holds
        let derived = match expr {
            Expression::SubquerySource(ss) => Some((ss, side.plan)),
            _ => None,
        };
        let fetched = match (nested, derived) {
            (Some((join, apart)), _) => {
                let compiled = side.plan.map(NestedPlan::slot);
                let mode = JoinReadMode {
                    apart,
                    zero_tvf_rows: side.zero_tvf_rows,
                    ..JoinReadMode::default()
                };
                let (result, columns) =
                    self.joined_side_rows(join, ctx, side.filter, compiled, mode)?;
                (result, columns, false, None)
            }
            (None, Some((ss, plan))) => {
                let (result, columns) =
                    self.derived_side_rows(ss, ctx, filter, plan, side.read_ahead)?;
                (result, columns, false, None)
            }
            // A held statement is one statement: the side's with its own
            // condition, or without one
            (None, None) => match (
                Self::side_with_subquery(expr),
                side.filter.map_or(side.bare, |_| side.plan),
            ) {
                (Some(alias), Some(plan)) => {
                    let conditions = (side.filter, extra);
                    let (result, columns, bounded) = self.statement_side_rows(
                        (expr, alias),
                        ctx,
                        conditions,
                        (limit, offset),
                        plan,
                    )?;
                    (result, columns, bounded, None)
                }
                _ => {
                    let (result, columns) =
                        self.execute_table_expression_with_filter(expr, ctx, filter)?;
                    (result, columns, false, None)
                }
            },
        };
        if let Some((run, index)) = rows {
            let (result, columns, bounded, _) = fetched;
            let result =
                self.join_source_side_rows(run.blocks, run.run, index, (expr, result), ctx)?;
            return Ok((result, columns, bounded, None));
        }
        let (result, columns, bounded, token) = fetched;
        Ok((SideRows::Plain(result), columns, bounded, token))
    }

    /// Read a pruned side for its columns, not a nested join's rows or a TVF's arguments.
    pub(super) fn read_pruned_join_side<'a>(
        &self,
        expr: &Expression,
        ctx: &ExecutionContext,
        side: SideRead<'_, 'a>,
        none: &Expression,
    ) -> Result<SideRows<'a>> {
        if let Expression::JoinSource(join) = expr {
            let mode = JoinReadMode {
                apart: side.apart,
                no_rows: true,
                zero_tvf_rows: false,
            };
            let plan = side.bare.map(NestedPlan::slot);
            return self
                .joined_side_rows(join, ctx, None, plan, mode)
                .map(|(rows, _)| SideRows::Plain(rows));
        }
        let function = matches!(expr, Expression::FunctionTableSource(_));
        if function && Self::side_with_subquery(expr).is_some() {
            // The synthetic FALSE is not the side's cached WHERE.
            let plan = NestedPlan::default();
            let side = SideRead {
                filter: Some(none),
                plan: Some(&plan),
                ..side
            };
            self.read_join_side(expr, ctx, side, None, Some(0), 0)
                .map(|(rows, ..)| rows)
        } else {
            self.read_join_side(expr, ctx, side, None, function.then_some(0), 0)
                .map(|(rows, ..)| rows)
        }
    }

    /// A SELECT * of `source`, with `filter` as its WHERE
    fn select_all_of(source: Expression, filter: Option<&Expression>) -> SelectStatement {
        SelectStatement {
            param_count: 0,
            token: dummy_token("SELECT", TokenType::Keyword),
            distinct: false,
            distinct_on: vec![],
            columns: vec![Expression::Star(StarExpression {
                token: dummy_token("*", TokenType::Punctuator),
            })],
            with: None,
            table_expr: Some(Box::new(source)),
            where_clause: filter.map(|f| Box::new(f.clone())),
            group_by: GroupByClause::default(),
            having: None,
            window_defs: vec![],
            order_by: vec![],
            limit: None,
            offset: None,
            set_operations: vec![],
            prepared: None,
        }
    }

    /// The VALUES list or table function `source` of a join's side when a
    /// value or an argument of it holds a subquery, with the name its
    /// columns are qualified by; None for any other side
    fn side_with_subquery(source: &Expression) -> Option<Option<&str>> {
        match source {
            Expression::ValuesSource(vs) if vs.rows.iter().flatten().any(mentions_subquery) => {
                Some(vs.alias.as_ref().map(|a| a.value.as_str()))
            }
            Expression::FunctionTableSource(tvf) if tvf.arguments.iter().any(mentions_subquery) => {
                Some(Some(
                    tvf.alias.as_ref().unwrap_or(&tvf.function).value.as_str(),
                ))
            }
            _ => None,
        }
    }

    /// The rows of the join side `source`, a SELECT * of it run under the
    /// join's `plan` for the side, so a subquery in it runs as that
    /// statement's block, and its columns qualified by `alias`. The side's
    /// own `filter`, the same every read, is that statement's WHERE, which
    /// narrows the source as it is read; `extra`, which the join adds to
    /// this read, is applied to its rows. A table function's rows are cut as
    /// its general read cuts them, with whether `limit` and `offset` were
    /// applied
    fn statement_side_rows(
        &self,
        (source, alias): (&Expression, Option<&str>),
        ctx: &ExecutionContext,
        (filter, extra): (Option<&Expression>, Option<&Expression>),
        (limit, offset): (Option<usize>, usize),
        plan: &NestedPlan,
    ) -> Result<(Box<dyn QueryResult>, Vec<String>, bool)> {
        let keeps_none =
            |c: Option<&Expression>| c.is_some_and(|c| true_for_no_row(c, ctx, global_registry()));
        // A VALUES list is read whole, as its general read reads it: a read
        // again would evaluate its values again
        let first = match (source, filter, extra) {
            (Expression::FunctionTableSource(_), ..) if keeps_none(filter) || keeps_none(extra) => {
                Some(0)
            }
            (Expression::FunctionTableSource(_), None, None) => {
                limit.map(|limit| limit.saturating_add(offset))
            }
            _ => None,
        };
        // The cut is a parameter past the statement's own, so every read of
        // the plan runs one statement
        let mut cut = ctx.clone();
        cut.add_param(Value::Integer(
            first.map_or(i64::MAX, |first| i64::try_from(first).unwrap_or(i64::MAX)),
        ));
        let mut select_all = Self::select_all_of(source.clone(), filter);
        select_all.limit = Some(Box::new(super::dml::answer_parameter(cut.params().len())));
        let result = self.execute_source_statement(
            &select_all,
            &cut,
            None,
            Some(plan),
            CacheReadAhead::Off,
        )?;
        let columns: Vec<String> = (result.columns().iter())
            .map(|c| match alias {
                Some(alias) => qualified(alias, bare_name(c)),
                None => bare_name(c).to_string(),
            })
            .collect();
        let bounded = first.is_some();
        let skip = if bounded { offset } else { 0 };
        if extra.is_none() && skip == 0 {
            return Ok((result, columns, bounded));
        }
        let program = match extra {
            Some(extra) => {
                let program = super::aggregation::compile_over_slots(
                    extra,
                    &columns,
                    global_registry(),
                    None,
                    false,
                    None,
                )?;
                Some(crate::expr::program::Program::bound(program, ctx.params()))
            }
            None => None,
        };
        let mut vm = ExprVM::new();
        let mut kept = RowVec::new();
        let mut skipped = 0;
        for (id, row) in Self::materialize_result(result, ctx.deadline_of_call())? {
            if let Some(program) = &program {
                let exec = super::aggregation::slot_context(&row, ctx);
                if !vm.execute_bool_checked(program, &exec)? {
                    continue;
                }
            }
            if skipped < skip {
                skipped += 1;
                continue;
            }
            kept.push((id, row));
        }
        let result = ExecutorResult::new(columns.clone(), kept);
        Ok((Box::new(result), columns, bounded))
    }

    /// A derived table's rows and its columns qualified by its alias, those
    /// `filter` passes, its statement run under `plan` when it holds one,
    /// read ahead for the semantic cache when the join reads it `whole`
    fn derived_side_rows(
        &self,
        ss: &SubqueryTableSource,
        ctx: &ExecutionContext,
        filter: Option<&Expression>,
        plan: Option<&NestedPlan>,
        read_ahead: CacheReadAhead,
    ) -> Result<(Box<dyn QueryResult>, Vec<String>)> {
        let stmt = &ss.subquery;
        // A side with a filter is read whole below; a probe the cache keeps
        // no answer of is still one the join may stop reading early
        let read_ahead = match read_ahead {
            CacheReadAhead::SmallProbe | CacheReadAhead::FirstRows if filter.is_some() => {
                CacheReadAhead::Off
            }
            CacheReadAhead::SmallProbe
                if !matches!(stmt.table_expr.as_deref(), Some(Expression::TableSource(_)))
                    || !super::derived_merge::merges_inner(stmt) =>
            {
                CacheReadAhead::FirstRows
            }
            other => other,
        };
        let subquery_ctx = ctx.with_incremented_query_depth();
        let result = self.execute_source_statement(stmt, &subquery_ctx, None, plan, read_ahead)?;
        let columns = result.columns().to_vec();

        // Prefix column names with subquery alias (required for proper ON condition resolution)
        // Without this, ON a.id = b.id cannot resolve qualified column names
        let qualified_columns: Vec<String> = if let Some(alias) = &ss.alias {
            columns
                .iter()
                .map(|col| qualified(&alias.value, col))
                .collect()
        } else {
            columns.clone()
        };

        // Apply filter to subquery result if present
        // This is needed when WHERE clause conditions are pushed down to subquery sources
        if let Some(filter_expr) = filter {
            // Use qualified_columns for filter column resolution since WHERE clause
            // has qualified names like "ds.avg_salary" not just "avg_salary"
            let row_filter = Self::side_filter(filter_expr, &qualified_columns, ctx)?;
            // Materialize and filter - materialized is RowVec = Vec<(i64, Row)>
            let mut materialized = Self::materialize_result(result, ctx.deadline_of_call())?;
            row_filter.retain_checked(&mut materialized)?;
            let filtered_result: Box<dyn QueryResult> =
                Box::new(ExecutorResult::new(columns, materialized));
            return Ok((filtered_result, qualified_columns));
        }

        Ok((result, qualified_columns))
    }

    /// Materialize a result into a RowVec
    pub(crate) fn materialize_result(
        mut result: Box<dyn QueryResult>,
        deadline: Deadline,
    ) -> Result<RowVec> {
        // Pre-allocate based on estimate to avoid reallocations
        let mut rows = if let Some(estimate) = result.estimated_count() {
            RowVec::with_capacity(estimate)
        } else {
            RowVec::new()
        };
        let mut row_id = 0i64;
        while result.next() {
            deadline.charge(DeadlineSite::Result, 1)?;
            rows.push((row_id, result.take_row()));
            row_id += 1;
        }
        // Surface runtime filter errors (e.g., invalid parameterized REGEXP)
        if let Some(err) = result.last_error() {
            return Err(err);
        }
        Ok(rows)
    }

    /// The inner table of a join: from the explicit transaction when one is
    /// active, so the join sees what the transaction changed, otherwise from
    /// the statement snapshot the outer side reads through; through `view`,
    /// the statement's, which writes what `table_use` says beside it
    pub(in crate::executor) fn join_table(
        &self,
        snapshot: &StatementSnapshot,
        name: &str,
        view: Option<&crate::storage::mvcc::registry::StatementView>,
        table_use: TableUse,
    ) -> Result<Box<dyn crate::storage::traits::Table>> {
        if let Some(active) = self.active_transaction.lock().as_ref() {
            return active.transaction.get_read_table_at(name, view, table_use);
        }
        snapshot.statement_table_at(name, view)
    }

    /// The rows of the inner table `name` whose columns of the key `pairs`
    /// hold one of the outer `rows`' keys, as an IN list of their primary
    /// keys qualified by `inner_alias`: an index over exactly the pairs'
    /// inner columns names them, each row's outer values read from its
    /// column of `columns`. None when no such index answers for this
    /// statement, the table holds the transaction's own changes, or no row
    /// is named; the pairs' lists then narrow alone
    #[allow(clippy::too_many_arguments)]
    pub(super) fn tuple_members(
        &self,
        (snapshot, ctx): (&StatementSnapshot, &ExecutionContext),
        name: &str,
        inner_alias: &str,
        pairs: &[(String, String)],
        rows: &[Row],
        columns: &[String],
    ) -> Result<Option<Expression>> {
        use crate::storage::traits::{CappedEqual, ProbeScratch};
        if pairs.len() < 2 {
            return Ok(None);
        }
        let Some(outer) = (pairs.iter())
            .map(|(_, outer)| find_sole_column(outer, columns))
            .collect::<Option<Vec<usize>>>()
        else {
            return Ok(None);
        };
        let table = self.join_table(snapshot, name, ctx.statement_view(), ctx.table_use())?;
        let schema = table.schema();
        let Some(pk) = schema.pk_column_index() else {
            return Ok(None);
        };
        if table.has_local_changes() {
            return Ok(None);
        }
        let inner: Vec<&str> = pairs.iter().map(|(inner, _)| inner.as_str()).collect();
        // Each key once: outer rows sharing one would spend the cap on its ids again
        let mut seen = ahash::AHashSet::with_capacity(rows.len());
        let mut keys = Vec::with_capacity(rows.len() * pairs.len());
        for row in rows {
            let Some(key) = (outer.iter())
                .map(|&at| row.get(at))
                .collect::<Option<smallvec::SmallVec<[&Value; 4]>>>()
            else {
                return Ok(None);
            };
            if seen.insert(key.clone()) {
                keys.extend(key.into_iter().cloned());
            }
        }
        let mut ids = Vec::new();
        let mut scratch = ProbeScratch::default();
        let found = table.equality_candidates_in(
            &inner,
            &keys,
            IN_CANDIDATE_CAP,
            &mut ids,
            &mut scratch,
        )?;
        if found != Some(CappedEqual::Copied) || ids.is_empty() {
            return Ok(None);
        }
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::executor::failpoints::tuple_members_read(ids.len());
        let ids: Vec<Value> = ids.into_iter().map(Value::Integer).collect();
        let column = side_column(inner_alias, &schema.columns[pk].name);
        Ok(Self::in_list_expression(column, &ids))
    }

    /// The inner table of an index join for one pass: a later pass reads it
    /// in the layout of the first, and the strategy planned on another
    /// handle must still name its key. None when it does not
    pub(super) fn index_join_inner(
        &self,
        snapshot: &StatementSnapshot,
        ctx: &ExecutionContext,
        name: &str,
        strategy: &IndexLookupStrategy,
        inner_key_col: &str,
        first: Option<LayoutToken>,
    ) -> Result<Option<Box<dyn crate::storage::traits::Table>>> {
        let table = self.join_table(snapshot, name, ctx.statement_view(), ctx.table_use())?;
        if first.is_some_and(|token| table.layout_token() != token) {
            return Err(Error::SchemaChanged {
                table: name.to_string(),
            });
        }
        let schema = table.schema();
        let is_pk = schema
            .pk_column_index()
            .is_some_and(|pk| eq_names(&schema.columns[pk].name_lower, inner_key_col));
        let holds = match strategy {
            IndexLookupStrategy::PrimaryKey => is_pk,
            // The same object: a recreated index shares no pointer with it
            IndexLookupStrategy::SecondaryIndex(planned) => {
                !is_pk
                    && table
                        .lookup_index_on_column(inner_key_col)
                        .is_some_and(|index| {
                            std::ptr::addr_eq(Arc::as_ptr(&index), Arc::as_ptr(planned))
                        })
            }
            // Resolved by the table on each probe
            IndexLookupStrategy::TableEquality { .. } => true,
        };
        Ok(holds.then_some(table))
    }

    /// The first `cap` rows of `result`, shared as they are when it holds no
    /// more; an error in the rows read is the result's
    pub(super) fn first_rows(
        mut result: Box<dyn QueryResult>,
        cap: usize,
    ) -> Result<CompactArc<Vec<Row>>> {
        if result.exact_len().is_some_and(|len| len <= cap)
            && let Some(rows) = result.try_into_arc_rows()
        {
            return Ok(rows);
        }
        let mut rows = Vec::new();
        while rows.len() < cap && result.next() {
            rows.push(result.take_row());
        }
        if let Some(err) = result.last_error() {
            return Err(err);
        }
        Ok(CompactArc::new(rows))
    }

    /// Materialize a result into an CompactArc<Vec<Row>> for zero-copy sharing with joins
    ///
    /// This method first tries to extract an Arc directly from the result (e.g., from CTE cache),
    /// falling back to iterating and collecting rows if not possible.
    pub(crate) fn materialize_result_arc(
        mut result: Box<dyn QueryResult>,
        deadline: Deadline,
    ) -> Result<CompactArc<Vec<Row>>> {
        // Try to extract Arc directly (zero-copy path for CTEs)
        if let Some(arc_rows) = result.try_into_arc_rows() {
            return Ok(arc_rows);
        }

        // Pre-allocate based on estimate to avoid reallocations
        let mut rows = if let Some(estimate) = result.estimated_count() {
            Vec::with_capacity(estimate)
        } else {
            Vec::new()
        };
        while result.next() {
            deadline.charge(DeadlineSite::Result, 1)?;
            rows.push(result.take_row());
        }
        // Surface runtime filter errors (e.g., invalid parameterized REGEXP)
        if let Some(err) = result.last_error() {
            return Err(err);
        }
        Ok(CompactArc::new(rows))
    }
}
