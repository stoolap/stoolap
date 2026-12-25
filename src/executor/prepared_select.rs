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

//! The prepared runner: a plain single-table SELECT, or a statement whose
//! subqueries a family takes, prepared once per cached plan into programs,
//! and run with each subquery as a block whose outer reads fill parameter
//! slots.

use parking_lot::RwLock;
use std::cell::{Cell, OnceCell, RefCell};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use crate::common::{KeyMap, KeySet};
use smallvec::SmallVec;

use crate::api::params::ParamVec;
use crate::common::names::eq_names;
use crate::common::{CompactArc, SmartString, StringMap};
use crate::core::predicate::{kind, KeySide, PredicateSet};
use crate::core::{
    is_rowid_name, DataType, Error, Operator, Result, Row, RowVec, Schema, SchemaColumn, Value,
    ROWID_NAME, ROWID_SLOT,
};
use crate::functions::aggregate::{CallTemplate, ColumnsKey, CompiledAggregate, GroupedAggregates};
use crate::functions::{global_registry, FunctionRegistry, Volatility};
use crate::parser::ast::*;
use crate::parser::scope::unknown_qualifier;
use crate::parser::token::{Position, Token, TokenType};
use crate::storage::expression::InListExpr;
use crate::storage::expression::{
    AndExpr, ComparisonExpr, ConstBoolExpr, Expression as StorageExpr,
};
use crate::storage::mvcc::engine::ViewDefinition;
use crate::storage::mvcc::index_plan;
use crate::storage::mvcc::version_store::LayoutToken;
use crate::storage::traits::transaction::TableUse;
use crate::storage::traits::{
    CappedEqual, Engine, ProbeScratch, QueryResult, ScanAccess, Scanner, Table, Transaction,
};

use super::aggregation::{
    aggregate_alias_key, aggregate_extra_args, aggregate_group_key, aggregate_slot_keys,
    check_grouped_reads, compile_over_slots, group_item_read, grouped_item, grouping_items,
    ungrouped_column, AggregatePath, CallInputs, FeedInput, GroupByItem, HeldFeed, HeldNames,
    Modifiers, PartRun, PostProjection, RowSource, SqlAggregateFunction, COUNT_STAR,
};
use super::context::{
    cache_block_answer, get_cached_block_answer, subquery_cache_tables, BlockAnswer, BlockOrigin,
    CteScope, ExecutionContext, ExistsKeys, ExistsOutcome, KeptMembers, MemberKeys, MemberSet,
    SubqueryStamp,
};
use super::expr_key::ExprKey;
use super::expression::{
    known_params, more_than_one_row, parameter_slot, CompareOp, CompileContext, CompileError,
    ExecuteContext, ExprCompiler, ExprVM, HeldOnce, Op, Program, QuantifiedMembers, RowComparison,
    RowFilter, RowMembers, RowTest, SharedProgram, SubqueryExecutor,
};
use super::operators::index_nested_loop::{crosses_inner_key, EQUALITY_CANDIDATE_CAP};
use super::planned_aggregate::{AggregatePlan, AggregateRead, GlobalSource};
use super::prepared_join::{JoinSide, JoinSides, Shelf, SideLeaf};
use super::projection::{Item, Projection};
use super::pushdown::{self, coerce_constant, read_as_column, scan_compares};
use super::query::{
    any_constant_term, has_constant_term, true_for_no_row, ColumnSource, FunctionRows,
    OutputLayout, ReadAhead,
};
use super::query_cache::{CompiledExecution, NestedPlan, PlanValidity};
use super::query_classification::{get_classification, QueryClassification};
use super::result::{
    AliasedResult, DistinctResult, DistinctRows, ExecutorResult, FilteredResult, LimitedResult,
    ProjectionResult, ScannerResult,
};
use super::utils::{
    bare_name, build_column_index_map, combine_predicates_with_and, expr_names_rowid,
    expression_contains_aggregate, extract_literal_value, flip_operator,
    for_each_qualified_star_column, get_table_alias_from_expr, infix_to_operator,
    is_aggregate_function, item_name, named_as_written, names_rowid, needed_columns,
    order_by_names_an_alias, qualified, qualified_reference, rowids_respelled, split_qualified,
    strip_table_qualifier, value_to_expression, visit_column_refs, visit_column_refs_outside,
    where_without_aggregates, QUALIFIER_SEP,
};
use super::volatility::{
    expression_draws_per_call, expression_volatility, statement_constant, statement_draws_per_call,
};
use super::window::{
    HeldWindow, WindowOutput, WindowPreGroupedState, WindowPreSortedState, WindowRows,
};
use super::Executor;
use crate::common::deadline::{Deadline, DeadlineSite};
use crate::planner::block::{self as block_plan, BlockRuns, CallRead};
use crate::planner::{
    distinct_values_column, keys_ordered_read, nearest_read, ordered_read, scan_choice, KeyRead,
    NearestRead, OrderedRead, Plan, PlanText, Read, ScanChoice, Step,
};
use crate::storage::mvcc::VersionStore;

/// Scopes one chain may hold: a block's own table and every enclosing one
const MAX_SCOPES: usize = 32;

/// The qualifier of a column the resolver bound: NUL, which the lexer
/// takes in no name, so no table or column can spell it
const RESOLVED: &str = "\u{0}";

/// Why a statement runs on the general path instead of the prepared one
pub(crate) type OutOfFamily = &'static str;

/// The rows, their columns, whether LIMIT and OFFSET were applied, how many
/// of the columns the statement shows, and their layout for an ORDER BY
type PreparedOutput = (
    Box<dyn crate::storage::traits::QueryResult>,
    CompactArc<Vec<String>>,
    bool,
    usize,
    Option<CompactArc<OutputLayout>>,
    // Whether its rows are already distinct
    bool,
);

/// The classifier's walk over one statement
struct Family<'a> {
    executor: &'a Executor,
    /// Every block's FROM that names a table, a view or a CTE
    blocks: RefCell<SmallVec<[&'a SimpleTableSource; 4]>>,
}

impl<'a> Family<'a> {
    /// One name
    fn one_table(
        table_expr: Option<&'a Expression>,
    ) -> std::result::Result<&'a SimpleTableSource, OutOfFamily> {
        let Some(Expression::TableSource(ts)) = table_expr else {
            return Err("FROM is not one table");
        };
        Ok(ts)
    }

    /// The statement's FROM: one table, view or CTE, a derived table, a
    /// VALUES list or a table function, whose subqueries are blocks of the
    /// statement; the statement of a view, a CTE or a derived table runs as
    /// any statement does; or none, which reads one row without columns
    fn statement_from(
        &self,
        table_expr: Option<&'a Expression>,
        found: &mut bool,
    ) -> std::result::Result<(), OutOfFamily> {
        match source_values(table_expr) {
            Some(values) => values
                .iter()
                .flatten()
                .try_for_each(|value| self.expression(value, 1, Site::Subqueries, found)),
            None => match table_expr {
                None
                | Some(
                    Expression::SubquerySource(_)
                    | Expression::ValuesSource(_)
                    | Expression::FunctionTableSource(_),
                ) => Ok(()),
                other => Self::one_table(other).map(drop),
            },
        }
    }

    /// A block's FROM: one table, view or CTE, a VALUES list or a table
    /// function, read once per run, or for each call when its values read an
    /// enclosing scope or hold a subquery, which the block's statement runs
    /// as its own; or none, which reads one row without columns
    fn block_from(
        &self,
        table_expr: Option<&'a Expression>,
    ) -> std::result::Result<(), OutOfFamily> {
        if let Some(values) = source_values(table_expr) {
            let mut nested = Vec::new();
            values
                .iter()
                .flatten()
                .for_each(|value| nested_statements(value, &mut nested));
            return nested.into_iter().try_for_each(|s| self.derived(s));
        }
        match table_expr {
            None | Some(Expression::ValuesSource(_) | Expression::FunctionTableSource(_)) => Ok(()),
            Some(Expression::SubquerySource(derived)) => self.derived(&derived.subquery),
            Some(Expression::JoinSource(join)) => self.join_from(join),
            some => {
                self.blocks.borrow_mut().push(Self::one_table(some)?);
                Ok(())
            }
        }
    }

    /// A join in the FROM of a block or of a derived table in one, which
    /// the block runs as a statement of its own: each side a source a
    /// derived table reads, each subquery in it a derived table of its own
    fn join_from(&self, join: &'a JoinTableSource) -> std::result::Result<(), OutOfFamily> {
        let mut nested = Vec::new();
        for side in [&*join.left, &*join.right] {
            match side {
                Expression::JoinSource(join) => self.join_from(join)?,
                Expression::SubquerySource(derived) => self.derived(&derived.subquery)?,
                Expression::ValuesSource(values) => values
                    .rows
                    .iter()
                    .flatten()
                    .for_each(|e| nested_statements(e, &mut nested)),
                Expression::FunctionTableSource(function) => function
                    .arguments
                    .iter()
                    .for_each(|e| nested_statements(e, &mut nested)),
                side => match Self::one_table(Some(side)) {
                    Ok(ts) => self.blocks.borrow_mut().push(ts),
                    Err(_) => return Err("a join side the family does not read"),
                },
            }
        }
        if let Some(on) = join.condition.as_deref() {
            nested_statements(on, &mut nested);
        }
        nested.into_iter().try_for_each(|s| self.derived(s))
    }

    /// A derived table in a block's FROM, which runs as a statement of its
    /// own: every FROM in it, its subqueries' and its own CTEs' too, one
    /// source whose names the walk binds over, and no LIMIT or OFFSET naming
    /// a column
    fn derived(&self, stmt: &'a SelectStatement) -> std::result::Result<(), OutOfFamily> {
        for cte in stmt.with.iter().flat_map(|with| &with.ctes) {
            self.derived(&cte.query)?;
        }
        let mut nested = Vec::new();
        match stmt.table_expr.as_deref() {
            None => {}
            Some(Expression::ValuesSource(values)) => {
                values
                    .rows
                    .iter()
                    .flatten()
                    .for_each(|e| nested_statements(e, &mut nested));
            }
            Some(Expression::FunctionTableSource(function)) => {
                function
                    .arguments
                    .iter()
                    .for_each(|e| nested_statements(e, &mut nested));
            }
            Some(Expression::SubquerySource(derived)) => self.derived(&derived.subquery)?,
            Some(Expression::JoinSource(join)) => self.join_from(join)?,
            some => match Self::one_table(some) {
                Ok(ts) => self.blocks.borrow_mut().push(ts),
                Err(_) => return Err("a derived table over a source the family does not read"),
            },
        }
        for branch in &stmt.set_operations {
            self.derived(&branch.right)?;
        }
        let grouping_sets = match &stmt.group_by.modifier {
            GroupByModifier::GroupingSets(sets) => sets.as_slice(),
            _ => &[],
        };
        let windows = stmt
            .window_defs
            .iter()
            .flat_map(WindowDefinition::expressions);
        stmt.columns
            .iter()
            .chain(&stmt.distinct_on)
            .chain(stmt.where_clause.as_deref())
            .chain(&stmt.group_by.columns)
            .chain(grouping_sets.iter().flatten())
            .chain(stmt.having.as_deref())
            .chain(stmt.order_by.iter().map(|o| &o.expression))
            .chain(windows)
            .for_each(|e| nested_statements(e, &mut nested));
        nested.into_iter().try_for_each(|s| self.derived(s))
    }

    /// A block's FROM names a table, a view or a CTE: one of the statement's
    /// own WITH is read inlined as a derived table or from the context that
    /// holds it once run
    fn catalog(&self) -> std::result::Result<(), OutOfFamily> {
        let view = |name: &str| {
            self.executor
                .engine
                .get_view_lowercase(name)
                .map(|view| view.is_some())
                .map_err(|_| "the catalog could not be read")
        };
        for ts in self.blocks.borrow().iter() {
            view(ts.name.value_lower.as_str())?;
        }
        Ok(())
    }

    /// `expr` holds only the family's expression forms; `site` says what
    /// may appear where it stands, `found` records a subquery that did
    fn expression(
        &self,
        expr: &'a Expression,
        scopes: usize,
        site: Site,
        found: &mut bool,
    ) -> std::result::Result<(), OutOfFamily> {
        let subqueries = matches!(
            site,
            Site::Subqueries | Site::GroupedOutput | Site::Rows | Site::GroupedList
        );
        let mut walk = |e: &'a Expression| self.expression(e, scopes, site, found);
        match expr {
            Expression::Identifier(_)
            | Expression::QualifiedIdentifier(_)
            | Expression::IntegerLiteral(_)
            | Expression::FloatLiteral(_)
            | Expression::StringLiteral(_)
            | Expression::BooleanLiteral(_)
            | Expression::NullLiteral(_)
            | Expression::IntervalLiteral(_)
            | Expression::Parameter(_) => Ok(()),
            Expression::Infix(infix) => {
                if infix.op_type == InfixOperator::Other {
                    return Err("an operator outside the family");
                }
                if let Some((row, sq, _)) = row_subquery(infix) {
                    if !subqueries {
                        return Err("a subquery outside WHERE and the subquery blocks");
                    }
                    self.expression(row, scopes, site, found)?;
                    *found = true;
                    return self.block(&sq.subquery, scopes + 1, true);
                }
                walk(&infix.left)?;
                walk(&infix.right)
            }
            Expression::Prefix(prefix) => {
                if prefix.op_type == PrefixOperator::Other {
                    return Err("a prefix operator outside the family");
                }
                walk(&prefix.right)
            }
            Expression::Between(between) => {
                walk(&between.expr)?;
                walk(&between.lower)?;
                walk(&between.upper)
            }
            Expression::In(in_expr) => {
                let list = match &*in_expr.right {
                    Expression::List(list) => &list.elements,
                    Expression::ExpressionList(list) => &list.expressions,
                    Expression::ScalarSubquery(sq) => {
                        if !subqueries {
                            return Err("a subquery outside WHERE and the subquery blocks");
                        }
                        self.expression(&in_expr.left, scopes, site, found)?;
                        *found = true;
                        return self.block(&sq.subquery, scopes + 1, false);
                    }
                    _ => return Err("IN over something other than a list"),
                };
                walk(&in_expr.left)?;
                list.iter().try_for_each(walk)
            }
            Expression::Like(like) => {
                walk(&like.left)?;
                walk(&like.pattern)?;
                like.escape.as_deref().map_or(Ok(()), walk)
            }
            Expression::Case(case) => {
                if let Some(value) = case.value.as_deref() {
                    walk(value)?;
                }
                for when in &case.when_clauses {
                    walk(&when.condition)?;
                    walk(&when.then_result)?;
                }
                case.else_value.as_deref().map_or(Ok(()), walk)
            }
            Expression::Cast(cast) => walk(&cast.expr),
            Expression::List(list) => list.elements.iter().try_for_each(walk),
            Expression::ExpressionList(list) => list.expressions.iter().try_for_each(walk),
            // A modifier on a call to no aggregate was refused before the walk
            Expression::FunctionCall(call) => {
                if is_aggregate_function(&call.function) {
                    // One where the rows are not grouped is the compiler's error
                    return match site {
                        Site::Grouped | Site::GroupedOutput | Site::GroupedList => {
                            self.aggregate_call(call, scopes, site, found)
                        }
                        _ => Ok(()),
                    };
                }
                call.arguments.iter().try_for_each(walk)
            }
            Expression::ScalarSubquery(sq) => {
                if !subqueries {
                    return Err("a subquery outside WHERE and the subquery blocks");
                }
                *found = true;
                self.block(&sq.subquery, scopes + 1, true)
            }
            Expression::Exists(exists) => {
                if !subqueries {
                    return Err("a subquery outside WHERE and the subquery blocks");
                }
                *found = true;
                self.existence_block(&exists.subquery, scopes + 1)
            }
            Expression::AllAny(all_any) => {
                if !subqueries {
                    return Err("a subquery outside WHERE and the subquery blocks");
                }
                if QuantifiedMembers::operator(&all_any.operator).is_none() {
                    return Err("an operator outside the family");
                }
                self.expression(&all_any.left, scopes, site, found)?;
                *found = true;
                self.block(&all_any.subquery, scopes + 1, false)
            }
            Expression::Window(window) => {
                let inner = match site {
                    Site::Rows => Site::Subqueries,
                    Site::GroupedList => Site::GroupedOutput,
                    _ => return Err("a window function outside the SELECT list"),
                };
                let call = &window.function;
                let read = (call.arguments.iter())
                    .filter(|arg| !matches!(arg, Expression::Star(_)))
                    .chain(call.filter.as_deref())
                    .chain(call.order_by.iter().map(|o| &o.expression));
                for expr in read {
                    self.expression(expr, scopes, inner, found)?;
                }
                let over = (
                    &window.partition_by[..],
                    &window.order_by[..],
                    &window.frame,
                );
                self.window(over, scopes, inner, found)
            }
            _ => Err("an expression form outside the family"),
        }
    }

    /// A window's PARTITION BY and ORDER BY keys, read at `inner`, and its
    /// frame offsets, read once for the call
    fn window(
        &self,
        (partition_by, order_by, frame): (
            &'a [Expression],
            &'a [OrderByExpression],
            &'a Option<WindowFrame>,
        ),
        scopes: usize,
        inner: Site,
        found: &mut bool,
    ) -> std::result::Result<(), OutOfFamily> {
        for expr in partition_by
            .iter()
            .chain(order_by.iter().map(|o| &o.expression))
        {
            self.expression(expr, scopes, inner, found)?;
        }
        for offset in frame.iter().flat_map(WindowFrame::offsets) {
            self.expression(offset, scopes, Site::Subqueries, found)?;
        }
        Ok(())
    }

    /// One subquery block whose chain holds `scopes` scopes; the values it
    /// selects are counted where it is prepared, its stars expanded
    fn block(
        &self,
        sq: &'a SelectStatement,
        scopes: usize,
        counts_rows: bool,
    ) -> std::result::Result<(), OutOfFamily> {
        if scopes > MAX_SCOPES {
            return Err("more than 32 scopes in a chain");
        }
        let registry = global_registry();
        if statement_form_block(sq, counts_rows, false, registry) {
            return self.derived(sq);
        }
        let columns = || {
            sq.columns
                .iter()
                .filter(|c| !matches!(c, Expression::Star(_) | Expression::QualifiedStar(_)))
                .map(unaliased)
        };
        self.order(sq, scopes, false)?;
        self.block_from(sq.table_expr.as_deref())?;
        let mut found = false;
        for column in columns() {
            self.expression(column, scopes, list_site(sq), &mut found)?;
        }
        self.grouping(sq, scopes)?;
        match sq.where_clause.as_deref() {
            Some(where_clause) => {
                self.expression(where_clause, scopes, Site::Subqueries, &mut found)
            }
            None => Ok(()),
        }
    }

    /// A block's DISTINCT ON and ORDER BY keys, values over its row and the
    /// enclosing ones, an ORDER BY position naming an item: no subquery in a
    /// key that chooses no row; one only a statement reads (`statement_order`)
    /// runs as a statement block instead
    fn order(
        &self,
        sq: &'a SelectStatement,
        scopes: usize,
        exists: bool,
    ) -> std::result::Result<(), OutOfFamily> {
        // Keys that choose no row are bound but never computed
        let chooses =
            !exists && (sq.limit.is_some() || sq.offset.is_some() || !sq.distinct_on.is_empty());
        if !chooses
            && sq
                .order_by
                .iter()
                .any(|ob| mentions_subquery(&ob.expression))
        {
            return Err("a subquery block's ORDER BY key holding a subquery without LIMIT");
        }
        let mut found = false;
        let keys = sq
            .order_by
            .iter()
            .map(|ob| &ob.expression)
            .chain(&sq.distinct_on);
        for key in keys {
            self.expression(key, scopes, Site::Values, &mut found)?;
        }
        Ok(())
    }

    /// A grouped block's GROUP BY items read values; its HAVING aggregates
    fn grouping(
        &self,
        sq: &'a SelectStatement,
        scopes: usize,
    ) -> std::result::Result<(), OutOfFamily> {
        let mut found = false;
        for item in &sq.group_by.columns {
            self.expression(item, scopes, Site::Values, &mut found)?;
        }
        match sq.having.as_deref() {
            Some(having) => self.expression(having, scopes, Site::Grouped, &mut found),
            None => Ok(()),
        }
    }

    /// An aggregate call at `site`, and an argument after the first is a
    /// literal: what a block's call reads per row holds values, and what
    /// the statement's own call reads may hold subqueries too
    fn aggregate_call(
        &self,
        call: &'a FunctionCall,
        scopes: usize,
        site: Site,
        found: &mut bool,
    ) -> std::result::Result<(), OutOfFamily> {
        let inputs = match site {
            Site::GroupedOutput | Site::GroupedList => Site::Subqueries,
            _ => Site::Values,
        };
        let mut values = |e: &'a Expression| self.expression(e, scopes, inputs, found);
        let mut arguments = call.arguments.iter();
        match arguments.next() {
            None | Some(Expression::Star(_)) => {}
            Some(first) => values(first)?,
        }
        // An argument after the first is one value: the statement's own call
        // reads a subquery there once, a block's call its slots per call
        arguments.try_for_each(&mut values)?;
        if let Some(filter) = call.filter.as_deref() {
            values(filter)?;
        }
        call.order_by.iter().try_for_each(|o| values(&o.expression))
    }

    /// The block of an EXISTS: its SELECT list is never evaluated, but its
    /// WHERE may read an alias of it, and an aggregate in it decides the
    /// row count, so the list holds the family's forms too
    fn existence_block(
        &self,
        sq: &'a SelectStatement,
        scopes: usize,
    ) -> std::result::Result<(), OutOfFamily> {
        if scopes > MAX_SCOPES {
            return Err("more than 32 scopes in a chain");
        }
        let registry = global_registry();
        if statement_form_block(sq, false, true, registry) {
            return self.derived(sq);
        }
        self.order(sq, scopes, true)?;
        self.block_from(sq.table_expr.as_deref())?;
        let star = |c: &Expression| matches!(c, Expression::Star(_) | Expression::QualifiedStar(_));
        let mut found = false;
        for column in &sq.columns {
            if !star(column) {
                self.expression(unaliased(column), scopes, list_site(sq), &mut found)?;
            }
        }
        self.grouping(sq, scopes)?;
        match sq.where_clause.as_deref() {
            Some(where_clause) => {
                self.expression(where_clause, scopes, Site::Subqueries, &mut found)
            }
            None => Ok(()),
        }
    }
}

/// Whether `sq` orders by position over a star a NATURAL or USING join
/// merges, whose width only its run knows
fn orders_by_merged_star_position(sq: &SelectStatement) -> bool {
    sq.table_expr.as_deref().is_some_and(merges_columns)
        && sq
            .columns
            .iter()
            .any(|c| matches!(c, Expression::Star(_) | Expression::QualifiedStar(_)))
        && crate::parser::scope::order_position_outside(sq, Some(0)).is_some()
}

/// Whether `from` holds a NATURAL or USING join, whose run merges columns
fn merges_columns(from: &Expression) -> bool {
    match from {
        Expression::JoinSource(join) => {
            join.join_type.to_uppercase().contains("NATURAL")
                || !join.using_columns.is_empty()
                || merges_columns(&join.left)
                || merges_columns(&join.right)
        }
        _ => false,
    }
}

/// What an expression of the family may hold where it stands
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Site {
    /// Subqueries: a WHERE, or the SELECT list of a block that does not group
    Subqueries,
    /// Neither subqueries nor aggregates
    Values,
    /// Aggregate calls: a grouped block's SELECT list and HAVING
    Grouped,
    /// A grouped statement's own SELECT list and HAVING: aggregate calls,
    /// and subqueries outside them
    GroupedOutput,
    /// The SELECT list of a statement that does not group: subqueries and
    /// window functions
    Rows,
    /// A grouped statement's own SELECT list: what `GroupedOutput` holds,
    /// and window functions
    GroupedList,
}

/// Whether a block aggregates its rows: it groups, has HAVING, or its
/// SELECT list calls an aggregate
fn grouped_block(sq: &SelectStatement) -> bool {
    !sq.group_by.columns.is_empty()
        || matches!(sq.group_by.modifier, GroupByModifier::GroupingSets(_))
        || sq.having.is_some()
        || sq.columns.iter().any(expression_contains_aggregate)
}

/// A block whose SELECT list or ORDER BY computes a window function, which
/// runs as one statement for each call
fn windowed_block(sq: &SelectStatement) -> bool {
    sq.columns
        .iter()
        .chain(sq.order_by.iter().map(|ob| &ob.expression))
        .any(QueryClassification::expression_has_window_function)
}

/// A block that runs as one statement: one `clause_block` names, or one
/// whose ORDER BY, DISTINCT ON, LIMIT or OFFSET only a statement reads
fn statement_form_block(
    sq: &SelectStatement,
    counts_rows: bool,
    exists: bool,
    registry: &FunctionRegistry,
) -> bool {
    clause_block(sq, counts_rows)
        || statement_order(sq, registry)
        || volatile_alias_keys(sq, registry, None, exists)
}

/// A block a statement runs for its clauses: one `clause_form` names, or
/// one `grouped_with_subquery` names
fn clause_block(sq: &SelectStatement, counts_rows: bool) -> bool {
    clause_form(sq, counts_rows) || grouped_with_subquery(sq)
}

/// A block whose rows its clauses choose: a windowed one, or one holding its
/// own WITH, a set operation, ROLLUP, CUBE, grouping sets, a WINDOW clause
/// or a DISTINCT that changes its answer, which it does only where something
/// counts its rows: a value block (`counts_rows`), a LIMIT or an OFFSET
fn clause_form(sq: &SelectStatement, counts_rows: bool) -> bool {
    let counted = counts_rows || sq.limit.is_some() || sq.offset.is_some();
    windowed_block(sq)
        || sq.with.is_some()
        || !sq.set_operations.is_empty()
        || (sq.distinct && sq.distinct_on.is_empty() && counted)
        || !matches!(sq.group_by.modifier, GroupByModifier::None)
        || !sq.window_defs.is_empty()
}

/// Whether the statement path drops an EXISTS block's ORDER BY
fn exists_drops_order(sq: &SelectStatement) -> bool {
    let star_position = sq
        .columns
        .iter()
        .any(|c| matches!(c, Expression::Star(_) | Expression::QualifiedStar(_)))
        && sq
            .distinct_on
            .iter()
            .any(|key| matches!(key, Expression::IntegerLiteral(_)));
    !clause_form(sq, false)
        && !star_position
        && !orders_by_merged_star_position(sq)
        && !(grouped_block(sq)
            && !sq.order_by.is_empty()
            && (grouped_with_subquery(sq)
                || sq
                    .order_by
                    .iter()
                    .any(|ob| mentions_subquery(&ob.expression))))
}

/// Whether the EXISTS statement rewrites its SELECT list
fn exists_rewrites_items(sq: &SelectStatement, drops_order: bool) -> bool {
    drops_order && !matches!(sq.table_expr.as_deref(), Some(Expression::JoinSource(_)))
}

/// A grouped block whose SELECT list, HAVING or GROUP BY holds a subquery,
/// which a block's aggregation does not run
fn grouped_with_subquery(sq: &SelectStatement) -> bool {
    grouped_block(sq)
        && sq
            .columns
            .iter()
            .map(unaliased)
            .chain(sq.having.as_deref())
            .chain(&sq.group_by.columns)
            .any(mentions_subquery)
}

/// A block's DISTINCT ON, ORDER BY, LIMIT or OFFSET only a statement reads:
/// any of them on a grouped block, a count that is not statement constant, a
/// DISTINCT ON position, or an ORDER BY or DISTINCT ON key holding a subquery
fn statement_order(sq: &SelectStatement, registry: &FunctionRegistry) -> bool {
    if sq.order_by.is_empty()
        && sq.distinct_on.is_empty()
        && sq.limit.is_none()
        && sq.offset.is_none()
    {
        return false;
    }
    if grouped_block(sq) {
        return true;
    }
    let counts = [sq.limit.as_deref(), sq.offset.as_deref()];
    if !counts
        .into_iter()
        .flatten()
        .all(|count| statement_constant(count, registry))
    {
        return true;
    }
    sq.order_by
        .iter()
        .any(|key| mentions_subquery(&key.expression))
        || sq
            .distinct_on
            .iter()
            .any(|key| matches!(key, Expression::IntegerLiteral(_)) || mentions_subquery(key))
        || function_keys_read_drawing_item(sq, registry)
}

/// A key that sent an uncounted table function to the statement path,
/// where its range is narrowed per call, even when a source column shadows
/// the alias
fn function_keys_read_drawing_item(sq: &SelectStatement, registry: &FunctionRegistry) -> bool {
    if sq.limit.is_some()
        || sq.offset.is_some()
        || !matches!(
            sq.table_expr.as_deref(),
            Some(Expression::FunctionTableSource(_))
        )
    {
        return false;
    }
    let draws = |name: &str| {
        sq.columns.iter().any(|column| {
            matches!(column, Expression::Aliased(item)
                if item.alias.value_lower == name && volatile(&item.expression, registry))
        })
    };
    sq.order_by
        .iter()
        .any(|ob| !order_by_names_an_alias(&ob.expression, sq) && names_any(&ob.expression, &draws))
        || sq.distinct_on.iter().any(|key| names_any(key, &draws))
}

/// A key that chooses rows and needs a volatile item, which the cut would
/// evaluate again for an expression key or for a DISTINCT ON alias
fn volatile_alias_keys(
    sq: &SelectStatement,
    registry: &FunctionRegistry,
    columns: Option<&[String]>,
    exists: bool,
) -> bool {
    let uncounted = sq.limit.is_none() && sq.offset.is_none();
    if (uncounted && exists) || ((sq.order_by.is_empty() || uncounted) && sq.distinct_on.is_empty())
    {
        return false;
    }
    let aliases = Executor::build_alias_map_excluding(&sq.columns, columns);
    let reads = |key: &Expression| {
        !aliases.is_empty()
            && names_any(key, &|name| {
                aliases
                    .get(name)
                    .is_some_and(|item| expression_draws_per_call(item, registry))
            })
    };
    sq.order_by
        .iter()
        .any(|ob| !order_by_names_an_alias(&ob.expression, sq) && reads(&ob.expression))
        || sq.distinct_on.iter().any(|key| {
            if order_by_names_an_alias(key, sq) {
                expression_draws_per_call(
                    &bound_key(key, sq, columns.unwrap_or_default()),
                    registry,
                )
            } else {
                reads(key)
            }
        })
}

/// What a block's SELECT list may hold
fn list_site(sq: &SelectStatement) -> Site {
    if grouped_block(sq) {
        Site::Grouped
    } else {
        Site::Subqueries
    }
}

/// The comparison `op` makes of two rows
fn row_comparison(op: InfixOperator) -> Option<RowComparison> {
    Some(match op {
        InfixOperator::Equal => RowComparison::Eq,
        InfixOperator::NotEqual => RowComparison::Ne,
        InfixOperator::LessThan => RowComparison::Lt,
        InfixOperator::LessEqual => RowComparison::Le,
        InfixOperator::GreaterThan => RowComparison::Gt,
        InfixOperator::GreaterEqual => RowComparison::Ge,
        InfixOperator::IsDistinctFrom => RowComparison::Distinct,
        InfixOperator::IsNotDistinctFrom => RowComparison::NotDistinct,
        _ => return None,
    })
}

/// `(a, b) op (SELECT x, y ..)`, either way round: the row, the block, and
/// the comparison with the row on its left
fn row_subquery(infix: &InfixExpression) -> Option<(&Expression, &ScalarSubquery, RowComparison)> {
    let comparison = row_comparison(infix.op_type)?;
    match (&*infix.left, &*infix.right) {
        (row, Expression::ScalarSubquery(sq)) if width(row) > 1 => Some((row, sq, comparison)),
        (Expression::ScalarSubquery(sq), row) if width(row) > 1 => {
            Some((row, sq, comparison.flipped()))
        }
        _ => None,
    }
}

/// `infix` with its row and its block replaced, each on its side
fn row_against(
    infix: &InfixExpression,
    row: Expression,
    block: &ScalarSubquery,
    mark: Box<SelectStatement>,
) -> Expression {
    let block = Expression::ScalarSubquery(ScalarSubquery {
        token: block.token.clone(),
        subquery: mark,
    });
    let (left, right) = match &*infix.right {
        Expression::ScalarSubquery(_) => (row, block),
        _ => (block, row),
    };
    Expression::Infix(InfixExpression {
        token: infix.token.clone(),
        left: Box::new(left),
        operator: infix.operator.clone(),
        op_type: infix.op_type,
        right: Box::new(right),
    })
}

/// The values `expr` holds: a row's, `(a, b)`, else one
fn width(expr: &Expression) -> usize {
    match expr {
        Expression::List(list) => list.elements.len().max(1),
        Expression::ExpressionList(list) => list.expressions.len().max(1),
        _ => 1,
    }
}

/// Whether `expr` reads a bare name passing `matches` on every row: only
/// through places the compiled program always runs, a FROM-less block's
/// item among them; any other form reads it on no row it can be sure of
fn reads_always(expr: &Expression, matches: &impl Fn(&str) -> bool) -> bool {
    use InfixOperator as I;
    let read = |expr: &Expression| reads_always(expr, matches);
    let first = |expr: Option<&Expression>| expr.is_some_and(read);
    let block_reads = |s: &SelectStatement| {
        let whole = s.table_expr.is_none()
            && s.with.is_none()
            && s.where_clause.is_none()
            && s.group_by.columns.is_empty()
            && s.having.is_none()
            && s.order_by.is_empty()
            && s.limit.is_none()
            && s.offset.is_none()
            && s.set_operations.is_empty()
            && s.prepared.is_none();
        whole && s.columns.iter().any(read)
    };
    match expr {
        Expression::Identifier(id) => matches(&id.value_lower),
        Expression::Aliased(aliased) => read(&aliased.expression),
        Expression::Prefix(prefix) => read(&prefix.right),
        Expression::Cast(cast) => read(&cast.expr),
        // A row is compared value by value, each one run
        Expression::List(_) | Expression::ExpressionList(_) => {
            row_values(expr).is_some_and(|values| values.iter().any(read))
        }
        Expression::Infix(infix) => match infix.op_type {
            I::And | I::Or | I::Is | I::IsNot => read(&infix.left),
            I::Equal
            | I::NotEqual
            | I::LessThan
            | I::LessEqual
            | I::GreaterThan
            | I::GreaterEqual
            | I::IsDistinctFrom
            | I::IsNotDistinctFrom
            | I::Add
            | I::Subtract
            | I::Multiply
            | I::Divide
            | I::Modulo
            | I::Concat
            | I::BitwiseAnd
            | I::BitwiseOr
            | I::BitwiseXor
            | I::LeftShift
            | I::RightShift
            | I::Xor
            | I::JsonAccess
            | I::JsonAccessText
            | I::VectorDistance => read(&infix.left) || read(&infix.right),
            _ => false,
        },
        Expression::In(list) => match &*list.right {
            Expression::ScalarSubquery(_) => read(&list.left) || read(&list.right),
            // An empty list runs nothing
            members => row_values(members).is_some_and(|members| {
                !members.is_empty() && (read(&list.left) || members.iter().any(read))
            }),
        },
        Expression::AllAny(set) => read(&set.left) || block_reads(&set.subquery),
        Expression::Between(between) => {
            read(&between.expr) || read(&between.lower) || read(&between.upper)
        }
        Expression::Like(like) => {
            read(&like.left)
                || read(&like.pattern)
                || (like.reads_escape() && like.escape.as_deref().is_some_and(read))
        }
        Expression::Case(case) => {
            first(case.value.as_deref()) || first(case.when_clauses.first().map(|w| &w.condition))
        }
        Expression::FunctionCall(call)
            if call.is_distinct || call.filter.is_some() || !call.order_by.is_empty() =>
        {
            false
        }
        Expression::FunctionCall(call) => match call.function.to_uppercase().as_str() {
            "COALESCE" => first(call.arguments.first()),
            "GROUPING" => false,
            "NULLIF" | "GREATEST" | "LEAST" => call.arguments.iter().any(read),
            name if global_registry().is_scalar(name) => call.arguments.iter().any(read),
            _ => false,
        },
        Expression::ScalarSubquery(block) => block_reads(&block.subquery),
        _ => false,
    }
}

/// `expr` with what `hide` gives in place of each `RANDOM()` it calls outside
/// aggregates, windows, subqueries and the expressions `grouped`, which a key
/// reads whole from its group. The call cannot fail, so a row that draws it
/// for a key that never reads it answers the same; one written with an
/// argument is an error, left where the key reads it
fn with_draws_hidden(
    expr: &Expression,
    grouped: &[ExprKey],
    hide: &mut dyn FnMut(&Expression) -> Expression,
) -> Expression {
    if !grouped.is_empty() && grouped.contains(&ExprKey::of(expr)) {
        return expr.clone();
    }
    match expr {
        Expression::FunctionCall(call)
            if call.arguments.is_empty() && call.function.eq_ignore_ascii_case("RANDOM") =>
        {
            hide(expr)
        }
        Expression::FunctionCall(call) if global_registry().is_aggregate(&call.function) => {
            expr.clone()
        }
        Expression::Window(_) => expr.clone(),
        _ => {
            let mapped = expr.try_map_children(&mut |child| {
                Ok::<_, std::convert::Infallible>(with_draws_hidden(child, grouped, hide))
            });
            match mapped {
                Ok(mapped) => mapped,
                Err(never) => match never {},
            }
        }
    }
}

/// The values of the row `expr` as written, `(a, b)`
fn row_values(expr: &Expression) -> Option<&[Expression]> {
    match expr {
        Expression::List(list) => Some(&list.elements),
        Expression::ExpressionList(list) => Some(&list.expressions),
        _ => None,
    }
}

/// A block selecting other than the `width` values its place takes is an
/// error: a value or a member is never read from part of the block's row
fn block_width(selected: usize, width: usize) -> Result<()> {
    match selected == width {
        true => Ok(()),
        false => Err(Error::invalid_argument(format!(
            "a subquery selects {selected} values where its place takes {width}"
        ))),
    }
}

/// `items` with each star written as the columns of `scope`, a block's one
/// source, each read by its position: names may repeat or read as a
/// literal; None when no item is a star
fn star_items(items: &[Expression], scope: &ScopeTable) -> Result<Option<Vec<Expression>>> {
    let star =
        |item: &Expression| matches!(item, Expression::Star(_) | Expression::QualifiedStar(_));
    if !items.iter().any(star) {
        return Ok(None);
    }
    let name = scope.tables.first().and_then(|(name, _)| name.as_deref());
    let mut written = Vec::with_capacity(items.len() + scope.lower.len());
    for item in items {
        match item {
            Expression::Star(_) => {}
            Expression::QualifiedStar(star)
                if name.is_some_and(|name| star.qualifier.to_lowercase() == name) => {}
            Expression::QualifiedStar(star) => {
                return Err(Error::invalid_argument(unknown_qualifier(&star.qualifier)))
            }
            item => {
                written.push(item.clone());
                continue;
            }
        }
        written.extend(
            star_columns(scope, scope.lower.len())
                .into_iter()
                .map(|index| {
                    let column = &scope.lower[index];
                    Expression::Column(ColumnRef {
                        index: index as u32,
                        name: ident(column, column),
                    })
                }),
        );
    }
    Ok(Some(written))
}

/// `stmt`, its stars expanded by `star_items`, with each star column read
/// by its name, quoted, as a statement run of the block binds it
fn named_star_columns(stmt: &SelectStatement, scope: &ScopeTable) -> SelectStatement {
    let source = scope.tables.first().and_then(|(name, _)| name.as_deref());
    let named = |value: &str, lower: &str| Identifier {
        quoted: true,
        ..ident(value, lower)
    };
    let columns = stmt
        .columns
        .iter()
        .map(|item| match item {
            Expression::Column(column) => {
                let at = column.index as usize;
                let name = named(&scope.columns[at], &scope.lower[at]);
                match source {
                    None => Expression::Identifier(name),
                    Some(source) => Expression::QualifiedIdentifier(QualifiedIdentifier {
                        qualifier: ident(source, source),
                        name,
                    }),
                }
            }
            item => item.clone(),
        })
        .collect();
    SelectStatement {
        columns,
        ..stmt.clone()
    }
}

/// A set operation's first branch, which runs without the whole one's
/// ORDER BY, LIMIT and OFFSET, limited only where the whole one bounds the
/// branch: to LIMIT + OFFSET rows, the bound each run sets; any other
/// statement as it is
fn first_branch(mut stmt: SelectStatement) -> SelectStatement {
    if stmt.set_operations.is_empty() {
        return stmt;
    }
    let bounded = bounds_first_branch(&stmt);
    let limit = match (stmt.limit.take(), stmt.offset.take()) {
        (Some(limit), None) if bounded => Some(limit),
        (Some(limit), Some(offset)) if bounded => Some(Box::new(Expression::Infix(
            InfixExpression::new(stmt.token.clone(), limit, "+", offset),
        ))),
        _ => None,
    };
    SelectStatement {
        set_operations: Vec::new(),
        order_by: Vec::new(),
        limit,
        offset: None,
        ..stmt
    }
}

/// Whether a set operation needs at most LIMIT + OFFSET rows from each of
/// its branches: every one a UNION ALL, without ORDER BY or DISTINCT
pub(crate) fn bounds_first_branch(stmt: &SelectStatement) -> bool {
    stmt.set_operations
        .iter()
        .all(|op| matches!(op.operation, SetOperationType::UnionAll))
        && stmt.order_by.is_empty()
        && !stmt.distinct
}

/// [`first_branch`] of a borrowed statement, copied only for a set operation
pub(crate) fn first_branch_of(stmt: &SelectStatement) -> std::borrow::Cow<'_, SelectStatement> {
    match stmt.set_operations.is_empty() {
        true => std::borrow::Cow::Borrowed(stmt),
        false => std::borrow::Cow::Owned(first_branch(stmt.clone())),
    }
}

/// [`first_branch_of`] as a prepared select runs it, without the whole set
/// operation's DISTINCT ON too, which reads its rows by their columns, and
/// whether there is one, which the branch's layout then binds
pub(crate) fn prepared_branch(
    stmt: &SelectStatement,
) -> (std::borrow::Cow<'_, SelectStatement>, bool) {
    let keyed = !stmt.set_operations.is_empty() && !stmt.distinct_on.is_empty();
    let branch = match first_branch_of(stmt) {
        // The DISTINCT that marks a DISTINCT ON goes with it, or the branch
        // would drop its repeated rows before the set operation reads them
        std::borrow::Cow::Owned(branch) if keyed => std::borrow::Cow::Owned(SelectStatement {
            distinct: false,
            distinct_on: Vec::new(),
            ..branch
        }),
        branch => branch,
    };
    (branch, keyed)
}

/// `stmt`, a SELECT DISTINCT of columns of `schema`, as the GROUP BY of
/// them, which gives the same rows and the grouped reads; None otherwise,
/// and where DISTINCT reads better: one column without a WHERE (its
/// distinct values), a LIMIT without ORDER BY (it stops early)
fn distinct_as_grouping(stmt: &SelectStatement, schema: &Schema) -> Option<SelectStatement> {
    if !stmt.distinct
        || stmt.limit.is_some() && stmt.order_by.is_empty()
        || !stmt.distinct_on.is_empty()
        || !stmt.set_operations.is_empty()
        || !stmt.group_by.columns.is_empty()
        || !matches!(stmt.group_by.modifier, GroupByModifier::None)
        || stmt.having.is_some()
    {
        return None;
    }
    let shape = get_classification(stmt);
    // A subquery leaves the rows to the run, which holds them all to group
    if shape.has_aggregation
        || shape.has_window_functions
        || shape.where_has_subqueries
        || shape.output_has_subqueries
        || distinct_values_column(stmt, &shape, schema).is_some()
    {
        return None;
    }
    let columns = stmt
        .columns
        .iter()
        .map(|item| {
            let alias = match item {
                Expression::Aliased(aliased) => Some(&aliased.alias.value_lower),
                _ => None,
            };
            let item = unaliased(item);
            let name = match item {
                Expression::Identifier(id) => &id.value_lower,
                Expression::QualifiedIdentifier(qid) => &qid.name.value_lower,
                _ => return None,
            };
            // A group key reads an alias before a column: one naming
            // another column would group by the wrong one
            let renames = alias.is_some_and(|a| a != name && schema.has_column(a));
            (schema.has_column(name) && !renames).then(|| item.clone())
        })
        .collect::<Option<Vec<_>>>()?;
    Some(SelectStatement {
        distinct: false,
        group_by: GroupByClause {
            columns,
            modifier: GroupByModifier::None,
        },
        ..stmt.clone()
    })
}

/// The rows a run of a set operation needs from its first branch, None
/// when it needs every row; the outer None for a statement of its own
pub(crate) type BranchBound = Option<Option<usize>>;

/// `computed`, the statement an aggregation computes for a set operation's
/// first branch, with the run's `bound` as its LIMIT, as the general path's
/// branch takes it; a statement of its own as it is
pub(crate) fn bounded_branch(
    computed: &SelectStatement,
    bound: BranchBound,
) -> std::borrow::Cow<'_, SelectStatement> {
    match bound {
        Some(bound) if bound.is_some() || computed.limit.is_some() => {
            std::borrow::Cow::Owned(SelectStatement {
                limit: bound.map(|bound| {
                    Box::new(Expression::IntegerLiteral(IntegerLiteral {
                        token: computed.token.clone(),
                        value: i64::try_from(bound).unwrap_or(i64::MAX),
                    }))
                }),
                ..computed.clone()
            })
        }
        _ => std::borrow::Cow::Borrowed(computed),
    }
}

/// A set operation whose ORDER BY holds a subquery, as the statement that
/// orders and limits its rows read as a derived table, whose columns the keys
/// read; any other statement as it is
pub(crate) fn set_operation_ordered(stmt: SelectStatement) -> SelectStatement {
    if stmt.set_operations.is_empty()
        || !stmt.distinct_on.is_empty()
        || !stmt
            .order_by
            .iter()
            .any(|ob| mentions_subquery(&ob.expression))
    {
        return stmt;
    }
    let mut rows = stmt;
    let mut order_by = std::mem::take(&mut rows.order_by);
    let registry = crate::functions::registry::global_registry();
    for ob in order_by.iter_mut() {
        if let Some(at) = set_operation_key_column(&ob.expression, &rows, registry) {
            ob.expression = Expression::IntegerLiteral(IntegerLiteral {
                token: rows.token.clone(),
                value: at as i64 + 1,
            });
        }
    }
    let limit = rows.limit.take();
    let offset = rows.offset.take();
    let with = rows.with.take();
    let param_count = std::mem::take(&mut rows.param_count);
    let prepared = rows.prepared.take();
    let token = rows.token.clone();
    SelectStatement {
        token: token.clone(),
        param_count,
        distinct: false,
        distinct_on: Vec::new(),
        columns: vec![Expression::Star(StarExpression {
            token: token.clone(),
        })],
        with,
        table_expr: Some(Box::new(Expression::SubquerySource(Box::new(
            SubqueryTableSource {
                token,
                subquery: Box::new(rows),
                alias: None,
                keeps_names: true,
            },
        )))),
        where_clause: None,
        group_by: GroupByClause::default(),
        having: None,
        window_defs: Vec::new(),
        order_by,
        limit,
        offset,
        set_operations: Vec::new(),
        prepared,
    }
}

/// The item of `stmt`'s first SELECT whose column its set operation's ORDER
/// BY `key` reads, the key being computed as that item; None for a name, a
/// position or a key no item computes
pub(crate) fn set_operation_key_column(
    key: &Expression,
    stmt: &SelectStatement,
    registry: &FunctionRegistry,
) -> Option<usize> {
    let star = stmt
        .columns
        .iter()
        .any(|c| matches!(c, Expression::Star(_) | Expression::QualifiedStar(_)));
    if star || !super::query::order_key_is_expression(key, stmt) {
        return None;
    }
    let key = ExprKey::of(key);
    stmt.columns
        .iter()
        .position(|item| set_operation_key_item(item, registry) && ExprKey::of(item) == key)
}

/// Whether a set operation's ORDER BY key that is `item` reads the item's
/// column: an aliased item or an aggregate call, as the rows name no other
pub(crate) fn set_operation_key_item(item: &Expression, registry: &FunctionRegistry) -> bool {
    match item {
        Expression::Aliased(_) => true,
        Expression::FunctionCall(f) => registry.is_aggregate(&f.function),
        _ => false,
    }
}

fn unaliased(expr: &Expression) -> &Expression {
    match expr {
        Expression::Aliased(aliased) => &aliased.expression,
        other => other,
    }
}

fn null_literal() -> Expression {
    Expression::NullLiteral(NullLiteral {
        token: super::utils::dummy_token("NULL", TokenType::Keyword),
    })
}

/// A block without FROM selecting `width` NULLs
fn null_block(token: &Token, width: usize) -> SelectStatement {
    SelectStatement {
        token: token.clone(),
        param_count: 0,
        distinct: false,
        distinct_on: Vec::new(),
        columns: (0..width.max(1)).map(|_| null_literal()).collect(),
        with: None,
        table_expr: None,
        where_clause: None,
        group_by: GroupByClause::default(),
        having: None,
        window_defs: Vec::new(),
        order_by: Vec::new(),
        limit: None,
        offset: None,
        set_operations: Vec::new(),
        prepared: None,
    }
}

/// `expr` with each subquery a block of as many NULLs as `width` says it
/// selects, so a row or a member test of it keeps its width; an EXISTS stays
/// one, as a NULL in its place would fold when compiled
fn null_blocks(
    expr: &Expression,
    width: &mut dyn FnMut(&SelectStatement) -> Result<usize>,
) -> Result<Expression> {
    match expr {
        _ if !mentions_subquery(expr) => Ok(expr.clone()),
        Expression::Exists(block) => Ok(Expression::Exists(ExistsExpression {
            token: block.token.clone(),
            subquery: Box::new(null_block(&block.token, 1)),
        })),
        Expression::ScalarSubquery(block) => Ok(Expression::ScalarSubquery(ScalarSubquery {
            token: block.token.clone(),
            subquery: Box::new(null_block(&block.token, width(&block.subquery)?)),
        })),
        Expression::AllAny(all_any) => Ok(Expression::AllAny(AllAnyExpression {
            token: all_any.token.clone(),
            left: Box::new(null_blocks(&all_any.left, width)?),
            operator: all_any.operator.clone(),
            all_any_type: all_any.all_any_type,
            subquery: Box::new(null_block(&all_any.token, width(&all_any.subquery)?)),
        })),
        other => rebuild(other, &mut |child| null_blocks(child, width)),
    }
}

/// The SELECT item `item` bound whole: a row, or a block `selects` says
/// selects more than one value, compared with as many NULLs
fn read_whole(
    item: &Expression,
    selects: &mut dyn FnMut(&SelectStatement) -> Result<usize>,
) -> Result<Expression> {
    let values = match item {
        Expression::ScalarSubquery(block) => selects(&block.subquery)?,
        other => width(other),
    };
    if values < 2 {
        return Ok(item.clone());
    }
    Ok(Expression::Infix(InfixExpression {
        token: super::utils::dummy_token("=", TokenType::Operator),
        left: Box::new(Expression::ExpressionList(Box::new(ExpressionList {
            token: super::utils::dummy_token("(", TokenType::Punctuator),
            expressions: (0..values).map(|_| null_literal()).collect(),
        }))),
        operator: SmartString::from("="),
        op_type: InfixOperator::Equal,
        right: Box::new(item.clone()),
    }))
}

impl Executor {
    /// Whether `stmt` belongs to the prepared family, or why not. Decided
    /// from its syntax and the catalog only, before anything is bound
    pub(crate) fn prepared_family(
        &self,
        stmt: &SelectStatement,
        shape: &QueryClassification,
    ) -> std::result::Result<(), OutOfFamily> {
        self.family(stmt, shape, true)
    }

    /// Whether the runner reads `stmt`, a statement over one source that
    /// may hold no subquery, or why not
    pub(crate) fn planned_family(
        &self,
        stmt: &SelectStatement,
        shape: &QueryClassification,
    ) -> std::result::Result<(), OutOfFamily> {
        if matches!(stmt.table_expr.as_deref(), Some(Expression::JoinSource(_))) {
            return Err("a join");
        }
        self.family(stmt, shape, false)
    }

    /// [`Self::prepared_family`], which with `needs_subquery` takes only a
    /// statement holding one; `shape` is `stmt`'s classification
    fn family(
        &self,
        stmt: &SelectStatement,
        shape: &QueryClassification,
        needs_subquery: bool,
    ) -> std::result::Result<(), OutOfFamily> {
        // A statement the runner aggregates computes its SELECT list and
        // ORDER BY over its groups, as the aggregation does on any source
        let aggregates = PreparedSelect::runs_aggregate(stmt, shape);
        if !aggregates && QueryClassification::groups(stmt) {
            return Err("a clause outside the family");
        }
        // The window step runs no subquery of a WINDOW definition; the
        // grouped family's blocks do
        let definitions = Executor::used_window_defs(stmt);
        if !aggregates
            && definitions
                .iter()
                .any(|def| def.expressions().any(mentions_subquery))
        {
            return Err("a WINDOW definition holding a subquery");
        }
        // One whose groups a subquery reads is the grouped family's
        if !aggregates && PreparedSelect::aggregates(stmt) {
            return Err("an aggregate whose output holds a subquery");
        }
        let family = Family {
            executor: self,
            blocks: RefCell::new(SmallVec::new()),
        };
        let mut found = false;
        if let Some(where_clause) = stmt.where_clause.as_deref() {
            family.expression(where_clause, 1, Site::Subqueries, &mut found)?;
        }
        // A statement that does not aggregate computes its windows over the
        // rows it reads, a set operation's over its first branch's, when no
        // item or key holds a subquery the window step would run
        let list = match !aggregates && shape.has_window_functions && !shape.output_has_subqueries {
            true => Site::Rows,
            false => Site::Subqueries,
        };
        for column in stmt.columns.iter().filter(|_| !aggregates) {
            if !matches!(column, Expression::Star(_) | Expression::QualifiedStar(_)) {
                family.expression(unaliased(column), 1, list, &mut found)?;
            }
        }
        // A set operation's ORDER BY is the whole one's, over its rows
        if !stmt.set_operations.is_empty() {
            if stmt
                .order_by
                .iter()
                .any(|ob| mentions_subquery(&ob.expression))
            {
                return Err("an ORDER BY subquery over a set operation");
            }
            // The first branch's DISTINCT ON keys are its own
            for key in stmt.distinct_on.iter().filter(|_| !aggregates) {
                family.expression(key, 1, Site::Subqueries, &mut found)?;
            }
        } else if !aggregates {
            // A DISTINCT ON key is computed for each row as an ORDER BY key is
            for key in stmt
                .order_by
                .iter()
                .map(|ob| &ob.expression)
                .chain(&stmt.distinct_on)
            {
                family.expression(key, 1, list, &mut found)?;
            }
        }
        family.statement_from(stmt.table_expr.as_deref(), &mut found)?;
        if needs_subquery && !found {
            return Err("no WHERE, SELECT list, ORDER BY or DISTINCT ON subquery");
        }
        family.catalog()
    }

    /// Whether `stmt`, as `classification` says, is a statement the grouped
    /// family may take, which `grouped_family` then decides
    pub(crate) fn grouped_family_reach(
        stmt: &SelectStatement,
        classification: &QueryClassification,
    ) -> bool {
        let rows_where = classification.where_has_subqueries
            && !matches!(stmt.table_expr.as_deref(), Some(Expression::JoinSource(_)));
        let grouped_keys = (classification.has_aggregation || classification.has_window_functions)
            && stmt
                .order_by
                .iter()
                .any(|ob| Self::has_subqueries(&ob.expression));
        let distinct_on = stmt.distinct_on.iter().any(Self::has_subqueries);
        let source = source_values(stmt.table_expr.as_deref()).is_some();
        (classification.has_aggregation || classification.has_window_functions)
            && (classification.grouped_has_subqueries
                || rows_where
                || grouped_keys
                || distinct_on
                || source)
    }

    /// Whether `stmt` groups its rows or has window functions, and holds
    /// subqueries in its SELECT list, HAVING, GROUP BY or DISTINCT ON, in the
    /// ORDER BY of one that groups without windows, or in the WHERE of one
    /// that does not join, all of the family's forms, or why not
    pub(crate) fn grouped_family(
        &self,
        stmt: &SelectStatement,
    ) -> std::result::Result<(), OutOfFamily> {
        let grouped = grouped_block(stmt);
        // A grouped statement's DISTINCT ON key runs as an item, its windows
        // too, and an ORDER BY window as a hidden item the window path adds
        let windowed = stmt
            .columns
            .iter()
            .chain(stmt.distinct_on.iter().filter(|_| grouped))
            .chain(stmt.order_by.iter().map(|ob| &ob.expression))
            .any(QueryClassification::expression_has_window_function);
        if !grouped && !windowed {
            return Err("a statement that neither groups nor has window functions");
        }
        // The windows run over the groups when the statement aggregates first
        if windowed && grouped != get_classification(stmt).has_aggregation {
            return Err("windows over a grouping the aggregation does not run");
        }
        // A set operation's ORDER BY, LIMIT and OFFSET are the whole one's,
        // read over its rows once the blocks gave the first branch's
        let whole = stmt.set_operations.is_empty();
        // A key holding a subquery is computed for each group or row
        let keys: SmallVec<[&Expression; 2]> = stmt
            .order_by
            .iter()
            .map(|ob| &ob.expression)
            .filter(|key| whole && mentions_subquery(key))
            .collect();
        let windows = Executor::used_window_defs(stmt);
        let family = Family {
            executor: self,
            blocks: RefCell::new(SmallVec::new()),
        };
        let mut found = false;
        let list = if grouped {
            Site::GroupedList
        } else {
            Site::Rows
        };
        for column in &stmt.columns {
            if !matches!(column, Expression::Star(_) | Expression::QualifiedStar(_)) {
                family.expression(unaliased(column), 1, list, &mut found)?;
            }
        }
        // A named window's keys are read as an OVER's own
        let over = if grouped {
            Site::GroupedOutput
        } else {
            Site::Subqueries
        };
        for def in &windows {
            let window = (&def.partition_by[..], &def.order_by[..], &def.frame);
            family.window(window, 1, over, &mut found)?;
        }
        if let Some(having) = stmt.having.as_deref() {
            family.expression(having, 1, Site::GroupedOutput, &mut found)?;
        }
        // A key's window functions run as items do
        for key in keys {
            family.expression(key, 1, list, &mut found)?;
        }
        // A DISTINCT ON key is computed as a SELECT item of the statement is
        for key in &stmt.distinct_on {
            family.expression(key, 1, list, &mut found)?;
        }
        for item in grouping_items(stmt) {
            family.expression(item, 1, Site::Subqueries, &mut found)?;
        }
        // The WHERE runs as the statement's blocks too, unless a join's path
        // asks it
        let joined = matches!(stmt.table_expr.as_deref(), Some(Expression::JoinSource(_)));
        if !joined {
            found |= stmt.where_clause.as_deref().is_some_and(mentions_subquery);
        }
        found |= source_values(stmt.table_expr.as_deref()).is_some();
        if !found {
            return Err("no clause the blocks run holds a subquery");
        }
        // A join's rows pass its ON and WHERE as the join path asks them
        match stmt.table_expr.as_deref() {
            Some(Expression::JoinSource(_)) => {}
            table_expr => {
                if let Some(where_clause) = stmt.where_clause.as_deref() {
                    family.expression(where_clause, 1, Site::Subqueries, &mut found)?;
                }
                family.statement_from(table_expr, &mut found)?;
            }
        }
        family.catalog()
    }
}

/// One scope of a chain: the tables it reads, each by the name that
/// qualifies it and the position of its first column, and their columns
/// in that order; a join's statement scope holds its two sides
#[derive(Debug)]
struct ScopeTable {
    /// None for a source without a name, which no qualifier names
    tables: SmallVec<[(Option<SmartString>, usize); 2]>,
    /// The names its programs compile against
    columns: CompactArc<Vec<String>>,
    /// Each column's own name, lowercase, as a bare reference names it
    lower: CompactArc<Vec<String>>,
    types: Vec<DataType>,
    /// The first columns, which a bare name may bind; past them a column is
    /// read only through its table's name
    bare: usize,
    /// The columns a NATURAL or USING join merges, each a left side's column,
    /// the right side's it is one column with under a bare name, and the one
    /// of them the merged column reads, by [`merged_slot`]
    merged: SmallVec<[(usize, usize, usize); 1]>,
    /// Each stored table's first column and the column its rowid reads,
    /// None for a table without a primary key whose rows carry no row id
    rowids: SmallVec<[(usize, Option<usize>); 2]>,
}

impl ScopeTable {
    /// The scope of the stored table `schema`, whose rowid it reads: its
    /// primary key, else, when `slot`, a column past its own its rows carry;
    /// refused for a table an older build let a column of that name
    fn of_table(name: impl Into<Option<SmartString>>, schema: &Schema, slot: bool) -> Result<Self> {
        let mut scope = Self::of(name, schema);
        if !scope.rowids.is_empty() {
            schema.check_column_names()?;
        }
        match schema.rowid_column() {
            Some(key) => scope.rowids.push((0, Some(key))),
            None if slot => {
                let at = scope.columns.len();
                let with_slot = |names: &[String]| {
                    let names = names.iter().cloned().chain([ROWID_SLOT.to_string()]);
                    CompactArc::new(names.collect::<Vec<_>>())
                };
                scope.columns = with_slot(&scope.columns);
                scope.lower = with_slot(&scope.lower);
                scope.types.push(DataType::Integer);
                scope.bare += 1;
                scope.rowids.push((0, Some(at)));
            }
            None => scope.rowids.push((0, None)),
        }
        Ok(scope)
    }

    /// Whether column `at` is a row id slot, which no `*` shows
    fn is_slot(&self, at: usize) -> bool {
        self.lower[at] == ROWID_SLOT
    }

    /// The columns of `range`, one table's, that a `*` shows: all but its
    /// row id slot, which comes last
    fn shown(&self, range: std::ops::Range<usize>) -> std::ops::Range<usize> {
        match range.end > range.start && self.is_slot(range.end - 1) {
            true => range.start..range.end - 1,
            false => range,
        }
    }

    /// Whether the scope's first table is read with its row id slot
    fn widens(&self) -> bool {
        matches!(self.rowids.first(), Some(&(_, Some(at))) if self.is_slot(at))
    }

    fn of(name: impl Into<Option<SmartString>>, schema: &Schema) -> Self {
        // A column a join's run names under its table is read by its own name
        let lower = schema.column_names_lower_arc();
        let lower = match lower.iter().any(|c| c.contains(QUALIFIER_SEP)) {
            true => CompactArc::new(lower.iter().map(|c| bare_name(c).to_string()).collect()),
            false => lower,
        };
        // A derived table's rowid is each output column of that name
        let rowids = (lower.iter().enumerate())
            .filter(|(_, c)| is_rowid_name(c))
            .map(|(at, _)| (0, Some(at)))
            .collect();
        Self {
            tables: smallvec::smallvec![(name.into(), 0)],
            columns: schema.column_names_arc(),
            lower,
            types: schema.columns.iter().map(|c| c.data_type).collect(),
            bare: schema.columns.len(),
            merged: SmallVec::new(),
            rowids,
        }
    }

    /// The scope of a join of `left` and `right`: their tables side by side,
    /// the right's columns after the left's
    fn beside(left: Self, right: Self) -> Self {
        let offset = left.columns.len();
        let mut tables = left.tables;
        tables.extend(
            right
                .tables
                .into_iter()
                .map(|(name, at)| (name, at + offset)),
        );
        let joined = |left: &[String], right: &[String]| {
            CompactArc::new(left.iter().chain(right).cloned().collect::<Vec<_>>())
        };
        let mut merged = left.merged;
        merged.extend(
            right
                .merged
                .iter()
                .map(|(left, right, slot)| (left + offset, right + offset, slot + offset)),
        );
        let mut rowids = left.rowids;
        rowids.extend(
            right
                .rowids
                .iter()
                .map(|(start, at)| (start + offset, at.map(|at| at + offset))),
        );
        Self {
            tables,
            columns: joined(&left.columns, &right.columns),
            lower: joined(&left.lower, &right.lower),
            types: left.types.into_iter().chain(right.types).collect(),
            bare: offset + right.lower.len(),
            merged,
            rowids,
        }
    }

    /// The scope of `join` of `left` and `right`, each name its USING list or
    /// a NATURAL join merges one column: the column the left side's bare name
    /// reads with the right side's, a side that is a join reading its own
    /// merge. A full join's merged columns follow the sides' under no table
    fn joined(join: &JoinTableSource, left: Self, right: Self) -> Self {
        let (left_names, right_names) = (&left.lower[..left.bare], &right.lower[..right.bare]);
        let natural = join.join_type.to_uppercase().contains("NATURAL");
        let names = join
            .using_columns
            .iter()
            .map(|c| c.value_lower.as_str())
            .chain(left_names.iter().map(String::as_str).filter(|_| natural));
        let width = left.lower.len() + right.lower.len();
        let mut merged: SmallVec<[(usize, usize, usize); 1]> = SmallVec::new();
        for name in names {
            let at = |names: &[String]| names.iter().position(|c| c == name);
            if let (Some(l), Some(r)) = (at(left_names), at(right_names)) {
                let (l, r) = (left.merged_at(l), left.lower.len() + right.merged_at(r));
                if !merged
                    .iter()
                    .any(|&(left, right, _)| (left, right) == (l, r))
                {
                    let past = width + merged.iter().filter(|m| m.2 >= width).count();
                    merged.push((l, r, merged_slot(&join.join_type, l, r, past)));
                }
            }
        }
        let mut scope = Self::beside(left, right);
        scope.merged.extend(merged);
        scope.with_merged_columns(width);
        scope
    }

    /// This scope with a column after its first `width` for each pair whose
    /// merged column reads there, under the pair's left column's name and
    /// the type its two columns share
    fn with_merged_columns(&mut self, width: usize) {
        let pairs: SmallVec<[(usize, usize); 1]> = (self.merged.iter())
            .filter(|m| m.2 >= width)
            .map(|&(l, r, _)| (l, r))
            .collect();
        if pairs.is_empty() {
            return;
        }
        let appended = |names: &[String]| {
            let past = pairs.iter().map(|&(l, _)| names[l].clone());
            CompactArc::new(names.iter().cloned().chain(past).collect::<Vec<_>>())
        };
        self.tables.push((None, width));
        self.columns = appended(&self.columns);
        self.lower = appended(&self.lower);
        for &(l, r) in &pairs {
            let shared = self.types[l] == self.types[r];
            self.types.push(if shared {
                self.types[l]
            } else {
                DataType::Null
            });
        }
        self.bare = self.lower.len();
    }

    /// The scope of the FROM entry `side`, its tables `leaves` in turn and
    /// each join among them merging columns as [`Self::joined`] does
    fn of_side(
        side: &Expression,
        leaves: &mut impl Iterator<Item = Result<Self>>,
    ) -> Result<Option<Self>> {
        match side {
            Expression::JoinSource(join) => {
                let Some(left) = Self::of_side(&join.left, leaves)? else {
                    return Ok(None);
                };
                let Some(right) = Self::of_side(&join.right, leaves)? else {
                    return Ok(None);
                };
                let width = left.lower.len() + right.lower.len();
                let scope = Self::joined(join, left, right);
                // Its merged columns are a leaf of their own, which it lays out
                if scope.lower.len() > width && leaves.next().transpose()?.is_none() {
                    return Ok(None);
                }
                Ok(Some(scope))
            }
            _ => leaves.next().transpose(),
        }
    }

    /// This scope read by position, each column under a name no column can
    /// have: a name two of its tables share binds the one its qualifier
    /// names, never the first, and no name a table chose binds it elsewhere
    fn by_position(&self) -> Self {
        let width = self.lower.len();
        Self {
            tables: self.tables.clone(),
            columns: CompactArc::new((0..width).map(|i| format!("{RESOLVED}#{i}")).collect()),
            lower: CompactArc::clone(&self.lower),
            types: self.types.clone(),
            bare: self.bare,
            merged: self.merged.clone(),
            rowids: self.rowids.clone(),
        }
    }

    /// This scope with the projected row its keys read after its columns,
    /// under a table no qualifier names: each output column by the SELECT
    /// alias `items` gives it, or by a name no reference can spell
    fn with_items(&self, items: &[Option<SmartString>]) -> Self {
        debug_assert_eq!(self.bare, self.lower.len());
        let names = || {
            items.iter().enumerate().map(|(at, name)| match name {
                Some(name) => name.to_string(),
                None => format!("{RESOLVED}#item{at}"),
            })
        };
        let mut tables = self.tables.clone();
        tables.push((None, self.lower.len()));
        Self {
            tables,
            columns: CompactArc::new(self.columns.iter().cloned().chain(names()).collect()),
            lower: CompactArc::new(self.lower.iter().cloned().chain(names()).collect()),
            types: self
                .types
                .iter()
                .copied()
                .chain(items.iter().map(|_| DataType::Null))
                .collect(),
            bare: self.lower.len() + items.len(),
            merged: self.merged.clone(),
            rowids: self.rowids.clone(),
        }
    }

    /// Whether more than one of its tables has a column named `name`
    fn shared(&self, name: &str) -> bool {
        let mut tables = self.tables.iter().enumerate().filter(|(at, _)| {
            let (_, range) = self.table(self.tables[*at].1);
            self.lower[range].iter().any(|c| c == name)
        });
        tables.next().is_some() && tables.next().is_some()
    }

    /// Column `at` as a reference spells it: qualified by its table when
    /// the scope has more than one
    fn spelled(&self, at: usize) -> String {
        let table = self.tables.iter().rev().find(|(_, start)| *start <= at);
        match table {
            Some((Some(table), _)) if self.tables.len() > 1 => {
                format!("{table}.{}", self.lower[at])
            }
            _ => self.lower[at].clone(),
        }
    }

    /// The scope of a block without FROM: no columns, and no name a
    /// qualifier could find, so every name reads an enclosing scope
    fn unnamed() -> Self {
        Self {
            tables: SmallVec::new(),
            columns: CompactArc::new(Vec::new()),
            lower: CompactArc::new(Vec::new()),
            types: Vec::new(),
            bare: 0,
            merged: SmallVec::new(),
            rowids: SmallVec::new(),
        }
    }

    /// The joined row a join path lays out as `columns` from its `leaves`,
    /// the first `sides.0` of them read as its left side's `sides.1` columns:
    /// the one split, in leaf order, where each column spells its leaf's
    /// name, a dot and its own name, and a leaf has its known names and width.
    /// Read by position as `joined`'s are; None when no split or several fit
    fn of_join_columns(
        columns: &[String],
        leaves: &[JoinLeaf],
        sides: (usize, usize),
    ) -> Option<Self> {
        let (n, m) = (columns.len(), leaves.len());
        if m < 2 || sides.0 == 0 || sides.0 >= m || sides.1 > n {
            return None;
        }
        let spelled: Vec<String> = columns.iter().map(|c| c.to_lowercase()).collect();
        // The own name column `at` spells as the `offset`-th of `leaf`
        let own = |leaf: &JoinLeaf, offset: usize, at: usize| -> Option<&str> {
            let name = match &leaf.name {
                Some(table) => spelled[at]
                    .strip_prefix(table.as_str())?
                    .strip_prefix(QUALIFIER_SEP)?,
                None => Some(spelled[at].as_str()).filter(|c| !c.contains(QUALIFIER_SEP))?,
            };
            match &leaf.columns {
                Some(names) => names.get(offset).filter(|n| n.to_lowercase() == name)?,
                None => &spelled[at],
            };
            Some(name)
        };
        // How many splits give the first `e` columns to the first `i` leaves,
        // 2 for several, and where the last of them starts
        let mut ways = vec![vec![0u8; n + 1]; m + 1];
        let mut starts = vec![vec![0usize; n + 1]; m + 1];
        ways[0][0] = 1;
        for (i, leaf) in leaves.iter().enumerate() {
            // The right side starts where the left side's columns, as read, end
            if i == sides.0 {
                for (end, reached) in ways[i].iter_mut().enumerate() {
                    if end != sides.1 {
                        *reached = 0;
                    }
                }
            }
            for start in 0..n {
                let reached = ways[i][start];
                if reached == 0 {
                    continue;
                }
                let width = leaf.width;
                let mut end = start;
                while end < n && width.is_none_or(|w| end - start < w) {
                    if own(leaf, end - start, end).is_none() {
                        break;
                    }
                    end += 1;
                    if width.is_none_or(|w| end - start == w) {
                        ways[i + 1][end] = (ways[i + 1][end] + reached).min(2);
                        starts[i + 1][end] = start;
                    }
                }
            }
        }
        if ways[m][n] != 1 {
            return None;
        }
        let mut bounds = vec![n; m + 1];
        for i in (0..m).rev() {
            bounds[i] = starts[i + 1][bounds[i + 1]];
        }
        let mut tables: SmallVec<[(Option<SmartString>, usize); 2]> = SmallVec::new();
        let mut lower = Vec::with_capacity(n);
        for (i, leaf) in leaves.iter().enumerate() {
            tables.push((leaf.name.as_deref().map(SmartString::from), bounds[i]));
            for at in bounds[i]..bounds[i + 1] {
                lower.push(own(leaf, at - bounds[i], at)?.to_string());
            }
        }
        Some(Self {
            tables,
            columns: CompactArc::new(
                (0..columns.len())
                    .map(|i| format!("{RESOLVED}#{i}"))
                    .collect(),
            ),
            lower: CompactArc::new(lower),
            types: vec![DataType::Null; columns.len()],
            bare: columns.len(),
            merged: SmallVec::new(),
            rowids: SmallVec::new(),
        })
    }

    /// The name qualifying the table whose columns include `index`, and the
    /// columns of that table
    fn table(&self, index: usize) -> (Option<&SmartString>, std::ops::Range<usize>) {
        let at = self
            .tables
            .iter()
            .rposition(|(_, start)| *start <= index)
            .unwrap_or(0);
        let end = self
            .tables
            .get(at + 1)
            .map_or(self.lower.len(), |(_, start)| *start);
        (self.tables[at].0.as_ref(), self.tables[at].1..end)
    }

    /// The column the merged column read through column `at` is: `at`'s
    /// pair's, then each pair over it in turn, a join's pairs following its
    /// sides'; `at` itself outside every pair
    fn merged_at(&self, mut at: usize) -> usize {
        for &(left, right, slot) in &self.merged {
            if at == left || at == right {
                at = slot;
            }
        }
        at
    }

    /// An error when a column in `rest` is also named `name`: a reference to
    /// a name two columns have is ambiguous, in one table or in two
    fn unique(
        &self,
        rest: impl IntoIterator<Item = usize>,
        name: &str,
        spelled: &dyn std::fmt::Display,
    ) -> Result<()> {
        match rest.into_iter().any(|i| self.lower[i] == name) {
            true => Err(ambiguous_column(spelled)),
            false => Ok(()),
        }
    }
}

/// The scope of a join side's table: a stored table's with its rowid, any
/// other source's with its columns
fn leaf_scope((name, schema, stored): &SideLeaf) -> Result<ScopeTable> {
    let name = name.as_deref().map(|n| SmartString::from(n.to_lowercase()));
    match stored {
        true => ScopeTable::of_table(name, schema, false),
        false => Ok(ScopeTable::of(name, schema)),
    }
}

/// The scope of each side of `join` over `sides`, its tables side by side,
/// read by position in the joined row
fn side_scopes(join: &JoinTableSource, sides: &JoinSides) -> Result<Option<[ScopeTable; 2]>> {
    let side_scope = |expr: &Expression, side: &JoinSide| {
        ScopeTable::of_side(expr, &mut side.leaves.iter().map(leaf_scope))
    };
    let Some(left) = side_scope(&join.left, &sides[0])? else {
        return Ok(None);
    };
    let Some(right) = side_scope(&join.right, &sides[1])? else {
        return Ok(None);
    };
    Ok(Some([left, right]))
}

/// The equalities of the columns `join` merges by a NATURAL join or a USING
/// list over `sides`, each read by its place in the joined row, a side that
/// is a join read by its merged column; None when it merges none
pub(crate) fn merged_condition(
    join: &JoinTableSource,
    sides: &JoinSides,
) -> Result<Option<Expression>> {
    if join.using_columns.is_empty() && !join.join_type.to_uppercase().contains("NATURAL") {
        return Ok(None);
    }
    let Some([left, right]) = side_scopes(join, sides)? else {
        return Ok(None);
    };
    let inner = left.merged.len() + right.merged.len();
    let scope = ScopeTable::joined(join, left, right);
    let column = |at: usize| {
        let name = &scope.lower[at];
        Box::new(Expression::Column(ColumnRef {
            index: at as u32,
            name: ident(name, name),
        }))
    };
    let equalities = scope.merged[inner..].iter().map(|&(l, r, _)| {
        Expression::Infix(InfixExpression::new(
            Token::new(TokenType::Operator, "=", Position::default()),
            column(l),
            "=".to_string(),
            column(r),
        ))
    });
    Ok(crate::executor::utils::combine_predicates_with_and(
        equalities.collect(),
    ))
}

/// The leaf, after its tables', holding the merged columns of `join` over
/// `sides` when it is a side of another join: a full join's, under no name;
/// None for another join
pub(crate) fn merged_leaf(join: &JoinTableSource, sides: &JoinSides) -> Result<Option<SideLeaf>> {
    if !join.join_type.to_uppercase().contains("FULL") {
        return Ok(None);
    }
    let Some([left, right]) = side_scopes(join, sides)? else {
        return Ok(None);
    };
    let width = left.lower.len() + right.lower.len();
    let scope = ScopeTable::joined(join, left, right);
    let columns: Vec<SchemaColumn> = (width..scope.lower.len())
        .enumerate()
        .map(|(i, at)| SchemaColumn::new(i, &scope.columns[at], scope.types[at], true, false))
        .collect();
    Ok((!columns.is_empty()).then(|| (None, CompactArc::new(Schema::new("", columns)), false)))
}

/// The column of a `join_type` join's pair `left`, `right` its merged
/// column reads: a full join's `past`, a column after the joined row's
/// holding the pair's first value not NULL, a right join's right side's,
/// else the left side's
pub(crate) fn merged_slot(join_type: &str, left: usize, right: usize, past: usize) -> usize {
    let join_type = join_type.to_uppercase();
    match (join_type.contains("FULL"), join_type.contains("RIGHT")) {
        (true, _) => past,
        (false, true) => right,
        (false, false) => left,
    }
}

/// An error when a column of `merges`, the pairs a NATURAL join or a USING
/// list merges in `scope`, shares its name with another of its table
fn merged_once(scope: &ScopeTable, merges: &[(usize, usize, usize)]) -> Result<()> {
    for &(left, right, _) in merges {
        for at in [left, right] {
            let (table, range) = scope.table(at);
            let name = scope.lower[at].as_str();
            let spelled = match table {
                None => name.to_string(),
                Some(table) => format!("{table}.{name}"),
            };
            scope.unique(range.filter(|&i| i != at), name, &spelled)?;
        }
    }
    Ok(())
}

/// The refusal of a name two columns carry
pub(crate) fn ambiguous_column(spelled: &dyn std::fmt::Display) -> Error {
    Error::invalid_argument(format!("column reference '{}' is ambiguous", spelled))
}

/// What an expression reads, one bit per scope of the chain: bit 0 the
/// block's own table, bit 1 the enclosing scope, and so on
type Reads = u32;

/// What the walk over a statement a block runs whole meets: a name bound
/// beyond the block, with the depth of its scope in the block's chain and
/// its column there, a parameter, or a SELECT alias a key's subquery reads,
/// with whether it computes it or binds its name only
enum Reach<'x> {
    Outer(&'x Expression, usize, usize),
    Param(&'x Expression),
    DistinctAlias(&'x SmartString, bool),
    /// An EXISTS's star of a table beyond its statement, which stands as
    /// NULLs: the depth of the star's scope in the block's chain, 0 for one
    /// inside the block, and its columns there
    OuterStar(usize, std::ops::Range<usize>),
}

/// One statement level of a [`StatementWalk`]: its scope, then those it
/// sees, the first `inside` of them inside the block, and its SELECT
/// aliases; `check` raises a name no scope has, for a clause nothing runs
#[derive(Clone)]
struct Level<'s> {
    scopes: Vec<&'s ScopeTable>,
    inside: usize,
    aliases: Vec<SmartString>,
    check: Check,
    distinct_key: bool,
}

/// Which clauses of a walked statement raise a name no scope has, since
/// the statement runs without them
#[derive(Clone, Copy, PartialEq)]
enum Check {
    Off,
    Order,
    All,
    /// The whole expression is unused, so nested EXISTS filters bind too
    Names,
}

impl Check {
    fn rows(self) -> Self {
        match self {
            Self::Order => Self::Off,
            other => other,
        }
    }
}

/// A statement a block runs whole, its names bound as a block's are: the
/// nearest scope with that column, the statement's own SELECT aliases
/// among its own. A name bound beyond the block goes to `on`, which gives
/// what stands in its place
struct StatementWalk<'w> {
    executor: &'w Executor,
    ctx: &'w ExecutionContext,
    on: &'w mut dyn FnMut(Reach<'_>) -> Result<Option<Expression>>,
    /// Whether a view whose query only its run can name may run here; an
    /// EXPLAIN runs nothing
    runs: bool,
    /// The SELECT aliases of the statements around the one walked, each with
    /// the scope count of its statement and whether its DISTINCT ON key is
    /// being bound. A bare name reads it ahead of columns farther out
    visible: Vec<(SmartString, usize, bool)>,
    /// The CTEs of the WITH clauses around the statement walked, innermost
    /// last, with their columns: a FROM reads them ahead of any other name
    ctes: Vec<(SmartString, Vec<String>)>,
}

impl StatementWalk<'_> {
    /// The subquery `sq` of a clause walked at `level`, which sees that
    /// level's SELECT aliases besides its scopes
    fn nested(
        &mut self,
        sq: &SelectStatement,
        level: &Level<'_>,
        (check, exists): (Check, bool),
    ) -> Result<SelectStatement> {
        let mark = self.visible.len();
        let owner = level.scopes.len();
        self.visible.extend(
            level
                .aliases
                .iter()
                .map(|alias| (alias.clone(), owner, level.distinct_key)),
        );
        let walked = self.statement_of(sq, &level.scopes, level.inside, check, exists);
        self.visible.truncate(mark);
        Ok(walked?.0)
    }

    /// Each subquery of `expr`, walked over the scopes `enclosing`
    fn subqueries_of(&mut self, expr: &Expression, enclosing: &[&ScopeTable]) -> Result<()> {
        let block = |walk: &mut Self, sq: &SelectStatement, exists: bool| {
            walk.statement_of(sq, enclosing, 0, Check::All, exists)
                .map(drop)
        };
        match expr {
            Expression::ScalarSubquery(sq) => block(self, &sq.subquery, false),
            Expression::Exists(exists) => block(self, &exists.subquery, true),
            Expression::AllAny(all_any) => {
                self.subqueries_of(&all_any.left, enclosing)?;
                block(self, &all_any.subquery, false)
            }
            other => for_each_child(other, &mut |child| self.subqueries_of(child, enclosing)),
        }
    }

    /// `stmt` over the scopes `enclosing`, nearest first, the first `inside`
    /// of them inside the block, with the names its rows have, as
    /// `output_names` gives them, and the scope its FROM gives it
    #[allow(clippy::type_complexity)]
    fn statement(
        &mut self,
        stmt: &SelectStatement,
        enclosing: &[&ScopeTable],
        inside: usize,
        check: Check,
    ) -> Result<(SelectStatement, Vec<String>, ScopeTable)> {
        self.statement_of(stmt, enclosing, inside, check, false)
    }

    /// [`Self::statement`], of an EXISTS when `exists`
    #[allow(clippy::type_complexity)]
    fn statement_of(
        &mut self,
        stmt: &SelectStatement,
        enclosing: &[&ScopeTable],
        inside: usize,
        check: Check,
        exists: bool,
    ) -> Result<(SelectStatement, Vec<String>, ScopeTable)> {
        // Its own CTEs are read by it and the statements inside it alone
        let mark = self.ctes.len();
        // A nested DISTINCT ON can also compute items its keys read
        let unused = exists
            && stmt.distinct_on.is_empty()
            && !grouped_block(stmt)
            && exists_rewrites_items(stmt, exists_drops_order(stmt));
        let read = (check, unused, exists, false);
        let walked = self.statement_in_scope(stmt, enclosing, inside, read);
        self.ctes.truncate(mark);
        walked
    }

    /// `with`'s CTEs, each walked over the scopes `enclosing` and then read
    /// by its name; a recursive one's members read it as its first does
    fn with_clause(
        &mut self,
        with: &WithClause,
        enclosing: &[&ScopeTable],
        inside: usize,
        check: Check,
    ) -> Result<WithClause> {
        let mut ctes = Vec::with_capacity(with.ctes.len());
        for cte in &with.ctes {
            let columns = |names: Vec<String>| -> Result<Vec<String>> {
                match cte.column_names.is_empty() {
                    true => Ok(names),
                    false => Ok(cte
                        .column_names
                        .iter()
                        .map(|c| c.value.to_string())
                        .collect()),
                }
            };
            let name = cte.name.value_lower.clone();
            if cte.is_recursive {
                let (_, names, _) =
                    self.statement(&first_branch_of(&cte.query), enclosing, inside, check)?;
                self.ctes.push((name.clone(), columns(names)?));
            }
            let (query, names, _) = self.statement(&cte.query, enclosing, inside, check)?;
            if !cte.is_recursive {
                self.ctes.push((name, columns(names)?));
            }
            ctes.push(CommonTableExpression {
                query: Box::new(query),
                ..cte.clone()
            });
        }
        Ok(WithClause {
            ctes,
            ..with.clone()
        })
    }

    /// [`Self::statement`] with the CTEs it reads in scope, of an EXISTS
    /// when `exists`; with `reports`, each of its aliases a subquery of its
    /// DISTINCT ON keys reads goes to `on`
    #[allow(clippy::type_complexity)]
    fn statement_in_scope(
        &mut self,
        stmt: &SelectStatement,
        enclosing: &[&ScopeTable],
        inside: usize,
        (check, unused_items, exists, reports): (Check, bool, bool, bool),
    ) -> Result<(SelectStatement, Vec<String>, ScopeTable)> {
        let with = match &stmt.with {
            Some(with) => Some(self.with_clause(with, enclosing, inside, check)?),
            None => None,
        };
        let (table_expr, own) = self.from(
            stmt.table_expr.as_deref(),
            enclosing,
            inside,
            (check, false),
        )?;
        let outer_stars = match exists {
            true => outer_stars_as_nulls(stmt, &own, enclosing)?,
            false => None,
        };
        if outer_stars.is_some() {
            for item in &stmt.columns {
                let Expression::QualifiedStar(star) = item else {
                    continue;
                };
                if qualified_star_columns(star, &own).is_ok() {
                    continue;
                }
                let (at, columns) = qualified_star_at(star, enclosing)?;
                (self.on)(Reach::OuterStar((at + 1).saturating_sub(inside), columns))?;
            }
        }
        let stmt = outer_stars.as_ref().unwrap_or(stmt);
        let mut scopes = Vec::with_capacity(enclosing.len() + 1);
        scopes.push(&own);
        scopes.extend_from_slice(enclosing);
        let aliases = stmt
            .columns
            .iter()
            .filter_map(|item| match item {
                Expression::Aliased(aliased) => Some(aliased.alias.value_lower.clone()),
                _ => None,
            })
            .collect();
        // A SELECT item reads no alias of its own list; the clauses after it
        // do. Its names are bound even where the statement runs without it
        let items = Level {
            scopes: scopes.clone(),
            inside: inside + 1,
            aliases: Vec::new(),
            distinct_key: false,
            check: match (unused_items, check) {
                (true, _) => Check::Names,
                (false, Check::Order) => Check::All,
                (false, check) => check,
            },
        };
        // An item its WHERE or ORDER BY reads by its alias is computed
        let computed = Level {
            check: match check {
                Check::Order => Check::All,
                check => check,
            },
            ..items.clone()
        };
        let read_by_clause = match unused_items {
            true => clause_read_items(stmt, &own.columns),
            false => Vec::new(),
        };
        let level = Level {
            scopes,
            inside: inside + 1,
            aliases,
            check: check.rows(),
            distinct_key: false,
        };
        let sorted = Level {
            check: if check == Check::Order {
                Check::All
            } else {
                check
            },
            ..level.clone()
        };
        // A count is read before any row: no row is in its scope, an
        // enclosing one included
        let counted = Level {
            scopes: Vec::new(),
            aliases: Vec::new(),
            ..level.clone()
        };
        let names = output_names(stmt, &own, false)?;
        // Its ORDER BY positions count the columns it shows, whether or not
        // it ever runs
        if let Some(position) =
            crate::parser::scope::order_position_outside(stmt, Some(names.len()))
        {
            return Err(Error::invalid_argument(
                crate::parser::scope::order_position_message(position.value),
            ));
        }
        let all = |walk: &mut Self, exprs: &[Expression]| {
            exprs
                .iter()
                .map(|e| walk.expr(e, &level))
                .collect::<Result<Vec<_>>>()
        };
        let one = |walk: &mut Self, expr: &Option<Box<Expression>>| {
            expr.as_deref()
                .map(|e| walk.expr(e, &level).map(Box::new))
                .transpose()
        };
        let count = |walk: &mut Self, expr: &Option<Box<Expression>>| {
            expr.as_deref()
                .map(|e| walk.expr(e, &counted).map(Box::new))
                .transpose()
        };
        let order = |walk: &mut Self, order: &[OrderByExpression], at: &Level<'_>| {
            order
                .iter()
                .map(|o| {
                    Ok(OrderByExpression {
                        expression: walk.expr(&o.expression, at)?,
                        ..o.clone()
                    })
                })
                .collect::<Result<Vec<_>>>()
        };
        let group_by = match &stmt.group_by.modifier {
            GroupByModifier::GroupingSets(sets) => GroupByClause::grouping_sets(
                sets.iter()
                    .map(|set| all(self, set))
                    .collect::<Result<_>>()?,
            ),
            modifier => GroupByClause {
                columns: all(self, &stmt.group_by.columns)?,
                modifier: modifier.clone(),
            },
        };
        let walked = SelectStatement {
            distinct_on: if reports && !stmt.distinct_on.is_empty() {
                let key_level = Level {
                    distinct_key: true,
                    ..level.clone()
                };
                stmt.distinct_on
                    .iter()
                    .map(|key| self.expr(key, &key_level))
                    .collect::<Result<_>>()?
            } else {
                all(self, &stmt.distinct_on)?
            },
            columns: stmt
                .columns
                .iter()
                .enumerate()
                .map(
                    |(at, e)| match read_by_clause.get(at).copied().unwrap_or(false) {
                        true => self.item(e, &computed),
                        false => self.item(e, &items),
                    },
                )
                .collect::<Result<_>>()?,
            table_expr: table_expr.map(Box::new),
            where_clause: one(self, &stmt.where_clause)?,
            group_by,
            having: one(self, &stmt.having)?,
            window_defs: stmt
                .window_defs
                .iter()
                .map(|def| {
                    Ok(WindowDefinition {
                        partition_by: all(self, &def.partition_by)?,
                        order_by: order(self, &def.order_by, &level)?,
                        frame: def
                            .frame
                            .as_ref()
                            .map(|frame| self.frame(frame, &level))
                            .transpose()?,
                        name: def.name.clone(),
                    })
                })
                .collect::<Result<_>>()?,
            order_by: order(self, &stmt.order_by, &sorted)?,
            limit: count_reads_column(stmt).and_then(|()| count(self, &stmt.limit))?,
            offset: count(self, &stmt.offset)?,
            set_operations: stmt
                .set_operations
                .iter()
                .map(|op| {
                    let (right, ..) = self.statement(&op.right, enclosing, inside, check)?;
                    Ok(SetOperation {
                        operation: op.operation.clone(),
                        right: Box::new(right),
                    })
                })
                .collect::<Result<_>>()?,
            with,
            ..stmt.clone()
        };
        Ok((walked, names, own))
    }

    /// A FROM walked over the scopes it sees, `enclosing` and not its
    /// siblings, and the scope it gives its statement; a table `joined`
    /// carries no row id slot, as a join reads none
    fn from(
        &mut self,
        table_expr: Option<&Expression>,
        enclosing: &[&ScopeTable],
        inside: usize,
        (check, joined): (Check, bool),
    ) -> Result<(Option<Expression>, ScopeTable)> {
        // A FROM runs with its statement unless no clause of it does
        let check = check.rows();
        let beside = Level {
            scopes: enclosing.to_vec(),
            inside,
            aliases: Vec::new(),
            check,
            distinct_key: false,
        };
        let untyped = |name: Option<&SmartString>, columns: &[String]| {
            let schema = untyped_schema(name.map_or("", |n| n.as_str()), columns);
            ScopeTable::of(name.cloned(), &schema)
        };
        let Some(table_expr) = table_expr else {
            return Ok((None, ScopeTable::unnamed()));
        };
        let scope = match table_expr {
            Expression::TableSource(ts) => {
                let name = ts.alias.as_ref().unwrap_or(&ts.name).value_lower.clone();
                let lower = &ts.name.value_lower;
                let walked_cte = self.ctes.iter().rev().find(|(cte, _)| cte == lower);
                if let Some((_, columns)) = walked_cte {
                    let scope = untyped(Some(&name), columns);
                    return Ok((Some(table_expr.clone()), scope));
                }
                match self.executor.named(self.ctx, lower)? {
                    Named::Cte((columns, _)) => untyped(Some(&name), columns),
                    Named::View(view) => untyped(
                        Some(&name),
                        &view_names(
                            self.executor,
                            &view,
                            self.ctx,
                            self.runs && check != Check::Names,
                        )?,
                    ),
                    Named::Table => {
                        let schema =
                            self.executor
                                .engine
                                .get_table_schema(lower)
                                .map_err(|e| match e {
                                    Error::TableNotFound(_) => {
                                        Error::TableOrViewNotFound(ts.name.value.to_string())
                                    }
                                    other => other,
                                })?;
                        // A table read AS OF has no rowid
                        match ts.as_of {
                            Some(_) => ScopeTable::of(name, &schema),
                            None => ScopeTable::of_table(name, &schema, !joined)?,
                        }
                    }
                }
            }
            Expression::ValuesSource(values) => {
                let rows = values
                    .rows
                    .iter()
                    .map(|row| row.iter().map(|e| self.expr(e, &beside)).collect())
                    .collect::<Result<_>>()?;
                let name = values.alias.as_ref().map(|a| a.value_lower.clone());
                let scope = untyped(name.as_ref(), &Executor::values_columns(values));
                let walked = ValuesTableSource {
                    rows,
                    ..(**values).clone()
                };
                return Ok((Some(Expression::ValuesSource(Box::new(walked))), scope));
            }
            Expression::FunctionTableSource(function) => {
                let arguments = function
                    .arguments
                    .iter()
                    .map(|e| self.expr(e, &beside))
                    .collect::<Result<_>>()?;
                let name = &function
                    .alias
                    .as_ref()
                    .unwrap_or(&function.function)
                    .value_lower;
                let scope = untyped(Some(name), &Executor::tvf_columns(function)?);
                let walked = FunctionTableSource {
                    arguments,
                    ..(**function).clone()
                };
                return Ok((
                    Some(Expression::FunctionTableSource(Box::new(walked))),
                    scope,
                ));
            }
            Expression::SubquerySource(derived) => {
                let (subquery, names, own) =
                    self.statement(&derived.subquery, enclosing, inside, check)?;
                let name = derived.alias.as_ref().map(|a| a.value_lower.clone());
                let scope = match derived.keeps_names {
                    true => untyped(name.as_ref(), &output_names(&derived.subquery, &own, true)?),
                    false => untyped(name.as_ref(), &names),
                };
                let walked = SubqueryTableSource {
                    subquery: Box::new(subquery),
                    ..(**derived).clone()
                };
                return Ok((Some(Expression::SubquerySource(Box::new(walked))), scope));
            }
            // Each side sees what the join does, not its sibling; the ON
            // sees both, as the statement's other clauses do
            Expression::JoinSource(join) => {
                let (left, left_scope) =
                    self.from(Some(&join.left), enclosing, inside, (check, true))?;
                let (right, right_scope) =
                    self.from(Some(&join.right), enclosing, inside, (check, true))?;
                let (Some(left), Some(right)) = (left, right) else {
                    return Err(Error::internal("a join side without a source"));
                };
                let scope = ScopeTable::joined(join, left_scope, right_scope);
                let condition = match join.condition.as_deref() {
                    Some(on) => {
                        let mut scopes = Vec::with_capacity(enclosing.len() + 1);
                        scopes.push(&scope);
                        scopes.extend_from_slice(enclosing);
                        let level = Level {
                            scopes,
                            inside: inside + 1,
                            aliases: Vec::new(),
                            check,
                            distinct_key: false,
                        };
                        Some(Box::new(self.expr(on, &level)?))
                    }
                    None => None,
                };
                let walked = JoinTableSource {
                    left: Box::new(left),
                    right: Box::new(right),
                    condition,
                    ..(**join).clone()
                };
                return Ok((Some(Expression::JoinSource(Box::new(walked))), scope));
            }
            _ => {
                return Err(Error::internal(
                    "a derived table's FROM the family does not read",
                ))
            }
        };
        Ok((Some(table_expr.clone()), scope))
    }

    /// `expr` at `level`, each name bound beyond the block replaced
    fn expr(&mut self, expr: &Expression, level: &Level<'_>) -> Result<Expression> {
        let chain = Chain {
            scopes: &level.scopes,
        };
        let beyond = |depth: usize| depth.checked_sub(level.inside).map(|d| d + 1);
        let nested = |exists: bool| match (level.check, exists) {
            (Check::All, true) => Check::Order,
            (check, _) => check,
        };
        match expr {
            Expression::Identifier(id) => {
                if level.aliases.contains(&id.value_lower) {
                    return Ok(expr.clone());
                }
                // The scope of the nearest statement around it with that alias;
                // only a column of a scope up to it comes before the alias
                let alias = self
                    .visible
                    .iter()
                    .rev()
                    .find(|(name, ..)| *name == id.value_lower)
                    .and_then(|(_, owner, key)| {
                        level.scopes.len().checked_sub(*owner).map(|at| (at, *key))
                    });
                let near = Chain {
                    scopes: alias.map_or(&level.scopes[..], |(at, _)| &level.scopes[..=at]),
                };
                match near.bare(id) {
                    Ok(Some((depth, index))) => match beyond(depth) {
                        Some(depth) => self.outer(expr, depth, index),
                        None => Ok(expr.clone()),
                    },
                    // An alias of a statement around it is read at its run
                    Err(Error::ColumnNotFound(_)) if alias.is_some() => {
                        if matches!(alias, Some((_, true))) {
                            let computed = level.check != Check::Names;
                            (self.on)(Reach::DistinctAlias(&id.value_lower, computed))?;
                        }
                        Ok(expr.clone())
                    }
                    Err(e) if level.check != Check::Off => Err(e),
                    _ => Ok(expr.clone()),
                }
            }
            Expression::QualifiedIdentifier(q) => {
                let qualifier = &q.qualifier.value_lower;
                let named = level.scopes.iter().position(|scope| {
                    (scope.tables.iter()).any(|(name, _)| name.as_ref() == Some(qualifier))
                });
                match named.and_then(beyond) {
                    Some(_) => {
                        let (depth, index) =
                            chain.qualified(qualifier, &q.name.value_lower, q.name.quoted, q)?;
                        match beyond(depth) {
                            Some(depth) => self.outer(expr, depth, index),
                            None => Ok(expr.clone()),
                        }
                    }
                    None => {
                        if level.check != Check::Off {
                            chain.qualified(qualifier, &q.name.value_lower, q.name.quoted, q)?;
                        }
                        Ok(expr.clone())
                    }
                }
            }
            Expression::Parameter(_) => {
                (self.on)(Reach::Param(expr))?;
                Ok(expr.clone())
            }
            Expression::ScalarSubquery(sq) => Ok(Expression::ScalarSubquery(ScalarSubquery {
                token: sq.token.clone(),
                subquery: Box::new(self.nested(&sq.subquery, level, (nested(false), false))?),
            })),
            Expression::Exists(exists) => Ok(Expression::Exists(ExistsExpression {
                token: exists.token.clone(),
                subquery: Box::new(self.nested(&exists.subquery, level, (nested(true), true))?),
            })),
            Expression::AllAny(all_any) => Ok(Expression::AllAny(AllAnyExpression {
                left: Box::new(self.expr(&all_any.left, level)?),
                subquery: Box::new(self.nested(
                    &all_any.subquery,
                    level,
                    (nested(false), false),
                )?),
                ..all_any.clone()
            })),
            Expression::Aliased(aliased) => Ok(Expression::Aliased(AliasedExpression {
                expression: Box::new(self.expr(&aliased.expression, level)?),
                ..aliased.clone()
            })),
            other => rebuild(other, &mut |child| self.expr(child, level)),
        }
    }

    /// What stands for the enclosing name `expr`: a slot spelled as `expr` is,
    /// so every name the statement derives from it is the one written
    fn outer(&mut self, expr: &Expression, depth: usize, index: usize) -> Result<Expression> {
        let stands = (self.on)(Reach::Outer(expr, depth, index))?
            .ok_or_else(|| Error::internal("an enclosing name without its slot"))?;
        Ok(spelled_as(stands, expr.to_string()))
    }

    /// The SELECT item `item`, walked; an enclosing column that is the whole
    /// item stands as a slot under the column's own name, as the item's name
    fn item(&mut self, item: &Expression, level: &Level<'_>) -> Result<Expression> {
        let walked = self.expr(item, level)?;
        Ok(match item {
            Expression::Identifier(_) | Expression::QualifiedIdentifier(_) => {
                spelled_as(walked, item_name(item))
            }
            _ => walked,
        })
    }

    /// The frame of a named window, its offsets walked
    fn frame(&mut self, frame: &WindowFrame, level: &Level<'_>) -> Result<WindowFrame> {
        let mut bound = |bound: &WindowFrameBound| -> Result<WindowFrameBound> {
            Ok(match bound {
                WindowFrameBound::Preceding(offset) => {
                    WindowFrameBound::Preceding(Box::new(self.expr(offset, level)?))
                }
                WindowFrameBound::Following(offset) => {
                    WindowFrameBound::Following(Box::new(self.expr(offset, level)?))
                }
                other => other.clone(),
            })
        };
        Ok(WindowFrame {
            unit: frame.unit,
            start: bound(&frame.start)?,
            end: frame.end.as_ref().map(&mut bound).transpose()?,
        })
    }
}

impl Executor {
    /// `stmt` with each rowid its own FROM's stored tables read, outside its
    /// subqueries, spelled as the column it reads under its entry's name: the
    /// primary key, or the row id slot of a lone table without one; each
    /// SELECT item so changed named as written. None when it spells none
    pub(crate) fn rowids_spelled(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
    ) -> Result<Option<SelectStatement>> {
        let rowids = self.rowid_entries(stmt, stmt.table_expr.as_deref().as_slice(), ctx, &[])?;
        distinct_rowid_order(stmt, &rowids)?;
        let spell = |rowids: &RowidEntries, expr: &Expression| -> Result<Option<Expression>> {
            rowids.unique(expr)?;
            let Some((name, schema)) = rowids.stored(expr) else {
                return Ok(None);
            };
            let column = match schema.rowid_column() {
                Some(key) => schema.columns[key].name.as_str(),
                None if rowids.entries.len() == 1 => ROWID_SLOT,
                None => return Ok(None),
            };
            let mut spelled = qualified_reference(name, column);
            // A key named as a literal is spelled quoted, read as the column
            if let Expression::QualifiedIdentifier(q) = &mut spelled {
                q.name.quoted = matches!(q.name.value_lower.as_str(), "true" | "false");
            }
            Ok(Some(spelled))
        };
        let mut spelled = |expr: &Expression| spell(&rowids, expr);
        // A join condition reads the entries of its own two sides
        let mut on = |sides: [&Expression; 2], condition: &Expression| -> Result<Expression> {
            if !expr_names_rowid(condition) {
                return Ok(condition.clone());
            }
            let rowids = self.rowid_entries(stmt, &sides, ctx, &[])?;
            rowids_respelled(condition, &mut |expr| spell(&rowids, expr))
        };
        // A set operation's ORDER BY key past a star counts the columns the
        // star shows over the statement's own scope, when that is known
        let star =
            |item: &Expression| matches!(item, Expression::Star(_) | Expression::QualifiedStar(_));
        let own = match !stmt.set_operations.is_empty() && stmt.columns.iter().any(star) {
            true => self.statement_walked(stmt, ctx, Vec::new()).ok(),
            false => None,
        };
        let shown = |item: &Expression| {
            let (_, own) = own.as_ref()?;
            match item {
                Expression::Star(_) => Some(star_width(own, own.columns.len())),
                Expression::QualifiedStar(star) => {
                    qualified_star_columns(star, own).ok().map(|at| at.len())
                }
                _ => None,
            }
        };
        let spelled = spelled_statement(stmt, &mut spelled, &mut on, &shown)?;
        Ok((spelled != *stmt).then_some(spelled))
    }

    /// An error when `stmt`, under the CTEs `around`, is a SELECT DISTINCT
    /// whose ORDER BY reads a stored table's rowid that only a star covers
    fn check_distinct_rowid_order(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        around: &[(SmartString, Vec<String>)],
    ) -> Result<()> {
        if !stmt.distinct || stmt.order_by.is_empty() || !names_rowid(stmt) {
            return Ok(());
        }
        let from = stmt.table_expr.as_deref();
        distinct_rowid_order(
            stmt,
            &self.rowid_entries(stmt, from.as_slice(), ctx, around)?,
        )
    }

    /// The entries of `from`, part of `stmt`'s FROM, as a rowid reads them,
    /// a name read as its own CTE, then one of `around`, innermost last,
    /// then as `ctx` reads it
    fn rowid_entries(
        &self,
        stmt: &SelectStatement,
        from: &[&Expression],
        ctx: &ExecutionContext,
        around: &[(SmartString, Vec<String>)],
    ) -> Result<RowidEntries> {
        let names =
            |query: &SelectStatement| self.statement_names_under(query, ctx, around.to_vec());
        let mut leaves = Vec::new();
        for from in from {
            from_leaves(from, &mut leaves);
        }
        let cte = |name: &str| {
            let ctes = stmt.with.iter().flat_map(|with| &with.ctes);
            ctes.into_iter().find(|cte| cte.name.value_lower == name)
        };
        let outer = |name: &str| around.iter().rev().find(|(cte, _)| cte == name);
        // Whether output columns hold a `_rowid_`; None for unknown ones
        let column = |names: &[String]| names.iter().any(|c| c.eq_ignore_ascii_case(ROWID_NAME));
        let holds = |names: Result<Vec<String>>| names.ok().map(|names| column(&names));
        // Each entry's name and its table's schema; None for an entry that
        // reads no stored table's rows, which `others` says may still hold
        // a `_rowid_` a bare one would read, and `holders` counts when known
        let mut entries: SmallVec<[Option<NamedSchema>; 2]> = SmallVec::new();
        let (mut others, mut holders) = (false, 0);
        for leaf in leaves {
            let (entry, held) = match leaf {
                Expression::TableSource(ts) if ts.as_of.is_some() => (None, None),
                Expression::TableSource(ts) => {
                    match (cte(&ts.name.value_lower), outer(&ts.name.value_lower)) {
                        (Some(cte), _) if cte.column_names.is_empty() => {
                            (None, holds(names(&cte.query)))
                        }
                        (Some(_), _) => (None, Some(false)),
                        (None, Some((_, columns))) => (None, Some(column(columns))),
                        (None, None) => match self.named(ctx, &ts.name.value_lower)? {
                            Named::Table => {
                                let schema = self.engine.get_table_schema(&ts.name.value_lower);
                                let name = ts.alias.as_ref().unwrap_or(&ts.name);
                                let entry = schema.ok().map(|s| (name.value_lower.clone(), s));
                                (entry, Some(false))
                            }
                            Named::Cte((columns, _)) => (None, Some(column(columns))),
                            Named::View(view) => (None, holds(view_names(self, &view, ctx, false))),
                        },
                    }
                }
                Expression::SubquerySource(derived) => (None, holds(names(&derived.subquery))),
                Expression::ValuesSource(_) | Expression::FunctionTableSource(_) => {
                    (None, Some(false))
                }
                _ => (None, None),
            };
            others |= held != Some(false);
            holders += usize::from(held == Some(true));
            entries.push(entry);
        }
        Ok(RowidEntries {
            entries,
            others,
            holders,
        })
    }
}

/// A FROM entry's name and its stored table's schema
type NamedSchema = (SmartString, CompactArc<Schema>);

/// A statement's FROM entries, each with its stored table's schema or None
/// when it reads none, and whether such another may hold a `_rowid_`
struct RowidEntries {
    entries: SmallVec<[Option<NamedSchema>; 2]>,
    others: bool,
    /// The entries known to have a `_rowid_` output column
    holders: usize,
}

impl RowidEntries {
    /// An error for a bare rowid two entries may read: two stored tables,
    /// or one and a source with a `_rowid_` column
    fn unique(&self, rowid: &Expression) -> Result<()> {
        let tables = self.entries.iter().flatten().count();
        match rowid {
            Expression::Identifier(id) if tables > 0 && tables + self.holders > 1 => {
                Err(ambiguous_column(&id.value))
            }
            _ => Ok(()),
        }
    }

    /// The stored entry whose identity `rowid` reads: a bare one reads the
    /// one stored table's when no other entry can hold one
    fn stored(&self, rowid: &Expression) -> Option<&NamedSchema> {
        let mut stored = self.entries.iter().flatten();
        match rowid {
            Expression::QualifiedIdentifier(q) => {
                stored.find(|(name, _)| *name == q.qualifier.value_lower)
            }
            Expression::Identifier(_) => match (stored.next(), stored.next()) {
                (Some(entry), None) if !self.others => Some(entry),
                _ => None,
            },
            _ => None,
        }
    }
}

/// Under SELECT DISTINCT, an error for an ORDER BY key the list selects
/// only through a star covering a stored table's rowid, which no star shows
fn distinct_rowid_order(stmt: &SelectStatement, rowids: &RowidEntries) -> Result<()> {
    let shown = |rowid: &Expression| rowids.stored(rowid).is_none();
    match crate::parser::scope::distinct_key_unshown(stmt, &shown) {
        Some(key) => Err(Error::invalid_argument(
            crate::parser::scope::distinct_key_message(key),
        )),
        None => Ok(()),
    }
}

/// Each FROM entry of `from` past its joins
fn from_leaves<'e>(from: &'e Expression, out: &mut Vec<&'e Expression>) {
    match from {
        Expression::JoinSource(join) => {
            from_leaves(&join.left, out);
            from_leaves(&join.right, out);
        }
        other => out.push(other),
    }
}

/// `stmt` with each rowid outside its subqueries replaced as `spelled` says,
/// each join condition as `on` spells it over its two sides, each SELECT
/// item so changed named as written
fn spelled_statement(
    stmt: &SelectStatement,
    spelled: &mut dyn FnMut(&Expression) -> Result<Option<Expression>>,
    on: &mut dyn FnMut([&Expression; 2], &Expression) -> Result<Expression>,
    star_width: &dyn Fn(&Expression) -> Option<usize>,
) -> Result<SelectStatement> {
    let mut spell = |expr: &Expression| rowids_respelled(expr, spelled);
    let mut out = stmt.clone();
    if let Some(from) = out.table_expr.as_deref_mut() {
        spell_join_conditions(from, on)?;
    }
    for item in &mut out.columns {
        let written = item.clone();
        let walked = match &written {
            Expression::Aliased(a) => {
                let mut a = a.clone();
                *a.expression = spell(&a.expression)?;
                Expression::Aliased(a)
            }
            other => spell(other)?,
        };
        *item = named_as_written(walked, &written);
    }
    let sets = match &mut out.group_by.modifier {
        GroupByModifier::GroupingSets(sets) => sets.as_mut_slice(),
        _ => &mut [],
    };
    // A set operation's ORDER BY sorts its output: a key names an output
    // column, or is an item's expression, which reads that item's position
    // in the output, a star counting the columns it shows
    let position = |identity: &ExprKey| -> Option<usize> {
        let mut at = 0;
        for item in &stmt.columns {
            if ExprKey::of(unaliased(item)) == *identity {
                return Some(at + 1);
            }
            at += match item {
                Expression::Star(_) | Expression::QualifiedStar(_) => star_width(item)?,
                _ => 1,
            };
        }
        None
    };
    let order_by = match stmt.set_operations.is_empty() {
        true => out.order_by.as_mut_slice(),
        false => {
            for key in &mut out.order_by {
                // Only a key the spelling changes moves; a position stays one
                let moves = !matches!(
                    key.expression,
                    Expression::Identifier(_) | Expression::QualifiedIdentifier(_)
                ) && expr_names_rowid(&key.expression);
                if let Some(at) = position(&ExprKey::of(&key.expression)).filter(|_| moves) {
                    key.expression = value_to_expression(&Value::Integer(at as i64));
                }
            }
            &mut []
        }
    };
    for expr in out
        .distinct_on
        .iter_mut()
        .chain(out.group_by.columns.iter_mut())
        .chain(sets.iter_mut().flatten())
        .chain(out.where_clause.as_deref_mut())
        .chain(out.having.as_deref_mut())
        .chain(order_by.iter_mut().map(|o| &mut o.expression))
    {
        *expr = spell(expr)?;
    }
    for window in &mut out.window_defs {
        let keys = window.order_by.iter_mut().map(|o| &mut o.expression);
        for expr in window.partition_by.iter_mut().chain(keys) {
            *expr = spell(expr)?;
        }
    }
    Ok(out)
}

/// Each join condition of `from` replaced by `spell`'s answer for it over
/// the join's two sides
fn spell_join_conditions(
    from: &mut Expression,
    spell: &mut dyn FnMut([&Expression; 2], &Expression) -> Result<Expression>,
) -> Result<()> {
    if let Expression::JoinSource(join) = from {
        spell_join_conditions(&mut join.left, spell)?;
        spell_join_conditions(&mut join.right, spell)?;
        if let Some(condition) = join.condition.as_deref() {
            let spelled = spell([&join.left, &join.right], condition)?;
            join.condition = Some(Box::new(spelled));
        }
    }
    Ok(())
}

/// `stands`, when it is a parameter, spelled `name`; a parameter is read by
/// its index, so its spelling only names it
fn spelled_as(stands: Expression, name: String) -> Expression {
    match stands {
        Expression::Parameter(parameter) => Expression::Parameter(Parameter {
            name: SmartString::from_string(name),
            ..parameter
        }),
        other => other,
    }
}

/// The names `stmt`'s rows have over its FROM's scope `own` as a source
/// reads them: a star's columns by their own names, a merged pair once,
/// every other item by `item_name`; as its run names them when `shown`
fn output_names(stmt: &SelectStatement, own: &ScopeTable, shown: bool) -> Result<Vec<String>> {
    let column = |at: usize| match shown {
        true => run_name(own, at),
        false => bare_name(&own.columns[at]).to_string(),
    };
    let mut names = Vec::with_capacity(stmt.columns.len());
    for item in &stmt.columns {
        match item {
            Expression::Star(_) => {
                names.extend(star_columns(own, own.columns.len()).into_iter().map(column))
            }
            Expression::QualifiedStar(star) => {
                names.extend(qualified_star_columns(star, own)?.map(column))
            }
            _ => names.push(item_name(item)),
        }
    }
    Ok(names)
}

/// The name a statement's run gives column `at` of its FROM's scope `own`:
/// a join's column under its table's name, unless a merged pair's or of a
/// table without one
fn run_name(own: &ScopeTable, at: usize) -> String {
    let (table, _) = own.table(at);
    match table.filter(|_| own.tables.len() > 1 && !own.merged.iter().any(|m| m.2 == at)) {
        None => own.columns[at].clone(),
        Some(table) => qualified(table, &own.columns[at]),
    }
}

/// How many values `stmt`'s rows hold over its FROM's scope `own`, a star
/// over a join counting every column of its sides as its run does
fn output_width(stmt: &SelectStatement, own: &ScopeTable) -> Result<usize> {
    let mut width = 0;
    for item in &stmt.columns {
        width += match item {
            // A merged pair shows once
            Expression::Star(_) => star_width(own, own.columns.len()),
            Expression::QualifiedStar(star) => qualified_star_columns(star, own)?.len(),
            _ => 1,
        };
    }
    Ok(width)
}

/// The positions in `own` of the columns `star` stands for
fn qualified_star_columns(
    star: &QualifiedStarExpression,
    own: &ScopeTable,
) -> Result<std::ops::Range<usize>> {
    qualified_star_in(star, &[own])
}

fn qualified_star_in(
    star: &QualifiedStarExpression,
    scopes: &[&ScopeTable],
) -> Result<std::ops::Range<usize>> {
    qualified_star_at(star, scopes).map(|(_, columns)| columns)
}

/// [`qualified_star_in`] with the position in `scopes` of the scope that has
/// the star's table
fn qualified_star_at(
    star: &QualifiedStarExpression,
    scopes: &[&ScopeTable],
) -> Result<(usize, std::ops::Range<usize>)> {
    let qualifier = star.qualifier.to_lowercase();
    scopes
        .iter()
        .enumerate()
        .find_map(|(at, scope)| {
            let (_, start) = scope
                .tables
                .iter()
                .find(|(name, _)| name.as_deref() == Some(qualifier.as_str()))?;
            Some((at, scope.shown(scope.table(*start).1)))
        })
        .ok_or_else(|| Error::invalid_argument(unknown_qualifier(&star.qualifier)))
}

/// The EXISTS block `stmt` over its FROM's scope `own` with each star of a
/// table of the scopes `enclosing` as that many NULLs: its values are the
/// same on every row of one run, so no answer tells them apart. None when
/// it has no such star, or a set operation compares its rows with another's
fn outer_stars_as_nulls(
    stmt: &SelectStatement,
    own: &ScopeTable,
    enclosing: &[&ScopeTable],
) -> Result<Option<SelectStatement>> {
    fn outer<'s>(item: &'s Expression, own: &ScopeTable) -> Option<&'s QualifiedStarExpression> {
        match item {
            Expression::QualifiedStar(star) if qualified_star_columns(star, own).is_err() => {
                Some(star)
            }
            _ => None,
        }
    }
    let outer = |item| outer(item, own);
    if !stmt.set_operations.is_empty() || !stmt.columns.iter().any(|item| outer(item).is_some()) {
        return Ok(None);
    }
    let mut columns = Vec::with_capacity(stmt.columns.len());
    for item in &stmt.columns {
        match outer(item) {
            Some(star) => {
                let width = qualified_star_in(star, enclosing)?.len();
                columns.extend((0..width).map(|_| {
                    Expression::NullLiteral(NullLiteral {
                        token: star.token.clone(),
                    })
                }));
            }
            None => columns.push(item.clone()),
        }
    }
    Ok(Some(SelectStatement {
        columns,
        ..stmt.clone()
    }))
}

/// The names of `view`'s columns, recorded when it was created; a view
/// recorded without them runs once here when it `runs`, which records them,
/// else takes the names its query gives without running it
fn view_names(
    executor: &Executor,
    view: &ViewDefinition,
    ctx: &ExecutionContext,
    runs: bool,
) -> Result<Vec<String>> {
    if let Some(columns) = view.columns() {
        return Ok(columns.to_vec());
    }
    if !runs {
        Executor::check_view_depth(ctx)?;
        let plan = executor.parse_view_statement(&view.query)?;
        let Statement::Select(select) = plan.statement.as_ref() else {
            return Err(Error::internal("a view's query is not a SELECT"));
        };
        return executor.statement_names(select, &ctx.with_incremented_view_depth());
    }
    let mut result = executor.execute_view_body(view, ctx)?;
    let columns = result.columns().to_vec();
    result.close()?;
    Ok(columns)
}

/// A reference resolved to a scope of the chain and a column of its table
type Resolved = Option<(usize, usize)>;

/// A block's scope chain, nearest first
struct Chain<'a> {
    scopes: &'a [&'a ScopeTable],
}

/// An identifier spelled `value`, matched as `lower`
fn ident(value: &str, lower: &str) -> Identifier {
    Identifier {
        value: SmartString::from(value),
        value_lower: SmartString::from(lower),
        position: Position::default(),
        quoted: false,
    }
}

impl Chain<'_> {
    /// `id` by the name rules: the nearest scope with that column, or None
    /// for a name the compiler reads as a literal
    fn bare(&self, id: &Identifier) -> Result<Resolved> {
        if !id.quoted && matches!(id.value_lower.as_str(), "true" | "false") {
            return Ok(None);
        }
        // A name is a column's whole name, dots and all, before a qualifier's;
        // a rowid is each entry's, a derived table's column of that name too
        let rowid = !id.quoted && is_rowid_name(&id.value_lower);
        for (depth, scope) in self.scopes.iter().enumerate() {
            if rowid {
                // The `_rowid_` columns a chain of USING or NATURAL joins merges
                // are one column, the one at its end; merged keys of two tables
                // stay two identities
                let end = |at: &Option<usize>| match at {
                    Some(at) if is_rowid_name(&scope.lower[*at]) => Some(scope.merged_at(*at)),
                    _ => None,
                };
                let merged = |i: usize, at: &Option<usize>| {
                    end(at).is_some() && scope.rowids[..i].iter().any(|(_, b)| end(b) == end(at))
                };
                let mut rowids = (scope.rowids.iter().enumerate())
                    .filter(|&(i, (_, at))| !merged(i, at))
                    .map(|(_, rowid)| rowid);
                match (rowids.next(), rowids.next()) {
                    (None, _) => continue,
                    // A merged pair of `_rowid_` columns reads as its merge does
                    (Some((_, Some(index))), None) => {
                        let index = match is_rowid_name(&scope.lower[*index]) {
                            true => scope.merged_at(*index),
                            false => *index,
                        };
                        return Ok(Some((depth, index)));
                    }
                    (Some((_, None)), None) => {
                        return Err(Error::ColumnNotFound(id.value.to_string()))
                    }
                    _ => return Err(ambiguous_column(&id.value)),
                }
            }
            let bare = &scope.lower[..scope.bare];
            if let Some(index) = bare.iter().position(|c| *c == id.value_lower) {
                // The columns of one merge are one column, the one it reads
                let read = scope.merged_at(index);
                let rest = (index + 1..scope.bare).filter(|&at| scope.merged_at(at) != read);
                scope.unique(rest, &id.value_lower, &id.value)?;
                return Ok(Some((depth, read)));
            }
        }
        if let Some((qualifier, name)) = split_qualified(&id.value_lower) {
            return self
                .qualified(qualifier, name, id.quoted, &id.value)
                .map(Some);
        }
        Err(Error::ColumnNotFound(id.value.to_string()))
    }

    /// `qualifier.column` in the table of the nearest scope the qualifier names
    fn qualified(
        &self,
        qualifier: &str,
        column: &str,
        quoted: bool,
        spelled: &dyn std::fmt::Display,
    ) -> Result<(usize, usize)> {
        let (depth, start) = self
            .scopes
            .iter()
            .enumerate()
            .find_map(|(depth, scope)| {
                scope
                    .tables
                    .iter()
                    .find(|(name, _)| name.as_deref() == Some(qualifier))
                    .map(|(_, start)| (depth, *start))
            })
            .ok_or_else(|| Error::invalid_argument(unknown_qualifier(qualifier)))?;
        let scope = self.scopes[depth];
        let (_, mut range) = scope.table(start);
        let Some(index) = range.find(|i| scope.lower[*i] == column) else {
            let rowid = (!quoted && is_rowid_name(column))
                .then(|| scope.rowids.iter().find(|(at, _)| *at == start))
                .flatten();
            return match rowid {
                Some((_, Some(index))) => Ok((depth, *index)),
                _ => Err(Error::ColumnNotFound(spelled.to_string())),
            };
        };
        scope.unique(range, column, spelled)?;
        Ok((depth, index))
    }

    fn resolve(&self, expr: &Expression) -> Result<Resolved> {
        match expr {
            Expression::Identifier(id) => self.bare(id),
            Expression::QualifiedIdentifier(q) => self
                .qualified(
                    &q.qualifier.value_lower,
                    &q.name.value_lower,
                    q.name.quoted,
                    q,
                )
                .map(Some),
            _ => Ok(None),
        }
    }

    /// The column `index` of the scope at `depth`, bound for the programs
    /// that read that scope's row
    fn column(&self, depth: usize, index: usize) -> Expression {
        let name = self.scopes[depth].lower[index].as_str();
        Expression::Column(ColumnRef {
            index: index as u32,
            name: ident(name, name),
        })
    }

    /// The type of the column `expr` is, in whichever scope it binds to
    fn column_type(&self, expr: &Expression) -> Result<Option<DataType>> {
        Ok(self
            .resolve(expr)?
            .map(|(depth, index)| self.scopes[depth].types[index])
            .filter(|t| *t != DataType::Null))
    }

    /// What `expr` reads; a scalar subquery counts as reading this row
    fn reads(&self, expr: &Expression) -> Result<Reads> {
        match expr {
            Expression::Identifier(_) | Expression::QualifiedIdentifier(_) => {
                Ok(self.resolve(expr)?.map_or(0, |(depth, _)| 1 << depth))
            }
            Expression::ScalarSubquery(_) | Expression::Exists(_) => Ok(1),
            Expression::AllAny(all_any) => Ok(1 | self.reads(&all_any.left)?),
            other => {
                let mut reads = 0;
                for_each_child(other, &mut |child| {
                    reads |= self.reads(child)?;
                    Ok(())
                })?;
                Ok(reads)
            }
        }
    }

    /// `expr`, read wholly from the scope at `depth`, with each reference
    /// spelled as that scope's own column
    fn in_scope(&self, expr: &Expression) -> Result<Expression> {
        match self.resolve(expr)? {
            Some((depth, index)) => Ok(self.column(depth, index)),
            None => rebuild(expr, &mut |child| self.in_scope(child)),
        }
    }
}

/// Each column of the projected row `expr` reads past the statement's first
/// `from` columns, by its position on that row
fn projected_columns(expr: &Expression, from: usize, out: &mut SmallVec<[usize; 2]>) {
    if let Expression::Column(column) = expr
        && let Some(at) = (column.index as usize).checked_sub(from)
        && !out.contains(&at)
    {
        out.push(at);
    }
    let _ = for_each_child(expr, &mut |child| {
        projected_columns(child, from, out);
        Ok(())
    });
}

/// Each direct operand of an expression, by the one children rule
pub(super) fn for_each_child<'e>(
    expr: &'e Expression,
    f: &mut impl FnMut(&'e Expression) -> Result<()>,
) -> Result<()> {
    expr.try_for_each_child(f)
}

/// `expr` with each direct operand replaced by what `f` makes of it, by the
/// one children rule
pub(super) fn rebuild(
    expr: &Expression,
    f: &mut impl FnMut(&Expression) -> Result<Expression>,
) -> Result<Expression> {
    expr.try_map_children(f)
}

/// `expr` with each parameter replaced by the literal its value in
/// `params` is written as; None when a parameter has no value there
pub(crate) fn parameters_as_literals(expr: &Expression, params: &[Value]) -> Option<Expression> {
    fn bind(expr: &Expression, params: &[Value]) -> Result<Expression> {
        match expr {
            Expression::Parameter(param) => parameter_slot(param)
                .ok()
                .and_then(|slot| params.get(slot as usize))
                .map(value_to_expression)
                .ok_or_else(|| Error::internal("a parameter without a value")),
            _ => rebuild(expr, &mut |child| bind(child, params)),
        }
    }
    bind(expr, params).ok()
}

/// `expr`, bound over a side alone, with each of its columns read from
/// the joined row, where the side's first is at `offset`
fn in_joined(expr: &Expression, offset: usize) -> Result<Expression> {
    match expr {
        Expression::Column(c) => Ok(Expression::Column(ColumnRef {
            index: (offset + c.index as usize) as u32,
            name: c.name.clone(),
        })),
        _ => rebuild(expr, &mut |child| in_joined(child, offset)),
    }
}

/// `expr` with each name of the chain's own scope bound to its column; a
/// name `keep` takes, or one the compiler reads as a literal, stays
fn bind_own(
    chain: &Chain<'_>,
    expr: &Expression,
    keep: &dyn Fn(&Identifier) -> bool,
) -> Result<Expression> {
    match expr {
        Expression::Identifier(id) if keep(id) => Ok(expr.clone()),
        Expression::Identifier(_) | Expression::QualifiedIdentifier(_) => {
            match chain.resolve(expr)? {
                Some((0, index)) => Ok(chain.column(0, index)),
                Some(_) => Err(Error::internal("an enclosing column read by a statement")),
                None => Ok(expr.clone()),
            }
        }
        _ => rebuild(expr, &mut |child| bind_own(chain, child, keep)),
    }
}

/// `expr` with each column bound over `scope` named again, quoted as its
/// column is, for a statement the general path runs
fn spelled_columns(expr: &Expression, scope: &ScopeTable) -> Result<Expression> {
    match expr {
        Expression::Column(c) => {
            let name = scope.columns[c.index as usize].as_str();
            let mut id = ident(name, &scope.lower[c.index as usize]);
            id.quoted = true;
            Ok(Expression::Identifier(id))
        }
        _ => rebuild(expr, &mut |child| spelled_columns(child, scope)),
    }
}

/// The column of its scope's row a name the builder bound reads
fn bound_column(expr: &Expression) -> Option<usize> {
    match expr {
        Expression::Column(c) => Some(c.index as usize),
        _ => None,
    }
}

/// The values `conjunct` names the row ids at `slot` by: an equality with one
/// value, or an IN list of values
fn slot_keys(conjunct: &Expression, slot: usize) -> Option<Vec<PreparedValue>> {
    let value = |expr: &Expression| match expr {
        Expression::Parameter(p) if p.index > 0 => Some(PreparedValue::Slot(p.index - 1)),
        other => extract_literal_value(other).map(PreparedValue::Const),
    };
    match conjunct {
        Expression::Infix(infix) if infix.op_type == InfixOperator::Equal => {
            match (bound_column(&infix.left), bound_column(&infix.right)) {
                (Some(at), _) if at == slot => Some(vec![value(&infix.right)?]),
                (_, Some(at)) if at == slot => Some(vec![value(&infix.left)?]),
                _ => None,
            }
        }
        Expression::In(in_expr) if !in_expr.not && bound_column(&in_expr.left) == Some(slot) => {
            let members = match in_expr.right.as_ref() {
                Expression::List(list) => &list.elements,
                Expression::ExpressionList(list) => &list.expressions,
                _ => return None,
            };
            members.iter().map(value).collect()
        }
        _ => None,
    }
}

/// Each bare name in `key` of an alias in `positions`, by node address, to
/// that alias's position on the projected row
fn bind_aliases(key: &Expression, positions: &KeyMap<&str, u16>, out: &mut KeyMap<usize, u16>) {
    match key {
        Expression::Identifier(id) => {
            if let Some(&i) = positions.get(id.value_lower.as_str()) {
                out.insert(id as *const Identifier as usize, i);
            }
        }
        other => {
            let _ = for_each_child(other, &mut |child| {
                bind_aliases(child, positions, out);
                Ok(())
            });
        }
    }
}

/// Whether the scan's filter takes `conjunct` whole after the conjuncts
/// before it, `taken` when it took them all; None when a run's values
/// decide that
fn filter_takes(conjunct: &Expression, schema: &Schema, taken: bool) -> Option<bool> {
    if super::utils::expression_has_parameters(conjunct)
        || expression_volatility(conjunct, global_registry()) != Volatility::Fixed
    {
        return None;
    }
    Some(match pushdown::try_pushdown(conjunct, schema, None) {
        (Some(filter), false) => pushdown::runs_ahead(&*filter, taken),
        _ => false,
    })
}

/// Whether every column `expr` reads is one the scan compares
fn scans_whole(expr: &Expression, schema: &Schema) -> bool {
    match expr {
        Expression::Column(c) => schema
            .columns
            .get(c.index as usize)
            .is_none_or(|column| scan_compares(column.data_type)),
        other => {
            let mut whole = true;
            let _ = for_each_child(other, &mut |child| {
                whole &= scans_whole(child, schema);
                Ok(())
            });
            whole
        }
    }
}

/// Whether `expr` reads a column of the row its program runs over; a
/// subquery's value is a value, whatever its own block reads
fn reads_row_column(expr: &Expression) -> bool {
    match expr {
        Expression::Identifier(_) | Expression::QualifiedIdentifier(_) | Expression::Column(_) => {
            true
        }
        other => {
            let mut reads = false;
            let _ = for_each_child(other, &mut |child| {
                reads |= reads_row_column(child);
                Ok(())
            });
            reads
        }
    }
}

/// Every value a WHERE program compares with a column of `schema`, by node
/// address, to the column's type: the program reads it as the scan reads a
/// pushed comparison's value, so both give one answer
fn compare_as_scan(expr: &Expression, schema: &Schema, out: &mut KeyMap<usize, DataType>) {
    let column_type = |e: &Expression| {
        bound_column(e)
            .and_then(|i| schema.columns.get(i))
            .map(|column| column.data_type)
            .filter(|t| *t != DataType::Null)
    };
    let mut read_as = |value: &Expression, t: DataType| {
        // A literal of the column's own type, or NULL, already reads as the scan's
        let as_is = extract_literal_value(value).is_some_and(|v| v.is_null() || v.data_type() == t);
        if !as_is && !reads_row_column(value) {
            out.insert(value as *const Expression as usize, t);
        }
    };
    match expr {
        Expression::Infix(infix)
            if is_comparison(infix.op_type)
                || matches!(
                    infix.op_type,
                    InfixOperator::IsDistinctFrom | InfixOperator::IsNotDistinctFrom
                ) =>
        {
            match (column_type(&infix.left), column_type(&infix.right)) {
                (Some(t), None) => read_as(&infix.right, t),
                (None, Some(t)) => read_as(&infix.left, t),
                _ => {}
            }
        }
        Expression::Between(between) => {
            if let Some(t) = column_type(&between.expr) {
                read_as(&between.lower, t);
                read_as(&between.upper, t);
            }
        }
        Expression::In(in_expr) => {
            if let Some(t) = column_type(&in_expr.left) {
                let elements = match &*in_expr.right {
                    Expression::List(list) => &list.elements[..],
                    Expression::ExpressionList(list) => &list.expressions[..],
                    _ => &[],
                };
                for element in elements {
                    read_as(element, t);
                }
            }
        }
        _ => {}
    }
    let _ = for_each_child(expr, &mut |child| {
        compare_as_scan(child, schema, out);
        Ok(())
    });
}

/// Bind a cache hit's remaining WHERE to the same columns and comparison
/// types as a prepared scan of the table.
pub(super) fn narrowing_filter(expr: &Expression, schema: &Schema, alias: &str) -> Result<Program> {
    let scope = ScopeTable::of(SmartString::from(alias), schema);
    let chain = Chain { scopes: &[&scope] };
    let bound = bind_own(&chain, expr, &|_| false)?;
    let mut read_as = KeyMap::default();
    compare_as_scan(&bound, schema, &mut read_as);
    let compile = CompileContext::bound(global_registry()).with_read_as(&read_as);
    ExprCompiler::new(&compile)
        .compile(&bound)
        .map_err(compile_error)
}

/// Whether a call anywhere in `expr` draws a new value each time it runs
fn volatile(expr: &Expression, registry: &FunctionRegistry) -> bool {
    expression_volatility(expr, registry) == Volatility::PerCall
}

fn is_leaf(expr: &Expression) -> bool {
    matches!(
        expr,
        Expression::Identifier(_)
            | Expression::QualifiedIdentifier(_)
            | Expression::Column(_)
            | Expression::IntegerLiteral(_)
            | Expression::FloatLiteral(_)
            | Expression::StringLiteral(_)
            | Expression::BooleanLiteral(_)
            | Expression::NullLiteral(_)
            | Expression::Parameter(_)
    )
}

fn is_comparison(op: InfixOperator) -> bool {
    matches!(
        op,
        InfixOperator::Equal
            | InfixOperator::NotEqual
            | InfixOperator::LessThan
            | InfixOperator::LessEqual
            | InfixOperator::GreaterThan
            | InfixOperator::GreaterEqual
    )
}

/// The top-level AND chain of a WHERE, in order
fn conjuncts<'e>(expr: &'e Expression, out: &mut Vec<&'e Expression>) {
    match expr {
        Expression::Infix(infix) if infix.op_type == InfixOperator::And => {
            conjuncts(&infix.left, out);
            conjuncts(&infix.right, out);
        }
        other => out.push(other),
    }
}

/// `parts` joined by AND, or None when there are none
fn conjunction(parts: Vec<Expression>) -> Option<Expression> {
    combine_predicates_with_and(parts)
}

/// The condition every row passes
fn true_literal() -> Expression {
    Expression::BooleanLiteral(BooleanLiteral {
        token: Token::new(TokenType::Keyword, "TRUE", Position::default()),
        value: true,
    })
}

fn slot_parameter(slot: usize) -> Expression {
    let name = format!("${}", slot + 1);
    Expression::Parameter(Parameter {
        token: Token::new(TokenType::Parameter, &name, Position::default()),
        name: SmartString::from_string(name),
        index: slot + 1,
    })
}

/// The run slot of the value `expr`, shown as the value is written
fn written_slot(slot: usize, expr: &Expression) -> Expression {
    let name = expr.to_string();
    Expression::Parameter(Parameter {
        token: Token::new(TokenType::Parameter, &name, Position::default()),
        name: SmartString::from_string(name),
        index: slot + 1,
    })
}

/// The EXISTS block `stmt`, run as a statement, asked only whether it has
/// a row: one value per row it returns in place of its SELECT items, each
/// alias or position that read an item reading its expression, no ORDER
/// BY; with an item that draws, a value a key reads on every row stays
/// listed. What it drops is still bound, as the general path does.
///
/// The run binds its clauses once more, over this list, and must bind each
/// name as `stmt` does: WHERE, GROUP BY, HAVING and DISTINCT ON hold what
/// their names were bound to, a bound integer as no position, and an item
/// that stays is listed under a name no query can write, unless a key's
/// subquery reads its alias, which then no column of the FROM has. A grouped
/// block with such a key keeps its clauses and its list as written: it runs
/// as the statement does, whose keys read what the row shows
fn existence(
    executor: &Executor,
    stmt: SelectStatement,
    from_names: &[String],
    (nested_aliases, named): (&[SmartString], &[SmartString]),
    selects: &mut dyn FnMut(&SelectStatement) -> Result<usize>,
) -> Result<SelectStatement> {
    // A name a key's EXISTS list binds, which never computes it, binds to a NULL
    let unlisted = |columns: &[Expression]| {
        let aliased = Executor::build_alias_map_excluding(&stmt.columns, Some(from_names));
        (named.iter())
            .filter(|name| aliased.contains_key(name.as_str()) && !nested_aliases.contains(name))
            .filter(|name| {
                !(columns.iter()).any(
                    |item| matches!(item, Expression::Aliased(a) if a.alias.value_lower == **name),
                )
            })
            .map(|name| {
                let token = Token::new(TokenType::Identifier, name, Position::default());
                Expression::Aliased(AliasedExpression {
                    token: token.clone(),
                    expression: Box::new(Expression::NullLiteral(NullLiteral {
                        token: Token::new(TokenType::Keyword, "NULL", Position::default()),
                    })),
                    alias: Identifier::new(token, name.as_str()),
                })
            })
            .collect::<Vec<_>>()
    };
    let grouped = !stmt.group_by.columns.is_empty()
        || stmt.having.is_some()
        || stmt.columns.iter().any(expression_contains_aggregate);
    if grouped {
        check_grouped_reads(executor, &stmt, from_names)?;
    }
    let where_clause = stmt
        .where_clause
        .as_deref()
        .map(|w| Box::new(with_aliases(w, &stmt.columns, from_names).into_owned()));
    let group_by = GroupByClause {
        columns: (group_by_expressions(executor, &stmt, from_names)?.into_iter())
            .map(no_position)
            .collect(),
        modifier: stmt.group_by.modifier.clone(),
    };
    let having = stmt
        .having
        .as_deref()
        .map(|h| grouped_having(executor, &stmt, h).map(Box::new))
        .transpose()?;
    let distinct_on = stmt
        .distinct_on
        .iter()
        .map(|key| {
            let bound = bound_key(key, &stmt, from_names);
            match &*bound {
                Expression::IntegerLiteral(_) if std::ptr::eq(&*bound, key) => Err(
                    Error::invalid_argument(format!("DISTINCT ON key {key} names no column")),
                ),
                _ => Ok(no_position(bound.into_owned())),
            }
        })
        .collect::<Result<Vec<_>>>()?;
    if grouped && !(nested_aliases.is_empty() && named.is_empty()) {
        return Ok(SelectStatement {
            order_by: Vec::new(),
            ..stmt
        });
    }
    // A key over an item that draws reads the value its row drew once: the
    // list keeps the items the keys read, the others read a value of the row
    let read = distinct_items(&stmt, from_names, nested_aliases);
    let keeps_items = read
        .iter()
        .any(|&at| expression_draws_per_call(unaliased(&stmt.columns[at]), global_registry()));
    let token = |kind, text: &str| Token::new(kind, text, Position::default());
    let unread = || match grouped {
        true => Expression::FunctionCall(Box::new(FunctionCall {
            token: token(TokenType::Identifier, "COUNT"),
            function: SmartString::from("COUNT"),
            arguments: vec![Expression::Star(StarExpression {
                token: token(TokenType::Operator, "*"),
            })],
            is_distinct: false,
            order_by: Vec::new(),
            filter: None,
        })),
        false => Expression::IntegerLiteral(IntegerLiteral {
            token: token(TokenType::Integer, "1"),
            value: 1,
        }),
    };
    if keeps_items {
        // A value a key reads on every row is listed once; a drawing `(a, b)` so read, by its values
        let aliased = Executor::build_alias_map_excluding(&stmt.columns, Some(from_names));
        let bound: SmallVec<[_; 2]> = (stmt.distinct_on.iter())
            .map(|key| bound_key(key, &stmt, from_names))
            .collect();
        let listed = |bound: &Expression| {
            (stmt.columns.iter()).any(|item| std::ptr::eq(unaliased(item), bound))
        };
        // A key bound to an item reads only that one
        let always = |item: &Expression| {
            let named = |name: &str| aliased.get(name).is_some_and(|i| std::ptr::eq(*i, item));
            (stmt.distinct_on.iter().zip(&bound)).any(|(key, bound)| match listed(bound) {
                true => std::ptr::eq(&**bound, item),
                false => reads_always(key, &named),
            })
        };
        let group_keys: SmallVec<[ExprKey; 2]> = group_by.columns.iter().map(ExprKey::of).collect();
        // Its place and what a key reads in its stead
        let mut written: SmallVec<[(usize, Expression); 2]> = SmallVec::new();
        let mut parts = Vec::new();
        for &at in &read {
            let item = unaliased(&stmt.columns[at]);
            let values = match item {
                Expression::ScalarSubquery(block) => selects(&block.subquery)?,
                other => width(other),
            };
            let kept = always(item);
            let nested = (nested_aliases.iter())
                .any(|name| (aliased.get(name.as_str())).is_some_and(|i| std::ptr::eq(*i, item)));
            if values <= 1 && kept && nested {
                continue;
            }
            let mut hide = |value: &Expression| {
                let name = format!("\u{0}{at}.{}", parts.len());
                let alias = Identifier::new(token(TokenType::Identifier, &name), &*name);
                parts.push(Expression::Aliased(AliasedExpression {
                    token: token(TokenType::Identifier, &name),
                    expression: Box::new(value.clone()),
                    alias: alias.clone(),
                }));
                Expression::Identifier(alias)
            };
            let read_as = match row_values(item) {
                Some(values) if kept && expression_draws_per_call(item, global_registry()) => {
                    let names = values.iter().map(|value| hide(unaliased(value)));
                    Expression::ExpressionList(Box::new(ExpressionList {
                        token: token(TokenType::Punctuator, "("),
                        expressions: names.collect(),
                    }))
                }
                _ if kept && values <= 1 => hide(item),
                _ if kept => item.clone(),
                // A key that skips the item skips its errors, not its draws
                _ => with_draws_hidden(item, &group_keys, &mut hide),
            };
            written.push((at, read_as));
        }
        let written_of = |expr: &Expression| {
            (written.iter()).find(|(at, _)| std::ptr::eq(unaliased(&stmt.columns[*at]), expr))
        };
        // A bare name reads the first item so named, one in an expression the last
        let mut aliases: KeyMap<String, &Expression> = KeyMap::default();
        for (name, item) in &aliased {
            if let Some((_, read_as)) = written_of(item) {
                aliases.insert(name.clone(), read_as);
            }
        }
        let distinct_on = (stmt.distinct_on.iter().zip(&bound))
            .map(|(key, bound)| match written_of(bound) {
                Some((_, read_as)) => read_as.clone(),
                None if listed(bound) || aliases.is_empty() => key.clone(),
                None => Executor::substitute_aliases(key, &aliases),
            })
            .collect();
        let mut columns: Vec<Expression> = stmt
            .columns
            .iter()
            .enumerate()
            .map(
                |(at, item)| match read.contains(&at) && !written.iter().any(|w| w.0 == at) {
                    true => item.clone(),
                    false => unread(),
                },
            )
            .chain(parts)
            .collect();
        // Removing the last alias must not expose an earlier one to a subquery
        for name in nested_aliases {
            if let Some(last) = aliased.get(name.as_str())
                && written_of(last).is_some()
                && columns.iter().any(
                    |kept| matches!(kept, Expression::Aliased(a) if a.alias.value_lower == *name),
                )
            {
                return Err(Error::ColumnNotFound(name.to_string()));
            }
        }
        columns.extend(unlisted(&columns));
        drop(bound);
        return Ok(SelectStatement {
            columns,
            where_clause,
            group_by,
            having,
            distinct_on,
            order_by: Vec::new(),
            ..stmt
        });
    }
    let mut columns = vec![unread()];
    columns.extend(unlisted(&columns));
    Ok(SelectStatement {
        columns,
        where_clause,
        group_by,
        having,
        distinct_on,
        order_by: Vec::new(),
        ..stmt
    })
}

/// `bound`, what a GROUP BY or DISTINCT ON key was bound to, to bind again:
/// an integer puts every row in one group as any constant does, but would
/// read as a position
fn no_position(bound: Expression) -> Expression {
    match bound {
        Expression::IntegerLiteral(literal) => Expression::BooleanLiteral(BooleanLiteral {
            token: literal.token,
            value: true,
        }),
        other => other,
    }
}

/// `sq`'s GROUP BY items as the general path binds a SELECT alias or a
/// position, over the columns `columns` of its FROM
fn group_by_expressions(
    executor: &Executor,
    sq: &SelectStatement,
    columns: &[String],
) -> Result<Vec<Expression>> {
    let bound = executor.parse_group_by(sq, columns)?;
    let mut items = Vec::with_capacity(bound.len());
    for (item, written) in bound.iter().zip(&sq.group_by.columns) {
        let expr = match (item, written) {
            (GroupByItem::Expression { expr, .. }, _) => expr,
            (GroupByItem::Column(_), Expression::IntegerLiteral(position)) => {
                let at = usize::try_from(position.value - 1).ok();
                at.and_then(|at| sq.columns.get(at))
                    .map(unaliased)
                    .ok_or_else(|| Error::internal("a GROUP BY position not bound"))?
            }
            (GroupByItem::Column(_), written) => written,
        };
        items.push(expr.clone());
    }
    Ok(items)
}

/// What a block answers as written, the signature of its form, and
/// whether a keyed set may answer it
fn block_identity(sq: &SelectStatement, form: Form<'_>) -> (Expression, String, bool) {
    let as_value = |block: &SelectStatement| {
        Expression::ScalarSubquery(ScalarSubquery {
            token: block.token.clone(),
            subquery: Box::new(block.clone()),
        })
    };
    match form {
        Form::Scalar => (as_value(sq), "value".to_string(), false),
        Form::Exists(exists) => (Expression::Exists(exists.clone()), String::new(), true),
        Form::Members {
            block,
            read_as,
            test,
            ..
        } => (
            as_value(block),
            format!("{read_as:?}{test:?}"),
            test == MemberTest::In,
        ),
    }
}

/// What the block answers and how its members are read, then the names,
/// columns and types of the scopes `outer`: part of what is kept
fn scope_signature(signature: String, outer: &[&ScopeTable]) -> Arc<str> {
    use std::fmt::Write as _;
    let mut scopes = signature;
    for scope in outer {
        for (name, _) in &scope.tables {
            match name {
                Some(name) => scopes.push_str(name),
                None => scopes.push('\u{3}'),
            }
            scopes.push('\u{2}');
        }
        for (column, data_type) in scope.lower.iter().zip(&scope.types) {
            // Writing to a String cannot fail
            let _ = write!(scopes, "\u{0}{column}:{data_type:?}");
        }
        scopes.push('\u{1}');
    }
    Arc::from(scopes)
}

fn compile_error(error: CompileError) -> Error {
    Error::internal(format!("Compile error: {}", error))
}

/// The error of a LIMIT or OFFSET of `stmt` that names a column outside its
/// subqueries: a count reads no column, and a double-quoted bare name in one
/// reads as text
fn count_reads_column(stmt: &SelectStatement) -> Result<()> {
    let mut named = None;
    for count in stmt.limit.iter().chain(&stmt.offset) {
        visit_column_refs(count, &mut |column| {
            if named.is_none() && !matches!(column, Expression::Identifier(id) if id.quoted) {
                named = Some(column.to_string());
            }
        });
    }
    named.map_or(Ok(()), |column| {
        Err(compile_error(CompileError::ColumnNotFound(column)))
    })
}

/// That each ORDER BY position of the block `sq`, whose FROM gives `columns`
/// columns, names a column its list shows: a star shows them all, as a
/// block's FROM is one source
fn check_block_positions(sq: &SelectStatement, columns: usize) -> Result<()> {
    let width = sq
        .columns
        .iter()
        .map(|item| match item {
            Expression::Star(_) | Expression::QualifiedStar(_) => columns,
            _ => 1,
        })
        .sum();
    check_block_position_width(sq, width)
}

fn check_block_position_width(sq: &SelectStatement, width: usize) -> Result<()> {
    match crate::parser::scope::order_position_outside(sq, Some(width)) {
        Some(position) => Err(Error::invalid_argument(
            crate::parser::scope::order_position_message(position.value),
        )),
        None => Ok(()),
    }
}

/// `key`, an ORDER BY or DISTINCT ON key of `stmt`, as the statement binds
/// it: a position or a bare SELECT alias reads its item, any other key binds
/// as a WHERE does over `columns`; a position past the items or beside a
/// star stays as written
fn bound_key<'e>(
    key: &'e Expression,
    stmt: &'e SelectStatement,
    columns: &[String],
) -> std::borrow::Cow<'e, Expression> {
    match key_item(key, stmt) {
        Some(item) => std::borrow::Cow::Borrowed(item),
        None => with_aliases(key, &stmt.columns, columns),
    }
}

/// The item of `stmt` its key `key` names whole, by position or bare alias
fn key_item<'e>(key: &Expression, stmt: &'e SelectStatement) -> Option<&'e Expression> {
    let star = |c: &Expression| matches!(c, Expression::Star(_) | Expression::QualifiedStar(_));
    let item = match key {
        Expression::IntegerLiteral(position) if !stmt.columns.iter().any(star) => position
            .value
            .checked_sub(1)
            .and_then(|at| usize::try_from(at).ok())
            .and_then(|at| stmt.columns.get(at)),
        Expression::Identifier(name) if order_by_names_an_alias(key, stmt) => {
            stmt.columns.iter().find(|item| {
                matches!(item, Expression::Aliased(a) if a.alias.value_lower == name.value_lower)
            })
        }
        _ => None,
    };
    item.map(unaliased)
}

/// The positions of the items of `stmt` its DISTINCT ON keys read, as
/// [`bound_key`] binds them over `columns`
fn distinct_items(
    stmt: &SelectStatement,
    columns: &[String],
    nested_aliases: &[SmartString],
) -> SmallVec<[usize; 2]> {
    let alias_map = Executor::build_alias_map_excluding(&stmt.columns, Some(columns));
    let at = |expr: &Expression| {
        let at = stmt
            .columns
            .iter()
            .position(|item| std::ptr::eq(expr, unaliased(item)));
        at.into_iter()
    };
    let mut read = SmallVec::<[usize; 2]>::new();
    for name in nested_aliases {
        if let Some(item) = alias_map.get(name.as_str()) {
            read.extend(at(item));
        }
    }
    for key in &stmt.distinct_on {
        let bound = bound_key(key, stmt, columns);
        let mut items: SmallVec<[usize; 2]> = at(&bound).collect();
        // Any other key reads the item its alias names last, as `with_aliases`
        // binds it
        if items.is_empty() {
            for (alias, item) in &alias_map {
                if names_any(key, &|name| name == alias) {
                    items.extend(at(item));
                }
            }
        }
        for item in items {
            if !read.contains(&item) {
                read.push(item);
            }
        }
    }
    read
}

/// A block's WHERE with its SELECT aliases read as their expressions, as
/// the general path reads them: not inside subqueries, and not where a
/// column of the block's table has the alias's name
fn with_aliases<'e>(
    where_clause: &'e Expression,
    select: &[Expression],
    columns: &[String],
) -> std::borrow::Cow<'e, Expression> {
    let alias_map = Executor::build_alias_map_excluding(select, Some(columns));
    if alias_map.is_empty() || !names_any(where_clause, &|name| alias_map.contains_key(name)) {
        return std::borrow::Cow::Borrowed(where_clause);
    }
    std::borrow::Cow::Owned(Executor::substitute_aliases(where_clause, &alias_map))
}

/// The reads a block's clauses make of its SELECT aliases, as
/// [`with_aliases`] reads them. A clause bound for its errors only reads an
/// item's blocks as NULLs once they are bound whole, so the levels of a nested
/// block do not multiply its reads
struct AliasReads<'e> {
    select: &'e [Expression],
    columns: &'e [String],
    /// Built at the first clause that may read one
    aliases: Option<KeyMap<String, &'e Expression>>,
    bound: BoundItems<'e>,
}

/// The SELECT items whose blocks are bound whole already
enum BoundItems<'e> {
    All,
    Some(SmallVec<[&'e Expression; 2]>),
}

impl<'e> AliasReads<'e> {
    fn new(select: &'e [Expression], columns: &'e [String]) -> Self {
        Self {
            select,
            columns,
            aliases: None,
            bound: BoundItems::Some(SmallVec::new()),
        }
    }

    /// `expr`, which a run computes, with each item it reads whole
    fn computed<'k>(&mut self, expr: &'k Expression) -> std::borrow::Cow<'k, Expression> {
        let read = &mut |bound: &mut BoundItems<'e>, item: &'e Expression| {
            bound.insert(item);
            Ok::<_, std::convert::Infallible>(item.clone())
        };
        match self.substitute(expr, read) {
            Ok(expr) => expr,
            Err(never) => match never {},
        }
    }

    /// `expr` to bind for its errors only, `selects` counting the values a
    /// block selects
    fn checked<'k>(
        &mut self,
        expr: &'k Expression,
        selects: &mut dyn FnMut(&SelectStatement) -> Result<usize>,
    ) -> Result<std::borrow::Cow<'k, Expression>> {
        self.substitute(expr, &mut |bound, item| bound.read(item, selects))
    }

    fn substitute<'k, E>(
        &mut self,
        expr: &'k Expression,
        read: &mut dyn FnMut(
            &mut BoundItems<'e>,
            &'e Expression,
        ) -> std::result::Result<Expression, E>,
    ) -> std::result::Result<std::borrow::Cow<'k, Expression>, E> {
        if !names_any(expr, &|_| true) {
            return Ok(std::borrow::Cow::Borrowed(expr));
        }
        let (select, columns) = (self.select, self.columns);
        let aliases = &*self
            .aliases
            .get_or_insert_with(|| Executor::build_alias_map_excluding(select, Some(columns)));
        if aliases.is_empty() || !names_any(expr, &|name| aliases.contains_key(name)) {
            return Ok(std::borrow::Cow::Borrowed(expr));
        }
        let bound = &mut self.bound;
        // `rewrite` binds a row before the block it is compared with, so the
        // row's read of an item is its first
        let row_first = |infix: &InfixExpression| {
            row_comparison(infix.op_type).is_some()
                && width(&infix.right) > 1
                && matches!(&*infix.left, Expression::Identifier(id)
                    if matches!(aliases.get(id.value_lower.as_str()), Some(Expression::ScalarSubquery(_))))
        };
        Executor::try_substitute_aliases(expr, &row_first, &mut |name| {
            (aliases.get(name))
                .map(|item| read(bound, item))
                .transpose()
        })
        .map(std::borrow::Cow::Owned)
    }
}

impl<'e> BoundItems<'e> {
    /// Whether the blocks of `item` are bound whole
    fn contains(&self, item: &Expression) -> bool {
        match self {
            Self::All => true,
            Self::Some(items) => items.iter().any(|&seen| std::ptr::eq(seen, item)),
        }
    }

    /// Whether `item` was not bound yet; one without blocks is not recorded
    fn insert(&mut self, item: &'e Expression) -> bool {
        let new = !self.contains(item);
        if let Self::Some(items) = self
            && new
            && mentions_subquery(item)
        {
            items.push(item);
        }
        new
    }

    /// `item` as a clause bound for its errors only reads it
    fn read(
        &mut self,
        item: &'e Expression,
        selects: &mut dyn FnMut(&SelectStatement) -> Result<usize>,
    ) -> Result<Expression> {
        match self.insert(item) {
            true => Ok(item.clone()),
            false => null_blocks(item, selects),
        }
    }
}

/// Which items of an EXISTS block `stmt` its WHERE or ORDER BY reads by
/// alias, bound over `columns` as [`with_aliases`] binds them
fn clause_read_items(stmt: &SelectStatement, columns: &[String]) -> Vec<bool> {
    fn visit<'e>(expr: &'e Expression, read: &mut impl FnMut(&'e Identifier, &'e Expression)) {
        match expr {
            Expression::Identifier(id) => read(id, expr),
            Expression::FunctionCall(call) => {
                for arg in &call.arguments {
                    visit(arg, read);
                }
            }
            other if Executor::alias_substitution_operands(other) => {
                let _ = for_each_child(other, &mut |child| {
                    visit(child, read);
                    Ok(())
                });
            }
            _ => {}
        }
    }
    let alias_map = Executor::build_alias_map_excluding(&stmt.columns, Some(columns));
    if alias_map.is_empty() {
        return Vec::new();
    }
    let mut read = KeySet::default();
    let clauses = stmt.order_by.iter().map(|o| &o.expression);
    for expr in stmt.where_clause.as_deref().into_iter().chain(clauses) {
        visit(expr, &mut |id, name| {
            if let Some(&item) = alias_map.get(id.value_lower.as_str())
                && item != name
            {
                read.insert(std::ptr::from_ref(item));
            }
        });
    }
    stmt.columns
        .iter()
        .map(|c| match c {
            Expression::Aliased(a) => read.contains(&std::ptr::from_ref(a.expression.as_ref())),
            _ => false,
        })
        .collect()
}

/// `having` of the grouped `stmt`, each bare name outside its subqueries
/// that the grouped path reads as a SELECT alias spelled as that item
fn grouped_having(
    executor: &Executor,
    stmt: &SelectStatement,
    having: &Expression,
) -> Result<Expression> {
    let aggregations = executor.parse_aggregation_calls(stmt)?;
    let items = executor.parse_group_by(stmt, &[])?;
    let slots = aggregate_slot_keys(&items, &aggregations, &stmt.columns);
    let aliased = |name: &str| {
        let slot = slots.get(&ExprKey::column(name))?;
        stmt.columns.iter().find_map(|column| match column {
            Expression::Aliased(aliased)
                if aliased.alias.value_lower == name
                    && slots.get(&ExprKey::of(&aliased.expression)) == Some(slot) =>
            {
                Some(&*aliased.expression)
            }
            _ => None,
        })
    };
    // A group item or aggregate is read from its slot whole, and an
    // aggregate's arguments read the input row, as the grouped compile reads them
    let bound = |expr: &Expression| match expr {
        Expression::FunctionCall(call) if is_aggregate_function(&call.function) => true,
        _ => slots.contains_key(&ExprKey::of(expr)),
    };
    fn open<'s>(
        expr: &Expression,
        aliased: &impl Fn(&str) -> Option<&'s Expression>,
        bound: &impl Fn(&Expression) -> bool,
    ) -> Result<Expression> {
        match expr {
            Expression::Identifier(id) => Ok(aliased(&id.value_lower)
                .cloned()
                .unwrap_or_else(|| expr.clone())),
            _ if bound(expr) => Ok(expr.clone()),
            other => rebuild(other, &mut |child| open(child, aliased, bound)),
        }
    }
    open(having, &aliased, &bound)
}

/// `expr` of a grouped statement with each GROUP BY item `items` holds, by
/// its identity as written, read as its rewritten form, and each aggregate
/// call holding a subquery rewritten by `call`, outside its subqueries
fn read_inputs(
    expr: &Expression,
    items: &KeyMap<ExprKey, Expression>,
    call: &mut impl FnMut(&Expression) -> Result<Expression>,
) -> Result<Expression> {
    if let Some(item) = items.get(&ExprKey::of(expr)) {
        return Ok(item.clone());
    }
    match expr {
        Expression::FunctionCall(f) if is_aggregate_function(&f.function) => {
            match mentions_subquery(expr) {
                true => call(expr),
                false => Ok(expr.clone()),
            }
        }
        other => rebuild(other, &mut |child| read_inputs(child, items, call)),
    }
}

/// Whether a bare name outside any subquery of `expr` passes `matches`
pub(super) fn names_any(expr: &Expression, matches: &impl Fn(&str) -> bool) -> bool {
    match expr {
        Expression::Identifier(id) => matches(&id.value_lower),
        other => {
            let mut found = false;
            let _ = for_each_child(other, &mut |child| {
                found |= names_any(child, matches);
                Ok(())
            });
            found
        }
    }
}

/// Whether a qualified name sits outside any subquery or aggregate call of `expr`
pub(super) fn qualifies_outside_aggregates(expr: &Expression, registry: &FunctionRegistry) -> bool {
    match expr {
        Expression::QualifiedIdentifier(_) => true,
        Expression::FunctionCall(call) if registry.is_aggregate(&call.function) => false,
        other => {
            let mut found = false;
            let _ = for_each_child(other, &mut |child| {
                found |= qualifies_outside_aggregates(child, registry);
                Ok(())
            });
            found
        }
    }
}

fn compile_with(ctx: &CompileContext<'_>, expr: &Expression) -> Result<SharedProgram> {
    ExprCompiler::new(ctx)
        .compile(expr)
        .map(CompactArc::new)
        .map_err(compile_error)
}

/// The subquery blocks of one statement and the slots they read, which a
/// `PreparedRunner` runs for the statement's rows
#[derive(Debug)]
struct PreparedBlocks {
    /// Positional parameters the statement takes; slots are numbered after them
    param_count: usize,
    /// The statement's parameters and every slot
    slot_count: usize,
    /// Values computed once per run before the statement reads a row
    run_slots: Vec<(usize, SharedProgram)>,
    /// The run slots whose error is raised where a row reads the slot
    where_slots: Vec<usize>,
    /// The run slots a named window's parts hold, whose error the window
    /// raises once it runs over a row
    window_slots: Vec<usize>,
    /// Indexed by subquery id, nested ones included
    subqueries: Vec<PreparedSubquery>,
}

/// The scan's filter for a WHERE's pushed conjuncts, and whether a row it
/// passes is still asked the rest
type ScanFilter = (Option<Box<dyn StorageExpr>>, bool);

/// A whole WHERE as the semantic cache reads a `SELECT *` by it: without
/// the side's qualifier, and whether the cache may answer it with and
/// without the statement's parameters being its text's literals
#[derive(Debug)]
struct SemanticWhere {
    predicate: Expression,
    has_parameters: bool,
    with_literals: bool,
    without_literals: bool,
}

/// A statement's WHERE over its table's row: its program, what of it a scan
/// takes, and the rows a set test's keys may narrow it to
#[derive(Debug)]
pub(crate) struct PreparedWhere {
    whole: WhereProgram,
    /// What a row the scan read is still asked when the scan took
    /// `pushdown` whole: the conjuncts outside it
    scanned: Option<WhereProgram>,
    /// What a row the narrowing named is still asked when the narrowing's
    /// keys raised no error: the WHERE without the narrowing's conjunct
    narrowed: Option<WhereProgram>,
    /// `narrowed` without the conjuncts `pushdown` holds, for a named row
    /// the scan's filter passed when it took `pushdown` whole
    narrowed_scanned: Option<WhereProgram>,
    /// The conjuncts without a subquery, which the scan is narrowed by
    pushdown: Option<Expression>,
    /// `pushdown` prepared, for a run to give its values
    push: Option<PreparedPush>,
    /// `pushdown` as the scan's filter, built by the first run that asks it
    /// alone, when every run builds the same: it reads no parameter and no
    /// value a run draws
    converted: Option<std::sync::OnceLock<ScanFilter>>,
    /// The programs of the WHERE's computed conditions, for each run that
    /// builds the filter the table's aggregates read with
    held: pushdown::HeldComputed,
    /// A top-level EXISTS or NOT EXISTS conjunct with one key, whose keyed
    /// set's keys name the rows the WHERE may pass
    narrowing: Option<Narrowing>,
    /// The top-level conjuncts testing a column against an uncorrelated
    /// block's members, which the scan takes once the run read them
    sets: Vec<SetSlot>,
    /// The narrowing's own set conjunct, the scan's when it declines
    narrowing_set: Option<SetSlot>,
    /// How many conjuncts `pushdown` holds, of the WHERE's `conjuncts`
    pushed: usize,
    conjuncts: usize,
    /// The conditions the semantic cache keys a join side's rows by, built
    /// by the first run that asks it
    semantic: std::sync::OnceLock<SemanticWhere>,
    /// The first conjunct equating the primary key, and the WHERE without
    /// it when it has another conjunct
    point: Option<(PreparedComparison, Option<SharedProgram>)>,
    /// Each conjunct equating a column with a value, which a unique index
    /// of the column reads the row by; none beside a primary key equality
    equalities: Vec<PreparedComparison>,
    /// The table columns a statement without blocks reads, for a table
    /// that reads by need to leave the others out
    needed: Option<Vec<bool>>,
    /// Whether each row read carries its row id past its columns
    widen: bool,
    /// The values naming the only row ids the WHERE may pass, by its row id
    /// slot; the rows are read by those ids
    ids: Option<Vec<PreparedValue>>,
}

/// A program over the statement's row, with whether a run binds it: it
/// loads a parameter or asks an uncorrelated block, and binding can
/// shrink it
#[derive(Debug)]
struct WhereProgram {
    program: SharedProgram,
    binds: bool,
    /// Which of the WHERE's programs it is, the run's bound copy's place
    rest: WhereRest,
}

impl WhereProgram {
    fn of(program: SharedProgram, rest: WhereRest, blocks: &PreparedBlocks) -> Self {
        let asks_blocks = program.ops().iter().any(|op| match *op {
            Op::ExecScalarSubquery(id)
            | Op::ExecExists(id)
            | Op::ExecInSubquery(id)
            | Op::ExecQuantified(id, ..) => blocks
                .subqueries
                .get(id as usize)
                .is_some_and(|sq| sq.uncorrelated()),
            _ => false,
        });
        let loads = asks_blocks || program.binds_params();
        let binds = loads && (asks_blocks || !program.bind_never_shrinks());
        Self {
            program,
            binds,
            rest,
        }
    }
}

/// Which of a prepared WHERE's programs a row is asked
#[derive(Debug, Clone, Copy)]
enum WhereRest {
    Whole,
    Scanned,
    Narrowed,
    NarrowedScanned,
}

impl PreparedWhere {
    /// The program `rest` names, the whole WHERE when there is none
    fn rest(&self, rest: WhereRest) -> &WhereProgram {
        let program = match rest {
            WhereRest::Whole => None,
            WhereRest::Scanned => self.scanned.as_ref(),
            WhereRest::Narrowed => self.narrowed.as_ref(),
            WhereRest::NarrowedScanned => self.narrowed_scanned.as_ref(),
        };
        program.unwrap_or(&self.whole)
    }

    /// `conditions`, the ones of a side read under `alias` that this WHERE
    /// prepared, as the semantic cache reads them, with whether they hold
    /// parameters; None for conditions the cache does not answer
    fn semantic_where(
        &self,
        conditions: &Expression,
        alias: &str,
        literal_params: bool,
    ) -> Option<(&Expression, bool)> {
        use super::query_classification::QueryClassification;
        let semantic = self.semantic.get_or_init(|| {
            let predicate = strip_table_qualifier(conditions, alias);
            SemanticWhere {
                has_parameters: super::utils::expression_has_parameters(&predicate),
                with_literals: QueryClassification::semantic_filter(&predicate, true),
                without_literals: QueryClassification::semantic_filter(&predicate, false),
                predicate,
            }
        });
        let answers = match literal_params {
            true => semantic.with_literals,
            false => semantic.without_literals,
        };
        answers.then_some((&semantic.predicate, semantic.has_parameters))
    }
}

/// `column [NOT] IN (block)` or `column op ANY|ALL (block)` at the top of
/// a WHERE, over an uncorrelated block
#[derive(Debug, Clone, Copy)]
struct SetSlot {
    id: u16,
    column: usize,
    negated: bool,
}

/// The filter a scan of a prepared WHERE takes, whether it is the whole
/// WHERE, whether it takes the extra conditions whole, and which program
/// a row it reads is still asked
type WhereScan = (Option<Box<dyn StorageExpr>>, bool, bool, WhereRest);

/// What a set slot's members make of its conjunct for one run
enum SetScan {
    /// The scan takes it as this filter
    Filter(Box<dyn StorageExpr>),
    /// Every row passes it
    Every,
    /// No row passes it
    None,
    /// The program asks it of each row
    Program,
}

/// What a caller takes of a scan that holds the whole WHERE
#[derive(Clone, Copy, PartialEq, Eq)]
enum Take {
    /// Each row, handed to its `keep`
    Kept,
    /// The scan itself, its rows as they come
    Stream,
    /// The rows read at once, for a sort that reads every one; a scan
    /// that reads only some columns streams instead
    Collected,
}

/// How a prepared WHERE's rows were read
enum Passing {
    /// The scan proves that no row passes
    Pruned,
    /// The scan took the whole WHERE: its answers up to the target
    Answers(RowVec),
    /// The scan took the whole WHERE and the extra conditions: its rows,
    /// for a caller that takes them as they come
    Scan(Box<dyn Scanner>),
    /// The scan took the extra conditions, and its rows need the WHERE,
    /// bound to the sets the run read: the rows and that program, for a
    /// caller that asks it of each row as it comes
    Filtered(Box<dyn Scanner>, SharedProgram),
    /// Every row read that passes went to the caller
    Read,
}

/// How a statement's source was read: as a table's rows are, or as the
/// stream of a view or a derived table with the WHERE bound to the run,
/// for a caller that takes the rows as they come
enum SourceRead {
    Passing(Passing),
    Stream(Box<dyn QueryResult>, Option<SharedProgram>),
}

/// The rows of a scan a statement's WHERE passes, as an aggregation reads
/// them one at a time: each judged by the bound WHERE when the scan did not
/// take it whole, each row read charged against the deadline
struct PassedRows<'r, 'a> {
    scan: Box<dyn Scanner>,
    bound: Option<SharedProgram>,
    runner: &'r PreparedRunner<'a>,
    ctx: &'r ExecutionContext,
    vm: ExprVM,
}

impl<'r, 'a> PassedRows<'r, 'a> {
    fn new(
        scan: Box<dyn Scanner>,
        bound: Option<SharedProgram>,
        runner: &'r PreparedRunner<'a>,
        ctx: &'r ExecutionContext,
    ) -> Self {
        Self {
            scan,
            bound,
            runner,
            ctx,
            vm: ExprVM::new(),
        }
    }
}

/// Rows of a scan a split aggregation reads before it judges them, and
/// passing rows it gathers before it hands them over, as the join's parts
const SCAN_PART_ROWS: usize = 262_144;

/// `SCAN_PART_ROWS`, or the size a test sets
fn scan_part_rows() -> usize {
    #[cfg(feature = "test-failpoints")]
    if let Some(rows) = crate::test_failpoints::scan_part_rows() {
        return rows;
    }
    SCAN_PART_ROWS
}

impl RowSource for PassedRows<'_, '_> {
    /// Rows the bound WHERE judges are judged as the drain judges them, on
    /// the thread pool when many
    fn held(mut self) -> Result<RowVec> {
        if let Some(bound) = self.bound {
            let rows = self.runner.drain(self.scan, Some(bound))?;
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::scan_part_held(rows.len());
            return Ok(rows);
        }
        let mut rows = RowVec::with_capacity(self.scan.estimated_count().unwrap_or(64));
        while self.scan.next() {
            self.ctx.charge(DeadlineSite::Scan, 1)?;
            rows.push((0, self.scan.take_row()));
        }
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::scan_part_held(rows.len());
        match self.scan.err() {
            Some(err) => Err(err.clone()),
            None => Ok(rows),
        }
    }

    fn next_row(&mut self) -> Result<Option<&Row>> {
        loop {
            if !self.scan.next() {
                return match self.scan.err() {
                    Some(err) => Err(err.clone()),
                    None => Ok(None),
                };
            }
            self.ctx.charge(DeadlineSite::Scan, 1)?;
            if let Some(bound) = &self.bound
                && !self.runner.matches(&mut self.vm, bound, self.scan.row())?
            {
                continue;
            }
            return Ok(Some(self.scan.row()));
        }
    }

    /// Reads and judges the scan a part at a time, and hands over the
    /// passing rows once a part's worth gathers, in scan order, so the
    /// aggregation never holds the whole scan: fewer than two parts at
    /// once, in two buffers kept from part to part
    fn each_part(mut self, run: &mut PartRun<'_>) -> Result<()> {
        let size = scan_part_rows();
        // Grown as rows come: a split goes by the table's rows, and a scan
        // may read or pass few of them
        let mut read = RowVec::from_vec(Vec::new());
        let mut passed = RowVec::from_vec(Vec::new());
        let mut more = true;
        while more {
            while read.len() < size {
                if !self.scan.next() {
                    if let Some(err) = self.scan.err() {
                        return Err(err.clone());
                    }
                    more = false;
                    break;
                }
                self.ctx.charge(DeadlineSite::Scan, 1)?;
                read.push((self.scan.current_row_id(), self.scan.take_row()));
            }
            match &self.bound {
                Some(bound) => self.runner.judge(&mut read, bound, Some(&mut passed))?,
                None => passed.append(&mut read),
            }
            if passed.len() >= size || (!more && !passed.is_empty()) {
                #[cfg(feature = "test-failpoints")]
                crate::test_failpoints::scan_part_held(passed.len());
                run(&passed)?;
                passed.clear();
            }
        }
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::scan_part_reserved(read.capacity() + passed.capacity());
        Ok(())
    }
}

/// A view's or a derived table's rows with no WHERE to pass, as an
/// aggregation reads them one at a time, each charged against the deadline
struct StreamedRows<'c> {
    result: Box<dyn QueryResult>,
    ctx: &'c ExecutionContext,
}

impl RowSource for StreamedRows<'_> {
    fn held(mut self) -> Result<RowVec> {
        let mut rows = RowVec::with_capacity(self.result.estimated_count().unwrap_or(64));
        while self.result.next() {
            self.ctx.charge(DeadlineSite::Scan, 1)?;
            rows.push((0, self.result.take_row()));
        }
        match self.result.last_error() {
            Some(err) => Err(err),
            None => Ok(rows),
        }
    }

    fn next_row(&mut self) -> Result<Option<&Row>> {
        if !self.result.next() {
            return match self.result.last_error() {
                Some(err) => Err(err),
                None => Ok(None),
            };
        }
        self.ctx.charge(DeadlineSite::Scan, 1)?;
        Ok(Some(self.result.row()))
    }
}

/// A statement's WHERE rewritten for its blocks, before it compiles
struct WhereParts {
    clause: Expression,
    /// The conjuncts the scan takes, None when it takes the whole clause
    pushed: Option<Vec<Expression>>,
    /// The clause without the pushed conjuncts, when some are pushed and
    /// some are not
    scanned: Option<Expression>,
    /// For each set test, the clause without it, and without the pushed
    /// conjuncts too when some are pushed
    narrowed: Vec<(Expression, Option<Expression>)>,
    /// Each top-level EXISTS or IN test: its block, whether negated, the
    /// statement column an IN tests, and its conjunct's position
    set_tests: Vec<(u16, bool, Option<usize>, usize)>,
    /// The first conjunct equating the primary key, and the clause without
    /// it; None for the clause when it is the only conjunct
    point: Option<(PreparedComparison, Option<Expression>)>,
    /// Each conjunct equating a column with a value; none beside a primary
    /// key equality
    equalities: Vec<PreparedComparison>,
    /// The values of the first conjunct naming row ids by the row id slot
    ids: Option<Vec<PreparedValue>>,
    conjuncts: usize,
}

/// A WHERE's programs: the whole one, the one without the pushed
/// conjuncts when some are pushed and some are not, and for each set test
/// the one without the test, and without the pushed conjuncts too when
/// some are pushed
struct WherePrograms {
    whole: SharedProgram,
    scanned: Option<SharedProgram>,
    narrowed: Vec<(SharedProgram, Option<SharedProgram>)>,
    /// The clause without its primary key equality, when it has another
    pointed: Option<SharedProgram>,
}

impl WhereParts {
    /// No conjunct: the scan reads every row with no filter, and takes it whole
    fn every_row() -> Self {
        WhereParts {
            clause: true_literal(),
            pushed: Some(Vec::new()),
            scanned: None,
            narrowed: Vec::new(),
            set_tests: Vec::new(),
            point: None,
            equalities: Vec::new(),
            ids: None,
            conjuncts: 0,
        }
    }

    /// The WHERE's programs, each compiled by `compile`
    fn programs(
        &self,
        compile: impl Fn(&Expression) -> Result<SharedProgram>,
    ) -> Result<WherePrograms> {
        let optional = |clause: &Option<Expression>| clause.as_ref().map(&compile).transpose();
        let narrowed = self
            .narrowed
            .iter()
            .map(|(clause, scanned)| Ok((compile(clause)?, optional(scanned)?)))
            .collect::<Result<_>>()?;
        let pointed = self.point.as_ref().and_then(|(_, rest)| rest.as_ref());
        Ok(WherePrograms {
            whole: compile(&self.clause)?,
            scanned: optional(&self.scanned)?,
            narrowed,
            pointed: pointed.map(&compile).transpose()?,
        })
    }

    /// Each value a clause of the WHERE compares with a column of `schema`,
    /// read as the scan reads it, by node address
    fn read_as(&self, schema: &Schema, out: &mut KeyMap<usize, DataType>) {
        let narrowed = self
            .narrowed
            .iter()
            .flat_map(|(clause, scanned)| std::iter::once(clause).chain(scanned));
        let pointed = self.point.iter().filter_map(|(_, rest)| rest.as_ref());
        for clause in std::iter::once(&self.clause)
            .chain(&self.scanned)
            .chain(narrowed)
            .chain(pointed)
        {
            compare_as_scan(clause, schema, out);
        }
    }

    /// The WHERE as `programs` over `schema`, narrowed by the first set
    /// test whose block in `blocks` can name its rows
    fn prepare(
        self,
        programs: WherePrograms,
        blocks: &PreparedBlocks,
        schema: &Schema,
        widen: bool,
    ) -> PreparedWhere {
        let whole = self.conjuncts == 1;
        let narrowing_test =
            self.set_tests
                .iter()
                .enumerate()
                .find_map(|(at, &(id, negated, column, _))| {
                    let sq = &blocks.subqueries[id as usize];
                    let (column, members) = match (&sq.answer, column) {
                        (
                            Answer::Exists(Kept {
                                keyed: Some(plan), ..
                            }),
                            None,
                        ) if plan.keys.len() == 1 => (plan.keys[0].2, false),
                        (_, Some(column)) if sq.member_set_test() == Some(MemberTest::In) => {
                            (column, true)
                        }
                        _ => return None,
                    };
                    // A row id slot is no column the table reads members of
                    if column >= schema.columns.len() {
                        return None;
                    }
                    Some((
                        at,
                        Narrowing {
                            id,
                            column,
                            whole,
                            negated,
                            members,
                        },
                    ))
                });
        let narrowing = narrowing_test.map(|(_, narrowing)| narrowing);
        let slot = |&(id, negated, column, _): &(u16, bool, Option<usize>, usize)| {
            let sq = &blocks.subqueries[id as usize];
            let column = column.filter(|&c| sq.uncorrelated() && c < schema.columns.len())?;
            sq.member_set_test().is_some().then_some(SetSlot {
                id,
                column,
                negated,
            })
        };
        // The block a narrowing reads the rows by is the scan's only when
        // the narrowing declines
        let narrowed = |id: u16| narrowing.is_some_and(|n| n.id == id);
        let sets = self
            .set_tests
            .iter()
            .filter(|test| !narrowed(test.0))
            .filter_map(slot)
            .collect();
        let narrowing_set = self
            .set_tests
            .iter()
            .filter(|test| narrowed(test.0))
            .find_map(slot);
        let (narrowed_program, narrowed_scanned) = narrowing_test
            .and_then(|(at, _)| programs.narrowed.get(at).cloned())
            .map_or((None, None), |(program, scanned)| {
                (
                    Some(WhereProgram::of(program, WhereRest::Narrowed, blocks)),
                    scanned.map(|p| WhereProgram::of(p, WhereRest::NarrowedScanned, blocks)),
                )
            });
        let (pushed, pushdown) = match self.pushed {
            None => (self.conjuncts, Some(self.clause)),
            Some(parts) => (parts.len(), conjunction(parts)),
        };
        PreparedWhere {
            point: self.point.map(|(key, _)| (key, programs.pointed)),
            equalities: self.equalities,
            needed: None,
            push: pushdown.as_ref().and_then(|p| PreparedPush::of(p, schema)),
            converted: pushdown
                .as_ref()
                .filter(|p| {
                    !super::utils::expression_has_parameters(p)
                        && expression_volatility(p, global_registry()) == Volatility::Fixed
                })
                .map(|_| std::sync::OnceLock::new()),
            held: Default::default(),
            whole: WhereProgram::of(programs.whole, WhereRest::Whole, blocks),
            scanned: programs
                .scanned
                .map(|program| WhereProgram::of(program, WhereRest::Scanned, blocks)),
            narrowed: narrowed_program,
            narrowed_scanned,
            pushed,
            conjuncts: self.conjuncts,
            semantic: std::sync::OnceLock::new(),
            pushdown,
            narrowing,
            sets,
            narrowing_set,
            ids: self.ids.filter(|_| widen),
            widen,
        }
    }
}

/// ORDER BY keys as output columns, each with its direction and NULLS order
type OrderKeys = Vec<(Option<usize>, bool, Option<bool>)>;

/// One statement shape compiled against its tables' columns
#[derive(Debug)]
pub struct PreparedSelect {
    pub(crate) validity: PlanValidity,
    /// The CTEs its context bound
    pub(crate) cte_scope: CteScope,
    /// The columns of the statement's table or derived table at preparation
    columns: CompactArc<Vec<String>>,
    blocks: PreparedBlocks,
    holes: HoleSet,
    where_: PreparedWhere,
    projection: PreparedProjection,
    /// The uncorrelated member blocks the output reads, read before any row
    ahead: Vec<u16>,
    output_columns: CompactArc<Vec<String>>,
    /// The output columns the statement shows; the sort's keys follow them
    visible: usize,
    /// Where each output column comes from, for an ORDER BY to bind by
    layout: Option<CompactArc<OutputLayout>>,
    /// Each ORDER BY key as the output column it sorts by, with its
    /// direction and NULLS order; None when a key is no output column
    order_keys: Option<OrderKeys>,
    /// The planner's decision for a statement that asks no block and takes
    /// no set; None leaves the table to choose how it reads
    plan: Option<Plan>,
    /// The WHERE holds no subquery and a term that is a statement constant,
    /// which a run reads to tell whether it keeps no row
    constant_where: bool,
    /// The statement has window functions: its rows are read whole and the
    /// window step computes its SELECT list over them
    windowed: bool,
    /// The statement aggregates its rows into one: they are read whole and
    /// fed to its calls, unless the table answers them
    aggregated: bool,
    /// The statement is a DISTINCT its run groups: the groups are its
    /// distinct rows
    distinct_grouped: bool,
    /// Those calls, parsed once, each later argument not written as its
    /// value read by each run
    calls: Option<PreparedCalls>,
    /// The programs feeding its calls, compiled by the first run
    feed: HeldFeed,
    /// The programs of its windows, which every plan of them holds
    windows: HeldWindow,
    /// The statement the window step or the aggregation computes: the one
    /// prepared, a set operation's first branch, with each DISTINCT ON key
    /// its list does not compute riding along as a hidden item
    computed: Option<SelectStatement>,
    /// The count or bound the table keeps that answers the statement before
    /// its run, through no transaction's writes and no statement's view
    pub(crate) quiet: Option<super::planned_aggregate::PlannedAggregate>,
    /// The window step's plan, made once when no run changes it; None makes
    /// it on each run
    window: Option<super::window::WindowPlan<'static>>,
    /// Its VALUES rows or table function arguments compiled over the blocks
    /// when a value holds a subquery; None evaluates them as written
    source_values: Option<SourcePrograms>,
}

/// A VALUES list's rows, or a table function's arguments as one row, each
/// value a program over no row that reads the statement's blocks
type SourcePrograms = Box<[Box<[SharedProgram]>]>;

/// A statement's aggregate calls, with a held program for each later
/// argument a call keeps as written, one list for each call
#[derive(Debug)]
pub(crate) struct PreparedCalls {
    calls: Vec<SqlAggregateFunction>,
    arguments: Box<[Box<[HeldOnce]>]>,
    /// The output names of a statement without GROUP BY whose SELECT list
    /// is nothing but its calls, see [`Executor::calls_alone`]
    pub(crate) alone: Option<CompactArc<Vec<String>>>,
    /// The places found in each list of columns a run read the calls over
    places: Shelf<Vec<String>, ColumnPlaces>,
    /// The SELECT list's projection over each source's columns and slot names
    projections: Shelf<(Vec<String>, Vec<String>), PostProjection>,
}

/// Where a run finds names in the columns it reads: each column by name,
/// the column each call reads alone, and each call's expression compiled
/// for the table to compute
#[derive(Debug)]
pub(crate) struct ColumnPlaces {
    pub(crate) map: StringMap<usize>,
    pub(crate) calls: Vec<Option<usize>>,
    pub(crate) arguments: Vec<Option<super::planned_aggregate::CompiledArgument>>,
}

impl PreparedCalls {
    /// The places of `columns`, found once for the runs that read them
    pub(crate) fn places(&self, columns: &[String]) -> Arc<ColumnPlaces> {
        let wanted = |held: &Vec<String>| held.as_slice() == columns;
        if let Some(held) = self.places.find(wanted) {
            return held;
        }
        let places = Arc::new(ColumnPlaces {
            map: build_column_index_map(columns),
            calls: Executor::call_columns(&self.calls, columns),
            arguments: Executor::call_arguments(&self.calls, columns),
        });
        self.places
            .hold(wanted, || columns.to_vec(), || Arc::clone(&places));
        places
    }

    /// The projection over slot rows named `slots` from rows of `columns`,
    /// which `build` makes once for the runs that read them
    pub(crate) fn projection(
        &self,
        columns: &[String],
        slots: &[String],
        build: impl FnOnce() -> Result<PostProjection>,
    ) -> Result<Arc<PostProjection>> {
        let wanted = |(held, named): &(Vec<String>, Vec<String>)| held == columns && named == slots;
        if let Some(held) = self.projections.find(wanted) {
            return Ok(held);
        }
        let projection = Arc::new(build()?);
        let key = || (columns.to_vec(), slots.to_vec());
        self.projections
            .hold(wanted, key, || Arc::clone(&projection));
        Ok(projection)
    }
}

/// A run's aggregate calls, the blocks answering them, their held feed and
/// what the statement holds for them
type HeldCalls<'a> = (
    &'a [SqlAggregateFunction],
    Option<&'a dyn SubqueryExecutor>,
    Option<&'a HeldFeed>,
    Option<&'a PreparedCalls>,
);

/// What a run of a statement that aggregates its rows or computes windows
/// over them reads them by, as the statement prepared it
#[derive(Clone, Copy)]
pub(crate) struct RowsRead<'p> {
    where_: &'p PreparedWhere,
    read: Option<&'p Read>,
    /// The calls, None when the statement does not aggregate
    calls: Option<&'p PreparedCalls>,
    /// The programs feeding the calls
    feed: Option<&'p HeldFeed>,
    /// The programs of the statement's windows
    windows: Option<&'p HeldWindow>,
    /// The windows run over the groups
    windowed: bool,
    constant_where: bool,
    pruned: Option<bool>,
    source_values: Option<&'p [Box<[SharedProgram]>]>,
    /// The output asks the statement's blocks, which the run answers
    blocks: bool,
    /// A DISTINCT run as a grouping, whose rows stream into the groups as
    /// a DISTINCT keeps only the rows it has not seen
    distinct_grouped: bool,
}

impl RowsRead<'_> {
    /// Whether a run of `stmt` in `ctx` keeps no row: a constant AND term
    /// of its WHERE is false or NULL with the functions of `registry`, which
    /// no read reaches a row before
    fn keeps_no_row(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        registry: &FunctionRegistry,
    ) -> bool {
        self.pruned.unwrap_or_else(|| {
            // Every value of a VALUES list is evaluated, as the general path does
            self.constant_where
                && !matches!(
                    stmt.table_expr.as_deref(),
                    Some(Expression::ValuesSource(_))
                )
                && stmt
                    .where_clause
                    .as_deref()
                    .is_some_and(|w| true_for_no_row(w, ctx, registry))
        })
    }

    /// The scan the plan chose
    fn scan(&self) -> Option<&ScanChoice> {
        self.read.and_then(Read::scan)
    }
}

impl PreparedSelect {
    /// The plan of a statement the planner reads by a scan of `table` or
    /// over a source whose statement's plan is `body`, as EXPLAIN shows it,
    /// its constant terms by the functions of `registry`, its key read shown
    /// when the run is `keyed`; None for a statement it does not plan so
    pub(crate) fn explain(
        &self,
        stmt: &SelectStatement,
        (table, registry): (&str, &FunctionRegistry),
        body: Vec<String>,
        keyed: bool,
    ) -> Option<Vec<String>> {
        let plan = self.plan.as_ref().filter(|plan| {
            plan.read.scan().is_some()
                || matches!(
                    plan.read,
                    Read::Source(_)
                        | Read::PkGet(_)
                        | Read::UniqueGet(_)
                        | Read::IndexGet(_)
                        | Read::Scan(None)
                )
        })?;
        // A source's rows are each judged by the whole WHERE
        let pushed = match plan.read {
            Read::Source(_) => stmt.where_clause.as_deref(),
            _ => self.where_.pushdown.as_ref(),
        };
        let keys = (!stmt.order_by.is_empty()).then(|| {
            let keys: Vec<String> = stmt.order_by.iter().map(|o| o.to_string()).collect();
            keys.join(", ")
        });
        let distinct_on = (!stmt.distinct_on.is_empty()).then(|| {
            let keys: Vec<String> = stmt.distinct_on.iter().map(|k| k.to_string()).collect();
            keys.join(", ")
        });
        let empty_unless = stmt
            .where_clause
            .as_deref()
            .filter(|_| self.constant_where)
            .map(|where_clause| {
                let mut terms = Vec::new();
                any_constant_term(where_clause, registry, &mut |term| {
                    terms.push(term.to_string());
                    false
                });
                terms.join(" AND ")
            });
        let offset = stmt
            .offset
            .as_deref()
            .filter(|offset| !matches!(offset, Expression::IntegerLiteral(lit) if lit.value == 0))
            .map(Expression::to_string);
        let windows = self.windowed.then(|| {
            let mut windows = Vec::new();
            for expr in stmt
                .columns
                .iter()
                .chain(stmt.order_by.iter().map(|ob| &ob.expression))
            {
                Executor::collect_all_windows_in_expression(expr, &mut windows);
            }
            let windows: Vec<String> = windows.iter().map(|w| w.to_string()).collect();
            windows.join(", ")
        });
        Some(
            plan.explain(PlanText {
                table,
                limit: stmt.limit.as_deref().map(Expression::to_string),
                offset,
                keys,
                distinct_on,
                having: stmt.having.as_deref().map(Expression::to_string),
                windows,
                aggregate: self.aggregated.then(|| {
                    // An item a window computes shows on the Window step
                    let items: Vec<String> = stmt
                        .columns
                        .iter()
                        .filter(|c| !QueryClassification::expression_has_window_function(c))
                        .map(item_name)
                        .collect();
                    // A DISTINCT run as a grouping shows the keys it groups by
                    let computed = self.computed.as_ref().unwrap_or(stmt);
                    let group = computed.group_by.to_string();
                    match group.is_empty() {
                        true => items.join(", "),
                        false => format!("{} by {group}", items.join(", ")),
                    }
                }),
                names: &self.output_columns[..self.visible],
                pushed,
                filtered: stmt.where_clause.as_deref(),
                ordered: Executor::ordered_read_column(stmt)
                    .map(|(column, ascending, _)| (column.into(), ascending))
                    .or_else(|| {
                        let (keys, ascending) = Executor::ordered_read_keys(stmt)?;
                        let columns: Vec<&str> = keys.iter().map(|&(c, _)| c).collect();
                        Some((columns.join(", ").into(), ascending))
                    }),
                empty_unless,
                body,
                keyed,
            }),
        )
    }

    /// Reads the statement's rows by its primary key equality, else a unique
    /// index's, else, unless `ordered`, a non-unique index's of the column
    /// alone; skipping `offset` rows and keeping `limit`, for a statement
    /// that asks no block, takes no set and computes no sort or DISTINCT ON
    /// key; a run whose key names no row reads as the plan did
    pub(crate) fn read_by_key(
        &mut self,
        (table, store): (SmartString, &Arc<VersionStore>),
        (schema, token): (CompactArc<Schema>, LayoutToken),
        (offset, limit): (usize, Option<usize>),
        ordered: bool,
    ) {
        // A key read hands its row back without its row id
        if self.where_.narrowing.is_some() || !self.where_.sets.is_empty() || self.where_.widen {
            return;
        }
        #[cfg(feature = "test-failpoints")]
        if crate::test_failpoints::key_reads_off() {
            return;
        }
        let Some(items) = self.output_items() else {
            return;
        };
        // An index read is asked the whole WHERE, its own equality too
        let mut instead = Vec::new();
        let (key, filter, by) = match self.where_.point.clone() {
            Some((key, filter)) => (key, filter, KeyReadBy::Pk),
            None if self.asks_blocks() => return,
            None => {
                let equalities = &self.where_.equalities;
                let unique = equalities
                    .iter()
                    .find(|key| store.has_unique_index_on(key.index))
                    .map(|key| (key, KeyReadBy::Unique));
                let readable = |key: &&PreparedComparison| {
                    store.index_on(key.index).is_some_and(|index| {
                        matches!(
                            index.index_type(),
                            crate::core::IndexType::BTree
                                | crate::core::IndexType::Hash
                                | crate::core::IndexType::Bitmap
                        )
                    })
                };
                let indexed = || {
                    let mut keys = equalities.iter().filter(readable).filter(|_| !ordered);
                    let first = keys.next()?;
                    // Each run reads the key whose index holds the fewest ids
                    instead = keys.cloned().collect();
                    Some((first, KeyReadBy::Index))
                };
                match unique.or_else(indexed) {
                    Some((key, by)) => (key.clone(), Some(self.where_.whole.program.clone()), by),
                    None => return,
                }
            }
        };
        let projection = Projection::of(items);
        let mut steps = SmallVec::new();
        if limit.is_some() || offset > 0 {
            steps.push(Step::Limit);
        }
        steps.push(Step::Project);
        if filter.is_some() {
            steps.push(Step::Filter);
        }
        let otherwise = Box::new(self.plan.take().map_or(Read::Scan(None), |plan| plan.read));
        let projection_binds = projection.binds_params();
        let read = KeyRead {
            key,
            instead,
            otherwise,
            filter,
            whole_row: projection.is_columns_in_order(schema.columns.len()),
            projection,
            projection_binds,
            needed: self.where_.needed.clone(),
            names: CompactArc::clone(&self.output_columns),
            offset,
            limit,
            table,
            schema,
            token,
            store: Arc::downgrade(store),
        };
        self.plan = Some(Plan {
            steps,
            read: match by {
                KeyReadBy::Pk => Read::PkGet(read),
                KeyReadBy::Unique => Read::UniqueGet(read),
                KeyReadBy::Index => Read::IndexGet(read),
            },
        });
    }

    /// [`RowsRead::keeps_no_row`] for a run of this statement
    pub(crate) fn keeps_no_row(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        registry: &FunctionRegistry,
    ) -> bool {
        self.rows_read().keeps_no_row(stmt, ctx, registry)
    }

    /// What a run reads the statement's rows by
    fn rows_read(&self) -> RowsRead<'_> {
        RowsRead {
            where_: &self.where_,
            read: self.plan.as_ref().map(|plan| &plan.read),
            calls: self.calls.as_ref(),
            feed: Some(&self.feed),
            windows: Some(&self.windows),
            windowed: self.windowed,
            constant_where: self.constant_where,
            pruned: None,
            source_values: self.source_values.as_deref(),
            blocks: false,
            distinct_grouped: self.distinct_grouped,
        }
    }

    /// Whether the WHERE holds a constant AND term, which a run asks first
    pub(crate) fn has_constant_where(&self) -> bool {
        self.constant_where
    }

    /// Whether `stmt`'s WHERE holds no subquery and a term that is a
    /// statement constant, with the functions of `registry`
    fn constant_where(stmt: &SelectStatement, registry: &FunctionRegistry) -> bool {
        stmt.where_clause
            .as_deref()
            .is_some_and(|w| !Executor::has_subqueries(w) && has_constant_term(w, registry))
    }

    /// The calls of `written`, a later argument not written as a value kept
    /// as written for each run to read through its held program
    fn held_calls(executor: &Executor, written: &SelectStatement) -> Result<PreparedCalls> {
        let calls = executor.parse_held_aggregations(written)?;
        let arguments = calls
            .iter()
            .map(|call| {
                let written = call.extra_exprs.as_deref().map_or(0, <[Expression]>::len);
                (0..written).map(|_| HeldOnce::new()).collect()
            })
            .collect();
        let alone = (written.group_by.columns.is_empty())
            .then(|| Executor::calls_alone(written, &calls))
            .flatten()
            .map(CompactArc::new);
        Ok(PreparedCalls {
            calls,
            arguments,
            alone,
            places: Shelf::new(),
            projections: Shelf::new(),
        })
    }

    /// `read` under the index read the window rule chooses for `written`'s
    /// window functions over every row, or the source the aggregate rule
    /// picks for its calls, over the indexes of `store`; `blocks` when its
    /// windows ask the statement's blocks
    fn rows_read_plan(
        executor: &Executor,
        written: &SelectStatement,
        (windowed, aggregated, blocks): (bool, bool, bool),
        ctx: &ExecutionContext,
        schema: &Schema,
        store: &VersionStore,
        read: Read,
    ) -> Result<Read> {
        // Window functions over every row read them through an index
        // as the window rule chooses
        let window = (windowed && !aggregated && written.where_clause.is_none())
            .then(|| {
                Executor::window_read(
                    written,
                    schema,
                    |column| store.get_index_by_column(column).is_some(),
                    blocks,
                )
            })
            .flatten();
        let read = match window {
            Some(window) => Read::Window {
                read: window,
                otherwise: Box::new(read),
            },
            None => read,
        };
        if !aggregated {
            return Ok(read);
        }
        // The aggregate's row from where the one rule says, else from the
        // rows the read passes
        let indexed =
            |column: &str| super::planned_aggregate::bounds(store.get_index_by_column(column));
        let classification = get_classification(written);
        let rule = executor.aggregate_read_plan(
            written,
            &classification,
            (ctx, false),
            schema,
            indexed,
        )?;
        Ok(match rule {
            Some(AggregatePlan {
                aggregations,
                read: AggregateRead::Global { source, .. },
                ..
            }) => Read::Aggregated {
                source,
                column: aggregations
                    .first()
                    .map(|agg| SmartString::from(bare_name(&agg.column_lower))),
                otherwise: Box::new(read),
            },
            Some(AggregatePlan {
                read:
                    AggregateRead::Grouped {
                        source,
                        groups,
                        walks,
                    },
                ..
            }) => Read::Grouped {
                source,
                groups: groups
                    .into_iter()
                    .map(|(name, key)| (SmartString::from(name), key))
                    .collect(),
                walks,
                otherwise: Box::new(read),
            },
            None => read,
        })
    }

    /// The key read the plan chose, and what reads it
    pub(crate) fn key_read(&self) -> Option<(&KeyRead, KeyReadBy)> {
        match self.plan.as_ref().map(|plan| &plan.read) {
            Some(Read::PkGet(read)) => Some((read, KeyReadBy::Pk)),
            Some(Read::UniqueGet(read)) => Some((read, KeyReadBy::Unique)),
            Some(Read::IndexGet(read)) => Some((read, KeyReadBy::Index)),
            _ => None,
        }
    }

    /// Whether a run may answer before it opens the statement's snapshot:
    /// by its key read, or from the count or bound the table keeps
    pub(crate) fn answers_first(&self) -> bool {
        self.key_read().is_some() || self.quiet.is_some()
    }

    /// Whether a run asks a block: a subquery, a run slot or a read ahead
    fn asks_blocks(&self) -> bool {
        !self.blocks.subqueries.is_empty()
            || !self.blocks.run_slots.is_empty()
            || !self.ahead.is_empty()
    }

    /// The output as items of the shared projection, for a statement that
    /// asks no block and computes no sort or DISTINCT ON key
    fn output_items(&self) -> Option<Vec<Item>> {
        if self.asks_blocks() {
            return None;
        }
        let items = self
            .projection
            .outputs
            .iter()
            .map(|output| match output {
                Output::Column(index) => Some(Item::Column(*index)),
                Output::Program(computed) => Some(computed.item.clone()),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()?;
        (items.len() == self.visible).then_some(items)
    }
}

/// A subquery over one table, prepared as its own scope: every value it
/// reads from an enclosing scope becomes a parameter slot, filled per call
/// by a hole program over the row it runs for
#[derive(Debug)]
struct PreparedSubquery {
    /// The inner table's name as the catalog knows it; None without FROM
    table: Option<SmartString>,
    /// A FROM that is no table: its rows, read once per run
    source: Option<BlockSource>,
    column_indices: Vec<usize>,
    /// Whether the table's rows carry their row ids past their columns
    widen: bool,
    /// The table's schema the programs read positions of
    schema: CompactArc<Schema>,
    /// The WHERE's conjuncts the scan can take
    pushdown: Vec<PreparedComparison>,
    /// Every conjunct is one the scan takes: a call that pushes them all
    /// has the scan's answer, as the general path does, and skips the filter
    pushed_whole: bool,
    /// The pushed equality on the table's primary key, by its position in
    /// `pushdown`: a call reads the row its key names instead of scanning
    point: Option<usize>,
    /// An EXISTS block's correlation equalities, which pick its candidate rows
    candidates: Option<SharedProgram>,
    /// The WHERE; for an EXISTS block, what of it the candidates leave
    filter: Option<SharedProgram>,
    /// An EXISTS block's `filter` by conjunct, with the slots each reads:
    /// asked in its place when a slot's value raised an error
    rest: Vec<(SharedProgram, SmallVec<[usize; 2]>)>,
    /// The slots its own programs read; a scalar block raises a failed one
    reads: SmallVec<[usize; 2]>,
    answer: Answer,
    /// A block that aggregates: its answer reads the slot rows of its groups
    grouping: Option<Box<Grouping>>,
    /// A LIMIT or OFFSET, which choose the rows the block answers from
    order: Option<Box<BlockOrder>>,
    /// The subquery whose row this one runs for; None for the statement's row
    parent: Option<u16>,
    /// What fills each slot from the parent's row, including values a
    /// deeper subquery reads from it; empty for the statement's own blocks,
    /// whose holes its `HoleSet` keeps
    holes: Vec<(usize, Hole)>,
    /// A join statement's own block's holes as written, compiled again for
    /// each layout of the row its sites run over
    hole_exprs: Vec<(usize, Expression)>,
    /// A grouped statement's own block's holes as the block wrote them,
    /// which choose between group items holding one column
    hole_written: Vec<(usize, Expression)>,
    runs: BlockRuns,
    /// Whether a run draws a new value, itself or in a block it runs again
    draws: bool,
}

/// What reads a block's cut rows, which decides how many it needs
#[derive(Clone, Copy)]
enum CutReader {
    /// Needs the first row alone
    Exists,
    /// A second row fails it, so a cut with neither LIMIT nor order stops
    /// there, as the block without an OFFSET does
    Scalar,
    /// Needs every row
    Members,
}

/// A block's LIMIT and OFFSET over the rows its WHERE passes, in the order
/// of its ORDER BY; an EXISTS keeps no keys, its answer the count alone
#[derive(Debug)]
struct BlockOrder {
    /// Bound WHERE terms for a table function's per-call range hint
    function_filter: Option<Box<Expression>>,
    /// Each key over the block's row, its direction and its NULLS clause;
    /// no program for a key that is the SELECT item, whose value it keeps
    keys: Vec<(Option<SharedProgram>, bool, Option<bool>)>,
    /// The first key that is the SELECT item, which the answer reads
    item: Option<usize>,
    /// For each of a row's values, the key that is it, which the member
    /// reads; empty for a single item
    values: Vec<Option<usize>>,
    /// A row's key that names a value again, and the key that computed it
    repeats: Vec<(usize, usize)>,
    /// The DISTINCT ON keys over the block's row: the first row in order of
    /// each of their values is kept, before the OFFSET
    distinct: Vec<SharedProgram>,
    limit: Option<SharedProgram>,
    offset: Option<SharedProgram>,
    /// The table column that is the one key, as it stands: a call whose
    /// pushed conditions are its whole WHERE reads its first rows in that
    /// column's order from the table's top-k read, as the statement does
    column: Option<usize>,
}

impl BlockOrder {
    /// The order of two rows' key values
    fn compare(&self, a: &[Value], b: &[Value]) -> std::cmp::Ordering {
        self.keys
            .iter()
            .zip(a.iter().zip(b))
            .map(|((_, ascending, nulls), (a, b))| {
                crate::core::value::compare_order_key(Some(a), Some(b), *ascending, *nulls)
            })
            .find(|ordering| ordering.is_ne())
            .unwrap_or(std::cmp::Ordering::Equal)
    }
}

/// A row a block's LIMIT may keep: by its keys, then by its row id
struct HeldRow<'o> {
    keys: SmallVec<[Value; 2]>,
    tie: i64,
    row: Row,
    order: &'o BlockOrder,
}

impl Ord for HeldRow<'_> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.order
            .compare(&self.keys, &other.keys)
            .then(self.tie.cmp(&other.tie))
    }
}

impl PartialOrd for HeldRow<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for HeldRow<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for HeldRow<'_> {}

impl PreparedBlocks {
    /// One line for each block, labelled `label` and its number counted on
    /// from `first`; a block run as a statement lists that statement's blocks
    /// under it, labelled by its own number
    fn explain(&self, prefix: &str, (label, first): (&str, usize), lines: &mut Vec<String>) {
        for (at, sq) in self.subqueries.iter().enumerate() {
            let number = format!("{label}{}", first + at + 1);
            lines.push(format!("{prefix}{number}: {}", sq.explain(label, first)));
            let (inner, label) = (format!("{prefix}  "), format!("{number}."));
            let mut next = 0;
            for run in sq.statement_runs() {
                next = held_blocks(&run.compiled, (&inner, &label), next, lines);
            }
        }
    }
}

/// The lines of the blocks the plan `plan` holds, under a heading; none for
/// a plan holding no block
pub(crate) fn explain_held_blocks(plan: &NestedPlan, indent: usize) -> Vec<String> {
    let mut lines = Vec::new();
    held_blocks(plan, (&"  ".repeat(indent + 1), ""), 0, &mut lines);
    if !lines.is_empty() {
        lines.insert(0, format!("{}Subqueries:", "  ".repeat(indent)));
    }
    lines
}

/// The lines of the blocks `plan` and every plan a run made in it hold (a
/// derived FROM's, a set operation branch's, a CTE's, a join side's, the
/// LIMIT's and OFFSET's), numbered on from `first`; the number after the last
fn held_blocks(
    plan: &NestedPlan,
    (prefix, label): (&str, &str),
    first: usize,
    lines: &mut Vec<String>,
) -> usize {
    let mut next = first;
    let mut list = |blocks: &PreparedBlocks, lines: &mut Vec<String>| {
        blocks.explain(prefix, (label, next), lines);
        next += blocks.subqueries.len();
    };
    let held = Some(plan.slot().read());
    let mut sides: SmallVec<[&NestedPlan; 2]> = SmallVec::new();
    match held.as_deref() {
        Some(CompiledExecution::PreparedSelect(p)) => list(&p.blocks, lines),
        Some(CompiledExecution::PreparedGrouped(p)) => list(&p.blocks, lines),
        Some(CompiledExecution::PreparedDml(p)) => list(&p.blocks, lines),
        Some(CompiledExecution::PreparedJoin(p)) => {
            let (join, grouped) = p.held_blocks();
            if let Some(join) = join {
                list(&join.blocks, lines);
            }
            if let Some(grouped) = grouped.as_deref().and_then(Option::as_ref) {
                list(&grouped.blocks, lines);
            }
            sides.extend([p.side_plan(0), p.side_plan(1)]);
            sides.extend([p.bare_side_plan(0), p.bare_side_plan(1)]);
        }
        _ => {}
    }
    for nested in sides.into_iter().chain(plan.made()) {
        next = held_blocks(nested, (prefix, label), next, lines);
    }
    next
}

impl PreparedSubquery {
    /// Reads no enclosing scope: its value is computed once per run
    fn uncorrelated(&self) -> bool {
        self.runs == BlockRuns::Once
    }

    /// The statements the block runs whose plans hold blocks of their own:
    /// its own, an uncorrelated grouped one's, a derived table's
    fn statement_runs(&self) -> impl Iterator<Item = &StatementRun> {
        let own = match &self.answer {
            Answer::Statement(_, block) => Some(&block.run),
            _ => None,
        };
        let grouped = self.grouping.as_ref().and_then(|g| g.statement.as_deref());
        let derived = match &self.source {
            Some(BlockSource::Derived(run)) => Some(&**run),
            _ => None,
        };
        [own, grouped, derived].into_iter().flatten()
    }

    /// What the block tests, what it reads and how its nodes answer a call;
    /// its statement's blocks are labelled `label` and numbered from `first` + 1
    fn explain(&self, label: &str, first: usize) -> String {
        let member = |test: &MemberTest| match test {
            MemberTest::In => "IN",
            MemberTest::Quantified(_, true) => "ALL",
            MemberTest::Quantified(_, false) => "ANY",
            MemberTest::One(_) => "row comparison",
        };
        let (test, kept) = match &self.answer {
            Answer::Value(_, kept) => ("scalar", kept),
            Answer::Exists(kept) => ("EXISTS", kept),
            Answer::Members(kept, members) => (member(&members.test), kept),
            Answer::Statement(kept, block) => match &block.form {
                StatementForm::Value => ("scalar", kept),
                StatementForm::Exists => ("EXISTS", kept),
                StatementForm::Members(_, test) => (member(test), kept),
            },
        };
        let over = match (&self.answer, &self.source, &self.table) {
            (Answer::Statement(..), ..) => "a statement".to_string(),
            (_, Some(BlockSource::View(name, ..) | BlockSource::Cte(name)), _) => name.to_string(),
            (_, Some(BlockSource::Derived(..)), _) => "a derived table".to_string(),
            (_, Some(BlockSource::Values(..)), _) => "VALUES".to_string(),
            (_, Some(BlockSource::AsOf(name, _)), _) => format!("{name} AS OF"),
            (_, Some(BlockSource::Function(..)), _) => "a table function".to_string(),
            (_, None, Some(table)) => table.to_string(),
            (_, None, None) => "no table".to_string(),
        };
        let runs = match (self.runs, self.parent) {
            (BlockRuns::Once, _) => return format!("{test} over {over}, once per run"),
            (BlockRuns::PerParentRow, Some(parent)) => {
                let parent = first + usize::from(parent) + 1;
                return format!("{test} over {over}, once per row of {label}{parent}");
            }
            _ => "per call",
        };
        if matches!(self.answer, Answer::Statement(..)) {
            return format!("{test} over {over}, {runs}");
        }
        let column = |at: usize| self.schema.columns.get(at).map_or("", |c| c.name.as_str());
        let call = match (self.grouping.as_deref().map(|g| g.read), &self.pushdown[..]) {
            (Some(CallRead::CountByIndex), [equality]) => {
                format!(
                    "the count the index on {} holds, else a scan",
                    equality.column
                )
            }
            _ if self.point.is_some() => "the row its key names".to_string(),
            (_, []) => "a scan".to_string(),
            _ => match self.order.as_deref().and_then(|order| order.column) {
                Some(at) if self.pushed_whole => format!(
                    "its pushed conditions, the first rows by {} where the table reads them in that order",
                    column(at)
                ),
                _ => "its pushed conditions".to_string(),
            },
        };
        let keyed = kept
            .keyed
            .as_ref()
            .or(self.grouping.as_deref().and_then(|g| g.keyed.as_ref()));
        let read = match keyed {
            None => call,
            Some(plan) => format!(
                "a keyed set, or where the index on {} makes probing cheaper: {call}",
                plan.keys.first().map_or("", |key| column(key.0))
            ),
        };
        format!("{test} over {over}, {runs}: {read}")
    }

    /// The test an uncorrelated block's members answer, read once per run
    /// as a set: of a block over one source, or of one run as a statement
    fn member_set_test(&self) -> Option<MemberTest> {
        if !self.uncorrelated() {
            return None;
        }
        match &self.answer {
            Answer::Members(_, members) => Some(members.test),
            Answer::Statement(_, block) => match block.form {
                StatementForm::Members(_, test) => Some(test),
                _ => None,
            },
            _ => None,
        }
    }

    /// How many values a member of the block holds: one, or a row's
    fn member_width(&self) -> usize {
        match &self.answer {
            Answer::Members(_, members) => members.width(),
            Answer::Statement(_, block) => block.width,
            _ => 1,
        }
    }
}

/// What a block reads in place of a table, materialized once per run
/// before the statement's rows, as the statement's own source is
#[derive(Debug)]
enum BlockSource {
    /// A view, with the query its columns were named for
    View(SmartString, String),
    /// A derived table that reads no enclosing scope
    Derived(Box<StatementRun>),
    Cte(SmartString),
    /// A VALUES list, with its rows compiled or the error compiling them
    /// raises when the block reads them
    Values(
        Box<ValuesTableSource>,
        std::result::Result<SourcePrograms, Error>,
    ),
    /// A table read AS OF
    AsOf(SmartString, Box<AsOfClause>),
    /// A table function, with the WHERE's conjuncts that narrow its range
    Function(Box<FunctionTableSource>, Option<Box<Expression>>),
}

impl BlockSource {
    /// Whether its rows are read when a call first needs them, not when the
    /// run opens: a CTE's are there already
    fn lazy(&self) -> bool {
        !matches!(self, Self::Cte(_))
    }
}

/// A source a block's FROM names and its columns
type NamedSource = (BlockSource, Vec<String>);

/// How a join side read as rows is read when its blocks ask all of its
/// conditions
#[derive(Debug)]
enum SideSource {
    /// Whole from its source, with the columns it was prepared over
    Rows(BlockSource, CompactArc<Schema>),
    /// As the general path streams a view's or a derived table's rows, so a
    /// join that stops early reads no more of them
    Stream,
}

/// How a join reads one of its sides, with the conditions on it alone as
/// that read asks them
#[derive(Debug)]
enum SideReading {
    /// Scanned as a table, TRUE for one without conditions
    Table(PreparedWhere),
    /// Read whole as rows, with those of its conditions the read asks
    Rows(Option<PreparedWhere>),
}

/// How a FROM entry other than a join is read, by a block or as a join's side
enum FromEntry {
    /// A table, by its name, the name its scope bears and its schema
    Table(SmartString, SmartString, CompactArc<Schema>),
    /// A source read once per run, under its name when it has one, with its
    /// columns
    Source(Option<SmartString>, BlockSource, Vec<String>),
    /// One whose values read an enclosing scope, which runs as a statement
    Statement,
}

#[derive(Debug, Clone, Copy)]
struct Narrowing {
    /// The block's id
    id: u16,
    /// The statement column its key is
    column: usize,
    /// It is the whole WHERE
    whole: bool,
    /// NOT EXISTS or NOT IN: the rows its keys do not name
    negated: bool,
    /// An uncorrelated `column IN (b)`, whose members are the keys
    members: bool,
}

/// One key's members as read, and the first error one of its candidates raised
type MemberGroup = (Vec<Value>, Option<Error>);

/// An error a candidate raised, kept until no candidate settles the answer;
/// a cancel ends the statement and is raised at once, so no answer kept
/// across statements holds it
fn deferred(e: Error) -> Result<Error> {
    match e {
        Error::QueryCancelled => Err(e),
        other => Ok(other),
    }
}

/// Slots whose value raised an error, each with its error
type FailedSlots = SmallVec<[(usize, Error); 1]>;

/// One slot's value over the row a subquery runs for
#[derive(Debug)]
enum Hole {
    /// A column of that row, copied without a program
    Column(usize),
    /// A column of the second row of a pair, copied without a program
    Column2(usize),
    Program(SharedProgram),
}

impl Hole {
    fn value(&self, vm: &mut ExprVM, row: &Row, ctx: &ExecuteContext) -> Result<Value> {
        match self {
            Hole::Column(index) => Ok(row.get(*index).cloned().unwrap_or_else(Value::null_unknown)),
            Hole::Column2(index) => Ok(ctx
                .row2
                .and_then(|row| row.get(*index))
                .cloned()
                .unwrap_or_else(Value::null_unknown)),
            Hole::Program(program) => vm.execute(program, ctx),
        }
    }
}

/// What fills the slots of the statement's own blocks from the row its
/// programs run over, by block id; a nested block's holes are its own
#[derive(Debug, Default)]
pub(crate) struct HoleSet {
    holes: Vec<Vec<(usize, Hole)>>,
}

/// What a subquery block answers
#[derive(Debug)]
enum Answer {
    /// Its one row's SELECT expression, NULL for no row
    Value(SharedProgram, Kept),
    /// Whether a candidate row passes its WHERE
    Exists(Kept),
    /// A value tested against the SELECT expression of its candidates
    Members(Kept, Members),
    /// The block run as a statement of its own for each call
    Statement(Kept, Box<StatementBlock>),
}

/// A block whose derived table reads an enclosing scope: the block with
/// each name bound beyond it reading a slot, and what it answers
#[derive(Debug)]
struct StatementBlock {
    run: StatementRun,
    form: StatementForm,
    /// Runs as a statement solely to reuse the value of a volatile item
    volatile_key: bool,
    /// The error binding its clauses raised when prepared, which a run
    /// that skips them for a zero LIMIT raises in its place
    unbound: Option<Error>,
    /// Whether it computes a window function
    windowed: bool,
    /// The values each of its rows gives, its stars counted; 0 for an EXISTS
    width: usize,
}

#[derive(Debug, Clone, Copy)]
enum StatementForm {
    Value,
    Exists,
    /// The tested value's column type and the test
    Members(Option<DataType>, MemberTest),
}

/// How a block that aggregates feeds each candidate row to its group. A
/// slot row holds the GROUP BY items, then one value per distinct call
struct Grouping {
    aggregations: Vec<SqlAggregateFunction>,
    calls: Vec<CallTemplate>,
    inputs: Vec<CallInputs>,
    /// Each call's own column; None for COUNT(*) and an argument program
    columns: Vec<Option<usize>>,
    /// The GROUP BY items over the candidate row
    items: Vec<Hole>,
    /// Over a slot row
    having: Option<SharedProgram>,
    /// Each call whose extra arguments are not all literals, by index, with
    /// each one's program over the block's slots, read once per call
    extra: Vec<(usize, Vec<SharedProgram>)>,
    /// The groups of every key read in one pass, for a block that reads
    /// its parent only through key equalities
    keyed: Option<KeyedPlan>,
    /// An uncorrelated block without subqueries, as written: run once as a
    /// statement, so every aggregate path the general path admits answers it
    statement: Option<Box<StatementRun>>,
    read: CallRead,
}

/// A block run as a statement of its own, with the plan its runs keep, as
/// a cached statement keeps its own
struct StatementRun {
    statement: SelectStatement,
    classification: std::sync::OnceLock<Arc<super::query_classification::QueryClassification>>,
    compiled: NestedPlan,
}

impl std::fmt::Debug for StatementRun {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StatementRun")
            .field("statement", &self.statement.to_string())
            .finish_non_exhaustive()
    }
}

impl std::fmt::Debug for Grouping {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Grouping")
            .field("aggregations", &self.aggregations)
            .field("columns", &self.columns)
            .field("items", &self.items)
            .field("having", &self.having)
            .field("keyed", &self.keyed)
            .field("statement", &self.statement.is_some())
            .finish()
    }
}

impl Grouping {
    /// No groups yet, for keys of `prefix` key columns before the items;
    /// without either, the one group there with no rows. The extra arguments
    /// that are not literals are read for the call `call` runs over, an
    /// error read as NULL and kept for the first group, as a statement's are
    fn groups(
        &self,
        prefix: usize,
        mut call: Option<(&mut ExprVM, &ExecuteContext, &FunctionRegistry)>,
    ) -> Result<GroupedAggregates> {
        let mut calls = Vec::with_capacity(self.calls.len());
        for (i, template) in self.calls.iter().enumerate() {
            let extra = self.extra.iter().find(|(at, _)| *at == i);
            let (Some((vm, exec, registry)), Some((_, programs))) = (call.as_mut(), extra) else {
                calls.push(template.duplicate());
                continue;
            };
            let mut failed = None;
            let values: SmallVec<[Value; 1]> = programs
                .iter()
                .map(|program| {
                    vm.execute(program, exec).unwrap_or_else(|error| {
                        failed.get_or_insert(error);
                        Value::null_unknown()
                    })
                })
                .collect();
            calls.push(self.aggregations[i].template_reading(registry, &values, failed)?);
        }
        Ok(match prefix + self.items.len() {
            0 => GroupedAggregates::global(calls),
            width => GroupedAggregates::new(calls, width),
        })
    }

    /// Feeds `row` to the runs of every call in `group`
    fn feed(
        &self,
        groups: &mut GroupedAggregates,
        group: usize,
        row: &Row,
        exec: &ExecuteContext,
        vm: &mut Option<ExprVM>,
    ) -> Result<()> {
        for (i, run) in groups.aggregates(group).iter_mut().enumerate() {
            let column = match self.columns[i] {
                Some(column) => row.get(column),
                None => Some(&COUNT_STAR),
            };
            self.inputs[i].feed(run, column, vm, exec, &self.aggregations[i])?;
        }
        Ok(())
    }
}

/// How one run reads a candidate's group key: key columns, then the
/// items; borrowed from the row when every part is a column
struct KeyReader {
    columns: Option<Vec<usize>>,
    prefix: Vec<usize>,
    values: Vec<Value>,
}

impl KeyReader {
    fn new(grouping: &Grouping, prefix: Vec<usize>) -> Self {
        let columns = grouping
            .items
            .iter()
            .map(|item| match item {
                Hole::Column(column) => Some(*column),
                Hole::Column2(_) | Hole::Program(_) => None,
            })
            .collect::<Option<Vec<_>>>()
            .map(|items| prefix.iter().copied().chain(items).collect());
        Self {
            columns,
            prefix,
            values: Vec::new(),
        }
    }

    /// The group of `row`, made at its first row
    fn group(
        &mut self,
        grouping: &Grouping,
        groups: &mut GroupedAggregates,
        row: &Row,
        vm: &mut ExprVM,
        exec: &ExecuteContext,
    ) -> Result<Option<usize>> {
        if let Some(columns) = &self.columns {
            return Ok(groups.group(&ColumnsKey {
                values: row.as_slice(),
                columns,
            }));
        }
        self.values.clear();
        for column in &self.prefix {
            self.values.push(
                row.get(*column)
                    .cloned()
                    .unwrap_or_else(Value::null_unknown),
            );
        }
        for item in &grouping.items {
            self.values.push(item.value(vm, row, exec)?);
        }
        Ok(groups.group(self.values.as_slice()))
    }
}

/// A keyed grouped block's slot rows by key, read in one pass. A key no
/// candidate has, or a NULL one, reads `missing`: without GROUP BY, the
/// one row of no input
struct GroupedKeys {
    groups: KeyMap<SmallVec<[Value; 1]>, Result<Vec<Row>>>,
    missing: Vec<Row>,
}

/// The test a value block answers
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MemberTest {
    In,
    /// The operator, and whether it is ALL
    Quantified(CompareOp, bool),
    /// A row compared with the block's one row, `(a, b) = (SELECT x, y ..)`
    One(RowComparison),
}

impl MemberTest {
    /// The answer one member settles: TRUE for IN and ANY, FALSE for ALL
    fn decides(self) -> bool {
        !matches!(self, MemberTest::Quantified(_, true))
    }
}

/// A value block's members: its SELECT expression, read as the tested
/// value's column type when that value is a column
#[derive(Debug)]
struct Members {
    projection: SharedProgram,
    /// A row's values after the first, which `projection` reads
    rest: Vec<SharedProgram>,
    read_as: Option<DataType>,
    test: MemberTest,
}

impl Members {
    /// The values a member holds: one, or a row's
    fn width(&self) -> usize {
        1 + self.rest.len()
    }

    /// A value of the SELECT expression as the tested value's column reads it
    fn read(&self, value: Value) -> Value {
        match self.read_as {
            Some(column_type) => read_as_column(column_type, value),
            None => value,
        }
    }
}

/// What a block is prepared to answer
#[derive(Clone, Copy)]
enum Form<'a> {
    Scalar,
    Exists(&'a ExistsExpression),
    Members {
        block: &'a SelectStatement,
        read_as: Option<DataType>,
        test: MemberTest,
        /// The values of the row a member is compared with
        width: usize,
    },
}

impl Form<'_> {
    /// The values the block selects where it stands; None for an EXISTS,
    /// which may select anything
    fn width(&self) -> Option<usize> {
        match self {
            Form::Scalar => Some(1),
            Form::Exists(_) => None,
            Form::Members { width, .. } => Some(*width),
        }
    }
}

/// What an EXISTS or value block needs beyond its probe
#[derive(Debug)]
struct Kept {
    /// The block as written: what a result kept across statements is of
    identity: Arc<Expression>,
    identity_key: ExprKey,
    /// The enclosing scopes' names, columns and types, which decide what
    /// each name of the block binds to
    scopes: Arc<str>,
    /// Every table the block and the blocks in it read
    tables: Vec<SmartString>,
    /// It or a block in it reads a source no stamp checks: never kept
    reads_source: bool,
    /// The statement parameters the block and the blocks in it read, by
    /// position, which its answer depends on; None when it reads another slot
    params: Option<Arc<[usize]>>,
    /// Its candidates grouped by key once per run, when that answers as the probe
    keyed: Option<KeyedPlan>,
}

/// An EXISTS block that reads its parent only through `own column =
/// parent column` equalities of one type a hash tells apart
#[derive(Debug)]
struct KeyedPlan {
    /// Each key's own column, the slot its parent value fills, and the
    /// parent's column that value is
    keys: Vec<(usize, usize, usize)>,
    /// The comparisons of what the keys leave of the WHERE that the scan takes
    pushdown: Vec<PreparedComparison>,
    pushed_whole: bool,
    /// A parent column has no type: a call whose key value is not of its
    /// own column's type is asked without the keys
    checked: bool,
}

impl KeyedPlan {
    /// Whether the WHERE asks more than the keys
    fn asks_more(&self) -> bool {
        !self.pushdown.is_empty() || !self.pushed_whole
    }
}

/// `column operator value` with the column resolved at preparation; only
/// the value is bound per call
#[derive(Debug, Clone)]
pub struct PreparedComparison {
    column: SmartString,
    index: usize,
    data_type: DataType,
    operator: Operator,
    value: PreparedValue,
}

#[derive(Debug, Clone)]
enum PreparedValue {
    Const(Value),
    /// A parameter or a slot, zero-based
    Slot(usize),
}

impl PreparedComparison {
    /// The conjunct as `own column operator value`, when it is one
    fn from_conjunct(conjunct: &Expression, schema: &Schema) -> Option<Self> {
        let Expression::Infix(infix) = conjunct else {
            return None;
        };
        let operator = infix_to_operator(infix.op_type)?;
        for (column, value, operator) in [
            (&infix.left, &infix.right, operator),
            (&infix.right, &infix.left, flip_operator(operator)),
        ] {
            let Some(column) = bound_column(column) else {
                continue;
            };
            let value = match value.as_ref() {
                Expression::Parameter(p) if p.index > 0 => PreparedValue::Slot(p.index - 1),
                other => PreparedValue::Const(extract_literal_value(other)?),
            };
            let read = schema.columns.get(column)?;
            if !scan_compares(read.data_type) {
                return None;
            }
            return Some(Self {
                column: SmartString::new(&read.name),
                index: column,
                data_type: read.data_type,
                operator,
                value,
            });
        }
        None
    }

    /// Whether it is `column = value` on the column at `index`
    pub(crate) fn equates(&self, index: usize) -> bool {
        self.index == index && self.operator == Operator::Eq
    }

    /// The position of the column compared
    pub(crate) fn column(&self) -> usize {
        self.index
    }

    /// The integer this call compares against, by [`Self::value`]'s rule;
    /// an integer is read as it is
    pub(crate) fn integer(&self, params: &[Value]) -> Option<i64> {
        let value = match &self.value {
            PreparedValue::Const(value) => value,
            PreparedValue::Slot(slot) => params.get(*slot)?,
        };
        match value {
            Value::Integer(key) => Some(*key),
            _ => match self.value(params)? {
                Value::Integer(key) => Some(key),
                _ => None,
            },
        }
    }

    /// The comparison as EXPLAIN shows it
    pub(crate) fn describe(&self) -> String {
        match &self.value {
            PreparedValue::Const(value) => {
                format!("{} = {}", self.column, value_to_expression(value))
            }
            PreparedValue::Slot(slot) => format!("{} = ${}", self.column, slot + 1),
        }
    }

    /// The value this call compares against, as the scan reads it, or
    /// None when the scan cannot read it by the comparison's own rule
    pub(crate) fn value(&self, params: &[Value]) -> Option<Value> {
        let value = match &self.value {
            PreparedValue::Const(value) => value.clone(),
            PreparedValue::Slot(slot) => params.get(*slot)?.clone(),
        };
        coerce_constant(Some(self.data_type), value)
    }

    /// Whether the value compared with is NULL, which equals no row
    pub(crate) fn compares_null(&self, params: &[Value]) -> bool {
        match &self.value {
            PreparedValue::Const(value) => value.is_null(),
            PreparedValue::Slot(slot) => params.get(*slot).is_some_and(Value::is_null),
        }
    }
}

/// What a planned key read reads its rows by
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KeyReadBy {
    Pk,
    Unique,
    /// A non-unique index of the key's column alone
    Index,
}

/// Every path that reads a statement's rows by the keys or row ids it
/// names instead of a scan. Each notes, under test-failpoints, that it read
/// them, for the equivalence test against recorded answers, and for an
/// EXPLAIN ANALYZE run
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KeyReadPath {
    /// A planned statement's row read by its primary key
    PkGet,
    /// A planned statement's row read by a unique index
    UniqueGet,
    /// The rows an IN list on the primary key names, read by its members
    KeyMembers,
    /// The rows a WHERE names by `_rowid_`, read by their ids
    RowIds,
    /// A subquery block's row read by its primary key equality, as rows
    BlockPointRows,
    /// A subquery block's row read by its primary key equality, as a value
    BlockPointValue,
    /// A planned statement's rows read by a non-unique index
    IndexGet,
}

impl KeyReadPath {
    #[inline]
    pub(crate) fn taken(self) {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::key_read_path_taken(self as usize);
        super::path_trace::note("key_read", self.name());
    }

    pub(crate) const fn name(self) -> &'static str {
        match self {
            KeyReadPath::PkGet => "pk_get",
            KeyReadPath::UniqueGet => "unique_get",
            KeyReadPath::KeyMembers => "key_members",
            KeyReadPath::RowIds => "row_ids",
            KeyReadPath::BlockPointRows => "block_point_rows",
            KeyReadPath::BlockPointValue => "block_point_value",
            KeyReadPath::IndexGet => "index_get",
        }
    }
}

/// Every read a statement's scan takes of its table, and the thread pool
/// judging its WHERE on the rows read. Each notes, under test-failpoints,
/// that it read them, for the equivalence test against recorded answers,
/// and for an EXPLAIN ANALYZE run
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ScanPath {
    /// Every row of the table's in-memory store, as the store read them
    Seq,
    /// The rows the keys or an index plan name, where the store took the plan
    Index,
    /// The rows read judged by the WHERE on the thread pool
    #[cfg_attr(not(feature = "parallel"), allow(dead_code))]
    ParallelFilter,
    /// The rows an index plan names, each read as the reader asks for it
    IndexStreamed,
    /// The rows of an index's range walked in chunks until a LIMIT is read
    IndexWalked,
}

impl ScanPath {
    #[inline]
    pub(crate) fn taken(self) {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::scan_path_taken(self as usize);
        super::path_trace::note("scan", self.name());
    }

    pub(crate) const fn name(self) -> &'static str {
        match self {
            ScanPath::Seq => "seq",
            ScanPath::Index => "index",
            ScanPath::ParallelFilter => "parallel_filter",
            ScanPath::IndexStreamed => "index_streamed",
            ScanPath::IndexWalked => "index_walked",
        }
    }
}

#[cfg(any(test, feature = "test-failpoints"))]
impl ScanPath {
    pub(crate) const ALL: [ScanPath; 5] = [
        ScanPath::Seq,
        ScanPath::Index,
        ScanPath::ParallelFilter,
        ScanPath::IndexStreamed,
        ScanPath::IndexWalked,
    ];
}

#[cfg(any(test, feature = "test-failpoints"))]
impl KeyReadPath {
    pub(crate) const ALL: [KeyReadPath; 7] = [
        KeyReadPath::PkGet,
        KeyReadPath::UniqueGet,
        KeyReadPath::KeyMembers,
        KeyReadPath::RowIds,
        KeyReadPath::BlockPointRows,
        KeyReadPath::BlockPointValue,
        KeyReadPath::IndexGet,
    ];
}

/// The rows the members of `filter`'s IN list name, read by the members:
/// on the primary key, up to `target` when the list is the whole filter;
/// on another column, under no LIMIT, by the candidates of a table that
/// keeps rows outside its index. None when no list is read so
fn member_rows(
    table: &dyn Table,
    filter: Option<&dyn StorageExpr>,
    limited: bool,
    target: Option<usize>,
    deadline: Deadline,
) -> Result<Option<RowVec>> {
    let Some(filter) = filter else {
        return Ok(None);
    };
    let schema = table.schema();
    let mut scope = SmallVec::new();
    index_plan::conjuncts(filter, schema, &mut scope);
    let Some((list, column)) = scope.iter().find_map(|c| {
        let list = c.as_any().downcast_ref::<InListExpr>()?;
        (!list.is_not()).then_some((list, list.get_column_name()?))
    }) else {
        return Ok(None);
    };
    let pk = schema.pk_column_index().map(|pk| &schema.columns[pk]);
    match pk.filter(|pk| eq_names(&pk.name, column)) {
        Some(pk) => {
            let rows = Executor::rows_of_members(
                table,
                &pk.name_lower,
                list.get_values().iter(),
                target.is_some(),
                target.filter(|_| scope.len() == 1),
                deadline,
            )?;
            if rows.is_some() {
                KeyReadPath::KeyMembers.taken();
            }
            Ok(rows)
        }
        None if !limited && Executor::in_members_eligible(table, column) => {
            Executor::in_member_rows(
                table,
                column,
                list.get_values().to_vec(),
                || Ok(None),
                false,
                deadline,
            )
        }
        None => Ok(None),
    }
}

/// The first primary key `filter`'s lower bounds on the key let through,
/// Some(None) when none can pass; None when a conjunct is another
/// comparison or bounds by a value that is not an integer
fn keyset_start(schema: &Schema, filter: Option<&dyn StorageExpr>) -> Option<Option<i64>> {
    let pk = &schema.columns[schema.pk_column_index()?];
    let mut scope = SmallVec::new();
    index_plan::conjuncts(filter?, schema, &mut scope);
    let mut start = i64::MIN;
    for conjunct in scope {
        let (column, operator, Value::Integer(bound)) = conjunct.get_comparison_info()? else {
            return None;
        };
        if !eq_names(column, &pk.name) {
            return None;
        }
        let first = match operator {
            Operator::Gte => *bound,
            Operator::Gt => match bound.checked_add(1) {
                Some(first) => first,
                None => return Some(None),
            },
            _ => return None,
        };
        start = start.max(first);
    }
    Some(Some(start))
}

/// A statement's pushed conjuncts as comparisons, in the AND tree that
/// `try_pushdown` builds from them, when every one is a comparison
#[derive(Debug)]
enum PreparedPush {
    Comparison(PreparedComparison),
    And(Box<PreparedPush>, Box<PreparedPush>),
}

impl PreparedPush {
    fn of(expr: &Expression, schema: &Schema) -> Option<Self> {
        match expr {
            Expression::Infix(infix) if infix.op_type == InfixOperator::And => Some(Self::And(
                Box::new(Self::of(&infix.left, schema)?),
                Box::new(Self::of(&infix.right, schema)?),
            )),
            _ => PreparedComparison::from_conjunct(expr, schema).map(Self::Comparison),
        }
    }

    /// The scan's filter for a run with `params`, as `try_pushdown` builds
    /// it; None when a value is not read as its column's type
    fn storage(&self, params: &[Value]) -> Option<Box<dyn StorageExpr>> {
        Some(match self {
            Self::Comparison(c) => Box::new(
                ComparisonExpr::new(c.column.clone(), c.operator, c.value(params)?)
                    .with_column_index(c.index),
            ),
            Self::And(left, right) => Box::new(AndExpr::new(vec![
                left.storage(params)?,
                right.storage(params)?,
            ])),
        })
    }
}

/// A subquery's pushed comparisons bound for one call: built on its first
/// call, then given each later call's values in place
enum BoundPushdown {
    One(ComparisonExpr),
    All(AndExpr),
}

impl BoundPushdown {
    /// `bound` holding `values` for `pushdown`
    fn bind(pushdown: &[PreparedComparison], bound: &mut Option<Self>, values: Vec<Value>) {
        match (pushdown, bound.as_mut()) {
            (_, Some(BoundPushdown::One(expr))) => {
                for value in values {
                    expr.set_comparison_value(value);
                }
            }
            (_, Some(BoundPushdown::All(and))) => {
                for (index, value) in values.into_iter().enumerate() {
                    and.set_comparison_value_at(index, value);
                }
            }
            ([one], None) => {
                *bound = values.into_iter().next().map(|value| {
                    BoundPushdown::One(
                        ComparisonExpr::new(one.column.clone(), one.operator, value)
                            .with_column_index(one.index),
                    )
                })
            }
            (many, None) => {
                *bound = Some(BoundPushdown::All(AndExpr::new(
                    many.iter()
                        .zip(values)
                        .map(|(c, value)| {
                            Box::new(
                                ComparisonExpr::new(c.column.clone(), c.operator, value)
                                    .with_column_index(c.index),
                            ) as Box<dyn StorageExpr>
                        })
                        .collect(),
                )))
            }
        }
    }

    fn expr(&self) -> &dyn StorageExpr {
        match self {
            BoundPushdown::One(expr) => expr,
            BoundPushdown::All(and) => and,
        }
    }
}

/// One output column: read from the row, or computed by a program
#[derive(Debug)]
enum Output {
    Column(usize),
    Program(Computed),
    /// A SELECT item holding subqueries, which the blocks answer
    Block(Computed),
    /// An ORDER BY or DISTINCT ON key, NULL where it fails, as on the general path
    Key(Computed),
    /// A key that reads SELECT aliases from the projected row, as its second
    /// row, and the positions of the items it reads
    AliasKey(Computed, SmallVec<[usize; 2]>),
    /// A key that is the SELECT item at this position, read from it
    Copy(usize),
}

/// A computed output's program, the item it reads as before a run binds
/// it, and its place among the outputs a run binds, when a run binds it
#[derive(Debug)]
struct Computed {
    program: SharedProgram,
    item: Item,
    slot: Option<usize>,
}

impl Computed {
    fn new(program: SharedProgram) -> Self {
        let item = Item::of(CompactArc::clone(&program));
        Self {
            program,
            item,
            slot: None,
        }
    }

    /// Whether a run binds `program`: binding its parameters may change it,
    /// or it asks a block
    fn binds(program: &SharedProgram) -> bool {
        program.binds_params()
            || program.ops().iter().any(|op| {
                matches!(
                    op,
                    Op::ExecScalarSubquery(_)
                        | Op::ExecExists(_)
                        | Op::ExecInSubquery(_)
                        | Op::ExecQuantified(..)
                )
            })
    }
}

/// The SELECT list, then the columns and expressions ORDER BY appends for the sort
#[derive(Debug)]
pub(crate) struct PreparedProjection {
    outputs: Vec<Output>,
    /// The outputs are the row's columns in order: each row is its own projection
    whole_row: bool,
    /// The row's columns the outputs are, when every output is one
    columns: Option<Vec<usize>>,
    /// How many outputs' programs load a parameter or ask a block, which a
    /// run may bind them to
    slots: usize,
    /// Whether a key reads SELECT aliases from the projected row
    alias_keys: bool,
    /// The shared projection of every output, built by the first run when
    /// no output binds to a run
    held: std::sync::OnceLock<Option<Projection>>,
}

/// A SELECT list's items, each `*` spelled out as its columns
struct SelectItems<'a> {
    exprs: Vec<Expression>,
    /// The column each item of a `*` is, by position: names may repeat
    stars: Vec<Option<usize>>,
    /// Each item as the blocks rewrote it, when it holds subqueries
    rewritten: Vec<Option<&'a Expression>>,
}

/// What preparing one statement builds up
struct Builder<'e> {
    executor: &'e Executor,
    /// The statement's context, which a block's CTE and view are read in
    ctx: &'e ExecutionContext,
    /// The next free parameter slot
    next_slot: usize,
    /// Indexed by subquery id; None while that subquery is being prepared
    subqueries: Vec<Option<PreparedSubquery>>,
    /// The highest parameter the statement reads, one-based
    max_param: usize,
    /// The statement's own blocks keep their holes as written, for a row
    /// laid out apart from its table's
    keeps_holes: bool,
    /// The run slots of values a WHERE tests a column against, or of a
    /// source's values, whose error a run raises only where a row reads it
    where_slots: Vec<usize>,
    /// The width of the statement's row, past which a column its keys read
    /// is the projected row's, which a key reads as its second row
    projected_from: Option<usize>,
    /// The projected row's columns the key being rewritten reads
    projected_reads: SmallVec<[usize; 2]>,
    /// The CTEs of the statement block being bound and of those around it,
    /// with their columns, which a block's FROM reads ahead of the context
    ctes: Vec<(SmartString, Vec<String>)>,
    /// Whether a view whose query only its run can name may run here; an
    /// EXPLAIN runs nothing
    runs: bool,
    /// Whether the blocks prepared now are only tried, and dropped again
    trying: bool,
}

/// A value a block reads from a scope beyond its parent: its slot, the
/// expression a scope further out computes into it, that scope's depth,
/// and the expression as the block wrote it
type Delegated = (usize, Expression, usize, Expression);

/// What rewriting one block's expressions collects
#[derive(Default)]
struct Rewritten {
    holes: Vec<(usize, Expression)>,
    /// Each hole as the block wrote it, which a grouped statement binds to
    /// its group items as its output binds a name
    written: Vec<(usize, Expression)>,
    delegated: Vec<Delegated>,
    /// Whether a hole reads the parent's row
    reads_parent: bool,
    /// Whether anything read is a column of the block's own row
    reads_row: bool,
    /// Whether what a run computes draws a new value each time
    draws: bool,
    /// The slot of each enclosing column read, by scope depth and column,
    /// and by its spelling when the holes are kept as written
    outer: KeyMap<(usize, usize, Option<ExprKey>), usize>,
}

impl Builder<'_> {
    /// The blocks prepared for a statement taking `param_count` positional
    /// parameters, with its run slots compiled, and the holes of its own
    /// blocks over the statement's row
    fn finish(
        self,
        param_count: usize,
        run_slots: Vec<(usize, SharedProgram)>,
    ) -> Result<(PreparedBlocks, HoleSet)> {
        // Slots are numbered after the values given, so a value not given would read one
        if self.max_param > param_count {
            return Err(Error::internal(format!(
                "Query requires {} parameters but only {} provided",
                self.max_param, param_count
            )));
        }
        let mut subqueries = self
            .subqueries
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| Error::internal("a prepared subquery left unfinished"))?;
        // A block's tables include those of every block nested in it
        for nested in 0..subqueries.len() {
            let mut ancestor = subqueries[nested].parent;
            let reads_source = subqueries[nested].source.is_some()
                || matches!(subqueries[nested].answer, Answer::Statement(..));
            while let Some(at) = ancestor {
                let table = subqueries[nested].table.clone();
                if table.is_none() && !reads_source {
                    break;
                }
                let (Answer::Value(_, kept)
                | Answer::Exists(kept)
                | Answer::Members(kept, _)
                | Answer::Statement(kept, _)) = &mut subqueries[at as usize].answer;
                kept.reads_source |= reads_source;
                if let Some(table) = table.filter(|table| !kept.tables.contains(table)) {
                    kept.tables.push(table);
                }
                ancestor = subqueries[at as usize].parent;
            }
        }
        // A block's answer depends on the parameters it and the blocks in it
        // read; any other slot it reads leaves it every parameter
        let mut params: Vec<Option<SmallVec<[usize; 2]>>> = subqueries
            .iter()
            .map(|sq| {
                sq.reads
                    .iter()
                    .all(|slot| *slot < param_count)
                    .then(|| sq.reads.clone())
            })
            .collect();
        for nested in 0..subqueries.len() {
            let mut ancestor = subqueries[nested].parent;
            while let Some(at) = ancestor {
                let at = at as usize;
                params[at] = match (params[at].take(), &params[nested]) {
                    (Some(mut read), Some(more)) => {
                        for slot in more {
                            if !read.contains(slot) {
                                read.push(*slot);
                            }
                        }
                        Some(read)
                    }
                    _ => None,
                };
                ancestor = subqueries[at].parent;
            }
        }
        for (sq, read) in subqueries.iter_mut().zip(params) {
            let (Answer::Value(_, kept)
            | Answer::Exists(kept)
            | Answer::Members(kept, _)
            | Answer::Statement(kept, _)) = &mut sq.answer;
            kept.params = read.map(|mut read| {
                read.sort_unstable();
                Arc::from(read.as_slice())
            });
        }
        let holes = HoleSet {
            holes: subqueries
                .iter_mut()
                .map(|sq| match sq.parent {
                    None => std::mem::take(&mut sq.holes),
                    Some(_) => Vec::new(),
                })
                .collect(),
        };
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::prepared_slots(self.next_slot);
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::prepared_blocks(subqueries.len());
        let blocks = PreparedBlocks {
            param_count,
            slot_count: self.next_slot,
            run_slots,
            where_slots: self.where_slots,
            window_slots: Vec::new(),
            subqueries,
        };
        Ok((blocks, holes))
    }

    fn slot(&mut self) -> usize {
        let slot = self.next_slot;
        self.next_slot += 1;
        slot
    }

    fn note_param(&mut self, expr: &Expression) {
        if let Expression::Parameter(p) = expr {
            self.max_param = self.max_param.max(p.index);
        }
    }

    /// The slot that carries column `index` of the enclosing scope at
    /// `depth` of `chain` into the block, `expr` as the block wrote it
    fn outer_slot(
        &mut self,
        chain: &Chain<'_>,
        depth: usize,
        index: usize,
        expr: &Expression,
        work: &mut Rewritten,
    ) -> Expression {
        let spelled = self.keeps_holes.then(|| ExprKey::of(expr));
        if let Some(&slot) = work.outer.get(&(depth, index, spelled)) {
            return slot_parameter(slot);
        }
        let slot = self.slot();
        work.outer.insert((depth, index, spelled), slot);
        let value = chain.column(depth, index);
        if depth == 1 {
            work.reads_parent = true;
            work.holes.push((slot, value));
            work.written.push((slot, expr.clone()));
        } else {
            work.delegated.push((slot, value, depth, expr.clone()));
        }
        slot_parameter(slot)
    }

    /// What fills a block's slots from the row of `outer[0]` it runs for,
    /// the holes as a join statement's sites lay them out, and as written
    #[allow(clippy::type_complexity)]
    fn compiled_holes(
        &mut self,
        outer: &[&ScopeTable],
        parent: Option<u16>,
        work: &Rewritten,
    ) -> Result<(
        Vec<(usize, Hole)>,
        Vec<(usize, Expression)>,
        Vec<(usize, Expression)>,
    )> {
        // A statement's own block reads a key's projected row as its second
        let projected = self.projected_from.filter(|_| parent.is_none());
        let holes = if work.holes.is_empty() {
            Vec::new()
        } else {
            let registry = global_registry();
            let parent = match projected {
                Some(from) => CompileContext::bound_pair(registry, from as u32),
                None => CompileContext::bound(registry),
            };
            let mut holes = Vec::with_capacity(work.holes.len());
            for (slot, hole) in &work.holes {
                if let Some(from) = projected {
                    projected_columns(hole, from, &mut self.projected_reads);
                }
                let index = match hole {
                    Expression::Column(c) => Some(c.index as usize),
                    _ => None,
                };
                holes.push(match (index, projected) {
                    (Some(index), Some(from)) if index >= from => {
                        (*slot, Hole::Column2(index - from))
                    }
                    (Some(index), _) => (*slot, Hole::Column(index)),
                    (None, _) => (*slot, Hole::Program(compile_with(&parent, hole)?)),
                });
            }
            holes
        };
        let hole_exprs = if parent.is_none() && outer[0].tables.len() > 1 {
            work.holes.clone()
        } else {
            Vec::new()
        };
        let hole_written = match parent {
            None if self.keeps_holes => work.written.clone(),
            _ => Vec::new(),
        };
        Ok((holes, hole_exprs, hole_written))
    }

    /// Each slot the statement `stmt` a block runs reads, in it or in a
    /// statement nested in it, zero-based
    fn statement_slots(&self, stmt: &SelectStatement) -> Result<SmallVec<[usize; 4]>> {
        let mut read = SmallVec::new();
        StatementWalk {
            executor: self.executor,
            ctx: self.ctx,
            on: &mut |reach| match reach {
                Reach::Param(Expression::Parameter(p)) if p.index > 0 => {
                    read.push(p.index - 1);
                    Ok(None)
                }
                Reach::Outer(expr, ..) => Ok(Some(expr.clone())),
                Reach::Param(_) | Reach::OuterStar(..) | Reach::DistinctAlias(..) => Ok(None),
            },
            runs: false,
            visible: Vec::new(),
            ctes: self.ctes.clone(),
        }
        .statement(stmt, &[], 0, Check::Off)?;
        Ok(read)
    }

    /// Whether the derived table `stmt` of a block, which sees the scopes
    /// `outer`, binds a name in one of them, and the names its rows have
    fn reads_enclosing(
        &mut self,
        stmt: &SelectStatement,
        outer: &[&ScopeTable],
    ) -> Result<(bool, Vec<String>)> {
        let (mut reads, mut max_param) = (false, 0);
        let (_, names, _) = StatementWalk {
            executor: self.executor,
            ctx: self.ctx,
            on: &mut |reach| match reach {
                Reach::Outer(expr, ..) => {
                    reads = true;
                    Ok(Some(expr.clone()))
                }
                // Its run as written would not find the star's table
                Reach::OuterStar(..) => {
                    reads = true;
                    Ok(None)
                }
                Reach::Param(Expression::Parameter(p)) => {
                    max_param = max_param.max(p.index);
                    Ok(None)
                }
                Reach::Param(_) | Reach::DistinctAlias(..) => Ok(None),
            },
            runs: self.runs,
            visible: Vec::new(),
            ctes: self.ctes.clone(),
        }
        .statement(stmt, outer, 0, Check::Off)?;
        self.max_param = self.max_param.max(max_param);
        Ok((reads, names))
    }

    /// Bind the ORDER BY the EXISTS block `sq` runs without, as a block binds
    /// a key that chooses no row, over the scope `own` its FROM gives it
    fn bind_dropped_order(
        &mut self,
        sq: &SelectStatement,
        own: &ScopeTable,
        outer: &[&ScopeTable],
        id: u16,
        work: &Rewritten,
    ) -> Result<()> {
        let mut scopes = Vec::with_capacity(outer.len() + 1);
        scopes.push(own);
        scopes.extend_from_slice(outer);
        let chain = Chain { scopes: &scopes };
        // A grouped block's keys read its groups
        if grouped_block(sq) && !sq.order_by.is_empty() {
            let keys: SmallVec<[std::borrow::Cow<'_, Expression>; 2]> = sq
                .order_by
                .iter()
                .map(|ob| bound_key(&ob.expression, sq, &own.columns))
                .collect();
            let keys = keys.iter().map(|key| &**key);
            return self.bind_grouping(&chain, id, sq, keys, true, work);
        }
        let registry = global_registry();
        let compile = CompileContext::bound(registry).with_prepared_subqueries();
        let mut reads = AliasReads::new(&sq.columns, &own.columns);
        for ob in &sq.order_by {
            let mut selects = |block: &SelectStatement| self.block_selects(block, &scopes);
            let key = reads.checked(&ob.expression, &mut selects)?;
            let key = self.trial_rewrite(&chain, id, &key, &work.outer)?;
            compile_with(&compile, &key)?;
        }
        Ok(())
    }

    /// The error of a subquery in a SELECT item of the grouped EXISTS block
    /// `sq`, which its run drops, reading a column of `own` outside its
    /// groups, as running the item would raise; one in an aggregate call or
    /// in a GROUP BY item reads the rows before they group. A name no scope
    /// has fails at any depth, as in an item of a block not grouped
    fn check_dropped_items(
        &self,
        sq: &SelectStatement,
        own: &ScopeTable,
        outer: &[&ScopeTable],
    ) -> Result<()> {
        if !grouped_block(sq) || !sq.columns.iter().map(unaliased).any(mentions_subquery) {
            return Ok(());
        }
        let registry = global_registry();
        let group_keys: SmallVec<[ExprKey; 2]> = grouping_items(sq)
            .into_iter()
            .map(|key| {
                ExprKey::of(grouped_item(sq, key).map_or(key, |at| unaliased(&sq.columns[at])))
            })
            .collect();
        let mut scopes = Vec::with_capacity(outer.len() + 1);
        scopes.push(own);
        scopes.extend_from_slice(outer);
        let held = held_columns(sq, &Chain { scopes: &scopes });
        // Whether the block walked reads the groups, not the rows
        let grouped = Cell::new(true);
        let mut on = |reach: Reach<'_>| match reach {
            Reach::Outer(expr, 1, index) if grouped.get() && !held.contains(&Some(index)) => {
                Err(ungrouped_column(&reference_name(expr)))
            }
            Reach::Outer(expr, ..) => Ok(Some(expr.clone())),
            Reach::Param(_) | Reach::OuterStar(..) | Reach::DistinctAlias(..) => Ok(None),
        };
        let mut walk = StatementWalk {
            executor: self.executor,
            ctx: self.ctx,
            on: &mut on,
            runs: self.runs,
            visible: Vec::new(),
            ctes: self.ctes.clone(),
        };
        // Each block of `expr` with whether it is an EXISTS and reads the
        // groups
        fn blocks(
            expr: &Expression,
            registry: &FunctionRegistry,
            group_keys: &[ExprKey],
            grouped: bool,
            found: &mut impl FnMut(&SelectStatement, bool, bool) -> Result<()>,
        ) -> Result<()> {
            match expr {
                Expression::FunctionCall(call)
                    if grouped && registry.is_aggregate(&call.function) =>
                {
                    blocks(expr, registry, group_keys, false, found)
                }
                _ if grouped && group_keys.contains(&ExprKey::of(expr)) => {
                    blocks(expr, registry, group_keys, false, found)
                }
                Expression::ScalarSubquery(block) => found(&block.subquery, false, grouped),
                Expression::Exists(block) => found(&block.subquery, true, grouped),
                Expression::AllAny(block) => {
                    blocks(&block.left, registry, group_keys, grouped, found)?;
                    found(&block.subquery, false, grouped)
                }
                other => for_each_child(other, &mut |child| {
                    blocks(child, registry, group_keys, grouped, found)
                }),
            }
        }
        for item in &sq.columns {
            blocks(
                unaliased(item),
                registry,
                &group_keys,
                true,
                &mut |block, exists, reads| {
                    grouped.set(reads);
                    walk.statement_of(block, &scopes, 0, Check::Names, exists)
                        .map(drop)
                },
            )?;
        }
        Ok(())
    }

    /// The values the block `sq`, nested in a clause over `scopes`, selects:
    /// a star counts its source's columns
    fn block_selects(&self, sq: &SelectStatement, scopes: &[&ScopeTable]) -> Result<usize> {
        let star = |c: &Expression| matches!(c, Expression::Star(_) | Expression::QualifiedStar(_));
        if !sq.columns.iter().any(star) {
            return Ok(sq.columns.len());
        }
        let mut on = |reach: Reach<'_>| match reach {
            Reach::Outer(expr, ..) => Ok(Some(expr.clone())),
            _ => Ok(None),
        };
        let mut walk = StatementWalk {
            executor: self.executor,
            ctx: self.ctx,
            on: &mut on,
            runs: self.runs,
            visible: Vec::new(),
            ctes: self.ctes.clone(),
        };
        let (_, names, _) = walk.statement(sq, scopes, 0, Check::Off)?;
        Ok(names.len())
    }

    /// Bind the block `sq` (a join, or one table as a statement) as a block
    /// over one table is bound when prepared, computing nothing: its clauses
    /// over `own` by position, grouping and keys as `grouping` checks them; a
    /// one-table EXISTS's items only where read, its ORDER BY unless `dropped`.
    /// A window, a bare name two tables have or a grouped subquery binds later
    fn bind_join_block(
        &mut self,
        sq: &SelectStatement,
        own: &ScopeTable,
        outer: &[&ScopeTable],
        id: u16,
        work: &Rewritten,
        (exists, dropped): (bool, bool),
    ) -> Result<()> {
        let clauses = sq
            .columns
            .iter()
            .chain(sq.where_clause.as_deref())
            .chain(&sq.group_by.columns)
            .chain(sq.having.as_deref())
            .chain(sq.order_by.iter().map(|ob| &ob.expression))
            .chain(&sq.distinct_on);
        if clauses
            .into_iter()
            .any(|e| names_any(e, &|name| own.shared(name)))
        {
            return Ok(());
        }
        let scope = own.by_position();
        let mut scopes = Vec::with_capacity(outer.len() + 1);
        scopes.push(&scope);
        scopes.extend_from_slice(outer);
        let chain = Chain { scopes: &scopes };
        let registry = global_registry();
        let compile = CompileContext::bound(registry).with_prepared_subqueries();
        let windowed = windowed_block(sq);
        let grouped = grouped_block(sq) && !windowed;
        let items: Vec<&Expression> = sq
            .columns
            .iter()
            .filter(|c| !matches!(c, Expression::Star(_) | Expression::QualifiedStar(_)))
            .map(unaliased)
            .collect();
        let single = own.tables.len() < 2;
        let named_scopes: Vec<&ScopeTable> =
            std::iter::once(own).chain(outer.iter().copied()).collect();
        if !single && !grouped {
            let mut reads = AliasReads::new(&sq.columns, &scope.lower);
            // A windowed block's keys and items bind when it runs
            let (keys, items) = match windowed {
                true => (None, &[][..]),
                false => {
                    let order = sq.order_by.iter().map(|ob| &ob.expression);
                    (Some(order.chain(&sq.distinct_on)), &items[..])
                }
            };
            let where_clause = sq.where_clause.as_deref().map(|w| (w, None));
            let keys = keys.into_iter().flatten().map(|k| (k, key_item(k, sq)));
            for (expr, item) in where_clause.into_iter().chain(keys) {
                let mut selects =
                    |block: &SelectStatement| self.block_selects(block, &named_scopes);
                let expr = match item {
                    Some(item) => std::borrow::Cow::Owned(reads.bound.read(item, &mut selects)?),
                    None => reads.checked(expr, &mut selects)?,
                };
                let expr = self.trial_rewrite(&chain, id, &expr, &work.outer)?;
                compile_with(&compile, &expr)?;
            }
            // Read last, so none is recorded
            for &item in items {
                let mut selects =
                    |block: &SelectStatement| self.block_selects(block, &named_scopes);
                let expr = match reads.bound.contains(item) {
                    true => std::borrow::Cow::Owned(null_blocks(item, &mut selects)?),
                    false => std::borrow::Cow::Borrowed(item),
                };
                let expr = self.trial_rewrite(&chain, id, &expr, &work.outer)?;
                compile_with(&compile, &expr)?;
            }
            return Ok(());
        }
        // Over one table a key or WHERE reads a subquery item's blocks as NULLs, bound once below
        let mut selects = |block: &SelectStatement| self.block_selects(block, &named_scopes);
        // Only what bound_key reads: the items, and whether the source is one table
        let nulled = match single && items.iter().any(|item| mentions_subquery(item)) {
            true => Some(SelectStatement {
                columns: (sq.columns.iter())
                    .map(|item| null_blocks(item, &mut selects))
                    .collect::<Result<_>>()?,
                table_expr: (sq.table_expr.as_deref())
                    .filter(|from| matches!(from, Expression::TableSource(_)))
                    .map(|from| Box::new(from.clone())),
                ..null_block(&sq.token, 0)
            }),
            false => None,
        };
        let keyed = nulled.as_ref().unwrap_or(sq);
        let named =
            |expr: &Expression| with_aliases(expr, &keyed.columns, &scope.lower).into_owned();
        let mut bound: Vec<Expression> =
            sq.where_clause.as_deref().map(named).into_iter().collect();
        // A grouped block's keys read its groups; one-table EXISTS ORDER BY, no positions
        let order_key = |key: &Expression| match exists && single {
            true => named(key),
            false => bound_key(key, keyed, &scope.lower).into_owned(),
        };
        let order_by = match exists && single && dropped {
            true => &[][..],
            false => &sq.order_by[..],
        };
        let keys: Vec<Expression> = match windowed {
            true => Vec::new(),
            false => order_by
                .iter()
                .map(|ob| order_key(&ob.expression))
                .chain(
                    sq.distinct_on
                        .iter()
                        .map(|key| bound_key(key, keyed, &scope.lower).into_owned()),
                )
                .collect(),
        };
        if !grouped {
            bound.extend(keys.iter().cloned());
        }
        if !grouped && !windowed && !(exists && single) {
            bound.extend(items.iter().map(|item| (*item).clone()));
        } else if !grouped && !windowed && nulled.is_some() {
            // Those of an EXISTS its WHERE or DISTINCT ON reads
            let read_alias = |c: &Expression| match c {
                Expression::Aliased(a) => sq
                    .where_clause
                    .as_deref()
                    .filter(|w| names_any(w, &|name| name == a.alias.value_lower.as_str()))
                    .map(|_| a.alias.value_lower.clone()),
                _ => None,
            };
            let read: SmallVec<[SmartString; 2]> =
                sq.columns.iter().filter_map(read_alias).collect();
            for at in distinct_items(sq, &scope.lower, &read) {
                let item = unaliased(&sq.columns[at]);
                if mentions_subquery(item) {
                    bound.push(read_whole(item, &mut selects)?);
                }
            }
        }
        for expr in &bound {
            let expr = self.trial_rewrite(&chain, id, expr, &work.outer)?;
            compile_with(&compile, &expr)?;
        }
        // Its grouping compiles no subquery: a key holding one binds when it runs
        if grouped && !grouped_with_subquery(sq) {
            let listed = match exists {
                true => &[][..],
                false => &items[..],
            };
            let keys = keys.iter().filter(|key| !mentions_subquery(key));
            self.bind_grouping(
                &chain,
                id,
                sq,
                listed.iter().copied().chain(keys),
                exists,
                work,
            )?;
        }
        Ok(())
    }

    /// Bind the grouped block `sq`'s `values`, its items or keys, over its
    /// groups as `grouping` reads them, computing nothing
    fn bind_grouping<'e>(
        &mut self,
        chain: &Chain<'_>,
        id: u16,
        sq: &SelectStatement,
        values: impl Iterator<Item = &'e Expression>,
        exists: bool,
        work: &Rewritten,
    ) -> Result<()> {
        let values = values
            .map(|value| self.trial_rewrite(chain, id, value, &work.outer))
            .collect::<Result<Vec<_>>>()?;
        let (next_slot, blocks) = (self.next_slot, self.subqueries.len());
        let mut trial = Rewritten {
            outer: work.outer.clone(),
            ..Rewritten::default()
        };
        let grouping = self.grouping(chain, id, sq, &values, exists, &mut trial);
        self.next_slot = next_slot;
        self.subqueries.truncate(blocks);
        grouping.map(|_| ())
    }

    /// The block `sq`, whose FROM is a join or a derived table reading an
    /// enclosing scope, or which computes a window function, run as one
    /// statement: each name it binds beyond itself reads a slot its parent
    /// fills, as any block's does, and one that binds none answers once per run
    fn statement_block(
        &mut self,
        sq: &SelectStatement,
        outer: &[&ScopeTable],
        parent: Option<u16>,
        form: Form<'_>,
        volatile_key: bool,
    ) -> Result<(u16, Vec<Delegated>, bool)> {
        let id = u16::try_from(self.subqueries.len())
            .map_err(|_| Error::internal("too many prepared subqueries"))?;
        self.subqueries.push(None);
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::block_bound();
        let unnamed = ScopeTable::unnamed();
        let mut scopes = Vec::with_capacity(outer.len() + 1);
        scopes.push(&unnamed);
        scopes.extend_from_slice(outer);
        let chain = Chain { scopes: &scopes };
        let mut work = Rewritten::default();
        let (executor, ctx) = (self.executor, self.ctx);
        let exists = matches!(form, Form::Exists(_));
        let dropped = exists && exists_drops_order(sq);
        let rewrites_items = exists_rewrites_items(sq, dropped);
        let mut max_param = 0;
        // The parameters it reads key its kept answer; one not positional
        // leaves it every parameter
        let mut params = SmallVec::<[usize; 2]>::new();
        let mut nested_aliases = SmallVec::<[SmartString; 2]>::new();
        let mut named_aliases = SmallVec::<[SmartString; 2]>::new();
        let (around, runs) = (self.ctes.clone(), self.runs);
        let mut walk = StatementWalk {
            executor,
            ctx,
            on: &mut |reach| match reach {
                Reach::Outer(expr, depth, index) => {
                    Ok(Some(self.outer_slot(&chain, depth, index, expr, &mut work)))
                }
                Reach::Param(Expression::Parameter(p)) if p.index > 0 => {
                    max_param = max_param.max(p.index);
                    if !params.contains(&(p.index - 1)) {
                        params.push(p.index - 1);
                    }
                    Ok(None)
                }
                Reach::Param(_) => {
                    params.push(usize::MAX);
                    Ok(None)
                }
                Reach::OuterStar(..) => Ok(None),
                Reach::DistinctAlias(alias, computed) => {
                    let to = match computed {
                        true => &mut nested_aliases,
                        false => &mut named_aliases,
                    };
                    if !to.contains(alias) {
                        to.push(alias.clone());
                    }
                    Ok(None)
                }
            },
            runs,
            visible: Vec::new(),
            ctes: around,
        };
        // Its own CTEs stay in scope for the join's binding below
        let unused_items = rewrites_items && !grouped_block(sq);
        let read = (Check::All, unused_items, exists, rewrites_items);
        let walked = walk.statement_in_scope(sq, outer, 0, read);
        let ctes = std::mem::take(&mut walk.ctes);
        let (statement, _, own) = walked?;
        let width = form.width().unwrap_or(0);
        if form.width().is_some() {
            block_width(output_width(sq, &own)?, width)?;
        }
        self.max_param = self.max_param.max(max_param);
        let joined = own.tables.len() > 1;
        // A run skipped for a zero LIMIT raises the error binding now keeps
        let skips = volatile_key
            && !self.trying
            && sq.limit.is_some()
            && super::row_count::static_row_counts(sq)
                .is_none_or(|counts| (counts.limit, counts.offset) == (Some(0), 0));
        let mut unbound = None;
        if joined || skips {
            let around = std::mem::replace(&mut self.ctes, ctes);
            let bound = self.bind_join_block(sq, &own, outer, id, &work, (exists, dropped));
            self.ctes = around;
            match joined {
                true => bound?,
                false => unbound = bound.err(),
            }
        }
        let statement = match dropped {
            // A join's run names its columns, so it binds what it reads
            true if !rewrites_items => SelectStatement {
                order_by: Vec::new(),
                ..statement
            },
            true => {
                self.bind_dropped_order(sq, &own, outer, id, &work)?;
                self.check_dropped_items(sq, &own, outer)?;
                let scopes: Vec<&ScopeTable> =
                    std::iter::once(&own).chain(outer.iter().copied()).collect();
                let mut selects = |block: &SelectStatement| self.block_selects(block, &scopes);
                existence(
                    executor,
                    statement,
                    &own.lower,
                    (&nested_aliases, &named_aliases),
                    &mut selects,
                )?
            }
            false => statement,
        };
        // A value only what its run drops reads is no slot of the block's,
        // so that alone does not run it again for each row
        if dropped {
            let read = self.statement_slots(&statement)?;
            work.outer.retain(|_, slot| read.contains(slot));
            work.holes.retain(|(slot, _)| read.contains(slot));
            work.written.retain(|(slot, _)| read.contains(slot));
            work.delegated.retain(|(slot, ..)| read.contains(slot));
            work.reads_parent = !work.holes.is_empty();
        }
        let (identity, signature, _) = block_identity(sq, form);
        // One that binds nothing beyond itself keeps its answer across
        // statements while the tables it reads, all known, stay as they were
        let uncorrelated = !work.reads_parent && work.delegated.is_empty();
        let kept_tables = executor.read_tables(&statement).filter(|_| uncorrelated);
        let kept = Kept {
            identity_key: ExprKey::exact(&identity),
            identity: Arc::new(identity),
            scopes: scope_signature(signature, outer),
            reads_source: kept_tables.is_none(),
            tables: kept_tables.unwrap_or_default(),
            params: None,
            keyed: None,
        };
        let form = match form {
            Form::Scalar => StatementForm::Value,
            Form::Exists(_) => StatementForm::Exists,
            Form::Members { read_as, test, .. } => StatementForm::Members(read_as, test),
        };
        let draws = statement_draws_per_call(&statement, global_registry());
        let block = StatementBlock {
            run: StatementRun {
                statement,
                classification: std::sync::OnceLock::new(),
                compiled: NestedPlan::default(),
            },
            form,
            volatile_key,
            unbound,
            windowed: windowed_block(sq),
            width,
        };
        let (holes, hole_exprs, hole_written) = self.compiled_holes(outer, parent, &work)?;
        self.subqueries[id as usize] = Some(PreparedSubquery {
            draws,
            table: None,
            source: None,
            column_indices: Vec::new(),
            widen: false,
            schema: CompactArc::new(Schema::new("", Vec::new())),
            pushdown: Vec::new(),
            pushed_whole: true,
            point: None,
            candidates: None,
            filter: None,
            rest: Vec::new(),
            reads: work.outer.values().copied().chain(params).collect(),
            answer: Answer::Statement(kept, Box::new(block)),
            grouping: None,
            order: None,
            parent,
            // Its run keeps no answer for its parent's row
            runs: match uncorrelated {
                true => BlockRuns::Once,
                false => BlockRuns::PerCall,
            },
            holes,
            hole_exprs,
            hole_written,
        });
        Ok((id, work.delegated, work.reads_parent))
    }

    /// `expr` of the statement as written, with each subquery in it prepared
    /// as a block of the statement's row; what stands outside them, which
    /// the grouped path reads by name, stays as written
    fn rewrite_blocks(&mut self, chain: &Chain<'_>, expr: &Expression) -> Result<Expression> {
        let mut work = Rewritten::default();
        match expr {
            // A part prepared already, as an input of a grouped statement
            Expression::ScalarSubquery(ScalarSubquery { subquery, .. })
            | Expression::Exists(ExistsExpression { subquery, .. })
            | Expression::AllAny(AllAnyExpression { subquery, .. })
                if subquery.prepared.is_some() =>
            {
                Ok(expr.clone())
            }
            Expression::In(in_expr)
                if matches!(&*in_expr.right, Expression::ScalarSubquery(nested)
                    if nested.subquery.prepared.is_some()) =>
            {
                Ok(expr.clone())
            }
            Expression::Infix(infix) => match row_subquery(infix) {
                Some((row, nested, comparison)) if nested.subquery.prepared.is_none() => {
                    let form = Form::Members {
                        block: &nested.subquery,
                        read_as: None,
                        test: MemberTest::One(comparison),
                        width: width(row),
                    };
                    let row = self.rewrite_blocks(chain, row)?;
                    let mark = self.nested(chain, None, &nested.subquery, form, &mut work)?;
                    Ok(row_against(infix, row, nested, mark))
                }
                Some(_) => Ok(expr.clone()),
                None => rebuild(expr, &mut |child| self.rewrite_blocks(chain, child)),
            },
            Expression::ScalarSubquery(_) | Expression::Exists(_) => {
                self.rewrite(chain, None, expr, &mut work)
            }
            Expression::In(in_expr) => {
                let Expression::ScalarSubquery(nested) = &*in_expr.right else {
                    return rebuild(expr, &mut |child| self.rewrite_blocks(chain, child));
                };
                let form = Form::Members {
                    block: &nested.subquery,
                    read_as: chain.column_type(&in_expr.left)?,
                    test: MemberTest::In,
                    width: width(&in_expr.left),
                };
                let left = self.rewrite_blocks(chain, &in_expr.left)?;
                let mark = self.nested(chain, None, &nested.subquery, form, &mut work)?;
                Ok(Expression::In(InExpression {
                    token: in_expr.token.clone(),
                    left: Box::new(left),
                    right: Box::new(Expression::ScalarSubquery(ScalarSubquery {
                        token: nested.token.clone(),
                        subquery: mark,
                    })),
                    not: in_expr.not,
                }))
            }
            Expression::AllAny(all_any) => {
                let op = QuantifiedMembers::operator(&all_any.operator).ok_or_else(|| {
                    Error::internal("ANY or ALL with an operator outside the family")
                })?;
                let all = matches!(all_any.all_any_type, AllAnyType::All);
                let form = Form::Members {
                    block: &all_any.subquery,
                    read_as: chain.column_type(&all_any.left)?,
                    test: MemberTest::Quantified(op, all),
                    width: width(&all_any.left),
                };
                let left = self.rewrite_blocks(chain, &all_any.left)?;
                let mark = self.nested(chain, None, &all_any.subquery, form, &mut work)?;
                Ok(Expression::AllAny(AllAnyExpression {
                    token: all_any.token.clone(),
                    left: Box::new(left),
                    operator: all_any.operator.clone(),
                    all_any_type: all_any.all_any_type,
                    subquery: mark,
                }))
            }
            other => rebuild(other, &mut |child| self.rewrite_blocks(chain, child)),
        }
    }

    /// An ORDER BY or DISTINCT ON `key` holding subqueries over `chain`, past
    /// whose statement's first `width` columns lies the projected row: as
    /// `slotted` gives it, and the projected columns it and its blocks read
    fn key(
        &mut self,
        chain: &Chain<'_>,
        width: usize,
        key: &Expression,
        run_slots: &mut Vec<(usize, Expression)>,
    ) -> Result<(Option<Expression>, SmallVec<[usize; 2]>)> {
        if !mentions_subquery(key) {
            return Ok((None, SmallVec::new()));
        }
        self.projected_from = Some(width);
        self.projected_reads.clear();
        let rewritten = self.rewrite(chain, None, key, &mut Rewritten::default());
        self.projected_from = None;
        let rewritten = rewritten?;
        let mut reads = std::mem::take(&mut self.projected_reads);
        projected_columns(&rewritten, width, &mut reads);
        Ok((Some(self.slotted(&rewritten, run_slots)?), reads))
    }

    /// `stmt`'s VALUES rows, or its table function arguments when a value
    /// holds a subquery, each rewritten by `rewrite` over no row, as a FROM
    /// sees none of its statement's; a block among them runs only where the
    /// values are read
    fn prepare_source_values(
        &mut self,
        stmt: &SelectStatement,
        rewrite: fn(&mut Self, &Chain<'_>, &Expression) -> Result<Expression>,
    ) -> Result<Option<Vec<Vec<Expression>>>> {
        let rows = match stmt.table_expr.as_deref() {
            Some(Expression::ValuesSource(values)) => values.rows.as_slice(),
            other => match source_values(other) {
                Some(rows) => rows,
                None => return Ok(None),
            },
        };
        let no_row = ScopeTable::unnamed();
        let scopes = [&no_row];
        let chain = Chain { scopes: &scopes };
        let mut prepared = Vec::with_capacity(rows.len());
        for row in rows {
            let mut values = Vec::with_capacity(row.len());
            for value in row {
                self.note_params(value);
                values.push(rewrite(self, &chain, value)?);
            }
            prepared.push(values);
        }
        Ok(Some(prepared))
    }

    /// `expr`, rewritten for the statement's row, with each uncorrelated
    /// block it reads for a value or an existence test a run slot
    fn slotted(
        &mut self,
        expr: &Expression,
        run_slots: &mut Vec<(usize, Expression)>,
    ) -> Result<Expression> {
        let block = match expr {
            Expression::ScalarSubquery(sq) => sq.subquery.prepared,
            Expression::Exists(exists) => exists.subquery.prepared,
            _ => None,
        };
        // A window's block runs when a row asks it, as over one source
        let once = block
            .and_then(|id| self.subqueries.get(usize::from(id))?.as_ref())
            .is_some_and(|sq| {
                sq.uncorrelated()
                    && sq.parent.is_none()
                    && match &sq.answer {
                        Answer::Value(..) | Answer::Exists(_) => true,
                        Answer::Statement(_, block) => {
                            !matches!(block.form, StatementForm::Members(..)) && !block.windowed
                        }
                        Answer::Members(..) => false,
                    }
            });
        match (block, once) {
            (Some(_), true) => {
                let slot = self.slot();
                run_slots.push((slot, expr.clone()));
                Ok(written_slot(slot, expr))
            }
            (Some(_), false) => Ok(expr.clone()),
            (None, _) => rebuild(expr, &mut |child| self.slotted(child, run_slots)),
        }
    }

    /// [`Self::rewrite`] of `expr` for a look at its bound form only: its
    /// enclosing reads take the slots `outer` holds, and a new one is given
    /// back, so the statement's buffer does not grow for it. A block it
    /// prepares is checked and dropped again, so no run sets it up
    fn trial_rewrite(
        &mut self,
        chain: &Chain<'_>,
        id: u16,
        expr: &Expression,
        outer: &KeyMap<(usize, usize, Option<ExprKey>), usize>,
    ) -> Result<Expression> {
        let (next_slot, blocks) = (self.next_slot, self.subqueries.len());
        let mut trial = Rewritten {
            outer: outer.clone(),
            ..Rewritten::default()
        };
        let trying = std::mem::replace(&mut self.trying, true);
        let rewritten = self.rewrite(chain, Some(id), expr, &mut trial);
        self.trying = trying;
        self.next_slot = next_slot;
        self.subqueries.truncate(blocks);
        rewritten
    }

    /// `expr` of the block whose chain is `chain` (id `id`, None for the
    /// statement), with own columns spelled for its programs, enclosing
    /// reads turned into slots and nested blocks prepared
    fn rewrite(
        &mut self,
        chain: &Chain<'_>,
        id: Option<u16>,
        expr: &Expression,
        work: &mut Rewritten,
    ) -> Result<Expression> {
        self.note_param(expr);
        match expr {
            Expression::Identifier(_) | Expression::QualifiedIdentifier(_) => {
                match chain.resolve(expr)? {
                    None => Ok(expr.clone()),
                    Some((0, index)) => {
                        work.reads_row = true;
                        Ok(chain.column(0, index))
                    }
                    Some((depth, index)) => Ok(self.outer_slot(chain, depth, index, expr, work)),
                }
            }
            Expression::ScalarSubquery(nested) => {
                let mark = self.nested(chain, id, &nested.subquery, Form::Scalar, work)?;
                Ok(Expression::ScalarSubquery(ScalarSubquery {
                    token: nested.token.clone(),
                    subquery: mark,
                }))
            }
            Expression::Exists(nested) => {
                let mark = self.nested(chain, id, &nested.subquery, Form::Exists(nested), work)?;
                Ok(Expression::Exists(ExistsExpression {
                    token: nested.token.clone(),
                    subquery: mark,
                }))
            }
            Expression::In(in_expr) => {
                let Expression::ScalarSubquery(nested) = &*in_expr.right else {
                    return rebuild(expr, &mut |child| self.rewrite(chain, id, child, work));
                };
                let form = Form::Members {
                    block: &nested.subquery,
                    read_as: chain.column_type(&in_expr.left)?,
                    test: MemberTest::In,
                    width: width(&in_expr.left),
                };
                let left = self.rewrite(chain, id, &in_expr.left, work)?;
                let mark = self.nested(chain, id, &nested.subquery, form, work)?;
                Ok(Expression::In(InExpression {
                    token: in_expr.token.clone(),
                    left: Box::new(left),
                    right: Box::new(Expression::ScalarSubquery(ScalarSubquery {
                        token: nested.token.clone(),
                        subquery: mark,
                    })),
                    not: in_expr.not,
                }))
            }
            Expression::AllAny(all_any) => {
                let op = QuantifiedMembers::operator(&all_any.operator).ok_or_else(|| {
                    Error::internal("ANY or ALL with an operator outside the family")
                })?;
                let all = matches!(all_any.all_any_type, AllAnyType::All);
                let form = Form::Members {
                    block: &all_any.subquery,
                    read_as: chain.column_type(&all_any.left)?,
                    test: MemberTest::Quantified(op, all),
                    width: width(&all_any.left),
                };
                let left = self.rewrite(chain, id, &all_any.left, work)?;
                let mark = self.nested(chain, id, &all_any.subquery, form, work)?;
                Ok(Expression::AllAny(AllAnyExpression {
                    token: all_any.token.clone(),
                    left: Box::new(left),
                    operator: all_any.operator.clone(),
                    all_any_type: all_any.all_any_type,
                    subquery: mark,
                }))
            }
            Expression::Infix(infix) => match row_subquery(infix) {
                Some((row, nested, comparison)) => {
                    let form = Form::Members {
                        block: &nested.subquery,
                        read_as: None,
                        test: MemberTest::One(comparison),
                        width: width(row),
                    };
                    let row = self.rewrite(chain, id, row, work)?;
                    let mark = self.nested(chain, id, &nested.subquery, form, work)?;
                    Ok(row_against(infix, row, nested, mark))
                }
                None => rebuild(expr, &mut |child| self.rewrite(chain, id, child, work)),
            },
            other => rebuild(other, &mut |child| self.rewrite(chain, id, child, work)),
        }
    }

    /// Prepare the block `sq` nested in the block whose chain is `chain`,
    /// passing on what it reads beyond that block. Returns the mark the
    /// program compiles by its id: a mark, not a copy of the block
    fn nested(
        &mut self,
        chain: &Chain<'_>,
        id: Option<u16>,
        sq: &SelectStatement,
        form: Form<'_>,
        work: &mut Rewritten,
    ) -> Result<Box<SelectStatement>> {
        let (nested_id, delegated, reads_this_row) = self.subquery(sq, chain.scopes, id, form)?;
        work.reads_row |= reads_this_row;
        // A block run once per run gives every call the values it drew
        work.draws |= self.subqueries[usize::from(nested_id)]
            .as_ref()
            .is_some_and(|nested| nested.draws && nested.runs != BlockRuns::Once);
        for (slot, value, depth, written) in delegated {
            if depth == 2 {
                work.reads_parent = true;
                work.holes.push((slot, value));
                work.written.push((slot, written));
            } else {
                work.delegated.push((slot, value, depth - 1, written));
            }
        }
        let mark = Box::new(SelectStatement {
            param_count: 0,
            token: sq.token.clone(),
            distinct: false,
            distinct_on: Vec::new(),
            columns: Vec::new(),
            with: None,
            table_expr: None,
            where_clause: None,
            group_by: GroupByClause::default(),
            having: None,
            window_defs: Vec::new(),
            order_by: Vec::new(),
            limit: None,
            offset: None,
            set_operations: Vec::new(),
            prepared: Some(nested_id),
        });
        Ok(mark)
    }

    /// A top-level conjunct of a subquery block's WHERE: the value an own
    /// column is compared with becomes one slot when it reads at most one
    /// enclosing scope, so the scan can take the comparison
    fn rewrite_conjunct(
        &mut self,
        chain: &Chain<'_>,
        id: u16,
        conjunct: &Expression,
        work: &mut Rewritten,
    ) -> Result<Expression> {
        if let Expression::Infix(infix) = conjunct
            && is_comparison(infix.op_type)
        {
            let left = chain.reads(&infix.left)?;
            let right = chain.reads(&infix.right)?;
            let hoist = |value: &Expression, reads: Reads| {
                reads & 1 == 0
                    && reads.count_ones() <= 1
                    && !is_leaf(value)
                    && !volatile(value, global_registry())
            };
            let sides = [(&infix.left, left), (&infix.right, right)];
            if let Some(index) = sides.iter().position(|(value, reads)| hoist(value, *reads)) {
                let (value, reads) = sides[index];
                let other = sides[1 - index].0;
                if matches!(chain.resolve(other)?, Some((0, _))) {
                    self.note_params(value);
                    let slot = self.slot();
                    let depth = reads.trailing_zeros() as usize;
                    let value_in_scope = chain.in_scope(value)?;
                    if reads == 0 || depth == 1 {
                        work.reads_parent |= reads != 0;
                        work.holes.push((slot, value_in_scope));
                        work.written.push((slot, (**value).clone()));
                    } else {
                        work.delegated
                            .push((slot, value_in_scope, depth, (**value).clone()));
                    }
                    let mut out = infix.clone();
                    let other = self.rewrite(chain, Some(id), other, work)?;
                    let (left, right) = if index == 0 {
                        (slot_parameter(slot), other)
                    } else {
                        (other, slot_parameter(slot))
                    };
                    *out.left = left;
                    *out.right = right;
                    return Ok(Expression::Infix(out));
                }
            }
        }
        self.rewrite(chain, Some(id), conjunct, work)
    }

    /// Record every parameter `expr` reads
    fn note_params(&mut self, expr: &Expression) {
        self.note_param(expr);
        let _ = for_each_child(expr, &mut |child| {
            self.note_params(child);
            Ok(())
        });
    }

    /// The CTE or view a block's FROM names, a CTE before a view as the
    /// general path reads them, with its columns; None for a table. A view
    /// is read when a call first needs it
    fn named_source(&self, name: &str) -> Result<Option<NamedSource>> {
        if let Some((_, columns)) = self.ctes.iter().rev().find(|(cte, _)| cte == name) {
            return Ok(Some((BlockSource::Cte(name.into()), columns.clone())));
        }
        let view = match self.executor.named(self.ctx, name)? {
            Named::Cte((columns, _)) => {
                return Ok(Some((BlockSource::Cte(name.into()), columns.to_vec())))
            }
            Named::View(view) => view,
            Named::Table => return Ok(None),
        };
        let named = view_names(self.executor, &view, self.ctx, self.runs)?;
        let source = BlockSource::View(name.into(), view.query.clone());
        Ok(Some((source, named)))
    }

    /// How `entry` is read under the scopes `outer`, a table function's range
    /// narrowed by `where_clause`
    fn entry_read(
        &mut self,
        entry: &Expression,
        where_clause: Option<&Expression>,
        outer: &[&ScopeTable],
    ) -> Result<FromEntry> {
        let executor = self.executor;
        Ok(match entry {
            // Values naming a column read an enclosing scope, and a subquery
            // in one runs as the statement's block
            Expression::ValuesSource(values)
                if values
                    .rows
                    .iter()
                    .flatten()
                    .any(|v| mentions_column(v) || mentions_subquery(v)) =>
            {
                FromEntry::Statement
            }
            Expression::FunctionTableSource(function)
                if function
                    .arguments
                    .iter()
                    .any(|a| mentions_column(a) || mentions_subquery(a)) =>
            {
                FromEntry::Statement
            }
            Expression::TableSource(ts) => {
                let name = ts.alias.as_ref().unwrap_or(&ts.name).value_lower.clone();
                match (self.named_source(&ts.name.value_lower)?, &ts.as_of) {
                    (Some(_), Some(_)) => {
                        return Err(Executor::as_of_not_a_table(&ts.name.value_lower))
                    }
                    (Some((source, columns)), None) => {
                        FromEntry::Source(Some(name), source, columns)
                    }
                    (None, as_of) => {
                        let schema = executor
                            .engine
                            .get_table_schema(&ts.name.value_lower)
                            .map_err(|e| match e {
                                Error::TableNotFound(_) => {
                                    Error::TableOrViewNotFound(ts.name.value.to_string())
                                }
                                other => other,
                            })?;
                        match as_of {
                            // A table read AS OF is a source read once per run
                            Some(as_of) => FromEntry::Source(
                                Some(name),
                                BlockSource::AsOf(
                                    ts.name.value_lower.clone(),
                                    Box::new(as_of.clone()),
                                ),
                                schema.column_names_owned().to_vec(),
                            ),
                            None => FromEntry::Table(ts.name.value_lower.clone(), name, schema),
                        }
                    }
                }
            }
            Expression::ValuesSource(values) => {
                values
                    .rows
                    .iter()
                    .flatten()
                    .for_each(|v| self.note_params(v));
                let own = CompileContext::bound(global_registry());
                let rows = source_programs(&values.rows, |v| compile_with(&own, v));
                FromEntry::Source(
                    values.alias.as_ref().map(|a| a.value_lower.clone()),
                    BlockSource::Values(values.clone(), rows),
                    Executor::values_columns(values),
                )
            }
            Expression::FunctionTableSource(function) => {
                let name = &function
                    .alias
                    .as_ref()
                    .unwrap_or(&function.function)
                    .value_lower;
                let range = function_range(where_clause, name);
                FromEntry::Source(
                    Some(name.clone()),
                    BlockSource::Function(function.clone(), range),
                    Executor::tvf_columns(function)?,
                )
            }
            // A derived table that reads an enclosing scope runs as a
            // statement; one that reads none, once per run, when first needed
            Expression::SubquerySource(derived) => {
                let (reads, columns) = self.reads_enclosing(&derived.subquery, outer)?;
                if reads {
                    return Ok(FromEntry::Statement);
                }
                let run = StatementRun {
                    statement: (*derived.subquery).clone(),
                    classification: std::sync::OnceLock::new(),
                    compiled: NestedPlan::default(),
                };
                let name = derived.alias.as_ref().map(|a| a.value_lower.clone());
                FromEntry::Source(name, BlockSource::Derived(Box::new(run)), columns)
            }
            _ => return Err(Error::internal("a prepared subquery without one table")),
        })
    }

    /// Prepare `sq`, run once per row of the scope `outer[0]`, as `form`
    /// says. Returns its id, the values it reads from scopes beyond its
    /// parent, and whether it reads its parent's row
    fn subquery(
        &mut self,
        sq: &SelectStatement,
        outer: &[&ScopeTable],
        parent: Option<u16>,
        form: Form<'_>,
    ) -> Result<(u16, Vec<Delegated>, bool)> {
        where_without_aggregates(sq.where_clause.as_deref())?;
        self.executor
            .check_distinct_rowid_order(sq, self.ctx, &self.ctes)?;
        // A value block, and a row compared with the block's one row, count
        // its rows
        let counts_rows = matches!(
            form,
            Form::Scalar
                | Form::Members {
                    test: MemberTest::One(_),
                    ..
                }
        );
        let exists = matches!(form, Form::Exists(_));
        let registry = global_registry();
        if clause_block(sq, counts_rows) || statement_order(sq, registry) {
            return self.statement_block(sq, outer, parent, form, false);
        }
        // EXISTS, value and grouped blocks pick candidates by their correlation equalities
        let picks = grouped_block(sq) || !matches!(form, Form::Scalar);
        // A source's columns have no type, as a statement's own source's
        let over_source = |name: Option<SmartString>, source: BlockSource, columns: Vec<String>| {
            let schema = CompactArc::new(untyped_schema(
                name.as_deref().unwrap_or_default(),
                &columns,
            ));
            let scope = ScopeTable::of(name, &schema);
            (None, Some(source), schema, scope)
        };
        let (table, source, schema, scope) = match sq.table_expr.as_deref() {
            // A join runs with the block as one statement: for each call when
            // it reads an enclosing scope, else once per run
            Some(Expression::JoinSource(_)) => {
                return self.statement_block(sq, outer, parent, form, false);
            }
            // A block without FROM reads one row without columns, under no name
            None => (
                None,
                None,
                CompactArc::new(Schema::new("", Vec::new())),
                ScopeTable::unnamed(),
            ),
            Some(entry) => match self.entry_read(entry, sq.where_clause.as_deref(), outer)? {
                FromEntry::Statement => {
                    return self.statement_block(sq, outer, parent, form, false);
                }
                FromEntry::Table(table, name, schema) => {
                    let scope = ScopeTable::of_table(name, &schema, names_rowid(sq))?;
                    (Some(table), None, schema, scope)
                }
                FromEntry::Source(name, source, columns) => over_source(name, source, columns),
            },
        };
        if volatile_alias_keys(sq, registry, Some(&scope.lower), exists) {
            return self.statement_block(sq, outer, parent, form, true);
        }
        // A star stands for its source's columns, which then count
        let starred = match form.width() {
            Some(width) => {
                let starred = star_items(&sq.columns, &scope)?.map(|columns| SelectStatement {
                    columns,
                    ..sq.clone()
                });
                block_width(starred.as_ref().unwrap_or(sq).columns.len(), width)?;
                starred
            }
            None => None,
        };
        let written = sq;
        let sq = starred.as_ref().unwrap_or(sq);
        let id = u16::try_from(self.subqueries.len())
            .map_err(|_| Error::internal("too many prepared subqueries"))?;
        self.subqueries.push(None);
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::block_bound();

        let mut scopes: Vec<&ScopeTable> = Vec::with_capacity(outer.len() + 1);
        scopes.push(&scope);
        scopes.extend_from_slice(outer);
        let chain = Chain { scopes: &scopes };
        let mut work = Rewritten::default();
        let mut exists_width = None;
        // The SELECT values a member is read from: one, or a row's
        let values = match form {
            // An EXISTS computes no value, but its names resolve: a grouped
            // block's are checked where it groups
            Form::Exists(_) => {
                if !grouped_block(sq) {
                    let items = Level {
                        scopes: scopes.clone(),
                        inside: scopes.len(),
                        aliases: Vec::new(),
                        check: Check::Names,
                        distinct_key: false,
                    };
                    let mut walk = StatementWalk {
                        executor: self.executor,
                        ctx: self.ctx,
                        on: &mut |reach| {
                            if let Reach::Param(Expression::Parameter(param)) = reach {
                                self.max_param = self.max_param.max(param.index);
                            }
                            Ok(None)
                        },
                        runs: false,
                        visible: Vec::new(),
                        ctes: self.ctes.clone(),
                    };
                    let mut width = 0;
                    for item in &sq.columns {
                        width += match item {
                            Expression::QualifiedStar(star) => {
                                qualified_star_in(star, &scopes)?.len()
                            }
                            Expression::Star(_) => star_width(&scope, scope.columns.len()),
                            _ => {
                                walk.expr(unaliased(item), &items)?;
                                1
                            }
                        };
                    }
                    exists_width = Some(width);
                }
                Vec::new()
            }
            Form::Scalar | Form::Members { .. } => sq
                .columns
                .iter()
                .map(|column| self.rewrite(&chain, Some(id), unaliased(column), &mut work))
                .collect::<Result<Vec<_>>>()?,
        };
        let projection = values.first().filter(|_| values.len() == 1);
        let mut reads = AliasReads::new(&sq.columns, &scope.columns);
        if !exists || (sq.order_by.is_empty() && sq.distinct_on.is_empty()) {
            // Its SELECT list bound them, or no key reads the record
            reads.bound = BoundItems::All;
        }
        let where_clause = sq.where_clause.as_deref().map(|w| reads.computed(w));
        let mut pushdown = Vec::new();
        let mut pushed_whole = true;
        // The correlation equalities apart from the rest
        let mut keys = Vec::new();
        let mut key_parts = Vec::new();
        let mut rest = Vec::new();
        if let Some(where_clause) = &where_clause {
            let mut parts = Vec::new();
            conjuncts(where_clause, &mut parts);
            for part in parts {
                let key = if picks {
                    correlation_key(&chain, part)?
                } else {
                    None
                };
                let part = self.rewrite_conjunct(&chain, id, part, &mut work)?;
                // A source's rows are asked the WHERE program: no scan takes it
                let comparison = match source {
                    Some(_) => None,
                    None => PreparedComparison::from_conjunct(&part, &schema),
                };
                match comparison {
                    Some(comparison) => pushdown.push(comparison),
                    None => pushed_whole = false,
                }
                match key.and_then(|key| Some((key, slot_compared(&part)?))) {
                    Some((key, slot)) => {
                        keys.push((key, slot));
                        key_parts.push(part);
                    }
                    None => rest.push(part),
                }
            }
        }
        let candidates = conjunction(key_parts);
        let filter = conjunction(rest);
        // A LIMIT or OFFSET chooses the rows the block answers from, by its
        // ORDER BY, whose keys read the block's row and enclosing values as
        // its WHERE does; an EXISTS needs the count alone
        let cut =
            sq.limit.is_some() || sq.offset.is_some() || (!sq.distinct_on.is_empty() && !exists);
        let chooses = cut && !exists;
        let item = projection.and(sq.columns.first());
        let (mut order_keys, mut bound_only) = (Vec::new(), Vec::new());
        // For each of a row's values, the key that sorts by it, whose value
        // the member reads
        let mut row_keys = vec![None; if values.len() > 1 { values.len() } else { 0 }];
        let mut repeats = Vec::new();
        match exists_width {
            Some(width) => check_block_position_width(sq, width)?,
            None => check_block_positions(sq, star_width(&scope, scope.columns.len()))?,
        }
        for ob in &sq.order_by {
            // A key naming one of a row's values, by its alias, its position or
            // as written, sorts by that value as a single item's does
            if !row_keys.is_empty() && chooses {
                let named = match &ob.expression {
                    Expression::Identifier(name) if order_by_names_an_alias(&ob.expression, sq) => {
                        sq.columns.iter().position(|column| {
                            matches!(column, Expression::Aliased(a)
                                if a.alias.value_lower == name.value_lower)
                        })
                    }
                    Expression::IntegerLiteral(position) => usize::try_from(position.value - 1)
                        .ok()
                        .filter(|&at| at < values.len()),
                    key if !mentions_subquery(key) => self
                        .trial_rewrite(&chain, id, key, &work.outer)
                        .ok()
                        .and_then(|key| {
                            values
                                .iter()
                                .position(|value| ExprKey::exact(value) == ExprKey::exact(&key))
                        }),
                    _ => None,
                };
                if let Some(at) = named {
                    // A value named again sorts by the value its first key computed
                    let key = match row_keys[at] {
                        Some(first) => {
                            repeats.push((order_keys.len(), first));
                            None
                        }
                        None => {
                            row_keys[at] = Some(order_keys.len());
                            Some(values[at].clone())
                        }
                    };
                    order_keys.push((key, ob.ascending, ob.nulls_first));
                    continue;
                }
            }
            // A bare alias, or the position of the one item, sorts by its value
            let alias = item.is_some()
                && (order_by_names_an_alias(&ob.expression, sq)
                    || matches!(ob.expression, Expression::IntegerLiteral(_)));
            match (alias, chooses) {
                (true, true) => order_keys.push((None, ob.ascending, ob.nulls_first)),
                (false, true) => {
                    let key = with_aliases(&ob.expression, &sq.columns, &scope.columns);
                    // So does the item as written over the columns it binds,
                    // matched before an alias in it is read as its item
                    let same = !mentions_subquery(&ob.expression)
                        && projection.as_ref().is_some_and(|item| {
                            self.trial_rewrite(&chain, id, &ob.expression, &work.outer)
                                .is_ok_and(|key| ExprKey::exact(item) == ExprKey::exact(&key))
                        });
                    let key = match same {
                        true => None,
                        false => Some(self.rewrite(&chain, Some(id), &key, &mut work)?),
                    };
                    order_keys.push((key, ob.ascending, ob.nulls_first));
                }
                // A key that chooses no row is still bound, as any ORDER BY is
                (false, false) => {
                    let mut selects = |block: &SelectStatement| self.block_selects(block, &scopes);
                    let key = reads.checked(&ob.expression, &mut selects)?;
                    bound_only.push(self.trial_rewrite(&chain, id, &key, &work.outer)?);
                }
                (true, false) => {}
            }
        }
        let mut distinct_keys = Vec::new();
        for key in &sq.distinct_on {
            // A bare alias reads its item, as an ORDER BY key does
            let item = match key {
                Expression::Identifier(id) if order_by_names_an_alias(key, sq) => {
                    sq.columns.iter().find_map(|item| match item {
                        Expression::Aliased(a) if a.alias.value_lower == id.value_lower => {
                            Some(&*a.expression)
                        }
                        _ => None,
                    })
                }
                _ => None,
            };
            if cut {
                let key = match item {
                    Some(item) => std::borrow::Cow::Borrowed(item),
                    None => with_aliases(key, &sq.columns, &scope.columns),
                };
                distinct_keys.push(self.rewrite(&chain, Some(id), &key, &mut work)?);
            } else {
                let mut selects = |block: &SelectStatement| self.block_selects(block, &scopes);
                let key = match item {
                    Some(item) => std::borrow::Cow::Owned(reads.bound.read(item, &mut selects)?),
                    None => reads.checked(key, &mut selects)?,
                };
                bound_only.push(self.trial_rewrite(&chain, id, &key, &work.outer)?);
            }
        }
        for count in sq.limit.iter().chain(&sq.offset) {
            self.note_params(count);
        }
        let grouped = if grouped_block(sq) {
            let exists = matches!(form, Form::Exists(_));
            Some(self.grouping(&chain, id, sq, &values, exists, &mut work)?)
        } else {
            None
        };

        let mut read_as = KeyMap::default();
        for expr in candidates.iter().chain(&filter) {
            compare_as_scan(expr, &schema, &mut read_as);
        }
        let own = CompileContext::bound(registry)
            .with_prepared_subqueries()
            .with_read_as(&read_as);
        let compile = |expr: &Option<Expression>| match expr {
            Some(expr) => compile_with(&own, expr).map(Some),
            None => Ok(None),
        };
        // The first SELECT value's program, and a row's others
        let projection_programs = || -> Result<(SharedProgram, Vec<SharedProgram>)> {
            let mut programs = match grouped.as_ref().filter(|g| !g.projection.is_empty()) {
                Some(grouped) => grouped.projection.clone(),
                None => values
                    .iter()
                    .map(|value| compile_with(&own, value))
                    .collect::<Result<Vec<_>>>()?,
            };
            if programs.is_empty() {
                return Err(Error::internal(
                    "a prepared subquery without a SELECT expression",
                ));
            }
            let first = programs.remove(0);
            Ok((first, programs))
        };
        let (identity, signature, keyed_test) = block_identity(written, form);
        let mut others = SmallVec::new();
        for expr in values.iter().chain(&filter) {
            slots_read(expr, &mut others);
        }
        if let Some(grouped) = &grouped {
            others.extend(grouped.reads.iter().copied());
        }
        // A keyed set holds every row of a key, which a LIMIT or OFFSET cuts
        let keyed = (keyed_test
            && grouped.is_none()
            && !cut
            && self.keyed(&chain, &keys, &work, sq, &others))
        .then(|| keyed_plan(&chain, &keys, filter.as_ref(), &schema));
        let kept = Kept {
            identity_key: ExprKey::exact(&identity),
            identity: Arc::new(identity),
            scopes: scope_signature(signature, outer),
            tables: table.iter().cloned().collect(),
            reads_source: source.is_some(),
            params: None,
            keyed,
        };
        let answer = match form {
            Form::Scalar => Answer::Value(projection_programs()?.0, kept),
            Form::Members { read_as, test, .. } => {
                let (projection, rest) = projection_programs()?;
                Answer::Members(
                    kept,
                    Members {
                        projection,
                        rest,
                        read_as,
                        test,
                    },
                )
            }
            Form::Exists(_) => Answer::Exists(kept),
        };
        let mut reads = SmallVec::new();
        let counts = sq.limit.iter().chain(&sq.offset).map(|count| &**count);
        for expr in values
            .iter()
            .chain(&candidates)
            .chain(&filter)
            .chain(order_keys.iter().filter_map(|(key, ..)| key.as_ref()))
            .chain(&distinct_keys)
            .chain(counts)
        {
            slots_read(expr, &mut reads);
            work.draws |= volatile(expr, registry);
        }
        // A source's rows, or a table function's arguments, are read once per
        // run, so a draw in one is no call's. A cut function's filter may narrow
        // its arguments, and then each call makes its own rows
        if let Some(BlockSource::Function(function, ..)) = &source {
            work.draws |= cut
                && (candidates.is_some() || filter.is_some())
                && registry.table_volatility(&function.function.value) == Volatility::PerCall;
        }
        let grouping = match grouped {
            Some(Grouped {
                mut grouping,
                reads: grouping_reads,
                counts_rows,
                ..
            }) => {
                for slot in grouping_reads {
                    if !reads.contains(&slot) {
                        reads.push(slot);
                    }
                }
                let one_equality = matches!(
                    (pushdown.as_slice(), pushed_whole),
                    ([equality], true) if equality.operator == Operator::Eq
                );
                if counts_rows && one_equality && table.is_some() && source.is_none() {
                    grouping.read = CallRead::CountByIndex;
                }
                // A key's groups are read once per run, an extra argument per call
                if grouping.extra.is_empty() && self.keyed(&chain, &keys, &work, sq, &others) {
                    grouping.keyed = Some(keyed_plan(&chain, &keys, filter.as_ref(), &schema));
                }
                Some(Box::new(grouping))
            }
            None => None,
        };
        let function_filter = (cut && matches!(source, Some(BlockSource::Function(..))))
            .then(|| conjunction(candidates.iter().chain(&filter).cloned().collect()))
            .flatten()
            .map(Box::new);
        let candidates = compile(&candidates)?;
        for key in &bound_only {
            compile_with(&own, key)?;
        }
        let order = match cut {
            true => {
                let count = |count: &Option<Box<Expression>>| {
                    count.as_deref().map(|c| compile_with(&own, c)).transpose()
                };
                Some(Box::new(BlockOrder {
                    function_filter,
                    item: match row_keys.is_empty() {
                        true => order_keys.iter().position(|(key, ..)| key.is_none()),
                        false => None,
                    },
                    values: row_keys,
                    repeats,
                    keys: order_keys
                        .iter()
                        .map(|(key, ascending, nulls)| {
                            let key = key.as_ref().map(|key| compile_with(&own, key));
                            key.transpose().map(|p| (p, *ascending, *nulls))
                        })
                        .collect::<Result<Vec<_>>>()?,
                    distinct: distinct_keys
                        .iter()
                        .map(|key| compile_with(&own, key))
                        .collect::<Result<Vec<_>>>()?,
                    limit: count(&sq.limit)?,
                    offset: count(&sq.offset)?,
                    column: match (order_keys.as_slice(), &distinct_keys[..]) {
                        ([(key, ..)], []) if table.is_some() && source.is_none() => {
                            key.as_ref().or(projection).and_then(bound_column)
                        }
                        _ => None,
                    },
                }))
            }
            false => None,
        };
        let mut rest = Vec::new();
        if let (true, Some(filter)) = (picks, &filter) {
            let mut parts = Vec::new();
            conjuncts(filter, &mut parts);
            for part in parts {
                let mut slots = SmallVec::new();
                slots_read(part, &mut slots);
                rest.push((compile_with(&own, part)?, slots));
            }
        }
        let filter = compile(&filter)?;
        let (holes, hole_exprs, hole_written) = self.compiled_holes(outer, parent, &work)?;
        let correlated = work.reads_parent || !work.delegated.is_empty();
        let mut grouping = grouping;
        let runs = match (correlated, parent) {
            (false, _) => BlockRuns::Once,
            (true, Some(_)) if holes.is_empty() && !work.draws => BlockRuns::PerParentRow,
            (true, _) => BlockRuns::PerCall,
        };
        if let Some(grouping) = grouping.as_mut() {
            // Without FROM it groups its one row here, as its correlated form does
            if table.is_some()
                && !correlated
                && !sq.where_clause.as_deref().is_some_and(mentions_subquery)
            {
                grouping.statement = Some(Box::new(StatementRun {
                    statement: match &starred {
                        Some(starred) => named_star_columns(starred, &scope),
                        None => written.clone(),
                    },
                    classification: std::sync::OnceLock::new(),
                    compiled: NestedPlan::default(),
                }));
            }
        }
        self.subqueries[id as usize] = Some(PreparedSubquery {
            draws: work.draws,
            table,
            source,
            column_indices: scope.shown(0..scope.columns.len()).collect(),
            widen: scope.widens(),
            schema: CompactArc::clone(&schema),
            point: schema.pk_column_index().and_then(|pk| {
                pushdown
                    .iter()
                    .position(|c| c.operator == Operator::Eq && c.index == pk)
            }),
            pushdown,
            pushed_whole,
            candidates,
            filter,
            rest,
            reads,
            answer,
            grouping,
            order,
            parent,
            runs,
            holes,
            hole_exprs,
            hole_written,
        });
        Ok((id, work.delegated, work.reads_parent))
    }

    /// The grouping of the block `sq` whose chain is `chain`: its GROUP BY
    /// items, HAVING and calls rewritten as its other expressions are, and
    /// its SELECT expression `projection` compiled over the slot rows. A
    /// column of the block read outside a call and no item is an error,
    /// as on the general path; `exists` checks the list an EXISTS never reads
    fn grouping(
        &mut self,
        chain: &Chain<'_>,
        id: u16,
        sq: &SelectStatement,
        projection: &[Expression],
        exists: bool,
        work: &mut Rewritten,
    ) -> Result<Grouped> {
        let executor = self.executor;
        let registry = global_registry();
        let scope = chain.scopes[0];
        let bound = group_by_expressions(executor, sq, &scope.columns)?;
        let mut items = Vec::with_capacity(bound.len());
        for (expr, written) in bound.into_iter().zip(grouping_items(sq)) {
            // It binds where the resolver took another alias or a scope holds it
            let binds = &expr != written || matches!(chain.resolve(written), Ok(Some(_)));
            if aggregate_alias_key(Some(written), &sq.columns, binds) {
                return Err(aggregate_group_key());
            }
            items.push(self.rewrite(chain, Some(id), &expr, work)?);
        }
        let having = match sq.having.as_deref() {
            Some(having) => {
                let having = grouped_having(executor, sq, having)?;
                Some(self.rewrite(chain, Some(id), &having, work)?)
            }
            None => None,
        };

        let item_keys: KeySet<ExprKey> = items.iter().map(ExprKey::of).collect();
        let mut unread = Rewritten {
            outer: work.outer.clone(),
            ..Rewritten::default()
        };
        let mut listed = Vec::new();
        if exists {
            for column in &sq.columns {
                if !matches!(column, Expression::Star(_) | Expression::QualifiedStar(_)) {
                    listed.push(self.rewrite(chain, Some(id), unaliased(column), &mut unread)?);
                }
            }
        }
        for expr in projection.iter().chain(&having).chain(&listed) {
            if let Some(at) = ungrouped(expr, &item_keys) {
                let name = match scope.tables.len() > 1 || scope.columns[at].starts_with(RESOLVED) {
                    true => scope.spelled(at),
                    false => scope.columns[at].clone(),
                };
                return Err(ungrouped_column(&name));
            }
        }

        let calls_of = SelectStatement {
            param_count: 0,
            token: sq.token.clone(),
            distinct: false,
            distinct_on: Vec::new(),
            columns: projection.to_vec(),
            with: None,
            table_expr: None,
            where_clause: None,
            group_by: GroupByClause::default(),
            having: having.clone().map(Box::new),
            window_defs: Vec::new(),
            order_by: Vec::new(),
            limit: None,
            offset: None,
            set_operations: Vec::new(),
            prepared: None,
        };
        let mut aggregations = executor.parse_block_aggregations(&calls_of)?;
        // A call whose argument is one bound column reads that column
        let columns = aggregations
            .iter_mut()
            .map(|agg| match agg.expression.take() {
                Some(Expression::Column(c)) => Ok(Some(c.index as usize)),
                expression if expression.is_some() || agg.column == "*" => {
                    agg.expression = expression;
                    Ok(None)
                }
                _ => Err(Error::internal("an aggregate's column outside its block")),
            })
            .collect::<Result<Vec<_>>>()?;
        let calls = aggregations
            .iter()
            .map(|agg| agg.template(registry))
            .collect::<Result<Vec<_>>>()?;
        let own = CompileContext::bound(registry);
        let inputs = CallInputs::compile_with(&aggregations, |expr| compile_with(&own, expr))?;
        let extra = aggregations
            .iter()
            .enumerate()
            .filter_map(|(at, agg)| Some((at, agg.extra_exprs.as_deref()?)))
            .map(|(at, args)| {
                let programs = args.iter().map(|arg| compile_with(&own, arg));
                Ok((at, programs.collect::<Result<Vec<_>>>()?))
            })
            .collect::<Result<Vec<_>>>()?;

        let slot = |i: usize| {
            u16::try_from(i).map_err(|_| Error::internal("too many grouped values in a block"))
        };
        let mut slots = KeyMap::default();
        for (i, item) in items.iter().enumerate() {
            slots.entry(ExprKey::of(item)).or_insert(slot(i)?);
        }
        for (i, agg) in aggregations.iter().enumerate() {
            slots.entry(agg.key).or_insert(slot(items.len() + i)?);
        }
        // A group's values are read by identity alone: no column is in reach
        let mut over_slots = CompileContext::new(&[], registry).with_expression_aliases(slots);
        if super::aggregation::has_group_by(sq) {
            over_slots = over_slots.over_groups();
        }
        let projection = projection
            .iter()
            .map(|expr| compile_with(&over_slots, expr))
            .collect::<Result<Vec<_>>>()?;
        let having_program = having
            .as_ref()
            .map(|expr| compile_with(&over_slots, expr))
            .transpose()?;

        let mut reads = SmallVec::new();
        for expr in items.iter().chain(&having) {
            slots_read(expr, &mut reads);
            work.draws |= volatile(expr, registry);
        }
        let items = items
            .iter()
            .map(|item| {
                Ok(match bound_column(item) {
                    Some(column) => Hole::Column(column),
                    None => Hole::Program(compile_with(&own, item)?),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        // Every call a bare COUNT(*): a FILTER or DISTINCT reads its rows
        let counts_rows = items.is_empty()
            && !calls.is_empty()
            && aggregations
                .iter()
                .all(|agg| agg.answered_with(Modifiers::NONE))
            && calls
                .iter()
                .all(|call| matches!(call.instance(), CompiledAggregate::CountStar { .. }));
        Ok(Grouped {
            grouping: Grouping {
                aggregations,
                calls,
                inputs,
                columns,
                items,
                having: having_program,
                extra,
                keyed: None,
                statement: None,
                read: CallRead::Rows,
            },
            projection,
            reads,
            counts_rows,
        })
    }

    /// Whether an EXISTS block whose correlation equalities are `keys`
    /// answers by a keyed set as its probe does: it reads its parent through
    /// them alone, holds nothing volatile, and each key's two columns are of
    /// one type whose equality is its hash's. No expression but the keys
    /// reads a key's slot: `others` holds the slots the rest reads
    fn keyed(
        &self,
        chain: &Chain<'_>,
        keys: &[((usize, usize, usize), usize)],
        work: &Rewritten,
        block: &SelectStatement,
        others: &[usize],
    ) -> bool {
        let key_slot = |slot: usize| keys.iter().any(|(_, key)| *key == slot);
        !keys.is_empty()
            && keys.iter().all(|(_, slot)| !others.contains(slot))
            // A row id slot is no column a keyed set reads its keys from
            && keys.iter().all(|((own, ..), _)| !chain.scopes[0].is_slot(*own))
            && work.delegated.is_empty()
            && keys.iter().all(|((own, depth, index), _)| {
                let own = chain.scopes[0].types[*own];
                let parent = chain.scopes[1].types[*index];
                *depth == 1
                    && (own == parent || parent == DataType::Null)
                    && matches!(
                        own,
                        DataType::Integer
                            | DataType::Text
                            | DataType::Boolean
                            | DataType::Timestamp
                    )
            })
            && work
                .holes
                .iter()
                .all(|(slot, hole)| key_slot(*slot) || !reads_row_column(hole))
            && !statement_draws_per_call(block, global_registry())
    }
}

/// What preparing a block's grouping gives: the grouping, its SELECT
/// expression over the slot rows, and the slots its items and HAVING read
struct Grouped {
    grouping: Grouping,
    /// Each SELECT value over a slot row
    projection: Vec<SharedProgram>,
    reads: SmallVec<[usize; 2]>,
    /// One group whose every call counts rows, which an index can answer
    counts_rows: bool,
}

/// The block's own column that `expr` reads outside every aggregate call
/// and every GROUP BY item, keyed by `items`
fn ungrouped(expr: &Expression, items: &KeySet<ExprKey>) -> Option<usize> {
    if items.contains(&ExprKey::of(expr)) {
        return None;
    }
    match expr {
        Expression::FunctionCall(call) if is_aggregate_function(&call.function) => None,
        Expression::Column(c) => Some(c.index as usize),
        other => {
            let mut found = None;
            let _ = for_each_child(other, &mut |child| {
                if found.is_none() {
                    found = ungrouped(child, items);
                }
                Ok(())
            });
            found
        }
    }
}

/// The keyed plan of a block whose correlation equalities are `keys`, the
/// rest of its WHERE being `filter`, its parent scope the chain's second
fn keyed_plan(
    chain: &Chain<'_>,
    keys: &[((usize, usize, usize), usize)],
    filter: Option<&Expression>,
    schema: &Schema,
) -> KeyedPlan {
    let mut pushdown = Vec::new();
    let mut pushed_whole = true;
    let mut parts = Vec::new();
    if let Some(filter) = filter {
        conjuncts(filter, &mut parts);
    }
    for part in &parts {
        match PreparedComparison::from_conjunct(part, schema) {
            Some(comparison) => pushdown.push(comparison),
            None => pushed_whole = false,
        }
    }
    KeyedPlan {
        keys: keys
            .iter()
            .map(|((own, _, parent), slot)| (*own, *slot, *parent))
            .collect(),
        pushdown,
        pushed_whole,
        checked: keys
            .iter()
            .any(|((_, _, parent), _)| chain.scopes[1].types[*parent] == DataType::Null),
    }
}

/// `own column = enclosing column` as the own column, the enclosing
/// scope's depth and that scope's column, when `conjunct` is one
fn correlation_key(
    chain: &Chain<'_>,
    conjunct: &Expression,
) -> Result<Option<(usize, usize, usize)>> {
    let Expression::Infix(infix) = conjunct else {
        return Ok(None);
    };
    if infix.op_type != InfixOperator::Equal {
        return Ok(None);
    }
    Ok(
        match (chain.resolve(&infix.left)?, chain.resolve(&infix.right)?) {
            (Some((0, own)), Some((depth, index))) | (Some((depth, index)), Some((0, own)))
                if depth > 0 =>
            {
                Some((own, depth, index))
            }
            _ => None,
        },
    )
}

/// Every positional parameter or slot `expr` reads, zero-based
fn slots_read(expr: &Expression, out: &mut SmallVec<[usize; 2]>) {
    match expr {
        Expression::Parameter(p) if p.index > 0 => {
            if !out.contains(&(p.index - 1)) {
                out.push(p.index - 1);
            }
        }
        other => {
            let _ = for_each_child(other, &mut |child| {
                slots_read(child, out);
                Ok(())
            });
        }
    }
}

/// The slot a rewritten correlation equality compares its own column with
fn slot_compared(conjunct: &Expression) -> Option<usize> {
    let Expression::Infix(infix) = conjunct else {
        return None;
    };
    [&infix.left, &infix.right]
        .into_iter()
        .find_map(|side| match side.as_ref() {
            Expression::Parameter(p) if p.index > 0 => Some(p.index - 1),
            _ => None,
        })
}

/// Whether the pushdown would have to evaluate part of `expr` itself:
/// an operand that reads no column and is more than a literal or parameter
fn needs_folding(expr: &Expression) -> bool {
    let mut folds = false;
    let _ = for_each_child(expr, &mut |child| {
        folds |= (!is_leaf(child) && !mentions_column(child)) || needs_folding(child);
        Ok(())
    });
    folds
}

/// Each statement `stmt` holds, not those inside them: its derived tables,
/// subqueries, set operation branches and CTE bodies
fn statements_inside<'s>(stmt: &'s SelectStatement, out: &mut Vec<&'s SelectStatement>) {
    each_statement_inside(stmt, &mut |inside| out.push(inside));
}

/// [`statements_inside`], each given to `f`
fn each_statement_inside<'s>(stmt: &'s SelectStatement, f: &mut dyn FnMut(&'s SelectStatement)) {
    fn from<'s>(source: &'s Expression, f: &mut dyn FnMut(&'s SelectStatement)) {
        match source {
            Expression::SubquerySource(derived) => f(&derived.subquery),
            Expression::JoinSource(join) => {
                from(&join.left, f);
                from(&join.right, f);
                if let Some(on) = join.condition.as_deref() {
                    each_nested_statement(on, f);
                }
            }
            Expression::ValuesSource(values) => {
                for value in values.rows.iter().flatten() {
                    each_nested_statement(value, f);
                }
            }
            Expression::FunctionTableSource(function) => {
                for argument in &function.arguments {
                    each_nested_statement(argument, f);
                }
            }
            _ => {}
        }
    }
    if let Some(source) = stmt.table_expr.as_deref() {
        from(source, f);
    }
    let grouping_sets = match &stmt.group_by.modifier {
        GroupByModifier::GroupingSets(sets) => sets.as_slice(),
        _ => &[],
    };
    let windows = stmt
        .window_defs
        .iter()
        .flat_map(WindowDefinition::expressions);
    for expr in stmt
        .columns
        .iter()
        .chain(&stmt.distinct_on)
        .chain(stmt.where_clause.as_deref())
        .chain(&stmt.group_by.columns)
        .chain(grouping_sets.iter().flatten())
        .chain(stmt.having.as_deref())
        .chain(stmt.order_by.iter().map(|o| &o.expression))
        .chain(stmt.limit.as_deref())
        .chain(stmt.offset.as_deref())
        .chain(windows)
    {
        each_nested_statement(expr, f);
    }
    stmt.set_operations.iter().for_each(|op| f(&op.right));
    stmt.with
        .iter()
        .flat_map(|with| &with.ctes)
        .for_each(|cte| f(&cte.query));
}

/// Whether `stmt` reads a table AS OF anywhere: its FROM, a join side, or
/// any statement inside it
pub(crate) fn holds_as_of(stmt: &SelectStatement) -> bool {
    fn from(source: &Expression) -> bool {
        match source {
            Expression::TableSource(ts) => ts.as_of.is_some(),
            Expression::JoinSource(join) => from(&join.left) || from(&join.right),
            _ => false,
        }
    }
    let mut holds = stmt.table_expr.as_deref().is_some_and(from);
    each_statement_inside(stmt, &mut |inside| holds = holds || holds_as_of(inside));
    holds
}

/// A CTE `stmt` reads AS OF, by the names the statements around it,
/// `enclosing`, and its own WITH define where each is read
pub(crate) fn cte_read_as_of(stmt: &SelectStatement, enclosing: &[&str]) -> Option<SmartString> {
    scoped_cte_read_as_of(stmt, enclosing, None)
}

/// [`cte_read_as_of`] for the body of a recursive CTE named `recursive`,
/// which its UNION branches read and its anchor does not
fn scoped_cte_read_as_of<'a>(
    stmt: &'a SelectStatement,
    enclosing: &[&'a str],
    recursive: Option<&'a str>,
) -> Option<SmartString> {
    fn from(source: &Expression, names: &[&str]) -> Option<SmartString> {
        match source {
            Expression::TableSource(ts)
                if ts.as_of.is_some() && names.contains(&ts.name.value_lower.as_str()) =>
            {
                Some(ts.name.value_lower.clone())
            }
            Expression::JoinSource(join) => {
                from(&join.left, names).or_else(|| from(&join.right, names))
            }
            _ => None,
        }
    }
    let (mut found, names) = ctes_read_as_of(stmt.with.as_ref(), enclosing);
    if found.is_none() {
        found = stmt.table_expr.as_deref().and_then(|s| from(s, &names));
    }
    let branch_names: Vec<&str> = names.iter().copied().chain(recursive).collect();
    let ctes = stmt.with.iter().flat_map(|with| &with.ctes);
    each_statement_inside(stmt, &mut |inside| {
        let body = ctes.clone().any(|cte| std::ptr::eq(&*cte.query, inside));
        let branch = stmt
            .set_operations
            .iter()
            .any(|op| std::ptr::eq(&*op.right, inside));
        if found.is_none() && !body {
            found = cte_read_as_of(inside, if branch { &branch_names } else { &names });
        }
    });
    found
}

/// A CTE the bodies of `with` read AS OF, each body seeing the CTEs before
/// it, and a recursive one itself in its UNION branches; and the names the
/// statement then sees
pub(crate) fn ctes_read_as_of<'w>(
    with: Option<&'w WithClause>,
    enclosing: &[&'w str],
) -> (Option<SmartString>, Vec<&'w str>) {
    let mut names = enclosing.to_vec();
    let mut found = None;
    for cte in with.iter().flat_map(|with| &with.ctes) {
        let recursive = cte.is_recursive || with.is_some_and(|with| with.is_recursive);
        let own = cte.name.value_lower.as_str();
        if found.is_none() {
            found = scoped_cte_read_as_of(&cte.query, &names, recursive.then_some(own));
        }
        names.push(own);
    }
    (found, names)
}

/// A CTE named in `names` that a subquery of `expr` reads AS OF
pub(crate) fn expr_cte_read_as_of(expr: &Expression, names: &[&str]) -> Option<SmartString> {
    let mut found = None;
    each_nested_statement(expr, &mut |inside| {
        if found.is_none() {
            found = cte_read_as_of(inside, names);
        }
    });
    found
}

/// Whether a subquery of `expr` reads a table AS OF
pub(crate) fn expr_holds_as_of(expr: &Expression) -> bool {
    let mut holds = false;
    each_nested_statement(expr, &mut |inside| holds = holds || holds_as_of(inside));
    holds
}

/// Whether a statement inside `stmt`, at any depth, has its own WITH with
/// a CTE `names` takes: there a name read by its text is that CTE
pub(crate) fn redefines_cte(stmt: &SelectStatement, names: &dyn Fn(&str) -> bool) -> bool {
    let mut inside = Vec::new();
    statements_inside(stmt, &mut inside);
    inside.into_iter().any(|nested| {
        nested
            .with
            .iter()
            .flat_map(|with| &with.ctes)
            .any(|cte| names(&cte.name.value_lower))
            || redefines_cte(nested, names)
    })
}

/// Each statement `expr` holds as a subquery, not those inside them
/// `rows` compiled by `compile`, value by value
fn source_programs(
    rows: &[Vec<Expression>],
    compile: impl Fn(&Expression) -> Result<SharedProgram>,
) -> Result<SourcePrograms> {
    // A value written again shares its program, and a constant it folds
    let mut compiled: KeyMap<ExprKey, SharedProgram> = KeyMap::default();
    let mut program = |value: &Expression| match compiled.entry(ExprKey::exact(value)) {
        std::collections::hash_map::Entry::Occupied(held) => Ok(CompactArc::clone(held.get())),
        std::collections::hash_map::Entry::Vacant(slot) => {
            Ok(CompactArc::clone(slot.insert(compile(value)?)))
        }
    };
    rows.iter()
        .map(|row| row.iter().map(&mut program).collect())
        .collect()
}

/// Whether a source's rows of `columns` still have the columns `schema`
/// was prepared over, in its order
fn source_fits(columns: &[String], schema: &Schema) -> bool {
    columns.len() == schema.columns.len()
        && columns
            .iter()
            .zip(&schema.columns)
            .all(|(c, s)| eq_names(c, &s.name))
}

/// The rows of a VALUES list, or the arguments of a table function as one
/// row, when a value in them holds a subquery
fn source_values(table_expr: Option<&Expression>) -> Option<&[Vec<Expression>]> {
    let values = match table_expr? {
        Expression::ValuesSource(values) => values.rows.as_slice(),
        Expression::FunctionTableSource(function) => std::slice::from_ref(&function.arguments),
        _ => return None,
    };
    values
        .iter()
        .flatten()
        .any(Executor::has_subqueries)
        .then_some(values)
}

fn nested_statements<'e>(expr: &'e Expression, out: &mut Vec<&'e SelectStatement>) {
    each_nested_statement(expr, &mut |nested| out.push(nested));
}

/// [`nested_statements`], each given to `f`
fn each_nested_statement<'e>(expr: &'e Expression, f: &mut dyn FnMut(&'e SelectStatement)) {
    match expr {
        Expression::ScalarSubquery(sq) => f(&sq.subquery),
        Expression::Exists(exists) => f(&exists.subquery),
        Expression::AllAny(all_any) => {
            each_nested_statement(&all_any.left, f);
            f(&all_any.subquery);
        }
        Expression::Aliased(aliased) => each_nested_statement(&aliased.expression, f),
        other => {
            let _ = for_each_child(other, &mut |child| {
                each_nested_statement(child, f);
                Ok(())
            });
        }
    }
}

fn mentions_column(expr: &Expression) -> bool {
    match expr {
        Expression::Identifier(_) | Expression::QualifiedIdentifier(_) | Expression::Column(_) => {
            true
        }
        Expression::ScalarSubquery(_) | Expression::Exists(_) | Expression::AllAny(_) => true,
        other => {
            let mut mentions = false;
            let _ = for_each_child(other, &mut |child| {
                mentions |= mentions_column(child);
                Ok(())
            });
            mentions
        }
    }
}

/// Every reference `expr` makes resolves by the name rules; `aliases`
/// are names ORDER BY may use without a column behind them
fn check_names(chain: &Chain<'_>, expr: &Expression, aliases: &[&str]) -> Result<()> {
    match expr {
        Expression::Identifier(id) if aliases.contains(&id.value_lower.as_str()) => Ok(()),
        Expression::Identifier(_) | Expression::QualifiedIdentifier(_) => {
            chain.resolve(expr).map(|_| ())
        }
        other => for_each_child(other, &mut |child| check_names(chain, child, aliases)),
    }
}

/// The SELECT alias each column of `stmt`'s projected row has, a star
/// item `star_width` columns wide: none where a column of `columns` has
/// the alias's name, and a repeated alias is its last use
fn projected_aliases(
    stmt: &SelectStatement,
    columns: &[String],
    star_width: impl Fn(&Expression) -> usize,
) -> Vec<Option<SmartString>> {
    let alias_map = Executor::build_alias_map_excluding(&stmt.columns, Some(columns));
    let mut names = Vec::with_capacity(stmt.columns.len());
    for item in &stmt.columns {
        match item {
            Expression::Star(_) | Expression::QualifiedStar(_) => {
                names.extend((0..star_width(item)).map(|_| None))
            }
            Expression::Aliased(a) if alias_map.contains_key(a.alias.value_lower.as_str()) => {
                names.push(Some(a.alias.value_lower.clone()))
            }
            _ => names.push(None),
        }
    }
    for at in 0..names.len() {
        let repeated = names[at]
            .as_ref()
            .is_some_and(|name| names[at + 1..].iter().any(|n| n.as_ref() == Some(name)));
        if repeated {
            names[at] = None;
        }
    }
    names
}

/// The columns of a joined row of `width` columns over `scope` a `*` shows:
/// all but each merged pair's right column, as the merge shows the pair
/// once, in its left column's place and as its merged column reads, and
/// each row id slot
fn star_columns(scope: &ScopeTable, width: usize) -> Vec<usize> {
    (0..width)
        .filter(|&at| star_shows(scope, at))
        .map(|at| scope.merged_at(at))
        .collect()
}

/// How many columns [`star_columns`] gives, counted without them
fn star_width(scope: &ScopeTable, width: usize) -> usize {
    (0..width).filter(|&at| star_shows(scope, at)).count()
}

/// Whether a `*` over `scope` shows its column `at`
fn star_shows(scope: &ScopeTable, at: usize) -> bool {
    !(scope.merged.iter()).any(|&(left, right, read)| right == at || (read == at && left != at))
        && (at >= scope.lower.len() || !scope.is_slot(at))
}

/// The SELECT alias each column of a join statement's projected row has,
/// over its joined columns `columns`, a `*` showing `star` of them, as
/// `projected_aliases` gives them
pub(crate) fn joined_aliases(
    stmt: &SelectStatement,
    columns: &[String],
    star: usize,
) -> Vec<Option<SmartString>> {
    projected_aliases(stmt, columns, |item| match item {
        Expression::QualifiedStar(q) => {
            let mut width = 0;
            for_each_qualified_star_column(columns, &q.qualifier, None, |_, _| width += 1);
            width
        }
        _ => star,
    })
}

/// The ORDER BY and DISTINCT ON keys holding subqueries as the blocks
/// rewrote them, and what they read of the projected row: its aliases by
/// position, and each key's columns of it
#[derive(Clone, Copy)]
struct KeyReads<'a> {
    rewritten: [&'a [Option<Expression>]; 2],
    items: &'a [Option<SmartString>],
    keys: [&'a [SmallVec<[usize; 2]>]; 2],
}

/// Each ORDER BY and DISTINCT ON key's names as `chain` binds them, over the
/// rows of `columns`: a bare key names a SELECT alias first; inside an
/// expression a column of the same name comes first
fn check_key_names(stmt: &SelectStatement, chain: &Chain<'_>, columns: &[String]) -> Result<()> {
    let aliases: Vec<&str> = stmt
        .columns
        .iter()
        .filter_map(|c| match c {
            Expression::Aliased(a) => Some(a.alias.value_lower.as_str()),
            _ => None,
        })
        .collect();
    let alias_map = Executor::build_alias_map_excluding(&stmt.columns, Some(columns));
    let inner_aliases: Vec<&str> = alias_map.keys().map(String::as_str).collect();
    let keys = stmt
        .order_by
        .iter()
        .map(|ob| &ob.expression)
        .chain(&stmt.distinct_on);
    for key in keys {
        match key {
            Expression::Identifier(id) if aliases.contains(&id.value_lower.as_str()) => {}
            key => check_names(chain, key, &inner_aliases)?,
        }
    }
    Ok(())
}

impl PreparedProjection {
    /// The SELECT list over `chain`'s one table and what ORDER BY and
    /// DISTINCT ON append, with the names and the sources of the appended
    /// columns. `select` and `keys` hold each SELECT item and key holding
    /// subqueries as the blocks rewrote it, which compiles in its place
    fn prepare(
        executor: &Executor,
        stmt: &SelectStatement,
        chain: &Chain<'_>,
        select: &[Option<Expression>],
        keys: KeyReads<'_>,
    ) -> Result<(Self, Vec<String>, Vec<ColumnSource>)> {
        let scope = chain.scopes[0];
        let columns: &[String] = &scope.columns;
        let mut select_exprs = Vec::with_capacity(stmt.columns.len());
        // The column each item of a `*` is, by position: names may repeat
        let mut star_columns: Vec<Option<usize>> = Vec::with_capacity(stmt.columns.len());
        // Each item's rewritten form, by its position in `select_exprs`
        let mut item_rewritten: Vec<Option<&Expression>> = Vec::with_capacity(stmt.columns.len());
        // A `*` item is read by position, under its column's name, by which
        // an ORDER BY key finds it selected
        let star_item = |i: usize| Expression::Identifier(ident(&columns[i], &scope.lower[i]));
        let shown = scope.shown(0..columns.len());
        for (column, rewritten) in stmt.columns.iter().zip(select) {
            match column {
                Expression::Star(_) => {
                    select_exprs.extend(shown.clone().map(star_item));
                    star_columns.extend(shown.clone().map(Some));
                    item_rewritten.extend(shown.clone().map(|_| None));
                }
                Expression::QualifiedStar(star) => {
                    if scope.tables[0].0.as_deref() != Some(star.qualifier.to_lowercase().as_str())
                    {
                        return Err(Error::invalid_argument(unknown_qualifier(&star.qualifier)));
                    }
                    select_exprs.extend(shown.clone().map(star_item));
                    star_columns.extend(shown.clone().map(Some));
                    item_rewritten.extend(shown.clone().map(|_| None));
                }
                other => {
                    check_names(chain, unaliased(other), &[])?;
                    select_exprs.push(other.clone());
                    star_columns.push(None);
                    item_rewritten.push(rewritten.as_ref());
                }
            }
        }
        check_key_names(stmt, chain, columns)?;
        let items = SelectItems {
            exprs: select_exprs,
            stars: star_columns,
            rewritten: item_rewritten,
        };
        let sort = (&stmt.order_by[..], &stmt.distinct_on[..]);
        Self::build(executor, stmt, chain, items, sort, columns, keys)
    }

    /// The SELECT list over a join's rows of `all_columns`, as clauses name
    /// them and as read, a star showing the columns at `shown`, and, unless
    /// the join sorted them already, what ORDER BY and DISTINCT ON append;
    /// an item or key holding subqueries compiles as `blocks` rewrote it
    pub(crate) fn prepare_joined(
        executor: &Executor,
        stmt: &SelectStatement,
        (all_columns, read): (&[String], &[String]),
        shown: &[usize],
        sorted: bool,
        blocks: &JoinBlocks,
    ) -> Result<(Self, Vec<String>, Vec<ColumnSource>)> {
        let scopes = [&blocks.scope];
        let chain = Chain { scopes: &scopes };
        check_key_names(stmt, &chain, all_columns)?;
        let mut items = SelectItems {
            exprs: Vec::with_capacity(stmt.columns.len()),
            stars: Vec::with_capacity(stmt.columns.len()),
            rewritten: Vec::with_capacity(stmt.columns.len()),
        };
        let star = |items: &mut SelectItems<'_>, i: usize| {
            let spelled = all_columns[i].as_str();
            items
                .exprs
                .push(Expression::Identifier(ident(spelled, spelled)));
            items.stars.push(Some(i));
            items.rewritten.push(None);
        };
        for (item, rewritten) in stmt.columns.iter().zip(&blocks.select) {
            match item {
                Expression::Star(_) => shown.iter().for_each(|&i| star(&mut items, i)),
                Expression::QualifiedStar(q) => {
                    for_each_qualified_star_column(read, &q.qualifier, None, |i, _| {
                        star(&mut items, i)
                    })
                }
                other => {
                    check_names(&chain, unaliased(other), &[])?;
                    items.exprs.push(other.clone());
                    items.stars.push(None);
                    items.rewritten.push(rewritten.as_ref());
                }
            }
        }
        let (keys, rewritten, key_reads): (_, [&[Option<Expression>]; 2], [&[_]; 2]) = match sorted
        {
            true => ((&[][..], &[][..]), [&[], &[]], [&[], &[]]),
            false => (
                (&stmt.order_by[..], &stmt.distinct_on[..]),
                [&blocks.order_by, &blocks.distinct_on],
                [&blocks.key_reads[0], &blocks.key_reads[1]],
            ),
        };
        let reads = KeyReads {
            rewritten,
            items: &blocks.items,
            keys: key_reads,
        };
        Self::build(executor, stmt, &chain, items, keys, all_columns, reads)
    }

    /// `items` and the columns `order_by` and `distinct_on` append over the
    /// rows of `columns`, each bound in `chain`, or compiled as the blocks
    /// rewrote it
    fn build(
        executor: &Executor,
        stmt: &SelectStatement,
        chain: &Chain<'_>,
        items: SelectItems<'_>,
        (order_by, distinct_on): (&[OrderByExpression], &[Expression]),
        columns: &[String],
        reads: KeyReads<'_>,
    ) -> Result<(Self, Vec<String>, Vec<ColumnSource>)> {
        let SelectItems {
            exprs: select_exprs,
            stars: star_columns,
            rewritten: item_rewritten,
        } = items;
        let sort_keys = || order_by.iter().map(|ob| &ob.expression).chain(distinct_on);
        // A key holding a subquery is computed into a column named after it
        let plan = executor.order_by_projection(
            &select_exprs,
            order_by,
            distinct_on,
            stmt.table_expr.as_deref(),
            columns,
            true,
        );
        let registry = global_registry();
        let bound = CompileContext::bound(registry).with_prepared_subqueries();
        // An expression bound here, or as the blocks rewrote it
        let compile = |expr: &Expression, rewritten: Option<&Expression>| match rewritten {
            Some(rewritten) => compile_with(&bound, rewritten),
            None => compile_with(&bound, &bind_own(chain, unaliased(expr), &|_| false)?),
        };
        let mut outputs = Vec::with_capacity(select_exprs.len() + plan.extra_names.len());
        for (((expr, index), star), rewritten) in select_exprs
            .iter()
            .zip(&plan.select_column_indices)
            .zip(&star_columns)
            .zip(&item_rewritten)
        {
            outputs.push(match (star.or(*index), rewritten) {
                (Some(index), _) => Output::Column(index),
                (None, Some(_)) => Output::Block(Computed::new(compile(expr, *rewritten)?)),
                (None, None) => Output::Program(Computed::new(compile(expr, None)?)),
            });
        }
        outputs.extend(plan.extra_order_indices.iter().map(|&i| Output::Column(i)));
        // Each key as the blocks rewrote it and the projected columns it
        // reads, found by the node it is
        let rewritten_key = |expr: &Expression| {
            let order_at = order_by
                .iter()
                .position(|ob| std::ptr::eq(&ob.expression, expr));
            let distinct_at = distinct_on.iter().position(|k| std::ptr::eq(k, expr));
            let read = |side: usize, at: usize| reads.keys[side].get(at).filter(|r| !r.is_empty());
            match (order_at, distinct_at) {
                (Some(at), _) => (reads.rewritten[0][at].as_ref(), read(0, at)),
                (None, Some(at)) => (reads.rewritten[1][at].as_ref(), read(1, at)),
                (None, None) => (None, None),
            }
        };
        // A key reading the projected row runs over it, as its second row
        let projected =
            CompileContext::bound_pair(registry, columns.len() as u32).with_prepared_subqueries();
        for expr in plan
            .computed_order_by
            .iter()
            .chain(&plan.computed_distinct_on)
        {
            let (rewritten, read) = rewritten_key(expr);
            if let (Some(rewritten), Some(read)) = (rewritten, read) {
                outputs.push(Output::AliasKey(
                    Computed::new(compile_with(&projected, rewritten)?),
                    read.clone(),
                ));
                continue;
            }
            // A key holding subqueries that is a SELECT item reads its value,
            // so the subqueries run once per row
            let key = ExprKey::of(expr);
            let item = mentions_subquery(expr)
                .then(|| {
                    select_exprs
                        .iter()
                        .zip(&item_rewritten)
                        .position(|(e, r)| r.is_some() && ExprKey::of(unaliased(e)) == key)
                })
                .flatten();
            outputs.push(match item {
                Some(position) => Output::Copy(position),
                None => Output::Key(Computed::new(compile(expr, rewritten)?)),
            });
        }
        // A key reading a SELECT alias reads the value the projection gave
        // it, in a column named after the key's identity, as the sort finds it
        let mut extra_names = plan.extra_names;
        let mut extra_sources = plan.extra_sources;
        // Each alias reference is bound to its position by node, not by name,
        // so no column name can meet it; a repeated alias is its last use,
        // as the general path's evaluator over the output columns reads it
        let mut positions: KeyMap<&str, u16> = KeyMap::default();
        for (i, name) in reads.items.iter().enumerate() {
            if let Some(name) = name {
                let i =
                    u16::try_from(i).map_err(|_| Error::internal("too many SELECT expressions"))?;
                positions.insert(name.as_str(), i);
            }
        }
        // A key holding a subquery reads them as its blocks were rewritten
        let keys: Vec<&Expression> = sort_keys()
            .filter(|key| {
                !is_leaf(key)
                    && !mentions_subquery(key)
                    && names_any(key, &|name| positions.contains_key(name))
            })
            .collect();
        // Each key's columns bound, its aliases left for their positions
        let is_alias = |id: &Identifier| positions.contains_key(id.value_lower.as_str());
        let bound_keys = keys
            .iter()
            .map(|key| bind_own(chain, key, &is_alias))
            .collect::<Result<Vec<_>>>()?;
        let mut bindings = KeyMap::default();
        for key in &bound_keys {
            bind_aliases(key, &positions, &mut bindings);
        }
        let alias_ctx = CompileContext::bound(registry).with_row2_bindings(&bindings);
        for (key, bound_key) in keys.into_iter().zip(&bound_keys) {
            let name = ExprKey::of(key).hidden_column_name();
            if extra_names.contains(&name) {
                continue;
            }
            let items = positions
                .iter()
                .filter(|(alias, _)| names_any(key, &|name| name == **alias))
                .map(|(_, position)| usize::from(*position))
                .collect();
            outputs.push(Output::AliasKey(
                Computed::new(compile_with(&alias_ctx, bound_key)?),
                items,
            ));
            extra_names.push(name);
            extra_sources.push(ColumnSource {
                item: None,
                input: None,
            });
        }
        let whole_row = outputs.len() == columns.len()
            && outputs
                .iter()
                .enumerate()
                .all(|(i, output)| matches!(output, Output::Column(c) if *c == i));
        let column_outputs = outputs
            .iter()
            .map(|output| match output {
                Output::Column(c) => Some(*c),
                _ => None,
            })
            .collect();
        let mut slots = 0;
        for output in &mut outputs {
            if let Output::Program(computed)
            | Output::Key(computed)
            | Output::Block(computed)
            | Output::AliasKey(computed, _) = output
                && Computed::binds(&computed.program)
            {
                computed.slot = Some(slots);
                slots += 1;
            }
        }
        let alias_keys = outputs.iter().any(|o| matches!(o, Output::AliasKey(..)));
        Ok((
            Self {
                outputs,
                whole_row,
                columns: column_outputs,
                slots,
                alias_keys,
                held: std::sync::OnceLock::new(),
            },
            extra_names,
            extra_sources,
        ))
    }

    /// Each row's output, its subqueries answered by the run's blocks
    pub(crate) fn project(&self, mut rows: RowVec, run: &PreparedRunner<'_>) -> Result<RowVec> {
        if self.whole_row {
            for (row_id, (id, _)) in rows.iter_mut().enumerate() {
                *id = row_id as i64;
            }
            return Ok(rows);
        }
        // Columns only: each row keeps them in its own storage, as the
        // general path's projection takes them
        if let Some(columns) = &self.columns {
            for (row_id, (id, row)) in rows.iter_mut().enumerate() {
                *row = std::mem::take(row).take_columns(columns);
                *id = row_id as i64;
            }
            return Ok(rows);
        }
        if rows.is_empty() {
            return Ok(rows);
        }
        let mut vm = ExprVM::new();
        let mut bound = self.unbound();
        // With no output bound to a run, every run projects alike
        let built;
        let shared = match self.slots {
            0 => self
                .held
                .get_or_init(|| self.shared(run, &mut bound, None))
                .as_ref(),
            _ => {
                built = self.shared(run, &mut bound, None);
                built.as_ref()
            }
        };
        // Each row's output takes its place
        if let Some(shared) = shared {
            for (row_id, (id, row)) in rows.iter_mut().enumerate() {
                let mut out = Row::with_capacity(shared.width());
                let exec = run.exec_over(row, &run.base);
                shared.project_into(&mut vm, &exec, &mut out)?;
                *row = out;
                *id = row_id as i64;
            }
            return Ok(rows);
        }
        for (row_id, (id, row)) in rows.iter_mut().enumerate() {
            *row = self.project_row::<false>(&mut vm, row, run, &[], &mut bound)?;
            *id = row_id as i64;
        }
        Ok(rows)
    }

    /// The outputs as the shared projection's items, bound to `run`, when
    /// each reads only its row and the run asks no block; an output `read`
    /// does not hold is NULL
    fn shared(
        &self,
        run: &PreparedRunner<'_>,
        bound: &mut OutputsBound,
        read: Option<&[usize]>,
    ) -> Option<Projection> {
        if self.alias_keys
            || !run.prepared.subqueries.is_empty()
            || !run.prepared.run_slots.is_empty()
        {
            return None;
        }
        let mut items = Vec::with_capacity(self.outputs.len());
        for (position, output) in self.outputs.iter().enumerate() {
            items.push(match output {
                Output::Column(index) => Item::Column(*index),
                Output::Program(_) if read.is_some_and(|read| !read.contains(&position)) => {
                    Item::Constant(Value::null_unknown())
                }
                Output::Program(computed) | Output::Key(computed) => {
                    Self::output_item(run, bound, computed).clone()
                }
                _ => return None,
            });
        }
        Some(Projection::of(items))
    }

    /// Whether a SELECT item is computed, which the sort can leave for later
    fn defers(&self) -> bool {
        self.outputs
            .iter()
            .any(|o| matches!(o, Output::Program(_) | Output::Block(_)))
    }

    /// The source row's column the output at `position` holds as it is
    fn source_column(&self, position: usize) -> Option<usize> {
        match self.outputs.get(position)? {
            Output::Column(column) => Some(*column),
            Output::Copy(item) => match self.outputs.get(*item)? {
                Output::Column(column) => Some(*column),
                _ => None,
            },
            _ => None,
        }
    }

    /// The output of the rows `order` keeps past `offset`, at most `limit`:
    /// the keys and the SELECT items they read are computed for every row,
    /// any other computed item only for a row kept, so it and its blocks
    /// are asked of the rows returned
    fn project_first(
        &self,
        mut rows: SortInput<'_>,
        run: &PreparedRunner<'_>,
        order: Vec<(Option<usize>, bool, Option<bool>)>,
        limit: Option<usize>,
        offset: usize,
    ) -> Result<RowVec> {
        // The items the sort reads, directly, through a copying key or
        // through a key reading their aliases
        let mut read: SmallVec<[usize; 4]> = order.iter().filter_map(|(c, ..)| *c).collect();
        for output in &self.outputs {
            match output {
                Output::Copy(position) => read.push(*position),
                Output::AliasKey(_, items) => read.extend_from_slice(items),
                _ => {}
            }
        }
        let width = self.outputs.len();
        let mut vm = ExprVM::new();
        let mut top = super::result::TopN::new(
            move |a: &Row, b: &Row| Executor::compare_rows_with_indices(a, b, &order),
            limit.unwrap_or(usize::MAX),
            offset,
        );
        // A scanned row is kept only while the sort keeps its output
        let mut scanned: KeyMap<i64, Row> = KeyMap::default();
        // The storage of a row the sort does not keep holds the next row's keys
        let mut spare: Vec<Value> = Vec::new();
        let mut bound = self.unbound();
        // An item the sort does not read is left NULL
        let shared = self.shared(run, &mut bound, Some(&read));
        // Every output computed first: the sorted rows are the output, no
        // source is looked up again, and no row carries its place
        let whole = shared.is_some()
            && !self.outputs.iter().enumerate().any(|(position, output)| {
                matches!(output, Output::Program(_)) && !read.contains(&position)
            });
        let mut i = 0i64;
        let copies = !whole && matches!(rows, SortInput::Scan(..));
        run.each_row(&mut rows, &mut |id, row| {
            let values = match spare.capacity() {
                0 => Vec::with_capacity(width + 1),
                _ => {
                    spare.clear();
                    std::mem::take(&mut spare)
                }
            };
            // The row's place among the sources follows the outputs
            let out = match &shared {
                Some(shared) => {
                    let mut out = Row::from_values(values);
                    let exec = run.exec_over(row, &run.base);
                    shared.project_into(&mut vm, &exec, &mut out)?;
                    if !whole {
                        out.values_mut().push(Value::Integer(i));
                    }
                    out
                }
                None => {
                    self.project_into::<true>(&mut vm, row, run, &read, &mut bound, values, i)?
                }
            };
            i += 1;
            if !top.admits_at(&out, id) {
                spare = out.into_values();
                return Ok(());
            }
            if copies {
                scanned.insert(i - 1, row.clone());
            }
            if let Some(dropped) = top.push_at(out, id) {
                if let Some(Value::Integer(place)) = dropped.get(width) {
                    scanned.remove(place);
                }
                spare = dropped.into_values();
            }
            Ok(())
        })?;
        let sorted = top.into_rows();
        run.ctx.check_deadline()?;
        if whole {
            return Ok((0i64..).zip(sorted).collect());
        }
        let mut kept = RowVec::new();
        for mut out in sorted {
            let Some(Value::Integer(i)) = out.get(width).cloned() else {
                return Err(Error::internal("a sorted row lost its source"));
            };
            let row = match &rows {
                SortInput::Rows(rows) => rows.get(i as usize).map(|(_, row)| row),
                SortInput::Scan(..) => scanned.get(&i),
            };
            let Some(row) = row else {
                return Err(Error::internal("a sorted row lost its source"));
            };
            let exec = run.exec_over(row, &run.base).with_subquery_executor(run);
            for (position, output) in self.outputs.iter().enumerate() {
                if let Output::Program(computed) | Output::Block(computed) = output
                    && !read.contains(&position)
                {
                    let item = Self::output_item(run, &mut bound, computed);
                    out.set(position, item.value(&mut vm, &exec)?)?;
                }
            }
            out.truncate(width);
            kept.push((kept.len() as i64, out));
        }
        Ok(kept)
    }

    /// One row's output. In the `FIRST` phase of a sort, a computed SELECT
    /// item that `read` does not hold is left NULL, and one more column
    /// follows for the row's place
    #[inline]
    fn project_row<const FIRST: bool>(
        &self,
        vm: &mut ExprVM,
        row: &Row,
        run: &PreparedRunner<'_>,
        read: &[usize],
        bound: &mut OutputsBound,
    ) -> Result<Row> {
        let values = Vec::with_capacity(self.outputs.len() + usize::from(FIRST));
        self.project_into::<FIRST>(vm, row, run, read, bound, values, 0)
    }

    /// [`Self::project_row`] built in `values`, an empty buffer whose room
    /// a caller may keep across rows; in the `FIRST` phase `place` is the
    /// row's place
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn project_into<const FIRST: bool>(
        &self,
        vm: &mut ExprVM,
        row: &Row,
        run: &PreparedRunner<'_>,
        read: &[usize],
        bound: &mut OutputsBound,
        mut values: Vec<Value>,
        place: i64,
    ) -> Result<Row> {
        let exec = run.exec_over(row, &run.base).with_subquery_executor(run);
        for (position, output) in self.outputs.iter().enumerate() {
            let value = match output {
                Output::Column(i) => row.get(*i).cloned().unwrap_or_else(Value::null_unknown),
                Output::Program(_) | Output::Block(_) if FIRST && !read.contains(&position) => {
                    Value::null_unknown()
                }
                Output::Program(computed) | Output::Key(computed) | Output::Block(computed) => {
                    Self::output_item(run, bound, computed).value(vm, &exec)?
                }
                Output::AliasKey(..) => Value::null_unknown(),
                Output::Copy(item) => values
                    .get(*item)
                    .cloned()
                    .unwrap_or_else(Value::null_unknown),
            };
            values.push(value);
        }
        if FIRST {
            values.push(Value::Integer(place));
        }
        let mut out = Row::from_values(values);
        if !self.alias_keys {
            return Ok(out);
        }
        for (position, output) in self.outputs.iter().enumerate() {
            if let Output::AliasKey(computed, _) = output {
                let mut exec = run.exec_over(row, &run.base).with_subquery_executor(run);
                exec.row2 = Some(&out);
                let key = vm.execute(Self::bound_program(run, bound, computed), &exec)?;
                out.set(position, key)?;
            }
        }
        Ok(out)
    }

    /// No output bound yet, for one run: a slot for each output a run binds
    fn unbound(&self) -> OutputsBound {
        (0..self.slots).map(|_| None).collect()
    }

    /// The item of `computed`, bound to `run` when a run binds it
    #[inline]
    fn output_item<'b>(
        run: &PreparedRunner<'_>,
        bound: &'b mut OutputsBound,
        computed: &'b Computed,
    ) -> &'b Item {
        match computed.slot.and_then(|slot| bound.get_mut(slot)) {
            Some(slot) => &BoundOutput::current(slot, run, &computed.program).item,
            None => &computed.item,
        }
    }

    /// The program of `computed`, bound to `run` when a run binds it
    #[inline]
    fn bound_program<'b>(
        run: &PreparedRunner<'_>,
        bound: &'b mut OutputsBound,
        computed: &'b Computed,
    ) -> &'b SharedProgram {
        match computed.slot.and_then(|slot| bound.get_mut(slot)) {
            Some(slot) => {
                &BoundOutput::current(slot, run, &computed.program)
                    .bound
                    .program
            }
            None => &computed.program,
        }
    }
}

/// An output's program bound to one run, and the item the bound program reads
struct BoundOutput {
    bound: Bound,
    item: Item,
}

impl BoundOutput {
    /// `slot`'s output bound to `run`, bound first from `program` when no row
    /// computed it yet and again when a block it asks was read since
    #[inline]
    fn current<'s>(
        slot: &'s mut Option<Self>,
        run: &PreparedRunner<'_>,
        program: &SharedProgram,
    ) -> &'s Self {
        // A binding that waits for no block stays as it is for the run
        if !slot.as_ref().is_some_and(|o| o.bound.pending.is_empty()) {
            Self::refresh(slot, run, program);
        }
        slot.get_or_insert_with(|| Self::bind(run, program))
    }

    /// [`Self::current`] binding `slot`'s output for the first time or again
    #[inline(never)]
    fn refresh(slot: &mut Option<Self>, run: &PreparedRunner<'_>, program: &SharedProgram) {
        let output = slot.get_or_insert_with(|| Self::bind(run, program));
        if run.rebound(&mut output.bound) {
            output.item = Item::of(CompactArc::clone(&output.bound.program));
        }
    }

    /// `program` bound to all `run` knows now, and the item it reads
    fn bind(run: &PreparedRunner<'_>, program: &SharedProgram) -> Self {
        let bound = run.bind(program);
        let item = Item::of(CompactArc::clone(&bound.program));
        Self { bound, item }
    }
}

/// Each output's program bound to one run, once a row computes it
type OutputsBound = SmallVec<[Option<BoundOutput>; 4]>;

impl PreparedSelect {
    /// Prepare `stmt` over its table, named `scope_name` and holding
    /// `columns`, for executions with `param_count` positional parameters;
    /// `keyed_branch` when it is a set operation's first branch whose rows
    /// the whole one's DISTINCT ON reads by the layout. A `stored` table's
    /// rows have row ids. A view only its run names runs when the caller
    /// `runs`
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare(
        executor: &Executor,
        ctx: &ExecutionContext,
        stmt: &SelectStatement,
        (schema, stored): (&Schema, bool),
        scope_name: &SmartString,
        param_count: usize,
        (epoch, runs): (u64, bool),
        keyed_branch: bool,
    ) -> Result<Self> {
        let registry = global_registry();
        let grouping = distinct_as_grouping(stmt, schema);
        let stmt = grouping.as_ref().unwrap_or(stmt);
        let scope = match stored {
            true => ScopeTable::of_table(scope_name.clone(), schema, names_rowid(stmt))?,
            false => ScopeTable::of(scope_name.clone(), schema),
        };
        // A statement with window functions reads its rows as a SELECT * of
        // them would, and its window step computes the SELECT list over them
        let windowed = Self::computes_windows(stmt);
        // A statement that aggregates its rows reads them as the windowed
        // one does, its calls computed over them and its windows over the
        // groups
        let aggregated = Self::aggregates(stmt);
        // A DISTINCT ON key the list does not compute rides along as a
        // hidden item, computed over the rows or the groups
        let computed_stmt = (windowed || aggregated).then(|| {
            Executor::with_distinct_on_items(stmt, &get_classification(stmt))
                .unwrap_or_else(|| stmt.clone())
        });
        let computed = computed_stmt.as_ref().unwrap_or(stmt);
        let rows_stmt;
        let written = stmt;
        let stmt = match windowed || aggregated {
            true => {
                rows_stmt = Self::rows_of(stmt);
                &rows_stmt
            }
            false => stmt,
        };
        let scopes = [&scope];
        let chain = Chain { scopes: &scopes };
        let mut builder = Builder {
            executor,
            ctx,
            next_slot: param_count,
            subqueries: Vec::new(),
            max_param: 0,
            keeps_holes: false,
            where_slots: Vec::new(),
            projected_from: None,
            projected_reads: SmallVec::new(),
            ctes: Vec::new(),
            runs,
            trying: false,
        };
        let mut work = Rewritten::default();
        let mut run_slots = Vec::new();
        let parts = match stmt.where_clause.as_deref() {
            Some(where_clause) => {
                // A WHERE reads the aliases the statement writes, not the
                // rows' own list an aggregating or windowed one reads by
                let where_clause = with_aliases(where_clause, &written.columns, &scope.columns);
                builder.statement_where(&chain, schema, &where_clause, &mut work, &mut run_slots)?
            }
            None => WhereParts::every_row(),
        };
        // The SELECT items and ORDER BY keys holding subqueries, rewritten for
        // the blocks; an uncorrelated value they read is a run slot, read once
        // before the statement reads a row
        let first_output_block = builder.subqueries.len();
        let mut output = |expr: &Expression| -> Result<Option<Expression>> {
            if !mentions_subquery(expr) {
                return Ok(None);
            }
            let rewritten = builder.rewrite(&chain, None, expr, &mut Rewritten::default())?;
            builder.slotted(&rewritten, &mut run_slots).map(Some)
        };
        let select = stmt
            .columns
            .iter()
            .map(|column| output(unaliased(column)))
            .collect::<Result<Vec<_>>>()?;
        // A key that is a SELECT item holding subqueries reads that item,
        // so its blocks and run slots are the item's
        let repeats = |key: &Expression| {
            mentions_subquery(key)
                && stmt
                    .columns
                    .iter()
                    .any(|c| ExprKey::of(unaliased(c)) == ExprKey::of(key))
        };
        let width = scope.columns.len();
        let shown = star_width(&scope, width);
        let items = projected_aliases(stmt, &scope.columns, |_| shown);
        // Only a key holding a subquery reads the projected row's aliases
        let keyed = stmt
            .order_by
            .iter()
            .map(|ob| &ob.expression)
            .chain(&stmt.distinct_on)
            .any(mentions_subquery);
        let key_scope = keyed.then(|| scope.with_items(&items));
        let key_scopes = [key_scope.as_ref().unwrap_or(&scope)];
        let key_chain = Chain {
            scopes: &key_scopes,
        };
        let mut keys = |exprs: &mut dyn Iterator<Item = &Expression>| {
            let mut rewritten = Vec::new();
            let mut reads = Vec::new();
            for key in exprs {
                let (key, read) = match repeats(key) {
                    true => (None, SmallVec::new()),
                    false => builder.key(&key_chain, width, key, &mut run_slots)?,
                };
                rewritten.push(key);
                reads.push(read);
            }
            Ok::<_, Error>((rewritten, reads))
        };
        let (order_by, order_reads) = keys(&mut stmt.order_by.iter().map(|ob| &ob.expression))?;
        let (distinct_on, distinct_reads) = keys(&mut stmt.distinct_on.iter())?;
        let output_blocks = first_output_block..builder.subqueries.len();
        let source = builder.prepare_source_values(stmt, |b, chain, value| {
            b.rewrite(chain, None, value, &mut Rewritten::default())
        })?;
        let mut read_as = KeyMap::default();
        parts.read_as(schema, &mut read_as);
        let own = CompileContext::bound(registry)
            .with_prepared_subqueries()
            .with_read_as(&read_as);
        let compile = |expr: &Expression| compile_with(&own, expr);
        let source_values = source
            .map(|rows| source_programs(&rows, compile))
            .transpose()?;
        let where_programs = parts.programs(compile)?;
        let run_slots = run_slots
            .iter()
            .map(|(slot, value)| compile(value).map(|p| (*slot, p)))
            .collect::<Result<Vec<_>>>()?;
        let (projection, extra_names, extra_sources) = PreparedProjection::prepare(
            executor,
            stmt,
            &chain,
            &select,
            KeyReads {
                rewritten: [&order_by, &distinct_on],
                items: &items,
                keys: [&order_reads, &distinct_reads],
            },
        )?;
        for column in stmt
            .columns
            .iter()
            .chain(stmt.order_by.iter().map(|ob| &ob.expression))
            .chain(&stmt.distinct_on)
        {
            builder.note_params(unaliased(column));
        }
        let (blocks, holes) = builder.finish(param_count, run_slots)?;
        let ahead = output_blocks
            .filter(|&id| {
                let sq = &blocks.subqueries[id];
                sq.parent.is_none() && sq.member_set_test().is_some()
            })
            .map(|id| u16::try_from(id).map_err(|_| Error::internal("too many subqueries")))
            .collect::<Result<Vec<_>>>()?;
        // The SELECT items holding subqueries as rewritten, their
        // uncorrelated values run slots
        let written_items = &select;
        // Over one table `t.*` is `*`, the projection's expansion; the
        // names' prefix rule for a joined `t.*` would drop columns
        let select: std::borrow::Cow<[Expression]> = if stmt
            .columns
            .iter()
            .any(|c| matches!(c, Expression::QualifiedStar(_)))
        {
            stmt.columns
                .iter()
                .map(|c| match c {
                    Expression::QualifiedStar(star) => Expression::Star(StarExpression {
                        token: star.token.clone(),
                    }),
                    other => other.clone(),
                })
                .collect()
        } else {
            std::borrow::Cow::Borrowed(&stmt.columns)
        };
        let mut output_columns =
            executor.get_output_column_names(&select, &scope.columns, Some(scope_name));
        let visible = output_columns.len();
        output_columns.extend(extra_names);
        // The layout an ORDER BY or DISTINCT ON binds its names by, built
        // with the plan
        let layout = (keyed_branch || !stmt.order_by.is_empty() || !stmt.distinct_on.is_empty())
            .then(|| {
                let mut layout = Executor::select_layout(&select, &scope.columns, Some(scope_name));
                layout.sources.extend(extra_sources);
                CompactArc::new(layout)
            });
        // Each ORDER BY key as the output column it sorts by, when every key is one
        let order_keys = (!stmt.order_by.is_empty())
            .then(|| {
                let (mapped, _) =
                    executor.order_by_columns(stmt, &output_columns, layout.as_deref(), false);
                mapped
                    .into_iter()
                    .zip(&stmt.order_by)
                    .map(|(column, ob)| column.map(|c| (Some(c), ob.ascending, ob.nulls_first)))
                    .collect::<Option<Vec<_>>>()
            })
            .flatten();
        // A DISTINCT ON keeps a row per key of every sorted row, and only then
        // the LIMIT's
        let sort = match stmt.limit.is_some() && order_keys.is_some() && stmt.distinct_on.is_empty()
        {
            true => Step::TopN,
            false => Step::Sort,
        };
        let mut where_ = parts.prepare(where_programs, &blocks, schema, scope.widens());
        let mut steps = SmallVec::new();
        if stmt.limit.is_some() || stmt.offset.is_some() {
            steps.push(Step::Limit);
        }
        // DISTINCT ON keeps a row per key of the sorted rows; DISTINCT is
        // taken before the sort
        if !stmt.distinct_on.is_empty() {
            steps.push(Step::DistinctOn);
        }
        let distinct = stmt.distinct && stmt.distinct_on.is_empty();
        let mut plan = None;
        if let Some(source) = executor.source_line(stmt, ctx)? {
            // The source's line shows the WHERE its rows pass whole
            if aggregated {
                steps = Self::aggregate_steps(written, false);
            } else if windowed {
                steps = Self::window_steps(written, false);
            } else {
                if !stmt.order_by.is_empty() {
                    steps.push(sort);
                }
                if distinct {
                    steps.push(Step::Distinct);
                }
                steps.push(Step::Project);
            }
            let read = Read::Source(source);
            plan = Some(Plan { steps, read });
        } else if let Ok(store) = executor.engine.get_version_store(&schema.table_name) {
            // A set's members and a narrowing's rows are known to a run, which
            // picks its read over them; a block's answer is a run slot, a
            // value the rule takes as a parameter's
            let sets = !where_.sets.is_empty() || where_.narrowing.is_some();
            if sets {
                if !stmt.order_by.is_empty() {
                    steps.push(sort);
                }
                if distinct {
                    steps.push(Step::Distinct);
                }
                steps.push(Step::Project);
                let filtered = where_.conjuncts > where_.pushed;
                if filtered {
                    steps.push(Step::Filter);
                }
                if windowed && !aggregated {
                    steps = Self::window_steps(written, filtered);
                }
                if aggregated {
                    steps = Self::aggregate_steps(written, filtered);
                }
                plan = Some(Plan {
                    steps,
                    read: Read::Scan(None),
                });
            } else {
                // A LIMIT stops the read of rows no step after it reorders or counts
                let stops = stmt.limit.is_some()
                    && stmt.order_by.is_empty()
                    && !stmt.distinct
                    && !aggregated
                    && !windowed;
                let scan = Some(scan_choice(&store, schema, where_.pushdown.as_ref(), stops));
                // A block reads columns of the row that the WHERE's own
                // names do not show
                if blocks.subqueries.is_empty() {
                    // An aggregate's or a window's calls read only the
                    // columns the statement as written names
                    let reads = if aggregated || windowed {
                        written
                    } else {
                        stmt
                    };
                    where_.needed = needed_columns(
                        reads,
                        reads.where_clause.as_deref(),
                        schema.columns.iter().map(|c| c.name_lower.as_str()),
                    );
                }
                // A DISTINCT reads every row before its LIMIT counts them
                let ordered = Executor::ordered_read_column(stmt)
                    .filter(|(column, ..)| {
                        stmt.limit.is_some() && !stmt.distinct && schema.has_column(column)
                    })
                    .and_then(|(column, ascending, _)| {
                        ordered_read(
                            &store,
                            schema,
                            (column, ascending),
                            where_.pushdown.as_ref(),
                            where_.pushed == where_.conjuncts,
                            stmt.offset.is_some(),
                        )
                    })
                    .or_else(|| {
                        let (keys, _) = Executor::ordered_read_keys(stmt)?;
                        let columns: SmallVec<[&str; 4]> = keys.iter().map(|&(c, _)| c).collect();
                        let present = columns.iter().all(|column| schema.has_column(column));
                        (stmt.limit.is_some() && !stmt.distinct && present)
                            .then(|| {
                                keys_ordered_read(
                                    &store,
                                    &columns,
                                    where_.pushdown.as_ref(),
                                    where_.pushed == where_.conjuncts,
                                )
                            })
                            .flatten()
                    });
                // An ORDER BY of a vector distance under a LIMIT reads the
                // nearest rows first; the key is the item the ORDER BY binds
                let bound = order_keys.as_deref().and_then(|keys| {
                    let (column, ..) = keys.first()?;
                    let item = layout.as_deref()?.sources.get((*column)?)?.item;
                    Some(item)
                });
                let nearest = bound
                    .filter(|_| ordered.is_none() && stmt.limit.is_some() && !stmt.distinct)
                    .and_then(|item| {
                        let call = Executor::vector_distance_order(stmt, item)?;
                        // A query vector an uncorrelated block gives is a run
                        // slot by now, a parameter the run binds: the key as
                        // rewritten names it. The column stays as written
                        let written = match item {
                            Some(item) => written_items.get(item),
                            None => order_by.first(),
                        };
                        let slot = written
                            .and_then(Option::as_ref)
                            .and_then(Executor::vector_distance_call)
                            .and_then(|written| match written.arguments.get(1) {
                                Some(slot @ Expression::Parameter(_)) => Some(slot.clone()),
                                _ => None,
                            });
                        Some(match slot {
                            Some(slot) => {
                                let mut call = call.into_owned();
                                call.arguments[1] = slot;
                                std::borrow::Cow::Owned(call)
                            }
                            None => call,
                        })
                    })
                    .and_then(|call| nearest_read(&store, schema, &call));
                if ordered.is_none() && !stmt.order_by.is_empty() {
                    steps.push(sort);
                }
                if distinct {
                    steps.push(Step::Distinct);
                }
                steps.push(Step::Project);
                if where_.conjuncts > where_.pushed {
                    steps.push(Step::Filter);
                }
                let read = match (ordered, nearest) {
                    (Some(read), _) => Read::Ordered {
                        read,
                        otherwise: scan,
                        sort,
                    },
                    (None, Some(read)) => Read::Nearest {
                        read,
                        otherwise: scan,
                    },
                    (None, None) => Read::Scan(scan),
                };
                let classification = get_classification(stmt);
                let read = match distinct_values_column(stmt, &classification, schema) {
                    Some(column) => Read::DistinctValues {
                        column,
                        otherwise: Box::new(read),
                    },
                    None => read,
                };
                if windowed && !aggregated {
                    steps = Self::window_steps(written, where_.conjuncts > where_.pushed);
                }
                if aggregated {
                    steps = Self::aggregate_steps(written, where_.conjuncts > where_.pushed);
                }
                let kind = (windowed, aggregated, false);
                let read =
                    Self::rows_read_plan(executor, computed, kind, ctx, schema, &store, read)?;
                plan = Some(Plan { steps, read });
            }
        }
        let calls = match aggregated {
            true => Some(Self::held_calls(executor, computed)?),
            false => None,
        };
        let windows = HeldWindow::default();
        let window = (windowed && !aggregated)
            .then(|| {
                executor
                    .prepared_window_plan(computed, &scope.columns, ctx, &windows)
                    .ok()
                    .flatten()
            })
            .flatten();
        Ok(Self {
            validity: executor.select_validity(written, epoch),
            cte_scope: ctx.cte_scope(),
            columns: match scope.widens() {
                true => schema.column_names_arc(),
                false => scope.columns.clone(),
            },
            blocks,
            holes,
            where_,
            projection,
            ahead,
            output_columns: CompactArc::new(output_columns),
            visible,
            layout,
            order_keys,
            plan,
            constant_where: Self::constant_where(stmt, global_registry()),
            windowed,
            aggregated,
            distinct_grouped: grouping.is_some(),
            calls,
            feed: HeldFeed::new(),
            windows,
            computed: computed_stmt,
            quiet: None,
            window,
            source_values,
        })
    }

    /// Whether `stmt` computes window functions over the rows it reads, in
    /// its SELECT list, ORDER BY or DISTINCT ON keys
    fn computes_windows(stmt: &SelectStatement) -> bool {
        stmt.columns
            .iter()
            .chain(stmt.order_by.iter().map(|ob| &ob.expression))
            .chain(&stmt.distinct_on)
            .any(QueryClassification::expression_has_window_function)
    }

    /// Whether `stmt` aggregates its rows, as its classification says: one
    /// that groups is known without its lookup
    pub(crate) fn aggregates(stmt: &SelectStatement) -> bool {
        QueryClassification::groups(stmt) || get_classification(stmt).has_aggregation
    }

    /// Whether the runner aggregates `stmt`: it aggregates its rows and
    /// holds no subquery outside its WHERE, which the grouped family's
    /// blocks answer; its windows run over its groups, its WHERE's
    /// subqueries as its blocks
    pub(crate) fn runs_aggregate(stmt: &SelectStatement, shape: &QueryClassification) -> bool {
        !shape.grouped_has_subqueries && !shape.output_has_subqueries && Self::aggregates(stmt)
    }

    /// The steps of `stmt`, which aggregates its rows, over its read,
    /// outermost first: the finishing steps over its windows, over the
    /// groups its HAVING keeps, over the conjuncts the read did not take
    /// when `filter`
    fn aggregate_steps(stmt: &SelectStatement, filter: bool) -> SmallVec<[Step; 4]> {
        let mut inner = SmallVec::<[Step; 4]>::new();
        if stmt.distinct && stmt.distinct_on.is_empty() {
            inner.push(Step::Distinct);
        }
        if get_classification(stmt).has_window_functions {
            inner.push(Step::Window);
        }
        if stmt.having.is_some() {
            inner.push(Step::Having);
        }
        inner.push(Step::Aggregate);
        if filter {
            inner.push(Step::Filter);
        }
        Executor::finishing_steps(stmt, &inner)
    }

    /// The statement a windowed or aggregating `stmt` reads its rows by:
    /// every column of its table where its WHERE holds
    fn rows_of(stmt: &SelectStatement) -> SelectStatement {
        SelectStatement {
            distinct: false,
            distinct_on: Vec::new(),
            columns: vec![Expression::Star(StarExpression {
                token: Token::new(TokenType::Operator, "*", Position::default()),
            })],
            group_by: GroupByClause::default(),
            having: None,
            window_defs: Vec::new(),
            order_by: Vec::new(),
            limit: None,
            offset: None,
            set_operations: Vec::new(),
            ..stmt.clone()
        }
    }

    /// The steps of a windowed `stmt` over its read, outermost first: the
    /// finishing steps over the window step, over the conjuncts the read
    /// did not take when `filter`
    fn window_steps(stmt: &SelectStatement, filter: bool) -> SmallVec<[Step; 4]> {
        let mut steps = SmallVec::new();
        if stmt.limit.is_some() || stmt.offset.is_some() {
            steps.push(Step::Limit);
        }
        if !stmt.distinct_on.is_empty() {
            steps.push(Step::DistinctOn);
        }
        if !stmt.order_by.is_empty() {
            steps.push(match stmt.limit.is_some() && stmt.distinct_on.is_empty() {
                true => Step::TopN,
                false => Step::Sort,
            });
        }
        if stmt.distinct && stmt.distinct_on.is_empty() {
            steps.push(Step::Distinct);
        }
        steps.push(Step::Window);
        if filter {
            steps.push(Step::Filter);
        }
        steps
    }
}

/// A grouped or windowed statement whose clauses hold subqueries, prepared
/// once as blocks of its rows: the statement the grouped and window paths
/// run, with those clauses rewritten and each value read once a run slot
#[derive(Debug)]
pub struct PreparedGrouped {
    validity: PlanValidity,
    /// The CTEs its context bound
    cte_scope: CteScope,
    /// The table's schema the clauses were prepared over, or the columns of
    /// the rows of another source
    schema: CompactArc<Schema>,
    source: GroupedSource,
    blocks: PreparedBlocks,
    /// Each block's holes: an input block's read from the row it is asked
    /// of, any other's from the GROUP BY items of its group's row
    holes: HoleSet,
    /// The uncorrelated member blocks past its WHERE, read before any row;
    /// the WHERE's are read by the first row that reaches them
    ahead: Vec<u16>,
    /// The WHERE the table's rows pass before they group, or another
    /// source's rows when it holds subqueries
    where_: Option<PreparedWhere>,
    /// The table's read the window or aggregate rule chose
    read: Option<Read>,
    /// The aggregate calls, None when it does not aggregate
    calls: Option<PreparedCalls>,
    /// The programs feeding its calls, compiled by the first run
    feed: HeldFeed,
    /// The programs of its windows, which every plan of them holds
    windows: HeldWindow,
    /// The WHERE holds no subquery and a term that is a statement constant
    constant_where: bool,
    /// The plan of the windows it computes without grouping, made once when
    /// no run changes it; None makes it on each run
    window: Option<super::window::WindowPlan<'static>>,
    /// Its VALUES rows or table function arguments compiled over the blocks
    /// when a value holds a subquery; None evaluates them as written
    source_values: Option<SourcePrograms>,
    /// The keys computed over the rows the run returns, when a key reads an
    /// alias of an item that computing again would not give
    late: Option<Box<LateKeys>>,
    /// For a statement whose stars were written out, the item each written
    /// item comes from
    star_items: Option<Box<[usize]>>,
    pub(crate) stmt: SelectStatement,
    pub(crate) classification: Arc<super::query_classification::QueryClassification>,
}

/// Keys a grouped statement computes over each row its run returns, each
/// written into its column there, and their blocks' holes over that row
#[derive(Debug)]
pub(crate) struct LateKeys {
    keys: Vec<(usize, SharedProgram)>,
    holes: HoleSet,
}

impl LateKeys {
    /// Write each key into its column of every row of `rows`, the run's,
    /// its blocks asked through `run` and read over that row
    pub(crate) fn fill(
        &self,
        run: &PreparedRunner<'_>,
        rows: &mut RowVec,
        ctx: &ExecutionContext,
    ) -> Result<()> {
        let site = SiteRunner::new(run, &self.holes);
        let mut vm = ExprVM::new();
        for (_, row) in rows.iter_mut() {
            ctx.charge(DeadlineSite::LateKeys, 1)?;
            for (at, program) in &self.keys {
                let exec = run.exec_over(row, &run.base).with_subquery_executor(&site);
                let value = vm.execute(program, &exec)?;
                row.set(*at, value)?;
            }
        }
        Ok(())
    }
}

/// What a grouped statement's rows come from, which says what its blocks run
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GroupedSource {
    /// A table, whose scan answers a WHERE without subqueries
    Table,
    /// Another source's rows, whose WHERE the blocks run whole
    Rows,
    /// A join's rows, which its WHERE has already passed
    Joined,
}

/// One execution of a grouped statement of the family: its plan, and the
/// rows of a source that is not a base table with the name its scope bears
pub(crate) struct GroupedRun<'s> {
    pub(crate) held: Arc<PreparedGrouped>,
    source: Option<(StatementSource<'s>, SmartString)>,
    pruned: Option<bool>,
}

impl GroupedRun<'_> {
    /// The name the rows' scope bears, None over a base table
    pub(crate) fn scope_name(&self) -> Option<&str> {
        self.source.as_ref().map(|(_, name)| name.as_str())
    }
}

impl PreparedGrouped {
    /// Prepare `stmt` over the `scope` of its `source`'s rows, whose columns
    /// `schema` holds
    #[allow(clippy::too_many_arguments)]
    fn prepare(
        executor: &Executor,
        ctx: &ExecutionContext,
        stmt: &SelectStatement,
        scope: ScopeTable,
        schema: CompactArc<Schema>,
        source: GroupedSource,
        param_count: usize,
        epoch: u64,
    ) -> Result<Self> {
        let validity = executor.select_validity(stmt, epoch);
        // A DISTINCT ON key rides along as the hidden item it runs with
        let keyed = Executor::with_distinct_on_items(stmt, &get_classification(stmt));
        let stmt = keyed.as_ref().unwrap_or(stmt);
        // A window function in an ORDER BY key holding a subquery runs as a
        // hidden item, an unrepeatable alias the key reads after the windows
        let key_windows = with_key_windows(stmt, global_registry())?;
        let (stmt, window_keys) = match &key_windows {
            Some((stmt, keys)) => (stmt, keys.as_slice()),
            None => (stmt, &[][..]),
        };
        // A DISTINCT ON key rides as an item named by its identity, here or
        // where a caller keyed the statement, and reads as an ORDER BY key does
        let key_names: SmallVec<[String; 1]> = stmt
            .distinct_on
            .iter()
            .map(|key| ExprKey::of(key).hidden_column_name())
            .collect();
        let key_item = |column: &Expression| matches!(column, Expression::Aliased(a) if key_names.iter().any(|n| a.alias.value == *n));
        let scopes = [&scope];
        let chain = Chain { scopes: &scopes };
        let mut builder = Builder {
            executor,
            ctx,
            next_slot: param_count,
            subqueries: Vec::new(),
            max_param: 0,
            keeps_holes: true,
            where_slots: Vec::new(),
            projected_from: None,
            projected_reads: SmallVec::new(),
            ctes: Vec::new(),
            runs: true,
            trying: false,
        };
        let mut run_slots = Vec::new();
        fn rewrite(
            builder: &mut Builder<'_>,
            chain: &Chain<'_>,
            run_slots: &mut Vec<(usize, Expression)>,
            expr: &Expression,
        ) -> Result<Expression> {
            let rewritten = builder.rewrite_blocks(chain, expr)?;
            builder.slotted(&rewritten, run_slots)
        }
        // What each input row reads comes first: its blocks' holes read the row
        let mut work = Rewritten::default();
        let where_parts = match stmt.where_clause.as_deref() {
            Some(where_clause) if source != GroupedSource::Joined => {
                let where_clause = with_aliases(where_clause, &stmt.columns, &scope.columns);
                Some(builder.statement_where(
                    &chain,
                    &schema,
                    &where_clause,
                    &mut work,
                    &mut run_slots,
                )?)
            }
            None if source != GroupedSource::Joined => Some(WhereParts::every_row()),
            _ => None,
        };
        // The WHERE's blocks come first; a row that reaches one reads it
        let where_blocks = builder.subqueries.len();
        let opened_having = match stmt.having.as_deref() {
            Some(having) if mentions_subquery(having) => {
                Some(grouped_having(executor, stmt, having)?)
            }
            _ => None,
        };
        // Whether each block is asked of an input row, the WHERE's so far
        let mut input = vec![true; builder.subqueries.len()];
        fn input_rewrite(
            builder: &mut Builder<'_>,
            chain: &Chain<'_>,
            run_slots: &mut Vec<(usize, Expression)>,
            input: &mut Vec<bool>,
            expr: &Expression,
        ) -> Result<Expression> {
            input.resize(builder.subqueries.len(), false);
            let rewritten = rewrite(builder, chain, run_slots, expr)?;
            input.resize(builder.subqueries.len(), true);
            Ok(rewritten)
        }
        // The keys are refused as every grouping path refuses them; a SELECT
        // item holding a subquery that one names by alias or position groups
        let group_items = executor.parse_group_by(stmt, &[])?;
        let mut keys = vec![false; stmt.columns.len()];
        for key in grouping_items(stmt) {
            if let Some(at) = grouped_item(stmt, key) {
                let item = unaliased(&stmt.columns[at]);
                keys[at] |= mentions_subquery(item) && !expression_contains_aggregate(item);
            }
        }
        // A grouped SELECT item or GROUP BY expression holding a subquery is
        // rewritten where it is written; a SELECT item or HAVING written as
        // one reads the first of that identity
        let mut items = KeyMap::default();
        let mut grouped = vec![None; stmt.columns.len()];
        for ((column, &key), slot) in stmt.columns.iter().zip(&keys).zip(&mut grouped) {
            if key {
                let item = unaliased(column);
                let rewritten =
                    input_rewrite(&mut builder, &chain, &mut run_slots, &mut input, item)?;
                items
                    .entry(ExprKey::of(item))
                    .or_insert_with(|| rewritten.clone());
                *slot = Some(rewritten);
            }
        }
        let mut group_item = |item: &Expression| -> Result<Expression> {
            if !mentions_subquery(item) {
                return Ok(item.clone());
            }
            let rewritten = input_rewrite(&mut builder, &chain, &mut run_slots, &mut input, item)?;
            Ok(items
                .entry(ExprKey::of(item))
                .or_insert_with(|| rewritten.clone())
                .clone())
        };
        let group_by = match &stmt.group_by.modifier {
            GroupByModifier::GroupingSets(sets) => GroupByClause::grouping_sets(
                sets.iter()
                    .map(|set| set.iter().map(&mut group_item).collect())
                    .collect::<Result<_>>()?,
            ),
            modifier => GroupByClause {
                columns: stmt
                    .group_by
                    .columns
                    .iter()
                    .map(&mut group_item)
                    .collect::<Result<_>>()?,
                modifier: modifier.clone(),
            },
        };
        // An item the GROUP BY names is read for each input row, as rewritten
        // above, and so is every item of rows that do not group; any other
        // for each group
        let groups = grouped_block(stmt);
        // `window`: the run slots the window reads first are a named
        // window's, which raise their error once it runs over a row; an
        // aggregate's input slots are read as the rows group
        let mut window_slots = Vec::new();
        // An ORDER BY key reads the SELECT aliases after the row's columns,
        // each as its item computed again over the group's row
        let width = scope.columns.len();
        // How many columns of the projected row an item fills: a `t.*` the
        // columns of t, a `*` the row's
        let filled = |item: &Expression| match item {
            Expression::QualifiedStar(q) => scope
                .tables
                .iter()
                .find(|(name, _)| {
                    (name.as_ref()).is_some_and(|n| super::utils::eq_folded(&q.qualifier, n))
                })
                .map_or(0, |(_, start)| scope.shown(scope.table(*start).1).len()),
            Expression::Star(_) => star_width(&scope, width),
            _ => 1,
        };
        let aliases = projected_aliases(stmt, &scope.lower, filled);
        // The SELECT item at a position of the projected row
        let item_at = |position: usize| {
            let mut at = 0;
            for column in &stmt.columns {
                let wide = matches!(column, Expression::Star(_) | Expression::QualifiedStar(_));
                let next = at + filled(column);
                if position < next {
                    return (!wide).then(|| unaliased(column));
                }
                at = next;
            }
            None
        };
        // An alias of an item holding a subquery, a volatile one or a window
        // needs the value the row returns, which computing it again over the
        // group's row would not give: a key reading one reads that row
        let registry = global_registry();
        // Over rows that do not group, the row a key is asked of is the one
        // the run returns, so every alias reads its value there
        let unrepeatable = |position: usize| {
            !groups
                || item_at(position).is_some_and(|item| {
                    mentions_subquery(item)
                        || volatile(item, registry)
                        || QueryClassification::expression_has_window_function(item)
                })
        };
        let keyed = stmt
            .order_by
            .iter()
            .map(|ob| &ob.expression)
            .chain(stmt.columns.iter().filter(|c| key_item(c)).map(unaliased))
            .any(mentions_subquery);
        let key_scope = keyed.then(|| scope.with_items(&aliases));
        let key_scopes = [key_scope.as_ref().unwrap_or(&scope)];
        let key_chain = Chain {
            scopes: &key_scopes,
        };
        // A block asked of an input row reads no alias: the row holds no item
        let mut output = |over_group: &Chain<'_>,
                          expr: &Expression,
                          key: Option<&Expression>,
                          window: bool|
         -> Result<Expression> {
            if let Some(rewritten) = key {
                return Ok(rewritten.clone());
            }
            let (first, rewritten) = if !groups {
                let first = run_slots.len();
                let rewritten =
                    input_rewrite(&mut builder, over_group, &mut run_slots, &mut input, expr)?;
                (first, rewritten)
            } else {
                let read = read_inputs(expr, &items, &mut |call| {
                    input_rewrite(&mut builder, &chain, &mut run_slots, &mut input, call)
                })?;
                let first = run_slots.len();
                (
                    first,
                    rewrite(&mut builder, over_group, &mut run_slots, &read)?,
                )
            };
            if window {
                window_slots.extend(run_slots[first..].iter().map(|(slot, _)| *slot));
            }
            Ok(rewritten)
        };
        // The place in the run's row of the next column after `columns`
        let placed = |columns: &[Expression]| -> usize { columns.iter().map(filled).sum() };
        // Each key holding a subquery, by its column and its place in the run's
        // row, which a key reading an unrepeatable alias is computed at later
        let mut keyed_columns: SmallVec<[(usize, usize); 2]> = SmallVec::new();
        // An item holding a subquery keeps the name it is written under
        let mut columns = Vec::with_capacity(stmt.columns.len());
        for (column, key) in stmt.columns.iter().zip(&grouped) {
            let key = key.as_ref();
            columns.push(match column {
                column if !mentions_subquery(unaliased(column)) => column.clone(),
                Expression::Aliased(aliased) if key_item(column) => {
                    let read = alias_blocks(
                        &aliased.expression,
                        &key_chain,
                        width,
                        &stmt.columns,
                        &scope.lower,
                    )?;
                    keyed_columns.push((columns.len(), placed(&columns)));
                    Expression::Aliased(AliasedExpression {
                        token: aliased.token.clone(),
                        expression: Box::new(output(&key_chain, &read, key, false)?),
                        alias: aliased.alias.clone(),
                    })
                }
                Expression::Aliased(aliased) => Expression::Aliased(AliasedExpression {
                    token: aliased.token.clone(),
                    expression: Box::new(output(&chain, &aliased.expression, key, false)?),
                    alias: aliased.alias.clone(),
                }),
                column => {
                    let name = item_name(column);
                    Expression::Aliased(AliasedExpression {
                        token: Token::new(TokenType::Identifier, &name, Position::default()),
                        expression: Box::new(output(&chain, column, key, false)?),
                        alias: Identifier::new(
                            Token::new(TokenType::Identifier, &name, Position::default()),
                            &name,
                        ),
                    })
                }
            });
        }
        let having = match (&opened_having, stmt.having.as_deref()) {
            (Some(opened), _) => Some(Box::new(output(&chain, opened, None, false)?)),
            (None, other) => other.map(|having| Box::new(having.clone())),
        };
        // An ORDER BY key holding a subquery is computed for each group into a
        // column named by its identity, which the sort reads as the key
        let mut order_by = stmt.order_by.clone();
        for (at, ob) in order_by
            .iter_mut()
            .enumerate()
            .filter(|_| stmt.set_operations.is_empty())
        {
            if !mentions_subquery(&ob.expression) {
                continue;
            }
            // Its window functions read by the items carrying them
            let computed = window_keys
                .get(at)
                .and_then(Option::as_ref)
                .unwrap_or(&ob.expression);
            let name = ExprKey::of(&ob.expression).hidden_column_name();
            let token = Token::new(TokenType::Identifier, &name, Position::default());
            let column = Identifier::new(token.clone(), &name);
            if !columns
                .iter()
                .any(|c| matches!(c, Expression::Aliased(a) if a.alias.value == column.value))
            {
                let key = alias_blocks(computed, &key_chain, width, &stmt.columns, &scope.lower)?;
                keyed_columns.push((columns.len(), placed(&columns)));
                columns.push(Expression::Aliased(AliasedExpression {
                    token,
                    expression: Box::new(output(&key_chain, &key, None, false)?),
                    alias: column.clone(),
                }));
            }
            ob.expression = Expression::Identifier(column);
        }
        // A named window's keys and frame offsets an OVER reads are rewritten
        // as an OVER's own; the parts none reads are left out
        let mut window_defs = Executor::used_window_defs(stmt);
        for def in &mut window_defs {
            let keys = def
                .partition_by
                .iter_mut()
                .chain(def.order_by.iter_mut().map(|ob| &mut ob.expression))
                .chain(def.frame.iter_mut().flat_map(WindowFrame::offsets_mut));
            for expr in keys.filter(|expr| mentions_subquery(expr)) {
                *expr = output(&chain, expr, None, true)?;
            }
        }
        let blocks_read = builder.subqueries.len();
        let source_rows = builder.prepare_source_values(stmt, Builder::rewrite_blocks)?;
        let values = CompileContext::bound(global_registry()).with_prepared_subqueries();
        let source_values = source_rows
            .map(|rows| source_programs(&rows, |expr| compile_with(&values, expr)))
            .transpose()?;
        let run_slots = run_slots
            .iter()
            .map(|(slot, value)| compile_with(&values, value).map(|p| (*slot, p)))
            .collect::<Result<Vec<_>>>()?;
        let mut read_as = KeyMap::default();
        if let Some(parts) = &where_parts {
            parts.read_as(&schema, &mut read_as);
        }
        let own = CompileContext::bound(global_registry())
            .with_prepared_subqueries()
            .with_read_as(&read_as);
        let where_program = where_parts
            .as_ref()
            .map(|parts| parts.programs(|expr| compile_with(&own, expr)))
            .transpose()?;
        let (mut blocks, mut row_holes) = builder.finish(param_count, run_slots)?;
        blocks.window_slots = window_slots;
        // The statement the grouped run reads names its columns again
        let where_clause = where_parts
            .as_ref()
            .filter(|_| stmt.where_clause.is_some())
            .map(|parts| spelled_columns(&parts.clause, &scope))
            .transpose()?;
        let where_ = where_parts
            .zip(where_program)
            .map(|(parts, program)| parts.prepare(program, &blocks, &schema, scope.widens()));
        let mut run_stmt = SelectStatement {
            columns,
            having,
            group_by,
            where_clause: where_clause
                .map(Box::new)
                .or_else(|| stmt.where_clause.clone()),
            order_by,
            window_defs,
            ..stmt.clone()
        };
        // A set operation's DISTINCT ON key holding a subquery reads the whole
        // one's rows, after it: the run carries no column for it
        if !run_stmt.set_operations.is_empty() {
            run_stmt.distinct_on.retain(|key| !mentions_subquery(key));
        }
        // A key one of whose blocks, nested ones too, reads an alias of an
        // unrepeatable item is computed over the row the run returns, at its
        // place there, which the run's own projection holds as NULL
        // The place in the run's row of the alias a name reads, if it reads one
        let alias_at = |name: &Expression| match key_chain.resolve(name) {
            Ok(Some((0, column))) if column >= width => Some(column - width),
            _ => None,
        };
        let reads_alias = |written: &Expression, which: &dyn Fn(usize) -> bool| {
            let mut found = false;
            super::utils::visit_column_refs_outside(written, &|_| false, &mut |name| {
                found |= alias_at(name).is_some_and(which);
            });
            found
        };
        let reads_unrepeatable = |id: usize| {
            blocks.subqueries[id]
                .hole_written
                .iter()
                .any(|(_, written)| reads_alias(written, &unrepeatable))
        };
        let mut late_blocks = Vec::new();
        let mut late: Vec<(usize, Expression)> = Vec::new();
        let any_late =
            !keyed_columns.is_empty() && (0..blocks.subqueries.len()).any(&reads_unrepeatable);
        for &(index, at) in keyed_columns.iter().filter(|_| any_late) {
            let Some(Expression::Aliased(column)) = run_stmt.columns.get_mut(index) else {
                continue;
            };
            let (mut found, mut values) = (SmallVec::new(), Vec::new());
            outside_blocks(&column.expression, &mut found, &mut values);
            let mut asked = vec![false; blocks.subqueries.len()];
            for id in found {
                asked[usize::from(id)] = true;
            }
            for id in 0..asked.len() {
                let parent = blocks.subqueries[id].parent;
                asked[id] |= parent.is_some_and(|parent| asked[usize::from(parent)]);
            }
            if !(0..asked.len()).any(|id| asked[id] && reads_unrepeatable(id)) {
                continue;
            }
            late_blocks.resize(asked.len(), false);
            for (late, asked) in late_blocks.iter_mut().zip(asked) {
                *late |= asked;
            }
            let held = Expression::NullLiteral(NullLiteral {
                token: column.token.clone(),
            });
            late.push((at, std::mem::replace(&mut *column.expression, held)));
        }
        // Each value of the group a late key or its blocks read that is no
        // SELECT item, which the run's row then holds in a column of its own;
        // added before any hole counts its aggregates
        let mut group_reads: KeyMap<ExprKey, u16> = KeyMap::default();
        if !late.is_empty() {
            let mut read = |expr: &Expression| -> Result<()> {
                let key = ExprKey::of(expr);
                if group_reads.contains_key(&key) {
                    return Ok(());
                }
                let at = u16::try_from(placed(&run_stmt.columns))
                    .map_err(|_| Error::internal("too many columns in a grouped row"))?;
                let name = key.hidden_column_name();
                let token = Token::new(TokenType::Identifier, &name, Position::default());
                run_stmt
                    .columns
                    .push(Expression::Aliased(AliasedExpression {
                        token: token.clone(),
                        expression: Box::new(expr.clone()),
                        alias: Identifier::new(token, &name),
                    }));
                group_reads.insert(key, at);
                Ok(())
            };
            for (sq, _) in blocks
                .subqueries
                .iter()
                .zip(&late_blocks)
                .filter(|(_, late)| **late)
            {
                for (_, written) in &sq.hole_written {
                    if alias_at(written).is_some() {
                        continue;
                    }
                    // A value reading an alias is computed over the row: each
                    // other name it reads has a column of its own
                    if !reads_alias(written, &|_| true) {
                        read(written)?;
                        continue;
                    }
                    let mut names = Vec::new();
                    super::utils::visit_column_refs_outside(written, &|_| false, &mut |name| {
                        if alias_at(name).is_none() {
                            names.push(name.clone());
                        }
                    });
                    names.iter().try_for_each(&mut read)?;
                }
            }
            for (_, key) in &late {
                let (mut asked, mut values) = (SmallVec::new(), Vec::new());
                outside_blocks(key, &mut asked, &mut values);
                for expr in &values {
                    read(expr)?;
                }
            }
        }
        // The grouped run's row holds the aggregates after the group items,
        // in the order it parses them from the statement it runs; found once
        // a hole reads an alias
        let mut slots = None;
        // A group's row holds its GROUP BY items first, each holding the
        // column its key binds to when it is one. A hole reads an item holding
        // the column it binds to: between several, the one the grouped output
        // reads for what the block wrote, by that output's own keys and item
        // names, which it binds by text until it reads bound columns
        let held = held_columns(stmt, &chain);
        let names = read_names(&schema, scope.widens());
        let item_names = executor.resolve_group_by_column_names_new(
            &group_items,
            &names,
            &build_column_index_map(&names),
        );
        let item_keys = aggregate_slot_keys(&group_items, &[], &stmt.columns);
        let item_ctx = CompileContext::new(&item_names, global_registry());
        let item_of = |column: usize, reference: &Expression| -> Option<usize> {
            group_item_read(reference, column, &held, &item_keys, &item_ctx)
        };
        let slots_ctx = CompileContext::bound(global_registry());
        let mut holes = Vec::with_capacity(blocks.subqueries.len());
        let mut late_holes = Vec::new();
        for (id, sq) in blocks.subqueries.iter().enumerate() {
            // Over rows that do not group a late key's blocks are asked of a row too
            let late_input = !groups && late_blocks.get(id) == Some(&true);
            if input.get(id) == Some(&true) && !late_input {
                holes.push(std::mem::take(&mut row_holes.holes[id]));
                continue;
            }
            // A late key's block reads the run's row: an item, or a value of the
            // group held in a column of its own
            if late_blocks.get(id) == Some(&true) {
                let read = |written: &Expression| {
                    alias_at(written).or_else(|| {
                        group_reads
                            .get(&ExprKey::of(written))
                            .map(|&at| usize::from(at))
                    })
                };
                let late_read = sq
                    .hole_written
                    .iter()
                    .map(|(slot, written)| match read(written) {
                        Some(at) => Ok((*slot, Hole::Column(at))),
                        None => {
                            let over_row = over_late_row(written, &read)?;
                            Ok((*slot, Hole::Program(compile_with(&slots_ctx, &over_row)?)))
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                holes.push(Vec::new());
                late_holes.resize_with(id, Vec::new);
                late_holes.push(late_read);
                continue;
            }
            let mut grouped = Vec::with_capacity(sq.hole_written.len());
            for (slot, written) in &sq.hole_written {
                // Each alias's item over the group's row, its group items and
                // aggregates read from their slots
                let mut item = |position: usize| -> Result<Expression> {
                    if unrepeatable(position) {
                        return Err(Error::internal("an alias of an unrepeatable item"));
                    }
                    let item = item_at(position)
                        .ok_or_else(|| Error::internal("an alias without its item"))?;
                    if slots.is_none() {
                        let (aggregations, _) = executor.parse_aggregations(&run_stmt, None)?;
                        slots = Some(aggregate_slot_keys(
                            &group_items,
                            &aggregations,
                            &run_stmt.columns,
                        ));
                    }
                    over_items(item, &chain, &item_of, slots.as_ref())
                };
                let opened = open_items(written, &key_chain, width, &mut item)?;
                let read = match (opened, chain.resolve(written)) {
                    (Some(opened), _) => Hole::Program(compile_with(
                        &slots_ctx,
                        &over_items(&opened, &chain, &item_of, None)?,
                    )?),
                    (None, Ok(Some((_, column)))) => match item_of(column, written) {
                        Some(item) => Hole::Column(item),
                        None => return Err(ungrouped_column(&reference_name(written))),
                    },
                    _ => Hole::Program(compile_with(
                        &slots_ctx,
                        &over_items(written, &chain, &item_of, None)?,
                    )?),
                };
                grouped.push((*slot, read));
            }
            holes.push(grouped);
        }
        // A late key reads the run's row, each value of the group it reads in
        // its column
        let late = match late.is_empty() {
            true => None,
            false => {
                let over_row = CompileContext::new(&[], global_registry())
                    .with_prepared_subqueries()
                    .with_expression_aliases(group_reads);
                let keys = late
                    .iter()
                    .map(|(at, key)| compile_with(&over_row, key).map(|program| (*at, program)))
                    .collect::<Result<Vec<_>>>()?;
                late_holes.resize_with(blocks.subqueries.len(), Vec::new);
                let holes = HoleSet { holes: late_holes };
                Some(Box::new(LateKeys { keys, holes }))
            }
        };
        let ahead = (where_blocks..blocks_read)
            .filter(|&id| {
                let sq = &blocks.subqueries[id];
                sq.parent.is_none() && sq.member_set_test().is_some()
            })
            .map(|id| u16::try_from(id).map_err(|_| Error::internal("too many subqueries")))
            .collect::<Result<Vec<_>>>()?;
        let stmt = first_branch(run_stmt);
        let classification = super::query_classification::get_classification(&stmt);
        let (windowed, aggregated) = (
            classification.has_window_functions,
            classification.has_aggregation,
        );
        let read = match source {
            GroupedSource::Table => match executor.engine.get_version_store(&schema.table_name) {
                Ok(store) => Some(PreparedSelect::rows_read_plan(
                    executor,
                    &stmt,
                    (windowed, aggregated, true),
                    ctx,
                    &schema,
                    &store,
                    Read::Scan(None),
                )?),
                Err(_) => None,
            },
            GroupedSource::Rows | GroupedSource::Joined => None,
        };
        let calls = match aggregated {
            true => Some(PreparedSelect::held_calls(executor, &stmt)?),
            false => None,
        };
        let constant_where = PreparedSelect::constant_where(&stmt, global_registry());
        let windows = HeldWindow::default();
        let window = (windowed && !aggregated)
            .then(|| {
                executor
                    .prepared_window_plan(
                        &stmt,
                        &read_names(&schema, scope.widens()),
                        ctx,
                        &windows,
                    )
                    .ok()
                    .flatten()
            })
            .flatten();
        Ok(Self {
            validity,
            cte_scope: ctx.cte_scope(),
            schema,
            source,
            blocks,
            holes: HoleSet { holes },
            ahead,
            where_,
            read,
            calls,
            feed: HeldFeed::new(),
            windows,
            constant_where,
            window,
            source_values,
            late,
            star_items: None,
            classification,
            stmt,
        })
    }

    /// The keys computed over the rows the run returns, when there are any
    pub(crate) fn late_keys(&self) -> Option<&LateKeys> {
        self.late.as_deref()
    }

    /// The item each item of the statement it runs comes from, when its
    /// stars were written out
    pub(crate) fn star_items(&self) -> Option<&[usize]> {
        self.star_items.as_deref()
    }

    /// Whether the statement reads run slots, which its parameters then
    /// carry beside the blocks'
    pub(crate) fn reads_run_slots(&self) -> bool {
        !self.blocks.run_slots.is_empty()
    }

    /// The names its table's rows are read under, the row id slot included
    pub(crate) fn read_names(&self, schema: &Schema) -> CompactArc<Vec<String>> {
        read_names(schema, self.where_.as_ref().is_some_and(|w| w.widen))
    }

    /// Whether the statement computes windows over its rows without
    /// grouping them; else it groups them, and computes its windows over
    /// the groups
    fn windows_alone(&self) -> bool {
        self.classification.has_window_functions && !self.classification.has_aggregation
    }

    /// What a run reads its source's rows by, its output asking the blocks;
    /// None over a join's rows, which its WHERE has passed
    fn rows_read(&self) -> Option<RowsRead<'_>> {
        Some(RowsRead {
            where_: self
                .where_
                .as_ref()
                .filter(|_| self.source != GroupedSource::Joined)?,
            read: self.read.as_ref(),
            calls: self.calls.as_ref(),
            feed: Some(&self.feed),
            windows: Some(&self.windows),
            windowed: self.classification.has_window_functions,
            constant_where: self.constant_where,
            pruned: None,
            source_values: self.source_values.as_deref(),
            blocks: true,
            distinct_grouped: false,
        })
    }

    /// SchemaChanged when `schema`, which the table's rows were read with,
    /// does not hold the columns the clauses were prepared over
    pub(crate) fn table_fits(&self, schema: &CompactArc<Schema>) -> Result<()> {
        if CompactArc::ptr_eq(&self.schema, schema) || self.schema.columns == schema.columns {
            return Ok(());
        }
        Err(Error::SchemaChanged {
            table: schema.table_name.clone(),
        })
    }
}

impl Executor {
    /// The plan's prepared grouped statement, with the rows of its source
    /// read now when that is not a base table; prepared now when the plan
    /// holds none for this schema, parameter count and source columns. None
    /// when the statement's blocks read a column outside its groups
    pub(crate) fn prepared_grouped<'s>(
        &self,
        plan: Option<&NestedPlan>,
        stmt: &'s SelectStatement,
        ctx: &'s ExecutionContext,
    ) -> Result<Option<GroupedRun<'s>>> {
        let epoch = self.engine.schema_epoch();
        let compiled = plan.map(NestedPlan::slot);
        let held = compiled
            .map(|slot| slot.read())
            .and_then(|guard| match &*guard {
                CompiledExecution::PreparedGrouped(p)
                    if p.validity.holds(&*self.engine, epoch)
                        && p.cte_scope.holds(ctx)
                        && p.blocks.param_count == ctx.params().len() =>
                {
                    Some(Arc::clone(p))
                }
                _ => None,
            });
        // A table held a plan that still holds, so no view took its name since
        let base_table = match stmt.table_expr.as_deref() {
            Some(Expression::TableSource(ts))
                if ts.as_of.is_none() && !ctx.has_cte_by_lower(&ts.name.value_lower) =>
            {
                Some(ts)
            }
            _ => None,
        };
        if let Some(held) = held
            .as_ref()
            .filter(|p| p.source == GroupedSource::Table && base_table.is_some())
        {
            return Ok(Some(GroupedRun {
                held: Arc::clone(held),
                source: None,
                pruned: None,
            }));
        }
        let inner_ctx = ctx.with_incremented_query_depth();
        // A grouped statement reads every row as it runs
        let read = (None, true);
        let OpenedSource {
            source,
            scope_name,
            pruned,
        } = self.read_source(stmt, plan, ctx, &inner_ctx, read)?;
        let scope_name = scope_name.cloned().unwrap_or_default();
        let columns = source.as_ref().and_then(StatementSource::columns);
        if let Some(held) = held.filter(|p| {
            p.source == GroupedSource::Rows
                && columns.is_some_and(|columns| *p.schema.column_names_arc() == columns)
        }) {
            return Ok(Some(GroupedRun {
                held,
                source: source.map(|source| (source, scope_name)),
                pruned,
            }));
        }
        let (schema, kind) = match (columns, base_table) {
            (Some(columns), _) => (
                CompactArc::new(untyped_schema(&scope_name, columns)),
                GroupedSource::Rows,
            ),
            (None, Some(ts)) => (
                self.prepared_table(&ts.name.value_lower, ctx, None)?
                    .schema_arc(),
                GroupedSource::Table,
            ),
            (None, None) => return Err(Error::internal("a grouped statement without one table")),
        };
        let scope = match kind {
            GroupedSource::Table => {
                ScopeTable::of_table(scope_name.clone(), &schema, names_rowid(stmt))?
            }
            _ => ScopeTable::of(scope_name.clone(), &schema),
        };
        let prepared = Arc::new(PreparedGrouped::prepare(
            self,
            ctx,
            stmt,
            scope,
            schema,
            kind,
            ctx.params().len(),
            epoch,
        )?);
        if let Some(mut guard) = compiled.map(|slot| slot.write())
            && matches!(
                &*guard,
                CompiledExecution::Unknown
                    | CompiledExecution::NotOptimizable(_)
                    | CompiledExecution::PreparedGrouped(_)
            )
        {
            *guard = CompiledExecution::PreparedGrouped(Arc::clone(&prepared));
        }
        Ok(Some(GroupedRun {
            held: prepared,
            source: source.map(|source| (source, scope_name)),
            pruned,
        }))
    }

    /// A grouped join statement prepared over the joined `columns` its join
    /// path laid out: over the scope its `blocks` hold, else from its
    /// `leaves` and `sides`, as `of_join_columns` takes them; None when they
    /// do not line up
    pub(crate) fn prepare_grouped_join(
        &self,
        stmt: &SelectStatement,
        columns: &[String],
        (leaves, sides): (&[JoinLeaf], (usize, usize)),
        blocks: Option<&JoinBlocks>,
        ctx: &ExecutionContext,
    ) -> Result<Option<PreparedGrouped>> {
        let scope = match blocks {
            Some(blocks) => Some(blocks.scope.by_position()),
            None => ScopeTable::of_join_columns(columns, leaves, sides),
        };
        let Some(scope) = scope else {
            return Ok(None);
        };
        // The windows lay out the rows by the stars written out, as a
        // statement that does not group shows them
        let classification = get_classification(stmt);
        let stars = match blocks {
            Some(blocks) if !classification.has_aggregation && !classification.has_group_by => {
                blocks.written_stars(stmt, columns)?
            }
            _ => None,
        };
        let prepared = PreparedGrouped::prepare(
            self,
            ctx,
            stars.as_ref().map_or(stmt, |(written, _)| written),
            scope,
            CompactArc::new(untyped_schema("", columns)),
            GroupedSource::Joined,
            ctx.params().len(),
            self.engine.schema_epoch(),
        )?;
        Ok(Some(PreparedGrouped {
            star_items: stars.map(|(_, items)| items),
            ..prepared
        }))
    }

    /// Whether the plan holds a grouped statement prepared for the current
    /// schema, which puts the statement in the family without walking it
    pub(crate) fn holds_prepared_grouped(
        &self,
        compiled: Option<&RwLock<CompiledExecution>>,
        ctx: &ExecutionContext,
    ) -> bool {
        compiled
            .map(|slot| slot.read())
            .is_some_and(|guard| match &*guard {
                CompiledExecution::PreparedGrouped(p) => {
                    p.validity.holds(&*self.engine, self.engine.schema_epoch())
                        && p.cte_scope.holds(ctx)
                        && p.blocks.param_count == ctx.params().len()
                }
                CompiledExecution::PreparedJoin(p) => {
                    p.validity.holds(&*self.engine, self.engine.schema_epoch())
                        && p.cte_scope.holds(ctx)
                        && p.holds_grouped()
                }
                _ => false,
            })
    }

    /// One execution's run of a grouped statement's blocks, each value read
    /// once and each set the output tests read before any row; None when a
    /// table they read no longer has the columns they were prepared for
    pub(crate) fn grouped_runner<'a>(
        &'a self,
        held: &'a PreparedGrouped,
        ctx: &'a ExecutionContext,
    ) -> Result<Option<PreparedRunner<'a>>> {
        let inner_ctx = ctx.with_incremented_query_depth();
        let Some(tables) = PreparedRunner::open_tables(self, &held.blocks, &inner_ctx, None)?
        else {
            return Ok(None);
        };
        let mut runner = PreparedRunner::new(
            self,
            &held.blocks,
            &held.holes,
            ctx,
            std::borrow::Cow::Owned(inner_ctx),
            tables,
            None,
            None,
        );
        runner.fill_run_slots()?;
        runner.read_ahead(&held.ahead, &held.holes)?;
        Ok(Some(runner))
    }
}

/// The WHERE and SET of an UPDATE or DELETE, or the VALUES of an INSERT,
/// whose subqueries run prepared, compiled against its target's columns over
/// one set of blocks
#[derive(Debug)]
pub struct PreparedDml {
    pub(crate) validity: PlanValidity,
    /// The CTEs its context bound
    cte_scope: CteScope,
    /// The target's columns at preparation
    columns: CompactArc<Vec<String>>,
    /// Whether each row read carries its row id past its columns
    widen: bool,
    blocks: PreparedBlocks,
    holes: HoleSet,
    where_: Option<PreparedWhere>,
    /// The access the WHERE's scan reads by, decided at preparation, for a
    /// WHERE whose scan no run adds conjuncts to
    scan: Option<ScanChoice>,
    /// Each SET value with the column it writes
    sets: Vec<(usize, SharedProgram)>,
    /// Each VALUES row's programs, None for a value without a subquery
    values: Vec<Vec<Option<SharedProgram>>>,
    /// An INSERT's ON CONFLICT DO UPDATE, None without a subquery there
    conflict: Option<PreparedConflict>,
    /// The RETURNING, None without a subquery there
    returning: Option<PreparedReturning>,
    /// An UPDATE's CHECK constraints reading a column it sets, compiled by
    /// the first run that compiles them all
    checks: std::sync::OnceLock<Arc<Vec<super::dml::CompiledCheck>>>,
}

/// A statement's RETURNING values over the row it returns, one program for
/// each column of its result
#[derive(Debug)]
struct PreparedReturning {
    /// The target's columns the row returned is laid out for
    columns: CompactArc<Vec<String>>,
    /// The names of the result's columns, shared by every execution
    names: CompactArc<Vec<String>>,
    programs: Vec<SharedProgram>,
}

/// An INSERT's ON CONFLICT SET values and DO UPDATE WHERE, over the row
/// met joined with the excluded row
struct PreparedConflict {
    /// The target's columns the joined row is laid out for
    columns: CompactArc<Vec<String>>,
    upsert: Arc<super::dml::CompiledUpsert>,
}

impl std::fmt::Debug for PreparedConflict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedConflict")
            .field("columns", &self.columns)
            .finish_non_exhaustive()
    }
}

/// The ON CONFLICT DO UPDATE of `stmt`, an INSERT into `table` of `schema`
pub(crate) struct ConflictSites<'e> {
    pub(crate) table: &'e SmartString,
    pub(crate) schema: &'e Schema,
    pub(crate) stmt: &'e InsertStatement,
}

/// The RETURNING `values` of a statement writing `table` of `schema`
pub(crate) struct ReturningSites<'e> {
    pub(crate) table: &'e str,
    pub(crate) schema: &'e Schema,
    pub(crate) values: &'e [Expression],
}

/// The values of a RETURNING the family walks: each without its alias, a
/// `*` left out
pub(crate) fn returning_values(returning: &[Expression]) -> impl Iterator<Item = &Expression> {
    returning
        .iter()
        .map(unaliased)
        .filter(|value| !matches!(value, Expression::Star(_)))
}

impl PreparedDml {
    /// Prepare the WHERE, `sets`, `values`, `conflict` and `returning` of a
    /// statement over its target `schema`, named `scope_name`, for executions with
    /// `param_count` parameters; a view only its run names runs when `runs`
    #[allow(clippy::too_many_arguments)]
    fn prepare(
        executor: &Executor,
        ctx: &ExecutionContext,
        schema: &Schema,
        scope_name: &SmartString,
        where_clause: Option<&Expression>,
        sets: &[(usize, &Expression)],
        values: &[impl AsRef<[Expression]>],
        conflict: Option<&ConflictSites<'_>>,
        returning: Option<&ReturningSites<'_>>,
        (param_count, epoch, runs): (usize, u64, bool),
    ) -> Result<Self> {
        let targets = [schema.table_name.as_str()]
            .into_iter()
            .chain(conflict.map(|sites| sites.table.as_str()))
            .chain(returning.map(|sites| sites.table))
            .collect::<SmallVec<[&str; 3]>>();
        let conflict_exprs = conflict.into_iter().flat_map(|sites| {
            sites
                .stmt
                .update_expressions
                .iter()
                .chain(sites.stmt.update_where.as_deref())
        });
        let exprs = where_clause
            .into_iter()
            .chain(sets.iter().map(|(_, value)| *value))
            .chain(values.iter().flat_map(|row| row.as_ref()))
            .chain(conflict_exprs)
            .chain(returning.into_iter().flat_map(|sites| sites.values));
        let validity = executor.parts_validity(epoch, &targets, exprs);
        // An UPDATE's or DELETE's rows carry their row ids when it reads them;
        // an INSERT's have none yet
        let slot = values.is_empty()
            && conflict.is_none()
            && where_clause
                .into_iter()
                .chain(sets.iter().map(|(_, value)| *value))
                .chain(returning.into_iter().flat_map(|sites| sites.values))
                .any(expr_names_rowid);
        let scope = ScopeTable::of_table(scope_name.clone(), schema, slot)?;
        let scopes = [&scope];
        let chain = Chain { scopes: &scopes };
        let mut builder = Builder {
            executor,
            ctx,
            next_slot: param_count,
            subqueries: Vec::new(),
            max_param: 0,
            keeps_holes: false,
            where_slots: Vec::new(),
            projected_from: None,
            projected_reads: SmallVec::new(),
            ctes: Vec::new(),
            runs,
            trying: false,
        };
        let mut work = Rewritten::default();
        // A value that reads no row is computed once per run, as a run slot
        let mut run_slots = Vec::new();
        let where_parts = where_clause
            .map(|w| builder.statement_where(&chain, schema, w, &mut work, &mut run_slots))
            .transpose()?;
        let mut rewritten = Vec::with_capacity(sets.len());
        for (column, value) in sets {
            let mut value_work = Rewritten::default();
            let rewritten_value = builder.rewrite(&chain, None, value, &mut value_work)?;
            let value = if !value_work.reads_row
                && !is_leaf(value)
                && !volatile(value, global_registry())
            {
                let slot = builder.slot();
                run_slots.push((slot, rewritten_value));
                slot_parameter(slot)
            } else {
                rewritten_value
            };
            rewritten.push((*column, value));
        }
        let sets = rewritten;
        let mut rewritten_values = Vec::with_capacity(values.len());
        for row in values {
            let row = row.as_ref();
            let mut programs = Vec::with_capacity(row.len());
            for value in row {
                if matches!(value, Expression::Default(_)) {
                    programs.push(None);
                    continue;
                }
                let mut value_work = Rewritten::default();
                // Rewritten for its parameters too, so a slot never takes one not given
                let rewritten_value = builder.rewrite(&chain, None, value, &mut value_work)?;
                if !mentions_subquery(value) {
                    programs.push(None);
                    continue;
                }
                programs.push(Some(
                    if !value_work.reads_row
                        && !is_leaf(value)
                        && !volatile(value, global_registry())
                    {
                        let slot = builder.slot();
                        run_slots.push((slot, rewritten_value));
                        slot_parameter(slot)
                    } else {
                        rewritten_value
                    },
                ));
            }
            rewritten_values.push(programs);
        }
        // ON CONFLICT reads the row met and the excluded row, joined
        let joined = conflict
            .map(|sites| {
                let excluded = SmartString::from("excluded");
                // `excluded` names the excluded row, also when the target bears
                // that name; the target then has a name no qualifier can spell
                let target = if *sites.table == excluded {
                    SmartString::from(format!("{RESOLVED}{excluded}"))
                } else {
                    sites.table.clone()
                };
                // A bare name reads the row met; the excluded row only by its name
                let widens = Executor::conflict_widens(sites.schema, sites.stmt);
                let mut joined = ScopeTable::beside(
                    ScopeTable::of_table(target, sites.schema, widens)?,
                    ScopeTable::of(excluded, sites.schema),
                )
                .by_position();
                joined.bare = sites.schema.columns.len() + usize::from(widens);
                Ok::<_, Error>(joined)
            })
            .transpose()?;
        let mut conflict_parts = None;
        if let (Some(sites), Some(joined)) = (conflict, &joined) {
            let scopes = [joined];
            let chain = Chain { scopes: &scopes };
            let mut per_value = |builder: &mut Builder<'_>, value: &Expression| {
                let mut value_work = Rewritten::default();
                let rewritten_value = builder.rewrite(&chain, None, value, &mut value_work)?;
                if !value_work.reads_row && !is_leaf(value) && !volatile(value, global_registry()) {
                    let slot = builder.slot();
                    run_slots.push((slot, rewritten_value));
                    return Ok(slot_parameter(slot));
                }
                Ok::<_, Error>(rewritten_value)
            };
            let (site_sets, site_where) = Executor::conflict_sets(sites.schema, sites.stmt)?;
            let mut sets = Vec::with_capacity(site_sets.len());
            for (column, value) in &site_sets {
                sets.push((*column, per_value(&mut builder, value)?));
            }
            let where_ = site_where
                .as_ref()
                .map(|clause| per_value(&mut builder, clause))
                .transpose()?;
            conflict_parts = Some((sets, where_));
        }
        // RETURNING reads the row returned, `*` each of its columns
        let returning_scope = returning
            .map(|sites| {
                // The row returned has its id, an inserted one's included
                let slot = sites.values.iter().any(expr_names_rowid);
                ScopeTable::of_table(scope_name.clone(), sites.schema, slot)
            })
            .transpose()?;
        let mut returning_parts = None;
        if let (Some(sites), Some(returning_scope)) = (returning, &returning_scope) {
            let scopes = [returning_scope];
            let chain = Chain { scopes: &scopes };
            let mut values = Vec::with_capacity(sites.values.len());
            for value in sites.values.iter().map(unaliased) {
                if matches!(value, Expression::Star(_)) {
                    values.extend((0..sites.schema.columns.len()).map(|i| chain.column(0, i)));
                    continue;
                }
                let mut value_work = Rewritten::default();
                let rewritten_value = builder.rewrite(&chain, None, value, &mut value_work)?;
                if !value_work.reads_row && !is_leaf(value) && !volatile(value, global_registry()) {
                    let slot = builder.slot();
                    run_slots.push((slot, rewritten_value));
                    values.push(slot_parameter(slot));
                    continue;
                }
                values.push(rewritten_value);
            }
            returning_parts = Some(values);
        }
        let mut read_as = KeyMap::default();
        if let Some(parts) = &where_parts {
            parts.read_as(schema, &mut read_as);
        }
        let own = CompileContext::bound(global_registry())
            .with_prepared_subqueries()
            .with_read_as(&read_as);
        let where_program = where_parts
            .as_ref()
            .map(|parts| parts.programs(|expr| compile_with(&own, expr)))
            .transpose()?;
        let sets = sets
            .iter()
            .map(|(column, value)| compile_with(&own, value).map(|p| (*column, p)))
            .collect::<Result<Vec<_>>>()?;
        let values = rewritten_values
            .iter()
            .map(|row| {
                row.iter()
                    .map(|value| value.as_ref().map(|v| compile_with(&own, v)).transpose())
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        let prepared_conflict = match (conflict, &joined, conflict_parts) {
            (Some(sites), Some(_), Some((sets, where_))) => {
                let over_joined =
                    CompileContext::bound(global_registry()).with_prepared_subqueries();
                let updates = sets
                    .iter()
                    .map(|(index, value)| {
                        let column = &sites.schema.columns[*index];
                        compile_with(&over_joined, value)
                            .map(|p| (*index, column.data_type, column.vector_dimensions, p))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let where_ = where_
                    .as_ref()
                    .map(|clause| compile_with(&over_joined, clause))
                    .transpose()?;
                Some(PreparedConflict {
                    columns: sites.schema.column_names_arc(),
                    upsert: Arc::new(Executor::upsert_of(
                        sites.schema,
                        updates,
                        where_,
                        Executor::conflict_widens(sites.schema, sites.stmt),
                    )?),
                })
            }
            _ => None,
        };
        let prepared_returning = match (returning, &returning_scope, returning_parts) {
            (Some(sites), Some(_), Some(values)) => {
                let over_returned =
                    CompileContext::bound(global_registry()).with_prepared_subqueries();
                let columns = sites.schema.column_names_arc();
                Some(PreparedReturning {
                    names: CompactArc::new(Executor::returning_names(sites.values, &columns)),
                    columns,
                    programs: values
                        .iter()
                        .map(|value| compile_with(&over_returned, value))
                        .collect::<Result<Vec<_>>>()?,
                })
            }
            _ => None,
        };
        let run_slots = run_slots
            .iter()
            .map(|(slot, value)| compile_with(&own, value).map(|p| (*slot, p)))
            .collect::<Result<Vec<_>>>()?;
        // Every slot is read for a row the statement writes: its error is raised there
        for (slot, _) in &run_slots {
            if !builder.where_slots.contains(slot) {
                builder.where_slots.push(*slot);
            }
        }
        let (blocks, holes) = builder.finish(param_count, run_slots)?;
        let where_ = where_parts
            .zip(where_program)
            .map(|(parts, program)| parts.prepare(program, &blocks, schema, scope.widens()));
        // The access the WHERE's scan reads by, decided once by the rule, as
        // a prepared SELECT's is, a block's answer read as a run slot: a run
        // that adds a set's or a narrowing's conjuncts decides over them
        let scan = where_
            .as_ref()
            .filter(|where_| where_.sets.is_empty() && where_.narrowing.is_none())
            .and_then(|where_| {
                let store = executor.engine.get_version_store(&schema.table_name).ok()?;
                Some(scan_choice(&store, schema, where_.pushdown.as_ref(), false))
            });
        Ok(Self {
            validity,
            cte_scope: ctx.cte_scope(),
            columns: schema.column_names_arc(),
            widen: scope.widens(),
            blocks,
            holes,
            where_,
            scan,
            sets,
            values,
            conflict: prepared_conflict,
            returning: prepared_returning,
            checks: std::sync::OnceLock::new(),
        })
    }
}

/// The subqueries of a join statement's ON and of the WHERE it asks of its
/// joined rows, prepared once over the joined scope as one set of blocks.
/// The clauses keep their shape, each column spelled by its position
#[derive(Debug)]
pub(crate) struct JoinBlocks {
    blocks: PreparedBlocks,
    /// The holes of sites over the joined row, and over a (left, right) pair
    joined: HoleSet,
    pair: HoleSet,
    pub(crate) on: Option<Expression>,
    pub(crate) cross: Option<Expression>,
    /// The WHERE's conditions on the left side alone, and on the right,
    /// over the joined row
    pub(crate) sides: [Option<Expression>; 2],
    /// The same conditions as written, which the sides' reads are given,
    /// when a subquery that reads the other side moved one to the joined row
    pub(crate) written: Option<[Option<Expression>; 2]>,
    /// How each side is read, with the same conditions as its read asks them
    side_reads: [SideReading; 2],
    /// How each side read as rows is read when the blocks ask all of its
    /// conditions; None for a side that reads those without a block itself
    side_sources: [Option<SideSource>; 2],
    /// The scan each table side's conditions plan, when they hold no subquery
    side_scans: [Option<ScanChoice>; 2],
    /// The columns of each side the clauses were prepared over
    side_columns: [Vec<SchemaColumn>; 2],
    /// The schema each side was found to hold those columns with; held, any
    /// change to the table's schema replaces it, so the same one skips the check
    fitted: [std::sync::OnceLock<CompactArc<Schema>>; 2],
    /// Whether a side runs as a statement of its own: a join, which runs
    /// its ON's subqueries as its own blocks, or a derived table read as rows
    pub(crate) nested: [bool; 2],
    /// The conditions on a side asked of the joined row with the WHERE's
    /// others there: one on a side read as rows that asks a block of each
    /// row, or one whose subquery reads the other side
    pub(crate) moved: Option<Expression>,
    /// Each SELECT item, ORDER BY key and DISTINCT ON key holding a
    /// subquery, over the joined row
    pub(crate) select: Vec<Option<Expression>>,
    pub(crate) order_by: Vec<Option<Expression>>,
    pub(crate) distinct_on: Vec<Option<Expression>>,
    /// The projected row's aliases, and the columns of it each key reads
    items: Vec<Option<SmartString>>,
    key_reads: [Vec<SmallVec<[usize; 2]>>; 2],
    /// The uncorrelated member blocks those read, read before the join
    /// reads a row; a value block they read is a run slot
    ahead: Vec<u16>,
    /// The scope's names for the left side's columns, then the right side's
    pub(crate) left: Vec<String>,
    pub(crate) right: Vec<String>,
    pub(crate) all: CompactArc<Vec<String>>,
    /// The joined scope, which the output's names bind in
    scope: ScopeTable,
}

impl JoinBlocks {
    /// SchemaChanged when `schema`, which side `side` was read with, does not
    /// hold the columns the clauses were prepared over
    pub(crate) fn side_fits(&self, side: usize, schema: &CompactArc<Schema>) -> Result<()> {
        if self.fitted[side]
            .get()
            .is_some_and(|fitted| CompactArc::ptr_eq(fitted, schema))
        {
            return Ok(());
        }
        if schema.columns == self.side_columns[side] {
            let _ = self.fitted[side].set(CompactArc::clone(schema));
            return Ok(());
        }
        Err(Error::SchemaChanged {
            table: schema.table_name.clone(),
        })
    }

    /// Whether the statement's rows are asked through a site: a block runs
    /// there, or a value the run computes once, a run slot, is read there
    pub(crate) fn asks_sites(&self) -> bool {
        !self.blocks.subqueries.is_empty() || !self.blocks.run_slots.is_empty()
    }

    /// Whether the statement holds a condition on side `side` alone
    pub(crate) fn side_asks(&self, side: usize) -> bool {
        self.side_where(side).is_some()
    }

    /// The conditions on side `side` alone as its read asks them
    fn side_where(&self, side: usize) -> Option<&PreparedWhere> {
        match &self.side_reads[side] {
            SideReading::Table(where_) => Some(where_),
            SideReading::Rows(where_) => where_.as_ref(),
        }
    }

    /// Whether each side is read whole as rows, not scanned as a table
    pub(crate) fn rows_sides(&self) -> [bool; 2] {
        self.side_reads
            .each_ref()
            .map(|read| matches!(read, SideReading::Rows(_)))
    }

    /// The conditions side `side`'s scan reads when it is a table
    pub(crate) fn table_where(&self, side: usize) -> Option<&PreparedWhere> {
        match &self.side_reads[side] {
            SideReading::Table(where_) => Some(where_),
            SideReading::Rows(_) => None,
        }
    }

    /// Whether side `side` is read from the source the blocks prepared
    pub(crate) fn side_sourced(&self, side: usize) -> bool {
        self.side_sources[side].is_some()
    }

    /// The pairs a joined side merges, each its left and right column in the
    /// joined row and the one its merged column reads, which its run keeps
    /// apart; the join's own pairs straddle the sides
    pub(crate) fn side_merges(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        let left_width = self.left.len();
        self.scope
            .merged
            .iter()
            .copied()
            .filter(move |&(left, right, _)| (left < left_width) == (right < left_width))
    }

    /// An error when a SELECT item, grouping, HAVING, sort key or named
    /// window of `stmt` names `table.column` and two columns of that table
    /// carry the name, or names a bare name two columns carry that no merge
    /// makes one, other than an alias where `executor` binds one
    pub(crate) fn check_output_names(
        &self,
        executor: &Executor,
        stmt: &SelectStatement,
    ) -> Result<()> {
        fn names(chain: &Chain<'_>, expr: &Expression) -> Result<()> {
            match expr {
                // A table or column the joined row lacks is an enclosing one
                Expression::Identifier(_) | Expression::QualifiedIdentifier(_) => {
                    match chain.resolve(expr) {
                        Err(err) if err.to_string().contains("is ambiguous") => Err(err),
                        _ => Ok(()),
                    }
                }
                other => for_each_child(other, &mut |child| names(chain, child)),
            }
        }
        let scopes = [&self.scope];
        let chain = Chain { scopes: &scopes };
        // An ORDER BY, DISTINCT ON or GROUP BY key that is a bare alias reads
        // it; a name inside a key and a window read the row's columns
        let alias = |key: &Expression| match key {
            Expression::Identifier(id) => stmt.columns.iter().any(
                |c| matches!(c, Expression::Aliased(a) if a.alias.value_lower == id.value_lower),
            ),
            _ => false,
        };
        let keys = stmt
            .group_by
            .columns
            .iter()
            .chain(stmt.order_by.iter().map(|ob| &ob.expression))
            .chain(&stmt.distinct_on)
            .filter(|key| !alias(key));
        // HAVING as it binds the aliases of the groups' items
        let having = stmt
            .having
            .as_deref()
            .map(|having| grouped_having(executor, stmt, having))
            .transpose()?;
        // A named window only as its windows read it
        let windows = Executor::used_window_defs(stmt);

        stmt.columns
            .iter()
            .map(unaliased)
            .chain(keys)
            .chain(having.as_ref())
            .chain(windows.iter().flat_map(WindowDefinition::expressions))
            .try_for_each(|expr| names(&chain, expr))
    }

    /// The column a joined side's merged column read through column `at`
    /// is, through every merge of that side over it, none of the join's
    /// own; `at` outside the side's merges
    pub(crate) fn side_merged_at(&self, mut at: usize) -> usize {
        for (left, right, read) in self.side_merges() {
            if at == left || at == right {
                at = read;
            }
        }
        at
    }

    /// Whether a joined side merges a pair of its own, by USING or NATURAL
    pub(crate) fn sides_merge(&self) -> bool {
        self.side_merges().next().is_some()
    }

    /// `expr` with each name bound to its column of the joined row by the
    /// joined scope, a merged pair's bare name to the column its merge reads.
    /// A bare name the scope does not answer that `alias` takes stays, for
    /// the compiler to fold or refuse; any other such name is an error
    pub(crate) fn bind_joined(
        &self,
        expr: &Expression,
        alias: &dyn Fn(&Identifier) -> bool,
    ) -> Result<Expression> {
        let scopes = [&self.scope];
        let chain = Chain { scopes: &scopes };
        bind_own(&chain, expr, &|id| alias(id) && chain.bare(id).is_err())
    }

    /// Every pair the joined row merges, the join's own and its sides',
    /// each its left and right column in the joined row and the one its
    /// merged column reads
    pub(crate) fn merges(&self) -> &[(usize, usize, usize)] {
        &self.scope.merged
    }

    /// The columns of the joined row a `*` the blocks project shows
    pub(crate) fn star_columns(&self) -> Vec<usize> {
        star_columns(&self.scope, self.all.len())
    }

    /// `stmt` with each star written as the joined row's columns the join's
    /// output shows for it, each read by its position: a `*` those of
    /// `star_columns` under their `named` names, a `t.*` the columns of t
    /// under their own; with the item of `stmt` each item comes from. None
    /// when no item is a star
    fn written_stars(
        &self,
        stmt: &SelectStatement,
        named: &[String],
    ) -> Result<Option<(SelectStatement, Box<[usize]>)>> {
        let star =
            |item: &Expression| matches!(item, Expression::Star(_) | Expression::QualifiedStar(_));
        if !stmt.columns.iter().any(star) {
            return Ok(None);
        }
        let column = |index: usize, name: &str, lower: &str| {
            Expression::Column(ColumnRef {
                index: index as u32,
                name: ident(name, lower),
            })
        };
        let mut columns = Vec::with_capacity(stmt.columns.len() + named.len());
        let mut items = Vec::with_capacity(stmt.columns.len() + named.len());
        for (at, item) in stmt.columns.iter().enumerate() {
            match item {
                Expression::Star(_) => columns.extend(self.star_columns().into_iter().map(|i| {
                    let name = &named[i];
                    column(i, name, &name.to_lowercase())
                })),
                Expression::QualifiedStar(star) => {
                    let [left, right] = &self.side_columns;
                    columns.extend(qualified_star_columns(star, &self.scope)?.map(|i| {
                        let side = left.get(i).unwrap_or_else(|| &right[i - left.len()]);
                        column(i, &side.name, &self.scope.lower[i])
                    }))
                }
                item => columns.push(item.clone()),
            }
            items.resize(columns.len(), at);
        }
        let written = SelectStatement {
            columns,
            ..stmt.clone()
        };
        Ok(Some((written, items.into_boxed_slice())))
    }

    /// SchemaChanged when `columns`, the names side `side`, `name`, was read
    /// as rows with, are not the ones the clauses were prepared over
    pub(crate) fn rows_fit(&self, side: usize, name: &str, columns: &[String]) -> Result<()> {
        let prepared = &self.side_columns[side];
        // A joined side's rows hold its tables' columns in turn, each named
        // by its table and its own name
        let fits = |c: &SchemaColumn, n: &String| match self.nested[side] {
            true => eq_names(bare_name(n), &c.name),
            false => c.name == *n,
        };
        if prepared.len() == columns.len() && prepared.iter().zip(columns).all(|(c, n)| fits(c, n))
        {
            return Ok(());
        }
        Err(Error::SchemaChanged {
            table: name.to_string(),
        })
    }

    /// `join`'s `on`, `inner_on` when it is an INNER join's, `cross`, the
    /// conditions on one side, `side_filters`, and the SELECT items, ORDER BY
    /// keys and DISTINCT ON keys holding a subquery, `output`, over the
    /// joined row of `sides`, each a name, its columns' schema and whether it
    /// is read as rows; None when the join's `width` columns do not line up.
    /// `items` gives the projected row's aliases, a `*` showing so many
    /// columns; a table side's scan reads only the columns `needed` marks
    #[allow(clippy::too_many_arguments)]
    fn prepare(
        executor: &Executor,
        ctx: &ExecutionContext,
        (join, on, inner_on): (&JoinTableSource, Option<&Expression>, bool),
        cross: Option<&Expression>,
        side_filters: [Option<&Expression>; 2],
        output: [&[Option<&Expression>]; 3],
        items: impl FnOnce(usize) -> Vec<Option<SmartString>>,
        sides: &JoinSides,
        (width, needed): (usize, Option<Vec<bool>>),
        param_count: usize,
    ) -> Result<Option<Self>> {
        let rows_sides = [sides[0].rows, sides[1].rows];
        let Some([left_scope, right_scope]) = side_scopes(join, sides)? else {
            return Ok(None);
        };
        let left_width = left_scope.columns.len();
        let sides_width = left_width + right_scope.columns.len();
        let inner_merges = left_scope.merged.len() + right_scope.merged.len();
        let scope = ScopeTable::joined(join, left_scope, right_scope).by_position();
        if scope.columns.len() != width {
            return Ok(None);
        }
        merged_once(&scope, &scope.merged[inner_merges..])?;
        let items = items(star_width(&scope, width));
        let scopes = [&scope];
        let chain = Chain { scopes: &scopes };
        let mut builder = Builder {
            executor,
            ctx,
            next_slot: param_count,
            subqueries: Vec::new(),
            max_param: 0,
            keeps_holes: false,
            where_slots: Vec::new(),
            projected_from: None,
            projected_reads: SmallVec::new(),
            ctes: Vec::new(),
            runs: true,
            trying: false,
        };
        // A side read as rows from a source the blocks read, as a block's
        // FROM, or streamed; one they cannot read keeps its own conditions
        let mut side_sources: [Option<SideSource>; 2] = [None, None];
        for (i, entry) in [&*join.left, &*join.right].into_iter().enumerate() {
            let [(_, schema, _)] = sides[i].leaves.as_slice() else {
                continue;
            };
            if !rows_sides[i] || matches!(entry, Expression::JoinSource(_)) {
                continue;
            }
            side_sources[i] = match builder.entry_read(entry, side_filters[i], &[])? {
                FromEntry::Source(_, BlockSource::View(..) | BlockSource::Derived(..), _) => {
                    Some(SideSource::Stream)
                }
                FromEntry::Source(_, source, _) => {
                    Some(SideSource::Rows(source, CompactArc::clone(schema)))
                }
                FromEntry::Table(..) | FromEntry::Statement => None,
            };
        }
        // A side read as rows keeps the conditions its read asks: those
        // without a block, which its source's read or else the general read
        // takes, and those whose blocks bind before its first row; one that
        // asks a block of each row is asked of the joined row
        let mut kept: [Option<Expression>; 2] = [None, None];
        let mut written: [Option<Expression>; 2] = [None, None];
        let mut crossed = false;
        let mut moved = Vec::new();
        for (i, filter) in side_filters.into_iter().enumerate() {
            let Some(filter) = filter else {
                continue;
            };
            let (own, crossing) =
                crossing_parts(executor, ctx, i, filter, &scope, left_width, true)?;
            crossed |= !crossing.is_empty();
            moved.extend(crossing);
            let Some(filter) = own else {
                continue;
            };
            let filter = &*written[i].insert(filter);
            // A joined side runs all of its conditions as a join of its own
            let Some(schema) = sides[i].schema().filter(|_| rows_sides[i]) else {
                kept[i] = Some(filter.clone());
                continue;
            };
            let side = leaf_scope(&sides[i].leaves[0])?;
            let side_scopes = [&side];
            let side_chain = Chain {
                scopes: &side_scopes,
            };
            let (mut parts, mut binds) = (Vec::new(), Vec::new());
            conjuncts(filter, &mut parts);
            for part in parts {
                if !mentions_subquery(part) {
                    if side_sources[i].is_some() {
                        binds.push(part.clone());
                    }
                    continue;
                }
                match builder.binds_before_rows(&side_chain, schema, part)? {
                    true => binds.push(part.clone()),
                    false => moved.push(part.clone()),
                }
            }
            kept[i] = conjunction(binds);
        }
        let side_filters = [kept[0].as_ref(), kept[1].as_ref()];
        // An INNER join's ON asks them of each pair, as its WHERE would, so a
        // join that stops at its LIMIT still does; another join's WHERE does
        let moved = conjunction(moved);
        let with_moved = |clause: Option<&Expression>, moved: &Expression| {
            conjunction(clause.cloned().into_iter().chain([moved.clone()]).collect())
        };
        let (on, cross) = match moved.as_ref() {
            Some(moved) if inner_on => (with_moved(on, moved), cross.cloned()),
            Some(moved) => (on.cloned(), with_moved(cross, moved)),
            None => (on.cloned(), cross.cloned()),
        };
        let mut rewrite = |clause: Option<&Expression>| {
            clause
                .map(|clause| builder.rewrite(&chain, None, clause, &mut Rewritten::default()))
                .transpose()
        };
        let on = rewrite(on.as_ref())?;
        let cross = rewrite(cross.as_ref())?;
        // An uncorrelated value the output reads is a run slot, read once
        // before the join reads a row
        let mut run_slots = Vec::new();
        let first_output_block = builder.subqueries.len();
        let select = output[0]
            .iter()
            .map(|expr| {
                expr.map(|expr| {
                    let rewritten =
                        builder.rewrite(&chain, None, expr, &mut Rewritten::default())?;
                    builder.slotted(&rewritten, &mut run_slots)
                })
                .transpose()
            })
            .collect::<Result<Vec<_>>>()?;
        // A key reads the SELECT aliases from the projected row, after the
        // joined row's columns
        let keyed = output[1].iter().chain(output[2]).any(Option::is_some);
        let key_scope = keyed.then(|| scope.with_items(&items));
        let key_scopes = [key_scope.as_ref().unwrap_or(&scope)];
        let key_chain = Chain {
            scopes: &key_scopes,
        };
        let mut keys = |exprs: &[Option<&Expression>]| {
            let mut rewritten = Vec::with_capacity(exprs.len());
            let mut reads = Vec::with_capacity(exprs.len());
            for expr in exprs {
                let (key, read) = match expr {
                    Some(expr) => builder.key(&key_chain, width, expr, &mut run_slots)?,
                    None => (None, SmallVec::new()),
                };
                rewritten.push(key);
                reads.push(read);
            }
            Ok::<_, Error>((rewritten, reads))
        };
        let (order_by, order_reads) = keys(output[1])?;
        let (distinct_on, distinct_reads) = keys(output[2])?;
        let output_blocks = first_output_block..builder.subqueries.len();
        // Each side's conditions as its own scan reads them, a value a column
        // is compared with a run slot; the joined row reads the same blocks
        let registry = global_registry();
        let mut side_parts = [None, None];
        // A table side without conditions is read by its scan all the same
        let none = Expression::BooleanLiteral(BooleanLiteral {
            token: Token::new(TokenType::Keyword, "TRUE", Position::default()),
            value: true,
        });
        for (i, filter) in side_filters.into_iter().enumerate() {
            let Some(schema) = sides[i].schema() else {
                continue;
            };
            let (filter, implicit) = match filter {
                Some(filter) => (filter, false),
                None if !rows_sides[i] => (&none, true),
                None => continue,
            };
            let side = leaf_scope(&sides[i].leaves[0])?;
            let side_scopes = [&side];
            let side_chain = Chain {
                scopes: &side_scopes,
            };
            let parts = builder.statement_where(
                &side_chain,
                schema,
                filter,
                &mut Rewritten::default(),
                &mut run_slots,
            )?;
            let mut read_as = KeyMap::default();
            parts.read_as(schema, &mut read_as);
            let own = CompileContext::bound(registry)
                .with_prepared_subqueries()
                .with_read_as(&read_as);
            let program = parts.programs(|expr| compile_with(&own, expr))?;
            let offset = if i == 0 { 0 } else { left_width };
            let joined_clause = match implicit {
                true => None,
                false => Some(in_joined(&parts.clause, offset)?),
            };
            side_parts[i] = Some((parts, program, joined_clause));
        }
        let values = CompileContext::bound(registry).with_prepared_subqueries();
        let run_slots = run_slots
            .iter()
            .map(|(slot, value)| compile_with(&values, value).map(|p| (*slot, p)))
            .collect::<Result<Vec<_>>>()?;
        let (blocks, joined) = builder.finish(param_count, run_slots)?;
        let ahead = output_blocks
            .filter(|&id| {
                let sq = &blocks.subqueries[id];
                sq.parent.is_none() && sq.member_set_test().is_some()
            })
            .map(|id| u16::try_from(id).map_err(|_| Error::internal("too many subqueries")))
            .collect::<Result<Vec<_>>>()?;
        let mut side_filters = [None, None];
        let mut side_wheres = [None, None];
        let mut side_scans = [None, None];
        let side_columns = sides.each_ref().map(|side| {
            let columns = side
                .leaves
                .iter()
                .flat_map(|(_, schema, _)| &schema.columns);
            columns.cloned().collect()
        });
        for (i, part) in side_parts.into_iter().enumerate() {
            if let (Some((parts, program, joined_clause)), Some(schema)) = (part, sides[i].schema())
            {
                let blockless = !mentions_subquery(&parts.clause);
                let mut where_ = parts.prepare(program, &blocks, schema, false);
                // A side without conditions has no conjunct for its scan to take
                if joined_clause.is_none() {
                    where_.pushdown = None;
                    where_.push = None;
                    where_.pushed = 0;
                    where_.conjuncts = 0;
                }
                if !rows_sides[i] {
                    let at = if i == 0 { 0 } else { left_width };
                    where_.needed = (needed.as_ref())
                        .and_then(|mask| mask.get(at..at + schema.columns.len()))
                        .map(<[bool]>::to_vec);
                }
                // As a statement over the table plans its scan
                if blockless
                    && let Ok(store) = executor.engine.get_version_store(&schema.table_name)
                {
                    side_scans[i] =
                        Some(scan_choice(&store, schema, where_.pushdown.as_ref(), false));
                }
                side_wheres[i] = Some(where_);
                side_filters[i] = joined_clause;
            }
        }
        // A table side is read by the scan its conditions plan
        let [left_where, right_where] = side_wheres;
        let reading = |rows: bool, where_: Option<PreparedWhere>| match rows {
            true => Some(SideReading::Rows(where_)),
            false => where_.map(SideReading::Table),
        };
        let (Some(left_read), Some(right_read)) = (
            reading(rows_sides[0], left_where),
            reading(rows_sides[1], right_where),
        ) else {
            return Ok(None);
        };
        let left = scope.columns[..left_width].to_vec();
        let right = scope.columns[left_width..sides_width].to_vec();
        let pair_ctx = CompileContext::bound_pair(registry, left_width as u32);
        let position = |hole: &Expression| match hole {
            Expression::Column(c) => Some(match (c.index as usize).checked_sub(left_width) {
                Some(i) => Hole::Column2(i),
                None => Hole::Column(c.index as usize),
            }),
            _ => None,
        };
        let pair = HoleSet {
            holes: blocks
                .subqueries
                .iter()
                .map(|sq| {
                    sq.hole_exprs
                        .iter()
                        .map(|(slot, hole)| match position(hole) {
                            Some(hole) => Ok((*slot, hole)),
                            None => {
                                compile_with(&pair_ctx, hole).map(|p| (*slot, Hole::Program(p)))
                            }
                        })
                        .collect::<Result<Vec<_>>>()
                })
                .collect::<Result<Vec<_>>>()?,
        };
        Ok(Some(Self {
            blocks,
            joined,
            pair,
            on,
            cross,
            sides: side_filters,
            written: crossed.then_some(written),
            side_reads: [left_read, right_read],
            side_sources,
            side_scans,
            side_columns,
            fitted: Default::default(),
            nested: sides
                .each_ref()
                .map(|side| side.leaves.len() > 1 || side.rows),
            moved,
            select,
            order_by,
            distinct_on,
            items,
            key_reads: [order_reads, distinct_reads],
            ahead,
            left,
            right,
            all: CompactArc::clone(&scope.columns),
            scope,
        }))
    }

    /// `clause`, one of the rewritten clauses or a part of one, compiled
    /// over the joined row, or over the (left, right) pair when `pair`
    pub(crate) fn compile(
        &self,
        clause: &Expression,
        pair: bool,
        registry: &FunctionRegistry,
    ) -> Result<SharedProgram> {
        let ctx = match pair {
            true => CompileContext::bound_pair(registry, self.left.len() as u32),
            false => CompileContext::bound(registry),
        };
        compile_with(&ctx.with_prepared_subqueries(), clause)
    }

    /// The holes of sites over the joined row, or over the pair when `pair`
    pub(crate) fn holes(&self, pair: bool) -> &HoleSet {
        match pair {
            true => &self.pair,
            false => &self.joined,
        }
    }
}

impl Executor {
    /// Whether a join's WHERE asked of its joined rows holds subqueries
    /// only of the family's forms, or why not
    pub(crate) fn join_where_family(
        &self,
        clause: &Expression,
    ) -> std::result::Result<(), OutOfFamily> {
        let family = Family {
            executor: self,
            blocks: RefCell::new(SmallVec::new()),
        };
        let mut found = false;
        family.expression(clause, 1, Site::Subqueries, &mut found)?;
        family.catalog()
    }

    /// The columns a join side that is not a base table gives, a CTE's, a
    /// view's, a derived table's, a VALUES list's or a table function's,
    /// named as a FROM names them without reading the side, and untyped; a
    /// view only its run names runs when the caller `runs`
    pub(crate) fn join_side_schema(
        &self,
        side: &Expression,
        ctx: &ExecutionContext,
        runs: bool,
    ) -> Result<CompactArc<Schema>> {
        let mut on = |reach: Reach<'_>| match reach {
            Reach::Outer(..) => Err(Error::internal("a join side naming an enclosing column")),
            Reach::Param(_) | Reach::OuterStar(..) | Reach::DistinctAlias(..) => Ok(None),
        };
        let mut walk = StatementWalk {
            executor: self,
            ctx,
            on: &mut on,
            runs,
            visible: Vec::new(),
            ctes: Vec::new(),
        };
        let (_, scope) = walk.from(Some(side), &[], 0, (Check::Off, true))?;
        let name = scope.tables.first().and_then(|(name, _)| name.as_deref());
        Ok(CompactArc::new(untyped_schema(
            name.unwrap_or_default(),
            &scope.columns,
        )))
    }

    /// A context holding each CTE of `with` under the columns a FROM names
    /// it with, and no rows: a recursive one named by its first branch; a
    /// view only its run names runs under the call that `runs` it
    pub(crate) fn named_ctes(
        &self,
        with: &WithClause,
        runs: Option<&ExecutionContext>,
    ) -> Result<ExecutionContext> {
        let mut registry = super::cte::CteRegistry::new();
        let mut on = |_: Reach<'_>| Ok(None);
        let mut call = ExecutionContext::new();
        call.set_deadline(runs.and_then(ExecutionContext::deadline));
        for cte in &with.ctes {
            let ctx = call.with_cte_data(registry.data());
            let columns = match cte.column_names.is_empty() {
                false => cte
                    .column_names
                    .iter()
                    .map(|c| c.value.to_string())
                    .collect(),
                true => {
                    let anchor;
                    let query = match cte.is_recursive {
                        true => {
                            anchor = SelectStatement {
                                set_operations: Vec::new(),
                                ..(*cte.query).clone()
                            };
                            &anchor
                        }
                        false => &*cte.query,
                    };
                    let mut walk = StatementWalk {
                        executor: self,
                        ctx: &ctx,
                        on: &mut on,
                        runs: runs.is_some(),
                        visible: Vec::new(),
                        ctes: Vec::new(),
                    };
                    walk.statement(query, &[], 0, Check::Off)?.1
                }
            };
            registry.store(&cte.name.value, columns, RowVec::new());
        }
        Ok(call.with_cte_data(registry.data()))
    }

    /// A join statement's `on`, `cross` and `output`, over the joined rows of
    /// `sides` laid out as `width` columns, of which it reads those `needed`
    /// marks, with their subqueries prepared as blocks
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_join_blocks(
        &self,
        on: (&JoinTableSource, Option<&Expression>, bool),
        cross: Option<&Expression>,
        side_filters: [Option<&Expression>; 2],
        output: [&[Option<&Expression>]; 3],
        items: impl FnOnce(usize) -> Vec<Option<SmartString>>,
        sides: &JoinSides,
        (width, needed): (usize, Option<Vec<bool>>),
        ctx: &ExecutionContext,
    ) -> Result<Option<JoinBlocks>> {
        JoinBlocks::prepare(
            self,
            ctx,
            on,
            cross,
            side_filters,
            output,
            items,
            sides,
            (width, needed),
            ctx.params().len(),
        )
    }

    /// One execution's run of a join statement's blocks, its rows unknown
    /// until a site has them; None when a table they read no longer has
    /// the columns they were prepared for
    pub(crate) fn join_runner<'a>(
        &'a self,
        held: &'a JoinBlocks,
        ctx: &'a ExecutionContext,
    ) -> Result<Option<PreparedRunner<'a>>> {
        let (blocks, holes) = (&held.blocks, &held.joined);
        let inner_ctx = ctx.with_incremented_query_depth();
        let Some(tables) = PreparedRunner::open_tables(self, blocks, &inner_ctx, None)? else {
            return Ok(None);
        };
        let mut runner = PreparedRunner::new(
            self,
            blocks,
            holes,
            ctx,
            std::borrow::Cow::Owned(inner_ctx),
            tables,
            None,
            None,
        );
        runner.fill_run_slots()?;
        runner.read_ahead(&held.ahead, holes)?;
        Ok(Some(runner))
    }

    /// The filter that answers, for the rows of `table`, the conditions
    /// `held` puts on side `side` alone, when the scan takes them whole and
    /// no narrowing reads the rows by keys: Some(None) when no row needs
    /// one; None when a row needs the program
    pub(crate) fn join_side_filter(
        &self,
        held: &JoinBlocks,
        run: &PreparedRunner<'_>,
        side: usize,
        table: &dyn Table,
        ctx: &ExecutionContext,
    ) -> Result<Option<Option<Box<dyn StorageExpr>>>> {
        // A narrowing reads rows by keys the fetch has already chosen; its
        // set, when it has one, is a filter like the others
        let Some(where_) = held
            .side_where(side)
            .filter(|_| held.sides[side].is_some())
            .filter(|w| w.narrowing.is_none() || w.narrowing_set.is_some())
        else {
            return Ok(None);
        };
        Ok(
            match run.where_scan(where_, None, where_.narrowing_set, table, ctx)? {
                None => Some(Some(Box::new(ConstBoolExpr::new(false)))),
                Some((filter, true, ..)) => Some(filter),
                Some(_) => None,
            },
        )
    }

    /// The rows of table `name`, side `side` of the join `held` prepared,
    /// that its conditions on that side pass and the `extra` ones too, read
    /// as `run` reads a prepared statement's rows: from the `offset`-th up
    /// to `limit` of them, with the table's layout. A side read whole is
    /// answered by the semantic cache as a `SELECT *` by its WHERE is, and
    /// kept there when the cache misses and the join reads every row of it,
    /// `read_whole`
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn join_side_rows(
        &self,
        held: &JoinBlocks,
        run: &PreparedRunner<'_>,
        (side, where_): (usize, &PreparedWhere),
        (name, alias): (&str, &str),
        (ctx, conditions, read_whole, first_rows): (
            &ExecutionContext,
            Option<&Expression>,
            bool,
            bool,
        ),
        extra: Option<&Expression>,
        limit: Option<usize>,
        offset: usize,
    ) -> Result<(Box<dyn crate::storage::traits::QueryResult>, LayoutToken)> {
        let whole = extra.is_none() && limit.is_none() && offset == 0;
        let scan_ctx = (ctx, first_rows);
        let mut semantic = None;
        let cached = conditions.is_some_and(|conditions| {
            Self::semantic_source(ctx, name, None, whole && run.failed_slots.is_none(), || {
                semantic = where_.semantic_where(conditions, alias, ctx.literal_params());
                semantic.is_some()
            })
        });
        let Some((predicate, has_parameters)) = semantic.filter(|_| cached) else {
            return self.join_side_scan(
                held,
                run,
                (side, where_),
                (name, alias),
                scan_ctx,
                extra,
                limit,
                offset,
            );
        };
        let table = self.join_side_table(held, side, name, ctx)?;
        // A row that leaves an unread column out, or carries its row id, is
        // no row of a `SELECT *`; the stamp is taken before the rows are read
        let whole_rows = !where_.widen && (where_.needed.is_none() || !table.narrows_scans());
        let stamp = whole_rows
            .then(|| self.semantic_write_stamp(name, ctx))
            .flatten();
        let Some(stamp) = stamp else {
            return self.join_side_scan(
                held,
                run,
                (side, where_),
                (name, alias),
                scan_ctx,
                extra,
                limit,
                offset,
            );
        };
        let columns = table.schema().column_names_arc();
        let params = has_parameters.then(|| ctx.params());
        let shown = || CompactArc::clone(&columns);
        // Filtered at once where a miss below reads ahead
        let deadline = (ctx.deadline_of_call(), read_whole);
        if let Some((result, _)) = self.semantic_cache_answer(
            name,
            (table.schema(), alias),
            predicate,
            params,
            stamp,
            deadline,
            shown,
        )? {
            return Ok((result, table.layout_token()));
        }
        let (result, token) = self.join_side_scan(
            held,
            run,
            (side, where_),
            (name, alias),
            scan_ctx,
            extra,
            limit,
            offset,
        )?;
        // A side the join may stop reading is not read ahead. A first seal
        // after the check above may have let the scan leave unread columns
        // out; volumes go away only with a commit the stamp predates, so a
        // table still without them gave whole rows
        if !read_whole || (where_.needed.is_some() && table.narrows_scans()) {
            return Ok((result, token));
        }
        let limit = self.semantic_cache.max_rows();
        match Self::semantic_read_ahead(result, limit, ctx.deadline_of_call())? {
            // A longer side is not kept, and comes as it is read
            ReadAhead::Over(result) => Ok((result, token)),
            ReadAhead::Fits(rows) => {
                self.semantic_write(name, &columns, rows.rows(), predicate, params, stamp);
                let rows = ExecutorResult::with_arc_columns(columns, rows);
                Ok((Box::new(rows.with_deadline(ctx.deadline_of_call())), token))
            }
        }
    }

    /// Table `name` of side `side` of the join `held`, refused as changed
    /// when it is gone or no longer has the columns the side was prepared for
    fn join_side_table(
        &self,
        held: &JoinBlocks,
        side: usize,
        name: &str,
        ctx: &ExecutionContext,
    ) -> Result<Box<dyn crate::storage::traits::Table>> {
        let table = self
            .prepared_table(name, ctx, None)
            .map_err(|err| match err {
                Error::TableNotFound(_) | Error::TableOrViewNotFound(_) => Error::SchemaChanged {
                    table: name.to_string(),
                },
                err => err,
            })?;
        held.side_fits(side, &table.schema_arc())?;
        Ok(table)
    }

    /// The rows of [`Self::join_side_rows`] read by the scan the side's
    /// conditions `where_` plan
    #[allow(clippy::too_many_arguments)]
    fn join_side_scan(
        &self,
        held: &JoinBlocks,
        run: &PreparedRunner<'_>,
        (side, where_): (usize, &PreparedWhere),
        (name, alias): (&str, &str),
        (ctx, first_rows): (&ExecutionContext, bool),
        extra: Option<&Expression>,
        limit: Option<usize>,
        offset: usize,
    ) -> Result<(Box<dyn crate::storage::traits::QueryResult>, LayoutToken)> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::join_side_opening();
        // A table the side was prepared for and is gone changed under it
        let table = self.join_side_table(held, side, name, ctx)?;
        let token = table.layout_token();
        let columns = table.schema().column_names_arc();
        let extra = extra.map(|extra| strip_table_qualifier(extra, alias));
        let filter = extra
            .as_ref()
            .map(
                |extra| match pushdown::try_pushdown(extra, table.schema(), Some(ctx)) {
                    (Some(expr), false) => Ok(SideFilter::Storage(expr)),
                    // A condition the join adds to this read, compiled for it
                    _ => compile_over_slots(extra, &columns, global_registry(), None, false, None)
                        .map(|p| SideFilter::Row(RowFilter::from_program(p).with_context(ctx))),
                },
            )
            .transpose()?;
        let mut kept = SideKeep::new(filter.as_ref(), offset, limit);
        if limit != Some(0) {
            let mut keep = |id: i64, _: u64, row: Row| kept.keep(id, row);
            let stream = match limit.is_none() && offset == 0 && run.failed_slots.is_none() {
                true => Take::Stream,
                false => Take::Kept,
            };
            // The scan's own answers stop at the rows wanted, which the extra
            // conditions would thin after the count
            let target = limit
                .filter(|_| extra.is_none())
                .map(|limit| limit.saturating_add(offset));
            // With extra conditions, the scan the same rule plans for both
            let with_extra;
            let chosen = match (&held.side_scans[side], extra.as_ref()) {
                (Some(_), Some(extra)) => {
                    let both =
                        conjunction(where_.pushdown.iter().chain([extra]).cloned().collect());
                    with_extra = self
                        .engine
                        .get_version_store(name)
                        .ok()
                        .map(|store| scan_choice(&store, table.schema(), both.as_ref(), false));
                    with_extra.as_ref()
                }
                (chosen, _) => chosen.as_ref(),
            };
            match run.passing_rows(
                (where_, chosen),
                extra.as_ref(),
                &*table,
                ctx,
                target,
                (stream, first_rows),
                &mut keep,
            )? {
                Passing::Pruned | Passing::Read => {}
                Passing::Scan(scan) => {
                    return Ok((Box::new(ScannerResult::new(scan, columns)), token));
                }
                Passing::Filtered(scan, bound) => {
                    #[cfg(feature = "test-failpoints")]
                    crate::test_failpoints::bound_side_read();
                    let rows = Box::new(ScannerResult::new(scan, columns));
                    let mut filter = RowFilter::from_program(bound).with_context(ctx);
                    // The values the run computed once sit past the statement's own
                    if run.base.len() > ctx.params().len() {
                        filter = filter.with_params(CompactArc::new(run.base.clone()));
                    }
                    let filtered = FilteredResult::from_filter(rows, filter);
                    return Ok((Box::new(filtered), token));
                }
                Passing::Answers(answers) => {
                    kept.rows.extend(answers.into_iter().skip(offset));
                }
            }
        }
        Ok((
            Box::new(ExecutorResult::with_arc_columns(columns, kept.rows()?)),
            token,
        ))
    }

    /// Side `side` of the join `held` prepared, read from its source as a
    /// block's FROM is and cut to the rows its conditions pass, a table
    /// function's from the `offset`-th up to `limit` rows, as the general
    /// read takes them; with whether those were applied. None for a side
    /// the general path reads
    pub(crate) fn join_sourced_side_rows(
        &self,
        held: &JoinBlocks,
        run: &PreparedRunner<'_>,
        side: usize,
        (name, ctx): (&str, &ExecutionContext),
        (limit, offset): (Option<usize>, usize),
    ) -> Result<Option<(Box<dyn crate::storage::traits::QueryResult>, bool)>> {
        let read = self.join_side_source_rows(held, side, (name, ctx), (limit, offset))?;
        let Some((rows, columns, bounded)) = read else {
            return Ok(None);
        };
        let Some(where_) = held.side_where(side) else {
            let rows = match rows {
                Ok(rows) => RowVec::from_vec(rows),
                Err(shared) => RowVec::from_vec((*shared).clone()),
            };
            let result = ExecutorResult::with_arc_columns(columns, rows);
            return Ok(Some((Box::new(result), bounded)));
        };
        let mut kept = RowVec::new();
        let keep = |id: i64, _: u64, row: Row| {
            kept.push((id, row));
            true
        };
        match rows {
            Ok(rows) => run.rows_passing(where_, rows.into_iter().map(Ok), ctx, None, keep)?,
            Err(shared) => {
                let rows = shared.iter().map(|(id, row)| Ok((*id, row)));
                run.rows_passing(where_, rows, ctx, None, keep)?
            }
        };
        let result = ExecutorResult::with_arc_columns(columns, kept);
        Ok(Some((Box::new(result), bounded)))
    }

    /// Side `side` of the join `held` prepared, read from its source before
    /// any of its conditions, a table function's from the `offset`-th up to
    /// `limit` rows; with its columns and whether those were applied. Rows
    /// read for this run move on as they are; a CTE's are shared
    #[allow(clippy::type_complexity)]
    pub(crate) fn join_side_source_rows(
        &self,
        held: &JoinBlocks,
        side: usize,
        (name, ctx): (&str, &ExecutionContext),
        (limit, offset): (Option<usize>, usize),
    ) -> Result<
        Option<(
            std::result::Result<Vec<(i64, Row)>, SourceRows>,
            CompactArc<Vec<String>>,
            bool,
        )>,
    > {
        let Some(SideSource::Rows(source, schema)) = &held.side_sources[side] else {
            return Ok(None);
        };
        let rows = match (source, limit) {
            (BlockSource::Function(function, range), Some(limit)) => {
                let first = Some(limit.saturating_add(offset));
                let (mut rows, columns) =
                    self.tvf_rows(function, None, range.as_deref(), first, ctx)?;
                if !source_fits(&columns, schema) {
                    return Err(Error::SchemaChanged {
                        table: name.to_string(),
                    });
                }
                let mut rows = result_rows(&mut *rows).collect::<Result<Vec<_>>>()?;
                rows.drain(..offset.min(rows.len()));
                Ok(rows)
            }
            _ => {
                let rows = self.source_rows(source, schema, ctx)?;
                let rows = rows.ok_or_else(|| Error::SchemaChanged {
                    table: name.to_string(),
                })?;
                CompactArc::try_unwrap(rows)
            }
        };
        let bounded = limit.is_some() && matches!(source, BlockSource::Function(..));
        Ok(Some((rows, schema.column_names_arc(), bounded)))
    }

    /// `result`, side `expr` as the general path read it with its conditions
    /// without a block, side `side` of the join `held` prepared, cut to the
    /// rows its conditions with a block pass
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn join_source_side_rows(
        &self,
        held: &JoinBlocks,
        run: &PreparedRunner<'_>,
        side: usize,
        (expr, result): (&Expression, Box<dyn crate::storage::traits::QueryResult>),
        ctx: &ExecutionContext,
    ) -> Result<Box<dyn crate::storage::traits::QueryResult>> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::join_side_opening();
        let alias = get_table_alias_from_expr(expr).unwrap_or_default();
        let columns = CompactArc::new(result.columns().to_vec());
        held.rows_fit(side, &alias, &columns)?;
        // A side with no condition of its own passes on as the join reads it
        let Some(where_) = held.side_where(side) else {
            return Ok(result);
        };
        // Its conditions bind before its first row, so they pass its rows
        // as they come, as a table side's scan does
        if let Some(bound) = run.bound_reading(&where_.whole.program) {
            let mut own = RowFilter::from_program(bound).with_context(ctx);
            // The values the run computed once sit past the statement's own
            if run.base.len() > ctx.params().len() {
                own = own.with_params(CompactArc::new(run.base.clone()));
            }
            return Ok(Box::new(FilteredResult::from_filter(result, own)));
        }
        // A set whose read failed leaves its error with the row that needs it
        let mut result = result;
        let mut id = 0i64;
        let source = std::iter::from_fn(|| {
            result.next().then(|| {
                id += 1;
                (id - 1, result.take_row())
            })
        });
        let mut rows = RowVec::new();
        let keep = |id: i64, _: u64, row: Row| {
            rows.push((id, row));
            true
        };
        run.rows_passing(where_, source.into_iter().map(Ok), ctx, None, keep)?;
        if let Some(err) = result.last_error() {
            return Err(err);
        }
        Ok(Box::new(ExecutorResult::with_arc_columns(columns, rows)))
    }
}

/// The rows a join side's read keeps: those its `filter` passes, from the
/// `offset`-th up to `limit` of them; an error the filter raises stops it
/// A side read's extra conditions: as the storage evaluates them when it
/// takes them whole, else compiled over the side's columns
enum SideFilter {
    Storage(Box<dyn StorageExpr>),
    Row(RowFilter),
}

impl SideFilter {
    fn matches(&self, row: &Row) -> Result<bool> {
        match self {
            SideFilter::Storage(expr) => expr.evaluate(row),
            SideFilter::Row(filter) => filter.matches_checked(row),
        }
    }
}

struct SideKeep<'f> {
    filter: Option<&'f SideFilter>,
    offset: usize,
    limit: Option<usize>,
    skipped: usize,
    failed: Option<Error>,
    rows: RowVec,
}

impl<'f> SideKeep<'f> {
    fn new(filter: Option<&'f SideFilter>, offset: usize, limit: Option<usize>) -> Self {
        Self {
            filter,
            offset,
            limit,
            skipped: 0,
            failed: None,
            rows: RowVec::new(),
        }
    }

    /// Whether the read goes on past `row`
    fn keep(&mut self, id: i64, row: Row) -> bool {
        match self.filter.map(|filter| filter.matches(&row)) {
            Some(Ok(false)) => return true,
            Some(Err(err)) => {
                self.failed = Some(err);
                return false;
            }
            Some(Ok(true)) | None => {}
        }
        if self.skipped < self.offset {
            self.skipped += 1;
            return true;
        }
        self.rows.push((id, row));
        self.limit.is_none_or(|limit| self.rows.len() < limit)
    }

    /// The rows kept, or the error that stopped the read
    fn rows(self) -> Result<RowVec> {
        match self.failed {
            Some(err) => Err(err),
            None => Ok(self.rows),
        }
    }
}

/// The tables a prepared UPDATE's or DELETE's blocks read, opened before
/// the statement writes, and the context they read under
pub(crate) struct DmlTables {
    tables: BlockTables,
    /// The context the blocks read under, None without a block
    inner_ctx: Option<ExecutionContext>,
}

/// The rows an UPDATE may write, each asked its WHERE as it is written
/// unless the scan took it whole
pub(crate) enum Candidates {
    /// The scan proves that no row passes
    Pruned,
    /// The rows a set test's keys name, by row id
    Keyed(Vec<i64>),
    /// A scan narrowed by the conjuncts without a subquery
    Scan(Option<Box<dyn StorageExpr>>),
    /// A scan that takes the whole WHERE: its rows pass it
    Whole(Option<Box<dyn StorageExpr>>),
}

/// One execution of a prepared UPDATE or DELETE over its target's rows
pub(crate) struct DmlRunner<'a> {
    runner: PreparedRunner<'a>,
    prepared: &'a PreparedDml,
}

impl<'a> DmlRunner<'a> {
    /// A run of `prepared` for a target of about `rows` rows, its run slots
    /// computed before the statement reads a row
    pub(crate) fn new(
        executor: &'a Executor,
        prepared: &'a PreparedDml,
        ctx: &'a ExecutionContext,
        tables: DmlTables,
        rows: usize,
    ) -> Result<Self> {
        let mut runner = PreparedRunner::new(
            executor,
            &prepared.blocks,
            &prepared.holes,
            ctx,
            tables
                .inner_ctx
                .map_or(std::borrow::Cow::Borrowed(ctx), std::borrow::Cow::Owned),
            tables.tables,
            Some(rows),
            None,
        );
        runner.fill_run_slots()?;
        Ok(Self { runner, prepared })
    }

    /// `program` bound to all the run knows now, see [`PreparedRunner::bind`]
    pub(crate) fn bind(&self, program: &SharedProgram) -> Bound {
        self.runner.bind(program)
    }

    /// `bound`'s program, bound again when a block was read since
    pub(crate) fn current<'b>(&self, bound: &'b mut Bound) -> &'b SharedProgram {
        self.runner.current(bound)
    }

    /// Whether the statement's programs read a row with its row id past its
    /// columns
    pub(crate) fn widens(&self) -> bool {
        self.prepared.widen
    }

    /// What the statement's programs read for `row`: its parameters, its
    /// run slots and its blocks
    pub(crate) fn context<'r>(&'r self, row: &'r Row) -> ExecuteContext<'r> {
        self.runner
            .exec_over(row, &self.runner.base)
            .with_subquery_executor(&self.runner)
    }

    /// Whether the row of `exec` passes the WHERE; every row passes a
    /// statement without one
    pub(crate) fn matches(&self, vm: &mut ExprVM, exec: &ExecuteContext) -> Result<bool> {
        match &self.prepared.where_ {
            Some(where_) => self.runner.passes(vm, &where_.whole, exec),
            None => Ok(true),
        }
    }

    /// The rows of `table` the WHERE may pass, read as a prepared SELECT
    /// reads them but not yet asked the WHERE
    pub(crate) fn candidates(
        &self,
        table: &dyn Table,
        ctx: &ExecutionContext,
    ) -> Result<Candidates> {
        let Some(where_) = &self.prepared.where_ else {
            return Ok(Candidates::Whole(None));
        };
        let Some(scan) = self.runner.where_scan(where_, None, None, table, ctx)? else {
            return Ok(Candidates::Pruned);
        };
        if let Some((rows, _)) = self.runner.narrowed_rows(where_.narrowing, table, None)? {
            return Ok(Candidates::Keyed(
                rows.into_iter().map(|(id, _)| id).collect(),
            ));
        }
        // The scan takes the narrowing's own set once it declined
        let scan = match where_.narrowing_set {
            Some(slot) => self
                .runner
                .where_scan(where_, None, Some(slot), table, ctx)?,
            None => Some(scan),
        };
        Ok(match scan {
            Some((storage_expr, true, ..)) => Candidates::Whole(storage_expr),
            Some((storage_expr, ..)) => Candidates::Scan(storage_expr),
            None => Candidates::Pruned,
        })
    }

    /// The access the WHERE's scan reads `target` by, decided at preparation;
    /// None when it was decided over another store than the one `target`
    /// reads, or not decided, which leaves it to the run
    pub(crate) fn access(&self, target: &dyn Table) -> Option<ScanAccess<'a>> {
        self.prepared.scan.as_ref()?.access(target, false)
    }

    /// The scan of `table` that takes the whole WHERE, found without reading
    /// a row: None when a narrowing reads the rows or the scan takes part
    pub(crate) fn whole_scan(
        &self,
        table: &dyn Table,
        ctx: &ExecutionContext,
    ) -> Result<Option<Option<Box<dyn StorageExpr>>>> {
        let Some(where_) = &self.prepared.where_ else {
            return Ok(Some(None));
        };
        if where_.narrowing.is_some() {
            return Ok(None);
        }
        Ok(
            match self.runner.where_scan(where_, None, None, table, ctx)? {
                Some((storage_expr, true, ..)) => Some(storage_expr),
                _ => None,
            },
        )
    }

    /// Hand `keep` the row id and row of each row of `table` the WHERE
    /// passes, read as a prepared SELECT reads its rows: through its
    /// narrowing, or a scan the conjuncts without a subquery narrow
    pub(crate) fn passing_rows(
        &self,
        table: &dyn Table,
        ctx: &ExecutionContext,
        mut keep: impl FnMut(i64, Row),
    ) -> Result<()> {
        let Some(where_) = &self.prepared.where_ else {
            return Err(Error::internal("a prepared statement without WHERE"));
        };
        let mut each = |id: i64, _: u64, row: Row| {
            keep(id, row);
            true
        };
        match self.runner.passing_rows(
            (where_, self.prepared.scan.as_ref()),
            None,
            table,
            ctx,
            None,
            (Take::Kept, false),
            &mut each,
        )? {
            Passing::Pruned | Passing::Read => Ok(()),
            Passing::Answers(_) | Passing::Scan(_) | Passing::Filtered(..) => Err(Error::internal(
                "a statement without a LIMIT read the scan's answers",
            )),
        }
    }

    /// Each SET value's program with the column it writes
    pub(crate) fn sets(&self) -> &'a [(usize, SharedProgram)] {
        &self.prepared.sets
    }

    /// The CHECK constraints of `schema` reading a column the SET writes,
    /// compiled by the first run that compiles them all, held for the next
    pub(crate) fn update_checks(
        &self,
        schema: &Schema,
    ) -> Result<Arc<Vec<super::dml::CompiledCheck>>> {
        if let Some(checks) = self.prepared.checks.get() {
            return Ok(Arc::clone(checks));
        }
        let sets = &self.prepared.sets;
        let checks = super::dml::checks_reading(super::dml::compile_check_programs(schema)?, |c| {
            sets.iter().any(|(at, _)| *at == c)
        });
        Ok(Arc::clone(
            self.prepared.checks.get_or_init(|| Arc::new(checks)),
        ))
    }

    /// The programs of each VALUES row, None for a value without a subquery
    pub(crate) fn values(&self) -> &'a [Vec<Option<SharedProgram>>] {
        &self.prepared.values
    }

    /// The ON CONFLICT DO UPDATE, its programs over the row met joined with
    /// the excluded row; None without a prepared one
    pub(crate) fn conflict_upsert(&self) -> Option<&'a Arc<super::dml::CompiledUpsert>> {
        self.prepared
            .conflict
            .as_ref()
            .map(|conflict| &conflict.upsert)
    }

    /// The RETURNING's programs over the row returned, one for each column
    /// of its result; None without a prepared one
    pub(crate) fn returning(&self) -> Option<&'a [SharedProgram]> {
        self.prepared
            .returning
            .as_ref()
            .map(|returning| returning.programs.as_slice())
    }

    /// The names of the RETURNING's result columns; None without a
    /// prepared RETURNING
    pub(crate) fn returning_names(&self) -> Option<&'a CompactArc<Vec<String>>> {
        self.prepared
            .returning
            .as_ref()
            .map(|returning| &returning.names)
    }
}

/// The conjuncts of a block's `where_clause` that read no column, or compare
/// a column of its table function `name` with a value that reads none: they
/// narrow the range it generates, or skip it, as a statement's WHERE does
fn function_range(where_clause: Option<&Expression>, name: &str) -> Option<Box<Expression>> {
    let own = |expr: &Expression| match expr {
        Expression::Identifier(_) => true,
        Expression::QualifiedIdentifier(qi) => qi.qualifier.value_lower == name,
        _ => false,
    };
    let mut parts = Vec::new();
    conjuncts(where_clause?, &mut parts);
    let range = parts
        .into_iter()
        .filter(|part| {
            !mentions_column(part)
                || match part {
                    Expression::Infix(infix) => {
                        (own(&infix.left) && !mentions_column(&infix.right))
                            || (own(&infix.right) && !mentions_column(&infix.left))
                    }
                    Expression::Between(between) => {
                        !between.not
                            && own(&between.expr)
                            && !mentions_column(&between.lower)
                            && !mentions_column(&between.upper)
                    }
                    _ => false,
                }
        })
        .cloned()
        .collect();
    combine_predicates_with_and(range).map(Box::new)
}

/// Whether `expr`, rewritten with its blocks in `blocks`, asks one of them
/// of each row: any but an uncorrelated block's value or members, which a
/// run reads once
fn asks_per_row(expr: &Expression, blocks: &[Option<PreparedSubquery>]) -> bool {
    let block = |mark: &SelectStatement| {
        mark.prepared
            .and_then(|id| blocks.get(usize::from(id))?.as_ref())
    };
    let members =
        |mark: &SelectStatement| block(mark).is_some_and(|sq| sq.member_set_test().is_some());
    let once = |mark: &SelectStatement| block(mark).is_some_and(|sq| sq.uncorrelated());
    match expr {
        Expression::In(in_expr) => match in_expr.right.as_ref() {
            Expression::ScalarSubquery(mark) => {
                !members(&mark.subquery) || asks_per_row(&in_expr.left, blocks)
            }
            right => asks_per_row(&in_expr.left, blocks) || asks_per_row(right, blocks),
        },
        Expression::AllAny(all_any) => {
            !members(&all_any.subquery) || asks_per_row(&all_any.left, blocks)
        }
        Expression::ScalarSubquery(mark) => !once(&mark.subquery),
        Expression::Exists(mark) => !once(&mark.subquery),
        other => {
            let mut found = false;
            let _ = for_each_child(other, &mut |child| {
                found |= asks_per_row(child, blocks);
                Ok(())
            });
            found
        }
    }
}

/// Whether `expr` holds a subquery anywhere in it
pub(crate) fn mentions_subquery(expr: &Expression) -> bool {
    match expr {
        Expression::ScalarSubquery(_) | Expression::Exists(_) | Expression::AllAny(_) => true,
        other => {
            let mut found = false;
            let _ = for_each_child(other, &mut |child| {
                found |= mentions_subquery(child);
                Ok(())
            });
            found
        }
    }
}

/// The conditions `filter` of side `side` (0 the left, 1 the right) of the
/// joined row `scope`, the left side its first `left_width` columns: the
/// parts the side keeps, and those whose subquery reads the other side,
/// which the joined row asks. A view a subquery names runs only when `runs`
fn crossing_parts(
    executor: &Executor,
    ctx: &ExecutionContext,
    side: usize,
    filter: &Expression,
    scope: &ScopeTable,
    left_width: usize,
    runs: bool,
) -> Result<(Option<Expression>, Vec<Expression>)> {
    let mut parts = Vec::new();
    conjuncts(filter, &mut parts);
    let (mut kept, mut moved) = (Vec::new(), Vec::new());
    let other = 2 >> side;
    for part in parts {
        match mentions_subquery(part)
            && sides_read_within(executor, ctx, part, scope, left_width, runs)? & other != 0
        {
            true => moved.push(part.clone()),
            false => kept.push(part.clone()),
        }
    }
    Ok((conjunction(kept), moved))
}

/// [`crossing_parts`] of a join's WHERE split by `split` over the joined row
/// of `join`'s `sides`, as EXPLAIN shows it: no view runs. The moved parts
/// join the third part, the joined row's. None when the sides' columns are
/// not known or a name does not bind
pub(crate) fn explain_crossing_parts(
    executor: &Executor,
    ctx: &ExecutionContext,
    join: &JoinTableSource,
    sides: &JoinSides,
    split: &[Option<Expression>; 3],
) -> Option<[Option<Expression>; 3]> {
    let [left, right] = side_scopes(join, sides).ok()??;
    let left_width = left.columns.len();
    let scope = ScopeTable::joined(join, left, right).by_position();
    let mut own = [None, None];
    let mut moved = Vec::new();
    for (i, filter) in split[..2].iter().enumerate() {
        let Some(filter) = filter else {
            continue;
        };
        let (kept, crossing) =
            crossing_parts(executor, ctx, i, filter, &scope, left_width, false).ok()?;
        own[i] = kept;
        moved.extend(crossing);
    }
    let [l, r] = own;
    let joined = conjunction(split[2].iter().cloned().chain(moved).collect());
    Some([l, r, joined])
}

/// The sides of the joined row `scope`, the left one its first `left_width`
/// columns, that a subquery of `expr` reads: bit 0 the left, bit 1 the right.
/// A view a subquery names runs only when `runs`
fn sides_read_within(
    executor: &Executor,
    ctx: &ExecutionContext,
    expr: &Expression,
    scope: &ScopeTable,
    left_width: usize,
    runs: bool,
) -> Result<u8> {
    let mut read = 0;
    let mut on = |reach: Reach<'_>| match reach {
        Reach::Outer(expr, depth, index) => {
            if depth == 1 {
                read |= if index < left_width { 1 } else { 2 };
            }
            Ok(Some(expr.clone()))
        }
        Reach::OuterStar(1, columns) => {
            if columns.start < left_width {
                read |= 1;
            }
            if columns.end > left_width {
                read |= 2;
            }
            Ok(None)
        }
        Reach::Param(_) | Reach::OuterStar(..) | Reach::DistinctAlias(..) => Ok(None),
    };
    let mut walk = StatementWalk {
        executor,
        ctx,
        on: &mut on,
        runs,
        visible: Vec::new(),
        ctes: Vec::new(),
    };
    walk.subqueries_of(expr, &[scope])?;
    Ok(read)
}

impl Builder<'_> {
    /// The WHERE of the statement whose row is `chain`'s first scope, over
    /// `schema`: each conjunct rewritten, the ones a scan takes, and the
    /// EXISTS and IN tests whose keys may name its rows
    fn statement_where(
        &mut self,
        chain: &Chain<'_>,
        schema: &Schema,
        where_clause: &Expression,
        work: &mut Rewritten,
        run_slots: &mut Vec<(usize, Expression)>,
    ) -> Result<WhereParts> {
        let mut parts = Vec::new();
        conjuncts(where_clause, &mut parts);
        let mut rewritten: Vec<(Expression, bool)> = Vec::with_capacity(parts.len());
        let mut set_tests = Vec::new();
        let mut left_out = Vec::new();
        for (at, part) in parts.into_iter().enumerate() {
            let part = self.statement_conjunct(chain, part, false, work, run_slots)?;
            let scanned = !mentions_subquery(&part)
                && !needs_folding(&part)
                && scans_whole(&part, schema)
                && match filter_takes(&part, schema, left_out.is_empty()) {
                    Some(taken) => {
                        if !taken {
                            left_out.push(at);
                        }
                        taken
                    }
                    // The filter's AND orders this one after those it left out
                    None => {
                        for i in left_out.drain(..) {
                            rewritten[i].1 = true;
                        }
                        true
                    }
                };
            let set_test = match &part {
                Expression::Exists(mark) => Some((&mark.subquery, false, None)),
                Expression::Prefix(prefix) if prefix.op_type == PrefixOperator::Not => {
                    match prefix.right.as_ref() {
                        Expression::Exists(mark) => Some((&mark.subquery, true, None)),
                        _ => None,
                    }
                }
                Expression::In(in_expr) => match (&*in_expr.right, bound_column(&in_expr.left)) {
                    (Expression::ScalarSubquery(mark), Some(column)) => {
                        Some((&mark.subquery, in_expr.not, Some(column)))
                    }
                    _ => None,
                },
                Expression::AllAny(all_any) => bound_column(&all_any.left)
                    .map(|column| (&all_any.subquery, false, Some(column))),
                _ => None,
            };
            if let Some((mark, negated, column)) = set_test {
                set_tests.extend(mark.prepared.map(|id| (id, negated, column, at)));
            }
            rewritten.push((part, scanned));
        }
        let conjuncts = rewritten.len();
        let pushed_count = rewritten.iter().filter(|&&(_, pushed)| pushed).count();
        // The conjuncts the `kept` test keeps; TRUE for none
        let rest = |kept: &dyn Fn(usize, bool) -> bool| {
            let parts = rewritten
                .iter()
                .enumerate()
                .filter(|&(i, &(_, pushed))| kept(i, pushed))
                .map(|(_, (part, _))| part.clone())
                .collect();
            conjunction(parts).unwrap_or_else(true_literal)
        };
        let scanned = match pushed_count {
            0 => None,
            n if n == conjuncts => None,
            _ => Some(rest(&|_, pushed| !pushed)),
        };
        let narrowed = set_tests
            .iter()
            .map(|&(.., at)| {
                let scanned = (pushed_count > 0).then(|| rest(&|i, pushed| i != at && !pushed));
                (rest(&|i, _| i != at), scanned)
            })
            .collect();
        // The first primary key equality, else every equality; a primary key
        // read leaves the others unread
        let pk = match schema.primary_key_indices() {
            [pk] => Some(*pk),
            _ => None,
        };
        let mut point = None;
        let mut equalities = Vec::new();
        for (at, (part, _)) in rewritten.iter().enumerate() {
            let Some(key) = PreparedComparison::from_conjunct(part, schema)
                .filter(|key| key.operator == Operator::Eq)
            else {
                continue;
            };
            if pk.is_some_and(|pk| key.equates(pk)) {
                point = Some((key, (conjuncts > 1).then(|| rest(&|i, _| i != at))));
                equalities = Vec::new();
                break;
            }
            equalities.push(key);
        }
        // A table without a primary key reads its rows by the ids its slot names
        let ids = schema
            .rowid_column()
            .is_none()
            .then(|| {
                let slot = schema.columns.len();
                rewritten.iter().find_map(|(part, _)| slot_keys(part, slot))
            })
            .flatten();
        // A WHERE pushed whole is its own pushdown: the clause stands for it
        let pushed = (pushed_count < conjuncts).then(|| {
            rewritten
                .iter()
                .filter(|&&(_, pushed)| pushed)
                .map(|(part, _)| part.clone())
                .collect()
        });
        let clause = conjunction(rewritten.into_iter().map(|(part, _)| part).collect())
            .ok_or_else(|| Error::internal("a prepared statement without WHERE"))?;
        Ok(WhereParts {
            clause,
            pushed,
            scanned,
            narrowed,
            set_tests,
            point,
            equalities,
            ids,
            conjuncts,
        })
    }

    /// Whether `conjunct`, a condition on the one table of `chain` over
    /// `schema`, binds to what a run reads before the table's first row: its
    /// blocks uncorrelated, read once for their values or sets. Tried as the
    /// WHERE prepares it, and given back
    fn binds_before_rows(
        &mut self,
        chain: &Chain<'_>,
        schema: &Schema,
        conjunct: &Expression,
    ) -> Result<bool> {
        let (next_slot, blocks) = (self.next_slot, self.subqueries.len());
        let parts = self.statement_where(
            chain,
            schema,
            conjunct,
            &mut Rewritten::default(),
            &mut Vec::new(),
        );
        let binds = parts.map(|parts| !asks_per_row(&parts.clause, &self.subqueries));
        self.next_slot = next_slot;
        self.where_slots.retain(|slot| *slot < next_slot);
        self.subqueries.truncate(blocks);
        binds
    }

    /// A top-level conjunct of the statement's WHERE, or with `nested` a
    /// test under one. The value a column is compared with becomes a run
    /// slot when it reads no row, so the scan can take the comparison; at
    /// the top it may read uncorrelated subqueries
    fn statement_conjunct(
        &mut self,
        chain: &Chain<'_>,
        conjunct: &Expression,
        nested: bool,
        work: &mut Rewritten,
        run_slots: &mut Vec<(usize, Expression)>,
    ) -> Result<Expression> {
        let is_column = |expr: &Expression| -> Result<bool> {
            Ok(matches!(chain.resolve(expr)?, Some((0, _))))
        };
        let infix = match conjunct {
            // The tests under an OR, and the conjunctions under it, take
            // their values as a top-level test does
            Expression::Infix(infix)
                if matches!(infix.op_type, InfixOperator::And | InfixOperator::Or) =>
            {
                let left = self.statement_conjunct(chain, &infix.left, true, work, run_slots)?;
                let right = self.statement_conjunct(chain, &infix.right, true, work, run_slots)?;
                return Ok(Expression::Infix(InfixExpression {
                    token: infix.token.clone(),
                    left: Box::new(left),
                    operator: infix.operator.clone(),
                    op_type: infix.op_type,
                    right: Box::new(right),
                }));
            }
            Expression::Infix(infix) if is_comparison(infix.op_type) => infix,
            // A list's members and a range's bounds are values as a
            // comparison's is
            Expression::In(list) if !list.not && is_column(&list.left)? => {
                let members = match list.right.as_ref() {
                    Expression::List(l) => &l.elements,
                    Expression::ExpressionList(l) => &l.expressions,
                    _ => return self.rewrite(chain, None, conjunct, work),
                };
                let mut values = Vec::with_capacity(members.len());
                for member in members {
                    values.push(self.conjunct_value(chain, member, nested, work, run_slots)?);
                }
                let right = match list.right.as_ref() {
                    Expression::List(l) => Expression::List(Box::new(ListExpression {
                        token: l.token.clone(),
                        elements: values,
                    })),
                    _ => Expression::ExpressionList(Box::new(ExpressionList {
                        token: list.token.clone(),
                        expressions: values,
                    })),
                };
                return Ok(Expression::In(InExpression {
                    token: list.token.clone(),
                    left: Box::new(self.rewrite(chain, None, &list.left, work)?),
                    right: Box::new(right),
                    not: false,
                }));
            }
            Expression::Between(between) if is_column(&between.expr)? => {
                return Ok(Expression::Between(BetweenExpression {
                    token: between.token.clone(),
                    expr: Box::new(self.rewrite(chain, None, &between.expr, work)?),
                    lower: Box::new(self.conjunct_value(
                        chain,
                        &between.lower,
                        nested,
                        work,
                        run_slots,
                    )?),
                    upper: Box::new(self.conjunct_value(
                        chain,
                        &between.upper,
                        nested,
                        work,
                        run_slots,
                    )?),
                    not: between.not,
                }));
            }
            _ => return self.rewrite(chain, None, conjunct, work),
        };
        let column_left = is_column(&infix.left)?;
        let column_right = is_column(&infix.right)?;
        let value = match (column_left, column_right) {
            (true, false) => &infix.right,
            (false, true) => &infix.left,
            _ => return self.rewrite(chain, None, conjunct, work),
        };
        let value = self.conjunct_value(chain, value, nested, work, run_slots)?;
        let column = if column_left {
            &infix.left
        } else {
            &infix.right
        };
        let column = self.rewrite(chain, None, column, work)?;
        let (left, right) = if column_left {
            (column, value)
        } else {
            (value, column)
        };
        Ok(Expression::Infix(InfixExpression {
            token: infix.token.clone(),
            left: Box::new(left),
            operator: infix.operator.clone(),
            op_type: infix.op_type,
            right: Box::new(right),
        }))
    }

    /// A value a conjunct tests its column against, rewritten: one that
    /// reads no row, is more than a literal and is not volatile is a run
    /// slot, computed once per run so the scan can take it, its error raised
    /// where a row reads it. A `nested` value's block stays in the row's
    /// program, run only for a row that needs it
    fn conjunct_value(
        &mut self,
        chain: &Chain<'_>,
        value: &Expression,
        nested: bool,
        work: &mut Rewritten,
        run_slots: &mut Vec<(usize, Expression)>,
    ) -> Result<Expression> {
        let mut value_work = Rewritten::default();
        let rewritten = self.rewrite(chain, None, value, &mut value_work)?;
        if !value_work.reads_row
            && !is_leaf(value)
            && !volatile(value, global_registry())
            && !(nested && mentions_subquery(value))
        {
            let slot = self.slot();
            self.where_slots.push(slot);
            run_slots.push((slot, rewritten));
            return Ok(written_slot(slot, value));
        }
        work.reads_row |= value_work.reads_row;
        Ok(rewritten)
    }
}

/// What a name in a FROM reads
enum Named<'c> {
    Cte(&'c super::cte::CteData),
    View(Arc<ViewDefinition>),
    Table,
}

impl Executor {
    /// What `name` reads in `ctx`: a CTE the context holds before a view,
    /// and a view before a table
    fn named<'c>(&self, ctx: &'c ExecutionContext, name: &str) -> Result<Named<'c>> {
        if let Some(cte) = ctx.get_cte_by_lower(name) {
            return Ok(Named::Cte(cte));
        }
        Ok(match self.engine.get_view_lowercase(name)? {
            Some(view) => Named::View(view),
            None => Named::Table,
        })
    }

    /// Whether `stmt` reads one source that is not a table: a CTE, its own
    /// or one `ctx` holds, a view, a derived table, a VALUES list, a table
    /// function, or no FROM
    pub(crate) fn reads_source(&self, stmt: &SelectStatement, ctx: &ExecutionContext) -> bool {
        match stmt.table_expr.as_deref() {
            Some(Expression::TableSource(ts)) => {
                let name = &ts.name.value_lower;
                let own = stmt
                    .with
                    .as_ref()
                    .is_some_and(|with| with.ctes.iter().any(|cte| cte.name.value_lower == *name));
                own || ts.as_of.is_some()
                    || !matches!(self.named(ctx, name), Ok(Named::Table) | Err(_))
            }
            Some(Expression::JoinSource(_)) => false,
            _ => true,
        }
    }

    /// What EXPLAIN names `stmt`'s FROM by when it reads no table, or no
    /// FROM; None for a table or a join
    fn source_line(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
    ) -> Result<Option<String>> {
        let named = |kind: &str, alias: &Option<Identifier>| match alias {
            Some(alias) => format!("{kind} {}", alias.value_lower),
            None => kind.to_string(),
        };
        Ok(Some(match stmt.table_expr.as_deref() {
            Some(Expression::TableSource(ts)) => match self.named(ctx, &ts.name.value_lower)? {
                Named::Cte(_) => format!("Cte {}", ts.name.value_lower),
                Named::View(_) => format!("View {}", ts.name.value_lower),
                Named::Table if ts.as_of.is_some() => format!("AsOf {}", ts.name.value_lower),
                Named::Table => return Ok(None),
            },
            Some(Expression::SubquerySource(derived)) => named("Derived", &derived.alias),
            Some(Expression::ValuesSource(values)) => named("Values", &values.alias),
            Some(Expression::FunctionTableSource(function)) => {
                format!("Function {}", function.function.value_lower)
            }
            None => "OneRow".to_string(),
            Some(_) => return Ok(None),
        }))
    }

    /// The plan of `stmt`, which the runner reads over one source, a table
    /// when it asks blocks, or after its WITH, as EXPLAIN shows it, then its
    /// blocks; None for a statement the plan cannot show
    pub(crate) fn explain_over_source(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
    ) -> Option<Vec<String>> {
        let shape = get_classification(stmt);
        let blocks = shape.where_has_subqueries || shape.output_has_subqueries;
        let family = match blocks {
            true => self.prepared_family(stmt, &shape),
            false => self.planned_family(stmt, &shape),
        };
        if family.is_err() || matches!(stmt.table_expr.as_deref(), Some(Expression::JoinSource(_)))
        {
            return None;
        }
        let Some(with) = stmt.with.as_ref() else {
            return self.explain_source(stmt, ctx, &[], blocks);
        };
        if let Some(inlined) = self.try_inline_ctes(stmt, with) {
            return Some(self.explain_lines(&inlined, ctx));
        }
        // Each CTE named before the statement runs, its rows left empty,
        // beside the CTEs of the WITH clauses around it as the run holds them
        let mut registry = super::cte::CteRegistry::within(ctx);
        let mut bodies = Vec::with_capacity(with.ctes.len());
        for cte in &with.ctes {
            if cte.is_recursive {
                return None;
            }
            let ctes = ctx.with_cte_data(registry.data());
            let mut names = self.statement_names(&cte.query, &ctes).ok()?;
            if !cte.column_names.is_empty() {
                if cte.column_names.len() != names.len() {
                    return None;
                }
                names = cte
                    .column_names
                    .iter()
                    .map(|c| c.value.to_string())
                    .collect();
            }
            let body = self.explain_lines(&cte.query, &ctes);
            bodies.push((cte.name.value_lower.clone(), body));
            registry.store(&cte.name.value, names, RowVec::new());
        }
        self.explain_source(stmt, &ctx.with_cte_data(registry.data()), &bodies, blocks)
    }

    /// The plan of `stmt` over its one source, the CTEs of its WITH planned
    /// as `bodies`, prepared as its run prepares it, then, when it asks
    /// `blocks`, those blocks and the CTEs its source line does not show
    fn explain_source(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        bodies: &[(SmartString, Vec<String>)],
        blocks: bool,
    ) -> Option<Vec<String>> {
        let source = match stmt.table_expr.as_deref() {
            Some(Expression::TableSource(ts)) => Some(&ts.name.value_lower),
            _ => None,
        };
        let asked = |prepared: &PreparedSelect, mut lines: Vec<String>| {
            if blocks {
                lines.push("Prepared: yes".to_string());
                let mut listed = Vec::new();
                prepared.blocks.explain("  ", ("", 0), &mut listed);
                if !listed.is_empty() {
                    lines.push("Subqueries:".to_string());
                    lines.extend(listed);
                }
                let mut ctes = bodies
                    .iter()
                    .filter(|(cte, _)| Some(cte) != source)
                    .peekable();
                if ctes.peek().is_some() {
                    lines.push("Ctes:".to_string());
                }
                for (cte, body) in ctes {
                    lines.push(format!("  {cte}"));
                    lines.extend(body.iter().map(|line| format!("    {line}")));
                }
            }
            lines
        };
        // A table read is the planner's own unless a block asks for it
        if let Some(Expression::TableSource(ts)) = stmt.table_expr.as_deref() {
            let name = &ts.name.value_lower;
            if ts.as_of.is_none() && matches!(self.named(ctx, name).ok()?, Named::Table) {
                if !blocks {
                    return None;
                }
                let scope = ts.alias.as_ref().map_or(name, |alias| &alias.value_lower);
                let schema = self.engine.get_table_schema(name).ok()?;
                let columns = schema.column_names_arc();
                let held = || (std::borrow::Cow::Borrowed(&*schema), true);
                let prepared = self
                    .prepared_for(None, stmt, &columns, held, scope, ctx, (false, false))
                    .ok()?;
                let first = prepared.explain(
                    &first_branch_of(stmt),
                    (name, global_registry()),
                    Vec::new(),
                    true,
                )?;
                return Some(asked(
                    &prepared,
                    self.explain_set_operations(stmt, first, ctx),
                ));
            }
        }
        if stmt.distinct || !stmt.distinct_on.is_empty() || !stmt.set_operations.is_empty() {
            return None;
        }
        let inner_ctx = ctx.with_incremented_query_depth();
        let scope = |alias: &Option<Identifier>| {
            alias
                .as_ref()
                .map(|a| a.value_lower.clone())
                .unwrap_or_default()
        };
        let (columns, scope, body) = match stmt.table_expr.as_deref() {
            Some(Expression::TableSource(ts)) => {
                let name = &ts.name.value_lower;
                let scope = ts.alias.as_ref().map_or(name, |a| &a.value_lower).clone();
                match self.named(ctx, name).ok()? {
                    Named::Cte((columns, _)) => {
                        let body = bodies.iter().find(|(cte, _)| cte == name);
                        let body = body.map(|(_, body)| body.clone()).unwrap_or_default();
                        (columns.to_vec(), scope, body)
                    }
                    Named::View(view) => {
                        let names = view_names(self, &view, &inner_ctx, false).ok()?;
                        let plan = self.parse_view_statement(&view.query).ok()?;
                        let Statement::Select(select) = plan.statement.as_ref() else {
                            return None;
                        };
                        let body =
                            self.explain_lines(select, &inner_ctx.with_incremented_view_depth());
                        (names, scope, body)
                    }
                    Named::Table if ts.as_of.is_some() => {
                        let schema = self.engine.get_table_schema(name).ok()?;
                        (schema.column_names_owned().to_vec(), scope, Vec::new())
                    }
                    Named::Table => return None,
                }
            }
            Some(Expression::SubquerySource(derived)) => {
                let names = self.statement_names(&derived.subquery, &inner_ctx).ok()?;
                let body = self.explain_lines(&derived.subquery, &inner_ctx);
                (names, scope(&derived.alias), body)
            }
            Some(Expression::ValuesSource(values)) => (
                Self::values_columns(values),
                scope(&values.alias),
                Vec::new(),
            ),
            Some(Expression::FunctionTableSource(function)) => {
                let name = function.alias.as_ref().unwrap_or(&function.function);
                let columns = Self::tvf_columns(function).ok()?;
                (columns, name.value_lower.clone(), Vec::new())
            }
            None => (Vec::new(), SmartString::new(""), Vec::new()),
            Some(_) => return None,
        };
        let schema = || {
            (
                std::borrow::Cow::Owned(untyped_schema(&scope, &columns)),
                false,
            )
        };
        let prepared = self
            .prepared_for(None, stmt, &columns, schema, &scope, ctx, (false, false))
            .ok()?;
        let lines = prepared.explain(stmt, (&scope, global_registry()), body, false)?;
        Some(asked(&prepared, lines))
    }

    /// The plan of `stmt`, run by a statement over it, as EXPLAIN shows it:
    /// the runner's for a statement over a source, else the general path's,
    /// which runs every other one
    pub(super) fn explain_lines(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
    ) -> Vec<String> {
        // A body over a table runs as the planner plans it into its slot,
        // reading no key itself, and one asking blocks as the runner reads it
        let planned = match self.reads_source(stmt, ctx) {
            true => self.explain_over_source(stmt, ctx),
            false => self.explain_planned(stmt, ctx, false).or_else(|| {
                let shape = get_classification(stmt);
                (shape.where_has_subqueries || shape.output_has_subqueries)
                    .then(|| self.explain_over_source(stmt, ctx))
                    .flatten()
            }),
        };
        planned.unwrap_or_else(|| self.general_explain(stmt, ctx))
    }

    /// The general path's EXPLAIN of `stmt`
    fn general_explain(&self, stmt: &SelectStatement, ctx: &ExecutionContext) -> Vec<String> {
        let mut lines = Vec::new();
        self.explain_statement(&Statement::Select(stmt.clone()), &mut lines, 0, ctx);
        lines
    }

    /// The names `stmt`'s rows have, read from the catalog and `ctx`
    /// without running it
    fn statement_names(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
    ) -> Result<Vec<String>> {
        self.statement_names_under(stmt, ctx, Vec::new())
    }

    /// [`Self::statement_names`] with the CTEs `ctes` around it in scope
    fn statement_names_under(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        ctes: Vec<(SmartString, Vec<String>)>,
    ) -> Result<Vec<String>> {
        Ok(self.statement_walked(stmt, ctx, ctes)?.0)
    }

    /// [`Self::statement_names_under`] with the scope its own FROM gives
    fn statement_walked(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        ctes: Vec<(SmartString, Vec<String>)>,
    ) -> Result<(Vec<String>, ScopeTable)> {
        let (_, names, own) = StatementWalk {
            executor: self,
            ctx,
            on: &mut |_| Ok(None),
            runs: false,
            visible: Vec::new(),
            ctes,
        }
        .statement(stmt, &[], 0, Check::Off)?;
        Ok((names, own))
    }

    /// The tables `select` reads, unknown when one of them is a view or it
    /// reads anything else
    fn read_tables(&self, select: &SelectStatement) -> Option<Vec<SmartString>> {
        subquery_cache_tables(select)
            .filter(|tables| {
                tables
                    .iter()
                    .all(|table| matches!(self.engine.get_view_lowercase(table), Ok(None)))
            })
            .map(|tables| {
                tables
                    .iter()
                    .map(|table| SmartString::from(&**table))
                    .collect()
            })
    }

    /// The columns and rows of `run`'s statement as `ctx` reads them
    fn statement_rows(
        &self,
        run: &StatementRun,
        ctx: &ExecutionContext,
    ) -> Result<(Vec<String>, RowVec)> {
        // Read whole below
        let result = self.execute_source_statement(
            &run.statement,
            ctx,
            Some(&run.classification),
            Some(&run.compiled),
            super::query::CacheReadAhead::Whole,
        )?;
        let columns = result.columns().to_vec();
        Ok((
            columns,
            Self::materialize_result(result, ctx.deadline_of_call())?,
        ))
    }

    /// Whether a source read when a call first needs it is the one the plan
    /// named its columns for; a view's query may have changed since
    fn source_holds(&self, source: &BlockSource) -> Result<bool> {
        Ok(match source {
            BlockSource::View(name, query) => self
                .engine
                .get_view_lowercase(name)?
                .is_some_and(|view| view.query == *query),
            _ => true,
        })
    }

    /// A block source's rows for this run, as `ctx` reads them; None when
    /// they no longer have the columns `schema` was prepared with
    fn source_rows(
        &self,
        source: &BlockSource,
        schema: &Schema,
        ctx: &ExecutionContext,
    ) -> Result<Option<SourceRows>> {
        let fits = |columns: &[String]| source_fits(columns, schema);
        let (columns, rows) = match source {
            BlockSource::Cte(name) => {
                let (columns, rows) = ctx
                    .get_cte_by_lower(name)
                    .ok_or_else(|| Error::TableOrViewNotFound(name.to_string()))?;
                return Ok(fits(columns).then(|| CompactArc::clone(rows)));
            }
            BlockSource::View(name, ..) => {
                let Some(view) = self.engine.get_view_lowercase(name)? else {
                    return Ok(None);
                };
                let result = self.execute_view_body(&view, ctx)?;
                let columns = result.columns().to_vec();
                (
                    columns,
                    Self::materialize_result(result, ctx.deadline_of_call())?,
                )
            }
            BlockSource::Derived(run, ..) => self.statement_rows(run, ctx)?,
            BlockSource::AsOf(name, as_of) => self.as_of_rows(name, as_of, ctx)?,
            BlockSource::Values(values, programs) => {
                let programs = programs.as_ref().map_err(Clone::clone)?;
                let empty = Row::new();
                let exec = super::aggregation::slot_context(&empty, ctx);
                let mut vm = ExprVM::new();
                let mut rows = RowVec::with_capacity(programs.len());
                for (id, row) in (0i64..).zip(programs) {
                    let values = row.iter().map(|program| vm.execute(program, &exec));
                    rows.push((id, Row::from_values(values.collect::<Result<_>>()?)));
                }
                (Self::values_columns(values), rows)
            }
            BlockSource::Function(function, range) => {
                let (mut rows, columns) =
                    self.tvf_rows(function, None, range.as_deref(), None, ctx)?;
                let rows = result_rows(&mut *rows).collect::<Result<RowVec>>()?;
                (columns, rows)
            }
        };
        Ok(fits(&columns).then(|| CompactArc::new(rows.into_vec())))
    }

    /// `name` as this statement reads it: through `through`, the statement's
    /// own transaction, else the explicit transaction, else the statement's
    /// snapshot, each at the statement's view
    pub(crate) fn prepared_table(
        &self,
        name: &str,
        ctx: &ExecutionContext,
        through: Option<&dyn Transaction>,
    ) -> Result<Box<dyn Table>> {
        use crate::storage::traits::transaction::StatementTable;
        let table = match through {
            Some(tx) => tx.get_read_table_at(name, ctx.statement_view(), ctx.table_use()),
            None => {
                let active = self.active_transaction.lock();
                match active.as_ref() {
                    Some(tx) => tx.transaction.get_read_table_at(
                        name,
                        ctx.statement_view(),
                        ctx.table_use(),
                    ),
                    None => {
                        drop(active);
                        ctx.statement_snapshot()
                            .ok_or_else(|| {
                                Error::internal("a prepared statement reads without a snapshot")
                            })?
                            .statement_table_at(name, ctx.statement_view())
                    }
                }
            }
        };
        let table = table.map_err(|e| match e {
            Error::TableNotFound(_) => Error::TableOrViewNotFound(name.to_string()),
            other => other,
        })?;
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::select_table_opened();
        Ok(table)
    }

    /// The plan's prepared statement, prepared now over the source `schema`
    /// gives, with whether it is a stored table's, when the plan holds none
    /// for this schema, these `columns` and
    /// this parameter count; a view only its run names runs when it `runs`
    #[allow(clippy::too_many_arguments)]
    fn prepared_for<'s>(
        &self,
        compiled: Option<&RwLock<CompiledExecution>>,
        stmt: &SelectStatement,
        columns: &[String],
        schema: impl FnOnce() -> (std::borrow::Cow<'s, Schema>, bool),
        scope_name: &SmartString,
        ctx: &ExecutionContext,
        (fresh, runs): (bool, bool),
    ) -> Result<Arc<PreparedSelect>> {
        let epoch = self.engine.schema_epoch();
        let fits = |p: &PreparedSelect| {
            p.validity.holds(&*self.engine, epoch)
                && p.cte_scope.holds(ctx)
                && p.blocks.param_count == ctx.params().len()
                && (std::ptr::eq(p.columns.as_slice(), columns) || p.columns.as_slice() == columns)
        };
        if let Some(slot) = compiled.filter(|_| !fresh) {
            {
                let guard = slot.read();
                let held = match &*guard {
                    CompiledExecution::PreparedSelect(p) => Some(p),
                    _ => None,
                };
                if let Some(p) = held.filter(|p| fits(p)) {
                    return Ok(Arc::clone(p));
                }
            }
        }
        let (branch, keyed_branch) = prepared_branch(stmt);
        let stmt = &*branch;
        let (schema, stored) = schema();
        let prepared = Arc::new(PreparedSelect::prepare(
            self,
            ctx,
            stmt,
            (&schema, stored),
            scope_name,
            ctx.params().len(),
            (epoch, runs),
            keyed_branch,
        )?);
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::prepared_select_built();
        if let Some(slot) = compiled {
            {
                let mut guard = slot.write();
                // A key read's plan is the planner's to replace
                let open = match &*guard {
                    CompiledExecution::Unknown | CompiledExecution::NotOptimizable(_) => true,
                    CompiledExecution::PreparedSelect(p) => p.key_read().is_none(),
                    _ => false,
                };
                if open {
                    *guard = CompiledExecution::PreparedSelect(Arc::clone(&prepared));
                }
            }
        }
        Ok(prepared)
    }

    /// Whether the plan holds a statement prepared for the current schema,
    /// which puts the statement in the family without classifying it again
    pub(crate) fn holds_prepared_select(
        &self,
        compiled: Option<&RwLock<CompiledExecution>>,
        ctx: &ExecutionContext,
    ) -> bool {
        compiled.map(|slot| slot.read()).is_some_and(|guard| {
            let CompiledExecution::PreparedSelect(p) = &*guard else {
                return false;
            };
            p.validity.holds(&*self.engine, self.engine.schema_epoch())
                && p.cte_scope.holds(ctx)
                && p.blocks.param_count == ctx.params().len()
        })
    }

    /// Whether the plan holds a DML statement prepared for the current
    /// schema, which puts it in the family without walking it again
    pub(crate) fn holds_prepared_dml(
        &self,
        compiled: Option<&RwLock<CompiledExecution>>,
        ctx: &ExecutionContext,
    ) -> bool {
        compiled
            .map(|slot| slot.read())
            .is_some_and(|guard| match &*guard {
                CompiledExecution::PreparedDml(p) => {
                    p.validity.holds(&*self.engine, self.engine.schema_epoch())
                        && p.cte_scope.holds(ctx)
                        && p.blocks.param_count == ctx.params().len()
                }
                _ => false,
            })
    }

    /// Whether an UPDATE's or DELETE's WHERE and SET values run prepared:
    /// every form in them is the family's
    pub(crate) fn dml_family<'e>(
        &self,
        where_clause: Option<&'e Expression>,
        sets: impl IntoIterator<Item = &'e Expression>,
    ) -> std::result::Result<(), OutOfFamily> {
        let family = Family {
            executor: self,
            blocks: RefCell::new(SmallVec::new()),
        };
        for expr in where_clause.into_iter().chain(sets) {
            family.expression(expr, 1, Site::Subqueries, &mut false)?;
        }
        family.catalog()
    }

    /// The read a run of the family decides for an UPDATE or DELETE of
    /// `table`, scoped `scope_name`, under its own `with`, whose WHERE is
    /// `where_clause` and whose SET and RETURNING values are `others`, with
    /// the table's name: no choice when each run decides it over its sets;
    /// None outside the family. Neither a CTE nor a view runs for it
    pub(crate) fn prepared_dml_read<'e>(
        &self,
        ctx: &ExecutionContext,
        (table, scope_name, with): (&str, &str, Option<&WithClause>),
        where_clause: &'e Expression,
        others: impl IntoIterator<Item = &'e Expression>,
    ) -> Option<(String, Option<ScanChoice>)> {
        self.dml_family(Some(where_clause), others).ok()?;
        let store = self.engine.get_version_store(table).ok()?;
        let schema = store.schema();
        let with_ctes;
        let ctx = match with {
            Some(with) => {
                let named = self.named_ctes(with, None).ok()?;
                with_ctes = ctx.with_cte_data(Arc::clone(named.cte_data()?));
                &with_ctes
            }
            None => ctx,
        };
        let prepared = PreparedDml::prepare(
            self,
            ctx,
            &schema,
            &SmartString::from(scope_name),
            Some(where_clause),
            &[],
            &[] as &[Vec<Expression>],
            None,
            None,
            (ctx.params().len(), self.engine.schema_epoch(), false),
        )
        .ok()?;
        Some((schema.table_name.clone(), prepared.scan))
    }

    /// The prepared UPDATE, DELETE or INSERT `slot` holds when it fits this
    /// run: the schema and columns it was prepared for, its CTEs and its
    /// parameter count. Holding one is what makes the statement one of the
    /// prepared family
    pub(crate) fn held_prepared_dml(
        &self,
        slot: &RwLock<CompiledExecution>,
        schema: &Schema,
        conflict: Option<&ConflictSites<'_>>,
        returning: Option<&ReturningSites<'_>>,
        ctx: &ExecutionContext,
    ) -> Option<Arc<PreparedDml>> {
        let same = |held: &CompactArc<Vec<String>>, now: &Schema| {
            let now = now.column_names_arc();
            CompactArc::ptr_eq(held, &now) || *held == now
        };
        let fits = |p: &PreparedDml| {
            p.validity.holds(&*self.engine, self.engine.schema_epoch())
                && p.cte_scope.holds(ctx)
                && p.blocks.param_count == ctx.params().len()
                && same(&p.columns, schema)
                && match (&p.conflict, conflict) {
                    (Some(held), Some(now)) => same(&held.columns, now.schema),
                    (None, None) => true,
                    _ => false,
                }
                && match (&p.returning, returning) {
                    (Some(held), Some(now)) => same(&held.columns, now.schema),
                    (None, None) => true,
                    _ => false,
                }
        };
        let guard = slot.read();
        match &*guard {
            CompiledExecution::PreparedDml(p) if fits(p) => Some(Arc::clone(p)),
            CompiledExecution::Insert(insert) => {
                insert.prepared.as_ref().filter(|p| fits(p)).cloned()
            }
            _ => None,
        }
    }

    /// The plan's prepared UPDATE, DELETE or INSERT over a target of
    /// `schema`, named `scope_name`, with its blocks' tables open, through
    /// the statement's own transaction `through` when given; prepared now
    /// when the plan holds none for this schema, these columns and this
    /// parameter count; a compiled INSERT keeps it beside its own parts.
    /// `held` is what [`Self::held_prepared_dml`] found for this run already
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_prepared_dml(
        &self,
        compiled: Option<&RwLock<CompiledExecution>>,
        mut held: Option<Arc<PreparedDml>>,
        schema: &Schema,
        scope_name: &SmartString,
        where_clause: Option<&Expression>,
        sets: &[(usize, &Expression)],
        values: &[impl AsRef<[Expression]>],
        conflict: Option<&ConflictSites<'_>>,
        returning: Option<&ReturningSites<'_>>,
        through: Option<&dyn Transaction>,
        ctx: &ExecutionContext,
    ) -> Result<(Arc<PreparedDml>, DmlTables)> {
        let epoch = self.engine.schema_epoch();
        // The blocks open before the statement's first write and read the
        // transaction's rows as they stood then; a read inside a block keeps its cut
        let cut = match ctx.table_use() {
            TableUse::ReadAsFound(cut) => cut,
            _ => crate::storage::mvcc::last_write_order(),
        };
        // A column change between taking the plan and opening a block's
        // table prepares again, against the table as it now is
        let mut fresh = false;
        loop {
            let held = match fresh {
                true => None,
                false => held.take().or_else(|| {
                    compiled.and_then(|slot| {
                        self.held_prepared_dml(slot, schema, conflict, returning, ctx)
                    })
                }),
            };
            let prepared = match held {
                Some(prepared) => prepared,
                None => {
                    let prepared = Arc::new(PreparedDml::prepare(
                        self,
                        ctx,
                        schema,
                        scope_name,
                        where_clause,
                        sets,
                        values,
                        conflict,
                        returning,
                        (ctx.params().len(), epoch, true),
                    )?);
                    #[cfg(feature = "test-failpoints")]
                    crate::test_failpoints::prepared_dml_was_built();
                    if let Some(mut guard) = compiled.map(|slot| slot.write()) {
                        match &mut *guard {
                            CompiledExecution::Insert(insert) => {
                                insert.prepared = Some(Arc::clone(&prepared));
                            }
                            CompiledExecution::Unknown
                            | CompiledExecution::NotOptimizable(_)
                            | CompiledExecution::PreparedDml(_) => {
                                *guard = CompiledExecution::PreparedDml(Arc::clone(&prepared));
                            }
                            _ => {}
                        }
                    }
                    prepared
                }
            };
            // Without a block the statement reads no table beside its target
            if prepared.blocks.subqueries.is_empty() {
                let tables = DmlTables {
                    tables: BlockTables::new(),
                    inner_ctx: None,
                };
                return Ok((prepared, tables));
            }
            let inner_ctx = ctx
                .with_incremented_query_depth()
                .with_table_use(TableUse::ReadAsFound(cut));
            if let Some(tables) =
                PreparedRunner::open_tables(self, &prepared.blocks, &inner_ctx, through)?
            {
                let inner_ctx = Some(inner_ctx);
                return Ok((prepared, DmlTables { tables, inner_ctx }));
            }
            if fresh {
                return Err(Error::internal(
                    "a table's columns changed while the statement prepared",
                ));
            }
            fresh = true;
        }
    }

    /// What `stmt` reads its rows from, and the name its scope bears: None
    /// for a base table, left closed; else a CTE's rows, a VALUES list, a
    /// view's or a derived table's rows as its query streams them, a derived
    /// table under its own plan in `plan`, a table function's rows read once,
    /// or without FROM the one row without columns.
    /// A table function generates at most `first` rows when the caller
    /// needs no more; a derived table reads its answer ahead for the
    /// semantic cache only when the caller reads `whole` the rows
    fn read_source<'s>(
        &self,
        stmt: &'s SelectStatement,
        plan: Option<&NestedPlan>,
        ctx: &'s ExecutionContext,
        inner_ctx: &ExecutionContext,
        (first, whole): (Option<usize>, bool),
    ) -> Result<OpenedSource<'s>> {
        let named = |alias: &'s Option<Identifier>| alias.as_ref().map(|alias| &alias.value_lower);
        let mut pruned = None;
        let (source, scope_name) = match stmt.table_expr.as_deref() {
            Some(Expression::TableSource(ts)) => {
                let name = &ts.name.value_lower;
                let source = match (self.named(ctx, name)?, &ts.as_of) {
                    (Named::Cte(_) | Named::View(_), Some(_)) => {
                        return Err(Self::as_of_not_a_table(name))
                    }
                    (Named::Cte(cte), None) => Some(StatementSource::Cte(cte)),
                    (Named::View(view), None) => {
                        let result = self.execute_view_body(&view, inner_ctx)?;
                        Some(StatementSource::Stream(result.columns().to_vec(), result))
                    }
                    (Named::Table, Some(as_of)) => {
                        let (columns, rows) = self.as_of_rows(name, as_of, ctx)?;
                        Some(StatementSource::Rows(columns, rows))
                    }
                    (Named::Table, None) => None,
                };
                let scope = ts.alias.as_ref().map_or(name, |alias| &alias.value_lower);
                (source, Some(scope))
            }
            Some(Expression::SubquerySource(ss)) => {
                let plan = plan.and_then(|plan| plan.from(stmt));
                let registry = global_registry();
                if whole && PreparedSelect::constant_where(stmt, registry) {
                    pruned = stmt
                        .where_clause
                        .as_deref()
                        .map(|w| true_for_no_row(w, ctx, registry));
                }
                let result =
                    self.execute_derived(ss, inner_ctx, plan, whole && pruned != Some(true))?;
                let columns = result.columns().to_vec();
                (
                    Some(StatementSource::Stream(columns, result)),
                    named(&ss.alias),
                )
            }
            Some(Expression::ValuesSource(values)) => (
                Some(StatementSource::Values(
                    Self::values_columns(values),
                    values,
                )),
                named(&values.alias),
            ),
            Some(Expression::FunctionTableSource(function)) => {
                let scope = function
                    .alias
                    .as_ref()
                    .map_or(&function.function.value_lower, |alias| &alias.value_lower);
                if source_values(stmt.table_expr.as_deref()).is_some() {
                    let columns = Self::tvf_columns(function)?;
                    (
                        Some(StatementSource::Function(columns, function)),
                        Some(scope),
                    )
                } else {
                    let (rows, columns) =
                        self.tvf_rows(function, None, stmt.where_clause.as_deref(), first, ctx)?;
                    (Some(StatementSource::Stream(columns, rows)), Some(scope))
                }
            }
            None => {
                let mut row = RowVec::with_capacity(1);
                row.push((0, Row::new()));
                (Some(StatementSource::Rows(Vec::new(), row)), None)
            }
            _ => return Err(Error::internal("a prepared statement without one table")),
        };
        Ok(OpenedSource {
            source,
            scope_name,
            pruned,
        })
    }

    /// The output rows a DISTINCT keeps of `scan`, each projected as it
    /// passes `bound` and held only when its values are new, `wanted` of
    /// them at most: the scan's rows are read in place, as the general
    /// path's stream reads them
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn distinct_scan(
        &self,
        mut scan: Box<dyn Scanner>,
        bound: Option<SharedProgram>,
        runner: &PreparedRunner<'_>,
        projection: &PreparedProjection,
        mut distinct: DistinctRows,
        wanted: Option<usize>,
        ctx: &ExecutionContext,
    ) -> Result<RowVec> {
        super::result::DistinctPath::Scan.taken();
        let (mut vm, mut filter_vm) = (ExprVM::new(), ExprVM::new());
        let (mut values, mut kept) = (Vec::new(), RowVec::new());
        let mut outputs = projection.unbound();
        while scan.next() {
            ctx.charge(DeadlineSite::Scan, 1)?;
            let row = scan.row();
            if let Some(bound) = &bound
                && !runner.matches(&mut filter_vm, bound, row)?
            {
                continue;
            }
            // A row that is its own output is copied only when new
            let out = if projection.whole_row {
                if !distinct.is_new(row) {
                    continue;
                }
                row.clone()
            } else {
                let out = projection.project_into::<false>(
                    &mut vm,
                    row,
                    runner,
                    &[],
                    &mut outputs,
                    values,
                    0,
                )?;
                if !distinct.is_new(&out) {
                    values = out.into_values();
                    values.clear();
                    continue;
                }
                values = Vec::new();
                out
            };
            kept.push((kept.len() as i64, out));
            if wanted.is_some_and(|wanted| kept.len() >= wanted) {
                break;
            }
        }
        if let Some(err) = scan.err() {
            return Err(err.clone());
        }
        ctx.check_deadline()?;
        Ok(kept)
    }

    /// The rows of the grouped statement `held` over its `table`, the run
    /// `run` answering its blocks: its groups, as many as `bound` when it is
    /// a set operation's branch, and their windows as a prepared statement's,
    /// or its windows over the rows the WHERE passes
    pub(crate) fn grouped_table(
        &self,
        (held, bound): (&PreparedGrouped, BranchBound),
        run: &PreparedRunner<'_>,
        table: &dyn Table,
        ctx: &ExecutionContext,
    ) -> Result<WindowOutput> {
        let prepared = held
            .rows_read()
            .ok_or_else(|| Error::internal("a grouped statement without its table's read"))?;
        let stmt = &*bounded_branch(&held.stmt, bound);
        if !held.windows_alone() {
            return self.prepared_aggregate(stmt, ctx, (run, prepared), table);
        }
        let names = read_names(table.schema(), prepared.where_.widen);
        let plan = held.window.as_ref().filter(|_| bound.is_none());
        match self.window_table_rows(stmt, ctx, (run, prepared), table, (&names, plan))? {
            WindowRows::Answer(result) => Ok((result, None)),
            WindowRows::Rows(rows, sorted, grouped) => {
                let order = (sorted, grouped);
                self.grouped_windows((held, bound), run, (&rows, &names), order, ctx)
            }
        }
    }

    /// The windows the grouped statement `held` computes over `rows` of
    /// `columns` without grouping them, read in the order `order` says, the
    /// run `run` answering its blocks: by the plan it holds, else one made now
    /// over the branch `bound` gives a set operation's first branch
    fn grouped_windows(
        &self,
        (held, bound): (&PreparedGrouped, BranchBound),
        run: &PreparedRunner<'_>,
        rows: (&[(i64, Row)], &[String]),
        order: (Option<WindowPreSortedState>, Option<WindowPreGroupedState>),
        ctx: &ExecutionContext,
    ) -> Result<WindowOutput> {
        match (&held.window, bound) {
            (Some(plan), None) => self.window_by_plan(plan, ctx, rows, order, Some(run)),
            _ => {
                let stmt = &*bounded_branch(&held.stmt, bound);
                let run = (Some(run as &dyn SubqueryExecutor), Some(&held.windows));
                self.window_over(stmt, ctx, rows, order, run)
            }
        }
    }

    /// The rows of the grouped statement `held` over the rows of the source
    /// `grouped` read, the run `run` answering its blocks: its groups, as
    /// many as `bound` when it is a set operation's branch, and their windows
    /// as a prepared statement's, or its windows over every row the WHERE
    /// passes; with the source's columns. None over a table
    pub(crate) fn grouped_over_source(
        &self,
        (held, bound): (&PreparedGrouped, BranchBound),
        run: &PreparedRunner<'_>,
        grouped: GroupedRun<'_>,
        ctx: &ExecutionContext,
    ) -> Result<Option<(WindowOutput, CompactArc<Vec<String>>)>> {
        let Some((source, _)) = grouped.source else {
            return Ok(None);
        };
        let mut prepared = held
            .rows_read()
            .ok_or_else(|| Error::internal("a grouped statement without its source's read"))?;
        prepared.pruned = grouped.pruned;
        if source.columns().is_none() {
            return Err(Error::internal(
                "a grouped statement read its table as rows",
            ));
        }
        let stmt = &*bounded_branch(&held.stmt, bound);
        // A table function reads its rows once the blocks answer its arguments
        let source = match (source, held.source_values.as_deref()) {
            (StatementSource::Function(names, function), Some([arguments])) => {
                let where_clause = stmt.where_clause.as_deref();
                let rows = run.function_rows(function, arguments, where_clause, None, ctx)?;
                StatementSource::Stream(names, rows)
            }
            (StatementSource::Function(..), _) => {
                return Err(Error::internal(
                    "a table function read before its blocks answered its arguments",
                ))
            }
            (source, _) => source,
        };
        if held.windows_alone() {
            let (names, rows) = self.window_source_rows(stmt, ctx, (run, prepared), source)?;
            let held_run = (held, bound);
            let output = self.grouped_windows(held_run, run, (&rows, &names), (None, None), ctx)?;
            return Ok(Some((output, names)));
        }
        let columns = CompactArc::new(source.columns().unwrap_or_default().to_vec());
        let output = self.source_aggregate(stmt, ctx, (run, prepared), source, &columns)?;
        Ok(Some((output, columns)))
    }

    /// The rows of the grouped statement `held` over a join's rows of
    /// `columns`, which its WHERE has passed, held or read as they come in
    /// `input`, the run `run` answering its blocks: its groups, as many as
    /// `bound` when it is a set operation's branch, and their windows, or its
    /// windows over the rows, which holds them
    pub(super) fn grouped_rows(
        &self,
        (held, bound): (&PreparedGrouped, BranchBound),
        run: &PreparedRunner<'_>,
        input: FeedInput<'_, impl RowSource>,
        columns: &[String],
        ctx: &ExecutionContext,
    ) -> Result<WindowOutput> {
        if held.windows_alone() {
            let order = (None, None);
            return match input {
                FeedInput::Rows(rows) => {
                    self.grouped_windows((held, bound), run, (rows, columns), order, ctx)
                }
                FeedInput::Each(source, _) => {
                    let rows = source.held()?;
                    self.grouped_windows((held, bound), run, (&rows, columns), order, ctx)
                }
            };
        }
        let stmt = &*bounded_branch(&held.stmt, bound);
        let aggregations = &*self.prepared_calls(held.calls.as_ref(), (ctx, run))?;
        let windows = held.classification.has_window_functions;
        let calls = (
            aggregations,
            Some(run as &dyn SubqueryExecutor),
            Some(&held.feed),
            held.calls.as_ref(),
        );
        let windows = (windows, Some(&held.windows));
        self.grouped_answer(windows, stmt, calls, ctx, input, columns)
    }

    /// The columns of `source` and every row of it the read passes, held for
    /// the window step: without a WHERE, the rows a source holds or streams
    /// as they are
    fn window_source_rows(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        (runner, prepared): (&PreparedRunner<'_>, RowsRead<'_>),
        source: StatementSource<'_>,
    ) -> Result<(CompactArc<Vec<String>>, RowVec)> {
        match source {
            StatementSource::Rows(columns, rows) if prepared.where_.conjuncts == 0 => {
                Ok((CompactArc::new(columns), rows))
            }
            StatementSource::Stream(columns, mut result) if prepared.where_.conjuncts == 0 => {
                let rows = result_rows(&mut *result).collect::<Result<RowVec>>()?;
                Ok((CompactArc::new(columns), rows))
            }
            source => {
                let names = CompactArc::new(source.columns().unwrap_or_default().to_vec());
                let mut rows = RowVec::new();
                if !prepared.keeps_no_row(stmt, ctx, global_registry()) {
                    let keep = |id: i64, _: u64, row: Row| {
                        rows.push((id, row));
                        true
                    };
                    let take = (None, Take::Collected);
                    match self.source_read((runner, prepared), stmt, source, ctx, take, keep)? {
                        SourceRead::Passing(Passing::Pruned | Passing::Read) => {}
                        SourceRead::Passing(Passing::Answers(answers)) => rows = answers,
                        SourceRead::Passing(Passing::Scan(scan)) => {
                            rows = runner.drain(scan, None)?
                        }
                        SourceRead::Passing(Passing::Filtered(scan, bound)) => {
                            rows = runner.drain(scan, Some(bound))?
                        }
                        SourceRead::Stream(result, bound) => {
                            rows = runner.drain(Box::new(SourceScanner::new(result)), bound)?
                        }
                    }
                }
                Ok((names, rows))
            }
        }
    }

    /// The rows of `stmt`, which aggregates the rows of `table`: its one row
    /// or its groups from where the plan's rule says, else from every row
    /// the WHERE passes fed to the calls; its windows over them
    fn prepared_aggregate(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        (runner, prepared): (&PreparedRunner<'_>, RowsRead<'_>),
        table: &dyn Table,
    ) -> Result<WindowOutput> {
        let aggregations = &*self.prepared_calls(prepared.calls, (ctx, runner))?;
        let windows = (prepared.windowed, prepared.windows);
        let blocks = prepared.blocks.then_some(runner as &dyn SubqueryExecutor);
        let widen = prepared.where_.widen;
        // A WHERE value that failed in this run is the rows' to raise, as
        // the scan does, which no table read pushes down
        let table_reads = !widen && runner.slot_failures().is_empty();
        if QueryClassification::groups(stmt) || windows.0 {
            let columns = read_names(table.schema(), widen);
            if let Some(read) = prepared
                .read
                .and_then(Read::grouped)
                .filter(|_| table_reads)
            {
                let run = (ctx, blocks, prepared.calls, &prepared.where_.held);
                if let Some(result) =
                    self.grouped_aggregate(table, stmt, aggregations, read, run, &columns)?
                {
                    return Ok((result, None));
                }
            }
            let calls = (aggregations, blocks, prepared.feed, prepared.calls);
            return self.table_input(stmt, ctx, (runner, prepared), table, |input| {
                self.grouped_answer(windows, stmt, calls, ctx, input, &columns)
            });
        }
        let source = prepared
            .read
            .and_then(Read::aggregated)
            .filter(|_| table_reads);
        let source = source.unwrap_or(GlobalSource::Scan);
        let pushed = match source {
            GlobalSource::StorageFiltered => {
                Self::pushed_where(stmt, table.schema(), ctx, Some(&prepared.where_.held))
            }
            _ => None,
        };
        let scan = || {
            let columns = read_names(table.schema(), widen);
            let places = prepared.calls.map(|calls| calls.places(&columns));
            let read = (&columns[..], places.as_deref().map(|places| &places.map));
            self.table_input(stmt, ctx, (runner, prepared), table, |input| {
                self.global_row(aggregations, read, ctx, (blocks, prepared.feed), input)
                    .map(Some)
            })
        };
        let source = (source, pushed.as_deref());
        let calls = (aggregations, source);
        let held = (blocks, prepared.calls);
        let result = self.global_answer(table, stmt, calls, ctx, held, scan)?;
        let result = result
            .ok_or_else(|| Error::internal("an aggregate whose rows were read without a row"))?;
        Ok((result, None))
    }

    /// The rows of `table`, of `names`, the window functions of `stmt`
    /// compute over: through the plan's index read, every row without a
    /// WHERE, else every row the WHERE passes; or the index read's answer
    fn window_table_rows(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        (runner, prepared): (&PreparedRunner<'_>, RowsRead<'_>),
        table: &dyn Table,
        (names, plan): (&[String], Option<&super::window::WindowPlan<'_>>),
    ) -> Result<WindowRows> {
        let keeps_none = prepared.keeps_no_row(stmt, ctx, global_registry());
        let widen = prepared.where_.widen;
        let indexed = match prepared.read.and_then(Read::window) {
            Some(read) if !keeps_none && !widen => {
                let read_columns = (names, prepared.where_.needed.as_deref());
                self.read_window_rows(
                    read,
                    (stmt, plan, prepared.windows),
                    ctx,
                    table,
                    read_columns,
                )?
            }
            _ => None,
        };
        if let Some(rows) = indexed {
            return Ok(rows);
        }
        // Without a WHERE the table hands over every row at once, unless
        // its scan leaves the columns the statement does not read out
        let narrowed = prepared.where_.needed.is_some() && table.narrows_scans();
        if prepared.where_.conjuncts == 0 && !widen && !narrowed {
            let rows = table.collect_access_rows(ScanAccess::Seq, None, ctx.deadline_of_call())?;
            return Ok(WindowRows::Rows(rows, None, None));
        }
        let mut rows = RowVec::new();
        if !keeps_none {
            let keep = |id: i64, _: u64, row: Row| {
                rows.push((id, row));
                true
            };
            let read = (prepared.where_, prepared.scan());
            let take = (Take::Collected, false);
            match runner.passing_rows(read, None, table, ctx, None, take, keep)? {
                Passing::Pruned | Passing::Read => {}
                Passing::Answers(answers) => rows = answers,
                Passing::Scan(scan) => rows = runner.drain(scan, None)?,
                Passing::Filtered(scan, bound) => rows = runner.drain(scan, Some(bound))?,
            }
        }
        Ok(WindowRows::Rows(rows, None, None))
    }

    /// `stmt`'s groups of `aggregations` from the rows of `input`, of
    /// `columns`: ended as every aggregate path ends them, or the window
    /// functions over them when `windows`, their programs those `held`
    /// keeps; its `blocks` answer its subqueries
    fn grouped_answer(
        &self,
        (windows, held): (bool, Option<&HeldWindow>),
        stmt: &SelectStatement,
        (aggregations, blocks, feed, prepared): HeldCalls<'_>,
        ctx: &ExecutionContext,
        input: FeedInput<'_, impl RowSource>,
        columns: &[String],
    ) -> Result<WindowOutput> {
        let path = AggregatePath::HashGroups;
        let run = (blocks, feed);
        if windows {
            let run = (blocks, feed, held);
            return self.windows_over_groups(path, stmt, aggregations, ctx, input, columns, run);
        }
        let stmts = (stmt, stmt);
        let places = prepared.map(|calls| calls.places(columns));
        let names = HeldNames {
            calls: prepared,
            map: places.as_deref().map(|places| &places.map),
        };
        let calls = (aggregations, names);
        let result = self.aggregate_input(path, stmts, calls, ctx, input, columns, run)?;
        Ok((result, None))
    }

    /// The rows of `stmt`, which aggregates the rows `source` gives, not a
    /// table's, of `columns`: every row the WHERE passes fed to the calls, a
    /// view's or a derived table's as its stream hands them over; its
    /// windows over them
    fn source_aggregate(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        (runner, prepared): (&PreparedRunner<'_>, RowsRead<'_>),
        source: StatementSource<'_>,
        columns: &[String],
    ) -> Result<WindowOutput> {
        let aggregations = &*self.prepared_calls(prepared.calls, (ctx, runner))?;
        let windows = (prepared.windowed, prepared.windows);
        let calls = (
            aggregations,
            prepared.blocks.then_some(runner as &dyn SubqueryExecutor),
            prepared.feed,
            prepared.calls,
        );
        // Without a WHERE the rows a source holds are fed as they are, and a
        // stream's as it hands them over, however many: held to split them
        // over the thread pool, every row would be held
        let unfiltered = stmt.where_clause.is_none();
        let aggregate = |input| self.grouped_answer(windows, stmt, calls, ctx, input, columns);
        let source = match source {
            StatementSource::Rows(_, rows) if unfiltered => {
                return aggregate(FeedInput::<StreamedRows<'_>>::Rows(&rows))
            }
            StatementSource::Cte((_, rows)) if unfiltered => {
                return aggregate(FeedInput::<StreamedRows<'_>>::Rows(rows))
            }
            StatementSource::Stream(_, result) if unfiltered => {
                let rows = StreamedRows { result, ctx };
                return aggregate(FeedInput::Each(rows, 0));
            }
            source => source,
        };
        let (hold, hint) = match &source {
            StatementSource::Stream(..) => (false, 0),
            StatementSource::Rows(_, rows) => (true, rows.len()),
            StatementSource::Values(_, values) => (true, values.rows.len()),
            StatementSource::Cte((_, rows)) => (true, rows.len()),
            StatementSource::Table(_) | StatementSource::Function(..) => (true, 0),
        };
        let run = (runner, prepared);
        let read = |take, keep: &mut dyn FnMut(i64, u64, Row) -> bool| {
            Ok(
                match self.source_read(run, stmt, source, ctx, (None, take), keep)? {
                    SourceRead::Passing(passing) => passing,
                    SourceRead::Stream(result, None) => {
                        Passing::Scan(Box::new(SourceScanner::new(result)))
                    }
                    SourceRead::Stream(result, Some(bound)) => {
                        Passing::Filtered(Box::new(SourceScanner::new(result)), bound)
                    }
                },
            )
        };
        self.passed_input(stmt, ctx, run, (hold, hint), read, |input| {
            self.grouped_answer(windows, stmt, calls, ctx, input, columns)
        })
    }

    /// The `held` calls of a statement, as they are when no later argument
    /// is read, else with each read for this run of `ctx`
    fn prepared_calls<'p>(
        &self,
        held: Option<&'p PreparedCalls>,
        (ctx, run): (&ExecutionContext, &PreparedRunner<'_>),
    ) -> Result<std::borrow::Cow<'p, [SqlAggregateFunction]>> {
        let held = held.ok_or_else(|| Error::internal("an aggregate without its calls"))?;
        if held.calls.iter().all(|call| call.extra_exprs.is_none()) {
            return Ok(std::borrow::Cow::Borrowed(&held.calls));
        }
        let mut calls = held.calls.clone();
        for (call, arguments) in calls.iter_mut().zip(held.arguments.iter()) {
            if let Some(extra) = call.extra_exprs.take() {
                let blocks = Some(run as &dyn SubqueryExecutor);
                let read = aggregate_extra_args(&extra, Some(ctx), blocks, Some(arguments))?;
                (call.extra_args, call.extra_error) = read;
            }
        }
        Ok(std::borrow::Cow::Owned(calls))
    }

    /// [`Self::passed_input`] over the rows of `table`, which it holds when
    /// it shares them
    fn table_input<T>(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        (runner, prepared): (&PreparedRunner<'_>, RowsRead<'_>),
        table: &dyn Table,
        feed: impl FnOnce(FeedInput<'_, PassedRows<'_, '_>>) -> Result<T>,
    ) -> Result<T> {
        // Rows the table shares cost nothing to hold and are read at once;
        // rows decoded from volumes stream, unless the feed splits them over
        // the thread pool. A DISTINCT's groups take its rows one at a time,
        // holding only the distinct ones, as DISTINCT does
        let hold = !table.narrows_scans() && !prepared.distinct_grouped;
        let hint = match prepared.distinct_grouped {
            true => 0,
            false => table.row_count_hint(),
        };
        let read = |take, keep: &mut dyn FnMut(i64, u64, Row) -> bool| {
            let read = (prepared.where_, prepared.scan());
            runner.passing_rows(read, None, table, ctx, None, (take, false), keep)
        };
        let run = (runner, prepared);
        self.passed_input(stmt, ctx, run, (hold, hint), read, feed)
    }

    /// `feed` over the rows `read` gives, as `take` asks and handing each it
    /// keeps to its `keep`, the rows of `prepared`'s WHERE for `stmt`: held
    /// at once when `hold`, else handed over as the read decodes them, about
    /// `hint` of them
    fn passed_input<T>(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        (runner, prepared): (&PreparedRunner<'_>, RowsRead<'_>),
        (hold, hint): (bool, usize),
        read: impl FnOnce(Take, &mut dyn FnMut(i64, u64, Row) -> bool) -> Result<Passing>,
        feed: impl FnOnce(FeedInput<'_, PassedRows<'_, '_>>) -> Result<T>,
    ) -> Result<T> {
        let take = if hold { Take::Collected } else { Take::Stream };
        // Made on the first row: the scan's own answers need none
        let mut kept: Option<RowVec> = None;
        let passing = match prepared.keeps_no_row(stmt, ctx, global_registry()) {
            true => Passing::Pruned,
            false => {
                let mut keep = |id: i64, _: u64, row: Row| {
                    kept.get_or_insert_with(RowVec::new).push((id, row));
                    true
                };
                read(take, &mut keep)?
            }
        };
        let held: RowVec;
        let input = match passing {
            Passing::Pruned => FeedInput::Rows(&[]),
            Passing::Read => FeedInput::Rows(kept.as_deref().map_or(&[], Vec::as_slice)),
            Passing::Answers(rows) => {
                held = rows;
                FeedInput::Rows(&held)
            }
            Passing::Scan(scan) if hold => {
                held = PassedRows::new(scan, None, runner, ctx).held()?;
                FeedInput::Rows(&held)
            }
            Passing::Filtered(scan, bound) if hold => {
                held = runner.drain(scan, Some(bound))?;
                FeedInput::Rows(&held)
            }
            Passing::Scan(scan) => FeedInput::Each(PassedRows::new(scan, None, runner, ctx), hint),
            Passing::Filtered(scan, bound) => {
                FeedInput::Each(PassedRows::new(scan, Some(bound), runner, ctx), hint)
            }
        };
        feed(input)
    }

    /// The rows of `source` that `prepared`'s WHERE passes for `stmt`, read
    /// as `take` asks, up to `target`, each kept handed to `keep`; a view's
    /// or a derived table's stream when `take` streams and the WHERE binds
    /// to the run
    #[allow(clippy::too_many_arguments)]
    fn source_read(
        &self,
        (runner, prepared): (&PreparedRunner<'_>, RowsRead<'_>),
        stmt: &SelectStatement,
        source: StatementSource<'_>,
        ctx: &ExecutionContext,
        (target, take): (Option<usize>, Take),
        mut keep: impl FnMut(i64, u64, Row) -> bool,
    ) -> Result<SourceRead> {
        let passing = match source {
            StatementSource::Table(table) => runner.passing_rows(
                (prepared.where_, prepared.scan()),
                None,
                &*table,
                ctx,
                target,
                (take, runner.first_rows),
                &mut keep,
            ),
            StatementSource::Rows(_, rows) => runner.rows_passing(
                prepared.where_,
                rows.into_iter().map(Ok),
                ctx,
                target,
                &mut keep,
            ),
            StatementSource::Stream(_, mut result) => {
                let filtered = stmt.where_clause.is_some();
                match runner.source_scan(prepared.where_, filtered, take) {
                    Some(bound) if take == Take::Stream => {
                        return Ok(SourceRead::Stream(result, bound))
                    }
                    Some(None) => Ok(Passing::Scan(Box::new(SourceScanner::new(result)))),
                    Some(Some(bound)) => Ok(Passing::Filtered(
                        Box::new(SourceScanner::new(result)),
                        bound,
                    )),
                    None => runner.rows_passing(
                        prepared.where_,
                        result_rows(&mut *result),
                        ctx,
                        target,
                        &mut keep,
                    ),
                }
            }
            StatementSource::Values(..) => {
                let programs = prepared
                    .source_values
                    .ok_or_else(|| Error::internal("a VALUES source read without its programs"))?;
                runner.rows_passing(
                    prepared.where_,
                    (0i64..)
                        .zip(programs)
                        .map(|(id, row)| runner.source_row(row).map(|row| (id, row))),
                    ctx,
                    target,
                    &mut keep,
                )
            }
            StatementSource::Cte((_, rows)) => runner.rows_passing(
                prepared.where_,
                rows.iter().map(|(id, row)| Ok((*id, row))),
                ctx,
                target,
                &mut keep,
            ),
            StatementSource::Function(..) => Err(Error::internal(
                "a table function read before its blocks answered its arguments",
            )),
        };
        passing.map(SourceRead::Passing)
    }

    /// Run an in-family statement: scan its table narrowed by the
    /// conjuncts without a subquery, keep the rows the WHERE program
    /// passes, and project them. With no ORDER BY the scan stops once
    /// `limit` rows past `offset` passed, and both are applied here
    pub(crate) fn execute_prepared_select(
        &self,
        (stmt, classification): (&SelectStatement, &QueryClassification),
        ctx: &ExecutionContext,
        plan: Option<&NestedPlan>,
        limit: Option<usize>,
        (offset, read_whole, first_rows): (usize, bool, bool),
    ) -> Result<PreparedOutput> {
        let inner_ctx = ctx.with_incremented_query_depth();
        // Without a WHERE or an ORDER BY the first rows are the answer,
        // unless the statement aggregates them or computes windows over them,
        // which reads every row of its source as it runs
        let whole = classification.has_aggregation
            || classification.has_window_functions
            || stmt
                .distinct_on
                .iter()
                .any(QueryClassification::expression_has_window_function);
        let first = limit
            .filter(|_| stmt.where_clause.is_none() && stmt.order_by.is_empty())
            .filter(|_| !whole)
            .map(|limit| limit.saturating_add(offset));
        let read = (first, whole);
        let OpenedSource {
            source,
            scope_name,
            pruned,
        } = self.read_source(stmt, plan, ctx, &inner_ctx, read)?;
        let compiled = plan.map(NestedPlan::slot);
        let source = match (source, stmt.table_expr.as_deref()) {
            (Some(source), _) => source,
            (None, Some(Expression::TableSource(ts))) => {
                StatementSource::Table(self.prepared_table(&ts.name.value_lower, ctx, None)?)
            }
            (None, _) => return Err(Error::internal("a prepared statement without one table")),
        };
        let unnamed = SmartString::new("");
        let scope_name = scope_name.unwrap_or(&unnamed);
        let table_columns;
        let columns: &[String] = match &source {
            StatementSource::Table(table) => {
                table_columns = table.schema().column_names_arc();
                &table_columns
            }
            StatementSource::Rows(columns, _)
            | StatementSource::Stream(columns, _)
            | StatementSource::Values(columns, _)
            | StatementSource::Function(columns, _) => columns,
            StatementSource::Cte((columns, _)) => columns,
        };
        let schema = || match &source {
            StatementSource::Table(table) => (std::borrow::Cow::Borrowed(table.schema()), true),
            StatementSource::Rows(..)
            | StatementSource::Stream(..)
            | StatementSource::Values(..)
            | StatementSource::Function(..)
            | StatementSource::Cte(_) => (
                std::borrow::Cow::Owned(untyped_schema(scope_name, columns)),
                false,
            ),
        };
        // A column change between taking the plan and opening a subquery's
        // table prepares again, against the table as it now is
        let mut fresh = false;
        let (prepared, tables) = loop {
            let prepared = self.prepared_for(
                compiled,
                stmt,
                columns,
                schema,
                scope_name,
                ctx,
                (fresh, true),
            )?;
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::prepared_plan_taken();
            if let Some(tables) =
                PreparedRunner::open_tables(self, &prepared.blocks, &inner_ctx, None)?
            {
                break (prepared, tables);
            }
            if fresh {
                return Err(Error::internal(
                    "a table's columns changed while the statement prepared",
                ));
            }
            fresh = true;
        };

        let statement_limit = limit
            .filter(|_| stmt.order_by.is_empty())
            .map(|limit| i64::try_from(limit).unwrap_or(i64::MAX));
        // A subquery's probe is chosen by the statement's row count
        let source = match source {
            StatementSource::Stream(columns, mut result)
                if !prepared.blocks.subqueries.is_empty() =>
            {
                let rows = result_rows(&mut *result).collect::<Result<_>>()?;
                StatementSource::Rows(columns, rows)
            }
            source => source,
        };
        let statement_rows = match &source {
            StatementSource::Table(table) => table.row_count_hint(),
            StatementSource::Rows(_, rows) => rows.len(),
            StatementSource::Stream(_, result) => result.estimated_count().unwrap_or(0),
            StatementSource::Values(_, values) => values.rows.len(),
            StatementSource::Cte((_, rows)) => rows.len(),
            StatementSource::Function(..) => 0,
        };
        let mut runner = PreparedRunner::new(
            self,
            &prepared.blocks,
            &prepared.holes,
            ctx,
            std::borrow::Cow::Owned(inner_ctx),
            tables,
            Some(statement_rows),
            statement_limit,
        );
        runner.first_rows = first_rows;
        if !prepared.blocks.run_slots.is_empty() {
            runner.fill_run_slots()?;
        }
        runner.read_ahead(&prepared.ahead, &prepared.holes)?;
        // A table function reads its rows once the blocks answer its arguments
        let source = match (source, prepared.source_values.as_deref()) {
            (StatementSource::Function(columns, function), Some([arguments])) => {
                let where_clause = stmt.where_clause.as_deref();
                let rows = runner.function_rows(function, arguments, where_clause, first, ctx)?;
                StatementSource::Stream(columns, rows)
            }
            (source, _) => source,
        };
        // The window step computes the SELECT list over every row the read
        // passes, unless the statement aggregates them; the finishing steps
        // follow it
        let mut rows_read = prepared.rows_read();
        rows_read.pruned = pruned;
        if prepared.windowed && !prepared.aggregated {
            let computed = prepared.computed.as_ref().unwrap_or(stmt);
            let bound = (!stmt.set_operations.is_empty()).then_some(limit);
            let computed = &*bounded_branch(computed, bound);
            // A set operation's branch reads its bound, not the plan's
            let window = prepared.window.as_ref().filter(|_| bound.is_none());
            let (names, rows, order) = match source {
                StatementSource::Table(table) => {
                    let names = read_names(table.schema(), prepared.where_.widen);
                    let run = (&runner, rows_read);
                    let plan = window;
                    match self.window_table_rows(computed, ctx, run, &*table, (&names, plan))? {
                        WindowRows::Answer(result) => {
                            let output_columns = CompactArc::new(result.columns().to_vec());
                            let visible = self.count_select_columns(stmt);
                            return Ok((result, output_columns, false, visible, None, false));
                        }
                        WindowRows::Rows(rows, sorted, grouped) => (names, rows, (sorted, grouped)),
                    }
                }
                source => {
                    let run = (&runner, rows_read);
                    let (names, rows) = self.window_source_rows(computed, ctx, run, source)?;
                    (names, rows, (None, None))
                }
            };
            // The window step lays out a set operation's branch for its
            // DISTINCT ON, as the general path's does, carrying no key
            let keyed;
            let computed = match stmt.set_operations.is_empty() || stmt.distinct_on.is_empty() {
                true => computed,
                false => {
                    keyed = SelectStatement {
                        distinct_on: stmt.distinct_on.clone(),
                        set_operations: stmt.set_operations.clone(),
                        ..computed.clone()
                    };
                    &keyed
                }
            };
            // The visible width trims a DISTINCT ON key's hidden item after
            let (result, layout) = match window {
                Some(plan) => self.window_by_plan(plan, ctx, (&rows, &names), order, None)?,
                None => {
                    let run = (None, Some(&prepared.windows));
                    self.window_over(computed, ctx, (&rows, &names), order, run)?
                }
            };
            let output_columns = CompactArc::new(result.columns().to_vec());
            let visible = self.count_select_columns(stmt);
            let layout = layout.map(CompactArc::new);
            return Ok((result, output_columns, false, visible, layout, false));
        }
        // The calls over every row the read passes, unless the table answers
        // them; the finishing steps follow
        if prepared.aggregated {
            let names = match &source {
                StatementSource::Table(table) => read_names(table.schema(), prepared.where_.widen),
                other => CompactArc::new(other.columns().unwrap_or_default().to_vec()),
            };
            let run = (&runner, rows_read);
            let computed = prepared.computed.as_ref().unwrap_or(stmt);
            let bound = (!stmt.set_operations.is_empty()).then_some(limit);
            let computed = &*bounded_branch(computed, bound);
            let (result, windows_layout) = match source {
                StatementSource::Table(table) => {
                    self.prepared_aggregate(computed, ctx, run, &*table)?
                }
                source => self.source_aggregate(computed, ctx, run, source, &names)?,
            };
            let output_columns = CompactArc::new(result.columns().to_vec());
            let visible = self.count_select_columns(stmt);
            // The windows lay out their own rows, as the general path's do
            let layout = match prepared.windowed {
                true => windows_layout,
                false => {
                    Self::shared_result_layout(stmt, &names, Some(scope_name), &output_columns)
                }
            };
            let layout = layout.map(CompactArc::new);
            let distinct = prepared.distinct_grouped;
            if distinct {
                super::result::DistinctPath::Grouped.taken();
            }
            return Ok((result, output_columns, false, visible, layout, distinct));
        }
        let output_columns = CompactArc::clone(&prepared.output_columns);
        // Every value of a VALUES list is evaluated, as the general path does
        let target = limit
            .filter(|_| stmt.order_by.is_empty())
            .filter(|_| !matches!(source, StatementSource::Values(..)))
            .map(|limit| limit.saturating_add(offset));
        // Made on the first row: the scan's own answers need none. A table's
        // row keeps its row id, which breaks a tie between its sort keys;
        // another source's row, its place
        let stored = matches!(source, StatementSource::Table(_));
        let mut kept: Option<RowVec> = None;
        let mut keep = |id: i64, scanned: u64, row: Row| {
            let rows = kept.get_or_insert_with(|| RowVec::with_capacity(64));
            rows.push((if stored { id } else { scanned as i64 }, row));
            target.is_none_or(|target| rows.len() < target)
        };
        // A WHERE that keeps no row reads no row
        let keeps_none = rows_read.keeps_no_row(stmt, ctx, global_registry());
        // A DISTINCT of one column answers with the values the table keeps
        let column = stmt
            .distinct
            .then(|| prepared.plan.as_ref())
            .flatten()
            .and_then(|plan| plan.read.distinct_values());
        let values = match (&source, column) {
            (StatementSource::Table(table), Some(column)) => {
                Self::distinct_column_values(&**table, column, ctx.deadline_of_call())?
            }
            _ => None,
        };
        if let Some(values) = values {
            let rows = (0i64..)
                .zip(values)
                .map(|(id, value)| (id, Row::from_values(vec![value])))
                .collect();
            let result = ExecutorResult::with_arc_columns(CompactArc::clone(&output_columns), rows);
            return Ok((
                Box::new(result),
                output_columns,
                false,
                prepared.visible,
                prepared.layout.clone(),
                true,
            ));
        }
        // An ORDER BY of one column under a LIMIT reads the rows it keeps in
        // order, as the plan chose
        let planned_order = prepared.plan.as_ref().and_then(|plan| plan.read.ordered());
        // An ORDER BY of a vector distance reads the nearest rows, which the
        // statement's sort then orders
        let planned_nearest = prepared
            .plan
            .as_ref()
            .and_then(|plan| Some((plan.read.nearest()?, plan.read.scan())));
        let nearest = match (&source, limit, planned_nearest) {
            _ if keeps_none => None,
            (StatementSource::Table(table), Some(limit), Some((read, chosen))) => runner
                .nearest_rows(
                    (&prepared.where_, chosen),
                    read,
                    &**table,
                    ctx,
                    limit.saturating_add(offset),
                )?,
            _ => None,
        };
        let ordered = match (&source, limit, planned_order) {
            _ if keeps_none => None,
            (StatementSource::Table(table), Some(limit), Some(OrderedRead::IndexKeys)) => {
                runner.keys_ordered_rows(&prepared.where_, &**table, ctx, stmt, limit, offset)?
            }
            (StatementSource::Table(table), Some(limit), Some(read)) => {
                match Self::ordered_read_column(stmt) {
                    Some(key) => runner.ordered_rows(
                        &prepared.where_,
                        read,
                        &**table,
                        ctx,
                        key,
                        limit,
                        offset,
                    )?,
                    None => None,
                }
            }
            _ => None,
        };
        // An index-ordered read hands its rows back without their row ids
        let ordered = ordered.map(|rows| widened_rows(rows, prepared.where_.widen));
        let read_in_order = ordered.is_some();
        if read_in_order {
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::prepared_ordered_read();
        }
        // A DISTINCT whose output asks no block keeps the first row of each
        // value as the scan passes it; one that does is told its rows first.
        // A set operation's DISTINCT is its first branch's, and a first
        // branch whose set operation removes duplicates is one too
        let dedups_branch = stmt.set_operations.first().is_some_and(|op| {
            matches!(
                op.operation,
                SetOperationType::Union | SetOperationType::Intersect | SetOperationType::Except
            )
        });
        // A DISTINCT ON keeps its first row per key once the rows are sorted
        let distinct = ((stmt.distinct || dedups_branch)
            && stmt.distinct_on.is_empty()
            && !stmt
                .columns
                .iter()
                .chain(stmt.order_by.iter().map(|ob| &ob.expression))
                .any(mentions_subquery))
        .then(|| DistinctRows::new(prepared.visible));
        // Rows nothing sorts, counts or merges, whose output is the row or
        // columns of it, reach the caller as the scan reads them, which keeps
        // the call's deadline; a run whose failed slot only the runner raises
        // is collected
        let projection = &prepared.projection;
        // A DISTINCT over such an output flows too, each row checked as it
        // passes. An OFFSET without a LIMIT skips the rows the WHERE passes
        // before any item is computed for them, so a later row's error comes
        // when that row is read, and one among the skipped rows at the first
        // next. Only a statement its caller reads whole does so, and none
        // with an item drawing a new value per call, which the WHERE of a
        // later row would otherwise draw before it
        let flowing = runner.failed_slots.is_none()
            && (distinct.is_some()
                || stmt.order_by.is_empty()
                    && limit.is_none()
                    && (offset == 0
                        || read_whole
                            && !runner.needs_member_set(&prepared.where_.whole.program)
                            && !stmt.columns.iter().any(|c| volatile(c, global_registry()))));
        // Computed items that ask no block flow through the shared projection
        let items = (flowing && !projection.whole_row && projection.columns.is_none())
            .then(|| prepared.output_items())
            .flatten();
        let flows =
            flowing && (projection.whole_row || projection.columns.is_some() || items.is_some());
        let distinct_flows = flows && distinct.is_some();
        // With an ORDER BY a SELECT item is computed for the rows LIMIT and
        // OFFSET keep, once the sort chose them by the columns the general
        // sort reads
        let order = (!read_in_order
            && !stmt.order_by.is_empty()
            && (limit.is_some() || projection.defers() && offset > 0))
            .then(|| prepared.order_keys.clone())
            .flatten();
        // Keys that are source columns choose the rows before any is projected
        let source_column =
            |column: Option<usize>| column.and_then(|c| projection.source_column(c));
        let source_order = limit
            .and(order.as_ref())
            .filter(|order| {
                order
                    .iter()
                    .all(|&(column, ..)| source_column(column).is_some())
            })
            .map(|order| {
                order
                    .iter()
                    .map(|&(column, ascending, nulls_first)| {
                        (source_column(column), ascending, nulls_first)
                    })
                    .collect::<Vec<_>>()
            });
        // A sort cut by a LIMIT over rows asking no block takes the scan's
        // rows as they come, copying only the ones it keeps
        let sorts =
            order.is_some() && limit.is_some() && distinct.is_none() && !prepared.asks_blocks();
        // A whole sort reads every row the WHERE passes at once
        let sorts_all = !sorts
            && !read_in_order
            && !stmt.order_by.is_empty()
            && distinct.is_none()
            && !prepared.asks_blocks();
        let take = match (sorts || sorts_all, distinct.is_some() || flows) {
            (true, _) => Take::Collected,
            (false, true) => Take::Stream,
            (false, false) => Take::Kept,
        };
        let streamed = |flow: Flow, bound: Option<SharedProgram>| -> Result<PreparedOutput> {
            // A flowing read: the general path's scan, filter and projection,
            // and its DISTINCT over them
            let Some(distinct) = distinct.filter(|_| !distinct_flows) else {
                let mut rows: Box<dyn QueryResult> = match flow {
                    Flow::Scan(scan) => {
                        let names = match projection.whole_row {
                            true => &output_columns,
                            false => &prepared.columns,
                        };
                        Box::new(
                            ScannerResult::new(scan, CompactArc::clone(names))
                                .with_deadline(ctx.deadline_of_call()),
                        )
                    }
                    // A source's rows keep the call's deadline as the scan's do
                    Flow::Source(rows) if ctx.deadline().is_some() => {
                        let names = match projection.whole_row {
                            true => CompactArc::clone(&output_columns),
                            false => CompactArc::new(rows.columns().to_vec()),
                        };
                        Box::new(
                            ScannerResult::new(Box::new(SourceScanner::new(rows)), names)
                                .with_deadline(ctx.deadline_of_call()),
                        )
                    }
                    Flow::Source(rows)
                        if projection.whole_row && rows.columns() != output_columns.as_slice() =>
                    {
                        Box::new(AliasedResult::renamed(rows, output_columns.to_vec()))
                    }
                    Flow::Source(rows) => rows,
                };
                if let Some(bound) = bound {
                    let mut filter = RowFilter::from_program(bound).with_context(ctx);
                    // The values the run computed once sit past the statement's own
                    if runner.base.len() > ctx.params().len() {
                        filter = filter.with_params(CompactArc::new(runner.base.clone()));
                    }
                    rows = Box::new(FilteredResult::from_filter(rows, filter));
                }
                if offset > 0 {
                    rows = Box::new(LimitedResult::with_offset(rows, offset));
                }
                if let Some(columns) = projection
                    .columns
                    .as_ref()
                    .filter(|_| !projection.whole_row)
                {
                    rows = Box::new(ProjectionResult::new(
                        rows,
                        Projection::columns(columns.iter().copied()),
                        output_columns.to_vec(),
                    ));
                } else if let Some(items) = items {
                    rows = Box::new(
                        ProjectionResult::new(rows, Projection::of(items), output_columns.to_vec())
                            .with_context(ctx),
                    );
                }
                if distinct_flows {
                    let visible = Some(prepared.visible);
                    rows = Box::new(DistinctResult::with_column_count(rows, visible));
                }
                return Ok((
                    rows,
                    CompactArc::clone(&output_columns),
                    offset > 0,
                    prepared.visible,
                    prepared.layout.clone(),
                    distinct_flows,
                ));
            };
            let scan = match flow {
                Flow::Scan(scan) => scan,
                Flow::Source(rows) => Box::new(SourceScanner::new(rows)),
            };
            // Without an ORDER BY the first rows a LIMIT keeps end the read;
            // a set operation's LIMIT counts its own rows, not the branch's
            let branch = !stmt.set_operations.is_empty();
            let wanted = super::row_count::rows_needed(stmt, ctx)
                .filter(|_| stmt.order_by.is_empty() && !branch);
            let projection = &prepared.projection;
            let rows =
                self.distinct_scan(scan, bound, &runner, projection, distinct, wanted, ctx)?;
            let result = ExecutorResult::with_arc_columns(CompactArc::clone(&output_columns), rows);
            Ok((
                Box::new(result),
                CompactArc::clone(&output_columns),
                false,
                prepared.visible,
                prepared.layout.clone(),
                true,
            ))
        };
        let read = match (ordered.or(nearest), source) {
            _ if keeps_none => Passing::Pruned,
            (Some(rows), _) => Passing::Answers(rows),
            (None, source) => {
                let run = (&runner, prepared.rows_read());
                match self.source_read(run, stmt, source, ctx, (target, take), &mut keep)? {
                    SourceRead::Passing(passing) => passing,
                    SourceRead::Stream(result, bound) => {
                        return streamed(Flow::Source(result), bound)
                    }
                }
            }
        };
        let mut scanned = None;
        let mut rows = match read {
            Passing::Pruned => {
                let result = ExecutorResult::with_arc_columns(
                    CompactArc::clone(&output_columns),
                    RowVec::new(),
                );
                return Ok((
                    Box::new(result),
                    output_columns,
                    true,
                    prepared.visible,
                    prepared.layout.clone(),
                    false,
                ));
            }
            Passing::Answers(answers) => answers,
            Passing::Read => kept.unwrap_or_else(|| RowVec::with_capacity(64)),
            Passing::Scan(scan) if sorts_all => runner.drain(scan, None)?,
            Passing::Filtered(scan, bound) if sorts_all || sorts => {
                runner.drain(scan, Some(bound))?
            }
            Passing::Filtered(scan, bound) => return streamed(Flow::Scan(scan), Some(bound)),
            Passing::Scan(scan) if !sorts => return streamed(Flow::Scan(scan), None),
            Passing::Scan(scan) => {
                scanned = Some(SortInput::Scan(scan));
                RowVec::new()
            }
        };
        // Without an ORDER BY the rows LIMIT and OFFSET keep are the ones the
        // output is computed for, whether or not the read stopped early
        let mut limit_applied = stmt.order_by.is_empty() && (limit.is_some() || offset > 0);
        if limit_applied {
            let keep = limit.unwrap_or(usize::MAX);
            rows = rows.into_iter().skip(offset).take(keep).collect();
        }
        limit_applied |= read_in_order;
        if let (Some(source_order), Some(limit)) = (source_order, limit) {
            super::result::OrderLimitPath::PreparedTopRows.taken();
            let input = scanned.take().unwrap_or(SortInput::Rows(&rows));
            let top = top_rows(&runner, input, source_order, limit, offset)?;
            rows = top;
            limit_applied = true;
        }
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::prepared_projection_ran();
        // The output's blocks are asked of these rows, not of the table's
        runner.ask_rows(Some(rows.len()));
        let rows = match order.filter(|_| !limit_applied) {
            Some(order) => {
                super::result::OrderLimitPath::PreparedProjectFirst.taken();
                limit_applied = true;
                let input = scanned.take().unwrap_or(SortInput::Rows(&rows));
                projection.project_first(input, &runner, order, limit, offset)?
            }
            None => {
                // The general sort keeps ties in the order the rows come: a
                // table's come by row id, which its read may not give, a
                // row its transaction or a later version moved among them
                let sorted_after = stored && !limit_applied && !stmt.order_by.is_empty();
                if sorted_after && !rows.is_sorted_by_key(|(id, _)| *id) {
                    rows.sort_unstable_by_key(|(id, _)| *id);
                }
                projection.project(rows, &runner)?
            }
        };
        debug_assert!(scanned.is_none(), "a scan for the sort was not read");
        let result = ExecutorResult::with_arc_columns(CompactArc::clone(&output_columns), rows);
        Ok((
            Box::new(result),
            output_columns,
            limit_applied,
            prepared.visible,
            prepared.layout.clone(),
            false,
        ))
    }
}

/// The rows a flowing read hands on as they come: a table's scan, or a
/// source's own stream
enum Flow {
    Scan(Box<dyn Scanner>),
    Source(Box<dyn QueryResult>),
}

/// The rows a sort reads: collected, or a scan that took the whole WHERE
enum SortInput<'a> {
    Rows(&'a RowVec),
    Scan(Box<dyn Scanner>),
}

/// The rows past `offset`, at most `limit`, in `order` over their own
/// columns: the general sort's top-N, so ties keep the rows it keeps. A row
/// is copied only when the sort keeps it
fn top_rows(
    runner: &PreparedRunner<'_>,
    mut rows: SortInput<'_>,
    order: Vec<(Option<usize>, bool, Option<bool>)>,
    limit: usize,
    offset: usize,
) -> Result<RowVec> {
    let mut top = super::result::TopN::new(
        move |a: &Row, b: &Row| Executor::compare_rows_with_indices(a, b, &order),
        limit,
        offset,
    );
    runner.each_row(&mut rows, &mut |id, row| {
        if top.admits_at(row, id) {
            top.push_at(row.clone(), id);
        }
        Ok(())
    })?;
    let rows = top.into_rows();
    runner.ctx.check_deadline()?;
    Ok((0i64..).zip(rows).collect())
}

/// The rows of `result` as it reads them, then its error, if it failed
fn result_rows(result: &mut dyn QueryResult) -> impl Iterator<Item = Result<(i64, Row)>> + '_ {
    let mut read = 0i64..;
    let mut done = false;
    std::iter::from_fn(move || {
        if done {
            return None;
        }
        if result.next() {
            return read.next().map(|id| Ok((id, result.take_row())));
        }
        done = true;
        result.last_error().map(Err)
    })
}

/// A row a source hands the runner: its own, or one it lends, copied only
/// when the WHERE keeps it
trait SourceRow {
    fn row(&self) -> &Row;
    fn into_row(self) -> Row;
}

impl SourceRow for Row {
    fn row(&self) -> &Row {
        self
    }
    fn into_row(self) -> Row {
        self
    }
}

impl SourceRow for &Row {
    fn row(&self) -> &Row {
        self
    }
    fn into_row(self) -> Row {
        self.clone()
    }
}

struct OpenedSource<'s> {
    source: Option<StatementSource<'s>>,
    scope_name: Option<&'s SmartString>,
    /// The WHERE's pruning decision, if needed before opening the source.
    pruned: Option<bool>,
}

/// What a prepared statement reads its rows from
enum StatementSource<'s> {
    Table(Box<dyn Table>),
    /// Columns and rows read once: a stream's whose statement's subqueries
    /// ask how many rows it reads
    Rows(Vec<String>, RowVec),
    /// A view's, a derived table's or a table function's columns and rows,
    /// read as the WHERE reads them
    Stream(Vec<String>, Box<dyn QueryResult>),
    /// A VALUES list's columns and rows, each evaluated as the WHERE reads it
    Values(Vec<String>, &'s ValuesTableSource),
    /// A CTE's columns and rows, materialized by the statement's WITH
    Cte(&'s super::cte::CteData),
    /// A table function's columns, whose arguments hold subqueries: its rows
    /// are read once the run's blocks can answer them
    Function(Vec<String>, &'s FunctionTableSource),
}

impl StatementSource<'_> {
    /// The columns of the rows it reads; None for a table, whose schema has them
    fn columns(&self) -> Option<&[String]> {
        match self {
            StatementSource::Table(_) => None,
            StatementSource::Rows(columns, _)
            | StatementSource::Stream(columns, _)
            | StatementSource::Values(columns, _)
            | StatementSource::Function(columns, _) => Some(columns),
            StatementSource::Cte((columns, _)) => Some(columns),
        }
    }
}

/// The blocks a grouped `key` asks, outside one another, into `blocks`, and
/// each value of the group it reads outside them, a column, an aggregate
/// call or a GROUPING() call, whole, into `values`; the left of an ANY or
/// ALL is outside its block
fn outside_blocks(key: &Expression, blocks: &mut SmallVec<[u16; 2]>, values: &mut Vec<Expression>) {
    let found = std::cell::RefCell::new((SmallVec::<[u16; 2]>::new(), Vec::new(), Vec::new()));
    let skip = |e: &Expression| {
        let (asked, calls, lefts) = &mut *found.borrow_mut();
        let block = match e {
            Expression::ScalarSubquery(sq) => sq.subquery.prepared,
            Expression::Exists(exists) => exists.subquery.prepared,
            Expression::AllAny(all_any) => {
                lefts.push((*all_any.left).clone());
                all_any.subquery.prepared
            }
            Expression::FunctionCall(call)
                if is_aggregate_function(&call.function)
                    || call.function.eq_ignore_ascii_case("GROUPING") =>
            {
                calls.push(e.clone());
                return true;
            }
            _ => return false,
        };
        asked.extend(block);
        true
    };
    visit_column_refs_outside(key, &skip, &mut |column| values.push(column.clone()));
    let (asked, calls, lefts) = found.into_inner();
    blocks.extend(asked);
    values.extend(calls);
    for left in &lefts {
        outside_blocks(left, blocks, values);
    }
}

/// A grouped ORDER BY `key` with each SELECT alias outside its subqueries,
/// a bare name `keys` binds past its first `width` columns, read as a block
/// of its own, `(SELECT z)`, so it reads its item as an alias inside one
/// does; an aggregate's arguments read input rows, which take the items of
/// `select` as written, unless a column of `names` has the alias's name
/// The value `written` a late key's block reads, over the row the run
/// returns: each name read from the column `place` gives it
fn over_late_row(
    written: &Expression,
    place: &dyn Fn(&Expression) -> Option<usize>,
) -> Result<Expression> {
    match written {
        Expression::Identifier(_) | Expression::QualifiedIdentifier(_) => {
            let at = place(written)
                .ok_or_else(|| Error::internal("a late key's read without its column"))?;
            let name = written.to_string();
            Ok(Expression::Column(ColumnRef {
                index: at as u32,
                name: ident(&name, &name),
            }))
        }
        other => rebuild(other, &mut |child| over_late_row(child, place)),
    }
}

/// `stmt` with each window function outside the subqueries of an ORDER BY
/// key holding a subquery as a hidden item, and each such key, by its place,
/// reading those items by name once the windows ran; None when there is none
#[allow(clippy::type_complexity)]
fn with_key_windows(
    stmt: &SelectStatement,
    registry: &FunctionRegistry,
) -> Result<Option<(SelectStatement, Vec<Option<Expression>>)>> {
    if !stmt.set_operations.is_empty() {
        return Ok(None);
    }
    let mut columns: Option<Vec<Expression>> = None;
    let mut keys = Vec::new();
    let mut drawn = 0;
    for (at, ob) in stmt.order_by.iter().enumerate() {
        if !mentions_subquery(&ob.expression) || !ob.expression.holds_window() {
            continue;
        }
        let columns = columns.get_or_insert_with(|| stmt.columns.clone());
        keys.resize_with(at, || None);
        keys.push(Some(window_items(
            &ob.expression,
            (&stmt.window_defs, registry),
            columns,
            &mut drawn,
        )?));
    }
    Ok(columns.map(|columns| {
        let stmt = SelectStatement {
            columns,
            ..stmt.clone()
        };
        (stmt, keys)
    }))
}

/// `key` with each window function outside its subqueries read by the name
/// of a hidden item of `columns`, as SELECT items written alike: one by its
/// identity, unless the window draws new values, which gets one at each place
fn window_items(
    key: &Expression,
    (defs, registry): (&[WindowDefinition], &FunctionRegistry),
    columns: &mut Vec<Expression>,
    drawn: &mut usize,
) -> Result<Expression> {
    match key {
        Expression::ScalarSubquery(_) | Expression::Exists(_) => Ok(key.clone()),
        Expression::Window(window) => {
            let identity = ExprKey::of(key).hidden_column_name();
            // The window a name refers to draws values as its OVER would
            let draws = volatile(key, registry)
                || window
                    .resolved(defs)
                    .is_some_and(|(partition_by, order_by, frame)| {
                        partition_by
                            .iter()
                            .chain(order_by.iter().map(|ob| &ob.expression))
                            .chain(frame.into_iter().flat_map(WindowFrame::offsets))
                            .any(|expr| volatile(expr, registry))
                    });
            let name = match draws {
                true => {
                    *drawn += 1;
                    format!("{identity}#{drawn}")
                }
                false => identity,
            };
            let token = Token::new(TokenType::Identifier, &name, Position::default());
            if !columns
                .iter()
                .any(|c| matches!(c, Expression::Aliased(a) if a.alias.value == name))
            {
                columns.push(Expression::Aliased(AliasedExpression {
                    token: token.clone(),
                    expression: Box::new(key.clone()),
                    alias: Identifier::new(token.clone(), &name),
                }));
            }
            Ok(Expression::Identifier(Identifier::new(token, &name)))
        }
        other => rebuild(other, &mut |child| {
            window_items(child, (defs, registry), columns, drawn)
        }),
    }
}

fn alias_blocks(
    key: &Expression,
    keys: &Chain<'_>,
    width: usize,
    select: &[Expression],
    names: &[String],
) -> Result<Expression> {
    match key {
        Expression::ScalarSubquery(_) | Expression::Exists(_) => Ok(key.clone()),
        Expression::FunctionCall(call) if is_aggregate_function(&call.function) => {
            Ok(with_aliases(key, select, names).into_owned())
        }
        Expression::Identifier(_) => match keys.resolve(key) {
            Ok(Some((_, column))) if column >= width => {
                let token = Token::new(TokenType::Keyword, "SELECT", Position::default());
                Ok(Expression::ScalarSubquery(ScalarSubquery {
                    token: token.clone(),
                    subquery: Box::new(SelectStatement {
                        param_count: 0,
                        token,
                        distinct: false,
                        distinct_on: Vec::new(),
                        columns: vec![key.clone()],
                        with: None,
                        table_expr: None,
                        where_clause: None,
                        group_by: GroupByClause::default(),
                        having: None,
                        window_defs: Vec::new(),
                        order_by: Vec::new(),
                        limit: None,
                        offset: None,
                        set_operations: Vec::new(),
                        prepared: None,
                    }),
                }))
            }
            _ => Ok(key.clone()),
        },
        other => rebuild(other, &mut |child| {
            alias_blocks(child, keys, width, select, names)
        }),
    }
}

/// `expr` with each bare name `keys` binds past its first `width` columns,
/// a SELECT alias, replaced by `item` of its position: the item read on its
/// own, so no expression around it meets a group key; None when it names
/// no alias
fn open_items(
    expr: &Expression,
    keys: &Chain<'_>,
    width: usize,
    item: &mut dyn FnMut(usize) -> Result<Expression>,
) -> Result<Option<Expression>> {
    fn open(
        expr: &Expression,
        keys: &Chain<'_>,
        width: usize,
        item: &mut dyn FnMut(usize) -> Result<Expression>,
        found: &mut bool,
    ) -> Result<Expression> {
        let Expression::Identifier(_) = expr else {
            return rebuild(expr, &mut |child| open(child, keys, width, item, found));
        };
        match keys.resolve(expr) {
            Ok(Some((_, column))) if column >= width => {
                *found = true;
                item(column - width)
            }
            _ => Ok(expr.clone()),
        }
    }
    let mut found = false;
    let opened = open(expr, keys, width, item, &mut found)?;
    Ok(found.then_some(opened))
}

/// `expr`, read over a group's row: each group item or aggregate `slots`
/// holds read from its slot, and each other column it names, resolved in
/// the `chain`, bound to the group item `item_of` reads it from
fn over_items(
    expr: &Expression,
    chain: &Chain<'_>,
    item_of: &dyn Fn(usize, &Expression) -> Option<usize>,
    slots: Option<&KeyMap<ExprKey, usize>>,
) -> Result<Expression> {
    if let Some(&slot) = slots.and_then(|slots| slots.get(&ExprKey::of(expr))) {
        let name = expr.to_string();
        return Ok(Expression::Column(ColumnRef {
            index: slot as u32,
            name: ident(&name, &name),
        }));
    }
    match expr {
        Expression::Identifier(_) | Expression::QualifiedIdentifier(_) => {
            match chain.resolve(expr)? {
                None => Ok(expr.clone()),
                Some((depth, column)) => {
                    let item = item_of(column, expr)
                        .ok_or_else(|| ungrouped_column(&reference_name(expr)))?;
                    let name = chain.scopes[depth].lower[column].as_str();
                    Ok(Expression::Column(ColumnRef {
                        index: item as u32,
                        name: ident(name, name),
                    }))
                }
            }
        }
        other => rebuild(other, &mut |child| over_items(child, chain, item_of, slots)),
    }
}

/// A column reference as the error naming it spells it
fn reference_name(reference: &Expression) -> String {
    match reference {
        Expression::Identifier(id) => id.value.to_string(),
        other => other.to_string(),
    }
}

/// The column of the first scope of `chain` each GROUP BY item of `stmt`
/// holds, its key read through the item an alias or a position names
fn held_columns(stmt: &SelectStatement, chain: &Chain<'_>) -> Vec<Option<usize>> {
    grouping_items(stmt)
        .into_iter()
        .map(|key| {
            let read = grouped_item(stmt, key).map_or(key, |at| unaliased(&stmt.columns[at]));
            match chain.resolve(read) {
                Ok(Some((0, column))) => Some(column),
                _ => None,
            }
        })
        .collect()
}

/// One source a join reads: the name qualifying its columns, lowercase,
/// None for a source without one, their names when known before the join
/// reads it, and how many there are when that is known
pub(crate) struct JoinLeaf {
    pub(crate) name: Option<String>,
    pub(crate) columns: Option<Vec<String>>,
    pub(crate) width: Option<usize>,
}

/// A derived table's columns as its scope's schema: their names and no
/// type, so a value compared with one is not read as a column's type
fn untyped_schema(name: &str, columns: &[String]) -> Schema {
    let columns = columns
        .iter()
        .enumerate()
        .map(|(i, name)| SchemaColumn::new(i, name.as_str(), DataType::Null, true, false))
        .collect();
    Schema::new(name, columns)
}

/// The names `schema`'s rows are read under, the row id slot last when they
/// are `widened`
pub(crate) fn read_names(schema: &Schema, widened: bool) -> CompactArc<Vec<String>> {
    let names = schema.column_names_arc();
    match widened {
        true => CompactArc::new(names.iter().cloned().chain([ROWID_SLOT.into()]).collect()),
        false => names,
    }
}

/// `rows`, each with its row id past its columns when `widen`
fn widened_rows(mut rows: RowVec, widen: bool) -> RowVec {
    if widen {
        for (id, row) in rows.iter_mut() {
            row.push(Value::Integer(*id));
        }
    }
    rows
}

/// `row` with its row id `id` past its columns, read under the row id slot
pub(crate) fn widened(mut row: Row, id: i64) -> Row {
    row.push(Value::Integer(id));
    row
}

/// Rows read in place of a scan: the ones a primary key equality read by
/// key, or a block source's, lent for one call
struct PointRows<R> {
    rows: R,
    at: Option<usize>,
}

impl<R: std::ops::Deref<Target = Vec<(i64, Row)>> + Send> Scanner for PointRows<R> {
    fn next(&mut self) -> bool {
        let at = self.at.map_or(0, |at| at + 1);
        self.at = Some(at);
        at < self.rows.len()
    }

    fn row(&self) -> &Row {
        &self.rows[self.at.unwrap_or(0)].1
    }

    fn current_row_id(&self) -> i64 {
        self.rows[self.at.unwrap_or(0)].0
    }

    fn err(&self) -> Option<&Error> {
        None
    }

    fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

/// A table's rows with each one's row id past its columns
struct Widened {
    scan: Box<dyn Scanner>,
    row: Row,
}

impl Scanner for Widened {
    fn next(&mut self) -> bool {
        if !self.scan.next() {
            return false;
        }
        self.row = widened(self.scan.take_row(), self.scan.current_row_id());
        true
    }

    fn row(&self) -> &Row {
        &self.row
    }

    fn take_row(&mut self) -> Row {
        std::mem::take(&mut self.row)
    }

    fn current_row_id(&self) -> i64 {
        self.scan.current_row_id()
    }

    fn err(&self) -> Option<&Error> {
        self.scan.err()
    }

    fn close(&mut self) -> Result<()> {
        self.scan.close()
    }
}

/// The schema of a scope read before any row: a table without columns
pub(crate) static NO_COLUMNS: std::sync::LazyLock<Schema> =
    std::sync::LazyLock::new(|| Schema::new("", Vec::new()));

/// Each subquery's table or source rows by its id; None for a block without
/// FROM, or one run as a statement of its own
type BlockTables = SmallVec<[Option<BlockInput>; 2]>;

/// A block source's rows, shared by every outer row of a run
type SourceRows = CompactArc<Vec<(i64, Row)>>;

/// What a block reads its candidates from
enum BlockInput {
    Table(Box<dyn Table>),
    /// A view's, CTE's, VALUES list's, table function's or derived table's
    /// rows, read once per run
    Rows(SourceRows),
    /// The same, read when a call first needs them
    Lazy(std::cell::OnceCell<SourceRows>),
    /// A cut table function's arguments, evaluated on first use
    Function(Box<FunctionInput>),
}

#[derive(Default)]
struct FunctionInput {
    arguments: OnceCell<Result<Vec<Value>>>,
    /// The rows made so far for calls whose range reads no outer row, and
    /// the count the stream was opened with
    made: OnceCell<(Option<usize>, Arc<parking_lot::Mutex<MadeRows>>)>,
}

/// A table function's rows its calls in one run have read so far, and the
/// stream past them; each row is made once, by the first call that reaches it
struct MadeRows {
    rows: Arc<Vec<(i64, Row)>>,
    /// None once the stream ended
    rest: Option<FunctionRows>,
    error: Option<Error>,
}

/// The rows held while a [`MadeScanner`] extends the shared ones in place
static NO_MADE_ROWS: std::sync::LazyLock<Arc<Vec<(i64, Row)>>> =
    std::sync::LazyLock::new(|| Arc::new(Vec::new()));

/// One call's read of [`MadeRows`]: the rows made, then the stream
struct MadeScanner {
    made: Arc<parking_lot::Mutex<MadeRows>>,
    rows: Arc<Vec<(i64, Row)>>,
    at: Option<usize>,
    err: Option<Error>,
}

impl MadeScanner {
    fn new(made: &Arc<parking_lot::Mutex<MadeRows>>) -> Self {
        Self {
            rows: Arc::clone(&made.lock().rows),
            made: Arc::clone(made),
            at: None,
            err: None,
        }
    }

    /// Whether row `at` is made: by another call already, or from the stream.
    /// Kept out of [`Scanner::next`], whose rows already made take no frame
    #[inline(never)]
    fn make(&mut self, at: usize) -> bool {
        // Without this call's handle the shared rows grow without a copy
        self.rows = Arc::clone(&NO_MADE_ROWS);
        let mut made = self.made.lock();
        let MadeRows { rows, rest, error } = &mut *made;
        if at >= rows.len()
            && let Some(stream) = rest
        {
            if QueryResult::next(stream) {
                let id = rows.len() as i64;
                Arc::make_mut(rows).push((id, QueryResult::take_row(stream)));
            } else {
                *error = stream.last_error();
                *rest = None;
            }
        }
        self.rows = Arc::clone(rows);
        if at < self.rows.len() {
            return true;
        }
        self.err = error.clone();
        false
    }
}

impl Scanner for MadeScanner {
    fn next(&mut self) -> bool {
        let at = self.at.map_or(0, |at| at + 1);
        self.at = Some(at);
        at < self.rows.len() || self.make(at)
    }

    fn row(&self) -> &Row {
        &self.rows[self.at.unwrap_or(0)].1
    }

    fn current_row_id(&self) -> i64 {
        self.rows[self.at.unwrap_or(0)].0
    }

    fn err(&self) -> Option<&Error> {
        self.err.as_ref()
    }

    fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

impl BlockInput {
    fn table(&self) -> Option<&dyn Table> {
        match self {
            Self::Table(table) => Some(&**table),
            Self::Rows(_) | Self::Lazy(_) | Self::Function(_) => None,
        }
    }

    fn row_count(&self) -> usize {
        match self {
            Self::Table(table) => table.row_count_hint(),
            Self::Rows(rows) => rows.len(),
            Self::Lazy(rows) => rows.get().map_or(1, |rows| rows.len()),
            Self::Function(_) => 1,
        }
    }
}

/// The one row without columns a block without FROM reads
struct OneRow {
    row: Row,
    read: bool,
}

impl Scanner for OneRow {
    fn next(&mut self) -> bool {
        !std::mem::replace(&mut self.read, true)
    }

    fn row(&self) -> &Row {
        &self.row
    }

    fn err(&self) -> Option<&Error> {
        None
    }

    fn close(&mut self) -> Result<()> {
        Ok(())
    }
}

/// A view's or a derived table's stream, read as a table's scan; a row's
/// id is its place in the stream, by which a sort's ties keep that order
struct SourceScanner {
    result: Box<dyn QueryResult>,
    err: Option<Error>,
    read: i64,
}

impl SourceScanner {
    fn new(result: Box<dyn QueryResult>) -> Self {
        Self {
            result,
            err: None,
            read: 0,
        }
    }
}

impl Scanner for SourceScanner {
    fn next(&mut self) -> bool {
        if self.result.next() {
            self.read += 1;
            return true;
        }
        self.err = self.result.last_error();
        false
    }

    fn current_row_id(&self) -> i64 {
        self.read
    }

    fn row(&self) -> &Row {
        self.result.row()
    }

    fn take_row(&mut self) -> Row {
        self.result.take_row()
    }

    fn err(&self) -> Option<&Error> {
        self.err.as_ref()
    }

    fn close(&mut self) -> Result<()> {
        self.result.close()
    }

    fn estimated_count(&self) -> Option<usize> {
        self.result.estimated_count()
    }
}

/// One execution of a prepared statement. Each subquery has its own
/// parameter buffer: the statement's parameters, then every slot, its
/// parent's values copied in before its own holes are filled
pub(crate) struct PreparedRunner<'a> {
    executor: &'a Executor,
    prepared: &'a PreparedBlocks,
    /// The holes of the statement's own blocks
    holes: &'a HoleSet,
    /// The statement's own context, whose view and parameters a kept answer is of
    statement: &'a ExecutionContext,
    /// The rows the statement asks its blocks for, by its hint; a join
    /// knows them only once a site has them
    statement_rows: Cell<Option<usize>>,
    /// The rows the statement stops at, when no ORDER BY reads them all
    statement_limit: Option<i64>,
    /// The statement's parameters, then its run slots; the other slots NULL
    base: ParamVec,
    /// The WHERE's run slots whose value failed, NULL in `base`; boxed, as
    /// a run seldom has one
    failed_slots: Option<Box<FailedSlots>>,
    /// The first error of a named window's run slots, which the window
    /// raises once it runs over a row
    window_failure: Option<Box<Error>>,
    transaction_id: Option<u64>,
    /// The context the subqueries read their tables under; a statement
    /// without one lends its own
    ctx: std::borrow::Cow<'a, ExecutionContext>,
    /// Each subquery's table, opened before the run reads a row
    tables: BlockTables,
    /// Each subquery's state for this run, by its id
    blocks: Vec<BlockState>,
    /// The WHERE's programs bound to the run, each once a row asks it, by
    /// [`WhereRest`]; boxed, as a larger runner costs a point query its move
    where_bound: OnceCell<Box<[OnceCell<RefCell<Bound>>; 4]>>,
    /// The statement is a side a join with a limit may stop reading early,
    /// so a scan it streams may read an index's rows as they are asked for
    first_rows: bool,
}

/// A statement program bound to its run's parameters and run slots and to
/// the uncorrelated blocks read when it was bound
pub(crate) struct Bound {
    source: SharedProgram,
    program: SharedProgram,
    /// The uncorrelated block ops not read when it was bound
    pending: SmallVec<[Op; 2]>,
}

/// What one run keeps for one subquery
struct BlockState {
    buffer: RefCell<ParamVec>,
    vm: RefCell<ExprVM>,
    /// Its pushed comparisons, given each call's values in place
    bound: RefCell<Option<BoundPushdown>>,
    /// The index plan the access rule picks for `bound`, whose shape the
    /// calls keep: decided on the first call that scans by it
    access: std::cell::OnceCell<Option<crate::storage::mvcc::index_plan::IndexPlan>>,
    /// An uncorrelated block's value, once computed
    value: RefCell<Option<Value>>,
    /// How many times its buffer was filled in this run
    fills: std::cell::Cell<u64>,
    /// A block reading only its ancestors' values: its answer, by the parent's fill
    answered: RefCell<Option<(u64, BlockAnswer)>>,
    /// A keyed EXISTS or IN block's choice, once made
    keyed_choice: std::cell::Cell<Option<bool>>,
    /// The candidates its probes may still read, when its WHERE asks more
    /// than its keys: this run's, or every run's over unchanged tables
    probe_left: RefCell<Option<Arc<AtomicUsize>>>,
    /// The call's candidates were counted into `count_ids`, for its probe
    /// to read them and no others
    counted: std::cell::Cell<bool>,
    keyed_set: RefCell<Option<CompactArc<ExistsKeys>>>,
    /// A value block's members: an uncorrelated block's, or a keyed IN
    /// block's grouped by key, set once per run
    members: std::cell::OnceCell<BlockAnswer>,
    /// The error a read of an uncorrelated block's value, of the members or
    /// of the keyed set raised in this run, which every row that needs them
    /// raises without reading again
    read_error: RefCell<Option<Error>>,
    /// The slots whose value raised an error for this call, its parent's
    /// included: an EXISTS or value block raises one only on a candidate
    failed: RefCell<FailedSlots>,
    /// A keyed grouped block's slot rows by key, once read
    grouped: RefCell<Option<GroupedKeys>>,
    /// The VM a grouped block's calls read their inputs with
    feed_vm: RefCell<Option<ExprVM>>,
    /// The row a primary key equality read by key, kept for the next call
    point_rows: RefCell<RowVec>,
    /// The row ids an index count reads, kept for the next call
    count_ids: RefCell<Option<Box<CountIds>>>,
    /// A cut block's LIMIT and OFFSET, read on its first call
    counts: std::cell::OnceCell<(Option<usize>, usize)>,
}

/// The row ids of one index probe and the scratch it reads them with
type CountIds = (Vec<i64>, ProbeScratch);

/// The most row ids an index count keeps room for between calls
const COUNT_IDS_KEPT: usize = 4096;

impl<'a> PreparedRunner<'a> {
    /// Every subquery's table as `inner_ctx` reads it, through `through`
    /// when given, or None when one no longer holds the columns its
    /// programs were prepared for
    fn open_tables(
        executor: &Executor,
        prepared: &PreparedBlocks,
        inner_ctx: &ExecutionContext,
        through: Option<&dyn Transaction>,
    ) -> Result<Option<BlockTables>> {
        let mut tables = BlockTables::with_capacity(prepared.subqueries.len());
        for sq in &prepared.subqueries {
            if let Some(source) = &sq.source {
                if matches!(source, BlockSource::Function(..))
                    && sq.order.as_ref().is_some_and(|order| {
                        order.limit.is_some()
                            || order.offset.is_some()
                            || matches!(sq.answer, Answer::Exists(_))
                    })
                {
                    tables.push(Some(BlockInput::Function(Box::default())));
                    continue;
                }
                let input = match source.lazy() {
                    true => match executor.source_holds(source)? {
                        true => BlockInput::Lazy(std::cell::OnceCell::new()),
                        false => return Ok(None),
                    },
                    false => match executor.source_rows(source, &sq.schema, inner_ctx)? {
                        Some(rows) => BlockInput::Rows(rows),
                        None => return Ok(None),
                    },
                };
                tables.push(Some(input));
                continue;
            }
            // A block run as a statement of its own opens its table itself
            let runs_alone = sq.grouping.as_ref().is_some_and(|g| g.statement.is_some());
            let (Some(name), false) = (&sq.table, runs_alone) else {
                tables.push(None);
                continue;
            };
            let table = executor.prepared_table(name, inner_ctx, through)?;
            if table.schema().columns != sq.schema.columns {
                return Ok(None);
            }
            tables.push(Some(BlockInput::Table(table)));
        }
        Ok(Some(tables))
    }

    /// Sets the rows a join's site asks its blocks for, before its first ask
    pub(crate) fn ask_rows(&self, rows: Option<usize>) {
        self.statement_rows.set(rows);
    }

    /// The rows block `index` reads, through `expr` when its scan takes one:
    /// its table's, its source's, which no pushdown reaches, or the one row
    /// without columns of a block without FROM
    fn scan(&self, index: usize, expr: Option<&dyn StorageExpr>) -> Result<Box<dyn Scanner>> {
        let scan = self.block_scan(index, expr)?;
        Ok(self.widened_block(index, scan))
    }

    /// `scan` of block `index`, its rows widened when the block reads them so
    fn widened_block(&self, index: usize, scan: Box<dyn Scanner>) -> Box<dyn Scanner> {
        let table = matches!(self.tables[index], Some(BlockInput::Table(_)));
        match table && self.prepared.subqueries[index].widen {
            true => Box::new(Widened {
                scan,
                row: Row::new(),
            }),
            false => scan,
        }
    }

    /// [`Self::scan`] before widening
    fn block_scan(&self, index: usize, expr: Option<&dyn StorageExpr>) -> Result<Box<dyn Scanner>> {
        match &self.tables[index] {
            // A probe within budget reads the candidates it was charged with
            Some(BlockInput::Table(table)) if self.blocks[index].counted.replace(false) => {
                let held = self.blocks[index].count_ids.borrow();
                let ids = held.as_ref().map_or(&[][..], |held| held.0.as_slice());
                let deadline = self.ctx.deadline_of_call();
                let rows = match expr {
                    Some(expr) => table.fetch_rows_by_ids(ids, expr, deadline)?,
                    None => table.fetch_rows_by_ids(ids, &ConstBoolExpr::true_expr(), deadline)?,
                };
                Ok(Box::new(PointRows { rows, at: None }))
            }
            Some(BlockInput::Table(table)) => {
                let access = match expr {
                    Some(expr) => self.blocks[index]
                        .access
                        .get_or_init(|| table.index_plan(expr))
                        .as_ref()
                        .map_or(ScanAccess::Seq, ScanAccess::Index),
                    None => ScanAccess::Seq,
                };
                let columns = &self.prepared.subqueries[index].column_indices;
                table.scan_access(access, columns, None, expr, self.ctx.deadline_of_call())
            }
            Some(BlockInput::Rows(rows)) => Ok(Box::new(PointRows {
                rows: CompactArc::clone(rows),
                at: None,
            })),
            Some(BlockInput::Lazy(read)) => Ok(Box::new(PointRows {
                rows: CompactArc::clone(self.lazy_rows(index, read)?),
                at: None,
            })),
            Some(BlockInput::Function(args)) => self.block_function_scan(index, args, None),
            None => Ok(Box::new(OneRow {
                row: Row::new(),
                read: false,
            })),
        }
    }

    /// A cut table function opens a stream for this call over its kept arguments
    fn block_function_scan(
        &self,
        index: usize,
        input: &FunctionInput,
        first: Option<usize>,
    ) -> Result<Box<dyn Scanner>> {
        let sq = &self.prepared.subqueries[index];
        let Some(BlockSource::Function(function, ..)) = &sq.source else {
            return Err(Error::internal("a function scan has no table function"));
        };
        let filter = sq.order.as_ref().and_then(|o| o.function_filter.as_deref());
        let registry = global_registry();
        let params = self.blocks[index].buffer.borrow();
        let failed = self.blocks[index].failed.borrow();
        let empty = Row::new();
        let exec = self.exec_over(&empty, &params).with_failed(&failed);
        let mut vm = ExprVM::new();
        let mut value = |expr: &Expression| match expr {
            Expression::Parameter(param) if param.index > 0 => {
                exec.param_ref(param.index - 1).ok().cloned()
            }
            expr => extract_literal_value(expr).or_else(|| {
                let program = compile_with(&CompileContext::bound(registry), expr).ok()?;
                vm.execute(&program, &exec).ok()
            }),
        };
        if filter.is_some_and(|filter| {
            super::query::any_constant_term(filter, registry, &mut |expr| {
                matches!(value(expr), Some(Value::Boolean(false) | Value::Null(_)))
            })
        }) {
            // The function's columns are checked as on a call that reads it
            if !source_fits(&Executor::tvf_columns(function)?, &sq.schema) {
                return Err(Error::SchemaChanged {
                    table: function.function.value.to_string(),
                });
            }
            return Ok(Box::new(PointRows {
                rows: RowVec::new(),
                at: None,
            }));
        }
        let range = filter.and_then(|filter| {
            Executor::tvf_range_hint(
                filter,
                |expr| bound_column(expr) == Some(0),
                |expr| statement_constant(expr, registry).then(|| value(expr))?,
            )
        });
        let read_arguments = || {
            input
                .arguments
                .get_or_init(|| Executor::tvf_arguments(function, &self.ctx))
                .clone()
        };
        // The function and this call's arguments narrowed to its range, and
        // whether the range moved them
        let mut narrowed = None;
        if let Some(range) = range {
            let tvf = Executor::tvf_of(function)?;
            let mut arguments = read_arguments()?;
            Executor::narrow_tvf_arguments(&*tvf, &mut arguments, Some(range));
            let written = input
                .arguments
                .get()
                .and_then(|written| written.as_ref().ok());
            // Stored identity, not SQL equality: 1.0 and 1 are equal in SQL,
            // yet a function may give them different rows
            let narrows = !written.is_some_and(|written| {
                written.len() == arguments.len()
                    && written
                        .iter()
                        .zip(&arguments)
                        .all(|(written, narrowed)| written.stored_identical(narrowed))
            });
            narrowed = Some((tvf, arguments, narrows));
        }
        // Calls whose range leaves the arguments as written read one stream:
        // each row is made once, by the first call that reaches it. One whose
        // constant term keeps no row returned above
        let shares = !narrowed.as_ref().is_some_and(|(.., narrows)| *narrows) && !sq.uncorrelated();
        if shares
            && let Some((count, made)) = input.made.get()
            && *count == first
        {
            super::result::OrderLimitPath::PreparedFunctionCut.taken();
            // A stream that ended without an error has made all its rows
            let ended = made.lock();
            if ended.rest.is_none() && ended.error.is_none() {
                let rows = Arc::clone(&ended.rows);
                return Ok(Box::new(PointRows { rows, at: None }));
            }
            drop(ended);
            return Ok(Box::new(MadeScanner::new(made)));
        }
        let (tvf, arguments) = match narrowed {
            Some((tvf, arguments, _)) => (tvf, arguments),
            None => (Executor::tvf_of(function)?, read_arguments()?),
        };
        let (rows, columns) =
            Executor::generate_tvf(function, &*tvf, &arguments, &self.ctx, first)?;
        if !source_fits(&columns, &sq.schema) {
            return Err(Error::SchemaChanged {
                table: function.function.value.to_string(),
            });
        }
        super::result::OrderLimitPath::PreparedFunctionCut.taken();
        if shares && input.made.get().is_none() {
            let made = Arc::new(parking_lot::Mutex::new(MadeRows {
                rows: Arc::new(Vec::new()),
                rest: Some(rows),
                error: None,
            }));
            let _ = input.made.set((first, Arc::clone(&made)));
            return Ok(Box::new(MadeScanner::new(&made)));
        }
        Ok(Box::new(rows))
    }

    /// The rows of block `index`'s source, read on the first call that needs them
    fn lazy_rows<'c>(
        &self,
        index: usize,
        read: &'c std::cell::OnceCell<SourceRows>,
    ) -> Result<&'c SourceRows> {
        if read.get().is_none() {
            let sq = &self.prepared.subqueries[index];
            let source = sq
                .source
                .as_ref()
                .ok_or_else(|| Error::internal("a block read lazily without a source"))?;
            let rows = self
                .executor
                .source_rows(source, &sq.schema, &self.ctx)?
                .ok_or_else(|| Error::internal("a block source's columns changed in its run"))?;
            let _ = read.set(rows);
        }
        read.get()
            .ok_or_else(|| Error::internal("a block source left unread"))
    }

    /// [`Self::scan`] through the block's own bound pushdown `expr`: a
    /// primary key equality bound to an integer reads that key's row, the
    /// whole pushdown its filter, so it passes the rows the scan would
    fn point_or_scan(
        &self,
        index: usize,
        expr: Option<&dyn StorageExpr>,
    ) -> Result<Box<dyn Scanner>> {
        let sq = &self.prepared.subqueries[index];
        let table = self.tables[index].as_ref().and_then(BlockInput::table);
        if let (Some(point), Some(expr), Some(table)) = (sq.point, expr, table) {
            let params = self.blocks[index].buffer.borrow();
            if let Some(Value::Integer(key)) = sq.pushdown[point].value(&params) {
                let rows = table.fetch_rows_by_ids(&[key], expr, Deadline::NONE)?;
                KeyReadPath::BlockPointRows.taken();
                return Ok(self.widened_block(index, Box::new(PointRows { rows, at: None })));
            }
        }
        self.scan(index, expr)
    }

    /// The first `keep` rows of block `index` in the order of its one key,
    /// from the table's top-k read under the call's bound pushdown, which is
    /// its whole WHERE; None when the key is no column, the call's candidates
    /// were counted already, a primary key equality names its one row, the
    /// transaction wrote to the table, no index walks the rows in that order,
    /// or the table cannot read them in that order
    fn top_rows(&self, index: usize, order: &BlockOrder, keep: usize) -> Result<Option<RowVec>> {
        let (Some(column), [(_, ascending, nulls)]) = (order.column, order.keys.as_slice()) else {
            return Ok(None);
        };
        let sq = &self.prepared.subqueries[index];
        if keep == usize::MAX || self.blocks[index].counted.get() || sq.point.is_some() {
            return Ok(None);
        }
        let table = self.tables[index].as_ref().and_then(BlockInput::table);
        let bound = self.blocks[index].bound.borrow();
        let (Some(table), Some(expr), Some(read)) = (
            table,
            bound.as_ref().map(BoundPushdown::expr),
            sq.schema.columns.get(column),
        ) else {
            return Ok(None);
        };
        // A transaction's own rows are in no index the read walks
        if table.has_local_changes() {
            return Ok(None);
        }
        // No index walks a FLOAT key in order
        if read.data_type == DataType::Float {
            return Ok(None);
        }
        // Without a walk, an index on the WHERE's equality picks the rows
        // the conditions pass, where the volumes' top-k read would take every
        // row group the key's bounds admit
        let Some(walk) = table.top_k_walk(expr, &read.name) else {
            return Ok(None);
        };
        let rows = table.scan_top_k(
            Some(&walk),
            true,
            Some(expr),
            &read.name,
            *ascending,
            crate::core::value::nulls_first(*ascending, *nulls),
            keep,
            0,
            None,
            self.ctx.deadline_of_call(),
        )?;
        // A read whose last charge read no clock is checked once more
        self.ctx.check_deadline()?;
        if rows.is_some() {
            super::result::OrderLimitPath::PreparedBlockTopK.taken();
        }
        Ok(rows)
    }

    #[allow(clippy::too_many_arguments)]
    fn new(
        executor: &'a Executor,
        prepared: &'a PreparedBlocks,
        holes: &'a HoleSet,
        ctx: &'a ExecutionContext,
        inner_ctx: std::borrow::Cow<'a, ExecutionContext>,
        tables: BlockTables,
        statement_rows: Option<usize>,
        statement_limit: Option<i64>,
    ) -> Self {
        let mut base: ParamVec = ctx.params().iter().cloned().collect();
        base.resize(prepared.slot_count, Value::null_unknown());
        let count = prepared.subqueries.len();
        Self {
            executor,
            prepared,
            holes,
            statement: ctx,
            statement_rows: Cell::new(statement_rows),
            statement_limit,
            blocks: (0..count)
                .map(|_| BlockState {
                    buffer: RefCell::new(base.clone()),
                    vm: RefCell::new(ExprVM::new()),
                    bound: RefCell::new(None),
                    access: std::cell::OnceCell::new(),
                    value: RefCell::new(None),
                    fills: std::cell::Cell::new(0),
                    answered: RefCell::new(None),
                    keyed_choice: std::cell::Cell::new(None),
                    probe_left: RefCell::new(None),
                    counted: std::cell::Cell::new(false),
                    keyed_set: RefCell::new(None),
                    members: std::cell::OnceCell::new(),
                    read_error: RefCell::new(None),
                    failed: RefCell::new(SmallVec::new()),
                    grouped: RefCell::new(None),
                    feed_vm: RefCell::new(None),
                    point_rows: RefCell::new(RowVec::new()),
                    count_ids: RefCell::new(None),
                    counts: std::cell::OnceCell::new(),
                })
                .collect(),
            base,
            failed_slots: None,
            window_failure: None,
            transaction_id: ctx.transaction_id(),
            ctx: inner_ctx,
            tables,
            where_bound: OnceCell::new(),
            first_rows: false,
        }
    }

    /// Read the members of each uncorrelated block of `ids` now, which keeps
    /// them for every row that asks later
    fn read_ahead(&self, ids: &[u16], holes: &HoleSet) -> Result<()> {
        let empty = Row::new();
        let caller = self.exec_over(&empty, &self.base);
        for &id in ids {
            let width = self.prepared.subqueries[usize::from(id)].member_width();
            let nulls: SmallVec<[Value; 2]> = smallvec::smallvec![Value::null_unknown(); width];
            self.members_answer(usize::from(id), &nulls, &caller, holes)?;
        }
        Ok(())
    }

    /// The statement's run slots, each computed once over no row before the
    /// rows. A WHERE slot's error is kept for a row that reads the slot; any
    /// other's is the statement's
    fn fill_run_slots(&mut self) -> Result<()> {
        if self.prepared.run_slots.is_empty() {
            return Ok(());
        }
        let mut computed: SmallVec<[(usize, Result<Value>); 4]> = SmallVec::new();
        {
            let empty = Row::new();
            let mut vm = ExprVM::new();
            let exec = self
                .exec_over(&empty, &self.base)
                .with_subquery_executor(self);
            for (slot, program) in &self.prepared.run_slots {
                let value = vm.execute(program, &exec);
                let raised = value.is_err()
                    && !self.prepared.where_slots.contains(slot)
                    && !self.prepared.window_slots.contains(slot);
                computed.push((*slot, value));
                if raised {
                    break;
                }
            }
        }
        for (slot, value) in computed {
            match value {
                Ok(value) => self.base[slot] = value,
                Err(e) if self.prepared.where_slots.contains(&slot) => {
                    let e = deferred(e)?;
                    self.failed_slots.get_or_insert_default().push((slot, e));
                }
                Err(e) if self.prepared.window_slots.contains(&slot) => {
                    let e = deferred(e)?;
                    self.window_failure.get_or_insert_with(|| Box::new(e));
                }
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// A VALUES row or a table function's arguments, `programs` computed over
    /// no row once the run slots are filled, reading the blocks
    fn source_row(&self, programs: &[SharedProgram]) -> Result<Row> {
        let empty = Row::new();
        let mut vm = ExprVM::new();
        let exec = self
            .exec_over(&empty, &self.base)
            .with_subquery_executor(self);
        let values = programs
            .iter()
            .map(|program| vm.execute(program, &exec))
            .collect::<Result<Vec<_>>>()?;
        Ok(Row::from_values(values))
    }

    /// The rows of `function`, whose arguments are `programs`, made as they
    /// are read, as the statement's WHERE and `first` let its read cut them
    fn function_rows(
        &self,
        function: &FunctionTableSource,
        programs: &[SharedProgram],
        where_clause: Option<&Expression>,
        first: Option<usize>,
        ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        // Computed only where the WHERE lets the function give a row
        let arguments = || self.source_row(programs).map(Row::into_values);
        let (rows, _) =
            self.executor
                .tvf_rows(function, Some(&arguments), where_clause, first, ctx)?;
        Ok(rows)
    }

    /// The WHERE's run slots whose value failed in this run
    fn slot_failures(&self) -> &[(usize, Error)] {
        self.failed_slots.as_deref().map_or(&[], SmallVec::as_slice)
    }

    /// A context of this run over `row`, reading `params`: the statement's
    /// or a block's, its slots numbered as the statement's
    fn exec_over<'s>(&'s self, row: &'s Row, params: &'s [Value]) -> ExecuteContext<'s> {
        ExecuteContext::new(row)
            .with_run(params, self.transaction_id, None)
            .with_failed(self.slot_failures())
    }

    /// Whether `row` passes `condition`, a program over the statement's row
    /// The rows of `scan` that `bound` passes, each row read charged against
    /// the deadline; as many rows as the parallel filter takes are judged on
    /// the thread pool, as the general path judges them
    fn drain(&self, mut scan: Box<dyn Scanner>, bound: Option<SharedProgram>) -> Result<RowVec> {
        let mut rows = RowVec::with_capacity(scan.estimated_count().unwrap_or(64));
        while scan.next() {
            self.ctx.charge(DeadlineSite::Scan, 1)?;
            rows.push((scan.current_row_id(), scan.take_row()));
        }
        if let Some(err) = scan.err() {
            return Err(err.clone());
        }
        if let Some(bound) = bound {
            self.judge(&mut rows, &bound, None)?;
        }
        Ok(rows)
    }

    /// Keeps the rows of `rows` that `bound` passes, in order, or moves them
    /// onto `onto`, leaving `rows` an empty buffer; as many rows as the
    /// parallel filter takes are judged on the thread pool, as the general
    /// path judges them
    fn judge(
        &self,
        rows: &mut RowVec,
        bound: &SharedProgram,
        onto: Option<&mut RowVec>,
    ) -> Result<()> {
        // A filter on the pool reads no failed slot, so a run with one judges here
        #[cfg(feature = "parallel")]
        if self.failed_slots.is_none()
            && super::parallel::ParallelConfig::default().should_parallel_filter(rows.len())
        {
            let mut filter = RowFilter::from_program(bound.clone()).with_context(&self.ctx);
            // The values the run computed once sit past the statement's own
            if self.base.len() > self.ctx.params().len() {
                filter = filter.with_params(CompactArc::new(self.base.clone()));
            }
            ScanPath::ParallelFilter.taken();
            if let Some(out) = onto {
                return super::parallel::filter_onto(rows, &filter, out);
            }
            let mut kept = Vec::new();
            super::parallel::filter_onto(rows, &filter, &mut kept)?;
            std::mem::replace(rows, RowVec::from_vec(kept)).into_vec();
            return Ok(());
        }
        let mut vm = ExprVM::new();
        let mut failed = None;
        // No row is judged after the first error
        rows.retain(|(_, row)| {
            failed.is_none()
                && match self.matches(&mut vm, bound, row) {
                    Ok(keep) => keep,
                    Err(e) => {
                        failed = Some(e);
                        false
                    }
                }
        });
        if let Some(e) = failed {
            return Err(e);
        }
        if let Some(out) = onto {
            out.append(rows);
        }
        Ok(())
    }

    /// Hand `each` every row of `rows`, a scan's each charged against the
    /// deadline
    fn each_row(
        &self,
        rows: &mut SortInput<'_>,
        each: &mut dyn FnMut(i64, &Row) -> Result<()>,
    ) -> Result<()> {
        let scan = match rows {
            SortInput::Rows(rows) => {
                return rows.iter().try_for_each(|(id, row)| {
                    self.ctx.charge(DeadlineSite::Sort, 1)?;
                    each(*id, row)
                })
            }
            SortInput::Scan(scan) => scan,
        };
        while scan.next() {
            self.ctx.charge(DeadlineSite::Scan, 1)?;
            each(scan.current_row_id(), scan.row())?;
        }
        match scan.err() {
            Some(err) => Err(err.clone()),
            None => Ok(()),
        }
    }

    fn matches(&self, vm: &mut ExprVM, condition: &SharedProgram, row: &Row) -> Result<bool> {
        let exec = self.exec_over(row, &self.base).with_subquery_executor(self);
        vm.execute_bool_checked(condition, &exec)
    }

    /// Whether `row` passes `program`, see [`Self::passes`]. Out of line: a
    /// scan loop that builds the context costs a point query its codegen
    #[inline(never)]
    fn row_passes(&self, vm: &mut ExprVM, program: &WhereProgram, row: &Row) -> Result<bool> {
        let exec = self.exec_over(row, &self.base).with_subquery_executor(self);
        self.passes(vm, program, &exec)
    }

    /// Whether the row of `exec` passes `program`, one of a WHERE's, bound
    /// to what the run knows once a row asks it, unless binding cannot
    /// shrink it
    fn passes(
        &self,
        vm: &mut ExprVM,
        program: &WhereProgram,
        exec: &ExecuteContext,
    ) -> Result<bool> {
        if !program.binds {
            return vm.execute_bool_checked(&program.program, exec);
        }
        let cell = &self.where_bound.get_or_init(Box::default)[program.rest as usize];
        let bound = cell.get_or_init(|| RefCell::new(self.bind(&program.program)));
        match bound.try_borrow_mut() {
            Ok(mut bound) if CompactArc::ptr_eq(&bound.source, &program.program) => {
                vm.execute_bool_checked(self.current(&mut bound), exec)
            }
            _ => vm.execute_bool_checked(&program.program, exec),
        }
    }

    /// The subquery's pushed comparisons for this call, None when there
    /// are none or one value is not one the scan can compare by
    fn bind_pushdown(&self, index: usize, params: &[Value]) -> bool {
        let sq = &self.prepared.subqueries[index];
        if sq.pushdown.is_empty() {
            return false;
        }
        let values: Option<Vec<Value>> = sq.pushdown.iter().map(|c| c.value(params)).collect();
        match values {
            Some(values) => {
                BoundPushdown::bind(
                    &sq.pushdown,
                    &mut self.blocks[index].bound.borrow_mut(),
                    values,
                );
                true
            }
            None => false,
        }
    }

    /// The scan `where_`'s conjuncts without a subquery and the `extra`
    /// ones narrow, and its set conjuncts once their members are read, the
    /// `narrowed` one too when given, with whether it takes the whole
    /// WHERE; None when it proves no row passes
    fn where_scan(
        &self,
        where_: &PreparedWhere,
        extra: Option<&Expression>,
        narrowed: Option<SetSlot>,
        table: &dyn Table,
        ctx: &ExecutionContext,
    ) -> Result<Option<WhereScan>> {
        let both;
        let pushdown = match (&where_.pushdown, extra) {
            (Some(own), Some(extra)) => {
                both = conjunction(vec![own.clone(), extra.clone()]);
                both.as_ref()
            }
            (own, extra) => own.as_ref().or(extra),
        };
        let prepared = match (&where_.push, extra) {
            (Some(push), None) => push.storage(&self.base),
            _ => None,
        };
        #[cfg(feature = "test-failpoints")]
        if prepared.is_none() && pushdown.is_some() {
            crate::test_failpoints::where_pushdown_converted();
        }
        let (mut storage_expr, residual) = match (prepared, pushdown) {
            // A failed slot holds NULL, which no scan may compare with
            _ if self.failed_slots.is_some() => (None, true),
            (Some(expr), _) => (Some(expr), false),
            (None, Some(pushdown)) if self.prepared.run_slots.is_empty() => {
                match where_.converted.as_ref().filter(|_| extra.is_none()) {
                    Some(converted) => {
                        let (expr, residual) = converted.get_or_init(|| {
                            pushdown::try_pushdown(pushdown, table.schema(), Some(ctx))
                        });
                        (expr.as_ref().map(|expr| expr.clone_box()), *residual)
                    }
                    None => pushdown::try_pushdown(pushdown, table.schema(), Some(ctx)),
                }
            }
            (None, Some(pushdown)) => {
                let mut run_ctx = ctx.clone();
                run_ctx.set_params(self.base.clone());
                pushdown::try_pushdown(pushdown, table.schema(), Some(&run_ctx))
            }
            (None, None) => (None, true),
        };
        // The conjuncts the scan takes whole, of the WHERE's
        let static_whole = where_.pushdown.is_none() || (storage_expr.is_some() && !residual);
        let extra_whole = extra.is_none() || (storage_expr.is_some() && !residual);
        let mut taken = if where_.pushdown.is_some() && static_whole {
            where_.pushed
        } else {
            0
        };
        if !where_.sets.is_empty() || narrowed.is_some() {
            let slots = where_.sets.iter().chain(narrowed.as_ref());
            match self.with_sets(slots, storage_expr.take(), &mut taken, table, ctx)? {
                Some(expr) => storage_expr = expr,
                None => return Ok(None),
            }
        }
        if let Some(expr) = &storage_expr
            && self
                .executor
                .get_query_planner()
                .can_prune_entire_scan(table, expr.as_ref())
        {
            return Ok(None);
        }
        // The scan took the whole WHERE: its rows need no second look
        let scanned_whole = static_whole && taken == where_.conjuncts;
        // The scan took the pushed conjuncts: its rows need the others only
        let rest = match where_.pushdown.is_some() && static_whole {
            true => WhereRest::Scanned,
            false => WhereRest::Whole,
        };
        Ok(Some((storage_expr, scanned_whole, extra_whole, rest)))
    }

    /// `storage_expr` with the filters the set conjuncts of `slots` make
    /// for this run, each one the scan takes counted in `taken`; None when
    /// one keeps no row
    fn with_sets<'s>(
        &self,
        slots: impl Iterator<Item = &'s SetSlot>,
        storage_expr: Option<Box<dyn StorageExpr>>,
        taken: &mut usize,
        table: &dyn Table,
        ctx: &ExecutionContext,
    ) -> Result<Option<Option<Box<dyn StorageExpr>>>> {
        let mut filters: SmallVec<[Box<dyn StorageExpr>; 2]> = storage_expr.into_iter().collect();
        for slot in slots {
            let scan = self.set_scan(slot, table, ctx)?;
            #[cfg(feature = "test-failpoints")]
            if !matches!(scan, SetScan::Program) {
                crate::test_failpoints::prepared_strategy_ran(
                    crate::test_failpoints::PreparedStrategy::ScanTakesMembers,
                );
            }
            match scan {
                SetScan::Filter(filter) => {
                    filters.push(filter);
                    *taken += 1;
                }
                SetScan::Every => *taken += 1,
                SetScan::None => return Ok(None),
                SetScan::Program => {}
            }
        }
        Ok(Some(match filters.len() {
            0 | 1 => filters.pop(),
            _ => Some(Box::new(AndExpr::new(filters.into_vec()))),
        }))
    }

    /// What `slot`'s members make of its conjunct for this run, read now,
    /// before the scan: by the three-valued rule, an UNKNOWN keeps no row
    fn set_scan(
        &self,
        slot: &SetSlot,
        table: &dyn Table,
        ctx: &ExecutionContext,
    ) -> Result<SetScan> {
        let index = slot.id as usize;
        // An error reading the members, or one a member raised, belongs to
        // the row that needs the answer: the program asks the block then
        let empty = Row::new();
        let read = self.read_member_set(index, &ExecuteContext::new(&empty), self.holes);
        if read.is_err() {
            return Ok(SetScan::Program);
        }
        let Some(BlockAnswer::Members(set)) = self.blocks[index].members.get() else {
            return Ok(SetScan::Program);
        };
        if set.failed.is_some() {
            return Ok(SetScan::Program);
        }
        let schema = table.schema();
        let column = || schema.columns[slot.column].name_lower.clone();
        let scan = pushdown::PushdownContext::new(schema, Some(ctx));
        let filter = |filter: Option<Box<dyn StorageExpr>>| match filter {
            Some(filter) => SetScan::Filter(filter),
            None => SetScan::Program,
        };
        let float_column = schema.columns[slot.column].data_type == DataType::Float;
        let list = |values: &mut dyn Iterator<Item = Value>, negated: bool| {
            match pushdown::in_list_filter(column(), values, negated, &scan) {
                Some(list) if list.tests_cheaply(float_column) => SetScan::Filter(Box::new(list)),
                _ => SetScan::Program,
            }
        };
        Ok(match &set.set {
            // A key's set is a correlated block's, which no scan takes, and
            // a row's is tested against no column
            MemberSet::In(_) | MemberSet::Rows(_) => SetScan::Program,
            MemberSet::SharedIn(set_of) => {
                let members = set_of.members();
                let mut values = members.iter().filter(|v| !v.is_null()).cloned();
                match (slot.negated, set_of.has_null()) {
                    // Over no member NOT IN holds for every value, NULL too
                    (true, _) if members.is_empty() => SetScan::Every,
                    (true, true) => SetScan::None,
                    (false, _) if members.iter().all(Value::is_null) => SetScan::None,
                    (negated, _) => list(&mut values, negated),
                }
            }
            MemberSet::Quantified(quantified) => {
                let (op, all, values, has_null) = quantified.parts();
                match (op, all) {
                    // Over no member ALL holds for every value and ANY for none
                    _ if values.is_empty() && !has_null => match all {
                        true => SetScan::Every,
                        false => SetScan::None,
                    },
                    _ if values.is_empty() || (all && has_null) => SetScan::None,
                    (CompareOp::Eq, false) => list(&mut values.iter().cloned(), false),
                    (CompareOp::Ne, true) => list(&mut values.iter().cloned(), true),
                    _ => filter(pushdown::quantified_filter(
                        SmartString::new(&schema.columns[slot.column].name_lower),
                        op,
                        all,
                        values,
                        &scan,
                    )),
                }
            }
        })
    }

    /// The rows of `table` an ORDER BY of `column` keeps past `offset`, at
    /// most `limit`, read in order by `read`, the table's top-k scan when
    /// the walk declines. None when the scan does not take the whole WHERE
    /// or the table cannot read them in order
    #[allow(clippy::too_many_arguments)]
    fn ordered_rows(
        &self,
        where_: &PreparedWhere,
        read: OrderedRead,
        table: &dyn Table,
        ctx: &ExecutionContext,
        (column, ascending, nulls_first): (&str, bool, Option<bool>),
        limit: usize,
        offset: usize,
    ) -> Result<Option<RowVec>> {
        let Some((storage_expr, scanned_whole, ..)) =
            self.where_scan(where_, None, None, table, ctx)?
        else {
            return Ok(Some(RowVec::new()));
        };
        if !scanned_whole {
            return Ok(None);
        }
        let walked = match read {
            OrderedRead::Index => {
                let nulls_first = crate::core::value::nulls_first(ascending, nulls_first);
                table.collect_rows_ordered_by_index(
                    column,
                    ascending,
                    nulls_first,
                    limit,
                    offset,
                    None,
                    ctx.deadline_of_call(),
                )?
            }
            OrderedRead::Keyset => match keyset_start(table.schema(), storage_expr.as_deref()) {
                Some(Some(start)) => {
                    let deadline = ctx.deadline_of_call();
                    let rows =
                        table.collect_rows_pk_keyset(None, Some(start), true, limit, deadline)?;
                    // A read whose last charge read no clock is checked once more
                    ctx.check_deadline()?;
                    rows
                }
                Some(None) => Some(RowVec::new()),
                None => None,
            },
            OrderedRead::TopK | OrderedRead::IndexKeys => None,
        };
        if walked.is_some() {
            match read {
                OrderedRead::Index => super::result::OrderLimitPath::PreparedIndexOrdered.taken(),
                _ => super::result::OrderLimitPath::PreparedKeyset.taken(),
            }
            return Ok(walked);
        }
        // A transaction's own rows and a FLOAT key are in no index the read walks
        let float = (table.schema().columns.iter())
            .any(|c| c.data_type == DataType::Float && eq_names(&c.name, column));
        let walk = storage_expr
            .as_deref()
            .filter(|_| !float && !table.has_local_changes())
            .and_then(|expr| table.top_k_walk(expr, column));
        let rows = table.scan_top_k(
            walk.as_ref(),
            false,
            storage_expr.as_deref(),
            column,
            ascending,
            crate::core::value::nulls_first(ascending, nulls_first),
            limit,
            offset,
            where_.needed.as_deref(),
            ctx.deadline_of_call(),
        )?;
        // A read whose last charge read no clock is checked once more
        ctx.check_deadline()?;
        if rows.is_some() {
            super::result::OrderLimitPath::PreparedTopK.taken();
        }
        Ok(rows)
    }

    /// The rows of `table` an ORDER BY of several columns in one direction
    /// keeps past `offset`, at most `limit`, read by walking the index they
    /// lead. None when the table declines the walk, which leaves them to the
    /// statement's sort
    fn keys_ordered_rows(
        &self,
        where_: &PreparedWhere,
        table: &dyn Table,
        ctx: &ExecutionContext,
        stmt: &SelectStatement,
        limit: usize,
        offset: usize,
    ) -> Result<Option<RowVec>> {
        let Some((keys, ascending)) = Executor::ordered_read_keys(stmt) else {
            return Ok(None);
        };
        let Some((storage_expr, scanned_whole, ..)) =
            self.where_scan(where_, None, None, table, ctx)?
        else {
            return Ok(Some(RowVec::new()));
        };
        if !scanned_whole || storage_expr.is_some() {
            return Ok(None);
        }
        let keys: SmallVec<[(&str, bool); 4]> = keys
            .iter()
            .map(|&(column, nulls)| (column, crate::core::value::nulls_first(ascending, nulls)))
            .collect();
        let rows = table.collect_rows_ordered_by_index_keys(
            &keys,
            ascending,
            (limit, offset),
            ctx.deadline_of_call(),
        )?;
        ctx.check_deadline()?;
        if rows.is_some() {
            super::result::OrderLimitPath::PreparedIndexKeys.taken();
        }
        Ok(rows)
    }

    /// The `k` rows of `table` nearest the query vector of the distance
    /// `read` names, in no order the output keeps: the statement's sort
    /// orders them. None when the query value is no vector, or the HNSW
    /// index cannot answer in this run: the graph is not the view the
    /// statement reads, or it gave fewer rows the WHERE passes than `k`
    fn nearest_rows(
        &self,
        (where_, chosen): (&PreparedWhere, Option<&ScanChoice>),
        read: &NearestRead,
        table: &dyn Table,
        ctx: &ExecutionContext,
        k: usize,
    ) -> Result<Option<RowVec>> {
        // A parameter is read from the run's buffer, which also holds the run
        // slots: an uncorrelated block's value is one, filled before the rows
        let given = match &read.query {
            Expression::Parameter(param) => parameter_slot(param)
                .ok()
                .and_then(|at| self.base.get(at as usize).cloned()),
            query => super::expression::evaluate_once(query, Some(ctx)).ok(),
        };
        let query = match given {
            Some(Value::Text(text)) => match crate::core::value::parse_vector_str(&text) {
                Some(floats) => Value::vector(floats),
                None => return Ok(None),
            },
            Some(value) => value,
            None => return Ok(None),
        };
        let Value::Extension(data) = &query else {
            return Ok(None);
        };
        if data.first() != Some(&(DataType::Vector as u8)) {
            return Ok(None);
        }
        let Some((column, _)) = table.schema().find_column(&read.column) else {
            return Ok(None);
        };
        let mut vm = ExprVM::new();
        let nearest = match read.hnsw {
            true => {
                let Some(index) = table.get_index_on_column(&read.column).filter(|index| {
                    index.index_type() == crate::core::IndexType::Hnsw
                        && index.hnsw_distance_metric() == Some(read.hnsw_metric())
                }) else {
                    return Ok(None);
                };
                // The graph is the committed table now: an older snapshot, a
                // commit publishing or the transaction's own rows make it
                // the wrong view, and the scan answers
                let Some(epoch) = table.index_view_epoch() else {
                    return Ok(None);
                };
                // A WHERE leaves some of the nearest out: more are asked for
                let asked = match where_.conjuncts {
                    0 => k,
                    _ => k.saturating_mul(4),
                };
                let ef_search = asked
                    .saturating_mul(2)
                    .max(index.default_ef_search().unwrap_or(64));
                let Some(found) = index.search_nearest(&query, asked, ef_search) else {
                    return Ok(None);
                };
                // The graph holds no NULL vector: fewer answers than asked
                // for leave the rest of the order to the rows
                if found.len() < k {
                    return Ok(None);
                }
                let ids: Vec<i64> = found.iter().map(|&(id, _)| id).collect();
                let fetched = table.collect_rows_by_ids(&ids)?;
                let mut rows = crate::common::I64Map::with_capacity(fetched.len());
                for (id, row) in fetched {
                    rows.insert(id, row);
                }
                // A commit between the search and the fetch may have moved a
                // vector: the order and the rows would disagree
                if table.index_view_epoch() != Some(epoch) {
                    return Ok(None);
                }
                let mut nearest = RowVec::with_capacity(k);
                for (id, _) in found {
                    if nearest.len() == k {
                        break;
                    }
                    let Some(row) = rows.remove(id) else {
                        continue;
                    };
                    let row = match where_.widen {
                        true => widened(row, id),
                        false => row,
                    };
                    let exec = self
                        .exec_over(&row, &self.base)
                        .with_subquery_executor(self);
                    if self.passes(&mut vm, &where_.whole, &exec)? {
                        nearest.push((id, row));
                    }
                }
                if nearest.len() < k {
                    return Ok(None);
                }
                #[cfg(feature = "test-failpoints")]
                crate::test_failpoints::nearest_index_answered();
                nearest
            }
            false => {
                let mut passing = RowVec::new();
                let keep = |id: i64, _: u64, row: Row| {
                    passing.push((id, row));
                    true
                };
                let rows = match self.passing_rows(
                    (where_, chosen),
                    None,
                    table,
                    ctx,
                    None,
                    (Take::Collected, false),
                    keep,
                )? {
                    Passing::Pruned | Passing::Read => passing,
                    Passing::Answers(answers) => answers,
                    Passing::Scan(scan) => self.drain(scan, None)?,
                    Passing::Filtered(scan, bound) => self.drain(scan, Some(bound))?,
                };
                let config = super::parallel::ParallelConfig::default();
                super::parallel::parallel_topn_vector_search(
                    rows,
                    column,
                    &data[1..],
                    k,
                    read.metric,
                    &config,
                )
                .into_iter()
                .map(|(id, row, _)| (id, row))
                .collect()
            }
        };
        // A read that checks for no deadline is the statement's all the same
        ctx.check_deadline()?;
        super::result::OrderLimitPath::VectorSearch.taken();
        Ok(Some(nearest))
    }

    /// Hand `keep` each row of `table` that passes `where_`, with its row
    /// id and the count of rows read so far, until `keep` says stop: the
    /// rows its narrowing names, or a scan the conjuncts without a subquery
    /// narrow. With a `target` and a scan that takes the whole WHERE, the
    /// scan's own answers up to it instead. The scan takes the `extra`
    /// conditions too, which `keep` still judges; as `take` asks, a scan
    /// that takes them and the WHERE whole is handed back instead. The scan
    /// reads as the plan's `chosen` scan, or as the table chooses; one
    /// handed back to a reader that may stop early, `first_rows`, may read
    /// an index's rows as they are asked for
    #[allow(clippy::too_many_arguments)]
    fn passing_rows(
        &self,
        (where_, chosen): (&PreparedWhere, Option<&ScanChoice>),
        extra: Option<&Expression>,
        table: &dyn Table,
        ctx: &ExecutionContext,
        target: Option<usize>,
        (take, first_rows): (Take, bool),
        mut keep: impl FnMut(i64, u64, Row) -> bool,
    ) -> Result<Passing> {
        let stream = take != Take::Kept;
        let Some((mut storage_expr, mut scanned_whole, mut extra_whole, mut rest)) =
            self.where_scan(where_, extra, None, table, ctx)?
        else {
            return Ok(Passing::Pruned);
        };
        if target == Some(0) {
            return Ok(Passing::Read);
        }
        let mut vm = ExprVM::new();
        let mut scanned = 0u64;
        // The rows the statement reads: the ones its narrowing names, which
        // the conjuncts the scan would take still judge; the scan's answers
        // up to the LIMIT when it takes the whole WHERE, which are the rows;
        // or the scan, which takes the narrowing's own set when it declined
        let (mut listed, mut scanner, judged, passed) =
            match self.narrowed_rows(where_.narrowing, table, target)? {
                Some((candidates, settled)) => {
                    // A named row needs no second look at the narrowing,
                    // nor at the pushed conjuncts the scan's filter took
                    rest = match (settled, rest) {
                        (true, WhereRest::Scanned) => WhereRest::NarrowedScanned,
                        (true, _) => WhereRest::Narrowed,
                        (false, _) => WhereRest::Whole,
                    };
                    let whole = where_.narrowing.is_some_and(|n| n.whole);
                    (Some(candidates.into_iter()), None, true, settled && whole)
                }
                None => 'read: {
                    if let Some(slot) = where_.narrowing_set {
                        let Some(scan) = self.where_scan(where_, extra, Some(slot), table, ctx)?
                        else {
                            return Ok(Passing::Pruned);
                        };
                        (storage_expr, scanned_whole, extra_whole, rest) = scan;
                    }
                    let filter = storage_expr.as_deref();
                    // The row ids the WHERE names are read by those ids; a
                    // failed slot's error is the rows' to raise, which a scan reads
                    let ids = where_
                        .ids
                        .as_deref()
                        .filter(|_| self.failed_slots.is_none());
                    if let Some(ids) = ids.and_then(|keys| self.slot_ids(keys)) {
                        let deadline = ctx.deadline_of_call();
                        let rows = match filter {
                            Some(filter) => table.fetch_rows_by_ids(&ids, filter, deadline)?,
                            None => table.fetch_rows_by_ids(
                                &ids,
                                &ConstBoolExpr::true_expr(),
                                deadline,
                            )?,
                        };
                        KeyReadPath::RowIds.taken();
                        #[cfg(feature = "test-failpoints")]
                        crate::test_failpoints::scan_access_taken(&ScanAccess::Index(
                            &crate::storage::mvcc::index_plan::IndexPlan::Key,
                        ));
                        break 'read (Some(rows.into_iter()), None, true, false);
                    }
                    // An index reads the values a failed slot does not have
                    let scan = chosen.filter(|_| self.failed_slots.is_none());
                    // A planned scan reads an IN list's members by keys
                    // where the table can, an index or not
                    if scan.is_some() {
                        let enough = target.filter(|_| scanned_whole);
                        let deadline = ctx.deadline_of_call();
                        let read = member_rows(table, filter, target.is_some(), enough, deadline)?;
                        if let Some(rows) = read {
                            break 'read (Some(rows.into_iter()), None, true, scanned_whole);
                        }
                    }
                    // A read the plan did not choose, or chose over another
                    // table's store, is chosen here by the same rule; a
                    // widened row is read below, where its id is in hand
                    let limited = target.filter(|_| scanned_whole && !where_.widen);
                    let decided;
                    let access = match scan.and_then(|scan| scan.access(table, limited.is_some())) {
                        Some(access) => access,
                        None => {
                            decided = filter.and_then(|filter| match limited {
                                Some(_) => table.limited_index_plan(filter),
                                None => table.index_plan(filter),
                            });
                            decided.as_ref().map_or(ScanAccess::Seq, ScanAccess::Index)
                        }
                    };
                    #[cfg(feature = "test-failpoints")]
                    crate::test_failpoints::scan_access_taken(&access);
                    match limited {
                        Some(target) => {
                            let answers = table.collect_access_rows_with_limit_unordered(
                                access,
                                filter,
                                target,
                                0,
                                ctx.deadline_of_call(),
                            )?;
                            // A read whose last charge read no clock is checked once more
                            ctx.check_deadline()?;
                            return Ok(Passing::Answers(answers));
                        }
                        None => {
                            let needed = where_
                                .needed
                                .as_deref()
                                .filter(|_| extra.is_none() && table.narrows_scans());
                            if take == Take::Collected
                                && scanned_whole
                                && extra_whole
                                && needed.is_none()
                                && !where_.widen
                            {
                                let deadline = ctx.deadline_of_call();
                                let rows = table.collect_access_rows(access, filter, deadline)?;
                                // A read whose last charge read no clock is checked once more
                                ctx.check_deadline()?;
                                return Ok(Passing::Answers(rows));
                            }
                            let all: Vec<usize> = (0..table.schema().columns.len()).collect();
                            let deadline = ctx.deadline_of_call();
                            let stream = stream && !where_.widen;
                            let scan = match first_rows && stream {
                                true => table
                                    .scan_access_streamed(access, &all, needed, filter, deadline)?,
                                false => {
                                    table.scan_access(access, &all, needed, filter, deadline)?
                                }
                            };
                            if stream && scanned_whole && extra_whole {
                                return Ok(Passing::Scan(scan));
                            }
                            if stream
                                && extra_whole
                                && let Some(bound) = self.bound_program(&where_.rest(rest).program)
                            {
                                return Ok(Passing::Filtered(scan, bound));
                            }
                            (None, Some(scan), false, scanned_whole)
                        }
                    }
                }
            };
        let chosen = where_.rest(rest);
        loop {
            let (id, row) = match (&mut listed, &mut scanner) {
                (Some(listed), _) => match listed.next() {
                    Some(entry) => entry,
                    None => break,
                },
                (None, Some(scanner)) => match scanner.next() {
                    true => (scanner.current_row_id(), scanner.take_row()),
                    false => break,
                },
                (None, None) => break,
            };
            let row = match where_.widen {
                true => widened(row, id),
                false => row,
            };
            scanned += 1;
            ctx.charge(DeadlineSite::Scan, 1)?;
            // One that fails to evaluate leaves the answer to the WHERE
            let taken = match storage_expr
                .as_ref()
                .filter(|_| judged)
                .map(|e| e.evaluate(&row))
            {
                Some(Ok(false)) => continue,
                Some(Err(_)) => false,
                Some(Ok(true)) | None => true,
            };
            let asked = if taken { chosen } else { &where_.whole };
            if ((passed && taken) || self.row_passes(&mut vm, asked, &row)?)
                && !keep(id, scanned, row)
            {
                break;
            }
        }
        if let Some(err) = scanner.as_ref().and_then(|scanner| scanner.err()) {
            return Err(err.clone());
        }
        // A read that checks for no deadline is the statement's all the same
        ctx.check_deadline()?;
        Ok(Passing::Read)
    }

    /// The row ids `keys` name in this run, ascending and once each, a NULL
    /// naming none; None when one is no integer, which a scan then judges
    fn slot_ids(&self, keys: &[PreparedValue]) -> Option<Vec<i64>> {
        let mut ids = Vec::with_capacity(keys.len());
        for key in keys {
            let value = match key {
                PreparedValue::Const(value) => value.clone(),
                PreparedValue::Slot(slot) => self.base.get(*slot)?.clone(),
            };
            match coerce_constant(Some(DataType::Integer), value)? {
                Value::Integer(id) => ids.push(id),
                value if value.is_null() => {}
                _ => return None,
            }
        }
        ids.sort_unstable();
        ids.dedup();
        Some(ids)
    }

    /// Whether a source's stream is read as a table's scan, for a caller
    /// that takes its rows as they come: with the WHERE bound to the run
    /// when `filtered`; None when each row is handed to a `keep`
    fn source_scan(
        &self,
        where_: &PreparedWhere,
        filtered: bool,
        take: Take,
    ) -> Option<Option<SharedProgram>> {
        let plain =
            where_.sets.is_empty() && where_.narrowing_set.is_none() && self.failed_slots.is_none();
        if take == Take::Kept || !plain {
            return None;
        }
        match filtered {
            true => self.bound_program(&where_.whole.program).map(Some),
            false => Some(None),
        }
    }

    /// Hand `keep` each of `rows` that passes `where_`, with the count of
    /// rows read so far, until `keep` says stop; a borrowed row is copied
    /// only when it passes. The set conjuncts test the members read before
    /// the first row, as a table's scan does. Inlined into a caller as large
    /// as `execute_prepared_select`, its loop costs more per row
    #[inline(never)]
    fn rows_passing<R: SourceRow>(
        &self,
        where_: &PreparedWhere,
        rows: impl IntoIterator<Item = Result<(i64, R)>>,
        ctx: &ExecutionContext,
        target: Option<usize>,
        mut keep: impl FnMut(i64, u64, Row) -> bool,
    ) -> Result<Passing> {
        if target == Some(0) {
            return Ok(Passing::Read);
        }
        let mut vm = ExprVM::new();
        let mut program = None;
        for (scanned, read) in (1u64..).zip(rows) {
            ctx.charge(DeadlineSite::Scan, 1)?;
            let (id, row) = read?;
            // Rows read in no table are narrowed by no key: the narrowing's
            // set is a set conjunct like the others
            let bound = program.get_or_insert_with(|| {
                let slots: SmallVec<[SetSlot; 2]> = where_
                    .sets
                    .iter()
                    .copied()
                    .chain(where_.narrowing_set)
                    .collect();
                self.with_bound_sets(&where_.whole.program, &slots)
            });
            if self.matches(&mut vm, self.current(bound), row.row())?
                && !keep(id, scanned, row.into_row())
            {
                break;
            }
        }
        ctx.check_deadline()?;
        Ok(Passing::Read)
    }

    /// The statement's rows its narrowing EXISTS may pass, read by the keys
    /// of the block's keyed set when the run takes it, and whether each
    /// passes the narrowing's conjunct without asking it: no key holds an
    /// error; None to scan
    fn narrowed_rows(
        &self,
        narrowing: Option<Narrowing>,
        table: &dyn Table,
        target: Option<usize>,
    ) -> Result<Option<(RowVec, bool)>> {
        let Some(Narrowing {
            id,
            column,
            whole,
            negated,
            members,
        }) = narrowing
        else {
            return Ok(None);
        };
        let index = id as usize;
        let sq = &self.prepared.subqueries[index];
        if members {
            let rows = self.rows_by_members(table, index, column, whole, negated, target)?;
            #[cfg(feature = "test-failpoints")]
            if rows.is_some() {
                crate::test_failpoints::prepared_rows_narrowed_by_keys(negated);
            }
            return Ok(rows);
        }
        let Answer::Exists(existence) = &sq.answer else {
            return Ok(None);
        };
        let Some(plan) = existence.keyed.as_ref().filter(|plan| !plan.checked) else {
            return Ok(None);
        };
        if !self.keyed_run_choice(index, plan) {
            return Ok(None);
        }
        // Over no row: the holes besides the keys read none
        {
            self.filled(index);
            let mut vm = self.blocks[index].vm.borrow_mut();
            let mut params = self.blocks[index].buffer.borrow_mut();
            let mut failed = self.blocks[index].failed.borrow_mut();
            failed.clear();
            let empty = Row::new();
            let exec = self.exec_over(&empty, &self.base);
            for (slot, hole) in self.holes_of(index, self.holes) {
                if !plan.keys.iter().any(|(_, key, _)| key == slot) {
                    match hole.value(&mut vm, &empty, &exec) {
                        Ok(value) => params[*slot] = value,
                        Err(e) => {
                            params[*slot] = Value::null_unknown();
                            failed.push((*slot, deferred(e)?));
                        }
                    }
                }
            }
        }
        // An error building the set belongs to the row that needs it
        let Ok(set) = self.keyed_set(index, existence, plan) else {
            return Ok(None);
        };
        let passed = whole && !set.failed;
        // Only rows that pass without the WHERE may stop at the LIMIT
        let enough = target.filter(|_| passed);
        let column = &table.schema().columns[column].name_lower;
        let deadline = self.ctx.deadline_of_call();
        let rows = if negated {
            // A key holding an error is not left out: its rows raise it
            let passing = set
                .outcomes
                .iter()
                .filter(|(_, outcome)| matches!(outcome, ExistsOutcome::Passed))
                .filter_map(|(key, _)| key.first());
            let left_out = &set.left_out;
            Executor::rows_without_members(table, column, left_out, passing, enough, deadline)?
        } else {
            let members = set.outcomes.keys().filter_map(|key| key.first());
            Executor::rows_of_members(table, column, members, target.is_some(), enough, deadline)?
        };
        #[cfg(feature = "test-failpoints")]
        if rows.is_some() {
            crate::test_failpoints::prepared_rows_narrowed_by_keys(negated);
        }
        Ok(rows.map(|rows| (rows, !set.failed)))
    }

    /// What fills the block's slots: the calling site's holes for one of
    /// the statement's own blocks, the block's for a nested one
    fn holes_of<'s>(&'s self, index: usize, site: &'s HoleSet) -> &'s [(usize, Hole)] {
        let sq = &self.prepared.subqueries[index];
        match sq.parent {
            None => site.holes.get(index).map_or(&[], Vec::as_slice),
            Some(_) => &sq.holes,
        }
    }

    /// Count a new fill of block `index`'s buffer
    fn filled(&self, index: usize) {
        let fills = &self.blocks[index].fills;
        fills.set(fills.get() + 1);
    }

    /// The parent's fill a correlated block reading no row of its parent
    /// answers for: one answer holds until the parent is filled again
    fn parent_call(&self, sq: &PreparedSubquery) -> Option<u64> {
        let parent = sq.parent.filter(|_| sq.runs == BlockRuns::PerParentRow)?;
        Some(self.blocks[parent as usize].fills.get())
    }

    /// Block `index`'s answer kept for the parent's fill `call`
    fn answered(&self, index: usize, call: Option<u64>) -> Option<BlockAnswer> {
        let call = call?;
        match self.blocks[index].answered.borrow().as_ref() {
            Some((at, answer)) if *at == call => Some(answer.clone()),
            _ => None,
        }
    }

    /// Keep `answer` as block `index`'s for the parent's fill `call`
    fn answer_call(&self, index: usize, call: Option<u64>, answer: impl FnOnce() -> BlockAnswer) {
        if let Some(call) = call {
            *self.blocks[index].answered.borrow_mut() = Some((call, answer()));
        }
    }

    /// The subquery's parameter buffer for a call from `caller` at `site`:
    /// its parent's values, then its own holes over the caller's row or pair
    fn fill(
        &self,
        index: usize,
        vm: &mut ExprVM,
        caller: &ExecuteContext,
        site: &HoleSet,
    ) -> Result<()> {
        let sq = &self.prepared.subqueries[index];
        self.filled(index);
        let mut params = self.blocks[index].buffer.borrow_mut();
        let mut failed = self.blocks[index].failed.borrow_mut();
        failed.clear();
        if let Some(parent) = sq.parent {
            params.clone_from(&self.blocks[parent as usize].buffer.borrow());
            failed.extend(self.blocks[parent as usize].failed.borrow().iter().cloned());
        }
        // LIMIT 0 without an OFFSET answers no row and computes nothing of
        // the WHERE, as a statement's does
        if let Some(order) = &sq.order
            && self.counts(index, order, vm, &params)? == (Some(0), 0)
        {
            return Ok(());
        }
        let mut hole_ctx = self.exec_over(caller.row, &self.base);
        hole_ctx.row2 = caller.row2;
        for (slot, hole) in self.holes_of(index, site) {
            match hole.value(vm, caller.row, &hole_ctx) {
                Ok(value) => params[*slot] = value,
                Err(e) => {
                    params[*slot] = Value::null_unknown();
                    failed.push((*slot, deferred(e)?));
                }
            }
        }
        // A failed slot its nested blocks read is theirs to raise; a block
        // that aggregates, cuts its rows by a LIMIT or OFFSET or runs as a
        // statement raises its own
        if sq.grouping.is_none()
            && sq.order.is_none()
            && !matches!(sq.answer, Answer::Value(..) | Answer::Statement(..))
        {
            return Ok(());
        }
        match failed.iter().find(|(slot, _)| sq.reads.contains(slot)) {
            Some((_, e)) => Err(e.clone()),
            None => Ok(()),
        }
    }

    /// Whether a candidate passes what the correlation equalities leave of
    /// the WHERE. With a slot failed, each conjunct is asked in turn as the
    /// conjunction asks it, and one that reads the slot raises its error
    fn passes_rest(
        &self,
        sq: &PreparedSubquery,
        vm: &mut ExprVM,
        exec: &ExecuteContext,
        failed: &[(usize, Error)],
    ) -> Result<bool> {
        if failed.is_empty() {
            return match &sq.filter {
                Some(filter) => vm.execute_bool_checked(filter, exec),
                None => Ok(true),
            };
        }
        // The conjunction's own steps: only a FALSE skips what follows it,
        // and each operand meets the ones before as the VM's AND meets
        // them, read as a condition before the next step runs
        let mut acc = Value::Boolean(true);
        for (program, slots) in &sq.rest {
            if matches!(acc, Value::Boolean(false)) {
                break;
            }
            if let Some((_, e)) = failed.iter().find(|(slot, _)| slots.contains(slot)) {
                return Err(e.clone());
            }
            acc = ExprVM::and(&acc, &vm.execute(program, exec)?)?;
        }
        ExprVM::passes(&acc)
    }

    /// Whether an EXISTS block's candidate passes for the buffer filled:
    /// TRUE at the first that does; else the first error a candidate
    /// raised; else FALSE
    fn probe(&self, index: usize) -> Result<bool> {
        self.ctx.charge(DeadlineSite::Block, 1)?;
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::prepared_exists_probed();
        let sq = &self.prepared.subqueries[index];
        if let Some(order) = &sq.order {
            return Ok(!self
                .cut_rows(index, order, None, CutReader::Exists)?
                .is_empty());
        }
        let mut vm = self.blocks[index].vm.borrow_mut();
        let params = self.blocks[index].buffer.borrow();
        let slots_failed = self.blocks[index].failed.borrow();
        // A failed slot holds NULL, which the scan must not compare with
        let pushed = slots_failed.is_empty() && self.bind_pushdown(index, &params);
        let mut scanner = if pushed {
            let bound = self.blocks[index].bound.borrow();
            self.point_or_scan(index, bound.as_ref().map(BoundPushdown::expr))?
        } else {
            self.scan(index, None)?
        };
        let decided = pushed && sq.pushed_whole;
        let mut failed = None;
        while scanner.next() {
            self.ctx.charge(DeadlineSite::Block, 1)?;
            if !decided {
                let exec = self
                    .exec_over(scanner.row(), &params)
                    .with_subquery_executor(self);
                if let Some(candidates) = &sq.candidates
                    && !vm.execute_bool_checked(candidates, &exec)?
                {
                    continue;
                }
                match self.passes_rest(sq, &mut vm, &exec, &slots_failed) {
                    Ok(true) => {}
                    Ok(false) => continue,
                    Err(e) => {
                        failed.get_or_insert(deferred(e)?);
                        continue;
                    }
                }
            }
            return Ok(true);
        }
        if let Some(err) = scanner.err() {
            return Err(err.clone());
        }
        failed.map_or(Ok(false), Err)
    }

    /// Whether this run answers the block by its keyed set: decided on its
    /// first call, by the rule the general path's index nested loop uses,
    /// and taken from the call whose key a probe could not read within budget
    fn takes_keyed_set(&self, index: usize, plan: &KeyedPlan) -> bool {
        let keyed = self.keyed_run_choice(index, plan);
        if keyed || self.probe_within_budget(index, plan) {
            return keyed;
        }
        self.blocks[index].keyed_choice.set(Some(true));
        true
    }

    /// The run's choice so far, made on its first ask with the probes'
    /// budget, without asking it of any call
    fn keyed_run_choice(&self, index: usize, plan: &KeyedPlan) -> bool {
        let block = &self.blocks[index];
        if let Some(keyed) = block.keyed_choice.get() {
            return keyed;
        }
        #[cfg(feature = "test-failpoints")]
        let forced = crate::test_failpoints::forced_exists_strategy();
        #[cfg(not(feature = "test-failpoints"))]
        let forced: Option<bool> = None;
        let mut keyed = match forced {
            Some(keyed) => keyed,
            None => !self.probe_cheaper(index, plan),
        };
        let table = self.tables[index].as_ref().and_then(BlockInput::table);
        if let Some(table) = table.filter(|_| !keyed && forced.is_none() && plan.asks_more()) {
            let budget = self.probe_budget(index, table);
            keyed = budget.is_none();
            *block.probe_left.borrow_mut() = budget;
        }
        block.keyed_choice.set(Some(keyed));
        keyed
    }

    /// The candidates a probing run of a WHERE asking more than its keys may
    /// read: what is left of the budget every run shares over tables
    /// unchanged since it was opened, so repeated probes cost at most the set
    /// they would keep; None when a run before kept that set, now taken
    fn probe_budget(&self, index: usize, table: &dyn Table) -> Option<Arc<AtomicUsize>> {
        let fresh = || Arc::new(AtomicUsize::new(block_plan::probe_budget(table)));
        let sq = &self.prepared.subqueries[index];
        let kept = match &sq.answer {
            Answer::Exists(kept) | Answer::Members(kept, _) if sq.grouping.is_none() => kept,
            // A grouped block's keyed groups are read for one run only
            _ => return Some(fresh()),
        };
        let (origin, key, stamp) = self.kept_origin(kept);
        let Some(stamp) = stamp else {
            return Some(fresh());
        };
        match get_cached_block_answer(&origin, key, &stamp) {
            Some(BlockAnswer::Keyed(set)) => {
                #[cfg(feature = "test-failpoints")]
                crate::test_failpoints::prepared_strategy_ran(
                    crate::test_failpoints::PreparedStrategy::KeyedSet,
                );
                *self.blocks[index].keyed_set.borrow_mut() = Some(set);
                None
            }
            Some(members @ BlockAnswer::KeyedMembers(_)) => {
                #[cfg(feature = "test-failpoints")]
                crate::test_failpoints::prepared_strategy_ran(
                    crate::test_failpoints::PreparedStrategy::KeyedMembers,
                );
                let _ = self.blocks[index].members.set(members);
                None
            }
            Some(BlockAnswer::ProbeBudget(left)) => Some(left),
            _ => {
                let left = fresh();
                cache_block_answer(
                    &origin,
                    key,
                    stamp,
                    BlockAnswer::ProbeBudget(Arc::clone(&left)),
                );
                Some(left)
            }
        }
    }

    /// Whether the call the buffer holds probes within the run's budget,
    /// charged with its lookup and its key's candidates counted before any is
    /// copied, which its probe then reads; a key past it, or one the table
    /// cannot count, leaves the run to the set
    fn probe_within_budget(&self, index: usize, plan: &KeyedPlan) -> bool {
        let block = &self.blocks[index];
        let budget = block.probe_left.borrow();
        let Some(budget) = budget.as_ref() else {
            return true;
        };
        let left = budget.load(Ordering::Relaxed);
        block.counted.set(false);
        // Every call pays its lookup, an empty one too
        let Some(left) = left.checked_sub(block_plan::PROBE_CALL_CANDIDATES) else {
            return false;
        };
        let Some(table) = self.tables[index].as_ref().and_then(BlockInput::table) else {
            return false;
        };
        let (own, slot, _) = plan.keys[0];
        let params = block.buffer.borrow();
        let key = &params[slot];
        let column = &self.prepared.subqueries[index].schema.columns[own];
        // The candidates are the probe's whole read, so an index lookup
        // that could miss an equal row of another kind counts none
        if crosses_inner_key(KeySide::of_kinds(kind::of_type(column.data_type)), key) {
            return false;
        }
        let mut held = block.count_ids.borrow_mut();
        let (ids, scratch) = &mut **held.get_or_insert_with(Box::default);
        // A key that held many rows does not keep their room for every call
        if ids.capacity() > COUNT_IDS_KEPT {
            *ids = Vec::new();
        }
        ids.clear();
        match table.equality_candidates(&column.name, key, left, ids, scratch) {
            Ok(Some(CappedEqual::Copied)) => {
                budget.store(left - ids.len(), Ordering::Relaxed);
                block.counted.set(true);
                true
            }
            _ => false,
        }
    }

    /// Whether the keyed set answers the call the buffer holds: each key
    /// value of a checked plan NULL or of its own column's type
    fn keys_fit(&self, index: usize, plan: &KeyedPlan) -> bool {
        if !plan.checked {
            return true;
        }
        let columns = &self.prepared.subqueries[index].schema.columns;
        let params = self.blocks[index].buffer.borrow();
        plan.keys.iter().all(|(own, slot, _)| {
            let value = &params[*slot];
            value.is_null() || value.data_type() == columns[*own].data_type
        })
    }

    /// The general path's rule for its index nested loop, with the parent
    /// block's rows as the outer rows; only the statement's LIMIT counts
    fn probe_cheaper(&self, index: usize, plan: &KeyedPlan) -> bool {
        let sq = &self.prepared.subqueries[index];
        let parent_rows = match sq.parent {
            // A parent without FROM reads one row
            Some(parent) => Some(
                self.tables[parent as usize]
                    .as_ref()
                    .map_or(1, BlockInput::row_count),
            ),
            None => self.statement_rows.get(),
        };
        // A keyed plan reads a typed column, so its block has a table
        let Some(table) = self.tables[index].as_ref().and_then(BlockInput::table) else {
            return true;
        };
        block_plan::probe_cheaper(
            table,
            &sq.schema.columns[plan.keys[0].0].name,
            self.statement_limit.filter(|_| sq.parent.is_none()),
            parent_rows,
            plan.asks_more(),
        )
    }

    /// The keyed set's answer for the buffer filled: FALSE for a NULL key
    fn keyed_lookup(&self, index: usize, existence: &Kept, plan: &KeyedPlan) -> Result<bool> {
        if self.blocks[index].keyed_set.borrow().is_none() {
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::prepared_strategy_ran(
                crate::test_failpoints::PreparedStrategy::KeyedSet,
            );
            self.keyed_set(index, existence, plan)?;
        }
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::prepared_exists_looked_up();
        let sets = self.blocks[index].keyed_set.borrow();
        let set = sets
            .as_ref()
            .ok_or_else(|| Error::internal("a keyed set not built"))?;
        let params = self.blocks[index].buffer.borrow();
        let outcome = match plan.keys.as_slice() {
            [(_, slot, _)] => {
                let key = &params[*slot];
                if key.is_null() {
                    return Ok(false);
                }
                set.outcomes.get(std::slice::from_ref(key))
            }
            keys => {
                let mut key: SmallVec<[Value; 4]> = SmallVec::with_capacity(keys.len());
                for (_, slot, _) in keys {
                    if params[*slot].is_null() {
                        return Ok(false);
                    }
                    key.push(params[*slot].clone());
                }
                set.outcomes.get(key.as_slice())
            }
        };
        match outcome {
            Some(ExistsOutcome::Passed) => Ok(true),
            Some(ExistsOutcome::Failed(e)) => Err((**e).clone()),
            None => Ok(false),
        }
    }

    /// The block's keyed set, built on first need or taken from a run
    /// before whose stamp still holds
    fn keyed_set(
        &self,
        index: usize,
        existence: &Kept,
        plan: &KeyedPlan,
    ) -> Result<CompactArc<ExistsKeys>> {
        if let Some(set) = self.blocks[index].keyed_set.borrow().as_ref() {
            return Ok(CompactArc::clone(set));
        }
        let answer = self.read_once(index, || {
            self.kept(existence, || {
                self.build_keyed_set(index, plan)
                    .map(|set| BlockAnswer::Keyed(CompactArc::new(set)))
            })
        })?;
        let BlockAnswer::Keyed(set) = answer else {
            return Err(Error::internal("a value kept for a keyed set"));
        };
        *self.blocks[index].keyed_set.borrow_mut() = Some(CompactArc::clone(&set));
        Ok(set)
    }

    /// Every candidate of the block grouped by its key: whether one passed
    /// what the keys leave of the WHERE, or else the first error one raised.
    /// A row with a NULL key is no key's candidate
    fn build_keyed_set(&self, index: usize, plan: &KeyedPlan) -> Result<ExistsKeys> {
        #[cfg(feature = "test-failpoints")]
        {
            crate::test_failpoints::prepared_exists_set_built();
            crate::test_failpoints::inner_table_read_whole();
        }
        let sq = &self.prepared.subqueries[index];
        let mut vm = self.blocks[index].vm.borrow_mut();
        let params = self.blocks[index].buffer.borrow();
        let slots_failed = self.blocks[index].failed.borrow();
        let values: Option<Vec<Value>> = plan.pushdown.iter().map(|c| c.value(&params)).collect();
        let mut bound = None;
        if let Some(values) =
            values.filter(|_| !plan.pushdown.is_empty() && slots_failed.is_empty())
        {
            BoundPushdown::bind(&plan.pushdown, &mut bound, values);
        }
        let mut scanner = self.scan(index, bound.as_ref().map(BoundPushdown::expr))?;
        let decided = sq.filter.is_none() || (bound.is_some() && plan.pushed_whole);
        let mut set = ExistsKeys::default();
        'rows: while scanner.next() {
            self.ctx.charge(DeadlineSite::Block, 1)?;
            let row = scanner.row();
            let mut key: SmallVec<[Value; 1]> = SmallVec::with_capacity(plan.keys.len());
            for (column, _, _) in &plan.keys {
                match row.get(*column) {
                    Some(value) if !value.is_null() => key.push(value.clone()),
                    _ => continue 'rows,
                }
            }
            if matches!(
                set.outcomes.get(key.as_slice()),
                Some(ExistsOutcome::Passed)
            ) {
                continue;
            }
            let outcome = if decided {
                ExistsOutcome::Passed
            } else {
                let exec = self.exec_over(row, &params).with_subquery_executor(self);
                match self.passes_rest(sq, &mut vm, &exec, &slots_failed) {
                    Ok(true) => ExistsOutcome::Passed,
                    Ok(false) => continue,
                    Err(e) => ExistsOutcome::Failed(Box::new(deferred(e)?)),
                }
            };
            match set.outcomes.entry(key) {
                std::collections::hash_map::Entry::Occupied(mut kept) => {
                    if matches!(outcome, ExistsOutcome::Passed) {
                        kept.insert(outcome);
                    }
                }
                std::collections::hash_map::Entry::Vacant(free) => {
                    free.insert(outcome);
                }
            }
        }
        if let Some(err) = scanner.err() {
            return Err(err.clone());
        }
        set.failed = set
            .outcomes
            .values()
            .any(|outcome| matches!(outcome, ExistsOutcome::Failed(_)));
        Ok(set)
    }

    /// The block's answer for this run: kept from a run before when its
    /// stamp still holds, else computed and kept under the stamp taken
    /// before the read, where the run may keep one
    fn kept(
        &self,
        existence: &Kept,
        compute: impl FnOnce() -> Result<BlockAnswer>,
    ) -> Result<BlockAnswer> {
        let (origin, key, stamp) = self.kept_origin(existence);
        if let Some(stamp) = &stamp {
            // A probes' budget is no answer: the set read past it replaces it
            if let Some(answer) = get_cached_block_answer(&origin, key, stamp)
                .filter(|answer| !matches!(answer, BlockAnswer::ProbeBudget(_)))
            {
                return Ok(answer);
            }
        }
        let answer = compute()?;
        if let Some(stamp) = stamp {
            cache_block_answer(&origin, key, stamp, answer.clone());
        }
        Ok(answer)
    }

    /// [`Self::kept`] for value block `index`. A call that reads one row by
    /// a parameter's key computes its answer and keeps none: a key that
    /// changes from run to run misses, and the read costs less than keeping.
    /// A call the key read does not take, as one whose key is no integer, keeps
    fn kept_value(
        &self,
        index: usize,
        sq: &PreparedSubquery,
        existence: &Kept,
        compute: impl FnOnce() -> Result<BlockAnswer>,
    ) -> Result<BlockAnswer> {
        let by_parameter = existence
            .params
            .as_deref()
            .is_none_or(|read| !read.is_empty());
        // The statement's parameters stand in the buffer before its first fill
        let by_key = by_parameter
            && sq.grouping.is_none()
            && sq.order.is_none()
            && (self.point_key(index, sq, &self.blocks[index].buffer.borrow())).is_some();
        match by_key {
            true => compute(),
            false => self.kept(existence, compute),
        }
    }

    /// What the block's answer is kept under across runs, with the stamp
    /// taken now, None where the run keeps none
    fn kept_origin<'k>(
        &'k self,
        existence: &'k Kept,
    ) -> (BlockOrigin<'k>, u64, Option<SubqueryStamp>) {
        let statement = self.statement;
        let keeps = !existence.reads_source
            && Executor::reads_cacheable_rows(statement)
            && !Executor::expression_varies_by_statement(&existence.identity, statement);
        let stamp = if keeps {
            self.executor
                .subquery_cache_stamp(&existence.tables, statement.statement_view())
        } else {
            None
        };
        let origin = BlockOrigin {
            block_key: existence.identity_key,
            scopes: &existence.scopes,
            params: statement.params(),
            read: existence.params.as_deref(),
        };
        let key = origin.key();
        (origin, key, stamp)
    }
}

impl SubqueryExecutor for PreparedRunner<'_> {
    fn rows_asking(&self, rows: usize) {
        self.ask_rows(Some(rows));
    }

    fn execute_scalar(&self, subquery_index: u16, caller: &ExecuteContext) -> Result<Value> {
        self.scalar_at(subquery_index, caller, self.holes)
    }

    fn execute_exists(&self, subquery_index: u16, caller: &ExecuteContext) -> Result<bool> {
        self.exists_answer(subquery_index as usize, caller, self.holes)
    }

    fn execute_in(
        &self,
        subquery_index: u16,
        value: &Value,
        caller: &ExecuteContext,
    ) -> Result<Option<bool>> {
        let tested = std::slice::from_ref(value);
        self.members_answer(subquery_index as usize, tested, caller, self.holes)
    }

    fn execute_quantified(
        &self,
        subquery_index: u16,
        value: &Value,
        _op: CompareOp,
        _all: bool,
        caller: &ExecuteContext,
    ) -> Result<Option<bool>> {
        let tested = std::slice::from_ref(value);
        self.members_answer(subquery_index as usize, tested, caller, self.holes)
    }

    fn execute_row_members(
        &self,
        subquery_index: u16,
        row: &[Value],
        caller: &ExecuteContext,
    ) -> Result<Option<bool>> {
        self.row_members_answer(subquery_index as usize, row, caller, self.holes)
    }

    fn kept_members(&self, subquery_index: u16) -> Option<&KeptMembers> {
        match self.blocks.get(subquery_index as usize)?.members.get()? {
            BlockAnswer::Members(set) => Some(&set.members),
            _ => None,
        }
    }

    fn reads_parent(&self, subquery_index: u16) -> bool {
        self.prepared
            .subqueries
            .get(subquery_index as usize)
            .is_none_or(|sq| !sq.uncorrelated() || sq.parent.is_some())
    }

    fn params(&self) -> Option<&[Value]> {
        Some(&self.base)
    }

    fn failed_slots(&self) -> &[(usize, Error)] {
        self.slot_failures()
    }

    fn window_failure(&self) -> Option<&Error> {
        self.window_failure.as_deref()
    }

    fn bind_members(&self, program: &SharedProgram) -> Option<SharedProgram> {
        self.bound_program(program)
    }
}

/// A run's blocks as one site of a join statement calls them: the run's
/// state, and the holes compiled for the layout of the row the site reads
pub(crate) struct SiteRunner<'r> {
    runner: &'r PreparedRunner<'r>,
    holes: &'r HoleSet,
}

impl<'r> SiteRunner<'r> {
    pub(crate) fn new(runner: &'r PreparedRunner<'r>, holes: &'r HoleSet) -> Self {
        Self { runner, holes }
    }
}

impl SubqueryExecutor for SiteRunner<'_> {
    fn rows_asking(&self, rows: usize) {
        self.runner.ask_rows(Some(rows));
    }

    fn execute_scalar(&self, subquery_index: u16, caller: &ExecuteContext) -> Result<Value> {
        self.runner.scalar_at(subquery_index, caller, self.holes)
    }

    fn execute_exists(&self, subquery_index: u16, caller: &ExecuteContext) -> Result<bool> {
        self.runner
            .exists_answer(subquery_index as usize, caller, self.holes)
    }

    fn execute_in(
        &self,
        subquery_index: u16,
        value: &Value,
        caller: &ExecuteContext,
    ) -> Result<Option<bool>> {
        let tested = std::slice::from_ref(value);
        self.runner
            .members_answer(subquery_index as usize, tested, caller, self.holes)
    }

    fn execute_quantified(
        &self,
        subquery_index: u16,
        value: &Value,
        _op: CompareOp,
        _all: bool,
        caller: &ExecuteContext,
    ) -> Result<Option<bool>> {
        let tested = std::slice::from_ref(value);
        self.runner
            .members_answer(subquery_index as usize, tested, caller, self.holes)
    }

    fn execute_row_members(
        &self,
        subquery_index: u16,
        row: &[Value],
        caller: &ExecuteContext,
    ) -> Result<Option<bool>> {
        self.runner
            .row_members_answer(subquery_index as usize, row, caller, self.holes)
    }

    fn kept_members(&self, subquery_index: u16) -> Option<&KeptMembers> {
        self.runner.kept_members(subquery_index)
    }

    fn reads_parent(&self, subquery_index: u16) -> bool {
        self.runner.reads_parent(subquery_index)
    }

    fn params(&self) -> Option<&[Value]> {
        Some(&self.runner.base)
    }

    fn failed_slots(&self) -> &[(usize, Error)] {
        self.runner.slot_failures()
    }

    fn window_failure(&self) -> Option<&Error> {
        self.runner.window_failure.as_deref()
    }
}

impl PreparedRunner<'_> {
    /// A scalar block's value for a call from `caller` at `site`
    fn scalar_at(
        &self,
        subquery_index: u16,
        caller: &ExecuteContext,
        site: &HoleSet,
    ) -> Result<Value> {
        let index = subquery_index as usize;
        let sq = self
            .prepared
            .subqueries
            .get(index)
            .ok_or_else(|| Error::internal("unknown prepared subquery"))?;
        if sq.uncorrelated()
            && let Some(value) = self.blocks[index].value.borrow().as_ref()
        {
            return Ok(value.clone());
        }
        let call = self.parent_call(sq);
        if let Some(BlockAnswer::Value(value)) = self.answered(index, call) {
            return Ok(value);
        }
        self.ctx.charge(DeadlineSite::Block, 1)?;
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::prepared_scalar_next();
        if let Answer::Statement(kept, block) = &sq.answer {
            let read = || {
                let mut rows = self.block_statement(index, block, caller, site, false)?;
                let mut value = None;
                while rows.next() {
                    if value.is_some() {
                        return Err(more_than_one_row());
                    }
                    value = Some(first_value(rows.take_row()));
                }
                if let Some(e) = rows.last_error() {
                    return Err(e);
                }
                Ok(value.unwrap_or_else(Value::null_unknown))
            };
            if !sq.uncorrelated() {
                return read();
            }
            let answer =
                self.read_once(index, || self.kept(kept, || read().map(BlockAnswer::Value)))?;
            let BlockAnswer::Value(value) = answer else {
                return Err(Error::internal("a set kept for a scalar value"));
            };
            *self.blocks[index].value.borrow_mut() = Some(value.clone());
            return Ok(value);
        }
        let Answer::Value(projection, kept) = &sq.answer else {
            return Err(Error::internal("an EXISTS block run for a value"));
        };
        if !sq.uncorrelated() {
            let value = self.scalar_value(index, sq, projection, caller, site)?;
            self.answer_call(index, call, || BlockAnswer::Value(value.clone()));
            return Ok(value);
        }
        let answer = self.read_once(index, || {
            self.kept_value(index, sq, kept, || {
                self.scalar_value(index, sq, projection, caller, site)
                    .map(BlockAnswer::Value)
            })
        })?;
        let BlockAnswer::Value(value) = answer else {
            return Err(Error::internal("a set kept for a scalar value"));
        };
        *self.blocks[index].value.borrow_mut() = Some(value.clone());
        Ok(value)
    }
}

impl PreparedRunner<'_> {
    /// A scalar block's value for the row of `caller`: its one row's
    /// SELECT expression, NULL for no row
    fn scalar_value(
        &self,
        index: usize,
        sq: &PreparedSubquery,
        projection: &SharedProgram,
        caller: &ExecuteContext,
        site: &HoleSet,
    ) -> Result<Value> {
        if let Some(grouping) = &sq.grouping {
            let Some(statement) = &grouping.statement else {
                return self.grouped_value(index, grouping, projection, caller, site);
            };
            let mut values = self.statement_values(statement, 1)?;
            if values.len() > 1 {
                return Err(more_than_one_row());
            }
            return Ok(values.pop().unwrap_or_else(Value::null_unknown));
        }
        if let Some(order) = &sq.order {
            return self.cut_value(index, order, projection, caller, site);
        }
        let mut vm = self.blocks[index].vm.borrow_mut();
        self.fill(index, &mut vm, caller, site)?;
        // Read-only from here on: a nested subquery copies these values
        let params = self.blocks[index].buffer.borrow();
        let mut value = None;
        // A WHERE that is one primary key equality reads that key's row
        if let Some((table, key)) = self.point_key(index, sq, &params) {
            let mut rows = self.blocks[index].point_rows.borrow_mut();
            rows.clear();
            let all = ConstBoolExpr::true_expr();
            table.fetch_rows_by_ids_into(&[key], &all, &mut rows, Deadline::NONE)?;
            KeyReadPath::BlockPointValue.taken();
            for (_, row) in rows.iter() {
                self.take_one(&mut vm, projection, row, &params, &mut value)?;
            }
            return Ok(value.unwrap_or_else(Value::null_unknown));
        }
        // A block without FROM reads one row without columns, opening no scan
        if self.tables[index].is_none() {
            let row = Row::new();
            let passes = match &sq.filter {
                Some(filter) => {
                    let exec = self.exec_over(&row, &params).with_subquery_executor(self);
                    vm.execute_bool_checked(filter, &exec)?
                }
                None => true,
            };
            if passes {
                self.take_one(&mut vm, projection, &row, &params, &mut value)?;
            }
            return Ok(value.unwrap_or_else(Value::null_unknown));
        }
        // The scanner keeps what it needs of the expression, so the next
        // call may rebind it once this scan is set up
        let pushed = self.bind_pushdown(index, &params);
        let mut scanner = if pushed {
            let bound = self.blocks[index].bound.borrow();
            self.point_or_scan(index, bound.as_ref().map(BoundPushdown::expr))?
        } else {
            self.scan(index, None)?
        };
        let filter = sq.filter.as_ref().filter(|_| !(pushed && sq.pushed_whole));
        while scanner.next() {
            self.ctx.charge(DeadlineSite::Block, 1)?;
            if let Some(filter) = filter {
                let exec = self
                    .exec_over(scanner.row(), &params)
                    .with_subquery_executor(self);
                if !vm.execute_bool_checked(filter, &exec)? {
                    continue;
                }
            }
            self.take_one(&mut vm, projection, scanner.row(), &params, &mut value)?;
        }
        if let Some(err) = scanner.err() {
            return Err(err.clone());
        }
        Ok(value.unwrap_or_else(Value::null_unknown))
    }

    /// The table and key of block `index` when its WHERE is one equality
    /// on the table's primary key, given this call's integer
    fn point_key(
        &self,
        index: usize,
        sq: &PreparedSubquery,
        params: &[Value],
    ) -> Option<(&dyn Table, i64)> {
        let point = sq
            .point
            .filter(|_| sq.pushed_whole && sq.pushdown.len() == 1)?;
        let table = self.tables[index].as_ref()?.table()?;
        match sq.pushdown[point].value(params)? {
            Value::Integer(key) => Some((table, key)),
            _ => None,
        }
    }

    /// `value` taking the SELECT expression over a candidate `row` that
    /// passed; a second candidate is the scalar's error
    fn take_one(
        &self,
        vm: &mut ExprVM,
        projection: &SharedProgram,
        row: &Row,
        params: &[Value],
        value: &mut Option<Value>,
    ) -> Result<()> {
        if value.is_some() {
            return Err(more_than_one_row());
        }
        let exec = self.exec_over(row, params).with_subquery_executor(self);
        *value = Some(vm.execute(projection, &exec)?);
        Ok(())
    }

    /// [`Self::scalar_value`] of a block with a LIMIT or OFFSET
    #[inline(never)]
    fn cut_value(
        &self,
        index: usize,
        order: &BlockOrder,
        projection: &SharedProgram,
        caller: &ExecuteContext,
        site: &HoleSet,
    ) -> Result<Value> {
        self.fill(index, &mut self.blocks[index].vm.borrow_mut(), caller, site)?;
        let rows = self.cut_rows(index, order, Some(projection), CutReader::Scalar)?;
        let mut vm = self.blocks[index].vm.borrow_mut();
        let params = self.blocks[index].buffer.borrow();
        let mut value = None;
        for (mut keys, row) in rows {
            match order.item {
                Some(_) if value.is_some() => return Err(more_than_one_row()),
                Some(item) => value = Some(keys.swap_remove(item)),
                None => self.take_one(&mut vm, projection, &row, &params, &mut value)?,
            }
        }
        Ok(value.unwrap_or_else(Value::null_unknown))
    }

    /// Block `index`'s LIMIT, if any, and OFFSET, both checked. They read
    /// literals and parameters only, which stand in the buffer before a
    /// fill, so the run's first call reads them for every call
    fn counts(
        &self,
        index: usize,
        order: &BlockOrder,
        vm: &mut ExprVM,
        params: &[Value],
    ) -> Result<(Option<usize>, usize)> {
        let kept = &self.blocks[index].counts;
        if let Some(&counts) = kept.get() {
            return Ok(counts);
        }
        let empty = Row::new();
        let none = self.exec_over(&empty, params);
        let mut count = |program: &Option<SharedProgram>, clause| {
            program
                .as_ref()
                .map(|program| super::row_count::count_of(vm.execute(program, &none)?, clause))
                .transpose()
        };
        let limit = count(&order.limit, "LIMIT")?;
        let counts = (limit, count(&order.offset, "OFFSET")?.unwrap_or(0));
        let _ = kept.set(counts);
        Ok(counts)
    }

    /// The rows block `index` answers from for the buffer filled, with
    /// their key values: those its WHERE passes in its ORDER BY, a tie in
    /// the order read, the first of each DISTINCT ON key, past its OFFSET
    /// and up to its LIMIT, or as few as its reader needs. A candidate's error
    /// is the block's
    fn cut_rows(
        &self,
        index: usize,
        order: &BlockOrder,
        item: Option<&SharedProgram>,
        reader: CutReader,
    ) -> Result<Vec<(SmallVec<[Value; 2]>, Row)>> {
        self.ctx.charge(DeadlineSite::Block, 1)?;
        let sq = &self.prepared.subqueries[index];
        let mut vm = self.blocks[index].vm.borrow_mut();
        let params = self.blocks[index].buffer.borrow();
        let slots_failed = self.blocks[index].failed.borrow();
        let (limit, offset) = self.counts(index, order, &mut vm, &params)?;
        if !order.keys.is_empty() && (limit.is_some() || offset > 0) {
            super::result::OrderLimitPath::PreparedBlockCut.taken();
        }
        let requested = limit.map(|limit| limit.saturating_add(offset));
        let mut keep = requested.unwrap_or(usize::MAX);
        if keep == 0 {
            return Ok(Vec::new());
        }
        let unordered = limit.is_none() && order.keys.is_empty() && order.distinct.is_empty();
        match reader {
            CutReader::Exists => keep = keep.min(offset.saturating_add(1)),
            CutReader::Scalar if unordered => keep = keep.min(offset.saturating_add(2)),
            CutReader::Scalar | CutReader::Members => {}
        }
        let pushed = slots_failed.is_empty() && self.bind_pushdown(index, &params);
        let decided = pushed && sq.pushed_whole;
        let top = match decided {
            true => self.top_rows(index, order, keep)?,
            false => None,
        };
        let mut scanner = match (top, &self.tables[index]) {
            (Some(rows), _) => self.widened_block(index, Box::new(PointRows { rows, at: None })),
            (None, Some(BlockInput::Function(args))) => {
                let first = requested.filter(|_| {
                    order.function_filter.is_none()
                        && order.keys.is_empty()
                        && order.distinct.is_empty()
                });
                self.block_function_scan(index, args, first)?
            }
            (None, _) if pushed => {
                let bound = self.blocks[index].bound.borrow();
                self.point_or_scan(index, bound.as_ref().map(BoundPushdown::expr))?
            }
            (None, _) => self.scan(index, None)?,
        };
        let (mut kept, mut all) = (Vec::new(), Vec::new());
        // The worst row held on top, which a better one replaces
        let mut held = std::collections::BinaryHeap::new();
        let mut passed = 0usize;
        while scanner.next() {
            self.ctx.charge(DeadlineSite::Block, 1)?;
            let row = scanner.row();
            let exec = self.exec_over(row, &params).with_subquery_executor(self);
            if !decided {
                if let Some(candidates) = &sq.candidates
                    && !vm.execute_bool_checked(candidates, &exec)?
                {
                    continue;
                }
                // fill already checked the failed slots this cut reads itself.
                if let Some(filter) = &sq.filter
                    && !vm.execute_bool_checked(filter, &exec)?
                {
                    continue;
                }
            }
            passed += 1;
            // Without keys the rows come in the order read: OFFSET's are passed
            if order.keys.is_empty() && order.distinct.is_empty() {
                if passed > offset {
                    kept.push((SmallVec::new(), row.clone()));
                }
                if passed == keep {
                    break;
                }
                continue;
            }
            let mut keys: SmallVec<[Value; 2]> = SmallVec::new();
            for (i, (key, ..)) in order.keys.iter().enumerate() {
                let repeated = order.repeats.iter().find(|(at, _)| *at == i);
                let value = match (key, order.item, repeated) {
                    (Some(key), ..) => vm.execute(key, &exec)?,
                    (None, _, Some(&(_, first))) => keys[first].clone(),
                    (None, Some(first), None) if first < i => keys[first].clone(),
                    (None, ..) => {
                        let item =
                            item.ok_or_else(|| Error::internal("a sort key without item"))?;
                        vm.execute(item, &exec)?
                    }
                };
                keys.push(value);
            }
            // A DISTINCT ON keeps the first row of a key in the whole order
            if !order.distinct.is_empty() {
                let mut seen = Row::with_capacity(order.distinct.len());
                for key in &order.distinct {
                    seen.push(vm.execute(key, &exec)?);
                }
                all.push((keys, seen, row.clone()));
                continue;
            }
            // A tie goes to the lower row id, a table's or the source's place
            let tie = scanner.current_row_id();
            if held.len() < keep {
                let row = row.clone();
                held.push(HeldRow {
                    keys,
                    tie,
                    row,
                    order,
                });
            } else if let Some(mut worst) = held.peek_mut()
                && (order.compare(&keys, &worst.keys))
                    .then(tie.cmp(&worst.tie))
                    .is_lt()
            {
                worst.keys = keys;
                worst.tie = tie;
                worst.row.copy_from(row);
            }
        }
        if let Some(err) = scanner.err() {
            return Err(err.clone());
        }
        if !order.distinct.is_empty() {
            // A stable sort: a tie stays in the order read
            self.ctx.charge(DeadlineSite::Sort, all.len())?;
            all.sort_by(|a, b| order.compare(&a.0, &b.0));
            self.ctx.check_deadline()?;
            let mut first = super::result::DistinctRows::new(order.distinct.len());
            let rows = all.into_iter().filter(|(_, seen, _)| first.is_new(seen));
            let rows = rows.skip(offset).take(keep - offset);
            return Ok(rows.map(|(keys, _, row)| (keys, row)).collect());
        }
        if order.keys.is_empty() {
            return Ok(kept);
        }
        let held = held.into_sorted_vec().into_iter().skip(offset);
        Ok(held.map(|held| (held.keys, held.row)).collect())
    }

    fn exists_answer(&self, index: usize, caller: &ExecuteContext, site: &HoleSet) -> Result<bool> {
        let sq = self
            .prepared
            .subqueries
            .get(index)
            .ok_or_else(|| Error::internal("unknown prepared subquery"))?;
        if let Answer::Statement(kept, block) = &sq.answer {
            let read = || {
                let mut rows = self.block_statement(index, block, caller, site, false)?;
                let exists = rows.next();
                match rows.last_error() {
                    Some(e) => Err(e),
                    None => Ok(exists),
                }
            };
            if !sq.uncorrelated() {
                return read();
            }
            if let Some(Value::Boolean(exists)) = self.blocks[index].value.borrow().as_ref() {
                return Ok(*exists);
            }
            let answer =
                self.read_once(index, || self.kept(kept, || read().map(BlockAnswer::Once)))?;
            let BlockAnswer::Once(exists) = answer else {
                return Err(Error::internal("a set kept for an EXISTS value"));
            };
            *self.blocks[index].value.borrow_mut() = Some(Value::Boolean(exists));
            return Ok(exists);
        }
        let Answer::Exists(existence) = &sq.answer else {
            return Err(Error::internal("a scalar block run for EXISTS"));
        };
        if sq.uncorrelated()
            && let Some(Value::Boolean(exists)) = self.blocks[index].value.borrow().as_ref()
        {
            return Ok(*exists);
        }
        let call = self.parent_call(sq);
        if let Some(BlockAnswer::Once(exists)) = self.answered(index, call) {
            return Ok(exists);
        }
        let exists = match (&sq.grouping, sq.uncorrelated()) {
            (Some(grouping), false) => {
                self.with_groups(index, grouping, caller, site, |rows, params, vm| {
                    self.any_group_passes(grouping, rows, params, vm)
                })?
            }
            (grouping, true) => {
                #[cfg(feature = "test-failpoints")]
                crate::test_failpoints::prepared_strategy_ran(
                    crate::test_failpoints::PreparedStrategy::Once,
                );
                let once = || match grouping.as_deref() {
                    Some(Grouping {
                        statement: Some(statement),
                        ..
                    }) => self
                        .statement_values(statement, 1)
                        .map(|rows| !rows.is_empty()),
                    Some(grouping) => {
                        self.with_groups(index, grouping, caller, site, |rows, params, vm| {
                            self.any_group_passes(grouping, rows, params, vm)
                        })
                    }
                    None => {
                        self.fill(index, &mut self.blocks[index].vm.borrow_mut(), caller, site)?;
                        self.probe(index)
                    }
                };
                match self.read_once(index, || {
                    self.kept(existence, || once().map(BlockAnswer::Once))
                })? {
                    BlockAnswer::Once(exists) => exists,
                    _ => return Err(Error::internal("a set kept for an EXISTS value")),
                }
            }
            (None, false) => {
                self.fill(index, &mut self.blocks[index].vm.borrow_mut(), caller, site)?;
                match &existence.keyed {
                    Some(plan)
                        if self.takes_keyed_set(index, plan) && self.keys_fit(index, plan) =>
                    {
                        self.keyed_lookup(index, existence, plan)?
                    }
                    _ => self.probe(index)?,
                }
            }
        };
        if sq.uncorrelated() {
            *self.blocks[index].value.borrow_mut() = Some(Value::Boolean(exists));
        }
        self.answer_call(index, call, || BlockAnswer::Once(exists));
        Ok(exists)
    }
}

/// A row's first value, NULL for a row without columns
fn first_value(row: Row) -> Value {
    let mut values = row.into_values();
    match values.is_empty() {
        true => Value::null_unknown(),
        false => values.swap_remove(0),
    }
}

/// `values` as `test` asks them, NULL members included; an uncorrelated
/// block's IN set `shared`, a key's kept in place. A row block's members
/// are `width` values each
fn member_set(test: MemberTest, width: usize, values: Vec<Value>, shared: bool) -> MemberSet {
    let (op, all) = match test {
        MemberTest::One(comparison) => {
            return MemberSet::Rows(RowMembers::new(RowTest::One(comparison), width, values));
        }
        MemberTest::In => (CompareOp::Eq, false),
        MemberTest::Quantified(op, all) => (op, all),
    };
    if width > 1 {
        let test = RowTest::Quantified(op, all);
        return MemberSet::Rows(RowMembers::new(test, width, values));
    }
    match test {
        MemberTest::In => {
            let set = PredicateSet::of(CompactArc::new(values.into_iter().collect()));
            match shared {
                true => MemberSet::SharedIn(CompactArc::new(set)),
                false => MemberSet::In(set),
            }
        }
        _ => {
            let has_null = values.iter().any(Value::is_null);
            let members: Vec<Value> = values.into_iter().filter(|v| !v.is_null()).collect();
            MemberSet::Quantified(QuantifiedMembers::new(
                op,
                all,
                CompactArc::new(members),
                has_null,
            ))
        }
    }
}

impl PreparedRunner<'_> {
    /// A row block's answer to `row` for the row it runs for. A row compared
    /// with the block's one row reads every row the block gives first; an
    /// uncorrelated block keeps them for the run
    fn row_members_answer(
        &self,
        index: usize,
        row: &[Value],
        caller: &ExecuteContext,
        site: &HoleSet,
    ) -> Result<Option<bool>> {
        let sq = &self.prepared.subqueries[index];
        let one = match &sq.answer {
            Answer::Members(_, members) => matches!(members.test, MemberTest::One(_)),
            Answer::Statement(_, block) => {
                matches!(block.form, StatementForm::Members(_, MemberTest::One(_)))
            }
            _ => false,
        };
        if !one || sq.uncorrelated() {
            return self.members_answer(index, row, caller, site);
        }
        let set = match &sq.answer {
            Answer::Statement(_, block) => {
                let StatementForm::Members(read_as, test) = block.form else {
                    return Err(Error::internal("a block run for its members that has none"));
                };
                let mut rows = self.block_statement(index, block, caller, site, true)?;
                let mut values = Vec::new();
                while rows.next() {
                    Member::of_row(rows.take_row(), row.len(), read_as).push_into(&mut values);
                }
                if let Some(e) = rows.last_error() {
                    return Err(e);
                }
                KeptMembers {
                    set: member_set(test, row.len(), values, false),
                    failed: None,
                }
            }
            Answer::Members(_, members) => {
                self.fill(index, &mut self.blocks[index].vm.borrow_mut(), caller, site)?;
                self.collect_members(index, members, None)?
            }
            _ => return Err(Error::internal("a block run for its members that has none")),
        };
        set.answer_row(row)
    }

    /// A value block's answer to `tested`, a value or a row of the block's
    /// width, for the row it runs for
    fn members_answer(
        &self,
        index: usize,
        tested: &[Value],
        caller: &ExecuteContext,
        site: &HoleSet,
    ) -> Result<Option<bool>> {
        let sq = self
            .prepared
            .subqueries
            .get(index)
            .ok_or_else(|| Error::internal("unknown prepared subquery"))?;
        if let Answer::Statement(_, block) = &sq.answer {
            let StatementForm::Members(read_as, test) = block.form else {
                return Err(Error::internal("a block run for its members that has none"));
            };
            // One that binds nothing beyond itself reads its members once
            if sq.uncorrelated() {
                self.read_member_set(index, caller, site)?;
                let Some(BlockAnswer::Members(set)) = self.blocks[index].members.get() else {
                    return Err(Error::internal("a value block's members not kept"));
                };
                return set.answer_values(tested);
            }
            let mut rows = self.block_statement(index, block, caller, site, false)?;
            let mut fold = MemberFold::new(test);
            while rows.next() {
                let member = Member::of_row(rows.take_row(), tested.len(), read_as);
                if let Some(answer) = fold.take(tested, Ok(member))? {
                    return Ok(Some(answer));
                }
            }
            if let Some(e) = rows.last_error() {
                return Err(e);
            }
            return fold.finish();
        }
        let Answer::Members(kept, members) = &sq.answer else {
            return Err(Error::internal("a block run for its members that has none"));
        };
        if sq.uncorrelated() {
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::kept_member_called();
            // Read on the first row; every row after takes the kept members
            if self.blocks[index].members.get().is_none() {
                self.read_members(index, kept, members, caller, site)?;
            }
            let Some(BlockAnswer::Members(set)) = self.blocks[index].members.get() else {
                return Err(Error::internal("a value block's members not kept"));
            };
            return set.answer_values(tested);
        }
        let call = self.parent_call(sq);
        if let Some(BlockAnswer::Members(set)) = self.answered(index, call) {
            return set.answer_values(tested);
        }
        if call.is_some() {
            // A keyed set read for the run answers each call by lookup already
            self.fill(index, &mut self.blocks[index].vm.borrow_mut(), caller, site)?;
            let keyed = match &sq.grouping {
                Some(grouping) => grouping.keyed.as_ref(),
                None => kept.keyed.as_ref(),
            };
            if !keyed
                .is_some_and(|plan| self.takes_keyed_set(index, plan) && self.keys_fit(index, plan))
            {
                let set = CompactArc::new(self.collect_members(index, members, None)?.into());
                self.answer_call(index, call, || {
                    BlockAnswer::Members(CompactArc::clone(&set))
                });
                return set.answer_values(tested);
            }
        }
        if let Some(grouping) = &sq.grouping {
            return match tested {
                [value] => {
                    self.fold_groups(index, grouping, members, caller, site, |fold, vm, exec| {
                        fold.member(value, self.member(members, vm, exec))
                    })
                }
                row => {
                    self.fold_groups(index, grouping, members, caller, site, |fold, vm, exec| {
                        fold.row(row, self.member_row(members, vm, exec))
                    })
                }
            };
        }
        self.fill(index, &mut self.blocks[index].vm.borrow_mut(), caller, site)?;
        match &kept.keyed {
            Some(plan) if self.takes_keyed_set(index, plan) && self.keys_fit(index, plan) => {
                self.keyed_members_answer(index, kept, members, plan, tested)
            }
            _ => self.probe_members(index, members, tested),
        }
    }

    /// A grouped block's answer for the call: `take` folds each passing
    /// group's member
    fn fold_groups(
        &self,
        index: usize,
        grouping: &Grouping,
        members: &Members,
        caller: &ExecuteContext,
        site: &HoleSet,
        mut take: impl FnMut(&mut MemberFold, &mut ExprVM, &ExecuteContext) -> Result<Option<bool>>,
    ) -> Result<Option<bool>> {
        self.with_groups(index, grouping, caller, site, |rows, params, vm| {
            let mut fold = MemberFold::new(members.test);
            for slot_row in rows {
                let exec = self.slot_context(slot_row, params);
                match self.group_passes(grouping, vm, &exec) {
                    Ok(true) => {}
                    Ok(false) => continue,
                    Err(e) => {
                        fold.fail(e)?;
                        continue;
                    }
                }
                if let Some(answer) = take(&mut fold, vm, &exec)? {
                    return Ok(Some(answer));
                }
            }
            fold.finish()
        })
    }

    /// The members uncorrelated block `index` holds, read once per run on
    /// first need whether it is a value block or a statement
    fn read_member_set(&self, index: usize, caller: &ExecuteContext, site: &HoleSet) -> Result<()> {
        let sq = &self.prepared.subqueries[index];
        let (kept, block, read_as, test) = match &sq.answer {
            Answer::Members(kept, members) => {
                return self.read_members(index, kept, members, caller, site)
            }
            Answer::Statement(kept, block) if sq.uncorrelated() => match block.form {
                StatementForm::Members(read_as, test) => (kept, block, read_as, test),
                _ => return Err(Error::internal("a block run for its members that has none")),
            },
            _ => return Err(Error::internal("a block run for its members that has none")),
        };
        if self.blocks[index].members.get().is_some() {
            return Ok(());
        }
        let width = sq.member_width();
        let answer = self.read_once(index, || {
            self.kept(kept, || {
                let mut rows = self.block_statement(index, block, caller, site, true)?;
                let mut values = Vec::new();
                while rows.next() {
                    Member::of_row(rows.take_row(), width, read_as).push_into(&mut values);
                }
                if let Some(e) = rows.last_error() {
                    return Err(e);
                }
                let set = member_set(test, width, values, true);
                let members = KeptMembers { set, failed: None };
                Ok(BlockAnswer::Members(CompactArc::new(members.into())))
            })
        })?;
        let _ = self.blocks[index].members.set(answer);
        Ok(())
    }

    /// An uncorrelated value block's members, read once per run on first
    /// need, or taken from a run before whose stamp still holds
    fn read_members(
        &self,
        index: usize,
        kept: &Kept,
        members: &Members,
        caller: &ExecuteContext,
        site: &HoleSet,
    ) -> Result<()> {
        if self.blocks[index].members.get().is_some() {
            return Ok(());
        }
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::prepared_strategy_ran(
            crate::test_failpoints::PreparedStrategy::MemberSet,
        );
        let answer = self.read_once(index, || {
            self.fill(index, &mut self.blocks[index].vm.borrow_mut(), caller, site)?;
            self.kept(kept, || {
                self.collect_members(index, members, None)
                    .map(|set| BlockAnswer::Members(CompactArc::new(set.into())))
            })
        })?;
        let _ = self.blocks[index].members.set(answer);
        Ok(())
    }

    /// `program` with its member tests bound to the sets this run read, so
    /// it answers without the run as a test over a literal set does; None
    /// when it asks another block, a read fails or a candidate failed,
    /// whose error stays with the row that needs it
    pub(crate) fn bound_program(&self, program: &SharedProgram) -> Option<SharedProgram> {
        if !program.has_subqueries() {
            return Some(self.bound_now(program, false));
        }
        if program.ops().iter().any(|op| {
            matches!(op, Op::ExecScalarSubquery(_) | Op::ExecExists(_))
                && self.known_op(op).is_none()
        }) {
            return None;
        }
        for op in program.ops() {
            if let Op::ExecInSubquery(index) | Op::ExecQuantified(index, ..) = op {
                self.read_set(*index as usize)?;
            }
        }
        let bound = self.bound_now(program, program.ops().iter().any(|op| self.asks_block(op)));
        (!bound.has_subqueries()).then_some(bound)
    }

    /// Whether binding would need a set the row evaluator has not read yet.
    fn needs_member_set(&self, program: &SharedProgram) -> bool {
        program.has_subqueries()
            && program.ops().iter().any(|op| {
                matches!(op, Op::ExecInSubquery(_) | Op::ExecQuantified(..)) && !self.knows(op)
            })
    }

    /// `program` bound as [`Self::bound_program`] binds it, once the values
    /// of the uncorrelated blocks it asks are read: a side read once asks
    /// them alike of each of its rows. None when a read or a run slot failed,
    /// whose error stays with the row that needs it
    pub(crate) fn bound_reading(&self, program: &SharedProgram) -> Option<SharedProgram> {
        if self.failed_slots.is_some() {
            return None;
        }
        let empty = Row::new();
        let caller = self.exec_over(&empty, &self.base);
        for op in program.ops().iter().filter(|op| self.asks_block(op)) {
            let read = match *op {
                Op::ExecScalarSubquery(index) => self.execute_scalar(index, &caller).map(drop),
                Op::ExecExists(index) => self.execute_exists(index, &caller).map(drop),
                _ => Ok(()),
            };
            read.ok()?;
        }
        self.bound_program(program)
    }

    /// `program` with the member tests of `slots` bound to the sets this run
    /// read, read now, and all else this run knows bound; a test whose set
    /// is not read stays one the run answers
    fn with_bound_sets(&self, program: &SharedProgram, slots: &[SetSlot]) -> Bound {
        for slot in slots {
            if program.ops().iter().any(|op| {
                matches!(op, Op::ExecInSubquery(index) | Op::ExecQuantified(index, ..) if *index == slot.id)
            }) && self.read_set(slot.id as usize).is_some()
            {
                #[cfg(feature = "test-failpoints")]
                crate::test_failpoints::prepared_strategy_ran(
                    crate::test_failpoints::PreparedStrategy::RowsTakeMembers,
                );
            }
        }
        self.bind(program)
    }

    /// The members uncorrelated block `index` holds for this run, read now,
    /// when a test over them binds; None when the read fails or a candidate
    /// failed, whose error stays with the row that needs it
    fn read_set(&self, index: usize) -> Option<()> {
        self.prepared.subqueries.get(index)?.member_set_test()?;
        let empty = Row::new();
        self.read_member_set(index, &ExecuteContext::new(&empty), self.holes)
            .ok()?;
        self.members_op(index).map(drop)
    }

    /// The test over the members uncorrelated block `index` has read in
    /// this run; None before the read, or when it failed for a candidate
    fn members_op(&self, index: usize) -> Option<Op> {
        if !self.prepared.subqueries.get(index)?.uncorrelated() {
            return None;
        }
        let Some(BlockAnswer::Members(set)) = self.blocks[index].members.get() else {
            return None;
        };
        if set.failed.is_some() {
            return None;
        }
        Some(match &set.set {
            MemberSet::SharedIn(set) => Op::InSet(CompactArc::clone(set)),
            MemberSet::Quantified(set) => Op::QuantifiedSet(CompactArc::new(set.clone())),
            MemberSet::In(_) | MemberSet::Rows(_) => return None,
        })
    }

    /// What `op` reads in this run, when the run knows it already: a
    /// parameter or run slot, an uncorrelated block's value or members read.
    /// A slot whose value failed stays read, which raises its error
    fn known_op(&self, op: &Op) -> Option<Op> {
        let value = |slot: u32| {
            if self
                .slot_failures()
                .iter()
                .any(|(at, _)| *at == slot as usize)
            {
                return None;
            }
            self.base.get(slot as usize).cloned()
        };
        match *op {
            Op::LoadParam(slot) => value(slot).map(Op::LoadConst),
            Op::ExecScalarSubquery(index) | Op::ExecExists(index) => {
                if !self.prepared.subqueries.get(index as usize)?.uncorrelated() {
                    return None;
                }
                let value = self.blocks[index as usize].value.borrow();
                value.clone().map(Op::LoadConst)
            }
            Op::ExecInSubquery(index) | Op::ExecQuantified(index, ..) => {
                self.members_op(index as usize)
            }
            _ => known_params(op, value),
        }
    }

    /// `program` bound to all this run knows now; one that asks no
    /// uncorrelated block binds only when that shrinks it
    fn bound_now(&self, program: &SharedProgram, asks_blocks: bool) -> SharedProgram {
        let bound = match asks_blocks || self.failed_slots.is_some() {
            true => program.bind_with(|op| self.known_op(op)),
            false => program.bind(&self.base),
        };
        match bound {
            Some(bound) => CompactArc::new(bound),
            None => CompactArc::clone(program),
        }
    }

    /// Whether `op` asks an uncorrelated block, whose answer a run reads once
    fn asks_block(&self, op: &Op) -> bool {
        match *op {
            Op::ExecScalarSubquery(index)
            | Op::ExecExists(index)
            | Op::ExecInSubquery(index)
            | Op::ExecQuantified(index, ..) => self
                .prepared
                .subqueries
                .get(index as usize)
                .is_some_and(|sq| sq.uncorrelated()),
            _ => false,
        }
    }

    /// Whether the run has read the answer block op `op` asks, as
    /// [`Self::known_op`] binds it
    fn knows(&self, op: &Op) -> bool {
        match *op {
            Op::ExecScalarSubquery(index) | Op::ExecExists(index) => {
                self.blocks[index as usize].value.borrow().is_some()
            }
            Op::ExecInSubquery(index) | Op::ExecQuantified(index, ..) => matches!(
                self.blocks[index as usize].members.get(),
                Some(BlockAnswer::Members(set))
                    if set.failed.is_none() && !matches!(set.set, MemberSet::In(_))
            ),
            _ => false,
        }
    }

    /// `program` bound to all this run knows now, to bind again once it
    /// knows more
    pub(crate) fn bind(&self, program: &SharedProgram) -> Bound {
        let pending: SmallVec<[Op; 2]> = program
            .ops()
            .iter()
            .filter(|op| self.asks_block(op))
            .cloned()
            .collect();
        let program_bound = self.bound_now(program, !pending.is_empty());
        Bound {
            source: CompactArc::clone(program),
            program: program_bound,
            pending: pending.into_iter().filter(|op| !self.knows(op)).collect(),
        }
    }

    /// `bound`'s program, bound again when a block it asks was read since
    #[inline]
    pub(crate) fn current<'b>(&self, bound: &'b mut Bound) -> &'b SharedProgram {
        self.rebound(bound);
        &bound.program
    }

    /// Whether `bound` was bound again, a block it asks having been read since
    #[inline]
    pub(crate) fn rebound(&self, bound: &mut Bound) -> bool {
        let read = bound.pending.iter().any(|op| self.knows(op));
        if read {
            *bound = self.bind(&bound.source);
        }
        read
    }

    /// `read` of block `index`'s set or uncorrelated value, or the error a
    /// read of it raised before in this run, which every row that needs it
    /// raises
    fn read_once<T>(&self, index: usize, read: impl FnOnce() -> Result<T>) -> Result<T> {
        if let Some(e) = self.blocks[index].read_error.borrow().as_ref() {
            return Err(e.clone());
        }
        read().inspect_err(|e| *self.blocks[index].read_error.borrow_mut() = Some(e.clone()))
    }

    /// The member a candidate's SELECT expression gives, read as the tested
    /// value's column reads it
    fn member(&self, members: &Members, vm: &mut ExprVM, exec: &ExecuteContext) -> Result<Value> {
        Ok(members.read(vm.execute(&members.projection, exec)?))
    }

    /// The values a candidate gives a row block's members
    fn member_row(
        &self,
        members: &Members,
        vm: &mut ExprVM,
        exec: &ExecuteContext,
    ) -> Result<SmallVec<[Value; 2]>> {
        std::iter::once(&members.projection)
            .chain(&members.rest)
            .map(|program| vm.execute(program, exec))
            .collect()
    }

    /// The candidate's member, a value or a row's values
    fn candidate(
        &self,
        members: &Members,
        vm: &mut ExprVM,
        exec: &ExecuteContext,
    ) -> Result<Member> {
        match members.rest.is_empty() {
            true => self.member(members, vm, exec).map(Member::Value),
            false => self.member_row(members, vm, exec).map(Member::Row),
        }
    }

    /// `fold` given the candidate's member, tested against `tested`
    #[inline(always)]
    fn fold_member(
        &self,
        fold: &mut MemberFold,
        tested: &[Value],
        members: &Members,
        vm: &mut ExprVM,
        exec: &ExecuteContext,
    ) -> Result<Option<bool>> {
        match tested {
            [value] => fold.member(value, self.member(members, vm, exec)),
            row => fold.row(row, self.member_row(members, vm, exec)),
        }
    }

    /// Appends the candidate's member, a value or a row's values, to `values`
    #[inline]
    fn push_member(
        &self,
        members: &Members,
        vm: &mut ExprVM,
        exec: &ExecuteContext,
        values: &mut Vec<Value>,
    ) -> Result<()> {
        match members.rest.is_empty() {
            true => values.push(self.member(members, vm, exec)?),
            false => values.extend(self.member_row(members, vm, exec)?),
        }
        Ok(())
    }

    /// The member of a row a block's LIMIT kept: the SELECT expression's
    /// value its sort computed, or the expression over the row
    fn cut_member(
        &self,
        members: &Members,
        order: &BlockOrder,
        (mut keys, row): (SmallVec<[Value; 2]>, Row),
        vm: &mut ExprVM,
        params: &[Value],
    ) -> Result<Member> {
        if let Some(item) = order.item {
            return Ok(Member::Value(members.read(keys.swap_remove(item))));
        }
        let exec = self.exec_over(&row, params).with_subquery_executor(self);
        if order.values.is_empty() {
            return self.candidate(members, vm, &exec);
        }
        let programs = std::iter::once(&members.projection).chain(&members.rest);
        let mut values = SmallVec::with_capacity(order.values.len());
        for (key, program) in order.values.iter().zip(programs) {
            values.push(match key {
                Some(key) => std::mem::replace(&mut keys[*key], Value::null_unknown()),
                None => vm.execute(program, &exec)?,
            });
        }
        Ok(Member::Row(values))
    }

    /// `value` tested by the probe against the buffer filled: a member that
    /// settles the test ends it; else the first error a candidate raised;
    /// else what the members say, the test of no members included
    fn probe_members(
        &self,
        index: usize,
        members: &Members,
        tested: &[Value],
    ) -> Result<Option<bool>> {
        self.ctx.charge(DeadlineSite::Block, 1)?;
        #[cfg(feature = "test-failpoints")]
        {
            crate::test_failpoints::prepared_exists_probed();
            crate::test_failpoints::in_subquery_ran();
        }
        let sq = &self.prepared.subqueries[index];
        if let Some(order) = &sq.order {
            let rows =
                self.cut_rows(index, order, Some(&members.projection), CutReader::Members)?;
            let mut vm = self.blocks[index].vm.borrow_mut();
            let params = self.blocks[index].buffer.borrow();
            let mut fold = MemberFold::new(members.test);
            for row in rows {
                let member = self.cut_member(members, order, row, &mut vm, &params);
                if let Some(answer) = fold.take(tested, member)? {
                    return Ok(Some(answer));
                }
            }
            return fold.finish();
        }
        let mut vm = self.blocks[index].vm.borrow_mut();
        let params = self.blocks[index].buffer.borrow();
        let slots_failed = self.blocks[index].failed.borrow();
        let pushed = slots_failed.is_empty() && self.bind_pushdown(index, &params);
        let mut scanner = if pushed {
            let bound = self.blocks[index].bound.borrow();
            self.point_or_scan(index, bound.as_ref().map(BoundPushdown::expr))?
        } else {
            self.scan(index, None)?
        };
        let decided = pushed && sq.pushed_whole;
        let mut fold = MemberFold::new(members.test);
        while scanner.next() {
            self.ctx.charge(DeadlineSite::Block, 1)?;
            let exec = self
                .exec_over(scanner.row(), &params)
                .with_subquery_executor(self);
            if !decided {
                if let Some(candidates) = &sq.candidates
                    && !vm.execute_bool_checked(candidates, &exec)?
                {
                    continue;
                }
                match self.passes_rest(sq, &mut vm, &exec, &slots_failed) {
                    Ok(true) => {}
                    Ok(false) => continue,
                    Err(e) => {
                        fold.fail(e)?;
                        continue;
                    }
                }
            }
            if let Some(answer) = self.fold_member(&mut fold, tested, members, &mut vm, &exec)? {
                return Ok(Some(answer));
            }
        }
        if let Some(err) = scanner.err() {
            return Err(err.clone());
        }
        fold.finish()
    }

    /// Every member the block's candidates give, with the first error a
    /// candidate raised; grouped by key when `plan` is given, a row with a
    /// NULL key no key's candidate
    fn collect_members(
        &self,
        index: usize,
        members: &Members,
        plan: Option<&KeyedPlan>,
    ) -> Result<KeptMembers> {
        let width = members.width();
        if let Some(grouping) = &self.prepared.subqueries[index].grouping {
            if let Some(statement) = &grouping.statement {
                let values = self.statement_values(statement, width)?;
                let values = match members.read_as {
                    Some(column_type) => values
                        .into_iter()
                        .map(|value| read_as_column(column_type, value))
                        .collect(),
                    None => values,
                };
                return Ok(KeptMembers {
                    set: member_set(members.test, width, values, true),
                    failed: None,
                });
            }
            let rows = self.group_rows(index, grouping)?;
            let mut vm = self.blocks[index].vm.borrow_mut();
            let params = self.blocks[index].buffer.borrow();
            let (mut values, mut failed) = (Vec::with_capacity(rows.len() * width), None);
            for slot_row in &rows {
                let exec = self.slot_context(slot_row, &params);
                let pushed = match self.group_passes(grouping, &mut vm, &exec) {
                    Ok(true) => self.push_member(members, &mut vm, &exec, &mut values),
                    Ok(false) => continue,
                    Err(e) => Err(e),
                };
                if let Err(e) = pushed {
                    failed.get_or_insert(deferred(e)?);
                }
            }
            return Ok(KeptMembers {
                set: member_set(members.test, width, values, true),
                failed,
            });
        }
        let mut grouped = self.group_members(index, members, plan)?;
        Ok(grouped.remove(&[][..]).unwrap_or_else(|| KeptMembers {
            set: member_set(members.test, width, Vec::new(), true),
            failed: None,
        }))
    }

    /// The members per key the block's candidates give, the key empty
    /// without `plan`
    fn group_members(
        &self,
        index: usize,
        members: &Members,
        plan: Option<&KeyedPlan>,
    ) -> Result<MemberKeys> {
        #[cfg(feature = "test-failpoints")]
        {
            crate::test_failpoints::prepared_exists_set_built();
            crate::test_failpoints::inner_table_read_whole();
            crate::test_failpoints::in_subquery_ran();
        }
        let sq = &self.prepared.subqueries[index];
        if let Some(order) = &sq.order {
            let rows =
                self.cut_rows(index, order, Some(&members.projection), CutReader::Members)?;
            let mut vm = self.blocks[index].vm.borrow_mut();
            let params = self.blocks[index].buffer.borrow();
            let (mut values, mut failed) = (Vec::with_capacity(rows.len() * members.width()), None);
            for row in rows {
                match self.cut_member(members, order, row, &mut vm, &params) {
                    Ok(member) => member.push_into(&mut values),
                    Err(e) => {
                        failed.get_or_insert(deferred(e)?);
                    }
                }
            }
            let set = member_set(members.test, members.width(), values, true);
            return Ok(std::iter::once((SmallVec::new(), KeptMembers { set, failed })).collect());
        }
        let mut vm = self.blocks[index].vm.borrow_mut();
        let params = self.blocks[index].buffer.borrow();
        let slots_failed = self.blocks[index].failed.borrow();
        let (pushdown, pushed_whole) = match plan {
            Some(plan) => (&plan.pushdown, plan.pushed_whole),
            None => (&sq.pushdown, sq.pushed_whole),
        };
        let values: Option<Vec<Value>> = pushdown.iter().map(|c| c.value(&params)).collect();
        let mut bound = None;
        if let Some(values) = values.filter(|_| !pushdown.is_empty() && slots_failed.is_empty()) {
            BoundPushdown::bind(pushdown, &mut bound, values);
        }
        let mut scanner = self.scan(index, bound.as_ref().map(BoundPushdown::expr))?;
        // A plan's keys take the place of the correlation equalities
        let candidates = sq.candidates.as_ref().filter(|_| plan.is_none());
        let decided =
            (sq.filter.is_none() && candidates.is_none()) || (bound.is_some() && pushed_whole);
        let mut groups: KeyMap<SmallVec<[Value; 1]>, MemberGroup> = KeyMap::default();
        'rows: while scanner.next() {
            self.ctx.charge(DeadlineSite::Block, 1)?;
            let row = scanner.row();
            let mut key: SmallVec<[Value; 1]> = SmallVec::new();
            for (column, _, _) in plan.map_or(&[][..], |plan| &plan.keys) {
                match row.get(*column) {
                    Some(value) if !value.is_null() => key.push(value.clone()),
                    _ => continue 'rows,
                }
            }
            let exec = self.exec_over(row, &params).with_subquery_executor(self);
            if let Some(candidates) = candidates.filter(|_| !decided)
                && !vm.execute_bool_checked(candidates, &exec)?
            {
                continue;
            }
            let passed = if decided {
                Ok(true)
            } else {
                self.passes_rest(sq, &mut vm, &exec, &slots_failed)
            };
            if let Ok(false) = passed {
                continue;
            }
            let group = groups.entry(key).or_default();
            let pushed =
                passed.and_then(|_| self.push_member(members, &mut vm, &exec, &mut group.0));
            if let Err(e) = pushed {
                group.1.get_or_insert(deferred(e)?);
            }
        }
        if let Some(err) = scanner.err() {
            return Err(err.clone());
        }
        Ok(groups
            .into_iter()
            .map(|(key, (values, failed))| {
                (
                    key,
                    KeptMembers {
                        set: member_set(members.test, members.width(), values, plan.is_none()),
                        failed,
                    },
                )
            })
            .collect())
    }

    /// The statement's rows an uncorrelated `column IN (b)` or `column NOT
    /// IN (b)` in its top-level AND may pass, read by the block's members,
    /// and whether each passes that conjunct. The members are read
    /// before the scan, as a block compared with a column there is; a
    /// member's error leaves the rows to the scan, which raises it
    fn rows_by_members(
        &self,
        table: &dyn Table,
        index: usize,
        column: usize,
        whole: bool,
        negated: bool,
        target: Option<usize>,
    ) -> Result<Option<(RowVec, bool)>> {
        if self.prepared.subqueries[index].member_set_test().is_none() {
            return Ok(None);
        }
        // An error reading the members belongs to the row that needs them
        let empty = Row::new();
        let read = self.read_member_set(index, &ExecuteContext::new(&empty), self.holes);
        if read.is_err() {
            return Ok(None);
        }
        let Some(BlockAnswer::Members(set)) = self.blocks[index].members.get() else {
            return Ok(None);
        };
        let MemberSet::SharedIn(set_of) = &set.set else {
            return Ok(None);
        };
        if set.failed.is_some() {
            return Ok(None);
        }
        let schema_column = &table.schema().columns[column];
        let Some((values, unknown)) =
            Executor::members_for_column(Some(schema_column.data_type), set_of)
        else {
            return Ok(None);
        };
        let name = &schema_column.name_lower;
        let values = values.iter().filter(|v| !v.is_null());
        if negated {
            // A member NULL or UNKNOWN to every value leaves NOT IN TRUE for no row
            if set_of.has_null() || unknown {
                return Ok(whole.then(|| (RowVec::new(), true)));
            }
            let rows = Executor::rows_without_members(
                table,
                name,
                &set.left_out,
                values,
                target.filter(|_| whole),
                self.ctx.deadline_of_call(),
            )?;
            return Ok(rows.map(|rows| (rows, true)));
        }
        let rows = Executor::rows_of_members(
            table,
            name,
            values,
            target.is_some(),
            target.filter(|_| whole),
            self.ctx.deadline_of_call(),
        )?;
        Ok(rows.map(|rows| (rows, true)))
    }

    /// A keyed IN block's answer to `value` for the buffer filled: no
    /// candidates for a NULL key or a key without rows
    fn keyed_members_answer(
        &self,
        index: usize,
        kept: &Kept,
        members: &Members,
        plan: &KeyedPlan,
        tested: &[Value],
    ) -> Result<Option<bool>> {
        if self.blocks[index].members.get().is_none() {
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::prepared_strategy_ran(
                crate::test_failpoints::PreparedStrategy::KeyedMembers,
            );
            let answer = self.kept(kept, || {
                self.group_members(index, members, Some(plan))
                    .map(|groups| BlockAnswer::KeyedMembers(CompactArc::new(groups)))
            })?;
            let _ = self.blocks[index].members.set(answer);
        }
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::prepared_exists_looked_up();
        let Some(BlockAnswer::KeyedMembers(groups)) = self.blocks[index].members.get() else {
            return Err(Error::internal("a keyed IN block's members not kept"));
        };
        let params = self.blocks[index].buffer.borrow();
        let no_candidates = Ok(Some(!members.test.decides()));
        if plan.keys.iter().any(|(_, slot, _)| params[*slot].is_null()) {
            return no_candidates;
        }
        let group = match plan.keys.as_slice() {
            [(_, slot, _)] => groups.get(std::slice::from_ref(&params[*slot])),
            keys => {
                let key: SmallVec<[Value; 4]> = keys
                    .iter()
                    .map(|(_, slot, _)| params[*slot].clone())
                    .collect();
                groups.get(key.as_slice())
            }
        };
        match group {
            Some(group) => group.answer_values(tested),
            None => no_candidates,
        }
    }
}

/// What a candidate gives a block's members: its SELECT value, or a row's
/// values
enum Member {
    Value(Value),
    Row(SmallVec<[Value; 2]>),
}

impl Member {
    /// A statement block's row as a member of `width` values
    fn of_row(row: Row, width: usize, read_as: Option<DataType>) -> Self {
        match width {
            1 => {
                let member = first_value(row);
                Member::Value(match read_as {
                    Some(column_type) => read_as_column(column_type, member),
                    None => member,
                })
            }
            _ => {
                let mut values = row.into_values();
                values.resize(width, Value::null_unknown());
                Member::Row(values.into_iter().collect())
            }
        }
    }

    /// Appends the member's values to `values`
    fn push_into(self, values: &mut Vec<Value>) {
        match self {
            Member::Value(value) => values.push(value),
            Member::Row(row) => values.extend(row),
        }
    }
}

/// A value tested against a block's members one at a time: a member that
/// settles the test ends it; else the first error one raised; else what
/// the members say, the test of no members included
struct MemberFold {
    op: CompareOp,
    decides: bool,
    any: bool,
    unknown: bool,
    failed: Option<Error>,
}

impl MemberFold {
    fn new(test: MemberTest) -> Self {
        debug_assert!(
            !matches!(test, MemberTest::One(_)),
            "a row compared with a block's one row reads all its rows first"
        );
        let (op, decides) = match test {
            MemberTest::In | MemberTest::One(_) => (CompareOp::Eq, true),
            MemberTest::Quantified(op, all) => (op, !all),
        };
        Self {
            op,
            decides,
            any: false,
            unknown: false,
            failed: None,
        }
    }

    /// The answer, once `member` settles the test
    fn member(&mut self, value: &Value, member: Result<Value>) -> Result<Option<bool>> {
        match member {
            Ok(member) => {
                self.any = true;
                match QuantifiedMembers::compares(self.op, value, &member) {
                    Some(answer) if answer == self.decides => return Ok(Some(answer)),
                    Some(_) => {}
                    None => self.unknown = true,
                }
            }
            Err(e) => self.fail(e)?,
        }
        Ok(None)
    }

    /// The answer, once a row block's `member` settles the test of `row`
    fn row(&mut self, row: &[Value], member: Result<SmallVec<[Value; 2]>>) -> Result<Option<bool>> {
        match member {
            Ok(member) => Ok(self.settle(self.op.compare_rows(row, &member))),
            Err(e) => self.fail(e).map(|_| None),
        }
    }

    /// [`Self::member`] or [`Self::row`], as `tested` and `member` are
    fn take(&mut self, tested: &[Value], member: Result<Member>) -> Result<Option<bool>> {
        match (tested, member) {
            ([value], Ok(Member::Value(member))) => self.member(value, Ok(member)),
            (row, Ok(Member::Row(member))) => self.row(row, Ok(member)),
            (_, Err(e)) => self.fail(e).map(|_| None),
            _ => Err(Error::internal("a block's members of another width")),
        }
    }

    /// The answer one member's comparison settles
    #[inline]
    fn settle(&mut self, answer: Option<bool>) -> Option<bool> {
        self.any = true;
        match answer {
            Some(answer) if answer == self.decides => Some(answer),
            Some(_) => None,
            None => {
                self.unknown = true;
                None
            }
        }
    }

    /// Keeps the first error a candidate raised; a cancel ends the test
    fn fail(&mut self, e: Error) -> Result<()> {
        let e = deferred(e)?;
        self.failed.get_or_insert(e);
        Ok(())
    }

    fn finish(self) -> Result<Option<bool>> {
        match self.failed {
            Some(e) => Err(e),
            None if !self.any => Ok(Some(!self.decides)),
            None => Ok((!self.unknown).then_some(!self.decides)),
        }
    }
}

impl PreparedRunner<'_> {
    /// The first value of every row an uncorrelated block that aggregates
    /// gives, run as a statement of its own under the run's view
    /// The rows of statement block `index` for the row it runs for, its
    /// slots filled and read as the statement's parameters
    fn block_statement(
        &self,
        index: usize,
        block: &StatementBlock,
        caller: &ExecuteContext,
        site: &HoleSet,
        read_ahead: bool,
    ) -> Result<Box<dyn crate::storage::traits::QueryResult>> {
        let statement = &block.run.statement;
        if block.volatile_key && statement.limit.is_some() {
            let kept = &self.blocks[index].counts;
            let counts = match kept.get() {
                Some(&counts) => counts,
                None => {
                    let counts = super::row_count::row_counts(statement, &self.ctx)?;
                    let counts = (counts.limit, counts.offset);
                    let _ = kept.set(counts);
                    counts
                }
            };
            if counts == (Some(0), 0) {
                if let Some(e) = &block.unbound {
                    return Err(e.clone());
                }
                return Ok(Box::new(super::result::ExecResult::empty()));
            }
        }
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::prepared_strategy_ran(
            crate::test_failpoints::PreparedStrategy::BlockStatement,
        );
        self.fill(index, &mut self.blocks[index].vm.borrow_mut(), caller, site)?;
        let ctx = self
            .ctx
            .with_slot_params(self.blocks[index].buffer.borrow().clone());
        self.executor.execute_select_with_plan(
            statement,
            &ctx,
            Some(&block.run.classification),
            Some(&block.run.compiled),
            super::query::CacheReadAhead::for_consumer(read_ahead),
        )
    }

    fn statement_values(&self, run: &StatementRun, width: usize) -> Result<Vec<Value>> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::prepared_strategy_ran(
            crate::test_failpoints::PreparedStrategy::Statement,
        );
        // Read whole below
        let mut result = self.executor.execute_select_with_plan(
            &run.statement,
            &self.ctx,
            Some(&run.classification),
            Some(&run.compiled),
            super::query::CacheReadAhead::Whole,
        )?;
        let mut values = Vec::new();
        while result.next() {
            Member::of_row(result.take_row(), width, None).push_into(&mut values);
        }
        match result.last_error() {
            Some(e) => Err(e),
            None => Ok(values),
        }
    }

    /// The context a grouped block's HAVING and SELECT expression read a
    /// slot row in, with the buffer filled for the call
    fn slot_context<'r>(&'r self, slot_row: &'r Row, params: &'r [Value]) -> ExecuteContext<'r> {
        self.exec_over(slot_row, params)
    }

    /// Whether a slot row passes the block's HAVING
    fn group_passes(
        &self,
        grouping: &Grouping,
        vm: &mut ExprVM,
        exec: &ExecuteContext,
    ) -> Result<bool> {
        match &grouping.having {
            Some(having) => vm.execute_bool_checked(having, exec),
            None => Ok(true),
        }
    }

    /// A grouped scalar block's value: the SELECT expression over the one
    /// slot row HAVING passes, NULL for none
    fn grouped_value(
        &self,
        index: usize,
        grouping: &Grouping,
        projection: &SharedProgram,
        caller: &ExecuteContext,
        site: &HoleSet,
    ) -> Result<Value> {
        self.with_groups(index, grouping, caller, site, |rows, params, vm| {
            let mut value = None;
            for slot_row in rows {
                let exec = self.slot_context(slot_row, params);
                if !self.group_passes(grouping, vm, &exec)? {
                    continue;
                }
                if value.is_some() {
                    return Err(more_than_one_row());
                }
                value = Some(vm.execute(projection, &exec)?);
            }
            Ok(value.unwrap_or_else(Value::null_unknown))
        })
    }

    /// Whether a slot row passes HAVING: TRUE at the first that does; else
    /// the first error HAVING raised; else FALSE
    fn any_group_passes(
        &self,
        grouping: &Grouping,
        rows: &[Row],
        params: &[Value],
        vm: &mut ExprVM,
    ) -> Result<bool> {
        let mut failed = None;
        for slot_row in rows {
            match self.group_passes(grouping, vm, &self.slot_context(slot_row, params)) {
                Ok(true) => return Ok(true),
                Ok(false) => {}
                Err(e) => {
                    failed.get_or_insert(deferred(e)?);
                }
            }
        }
        failed.map_or(Ok(false), Err)
    }

    /// `answer` over the block's slot rows for `row`, with the buffer they
    /// read and the block's VM: looked up in the run's keyed groups when it
    /// takes them, else aggregated for this call
    fn with_groups<T>(
        &self,
        index: usize,
        grouping: &Grouping,
        caller: &ExecuteContext,
        site: &HoleSet,
        answer: impl FnOnce(&[Row], &[Value], &mut ExprVM) -> Result<T>,
    ) -> Result<T> {
        self.fill(index, &mut self.blocks[index].vm.borrow_mut(), caller, site)?;
        if let Some(plan) = grouping.keyed.as_ref()
            && self.takes_keyed_set(index, plan)
            && self.keys_fit(index, plan)
        {
            if self.blocks[index].grouped.borrow().is_none() {
                let keys = self.grouped_keys(index, grouping, plan)?;
                *self.blocks[index].grouped.borrow_mut() = Some(keys);
            }
            let keys = self.blocks[index].grouped.borrow();
            let keys = keys
                .as_ref()
                .ok_or_else(|| Error::internal("a keyed block's groups not read"))?;
            let params = self.blocks[index].buffer.borrow();
            let group = if plan.keys.iter().any(|(_, slot, _)| params[*slot].is_null()) {
                None
            } else {
                match plan.keys.as_slice() {
                    [(_, slot, _)] => keys.groups.get(std::slice::from_ref(&params[*slot])),
                    many => {
                        let key: SmallVec<[Value; 4]> = many
                            .iter()
                            .map(|(_, slot, _)| params[*slot].clone())
                            .collect();
                        keys.groups.get(key.as_slice())
                    }
                }
            };
            let rows = match group {
                Some(Ok(rows)) => rows.as_slice(),
                Some(Err(e)) => return Err(e.clone()),
                None => keys.missing.as_slice(),
            };
            return answer(rows, &params, &mut self.blocks[index].vm.borrow_mut());
        }
        let rows = self.group_rows(index, grouping)?;
        let params = self.blocks[index].buffer.borrow();
        answer(&rows, &params, &mut self.blocks[index].vm.borrow_mut())
    }

    /// The block's slot rows for the buffer filled: every candidate its
    /// WHERE passes, fed to its group
    fn group_rows(&self, index: usize, grouping: &Grouping) -> Result<Vec<Row>> {
        self.ctx.charge(DeadlineSite::Block, 1)?;
        if let Some(rows) = self.index_count(index, grouping)? {
            return Ok(rows);
        }
        AggregatePath::PreparedBlock.taken();
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::prepared_strategy_ran(
            crate::test_failpoints::PreparedStrategy::Grouped,
        );
        let sq = &self.prepared.subqueries[index];
        let mut vm = self.blocks[index].vm.borrow_mut();
        let mut feed_vm = self.blocks[index].feed_vm.borrow_mut();
        let params = self.blocks[index].buffer.borrow();
        let pushed = self.bind_pushdown(index, &params);
        let mut scanner = if pushed {
            let bound = self.blocks[index].bound.borrow();
            self.point_or_scan(index, bound.as_ref().map(BoundPushdown::expr))?
        } else {
            self.scan(index, None)?
        };
        let decided = pushed && sq.pushed_whole;
        let no_row = Row::new();
        let call = (!grouping.extra.is_empty()).then(|| self.exec_over(&no_row, &params));
        let registry = global_registry();
        let mut groups =
            grouping.groups(0, call.as_ref().map(|exec| (&mut *vm, exec, registry)))?;
        let mut key = KeyReader::new(grouping, Vec::new());
        'rows: while scanner.next() {
            self.ctx.charge(DeadlineSite::Block, 1)?;
            let row = scanner.row();
            let exec = self.exec_over(row, &params).with_subquery_executor(self);
            if !decided {
                for program in sq.candidates.iter().chain(&sq.filter) {
                    if !vm.execute_bool_checked(program, &exec)? {
                        continue 'rows;
                    }
                }
            }
            if let Some(group) = key.group(grouping, &mut groups, row, &mut vm, &exec)? {
                grouping.feed(&mut groups, group, row, &exec, &mut feed_vm)?;
            }
        }
        if let Some(err) = scanner.err() {
            return Err(err.clone());
        }
        Ok(groups
            .into_rows()?
            .into_iter()
            .map(|(_, row)| row)
            .collect())
    }

    /// The slot row of a block whose calls count rows and whose WHERE is one
    /// equality an index holds, counted from the index's ids as the
    /// statement sees them; None when the index cannot answer for this call
    fn index_count(&self, index: usize, grouping: &Grouping) -> Result<Option<Vec<Row>>> {
        let sq = &self.prepared.subqueries[index];
        let (CallRead::CountByIndex, [equality]) = (grouping.read, sq.pushdown.as_slice()) else {
            return Ok(None);
        };
        let Some(table) = self.tables[index].as_ref().and_then(BlockInput::table) else {
            return Ok(None);
        };
        let params = self.blocks[index].buffer.borrow();
        // An equality with NULL holds for no row, a value read as NULL by
        // the column's type included
        let count = match equality.value(&params) {
            _ if equality.compares_null(&params) => 0,
            Some(key) if key.is_null() => 0,
            Some(key) => match self.key_count(index, table, equality, &key)? {
                Some(count) => count,
                None => return Ok(None),
            },
            None => return Ok(None),
        };
        drop(params);
        AggregatePath::IndexCount.taken();
        let count = CompiledAggregate::CountStar {
            count: i64::try_from(count).map_err(|_| Error::internal("a count past i64"))?,
        };
        let mut groups = grouping.groups(0, None)?;
        for run in groups.aggregates(0) {
            run.merge(&count);
        }
        Ok(Some(
            groups
                .into_rows()?
                .into_iter()
                .map(|(_, row)| row)
                .collect(),
        ))
    }

    /// How many rows the statement sees holding `key` in the column of
    /// `equality`, read from the ids its index holds for the key; None when
    /// the index cannot answer, the key crosses the column's type or the
    /// index moved while the ids were taken
    fn key_count(
        &self,
        index: usize,
        table: &dyn Table,
        equality: &PreparedComparison,
        key: &Value,
    ) -> Result<Option<usize>> {
        let Some(epoch) = table.index_view_epoch() else {
            return Ok(None);
        };
        let column = &table.schema().columns[equality.index];
        if crosses_inner_key(KeySide::of_kinds(kind::of_type(column.data_type)), key) {
            return Ok(None);
        }
        let mut held = self.blocks[index].count_ids.borrow_mut();
        let (ids, scratch) = &mut **held.get_or_insert_with(Box::default);
        ids.clear();
        // The cap bounds sealed reads; hot ids cost only their visibility
        let cap = match table.has_sealed_rows() {
            true => EQUALITY_CANDIDATE_CAP,
            false => usize::MAX,
        };
        let found = table.equality_candidates(&equality.column, key, cap, ids, scratch)?;
        if !matches!(found, Some(CappedEqual::Copied)) {
            return Ok(None);
        }
        let count =
            table.count_equal_candidates(ids, equality.index, key, usize::MAX, Some(epoch))?;
        // A key that held many rows does not keep their room for every call
        if ids.capacity() > COUNT_IDS_KEPT {
            *ids = Vec::new();
        }
        Ok((table.index_view_epoch() == Some(epoch)).then_some(count))
    }

    /// Every candidate of a keyed grouped block fed to its group under its
    /// key, in one pass. A row with a NULL key is no key's candidate; a key
    /// whose candidate raised an error answers with it
    fn grouped_keys(
        &self,
        index: usize,
        grouping: &Grouping,
        plan: &KeyedPlan,
    ) -> Result<GroupedKeys> {
        AggregatePath::PreparedBlock.taken();
        #[cfg(feature = "test-failpoints")]
        {
            crate::test_failpoints::prepared_strategy_ran(
                crate::test_failpoints::PreparedStrategy::KeyedGroups,
            );
            crate::test_failpoints::inner_table_read_whole();
        }
        let sq = &self.prepared.subqueries[index];
        let mut vm = self.blocks[index].vm.borrow_mut();
        let mut feed_vm = self.blocks[index].feed_vm.borrow_mut();
        let params = self.blocks[index].buffer.borrow();
        let values: Option<Vec<Value>> = plan.pushdown.iter().map(|c| c.value(&params)).collect();
        let mut bound = None;
        if let Some(values) = values.filter(|_| !plan.pushdown.is_empty()) {
            BoundPushdown::bind(&plan.pushdown, &mut bound, values);
        }
        let mut scanner = self.scan(index, bound.as_ref().map(BoundPushdown::expr))?;
        let decided = sq.filter.is_none() || (bound.is_some() && plan.pushed_whole);
        let prefix: Vec<usize> = plan.keys.iter().map(|(own, _, _)| *own).collect();
        let mut groups = grouping.groups(prefix.len(), None)?;
        let mut key = KeyReader::new(grouping, prefix.clone());
        let mut failed: KeyMap<SmallVec<[Value; 1]>, Error> = KeyMap::default();
        'rows: while scanner.next() {
            self.ctx.charge(DeadlineSite::Block, 1)?;
            let row = scanner.row();
            for column in &prefix {
                if row.get(*column).is_none_or(Value::is_null) {
                    continue 'rows;
                }
            }
            let exec = self.exec_over(row, &params).with_subquery_executor(self);
            let fed = (|| {
                if let (false, Some(filter)) = (decided, &sq.filter)
                    && !vm.execute_bool_checked(filter, &exec)?
                {
                    return Ok(());
                }
                match key.group(grouping, &mut groups, row, &mut vm, &exec)? {
                    Some(group) => grouping.feed(&mut groups, group, row, &exec, &mut feed_vm),
                    None => Ok(()),
                }
            })();
            if let Err(e) = fed {
                let at: SmallVec<[Value; 1]> = prefix
                    .iter()
                    .map(|column| {
                        row.get(*column)
                            .cloned()
                            .unwrap_or_else(Value::null_unknown)
                    })
                    .collect();
                failed.entry(at).or_insert(deferred(e)?);
            }
        }
        if let Some(err) = scanner.err() {
            return Err(err.clone());
        }
        let mut by_key: KeyMap<SmallVec<[Value; 1]>, Result<Vec<Row>>> = KeyMap::default();
        // A group's error belongs to its key alone
        for group in groups.into_group_results()? {
            match group {
                Ok(row) => {
                    let mut values = row.into_values();
                    let rest = values.split_off(prefix.len());
                    let rows = by_key
                        .entry(values.into_iter().collect())
                        .or_insert_with(|| Ok(Vec::new()));
                    if let Ok(rows) = rows {
                        rows.push(Row::from_values(rest));
                    }
                }
                Err((values, e)) => {
                    let at = values.into_iter().take(prefix.len()).collect();
                    failed.entry(at).or_insert(deferred(e)?);
                }
            }
        }
        for (at, e) in failed {
            by_key.insert(at, Err(e));
        }
        let missing = if grouping.items.is_empty() {
            let none = grouping.groups(0, None)?.into_rows()?;
            none.into_iter().map(|(_, row)| row).collect()
        } else {
            Vec::new()
        };
        Ok(GroupedKeys {
            groups: by_key,
            missing,
        })
    }
}
