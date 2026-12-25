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

//! Aggregation and GROUP BY Execution
//!
//! This module implements aggregation with GROUP BY and HAVING clauses:
//!
//! - Global aggregation (without GROUP BY): `SELECT COUNT(*) FROM table`
//! - Grouped aggregation: `SELECT category, SUM(amount) FROM sales GROUP BY category`
//! - HAVING clause: `SELECT category, SUM(amount) FROM sales GROUP BY category HAVING SUM(amount) > 100`

use crate::common::{KeyMap, KeySet};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
// SmallVec removed - Vec is faster due to spilled() check overhead in hot loops

use crate::common::deadline::DeadlineSite;
use crate::common::{CompactArc, CompactVec, StringMap};
use crate::core::{condition_truth, Result, Row, RowVec, Value};
use crate::functions::aggregate::{
    AggregateState, CallTemplate, ColumnsKey, CompiledAggregate, GroupKey, GroupedAggregates,
};
use crate::functions::scalar::TimeBucket;
use crate::parser::ast::*;
use crate::storage::traits::QueryResult;

use super::context::ExecutionContext;
use super::expr_key::ExprKey;
use super::expression::{run_params, ExprVM, SubqueryExecutor};
use super::prepared_select::PreparedCalls;
use super::query::uncopied_sort_inputs;
use super::result::ExecutorResult;
use super::utils::{
    bare_name, build_column_index_map, eq_folded, eq_names, item_name, item_spelled_name,
    qualified, qualified_index, qualified_key_index, shown_name, split_qualified,
};
use super::window::{HeldWindow, WindowOutput};
use super::Executor;

// Re-export for backward compatibility
pub use super::utils::{expression_contains_aggregate, is_aggregate_function};

/// Every path that builds an aggregate result. Each ends in
/// `finish_aggregation`, which records the path for the equivalence tests
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AggregatePath {
    General,
    /// One row from what the table keeps: counts, distinct counts, sums, bounds
    Stats,
    /// One row the table computes over the rows the WHERE passes
    StorageFiltered,
    /// One row fed by every row of the table
    GlobalScan,
    StorageGrouped,
    StreamingGroupBy,
    /// MIN or MAX read from an index's end
    IndexBound,
    /// A prepared subquery block that aggregates, per call or by key
    PreparedBlock,
    /// A prepared block's COUNT(*) of one indexed key, counted from the index
    IndexCount,
    /// The groups of a planned statement, fed by the rows its read passes
    HashGroups,
}

impl AggregatePath {
    /// Notes, under test-failpoints and for an EXPLAIN ANALYZE run, that this
    /// path answered; the shortcuts that do not end in `finish_aggregation`
    /// call it themselves
    #[inline]
    pub(crate) fn taken(self) {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::aggregate_path_taken(self as usize);
        super::path_trace::note("aggregate", self.name());
    }

    pub(crate) const fn name(self) -> &'static str {
        match self {
            AggregatePath::General => "general",
            AggregatePath::Stats => "stats",
            AggregatePath::StorageFiltered => "storage_filtered",
            AggregatePath::GlobalScan => "global_scan",
            AggregatePath::StorageGrouped => "storage_grouped",
            AggregatePath::StreamingGroupBy => "streaming_group_by",
            AggregatePath::IndexBound => "index_bound",
            AggregatePath::PreparedBlock => "prepared_block",
            AggregatePath::IndexCount => "index_count",
            AggregatePath::HashGroups => "hash_groups",
        }
    }
}

#[cfg(any(test, feature = "test-failpoints"))]
impl AggregatePath {
    pub(crate) const ALL: [AggregatePath; 10] = [
        AggregatePath::General,
        AggregatePath::Stats,
        AggregatePath::StorageFiltered,
        AggregatePath::GlobalScan,
        AggregatePath::StorageGrouped,
        AggregatePath::StreamingGroupBy,
        AggregatePath::IndexBound,
        AggregatePath::PreparedBlock,
        AggregatePath::IndexCount,
        AggregatePath::HashGroups,
    ];
}

/// What the slot rows of an aggregate result stand for
#[derive(Clone, Copy)]
pub(crate) struct AggregateSlots<'a> {
    pub stmt: &'a SelectStatement,
    /// The statement as written, when lifting subqueries rewrote `stmt`
    pub written_stmt: &'a SelectStatement,
    pub aggregations: &'a [SqlAggregateFunction],
    pub group_by_count: usize,
    /// The columns of the rows aggregated, which the statement may read
    /// only through its groups
    pub source_columns: &'a [String],
    /// The statement's blocks, which answer its SELECT list's subqueries
    pub blocks: Option<&'a dyn SubqueryExecutor>,
    /// The output names a plan found for a SELECT list of nothing but the
    /// one row's calls, see [`Executor::calls_alone`]
    pub alone: Option<&'a CompactArc<Vec<String>>>,
    /// The prepared statement's calls, which hold its SELECT list's projection
    pub held: Option<&'a PreparedCalls>,
}

/// What a prepared statement holds for a run of its calls: the calls, and
/// its source columns by name
#[derive(Clone, Copy, Default)]
pub(crate) struct HeldNames<'a> {
    pub calls: Option<&'a PreparedCalls>,
    pub map: Option<&'a StringMap<usize>>,
}

/// A SELECT list over the slot rows it was built for: the rows as they
/// are, each name `Same` lists spelled as its item, or each item read from
/// its slot or computed
#[derive(Debug)]
pub(crate) enum PostProjection {
    Same(Vec<(usize, String)>),
    Project(Vec<String>, Vec<SlotRead>),
}

/// How a projected item reads a slot row
#[derive(Debug)]
pub(crate) enum SlotRead {
    /// The slot's value, NULL for None or past the row
    Slot(Option<usize>),
    Program(super::expression::SharedProgram),
}

/// A program over aggregate slot rows: `aliases` read a group item or
/// aggregate from its slot by identity; its subqueries run as the
/// statement's blocks when `blocks`, and `params` fold when it serves only
/// the execution they belong to
pub(crate) fn compile_over_slots(
    expr: &Expression,
    columns: &[String],
    registry: &crate::functions::FunctionRegistry,
    aliases: Option<&KeyMap<ExprKey, usize>>,
    blocks: bool,
    params: Option<&[Value]>,
) -> Result<super::expression::SharedProgram> {
    compile_over(
        expr,
        (columns, &[]),
        registry,
        aliases,
        blocks,
        params,
        false,
    )
}

/// [`compile_over_slots`] over the groups of `stmt`: under its GROUP BY a
/// GROUPING() call `slots` binds to no flag reads 0
pub(crate) fn compile_over_groups(
    expr: &Expression,
    (stmt, columns): (&SelectStatement, &[String]),
    registry: &crate::functions::FunctionRegistry,
    slots: &KeyMap<ExprKey, usize>,
    blocks: bool,
    params: Option<&[Value]>,
) -> Result<super::expression::SharedProgram> {
    let grouped = has_group_by(stmt);
    compile_over(
        expr,
        (columns, &[]),
        registry,
        Some(slots),
        blocks,
        params,
        grouped,
    )
}

/// Whether `stmt` has a GROUP BY, of items or of grouping sets
pub(crate) fn has_group_by(stmt: &SelectStatement) -> bool {
    !stmt.group_by.columns.is_empty() || stmt.group_by.modifier != GroupByModifier::None
}

/// [`compile_over_slots`] over a grouped statement's source row, a name
/// that resolves to one of the `repeated` columns refused as ambiguous
fn compile_over_source(
    expr: &Expression,
    (columns, repeated): (&[String], &[usize]),
    registry: &crate::functions::FunctionRegistry,
    blocks: bool,
    params: Option<&[Value]>,
) -> Result<super::expression::SharedProgram> {
    compile_over(
        expr,
        (columns, repeated),
        registry,
        None,
        blocks,
        params,
        false,
    )
}

fn compile_over(
    expr: &Expression,
    (columns, repeated): (&[String], &[usize]),
    registry: &crate::functions::FunctionRegistry,
    aliases: Option<&KeyMap<ExprKey, usize>>,
    blocks: bool,
    params: Option<&[Value]>,
    grouped: bool,
) -> Result<super::expression::SharedProgram> {
    let mut compile =
        super::expression::CompileContext::new(columns, registry).refusing_repeated(repeated);
    if blocks {
        compile = compile.with_prepared_subqueries();
    }
    if let Some(params) = params {
        compile = compile.with_params(params);
    }
    if grouped {
        compile = compile.over_groups();
    }
    if let Some(aliases) = aliases {
        compile = compile.with_expression_aliases(
            aliases
                .iter()
                .map(|(&key, &slot)| (key, slot as u16))
                .collect(),
        );
    }
    super::expression::ExprCompiler::new(&compile)
        .compile(expr)
        .map(CompactArc::new)
        .map_err(|e| match e {
            super::expression::CompileError::Ambiguous(name) => {
                super::prepared_select::ambiguous_column(&name)
            }
            e => crate::core::Error::internal(format!("Compile error: {}", e)),
        })
}

/// A program over the pair of rows a join reads, `left`'s columns then
/// `right`'s
pub(crate) fn compile_over_pair(
    expr: &Expression,
    left: &[String],
    right: &[String],
) -> Result<super::expression::SharedProgram> {
    let registry = crate::functions::registry::global_registry();
    let compile = super::expression::CompileContext::new(left, registry).with_second_row(right);
    super::expression::ExprCompiler::new(&compile)
        .compile(expr)
        .map(CompactArc::new)
        .map_err(|e| crate::core::Error::internal(format!("Compile error: {}", e)))
}

/// The VM context for one slot row of `ctx`'s statement
pub(crate) fn slot_context<'a>(
    row: &'a Row,
    ctx: &'a ExecutionContext,
) -> super::expression::ExecuteContext<'a> {
    run_context(row, ctx, None)
}

/// The VM context for `row` in `ctx`'s statement, its subqueries answered
/// by the statement's `blocks`
#[inline(always)]
pub(crate) fn run_context<'a>(
    row: &'a Row,
    ctx: &'a ExecutionContext,
    blocks: Option<&'a dyn SubqueryExecutor>,
) -> super::expression::ExecuteContext<'a> {
    super::expression::ExecuteContext::new(row).with_run(ctx.params(), ctx.transaction_id(), blocks)
}

/// The parameters a slot row's programs read, see [`run_params`]
pub(crate) fn slot_params<'a>(
    ctx: &'a ExecutionContext,
    blocks: Option<&'a dyn SubqueryExecutor>,
) -> &'a [Value] {
    run_params(ctx.params(), blocks)
}
/// Represents a grouping set for ROLLUP/CUBE operations
/// Each grouping set specifies which columns are active (included in grouping)
/// For ROLLUP(a, b), we get: [true, true], [true, false], [false, false]
#[derive(Clone, Debug)]
struct GroupingSet {
    /// For each GROUP BY column, whether it's included in this grouping level
    /// If false, the column value will be NULL in the output (rolled up)
    active_columns: Vec<bool>,
}

/// A GROUP BY key a table can read: a column by its lowercase name, its
/// bucket when the key is a DATE_TRUNC or TIME_TRUNC of it, or the
/// expression over it the key is, with the name and the expression of the
/// key's slot
pub(crate) struct GroupName {
    pub(crate) column: String,
    pub(crate) bucket: Option<(KeyOf, String, ExprKey)>,
}

/// What a GROUP BY key reads of its column: a bucket, the expression it is
/// written as beside it, or an expression that reads no other column
pub(crate) enum KeyOf {
    Bucket(TimeBucket, Expression),
    Computed(Expression),
}

/// The lowercase column an expression reads when it reads one, unqualified,
/// and nothing else a table cannot read
fn sole_column(expr: &Expression) -> Option<String> {
    fn walk(expr: &Expression, column: &mut Option<String>) -> Option<()> {
        match expr {
            Expression::Identifier(id) => match column {
                Some(held) if *held != *id.value_lower => return None,
                Some(_) => {}
                None => *column = Some(id.value_lower.to_string()),
            },
            Expression::QualifiedIdentifier(_) => return None,
            _ => {}
        }
        expr.try_for_each_child(&mut |child| walk(child, column).ok_or(()))
            .ok()
    }
    let mut column = None;
    walk(expr, &mut column)?;
    column
}

/// The bucket and the lowercase column of a DATE_TRUNC or TIME_TRUNC of an
/// unqualified column by a text literal the call accepts
pub(crate) fn bucket_of(expr: &Expression) -> Option<(TimeBucket, String)> {
    let Expression::FunctionCall(call) = expr else {
        return None;
    };
    if call.is_distinct || !call.order_by.is_empty() || call.filter.is_some() {
        return None;
    }
    match call.arguments.as_slice() {
        [Expression::StringLiteral(unit), Expression::Identifier(column)]
            if unit.type_hint.is_none() =>
        {
            TimeBucket::of_call(&call.function, &unit.value)
                .map(|bucket| (bucket, column.value_lower.to_string()))
        }
        _ => None,
    }
}

/// The expressions `stmt` groups by, in the order its groups hold them:
/// GROUPING SETS's each once, as it first appears
pub(crate) fn grouping_items(stmt: &SelectStatement) -> Vec<&Expression> {
    match &stmt.group_by.modifier {
        GroupByModifier::GroupingSets(sets) => {
            let mut seen = KeySet::default();
            sets.iter()
                .flatten()
                .filter(|expr| seen.insert(ExprKey::of(expr)))
                .collect()
        }
        _ => stmt.group_by.columns.iter().collect(),
    }
}

/// The SELECT item of `stmt` the GROUP BY key `key` names: the last item
/// holding no aggregate whose alias it is written as, or its position
pub(crate) fn grouped_item(stmt: &SelectStatement, key: &Expression) -> Option<usize> {
    match key {
        Expression::Identifier(id) => stmt.columns.iter().rposition(|col| {
            matches!(col, Expression::Aliased(aliased)
                if aliased.alias.value_lower == id.value_lower
                    && !expression_contains_aggregate(&aliased.expression))
        }),
        Expression::IntegerLiteral(lit) => usize::try_from(lit.value)
            .ok()
            .filter(|at| (1..=stmt.columns.len()).contains(at))
            .map(|at| at - 1),
        _ => None,
    }
}

/// The identity of a GROUP BY item
fn group_by_item_key(item: &GroupByItem) -> ExprKey {
    match item {
        GroupByItem::Column(name) => ExprKey::column(name),
        GroupByItem::Expression { expr, .. } => ExprKey::of(expr),
    }
}

/// The error of a column a query that aggregates reads outside its groups
pub(crate) fn ungrouped_column(name: &str) -> crate::core::Error {
    crate::core::Error::internal(format!(
        "Compile error: {}",
        super::expression::CompileError::ColumnNotFound(name.to_string())
    ))
}

/// The error of a GROUP BY key that is or holds an aggregate call, however
/// the key is written: as the call, by position or by its item's alias
pub(crate) fn aggregate_group_key() -> crate::core::Error {
    crate::core::Error::invalid_argument("an aggregate function cannot be a GROUP BY key")
}

/// Whether the GROUP BY key `written` is a bare name that, `binds` false,
/// binds to no column, enclosing column or other SELECT alias, and is the
/// alias of an item of `select` holding an aggregate: the one rule every
/// path refuses such a key by
pub(crate) fn aggregate_alias_key(
    written: Option<&Expression>,
    select: &[Expression],
    binds: bool,
) -> bool {
    let Some(Expression::Identifier(name)) = written else {
        return false;
    };
    !binds
        && select.iter().any(|item| {
            matches!(item, Expression::Aliased(aliased)
                if eq_names(&aliased.alias.value, &name.value)
                    && expression_contains_aggregate(&aliased.expression))
        })
}

/// The error the grouped `stmt` raises when it runs over `source` and reads
/// a column outside its groups, raised without running it
pub(crate) fn check_grouped_reads(
    executor: &Executor,
    stmt: &SelectStatement,
    source: &[String],
) -> Result<()> {
    let items = executor.parse_group_by(stmt, source)?;
    match ungrouped_read(stmt, &items, source, false) {
        Some(name) => Err(ungrouped_column(&name)),
        None => Ok(()),
    }
}

/// The positions of `columns` whose name another column carries, folded as
/// the compiler folds a name; empty, allocating nothing, when none is
pub(crate) fn repeated_columns(columns: &[String]) -> Vec<usize> {
    let mut repeated = Vec::new();
    for (at, name) in columns.iter().enumerate() {
        if columns
            .iter()
            .enumerate()
            .any(|(other, column)| other != at && eq_names(name, column))
        {
            repeated.push(at);
        }
    }
    repeated
}

/// A column of `source` that `stmt` reads outside every GROUP BY item and
/// aggregate call, in its SELECT list, HAVING, DISTINCT ON or ORDER BY. Each
/// name binds as the compiler binds it; a HAVING name or a bare DISTINCT ON
/// or ORDER BY name a SELECT alias carries is the alias's. `keyed` where the
/// SELECT list carries each DISTINCT ON key holding a subquery, its blocks
/// prepared as the GROUP BY's: the key is read there, not as written
fn ungrouped_read(
    stmt: &SelectStatement,
    items: &[GroupByItem],
    source: &[String],
    keyed: bool,
) -> Option<String> {
    use std::cell::OnceCell;
    let grouped_exprs: smallvec::SmallVec<[ExprKey; 4]> = items
        .iter()
        .filter_map(|item| match item {
            GroupByItem::Expression { expr, .. } => Some(ExprKey::of(expr)),
            GroupByItem::Column(_) => None,
        })
        .collect();
    let skip = |expr: &Expression| match expr {
        Expression::FunctionCall(call) if is_aggregate_function(&call.function) => true,
        _ => !grouped_exprs.is_empty() && grouped_exprs.contains(&ExprKey::of(expr)),
    };
    // A reference spelled as a group column binds as that column does
    let spelled_grouped = |reference: &Expression| {
        items.iter().any(|item| match (item, reference) {
            (GroupByItem::Column(c), Expression::Identifier(id)) => eq_names(c, &id.value),
            (GroupByItem::Column(c), Expression::QualifiedIdentifier(q)) => split_qualified(c)
                .is_some_and(|(table, name)| {
                    eq_names(table, &q.qualifier.value) && eq_names(name, &q.name.value)
                }),
            _ => false,
        })
    };
    let compile: OnceCell<super::expression::CompileContext<'_>> = OnceCell::new();
    let column_of = |reference: &Expression| {
        let compile = compile.get_or_init(|| {
            super::expression::CompileContext::new(
                source,
                crate::functions::registry::global_registry(),
            )
        });
        compile.reference(reference).and_then(|r| r.row_column())
    };
    let grouped_columns: OnceCell<smallvec::SmallVec<[Option<u16>; 4]>> = OnceCell::new();
    let is_alias = |reference: &Expression| match reference {
        Expression::Identifier(id) => stmt
            .columns
            .iter()
            .any(|c| matches!(c, Expression::Aliased(a) if a.alias.value_lower == id.value_lower)),
        _ => false,
    };
    let mut found = None;
    let mut check = |reference: &Expression, aliases: bool| {
        if found.is_some() || spelled_grouped(reference) || (aliases && is_alias(reference)) {
            return;
        }
        let Some(column) = column_of(reference) else {
            return;
        };
        let grouped = grouped_columns.get_or_init(|| {
            items
                .iter()
                .filter_map(|item| match item {
                    GroupByItem::Column(name) => Some(column_of(&Expression::Identifier(
                        crate::parser::ast::Identifier::new(
                            crate::parser::token::Token::new(
                                crate::parser::token::TokenType::Identifier,
                                name,
                                crate::parser::token::Position::default(),
                            ),
                            name.as_str(),
                        ),
                    ))),
                    GroupByItem::Expression { expr, .. } => column_of(expr).map(Some),
                })
                .collect()
        });
        if !grouped.contains(&Some(column)) {
            found = Some(match reference {
                Expression::Identifier(id) => id.value.to_string(),
                other => other.to_string(),
            });
        }
    };
    for column in &stmt.columns {
        super::utils::visit_column_refs_outside(column, &skip, &mut |r| check(r, false));
    }
    if let Some(having) = stmt.having.as_deref() {
        super::utils::visit_column_refs_outside(having, &skip, &mut |r| check(r, true));
    }
    // A set operation's DISTINCT ON keys read its first branch's items alone
    for key in (stmt.distinct_on.iter()).filter(|_| stmt.set_operations.is_empty()) {
        if !is_alias(key) && !(keyed && Executor::has_subqueries(key)) {
            super::utils::visit_column_refs_outside(key, &skip, &mut |r| check(r, false));
        }
    }
    for ob in &stmt.order_by {
        if super::utils::order_by_names_an_alias(&ob.expression, stmt) {
            continue;
        }
        super::utils::visit_column_refs_outside(&ob.expression, &skip, &mut |r| check(r, false));
    }
    found
}

/// The slot of each group item and aggregate in an aggregated row, which
/// holds the group items first and the aggregates after them; a SELECT
/// alias names its expression's slot, unless a group column, qualified or
/// not, has that name
pub(crate) fn aggregate_slot_keys(
    group_items: &[GroupByItem],
    aggregations: &[SqlAggregateFunction],
    select: &[Expression],
) -> KeyMap<ExprKey, usize> {
    let mut slots = KeyMap::default();
    for (i, item) in group_items.iter().enumerate() {
        slots.entry(group_by_item_key(item)).or_insert(i);
    }
    for (i, agg) in aggregations.iter().enumerate() {
        slots.entry(agg.key).or_insert(group_items.len() + i);
    }
    // The alias comes lowercased; the column keeps its written spelling
    let names_a_group_column = |alias_lower: &str| {
        group_items.iter().any(|item| match item {
            GroupByItem::Column(name) => eq_folded(bare_name(name), alias_lower),
            GroupByItem::Expression { .. } => false,
        })
    };
    for col in select {
        if let Expression::Aliased(aliased) = col {
            if names_a_group_column(&aliased.alias.value_lower) {
                continue;
            }
            if let Some(&slot) = slots.get(&ExprKey::of(&aliased.expression)) {
                slots
                    .entry(ExprKey::column(&aliased.alias.value))
                    .or_insert(slot);
            }
        }
    }
    slots
}

/// The GROUP BY item a `reference` to the source column `column` reads, of
/// the items `held` says hold it: the one it is or a SELECT alias of one
/// names, by `item_keys`, or its name binds to over the items' own names in
/// `item_names`, else the first
pub(crate) fn group_item_read(
    reference: &Expression,
    column: usize,
    held: &[Option<usize>],
    item_keys: &KeyMap<ExprKey, usize>,
    item_names: &super::expression::CompileContext<'_>,
) -> Option<usize> {
    let holds = |item: &usize| held.get(*item) == Some(&Some(column));
    let named = item_keys.get(&ExprKey::of(reference)).copied().or_else(|| {
        item_names
            .reference(reference)
            .and_then(|reference| reference.row_column())
            .map(usize::from)
    });
    named.filter(holds).or_else(|| (0..held.len()).find(holds))
}

/// The qualifier and name of the column `item` groups by, as written; None
/// for an item grouped by any other expression
fn column_parts(item: &GroupByItem) -> Option<(Option<&str>, &str)> {
    match item {
        GroupByItem::Column(name) => Some((
            split_qualified(name).map(|(table, _)| table),
            bare_name(name),
        )),
        GroupByItem::Expression { expr, .. } => match expr {
            Expression::Identifier(id) => Some((None, &id.value)),
            Expression::QualifiedIdentifier(qid) => {
                Some((Some(&qid.qualifier.value), &qid.name.value))
            }
            _ => None,
        },
    }
}

/// Whether two items group by the same column written alike, its names
/// lowered as a column binds
fn same_column(a: &GroupByItem, b: &GroupByItem) -> bool {
    match (column_parts(a), column_parts(b)) {
        (Some((a_table, a_name)), Some((b_table, b_name))) => {
            eq_names(a_name, b_name)
                && match (a_table, b_table) {
                    (Some(a), Some(b)) => eq_names(a, b),
                    (None, None) => true,
                    _ => false,
                }
        }
        _ => false,
    }
}

/// The GROUPING() calls `expr` writes, at any depth
fn grouping_calls<'e>(expr: &'e Expression, out: &mut Vec<&'e FunctionCall>) {
    match expr {
        Expression::FunctionCall(call) if call.function.eq_ignore_ascii_case("GROUPING") => {
            out.push(call)
        }
        Expression::Aliased(aliased) => return grouping_calls(&aliased.expression, out),
        _ => {}
    }
    let _ = super::prepared_select::for_each_child(expr, &mut |child| {
        grouping_calls(child, out);
        Ok(())
    });
}

/// The GROUPING() calls `stmt` writes in its SELECT list, HAVING, ORDER BY,
/// DISTINCT ON and window clauses
fn statement_grouping_calls(stmt: &SelectStatement) -> Vec<&FunctionCall> {
    let mut calls = Vec::new();
    let order = stmt.order_by.iter().map(|o| &o.expression);
    let windows = stmt.window_defs.iter().flat_map(|w| w.expressions());
    for expr in stmt
        .columns
        .iter()
        .chain(stmt.having.as_deref())
        .chain(order)
        .chain(&stmt.distinct_on)
        .chain(windows)
    {
        grouping_calls(expr, &mut calls);
    }
    calls
}

/// The function calls `expr` writes, at any depth
fn function_calls<'e>(expr: &'e Expression, out: &mut Vec<&'e FunctionCall>) {
    match expr {
        Expression::FunctionCall(call) => out.push(call),
        Expression::Aliased(aliased) => return function_calls(&aliased.expression, out),
        _ => {}
    }
    let _ = super::prepared_select::for_each_child(expr, &mut |child| {
        function_calls(child, out);
        Ok(())
    });
}

/// The one-argument GROUPING() calls whose flags `call` reads: itself, or
/// one per argument of a GROUPING() call of several, whose value is their
/// bits; any other call is itself
pub(crate) fn grouping_flag_calls(
    call: &FunctionCall,
) -> smallvec::SmallVec<[std::borrow::Cow<'_, FunctionCall>; 1]> {
    use std::borrow::Cow;
    if call.arguments.len() < 2 || !call.function.eq_ignore_ascii_case("GROUPING") {
        return smallvec::smallvec![Cow::Borrowed(call)];
    }
    (call.arguments.iter())
        .map(|arg| {
            Cow::Owned(FunctionCall {
                token: call.token.clone(),
                function: call.function.clone(),
                arguments: vec![arg.clone()],
                is_distinct: false,
                order_by: Vec::new(),
                filter: None,
            })
        })
        .collect()
}

/// Whether the sort computes `key` of `stmt` over its rows: not a name, a
/// position, an aggregate or an expression a SELECT item computes
fn computed_sort_key(stmt: &SelectStatement, key: &Expression) -> bool {
    match key {
        Expression::Identifier(_)
        | Expression::QualifiedIdentifier(_)
        | Expression::IntegerLiteral(_) => false,
        Expression::FunctionCall(call) if is_aggregate_function(&call.function) => false,
        _ => Executor::item_computing(stmt, key).is_none(),
    }
}

/// Into `read`, each expression `expr` writes outside its aggregate calls,
/// itself included, that `slots` holds and that is no name, with its slot
fn held_expressions(
    expr: &Expression,
    slots: &KeyMap<ExprKey, usize>,
    read: &mut Vec<(ExprKey, usize)>,
) {
    match expr {
        Expression::Identifier(_) | Expression::QualifiedIdentifier(_) => return,
        Expression::FunctionCall(call) if is_aggregate_function(&call.function) => return,
        _ => {}
    }
    let key = ExprKey::of(expr);
    if let Some(&slot) = slots.get(&key) {
        if !read.iter().any(|(read, _)| *read == key) {
            read.push((key, slot));
        }
        return;
    }
    let _ = super::prepared_select::for_each_child(expr, &mut |child| {
        held_expressions(child, slots, read);
        Ok(())
    });
}

/// Each call `stmt`'s ORDER BY or DISTINCT ON writes whose value `slots`
/// holds per group, a GROUPING() flag or an aggregate, and each GROUP BY
/// expression a computed key writes, once, with its slot, but one whose
/// SELECT item the sort reads it from: a hidden one, or an aggregate
pub(crate) fn sort_key_call_slots(
    stmt: &SelectStatement,
    slots: &KeyMap<ExprKey, usize>,
) -> Vec<(ExprKey, usize)> {
    let mut calls = Vec::new();
    let order = stmt.order_by.iter().map(|ob| &ob.expression);
    for key in order.chain(&stmt.distinct_on) {
        function_calls(key, &mut calls);
    }
    let mut read: Vec<(ExprKey, usize)> = Vec::new();
    for call in calls.iter().flat_map(|call| grouping_flag_calls(call)) {
        let key = ExprKey::of_call(&call);
        if let Some(&slot) = slots.get(&key)
            && !read.iter().any(|(read, _)| *read == key)
        {
            read.push((key, slot));
        }
    }
    let order = stmt.order_by.iter().map(|ob| &ob.expression);
    for key in order.chain(&stmt.distinct_on) {
        if !slots.is_empty() && computed_sort_key(stmt, key) {
            held_expressions(key, slots, &mut read);
        }
    }
    let read_from = |item: &Expression, key: ExprKey| match item {
        Expression::Aliased(aliased) => {
            ExprKey::from_hidden_column_name(&aliased.alias.value) == Some(key)
                || is_aggregate_call(&aliased.expression) && ExprKey::of(item) == key
        }
        _ => is_aggregate_call(item) && ExprKey::of(item) == key,
    };
    read.retain(|(key, _)| !stmt.columns.iter().any(|item| read_from(item, *key)));
    read
}

fn is_aggregate_call(expr: &Expression) -> bool {
    matches!(expr, Expression::FunctionCall(call) if is_aggregate_function(&call.function))
}

/// The slot of `slots`, the group items and the aggregates, whose value the
/// SELECT item `item` shows: the sort's rows hold it there, once
pub(crate) fn item_slot(item: &Expression, slots: &KeyMap<ExprKey, usize>) -> Option<usize> {
    match slots.is_empty() {
        true => None,
        false => slots.get(&ExprKey::of(item)).copied(),
    }
}

/// The column references `expr` writes outside its subqueries, at any depth
pub(crate) fn column_refs<'e>(expr: &'e Expression, out: &mut Vec<&'e Expression>) {
    if let Expression::Identifier(_) | Expression::QualifiedIdentifier(_) = expr {
        return out.push(expr);
    }
    let _ = super::prepared_select::for_each_child(expr, &mut |child| {
        column_refs(child, out);
        Ok(())
    });
}

/// A name's qualifier, when its text carries one, and its own name
fn qualified_parts(name: &str) -> (Option<&str>, &str) {
    split_qualified(name).map_or((None, name), |(table, name)| (Some(table), name))
}

/// The columns of `source` that a name of `names` could read, in order:
/// each one it spells and the first of each table it qualifies, over which
/// it resolves as it does over all of `source`
fn columns_named(source: &[String], names: &[(Option<&str>, &str)]) -> Vec<String> {
    let mut tables: smallvec::SmallVec<[&str; 4]> = smallvec::SmallVec::new();
    let mut kept = Vec::new();
    for column in source {
        let (table, name) = qualified_parts(column);
        let first_of_table = table.filter(|table| {
            !tables.iter().any(|seen| eq_names(seen, table))
                && names
                    .iter()
                    .any(|(q, _)| q.is_some_and(|q| eq_names(q, table)))
        });
        if let Some(table) = first_of_table {
            tables.push(table);
        }
        if first_of_table.is_some() || names.iter().any(|(_, n)| eq_names(n, name)) {
            kept.push(column.clone());
        }
    }
    kept
}

/// Represents a GROUP BY item - either a column reference or an expression
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum GroupByItem {
    /// Simple column reference by name
    Column(String),
    /// Complex expression that needs to be evaluated
    Expression {
        /// The expression to evaluate
        expr: Expression,
        /// Display name for the result column (from alias if available)
        display_name: String,
    },
}

/// Represents the source of a column in post-aggregation processing
#[derive(Clone, Debug)]
enum ColumnSource {
    /// Column comes directly from aggregation result
    AggColumn(String),
    /// The aggregated row's slot holding this group item or aggregate
    AggSlot(usize),
    /// Column needs to be evaluated from an expression (boxed to reduce enum size)
    Expression(Box<Expression>),
}

/// Represents an aggregate function call in a SELECT list
#[derive(Clone, Debug)]
pub struct SqlAggregateFunction {
    /// Function name (COUNT, SUM, AVG, MIN, MAX, etc.)
    pub name: String,
    /// Column name the function operates on (* for COUNT(*))
    pub column: String,
    /// Pre-computed lowercase column name for index lookups
    pub column_lower: String,
    /// Alias for the result column
    pub alias: Option<String>,
    /// Whether DISTINCT is specified
    pub distinct: bool,
    /// Extra arguments (e.g., separator for STRING_AGG)
    pub extra_args: Vec<Value>,
    /// Whether the call writes arguments after the first, read or not
    pub(crate) extra_written: bool,
    /// The error an extra argument gave when evaluated, the result of
    /// every group that reads this call
    pub(crate) extra_error: Option<crate::core::Error>,
    /// The extra arguments as written when one is not a literal, which a
    /// subquery block evaluates for each call; None otherwise
    pub(crate) extra_exprs: Option<Box<[Expression]>>,
    /// The extra arguments when one of them is not one value for the call,
    /// all then read for each row as the first is
    pub(crate) row_args: Option<Box<[Expression]>>,
    /// The expression to evaluate for each row (for SUM(val * 2), AVG(a + b), etc.)
    /// If None, use column directly; if Some, evaluate expression first
    pub expression: Option<Expression>,
    /// ORDER BY clause for ordered-set aggregates like STRING_AGG
    pub order_by: Vec<crate::parser::ast::OrderByExpression>,
    /// FILTER clause condition - only accumulate rows where this is true
    pub filter: Option<Expression>,
    /// Whether this aggregate is hidden (only used for ORDER BY, not in SELECT)
    pub hidden: bool,
    /// The identity of the call, shared by every place that writes it alike
    pub(crate) key: ExprKey,
}

impl SqlAggregateFunction {
    /// The modifiers this call carries
    pub(crate) fn modifiers(&self) -> Modifiers {
        let mut modifiers = Modifiers::NONE;
        if self.distinct {
            modifiers = modifiers.and(Modifiers::DISTINCT);
        }
        if self.filter.is_some() {
            modifiers = modifiers.and(Modifiers::FILTER);
        }
        if !self.order_by.is_empty() {
            modifiers = modifiers.and(Modifiers::ORDER_BY);
        }
        if self.expression.is_some() {
            modifiers = modifiers.and(Modifiers::EXPRESSION);
        }
        if self.row_args.is_some() {
            modifiers = modifiers.and(Modifiers::ROW_ARGS);
        } else if self.extra_written {
            modifiers = modifiers.and(Modifiers::EXTRA_ARGS);
        }
        modifiers
    }

    /// Whether a path implementing `supported` may answer this call
    pub(crate) fn answered_with(&self, supported: Modifiers) -> bool {
        self.modifiers().within(supported)
    }

    /// The column FIRST or LAST of a column orders by and its order, when
    /// the call has one ORDER BY key, an unqualified column, and no modifier
    /// but DISTINCT, which leaves its answer as it is
    pub(crate) fn order_column(&self) -> Option<(&str, crate::functions::AggregateOrder)> {
        if !matches!(self.name.as_str(), "FIRST" | "LAST")
            || !self.answered_with(Modifiers::ORDER_BY.and(Modifiers::DISTINCT))
        {
            return None;
        }
        match self.order_by.as_slice() {
            [order] => match &order.expression {
                Expression::Identifier(column) => Some((
                    column.value.as_str(),
                    crate::functions::AggregateOrder {
                        ascending: order.ascending,
                        nulls_first: order.nulls_first,
                    },
                )),
                _ => None,
            },
            _ => None,
        }
    }

    /// Whether this is a COUNT of every row: COUNT(*), or a COUNT of a
    /// constant that is never NULL
    pub(crate) fn counts_rows(&self) -> bool {
        self.name == "COUNT"
            && self.answered_with(Modifiers::EXPRESSION)
            && match &self.expression {
                None => self.column == "*",
                Some(Expression::IntegerLiteral(_) | Expression::FloatLiteral(_)) => true,
                Some(Expression::StringLiteral(_) | Expression::BooleanLiteral(_)) => true,
                Some(_) => false,
            }
    }

    /// The running state of this call, see [`Executor::aggregate_state`]
    pub(crate) fn state(
        &self,
        registry: &crate::functions::FunctionRegistry,
    ) -> Option<AggregateState> {
        Executor::aggregate_state(
            registry,
            &self.name,
            self.distinct,
            &self.extra_args,
            &self.order_by,
        )
    }

    /// How every group runs this call
    pub(crate) fn template(
        &self,
        registry: &crate::functions::FunctionRegistry,
    ) -> Result<CallTemplate> {
        self.template_reading(registry, &self.extra_args, self.extra_error.clone())
    }

    /// How every group runs this call with the extra arguments `extra_args`
    /// a block read for one call, and `failed` the error one of them gave
    pub(crate) fn template_reading(
        &self,
        registry: &crate::functions::FunctionRegistry,
        extra_args: &[Value],
        failed: Option<crate::core::Error>,
    ) -> Result<CallTemplate> {
        let function = registry.get_aggregate(&self.name).ok_or_else(|| {
            crate::core::Error::internal(format!("unknown aggregate function {}", self.name))
        })?;
        Ok(CallTemplate::new(
            function,
            self.name == "COUNT" && self.column == "*",
            self.distinct,
            extra_args,
            Executor::aggregate_order_keys(&self.order_by),
            failed,
        ))
    }

    /// Get the result column name
    pub fn get_column_name(&self) -> String {
        match self.alias {
            Some(ref alias) => alias.clone(),
            None => aggregate_call_name(&self.name, self.distinct, &self.column, &self.extra_args),
        }
    }

    /// Get the expression name (without alias) for HAVING clause matching
    /// This returns `SUM(price)` even if there's an alias like `AS total`
    pub fn get_expression_name(&self) -> String {
        aggregate_call_name(&self.name, self.distinct, &self.column, &[])
    }
}

/// The name an unaliased aggregate call's result column takes, as written:
/// `COUNT(*)`, `SUM(a)`, `COUNT(DISTINCT g)`, `STRING_AGG(b, ' | ')`
pub(crate) fn aggregate_call_name(
    name: &str,
    distinct: bool,
    column: &str,
    extra_args: &[Value],
) -> String {
    if column == "*" {
        return format!("{}(*)", name);
    }
    let mut args = String::new();
    if distinct {
        args.push_str("DISTINCT ");
    }
    args.push_str(column);
    for arg in extra_args {
        args.push_str(", ");
        match arg {
            Value::Text(s) => {
                args.push('\'');
                args.push_str(s);
                args.push('\'');
            }
            other => args.push_str(&other.to_string()),
        }
    }
    format!("{}({})", name, args)
}

/// The modifiers an aggregate call carries. A path that answers aggregates
/// states the ones it implements, and takes a call only when the call's
/// modifiers are among them: the one admission rule for every such path
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Modifiers(u8);

impl Modifiers {
    pub(crate) const NONE: Modifiers = Modifiers(0);
    pub(crate) const DISTINCT: Modifiers = Modifiers(1);
    pub(crate) const FILTER: Modifiers = Modifiers(1 << 1);
    pub(crate) const ORDER_BY: Modifiers = Modifiers(1 << 2);
    /// The argument is an expression, not a column or `*`
    pub(crate) const EXPRESSION: Modifiers = Modifiers(1 << 3);
    /// Arguments after the first, such as a separator
    pub(crate) const EXTRA_ARGS: Modifiers = Modifiers(1 << 4);
    /// Arguments after the first read for each row
    pub(crate) const ROW_ARGS: Modifiers = Modifiers(1 << 5);

    pub(crate) const fn and(self, other: Modifiers) -> Modifiers {
        Modifiers(self.0 | other.0)
    }

    /// Whether every modifier here is among `supported`
    pub(crate) const fn within(self, supported: Modifiers) -> bool {
        self.0 & !supported.0 == 0
    }
}

/// An aggregate call's extra argument values and the error one of them gave
pub(crate) type ExtraArgs = (Vec<Value>, Option<crate::core::Error>);

/// An aggregate call's extra arguments when they are read for each row
type RowArgs = Option<Box<[Expression]>>;

/// What a parse of aggregate calls does with their extra arguments
#[derive(Clone, Copy)]
enum ExtraArgsRead<'a> {
    /// Reads them, a parameter bound by the context and a block answered by
    /// the statement's blocks
    With(
        Option<&'a ExecutionContext>,
        Option<&'a dyn SubqueryExecutor>,
    ),
    /// Reads the literal ones and keeps them as written, for a subquery
    /// block that reads the others for each call
    Block,
    /// Reads the literal ones and keeps the others as written, for a
    /// statement that reads them on each run
    Held,
    /// Leaves them unread, the calls wanted for their identities alone
    Unread,
}

impl ExtraArgsRead<'_> {
    /// The extra arguments of a call to `args` as a block keeps them
    fn written(self, args: &[Expression]) -> Option<Box<[Expression]>> {
        match self {
            ExtraArgsRead::Block | ExtraArgsRead::Held => written_extra_args(args),
            ExtraArgsRead::With(..) | ExtraArgsRead::Unread => None,
        }
    }
}

/// The error an extra argument of one of `aggregations` gave, which a path
/// that reads groups itself reports at its first group
pub(crate) fn extra_args_failure(
    aggregations: &[SqlAggregateFunction],
) -> Option<&crate::core::Error> {
    aggregations.iter().find_map(|agg| agg.extra_error.as_ref())
}

/// The extra arguments of an aggregate call (a STRING_AGG separator), the
/// ones after its first in `extra`, each one value for the statement, read
/// once with the parameters of `ctx` and a block in them answered by
/// `blocks`; a prepared statement's programs from `held`, one for each. An
/// argument that fails to evaluate is NULL here and its error comes second,
/// for the first group or frame that reads the call to report
pub(crate) fn aggregate_extra_args(
    extra: &[Expression],
    ctx: Option<&ExecutionContext>,
    blocks: Option<&dyn SubqueryExecutor>,
    held: Option<&[super::expression::HeldOnce]>,
) -> Result<ExtraArgs> {
    let mut values = Vec::with_capacity(extra.len());
    let mut failed = None;
    for (at, arg) in extra.iter().enumerate() {
        let value = match literal_extra_arg(arg) {
            Some(value) => value,
            None => {
                let compiled;
                let program = match held.and_then(|held| held.get(at)) {
                    Some(held) => super::expression::held_once(held, arg, blocks.is_some())?,
                    None => {
                        compiled = super::expression::compile_once(arg, blocks.is_some())?;
                        &compiled
                    }
                };
                super::expression::execute_once(program, ctx, blocks).unwrap_or_else(|error| {
                    failed.get_or_insert(error);
                    Value::null_unknown()
                })
            }
        };
        values.push(value);
    }
    Ok((values, failed))
}

/// Whether an aggregate's extra argument is written as its value, a literal;
/// a quoted name is not, as it reads the column it names when there is one
fn is_literal_extra_arg(arg: &Expression) -> bool {
    matches!(
        arg,
        Expression::IntegerLiteral(_)
            | Expression::FloatLiteral(_)
            | Expression::StringLiteral(_)
            | Expression::BooleanLiteral(_)
            | Expression::NullLiteral(_)
    )
}

/// The value of an extra argument written as its value
fn literal_extra_arg(arg: &Expression) -> Option<Value> {
    match is_literal_extra_arg(arg) {
        true => super::utils::extract_literal_value(arg),
        false => None,
    }
}

/// Whether every argument of a call to `args` after the first is a literal,
/// which `aggregate_extra_args` reads without a run's parameters
pub(crate) fn extra_args_literal(args: &[Expression]) -> bool {
    args.get(1..)
        .is_none_or(|extra| extra.iter().all(is_literal_extra_arg))
}

/// The extra arguments of a call to `args` as written, when one of them is
/// not a literal
fn written_extra_args(args: &[Expression]) -> Option<Box<[Expression]>> {
    let extra = args.get(1..)?;
    (!extra.iter().all(is_literal_extra_arg)).then(|| extra.into())
}

/// The arguments after the first of a call to `args` when one of them is
/// not one value for the call: it reads a row the aggregate reads or draws
/// a value per call, a block in it answered by `blocks`
pub(crate) fn row_args(
    args: &[Expression],
    blocks: Option<&dyn SubqueryExecutor>,
) -> Option<Box<[Expression]>> {
    let later = args.get(1..)?;
    let reads_parent = |id| blocks.is_none_or(|blocks| blocks.reads_parent(id));
    let registry = crate::functions::registry::global_registry();
    let once = |arg: &Expression| {
        is_literal_extra_arg(arg)
            || super::volatility::statement_constant_in(arg, registry, (true, &reads_parent))
    };
    (!later.iter().all(once)).then(|| later.into())
}

/// What one aggregate call reads from each input row, compiled once: the
/// FILTER that decides whether the row counts, the argument expression, the
/// arguments after the first when read for each row, and the keys of the
/// call's own ORDER BY
#[derive(Clone, Debug)]
pub(crate) struct CallInputs {
    filter: Option<super::expression::SharedProgram>,
    argument: Option<super::expression::SharedProgram>,
    args: Vec<super::expression::SharedProgram>,
    order: Vec<super::expression::SharedProgram>,
}

impl CallInputs {
    /// The inputs of every call, each program made by `compile`
    pub(crate) fn compile_with(
        aggregations: &[SqlAggregateFunction],
        compile: impl Fn(&Expression) -> Result<super::expression::SharedProgram>,
    ) -> Result<Vec<CallInputs>> {
        aggregations
            .iter()
            .map(|agg| {
                Ok(CallInputs {
                    filter: agg.filter.as_ref().map(&compile).transpose()?,
                    argument: agg.expression.as_ref().map(&compile).transpose()?,
                    args: (agg.row_args.iter().flatten())
                        .map(&compile)
                        .collect::<Result<_>>()?,
                    order: agg
                        .order_by
                        .iter()
                        .map(|o| compile(&o.expression))
                        .collect::<Result<_>>()?,
                })
            })
            .collect()
    }

    /// Feeds one input row to the call's run. `column` is the call's
    /// column value, read when it has no argument expression; a VM is made
    /// on the first program that runs
    #[inline(always)]
    pub(crate) fn feed(
        &self,
        state: &mut CompiledAggregate,
        column: Option<&Value>,
        vm: &mut Option<ExprVM>,
        row: &super::expression::ExecuteContext<'_>,
        agg: &SqlAggregateFunction,
    ) -> Result<()> {
        let programs = self.filter.is_some() || self.argument.is_some();
        if !programs && self.args.is_empty() && self.order.is_empty() {
            if let Some(value) = column {
                state.accumulate(value);
            }
            return Ok(());
        }
        self.feed_programs(state, column, vm, row, agg)
    }

    /// `feed` for a call with a FILTER, an argument expression, arguments
    /// read for each row or ORDER BY
    fn feed_programs(
        &self,
        state: &mut CompiledAggregate,
        column: Option<&Value>,
        vm: &mut Option<ExprVM>,
        row: &super::expression::ExecuteContext<'_>,
        agg: &SqlAggregateFunction,
    ) -> Result<()> {
        if let Some(filter) = &self.filter {
            let vm = vm.get_or_insert_with(ExprVM::new);
            if condition_truth(&vm.execute(filter, row)?)? != Some(true) {
                return Ok(());
            }
        }
        let argument;
        let value = match &self.argument {
            Some(program) => {
                let vm = vm.get_or_insert_with(ExprVM::new);
                argument = vm.execute(program, row).map_err(|e| {
                    crate::core::Error::aggregate_argument(&agg.name, &agg.column, e)
                })?;
                &argument
            }
            None => match column {
                Some(value) => value,
                None => return Ok(()),
            },
        };
        if !self.args.is_empty() {
            return self.feed_args(state, value, vm.get_or_insert_with(ExprVM::new), row);
        }
        if !self.order.is_empty() && state.supports_order_by() {
            let vm = vm.get_or_insert_with(ExprVM::new);
            let mut keys = Vec::with_capacity(self.order.len());
            for program in &self.order {
                keys.push(vm.execute(program, row)?);
            }
            state.accumulate_with_sort_key(value, keys);
        } else {
            state.accumulate(value);
        }
        Ok(())
    }

    /// `feed_programs` for a call that reads its later arguments for each row
    #[inline(never)]
    fn feed_args(
        &self,
        state: &mut CompiledAggregate,
        value: &Value,
        vm: &mut ExprVM,
        row: &super::expression::ExecuteContext<'_>,
    ) -> Result<()> {
        let mut args = smallvec::SmallVec::<[Value; 1]>::new();
        for program in &self.args {
            args.push(vm.execute(program, row)?);
        }
        let keys = match !self.order.is_empty() && state.supports_order_by() {
            true => {
                let mut keys = Vec::with_capacity(self.order.len());
                for program in &self.order {
                    keys.push(vm.execute(program, row)?);
                }
                Some(keys)
            }
            false => None,
        };
        state.accumulate_with_args(value, &args, keys);
        Ok(())
    }
}

/// The value COUNT(*) is fed for each row
pub(crate) static COUNT_STAR: Value = Value::Integer(1);

/// Rows at which an aggregation whose calls all merge splits its input
const PARALLEL_ROWS: usize = 100_000;

/// One GROUP BY item as each row is read for it
#[derive(Clone, Debug)]
enum KeyItem {
    Column(usize),
    Program(super::expression::SharedProgram),
}

/// A group key's items within the key of every item, for a grouping set
struct Picked<'a> {
    key: &'a [Value],
    picks: &'a [usize],
}

impl GroupKey for Picked<'_> {
    #[inline(always)]
    fn width(&self) -> usize {
        self.picks.len()
    }
    #[inline(always)]
    fn at(&self, i: usize) -> &Value {
        &self.key[self.picks[i]]
    }
}

/// What runs one part of the rows a source hands over in parts
pub(super) type PartRun<'a> = dyn FnMut(&[(i64, Row)]) -> Result<()> + 'a;

/// What hands an aggregation its rows one at a time, each borrowed until
/// the next is asked for
pub(super) trait RowSource {
    /// The next row; None once every row was handed over
    fn next_row(&mut self) -> Result<Option<&Row>>;

    /// Every row left, taken at once; their ids are not read
    fn held(self) -> Result<RowVec>;

    /// Every row left, handed to `run` in parts, each run before the next
    /// is read; by default all of them as one part
    fn each_part(self, run: &mut PartRun<'_>) -> Result<()>
    where
        Self: Sized,
    {
        run(&self.held()?)
    }
}

/// The rows an aggregation reads: held at once, which a large input feeds
/// on the thread pool, or handed over one at a time, with about how many
/// there are; the feed takes those at once when it splits them
pub(super) enum FeedInput<'r, S> {
    Rows(&'r [(i64, Row)]),
    Each(S, usize),
}

/// A table's scanner as a source of rows, its error raised at the end
pub(super) struct ScannedRows<'s>(pub(super) &'s mut dyn crate::storage::traits::Scanner);

impl RowSource for ScannedRows<'_> {
    fn next_row(&mut self) -> Result<Option<&Row>> {
        if self.0.next() {
            return Ok(Some(self.0.row()));
        }
        match self.0.err() {
            Some(err) => Err(err.clone()),
            None => Ok(None),
        }
    }

    fn held(self) -> Result<RowVec> {
        let mut rows = RowVec::with_capacity(self.0.estimated_count().unwrap_or(64));
        while self.0.next() {
            rows.push((0, self.0.take_row()));
        }
        match self.0.err() {
            Some(err) => Err(err.clone()),
            None => Ok(rows),
        }
    }
}

/// The VM and key buffer one pass over rows reuses
#[derive(Default)]
struct FeedState {
    vm: Option<ExprVM>,
    key: Vec<Value>,
}

/// What each row a pass feeds reads beside itself, taken once for the pass:
/// the statement's parameters and transaction, and the blocks answering its
/// subqueries
#[derive(Clone, Copy)]
struct RowReads<'b> {
    params: &'b [Value],
    transaction_id: Option<u64>,
    blocks: Option<&'b dyn SubqueryExecutor>,
}

impl<'b> RowReads<'b> {
    fn of(ctx: &'b ExecutionContext, blocks: Option<&'b dyn SubqueryExecutor>) -> Self {
        Self {
            params: ctx.params(),
            transaction_id: ctx.transaction_id(),
            blocks,
        }
    }

    #[inline(always)]
    fn exec<'a>(self, row: &'a Row) -> super::expression::ExecuteContext<'a>
    where
        'b: 'a,
    {
        super::expression::ExecuteContext::new(row).with_run(
            self.params,
            self.transaction_id,
            self.blocks,
        )
    }
}

/// What an aggregation reads from each input row, compiled once over the
/// input's columns: the group key, and each call's column or inputs
#[derive(Clone, Debug)]
pub(crate) struct CompiledFeed {
    inputs: Vec<CallInputs>,
    /// Each call's column; None for COUNT(*) and an argument expression
    columns: Vec<Option<usize>>,
    items: Vec<KeyItem>,
    /// The key's columns, when every item is a column
    key_columns: Option<Vec<usize>>,
    /// Whether a row runs a program, which the parallel split does not
    programs: bool,
}

/// A plan's feed, compiled on its first run over the columns it reads
pub(crate) type HeldFeed = std::sync::OnceLock<CompiledFeed>;

/// The feed of one execution's aggregation
struct RowFeed<'a> {
    aggregations: &'a [SqlAggregateFunction],
    feed: std::borrow::Cow<'a, CompiledFeed>,
}

impl std::ops::Deref for RowFeed<'_> {
    type Target = CompiledFeed;

    fn deref(&self) -> &CompiledFeed {
        &self.feed
    }
}

impl<'a> RowFeed<'a> {
    /// The feed of `aggregations` grouped by `group_items`, the keys `stmt`
    /// writes, over `columns`, for this execution of `ctx`'s statement: its
    /// subqueries run as the statement's `blocks`, each set they read tested
    /// in place, and what reads a parameter folds it. A plan's `held` feed
    /// is compiled once, and bound to each execution
    #[allow(clippy::too_many_arguments)]
    fn new(
        aggregations: &'a [SqlAggregateFunction],
        group_items: &[GroupByItem],
        stmt: Option<&SelectStatement>,
        columns: &[String],
        col_index_map: &StringMap<usize>,
        ctx: &ExecutionContext,
        (blocks, held): (Option<&dyn SubqueryExecutor>, Option<&'a HeldFeed>),
    ) -> Result<Self> {
        let registry = crate::functions::registry::global_registry();
        let feed = match held {
            Some(held) => {
                let compiled = super::expression::held_or_compile(held, || {
                    let repeated = repeated_columns(columns);
                    let at = (group_items, stmt, col_index_map, &repeated[..]);
                    CompiledFeed::compile(aggregations, at, |expr| {
                        let source = (columns, &repeated[..]);
                        compile_over_source(expr, source, registry, blocks.is_some(), None)
                    })
                })?;
                compiled.bound(slot_params(ctx, blocks), blocks)
            }
            None => {
                let repeated = repeated_columns(columns);
                let at = (group_items, stmt, col_index_map, &repeated[..]);
                std::borrow::Cow::Owned(CompiledFeed::compile(aggregations, at, |expr| {
                    let program = compile_over_source(
                        expr,
                        (columns, &repeated),
                        registry,
                        blocks.is_some(),
                        Some(slot_params(ctx, blocks)),
                    )?;
                    Ok(blocks
                        .and_then(|blocks| blocks.bind_members(&program))
                        .unwrap_or(program))
                })?)
            }
        };
        Ok(Self { aggregations, feed })
    }
}

impl CompiledFeed {
    /// The feed of `aggregations` grouped by `group_items`, the keys `stmt`
    /// writes, over the columns `col_index_map` finds, a key naming one of the
    /// `repeated` columns ambiguous, each program made by `compile`
    fn compile(
        aggregations: &[SqlAggregateFunction],
        (group_items, stmt, col_index_map, repeated): (
            &[GroupByItem],
            Option<&SelectStatement>,
            &StringMap<usize>,
            &[usize],
        ),
        compile: impl Fn(&Expression) -> Result<super::expression::SharedProgram>,
    ) -> Result<Self> {
        // A column a name reads by the map, refused when another carries its name
        let unique = |idx: usize, name: &str| match repeated.contains(&idx) {
            true => Err(super::prepared_select::ambiguous_column(&shown_name(name))),
            false => Ok(idx),
        };
        let items = group_items
            .iter()
            .enumerate()
            .map(|(at, item)| {
                Ok(match item {
                    GroupByItem::Column(name) => {
                        match Executor::lookup_column_index(&name.to_lowercase(), col_index_map) {
                            Some(idx) => KeyItem::Column(unique(idx, name)?),
                            // No column binds it, nor another alias
                            None if stmt.is_some_and(|s| {
                                aggregate_alias_key(
                                    grouping_items(s).get(at).copied(),
                                    &s.columns,
                                    false,
                                )
                            }) =>
                            {
                                return Err(aggregate_group_key())
                            }
                            None => {
                                return Err(ungrouped_column(&match split_qualified(name) {
                                    Some((table, column)) => format!("{table}.{column}"),
                                    None => name.clone(),
                                }))
                            }
                        }
                    }
                    GroupByItem::Expression { expr, .. } => KeyItem::Program(compile(expr)?),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let key_columns = items
            .iter()
            .map(|item| match item {
                KeyItem::Column(idx) => Some(*idx),
                _ => None,
            })
            .collect::<Option<Vec<_>>>();
        let programs = key_columns.is_none()
            || !aggregations
                .iter()
                .all(|a| a.answered_with(Modifiers::DISTINCT.and(Modifiers::EXTRA_ARGS)));
        let inputs = CallInputs::compile_with(aggregations, &compile)?;
        let columns = aggregations
            .iter()
            .map(|agg| {
                if agg.column == "*" || agg.expression.is_some() {
                    return Ok(None);
                }
                match Executor::lookup_column_index(&agg.column_lower, col_index_map) {
                    Some(idx) => Ok(Some(unique(idx, &agg.column)?)),
                    // A qualified name its source lacks
                    None if split_qualified(&agg.column).is_some() => {
                        Err(ungrouped_column(&shown_name(&agg.column)))
                    }
                    None => Err(crate::core::Error::ColumnNotFound(agg.column.clone())),
                }
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            inputs,
            columns,
            items,
            key_columns,
            programs,
        })
    }

    /// This feed with each program bound to `params` and to the sets
    /// `blocks` hold for the execution; itself when there is nothing to bind
    fn bound(
        &self,
        params: &[Value],
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> std::borrow::Cow<'_, Self> {
        if params.is_empty() && blocks.is_none() {
            return std::borrow::Cow::Borrowed(self);
        }
        let bind = |program: &super::expression::SharedProgram| {
            let program = super::expression::Program::bound(program.clone(), params);
            blocks
                .and_then(|blocks| blocks.bind_members(&program))
                .unwrap_or(program)
        };
        let first = self.programs().enumerate().find_map(|(at, program)| {
            let held = bind(program);
            (!CompactArc::ptr_eq(&held, program)).then_some((at, held))
        });
        let Some((at, held)) = first else {
            return std::borrow::Cow::Borrowed(self);
        };
        let mut bound = self.clone();
        let mut slots = bound.programs_mut().skip(at);
        if let Some(slot) = slots.next() {
            *slot = held;
        }
        for slot in slots {
            *slot = bind(slot);
        }
        std::borrow::Cow::Owned(bound)
    }

    /// Every program of the feed: each call's inputs, then the key's
    fn programs(&self) -> impl Iterator<Item = &super::expression::SharedProgram> {
        let inputs = self.inputs.iter().flat_map(|inputs| {
            (inputs.filter.iter())
                .chain(&inputs.argument)
                .chain(&inputs.args)
                .chain(&inputs.order)
        });
        inputs.chain(self.items.iter().filter_map(|item| match item {
            KeyItem::Program(program) => Some(program),
            KeyItem::Column(_) => None,
        }))
    }

    /// Every program of the feed, in the order `programs` hands them over
    fn programs_mut(&mut self) -> impl Iterator<Item = &mut super::expression::SharedProgram> {
        let inputs = self.inputs.iter_mut().flat_map(|inputs| {
            (inputs.filter.iter_mut())
                .chain(&mut inputs.argument)
                .chain(&mut inputs.args)
                .chain(&mut inputs.order)
        });
        inputs.chain(self.items.iter_mut().filter_map(|item| match item {
            KeyItem::Program(program) => Some(program),
            KeyItem::Column(_) => None,
        }))
    }
}

impl<'a> RowFeed<'a> {
    /// Reads every item of the row's key into `key`
    fn read_key(
        &self,
        row: &Row,
        exec: &super::expression::ExecuteContext<'_>,
        state: &mut FeedState,
    ) -> Result<()> {
        state.key.clear();
        for item in &self.items {
            let value = match item {
                KeyItem::Column(idx) => row.get(*idx).cloned().unwrap_or_else(Value::null_unknown),
                KeyItem::Program(program) => state
                    .vm
                    .get_or_insert_with(ExprVM::new)
                    .execute(program, exec)?,
            };
            state.key.push(value);
        }
        Ok(())
    }

    /// Feeds the row to the runs of every call in its group
    #[inline]
    fn feed(
        &self,
        runs: &mut [CompiledAggregate],
        row: &Row,
        exec: &super::expression::ExecuteContext<'_>,
        vm: &mut Option<ExprVM>,
    ) -> Result<()> {
        for (i, run) in runs.iter_mut().enumerate() {
            let column = match self.columns[i] {
                Some(idx) => row.get(idx),
                None => Some(&COUNT_STAR),
            };
            self.inputs[i].feed(run, column, vm, exec, &self.aggregations[i])?;
        }
        Ok(())
    }

    /// `feed` when no call runs a program: each call reads its column
    #[inline(always)]
    fn feed_columns(&self, runs: &mut [CompiledAggregate], row: &Row) {
        for (run, column) in runs.iter_mut().zip(&self.columns) {
            match column {
                Some(idx) => {
                    if let Some(value) = row.get(*idx) {
                        run.accumulate(value);
                    }
                }
                None => run.accumulate(&COUNT_STAR),
            }
        }
    }

    /// `run_one` when no program runs: the key is `columns` of the row
    #[inline(always)]
    fn run_columns(&self, groups: &mut GroupedAggregates, row: &Row, columns: &[usize]) {
        let key = ColumnsKey {
            values: row.as_slice(),
            columns,
        };
        if let Some(group) = groups.group(&key) {
            self.feed_columns(groups.aggregates(group), row);
        }
    }

    /// Runs one row into its group
    #[inline]
    fn run_one(
        &self,
        groups: &mut GroupedAggregates,
        row: &Row,
        reads: &RowReads<'_>,
        state: &mut FeedState,
    ) -> Result<()> {
        if let (false, Some(columns)) = (self.programs, &self.key_columns) {
            self.run_columns(groups, row, columns);
            return Ok(());
        }
        let exec = reads.exec(row);
        let group = match &self.key_columns {
            Some(columns) => groups.group(&ColumnsKey {
                values: row.as_slice(),
                columns,
            }),
            None => {
                self.read_key(row, &exec, state)?;
                groups.group(state.key.as_slice())
            }
        };
        match group {
            Some(group) => self.feed(groups.aggregates(group), row, &exec, &mut state.vm),
            None => Ok(()),
        }
    }

    /// Whether `run_rows` splits an input of `rows` rows over the thread
    /// pool: a large one whose calls all merge and run no program
    fn splits(&self, groups: &GroupedAggregates, rows: usize) -> bool {
        cfg!(feature = "parallel") && rows >= PARALLEL_ROWS && !self.programs && groups.can_merge()
    }

    /// Runs every row into its group, its subqueries answered by `blocks`;
    /// a large input whose calls all merge is split, and its parts merge in
    /// input order
    fn run_rows(
        &self,
        groups: &mut GroupedAggregates,
        rows: &[(i64, Row)],
        ctx: &ExecutionContext,
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<()> {
        #[cfg(feature = "parallel")]
        if self.splits(groups, rows.len()) {
            let chunk_size = (rows.len() / rayon::current_num_threads()).max(1000);
            let (params, transaction_id) = (ctx.params(), ctx.transaction_id());
            let deadline = ctx.deadline_of_call();
            let parts: Vec<GroupedAggregates> = rows
                .par_chunks(chunk_size)
                .map(|chunk| {
                    let mut part = groups.empty_like();
                    let mut state = FeedState::default();
                    let reads = RowReads {
                        params,
                        transaction_id,
                        blocks: None,
                    };
                    for (_, row) in chunk {
                        deadline.charge(DeadlineSite::Aggregate, 1)?;
                        self.run_one(&mut part, row, &reads, &mut state)?;
                    }
                    Ok(part)
                })
                .collect::<Result<_>>()?;
            // A part whose FLOAT sum could pass the range on the way, merged
            // or alone, adds its rows in order instead; rounding near the
            // limit stays order-dependent, as the docs say
            let reads = RowReads {
                params,
                transaction_id,
                blocks: None,
            };
            let mut state = FeedState::default();
            for (part, chunk) in parts.into_iter().zip(rows.chunks(chunk_size)) {
                if groups.merges_in_order(&part) {
                    groups.merge(part);
                    continue;
                }
                for (_, row) in chunk {
                    ctx.charge(DeadlineSite::Aggregate, 1)?;
                    self.run_one(groups, row, &reads, &mut state)?;
                }
            }
            return Ok(());
        }
        if let (false, Some(columns)) = (self.programs, &self.key_columns) {
            if columns.is_empty() {
                if let Some(group) = groups.group(&[] as &[Value]) {
                    let runs = groups.aggregates(group);
                    for (_, row) in rows {
                        ctx.charge(DeadlineSite::Aggregate, 1)?;
                        self.feed_columns(runs, row);
                    }
                }
                return Ok(());
            }
            for (_, row) in rows {
                ctx.charge(DeadlineSite::Aggregate, 1)?;
                self.run_columns(groups, row, columns);
            }
            return Ok(());
        }
        let mut state = FeedState::default();
        let reads = RowReads::of(ctx, blocks);
        for (_, row) in rows {
            ctx.charge(DeadlineSite::Aggregate, 1)?;
            self.run_one(groups, row, &reads, &mut state)?;
        }
        Ok(())
    }

    /// Runs into its group every row `source` hands over, as `run_rows`
    /// does a slice's, one at a time
    fn run_each(
        &self,
        groups: &mut GroupedAggregates,
        ctx: &ExecutionContext,
        blocks: Option<&dyn SubqueryExecutor>,
        mut source: impl RowSource,
    ) -> Result<()> {
        if let (false, Some(columns)) = (self.programs, &self.key_columns) {
            if columns.is_empty() {
                let Some(group) = groups.group(&[] as &[Value]) else {
                    return Ok(());
                };
                let runs = groups.aggregates(group);
                while let Some(row) = source.next_row()? {
                    ctx.charge(DeadlineSite::Aggregate, 1)?;
                    self.feed_columns(runs, row);
                }
                return Ok(());
            }
            while let Some(row) = source.next_row()? {
                ctx.charge(DeadlineSite::Aggregate, 1)?;
                self.run_columns(groups, row, columns);
            }
            return Ok(());
        }
        let mut state = FeedState::default();
        let reads = RowReads::of(ctx, blocks);
        while let Some(row) = source.next_row()? {
            ctx.charge(DeadlineSite::Aggregate, 1)?;
            self.run_one(groups, row, &reads, &mut state)?;
        }
        Ok(())
    }

    /// Runs every row of `input` into its group: held rows as `run_rows`
    /// does, rows handed over one at a time as `run_each` does, unless the
    /// feed splits them, which takes them at once
    fn run_input(
        &self,
        groups: &mut GroupedAggregates,
        input: FeedInput<'_, impl RowSource>,
        ctx: &ExecutionContext,
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<()> {
        match input {
            FeedInput::Rows(rows) => self.run_rows(groups, rows, ctx, blocks),
            FeedInput::Each(source, rows) if self.splits(groups, rows) => {
                source.each_part(&mut |part| self.run_rows(groups, part, ctx, blocks))
            }
            FeedInput::Each(source, _) => self.run_each(groups, ctx, blocks, source),
        }
    }

    /// Runs every row into its group in each grouping set, `picks` naming
    /// the key items each set groups by, its subqueries answered by `blocks`
    fn run_sets(
        &self,
        sets: &mut [GroupedAggregates],
        picks: &[Vec<usize>],
        input: FeedInput<'_, impl RowSource>,
        ctx: &ExecutionContext,
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<()> {
        let mut state = FeedState::default();
        let reads = RowReads::of(ctx, blocks);
        match input {
            FeedInput::Rows(rows) => {
                for (_, row) in rows {
                    ctx.charge(DeadlineSite::Aggregate, 1)?;
                    self.run_set_row(sets, picks, row, &reads, &mut state)?;
                }
            }
            FeedInput::Each(mut source, _) => {
                while let Some(row) = source.next_row()? {
                    ctx.charge(DeadlineSite::Aggregate, 1)?;
                    self.run_set_row(sets, picks, row, &reads, &mut state)?;
                }
            }
        }
        Ok(())
    }

    /// Runs one row into its group in each grouping set
    #[inline(always)]
    fn run_set_row(
        &self,
        sets: &mut [GroupedAggregates],
        picks: &[Vec<usize>],
        row: &Row,
        reads: &RowReads<'_>,
        state: &mut FeedState,
    ) -> Result<()> {
        let exec = reads.exec(row);
        self.read_key(row, &exec, state)?;
        for (groups, picks) in sets.iter_mut().zip(picks) {
            let key = Picked {
                key: &state.key,
                picks,
            };
            if let Some(group) = groups.group(&key) {
                self.feed(groups.aggregates(group), row, &exec, &mut state.vm)?;
            }
        }
        Ok(())
    }
}

impl Executor {
    /// How every group runs each of the calls
    fn call_templates(&self, aggregations: &[SqlAggregateFunction]) -> Result<Vec<CallTemplate>> {
        aggregations
            .iter()
            .map(|agg| agg.template(crate::functions::global_registry()))
            .collect()
    }

    /// Execute SELECT with aggregation (GROUP BY support), the calls fed by
    /// the `held` feed when a plan holds one
    pub(crate) fn execute_select_with_aggregation(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        base_rows: RowVec,
        base_columns: &[String],
        held: Option<&HeldFeed>,
    ) -> Result<Box<dyn QueryResult>> {
        let input = FeedInput::<ScannedRows<'_>>::Rows(&base_rows);
        self.select_aggregate(stmt, ctx, input, base_columns, held)
    }

    /// `execute_select_with_aggregation` over the rows `source` hands over,
    /// read in its parts whenever the feed splits its rows
    pub(super) fn aggregate_each(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        source: impl RowSource,
        base_columns: &[String],
        held: Option<&HeldFeed>,
    ) -> Result<Box<dyn QueryResult>> {
        let input = FeedInput::Each(source, usize::MAX);
        self.select_aggregate(stmt, ctx, input, base_columns, held)
    }

    fn select_aggregate(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        input: FeedInput<'_, impl RowSource>,
        base_columns: &[String],
        held: Option<&HeldFeed>,
    ) -> Result<Box<dyn QueryResult>> {
        // Parse aggregations and group by columns
        let (aggregations, _non_agg_columns) = self.parse_aggregations(stmt, Some(ctx))?;
        self.aggregate_input(
            AggregatePath::General,
            (stmt, stmt),
            (&aggregations, HeldNames::default()),
            ctx,
            input,
            base_columns,
            (None, held),
        )
    }

    /// `stmt`'s groups of `aggregations` over the rows of `input`, whose
    /// columns are `base_columns`: one group, its GROUP BY's or its grouping
    /// sets', those its HAVING keeps, ended by `path` as every path ends
    #[allow(clippy::too_many_arguments)]
    pub(super) fn aggregate_input(
        &self,
        path: AggregatePath,
        (stmt, written_stmt): (&SelectStatement, &SelectStatement),
        (aggregations, names): (&[SqlAggregateFunction], HeldNames<'_>),
        ctx: &ExecutionContext,
        input: FeedInput<'_, impl RowSource>,
        base_columns: &[String],
        (blocks, held): (Option<&dyn SubqueryExecutor>, Option<&HeldFeed>),
    ) -> Result<Box<dyn QueryResult>> {
        let run = (blocks, held);
        let read = (base_columns, names);
        let (columns, rows, group_by_columns) =
            self.aggregate_groups(stmt, aggregations, ctx, input, read, run)?;
        let held = names.calls;
        self.finish_aggregation(
            path,
            AggregateSlots {
                stmt,
                written_stmt,
                aggregations,
                group_by_count: group_by_columns.len(),
                source_columns: base_columns,
                blocks,
                alone: held.and_then(|calls| calls.alone.as_ref()),
                held,
            },
            ctx,
            columns,
            rows,
        )
    }

    /// Whether `stmt`'s LIMIT bounds the groups the hash grouping makes: no
    /// ORDER BY, HAVING, DISTINCT or window function reads past the first
    pub(super) fn limit_caps_groups(stmt: &SelectStatement) -> bool {
        stmt.limit.is_some()
            && stmt.order_by.is_empty()
            && stmt.having.is_none()
            && !stmt.distinct
            && !super::query_classification::get_classification(stmt).has_window_functions
    }

    /// `stmt`'s groups of `aggregations` over the rows of `input`, whose
    /// columns are `base_columns`: one group, its GROUP BY's or its grouping
    /// sets', those its HAVING keeps, with their columns and the group items
    #[allow(clippy::type_complexity)]
    fn aggregate_groups(
        &self,
        stmt: &SelectStatement,
        aggregations: &[SqlAggregateFunction],
        ctx: &ExecutionContext,
        input: FeedInput<'_, impl RowSource>,
        (base_columns, names): (&[String], HeldNames<'_>),
        run: (Option<&dyn SubqueryExecutor>, Option<&HeldFeed>),
    ) -> Result<(Vec<String>, RowVec, Vec<GroupByItem>)> {
        let blocks = run.0;
        let group_by_columns = self.parse_group_by(stmt, base_columns)?;

        // OFFSET is applied after aggregation, so the groups it skips must be
        // built too: the pushed limit is LIMIT + OFFSET
        let aggregation_limit = if Self::limit_caps_groups(stmt) {
            super::row_count::rows_needed(stmt, ctx)
        } else {
            None
        };

        // Build result
        // The global group finds its columns itself
        let built;
        let col_index_map = match names.map {
            Some(map) => map,
            None if group_by_columns.is_empty() => {
                built = StringMap::default();
                &built
            }
            None => {
                built = build_column_index_map(base_columns);
                &built
            }
        };
        let (result_columns, result_rows) = if group_by_columns.is_empty() {
            // Global aggregation (no GROUP BY)
            let read = (base_columns, names);
            self.execute_global_aggregation(aggregations, input, read, ctx, run)?
        } else if stmt.group_by.modifier != GroupByModifier::None {
            // ROLLUP or CUBE aggregation
            self.execute_rollup_aggregation(
                aggregations,
                &group_by_columns,
                input,
                base_columns,
                col_index_map,
                stmt,
                ctx,
                run,
            )?
        } else {
            // Regular grouped aggregation - pass limit for early termination
            self.execute_grouped_aggregation(
                aggregations,
                &group_by_columns,
                stmt,
                input,
                base_columns,
                col_index_map,
                ctx,
                aggregation_limit,
                run,
            )?
        };

        let groups = (group_by_columns.as_slice(), aggregations);
        let having_rows =
            self.having_groups(stmt, groups, ctx, (&result_columns, result_rows), blocks)?;
        // The kept groups ask the output's blocks, through windows too
        if let Some(blocks) = blocks {
            blocks.rows_asking(having_rows.len());
        }
        Ok((result_columns, having_rows, group_by_columns))
    }

    /// The groups of `rows`, slot rows of `columns` holding the group items
    /// and then `aggregations`, that `stmt`'s HAVING keeps: all without one
    pub(super) fn having_groups(
        &self,
        stmt: &SelectStatement,
        (group_by_columns, aggregations): (&[GroupByItem], &[SqlAggregateFunction]),
        ctx: &ExecutionContext,
        (columns, rows): (&[String], RowVec),
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<RowVec> {
        let Some(having) = stmt.having.as_deref() else {
            return Ok(rows);
        };
        // Each group asks the HAVING's blocks
        if let Some(blocks) = blocks {
            blocks.rows_asking(rows.len());
        }
        // HAVING reads every group item, aggregate and GROUPING() flag from its slot
        let mut slots = aggregate_slot_keys(group_by_columns, aggregations, &stmt.columns);
        let flags_held = stmt.group_by.modifier != GroupByModifier::None;
        let groups = (group_by_columns, aggregations.len());
        self.bind_grouping_flags(stmt, groups, &mut slots, flags_held);
        let tmp_result = Box::new(ExecutorResult::new(columns.to_vec(), rows));
        let mut having_result =
            self.apply_having(tmp_result, (stmt, having), columns, &slots, ctx, blocks)?;

        // Collect rows after HAVING filter
        let mut filtered_rows = RowVec::new();
        let mut row_id = 0i64;
        while having_result.next() {
            filtered_rows.push((row_id, having_result.take_row()));
            row_id += 1;
        }
        Ok(filtered_rows)
    }

    /// The output names of `stmt` when its SELECT list is nothing but its
    /// one row's calls, in their order, with no HAVING or ORDER BY: that row
    /// is its output as it stands
    pub(crate) fn calls_alone(
        stmt: &SelectStatement,
        aggregations: &[SqlAggregateFunction],
    ) -> Option<Vec<String>> {
        // Each item is its own slot's call: a slot another clause added, or
        // one the parse shared between items, moves the others
        let alone = stmt.having.is_none()
            && stmt.order_by.is_empty()
            && stmt.columns.len() == aggregations.len()
            && aggregations.iter().all(|agg| !agg.hidden)
            && stmt.columns.iter().zip(aggregations).all(|(column, agg)| {
                let call = match column {
                    Expression::Aliased(aliased) => aliased.expression.as_ref(),
                    other => other,
                };
                matches!(call, Expression::FunctionCall(f)
                    if is_aggregate_function(&f.function) && ExprKey::of_call(f) == agg.key)
            });
        alone.then(|| stmt.columns.iter().map(item_name).collect())
    }

    /// The one end of every aggregate path: `slot_rows` hold the group
    /// items, then one value per distinct aggregate; the result projects them
    /// onto the SELECT list and carries what ORDER BY alone names
    pub(crate) fn finish_aggregation(
        &self,
        path: AggregatePath,
        slots: AggregateSlots<'_>,
        ctx: &ExecutionContext,
        having_columns: Vec<String>,
        having_rows: RowVec,
    ) -> Result<Box<dyn QueryResult>> {
        path.taken();
        let AggregateSlots {
            stmt,
            written_stmt,
            aggregations,
            group_by_count,
            source_columns,
            blocks,
            alone,
            held,
        } = slots;
        // Each group HAVING kept asks the blocks of the items and sort keys
        if let Some(blocks) = blocks {
            blocks.rows_asking(having_rows.len());
        }
        // An ORDER BY key computed over the groups is projected with the items
        let keyed = self.with_order_by_items(stmt);
        let lifted = !std::ptr::eq(stmt, written_stmt);
        let stmt = keyed.as_ref().unwrap_or(stmt);
        let written_stmt = if lifted { written_stmt } else { stmt };
        let alone = alone.filter(|_| keyed.is_none());

        // A SELECT list of nothing but its calls is the row of their values
        if let Some(names) = alone {
            return Ok(Box::new(ExecutorResult::with_arc_columns(
                CompactArc::clone(names),
                having_rows,
            )));
        }
        if group_by_count == 0
            && std::ptr::eq(stmt, written_stmt)
            && let Some(names) = Self::calls_alone(stmt, aggregations)
        {
            return Ok(Box::new(ExecutorResult::new(names, having_rows)));
        }

        // ORDER BY may name a grouped column the SELECT list drops. Capture
        // those columns before projection consumes the aggregate rows; they
        // are appended below and trimmed again after the sort.
        let hidden_order_by_columns = self.sort_key_columns(
            stmt,
            source_columns,
            (group_by_count, aggregations),
            (&having_columns, &having_rows),
        )?;

        // Check for hidden aggregates (ORDER BY only) BEFORE cloning
        // These will be removed after sorting by the ProjectedResult wrapper
        let hidden_aggs: Vec<(usize, &SqlAggregateFunction)> = aggregations
            .iter()
            .enumerate()
            .filter(|(_, agg)| agg.hidden)
            .collect();

        // A prepared statement's projection is built once for its slot names
        let project = |columns: Vec<String>, rows: RowVec| match held {
            Some(calls) => {
                let projection = calls.projection(source_columns, &columns, || {
                    let built = (source_columns, aggregations, &columns[..]);
                    self.post_projection(stmt, built, blocks.is_some(), None)
                })?;
                Self::project_slots(&projection, ctx, columns, rows, blocks)
            }
            None => self.apply_post_aggregation_expressions(
                stmt,
                ctx,
                source_columns,
                aggregations,
                columns,
                rows,
                blocks,
            ),
        };

        // Apply post-aggregation expression evaluation and column projection
        // Only clone if we need the original data for hidden_aggs processing
        let (final_columns, final_rows) = if hidden_aggs.is_empty() {
            // No hidden aggregates - move data directly (no clone)
            project(having_columns, having_rows)?
        } else {
            // Hidden aggregates exist: extract only the needed columns
            // up front, then move the aggregated rows instead of cloning
            // the whole result set
            // Lifting rewrote the aggregates; the sort looks for them as written
            let written_keys: Option<Vec<ExprKey>> = if std::ptr::eq(stmt, written_stmt) {
                None
            } else {
                let (written, _) = self.parse_aggregations(written_stmt, Some(ctx))?;
                (written.len() == aggregations.len())
                    .then(|| written.iter().map(|agg| agg.key).collect())
            };
            let by_index: Vec<(String, Vec<Value>)> = hidden_aggs
                .iter()
                .map(|(agg_idx, agg)| {
                    let having_idx = group_by_count + agg_idx;
                    let values = having_rows
                        .iter()
                        .map(|(_, row)| {
                            row.get(having_idx)
                                .cloned()
                                .unwrap_or_else(Value::null_unknown)
                        })
                        .collect();
                    let key = written_keys.as_ref().map_or(agg.key, |keys| keys[*agg_idx]);
                    (key.hidden_column_name(), values)
                })
                .collect();

            let (mut cols, mut rows) = project(having_columns, having_rows)?;

            // Append hidden aggregates to the result for ORDER BY to use
            for (col_name, values) in by_index {
                cols.push(col_name);
                for (row_idx, (_, row)) in rows.iter_mut().enumerate() {
                    row.push(
                        values
                            .get(row_idx)
                            .cloned()
                            .unwrap_or_else(Value::null_unknown),
                    );
                }
            }

            (cols, rows)
        };

        // ORDER BY may reference a grouped column that the SELECT list does
        // not project. The sort runs after this function returns, so carry
        // those columns along; execute_select trims them back off once the
        // rows are ordered (the same contract the non-aggregate path uses).
        let (final_columns, final_rows) = Self::append_hidden_order_by_columns(
            final_columns,
            final_rows,
            hidden_order_by_columns,
        );

        let result: Box<dyn QueryResult> = Box::new(ExecutorResult::new(final_columns, final_rows));

        Ok(result)
    }

    /// What `stmt`'s ORDER BY and DISTINCT ON keys read of the slot `rows` of
    /// `columns` that the projection drops, per group, for the sort to read:
    /// each column of the FROM, `from`, under its name there, from the GROUP
    /// BY item it binds to; and in a column named after its identity, each
    /// GROUP BY expression a computed key writes and, under ROLLUP, CUBE or
    /// grouping sets, the flag of each GROUPING() call. The hidden ones of
    /// `aggregations` have columns of their own
    fn sort_key_columns(
        &self,
        stmt: &SelectStatement,
        from: &[String],
        (groups, aggregations): (usize, &[SqlAggregateFunction]),
        (columns, rows): (&[String], &RowVec),
    ) -> Result<Vec<(String, Vec<Value>)>> {
        let mut keys =
            (stmt.order_by.iter().map(|ob| &ob.expression)).chain(stmt.distinct_on.iter());
        let flags_held = stmt.group_by.modifier != GroupByModifier::None;
        let computed = match flags_held {
            true => keys.next().is_some(),
            false => has_group_by(stmt) && keys.any(|key| computed_sort_key(stmt, key)),
        };
        let (named, read_all) = uncopied_sort_inputs(stmt, from);
        let mut carried: Vec<(String, usize)> = Vec::new();
        let mut slots = KeyMap::default();
        let aggregate_at = |slot: usize| aggregations.get(slot.checked_sub(groups)?);
        if !read_all || groups > 0 && (computed || !named.is_empty()) {
            let group_by = self.parse_group_by(stmt, columns)?;
            slots = aggregate_slot_keys(&group_by, aggregations, &[]);
            if !named.is_empty() {
                let items = columns.get(..groups).unwrap_or_default();
                Self::bind_group_columns(stmt, from, &group_by, items, &mut slots);
                carried.extend(named.iter().filter_map(|(input, name)| {
                    let slot = slots.get(&ExprKey::of(name))?;
                    Some((from[*input].clone(), *slot))
                }));
            }
            if computed {
                let held = (&group_by[..], aggregations.len());
                self.bind_grouping_flags(stmt, held, &mut slots, flags_held);
                carried.extend(
                    (sort_key_call_slots(stmt, &slots).into_iter())
                        .filter(|(_, slot)| aggregate_at(*slot).is_none())
                        .map(|(key, slot)| (key.hidden_column_name(), slot)),
                );
            }
        }
        // A key that reads more than its names say may read any slot
        if !read_all {
            let copied = Self::select_sources(&stmt.columns, columns, None);
            for (slot, name) in columns.iter().enumerate() {
                if !carried.iter().any(|(_, held)| *held == slot)
                    && !aggregate_at(slot).is_some_and(|call| call.hidden)
                    && !copied.iter().any(|source| source.input == Some(slot))
                    && !(stmt.columns.iter()).any(|item| item_slot(item, &slots) == Some(slot))
                {
                    carried.push((name.clone(), slot));
                }
            }
        }
        Ok(carried
            .into_iter()
            .map(|(name, slot)| {
                let values = rows
                    .iter()
                    .map(|(_, row)| row.get(slot).cloned().unwrap_or_else(Value::null_unknown))
                    .collect();
                (name, values)
            })
            .collect())
    }

    fn append_hidden_order_by_columns(
        mut columns: Vec<String>,
        mut rows: RowVec,
        hidden: Vec<(String, Vec<Value>)>,
    ) -> (Vec<String>, RowVec) {
        for (name, values) in hidden {
            columns.push(name);
            for (row_idx, (_, row)) in rows.iter_mut().enumerate() {
                row.push(
                    values
                        .get(row_idx)
                        .cloned()
                        .unwrap_or_else(Value::null_unknown),
                );
            }
        }
        (columns, rows)
    }

    /// Apply post-aggregation expressions to the result
    /// This handles expressions like `CASE WHEN SUM(x) > 100 THEN 'big' ELSE 'small' END`
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_post_aggregation_expressions(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        source_columns: &[String],
        aggregations: &[SqlAggregateFunction],
        agg_columns: Vec<String>,
        agg_rows: RowVec,
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<(Vec<String>, RowVec)> {
        let built = (source_columns, aggregations, &agg_columns[..]);
        let params = Some(slot_params(ctx, blocks));
        let projection = self.post_projection(stmt, built, blocks.is_some(), params)?;
        Self::project_slots(&projection, ctx, agg_columns, agg_rows, blocks)
    }

    /// The projection of `stmt`'s SELECT list over slot rows named
    /// `agg_columns`, of `aggregations` over rows of `source_columns`; its
    /// programs fold `params` when they serve only that execution
    pub(crate) fn post_projection(
        &self,
        stmt: &SelectStatement,
        (source_columns, aggregations, agg_columns): (
            &[String],
            &[SqlAggregateFunction],
            &[String],
        ),
        blocks: bool,
        params: Option<&[Value]>,
    ) -> Result<PostProjection> {
        // Parse GROUP BY items for GROUPING() function support
        let group_by_columns = self.parse_group_by(stmt, agg_columns)?;
        if let Some(name) = ungrouped_read(stmt, &group_by_columns, source_columns, true) {
            return Err(ungrouped_column(&name));
        }

        let columns_to_use = &stmt.columns;

        // Names find the result columns that bare names and aliases point at
        let agg_col_index_map = build_column_index_map(agg_columns);
        // Identities find the slot of each group item and aggregate, however it is named
        let mut slot_keys = aggregate_slot_keys(&group_by_columns, aggregations, &stmt.columns);
        let item_names = agg_columns
            .get(..group_by_columns.len())
            .unwrap_or_default();
        Self::bind_group_columns(
            stmt,
            source_columns,
            &group_by_columns,
            item_names,
            &mut slot_keys,
        );
        let flags_held = stmt.group_by.modifier != GroupByModifier::None;
        let groups = (&group_by_columns[..], aggregations.len());
        self.bind_grouping_flags(stmt, groups, &mut slot_keys, flags_held);
        let slot_of = |expr: &Expression| slot_keys.get(&ExprKey::of(expr)).copied();

        // Check if we have any expressions that need post-processing
        // This includes CASE, Prefix (-SUM(x)), Infix (SUM(x) + 1), and non-aggregate
        // functions wrapping aggregates like COALESCE(SUM(x), 0)
        let has_post_agg_exprs = columns_to_use.iter().any(|col| match col {
            Expression::Case(_) | Expression::Prefix(_) | Expression::Infix(_) => true,
            Expression::FunctionCall(func) => {
                // Non-aggregate function wrapping aggregate (e.g., COALESCE(SUM(val), 0))
                !is_aggregate_function(&func.function)
                    && func.arguments.iter().any(expression_contains_aggregate)
            }
            Expression::Aliased(a) => match a.expression.as_ref() {
                Expression::Case(_) | Expression::Prefix(_) | Expression::Infix(_) => true,
                Expression::FunctionCall(func) => {
                    // Non-aggregate function wrapping aggregate (e.g., COALESCE(SUM(val), 0) AS x)
                    !is_aggregate_function(&func.function)
                        && func.arguments.iter().any(expression_contains_aggregate)
                }
                _ => false,
            },
            _ => false,
        });

        // Check if SELECT columns match the aggregation columns (group by + aggregates)
        // If they differ, we need to project the result to match SELECT order
        let select_col_count = columns_to_use.len();
        let agg_col_count = agg_columns.len();
        let needs_projection = select_col_count != agg_col_count || has_post_agg_exprs;

        if !needs_projection {
            // Each SELECT column already sits in its slot, in order, under the name it shows
            let columns_match = columns_to_use.iter().enumerate().all(|(i, col_expr)| {
                let Some(name) = agg_columns.get(i) else {
                    return false;
                };
                match col_expr {
                    Expression::Identifier(id) => name.to_lowercase() == id.value_lower.as_str(),
                    Expression::QualifiedIdentifier(qid) => {
                        name.to_lowercase()
                            == qualified(&qid.qualifier.value_lower, &qid.name.value_lower)
                    }
                    Expression::Aliased(a) => {
                        slot_of(&a.expression) == Some(i)
                            && name.to_lowercase() == a.alias.value_lower.as_str()
                    }
                    Expression::FunctionCall(func) if is_aggregate_function(&func.function) => {
                        slot_of(col_expr) == Some(i)
                            && self.get_aggregate_column_name(func) == *name
                    }
                    _ => {
                        slot_of(col_expr) == Some(i) && self.expression_to_string(col_expr) == *name
                    }
                }
            });
            if columns_match {
                // The rows are the SELECT list's, named as its items are: a
                // slot of a column or an alias may carry another spelling
                let spelled = agg_columns
                    .iter()
                    .zip(&stmt.columns)
                    .enumerate()
                    .filter_map(|(at, (name, item))| {
                        let spelled = item_spelled_name(item).filter(|s| *s != name.as_str())?;
                        Some((at, spelled.to_string()))
                    })
                    .collect();
                return Ok(PostProjection::Same(spelled));
            }
        }

        // Build new result with all SELECT columns in order
        let mut final_columns = Vec::new();
        let mut column_sources: Vec<ColumnSource> = Vec::new();

        let make_source = |expr: &Expression| ColumnSource::Expression(Box::new(expr.clone()));

        for col_expr in columns_to_use {
            final_columns.push(item_name(col_expr));
            // A column a GROUP BY item reads is that item's slot, whatever
            // name another result column carries
            if let Some(slot) = match col_expr {
                Expression::Identifier(_) | Expression::QualifiedIdentifier(_) => {
                    slot_of(col_expr).filter(|&slot| slot < group_by_columns.len())
                }
                _ => None,
            } {
                column_sources.push(ColumnSource::AggSlot(slot));
                continue;
            }
            match col_expr {
                Expression::Identifier(id) => {
                    // A name no result column carries may be another alias of a shared slot
                    match slot_of(col_expr)
                        .filter(|_| !agg_col_index_map.contains_key(id.value_lower.as_str()))
                    {
                        Some(slot) => column_sources.push(ColumnSource::AggSlot(slot)),
                        None if agg_col_index_map.contains_key(id.value_lower.as_str()) => {
                            column_sources.push(ColumnSource::AggColumn(id.value_lower.to_string()))
                        }
                        // Neither grouped nor aggregated: the slot compiler refuses it
                        None => column_sources.push(make_source(col_expr)),
                    }
                }
                Expression::QualifiedIdentifier(qid) => {
                    let (qualifier, name) = (&qid.qualifier.value_lower, &qid.name.value_lower);
                    match qualified_index(&agg_col_index_map, qualifier, name) {
                        Some(index) => column_sources
                            .push(ColumnSource::AggColumn(agg_columns[index].to_lowercase())),
                        None => column_sources.push(make_source(col_expr)),
                    }
                }
                Expression::FunctionCall(func) => {
                    if is_aggregate_function(&func.function) {
                        column_sources.push(match slot_of(col_expr) {
                            Some(slot) => ColumnSource::AggSlot(slot),
                            None => make_source(col_expr),
                        });
                    } else {
                        // Non-aggregate function: a GROUP BY expression column is
                        // read as it is, anything else is evaluated
                        match slot_of(col_expr) {
                            Some(slot) => column_sources.push(ColumnSource::AggSlot(slot)),
                            None => column_sources.push(make_source(col_expr)),
                        }
                    }
                }
                Expression::Aliased(aliased) => {
                    // The item by its own identity, never by its alias: an
                    // alias may repeat the name another slot carries
                    if let Some(slot) = slot_of(&aliased.expression) {
                        column_sources.push(ColumnSource::AggSlot(slot));
                    } else {
                        match aliased.expression.as_ref() {
                            Expression::FunctionCall(func)
                                if is_aggregate_function(&func.function) =>
                            {
                                // Read by identity, not alias: a deduplicated aggregate keeps one name
                                if let Some(slot) = slot_of(&aliased.expression) {
                                    column_sources.push(ColumnSource::AggSlot(slot));
                                } else {
                                    // Last resort: evaluate the expression
                                    column_sources.push(ColumnSource::Expression(Box::new(
                                        aliased.expression.as_ref().clone(),
                                    )));
                                }
                            }
                            Expression::Case(_) => {
                                // CASE with aggregates - needs evaluation
                                column_sources.push(ColumnSource::Expression(Box::new(
                                    aliased.expression.as_ref().clone(),
                                )));
                            }
                            _ => {
                                // A grouped expression is read from its slot, anything else evaluated
                                if let Some(slot) = slot_of(&aliased.expression) {
                                    column_sources.push(ColumnSource::AggSlot(slot));
                                } else {
                                    column_sources.push(ColumnSource::Expression(Box::new(
                                        aliased.expression.as_ref().clone(),
                                    )));
                                }
                            }
                        }
                    }
                }
                Expression::Case(_) => {
                    if let Some(slot) = slot_of(col_expr) {
                        // CASE is a GROUP BY column - use existing value
                        column_sources.push(ColumnSource::AggSlot(slot));
                    } else {
                        // CASE with aggregates - needs evaluation
                        column_sources.push(make_source(col_expr));
                    }
                }
                _ => {
                    // A grouped expression is read from its slot, anything else evaluated
                    match slot_of(col_expr) {
                        Some(slot) => column_sources.push(ColumnSource::AggSlot(slot)),
                        None => column_sources.push(make_source(col_expr)),
                    }
                }
            }
        }

        // Plain expression sources compile once for the row loop; a group
        // item or aggregate inside one reads its slot, whatever names it
        let reads = column_sources
            .into_iter()
            .map(|source| {
                Ok(match source {
                    ColumnSource::AggColumn(col_name) => {
                        SlotRead::Slot(agg_col_index_map.get(&col_name).copied())
                    }
                    ColumnSource::AggSlot(idx) => SlotRead::Slot(Some(idx)),
                    ColumnSource::Expression(expr) => SlotRead::Program(compile_over_groups(
                        &expr,
                        (stmt, agg_columns),
                        crate::functions::registry::global_registry(),
                        &slot_keys,
                        blocks,
                        params,
                    )?),
                })
            })
            .collect::<Result<_>>()?;
        Ok(PostProjection::Project(final_columns, reads))
    }

    /// The rows of `projection` over the slot rows `agg_rows`, named
    /// `agg_columns`, it was built for
    pub(crate) fn project_slots(
        projection: &PostProjection,
        ctx: &ExecutionContext,
        mut agg_columns: Vec<String>,
        agg_rows: RowVec,
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<(Vec<String>, RowVec)> {
        let (final_columns, reads) = match projection {
            PostProjection::Same(spelled) => {
                for (at, name) in spelled {
                    if let Some(slot) = agg_columns.get_mut(*at) {
                        slot.clone_from(name);
                    }
                }
                return Ok((agg_columns, agg_rows));
            }
            PostProjection::Project(names, reads) => (names.clone(), reads),
        };

        // A program binds this run's parameters and sets once, not per group
        let params = slot_params(ctx, blocks);
        let bind = |program: &super::expression::SharedProgram| {
            let program = super::expression::Program::bound(program.clone(), params);
            blocks
                .and_then(|blocks| blocks.bind_members(&program))
                .unwrap_or(program)
        };
        let programs: smallvec::SmallVec<[Option<super::expression::SharedProgram>; 8]> = reads
            .iter()
            .map(|read| match read {
                SlotRead::Program(program) => Some(bind(program)),
                _ => None,
            })
            .collect();

        // Evaluate each row
        let mut final_rows = RowVec::with_capacity(agg_rows.len());
        let mut vm = super::expression::ExprVM::new();

        for (id, row) in agg_rows {
            ctx.charge(DeadlineSite::Aggregate, 1)?;
            // Use CompactVec directly to avoid Vec→CompactVec conversion
            let mut new_values: CompactVec<Value> = CompactVec::with_capacity(reads.len());

            for (at, read) in reads.iter().enumerate() {
                let value = match read {
                    SlotRead::Slot(Some(idx)) => {
                        row.get(*idx).cloned().unwrap_or(Value::null_unknown())
                    }
                    SlotRead::Slot(None) => Value::null_unknown(),
                    SlotRead::Program(held) => {
                        let program = programs.get(at).and_then(Option::as_ref).unwrap_or(held);
                        vm.execute(program, &run_context(&row, ctx, blocks))?
                    }
                };
                new_values.push(value);
            }

            final_rows.push((id, Row::from_compact_vec(new_values)));
        }

        Ok((final_columns, final_rows))
    }

    /// Get the column name for an aggregate function
    fn get_aggregate_column_name(&self, func: &crate::parser::ast::FunctionCall) -> String {
        super::utils::function_call_to_string(func)
    }

    /// Find the GROUP BY column index for a GROUPING() function call
    /// Returns the index (0-based) of the GROUP BY column that matches the GROUPING() argument
    fn find_grouping_column_index(
        &self,
        func: &crate::parser::ast::FunctionCall,
        group_by_columns: &[GroupByItem],
    ) -> Option<usize> {
        // The first item written as the argument is: its column, qualified
        // alike, its alias, or its expression. Else the item whose column
        // the argument names, qualified or not, as a column binds; several
        // such items name one only when they all write the same column
        let arg = func.arguments.first()?;
        let column = match arg {
            Expression::Identifier(id) => Some((None, id.value_lower.as_str())),
            Expression::QualifiedIdentifier(qid) => Some((
                Some(qid.qualifier.value_lower.as_str()),
                qid.name.value_lower.as_str(),
            )),
            _ => None,
        };
        // Some(true) when written alike, Some(false) when named by its column
        let names = |table: Option<&str>, name: &str| {
            let (qualifier, arg) = column?;
            if !eq_folded(name, arg) {
                return None;
            }
            match (qualifier, table) {
                (Some(arg), Some(item)) => eq_folded(item, arg).then_some(true),
                (None, None) => Some(true),
                _ => Some(false),
            }
        };
        let key = ExprKey::of(arg);
        let mut named: Option<usize> = None;
        let mut alike = true;
        for (at, item) in group_by_columns.iter().enumerate() {
            let read = match (item, column_parts(item)) {
                (_, Some((table, name))) => names(table, name),
                (GroupByItem::Expression { expr, .. }, None) => {
                    (ExprKey::of(expr) == key).then_some(true)
                }
                (GroupByItem::Column(_), None) => None,
            };
            let alias = match item {
                GroupByItem::Expression { display_name, .. } => column
                    .filter(|(qualifier, _)| qualifier.is_none())
                    .and_then(|_| names(None, display_name)),
                GroupByItem::Column(_) => None,
            };
            match read.max(alias) {
                Some(true) => return Some(at),
                Some(false) => match named {
                    None => named = Some(at),
                    Some(first) => alike &= same_column(&group_by_columns[first], item),
                },
                None => {}
            }
        }
        named.filter(|_| alike)
    }

    /// Binds in `slots` each column `stmt`'s SELECT list, ORDER BY, DISTINCT ON
    /// and window definitions read of `source` that a GROUP BY item of `items`,
    /// named `names`, holds to that item's slot: no alias takes its place
    fn bind_group_columns(
        stmt: &SelectStatement,
        source: &[String],
        items: &[GroupByItem],
        names: &[String],
        slots: &mut KeyMap<ExprKey, usize>,
    ) {
        let mut refs = Vec::new();
        let order = stmt.order_by.iter().map(|o| &o.expression);
        let defs = stmt.window_defs.iter().flat_map(|w| w.expressions());
        let keys = order.chain(&stmt.distinct_on);
        for expr in stmt.columns.iter().chain(keys).chain(defs) {
            column_refs(expr, &mut refs);
        }
        let mut item_refs = Vec::new();
        for item in items {
            if let GroupByItem::Expression { expr, .. } = item {
                column_refs(expr, &mut item_refs);
            }
        }
        let mut spelled: Vec<(Option<&str>, &str)> = refs
            .iter()
            .chain(&item_refs)
            .filter_map(|reference| match reference {
                Expression::Identifier(id) => Some(qualified_parts(&id.value_lower)),
                Expression::QualifiedIdentifier(q) => {
                    Some((Some(q.qualifier.value_lower.as_str()), &q.name.value_lower))
                }
                _ => None,
            })
            .collect();
        spelled.extend(items.iter().filter_map(|item| match item {
            GroupByItem::Column(name) => Some(qualified_parts(name)),
            GroupByItem::Expression { .. } => None,
        }));
        let registry = crate::functions::registry::global_registry();
        let source = columns_named(source, &spelled);
        let source = super::expression::CompileContext::new(&source, registry);
        let column_of = |reference: &Expression| {
            source
                .reference(reference)
                .and_then(|reference| reference.row_column())
                .map(usize::from)
        };
        let held: Vec<Option<usize>> = items
            .iter()
            .map(|item| match item {
                GroupByItem::Column(name) => column_of(&Expression::Identifier(
                    crate::parser::ast::Identifier::new(
                        crate::parser::token::Token::new(
                            crate::parser::token::TokenType::Identifier,
                            name,
                            crate::parser::token::Position::default(),
                        ),
                        name.as_str(),
                    ),
                )),
                GroupByItem::Expression { expr, .. } => column_of(expr),
            })
            .collect();
        let item_keys = aggregate_slot_keys(items, &[], &stmt.columns);
        let item_names = super::expression::CompileContext::new(names, registry);
        for reference in refs {
            let Some(column) = column_of(reference) else {
                continue;
            };
            if let Some(at) = group_item_read(reference, column, &held, &item_keys, &item_names) {
                slots.insert(ExprKey::of(reference), at);
            }
        }
    }

    /// The ORDER BY of an aggregate that orders its own input, with the
    /// NULLS placement the query asked for
    pub(crate) fn aggregate_order_keys(
        order_by: &[crate::parser::ast::OrderByExpression],
    ) -> Vec<crate::functions::AggregateOrder> {
        order_by
            .iter()
            .map(|order| crate::functions::AggregateOrder {
                ascending: order.ascending,
                nulls_first: order.nulls_first,
            })
            .collect()
    }

    /// The running state of one aggregate call: the registry's function with
    /// the call's extra arguments, ORDER BY and DISTINCT applied, the one way
    /// every path builds it; None for a name the registry does not know
    pub(crate) fn aggregate_state(
        registry: &crate::functions::FunctionRegistry,
        name: &str,
        distinct: bool,
        extra_args: &[Value],
        order_by: &[crate::parser::ast::OrderByExpression],
    ) -> Option<AggregateState> {
        registry.get_aggregate(name).map(|function| {
            AggregateState::new(
                function,
                distinct,
                extra_args,
                Self::aggregate_order_keys(order_by),
            )
        })
    }

    /// Aggregate the rows of `input`, held or read as they come, then run the
    /// window functions over the aggregate's output, the calls fed by the
    /// `held` feed when a plan holds one
    pub(super) fn execute_aggregation_then_windows(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        input: FeedInput<'_, impl RowSource>,
        base_columns: &[String],
        held: Option<&HeldFeed>,
    ) -> Result<WindowOutput> {
        let (aggregations, _) = self.parse_aggregations(stmt, Some(ctx))?;
        let path = AggregatePath::General;
        let run = (None, held, None);
        self.windows_over_groups(path, stmt, &aggregations, ctx, input, base_columns, run)
    }

    /// Bind each GROUPING() call `stmt` writes to the flag of the item it
    /// names, held after the `items` and `aggregations` slots when `held`:
    /// ROLLUP, CUBE and grouping sets hold one per item, a plain GROUP BY none
    fn bind_grouping_flags(
        &self,
        stmt: &SelectStatement,
        (items, aggregations): (&[GroupByItem], usize),
        slots: &mut KeyMap<ExprKey, usize>,
        held: bool,
    ) {
        if !held {
            return;
        }
        let calls = statement_grouping_calls(stmt);
        let flags = items.len() + aggregations;
        for call in calls.iter().flat_map(|call| grouping_flag_calls(call)) {
            if let Some(at) = self.find_grouping_column_index(&call, items) {
                slots.entry(ExprKey::of_call(&call)).or_insert(flags + at);
            }
        }
    }

    /// The window functions of `stmt` over its groups of `aggregations`,
    /// grouped from the rows of `input` as any aggregation groups them, and
    /// each GROUPING() call read from its group's flag; `path` grouped them,
    /// the windows' programs those `windows` keeps for the statement
    #[allow(clippy::too_many_arguments)]
    pub(super) fn windows_over_groups(
        &self,
        path: AggregatePath,
        stmt: &SelectStatement,
        aggregations: &[SqlAggregateFunction],
        ctx: &ExecutionContext,
        input: FeedInput<'_, impl RowSource>,
        base_columns: &[String],
        (blocks, held, windows): (
            Option<&dyn SubqueryExecutor>,
            Option<&HeldFeed>,
            Option<&HeldWindow>,
        ),
    ) -> Result<WindowOutput> {
        let run = (blocks, held);
        let read = (base_columns, HeldNames::default());
        let (mut columns, mut rows, items) =
            self.aggregate_groups(stmt, aggregations, ctx, input, read, run)?;
        let mut slots = aggregate_slot_keys(&items, aggregations, &stmt.columns);
        let item_names = columns.get(..items.len()).unwrap_or_default();
        Self::bind_group_columns(stmt, base_columns, &items, item_names, &mut slots);
        if let Some(name) = ungrouped_read(stmt, &items, base_columns, true) {
            return Err(ungrouped_column(&name));
        }
        // A plain GROUP BY's groups hold every item: a GROUPING() call the
        // windows read reads a flag of 0 each group carries for it here
        let mut flags_held = stmt.group_by.modifier != GroupByModifier::None;
        if !flags_held && has_group_by(stmt) && !statement_grouping_calls(stmt).is_empty() {
            debug_assert_eq!(columns.len(), items.len() + aggregations.len());
            for at in 0..items.len() {
                columns.push(format!("__grouping_{at}__"));
            }
            for (_, row) in rows.iter_mut() {
                for _ in 0..items.len() {
                    row.push(Value::Integer(0));
                }
            }
            flags_held = true;
        }
        let groups = (&items[..], aggregations.len());
        self.bind_grouping_flags(stmt, groups, &mut slots, flags_held);
        path.taken();
        self.execute_select_with_window_functions_over_groups(
            stmt,
            ctx,
            (&rows, &columns),
            &slots,
            (blocks, windows),
        )
    }

    /// Parse aggregate functions from SELECT list; `ctx` binds the parameters
    /// an extra argument reads, None where only the shape is asked
    /// Returns: (aggregations, non_agg_columns, post_agg_expressions)
    pub(crate) fn parse_aggregations(
        &self,
        stmt: &SelectStatement,
        ctx: Option<&ExecutionContext>,
    ) -> Result<(Vec<SqlAggregateFunction>, Vec<String>)> {
        self.parse_calls(stmt, ExtraArgsRead::With(ctx, None))
    }

    /// [`Self::parse_aggregations`] with the calls' extra arguments unread,
    /// for the shape of a plan that does not run them
    pub(crate) fn parse_aggregation_shape(
        &self,
        stmt: &SelectStatement,
    ) -> Result<(Vec<SqlAggregateFunction>, Vec<String>)> {
        self.parse_calls(stmt, ExtraArgsRead::Unread)
    }

    /// The aggregate calls of `stmt` for their identities alone, their extra
    /// arguments unread: a block's name an enclosing row before it binds
    pub(crate) fn parse_aggregation_calls(
        &self,
        stmt: &SelectStatement,
    ) -> Result<Vec<SqlAggregateFunction>> {
        Ok(self.parse_calls(stmt, ExtraArgsRead::Unread)?.0)
    }

    /// The aggregate calls of a subquery block's bound `stmt`, each keeping
    /// its extra arguments as written when one is not a literal
    pub(crate) fn parse_block_aggregations(
        &self,
        stmt: &SelectStatement,
    ) -> Result<Vec<SqlAggregateFunction>> {
        Ok(self.parse_calls(stmt, ExtraArgsRead::Block)?.0)
    }

    /// The aggregate calls of a statement's `stmt`, each keeping its extra
    /// arguments as written when one is not a literal, for each run to read
    pub(crate) fn parse_held_aggregations(
        &self,
        stmt: &SelectStatement,
    ) -> Result<Vec<SqlAggregateFunction>> {
        Ok(self.parse_calls(stmt, ExtraArgsRead::Held)?.0)
    }

    fn parse_calls(
        &self,
        stmt: &SelectStatement,
        ctx: ExtraArgsRead<'_>,
    ) -> Result<(Vec<SqlAggregateFunction>, Vec<String>)> {
        let mut aggregations = Vec::new();
        let mut non_agg_columns = Vec::new();

        for col_expr in &stmt.columns {
            self.extract_aggregates_from_expr(
                col_expr,
                &mut aggregations,
                &mut non_agg_columns,
                ctx,
            )?;
        }
        let select_count = aggregations.len();

        // Also extract aggregates from HAVING clause
        // These need to be computed even if they're not in SELECT
        if let Some(ref having) = stmt.having {
            self.extract_aggregates_from_expr(
                having,
                &mut aggregations,
                &mut non_agg_columns,
                ctx,
            )?;
        }

        // Also extract aggregates from ORDER BY clause
        // These need to be computed even if they're not in SELECT (marked as hidden)
        // Record the count before adding ORDER BY aggregates
        let visible_count = aggregations.len();
        for order_expr in &stmt.order_by {
            self.extract_aggregates_from_expr(
                &order_expr.expression,
                &mut aggregations,
                &mut non_agg_columns,
                ctx,
            )?;
        }
        // A named window a function refers to with OVER w may partition or
        // order by an aggregate as well; it is computed like ORDER BY's
        for window in &stmt.window_defs {
            for expr in window
                .partition_by
                .iter()
                .chain(window.order_by.iter().map(|o| &o.expression))
            {
                self.extract_aggregates_from_expr(
                    expr,
                    &mut aggregations,
                    &mut non_agg_columns,
                    ctx,
                )?;
            }
        }
        // An ORDER BY aggregate the SELECT list does not compute is hidden
        for i in visible_count..aggregations.len() {
            let already_exists = aggregations[..visible_count]
                .iter()
                .any(|existing| existing.key == aggregations[i].key);
            if !already_exists {
                aggregations[i].hidden = true;
            }
        }
        // A HAVING aggregate the sort reads too is carried to it, unless SELECT holds it
        for i in select_count..visible_count {
            let key = aggregations[i].key;
            if aggregations[visible_count..]
                .iter()
                .any(|agg| agg.key == key)
                && !aggregations[..select_count]
                    .iter()
                    .any(|agg| agg.key == key)
            {
                aggregations[i].hidden = true;
            }
        }
        // One slot per distinct call, whichever clause wrote it first
        let mut seen: KeySet<ExprKey> = KeySet::default();
        aggregations.retain(|agg| seen.insert(agg.key));

        Ok((aggregations, non_agg_columns))
    }

    /// Extract aggregate functions from an expression (recursively)
    fn extract_aggregates_from_expr(
        &self,
        expr: &Expression,
        aggregations: &mut Vec<SqlAggregateFunction>,
        non_agg_columns: &mut Vec<String>,
        ctx: ExtraArgsRead<'_>,
    ) -> Result<()> {
        match expr {
            Expression::FunctionCall(func) => {
                if is_aggregate_function(&func.function) {
                    // Check for nested aggregates - this is invalid SQL
                    // e.g., SUM(COUNT(*)) or AVG(SUM(x)) should return an error
                    for arg in &func.arguments {
                        if expression_contains_aggregate(arg) {
                            return Err(crate::core::Error::InvalidArgument(format!(
                                "aggregate function calls cannot be nested: {}",
                                func.function
                            )));
                        }
                    }

                    let (column, distinct, (extra_args, extra_error), expression, row_args) =
                        self.extract_agg_column(&func.arguments, ctx)?;
                    let column_lower = column.to_lowercase();
                    aggregations.push(SqlAggregateFunction {
                        name: func.function.to_string(),
                        column,
                        column_lower,
                        alias: None,
                        distinct: distinct || func.is_distinct,
                        extra_args,
                        extra_written: func.arguments.len() > 1,
                        extra_error,
                        extra_exprs: ctx.written(&func.arguments).filter(|_| row_args.is_none()),
                        row_args,
                        expression,
                        order_by: func.order_by.clone(),
                        filter: func.filter.as_ref().map(|f| (**f).clone()),
                        hidden: false,
                        key: ExprKey::of_call(func),
                    });
                } else {
                    // Non-aggregate function: recursively check arguments for nested aggregates
                    // e.g., COALESCE(SUM(val), 0), ABS(SUM(val)), etc.
                    for arg in &func.arguments {
                        self.extract_aggregates_from_expr(arg, aggregations, non_agg_columns, ctx)?;
                    }
                }
            }
            Expression::Aliased(aliased) => {
                // For aliased expressions, extract aggregates from the inner expression
                self.extract_aggregates_from_aliased(aliased, aggregations, non_agg_columns, ctx)?;
            }
            Expression::Identifier(id) => {
                non_agg_columns.push(id.value.to_string());
            }
            Expression::Case(case) => {
                // Extract aggregates from CASE expression
                if let Some(value) = &case.value {
                    self.extract_aggregates_from_expr(value, aggregations, non_agg_columns, ctx)?;
                }
                for when_clause in &case.when_clauses {
                    self.extract_aggregates_from_expr(
                        &when_clause.condition,
                        aggregations,
                        non_agg_columns,
                        ctx,
                    )?;
                    self.extract_aggregates_from_expr(
                        &when_clause.then_result,
                        aggregations,
                        non_agg_columns,
                        ctx,
                    )?;
                }
                if let Some(ref else_val) = case.else_value {
                    self.extract_aggregates_from_expr(
                        else_val,
                        aggregations,
                        non_agg_columns,
                        ctx,
                    )?;
                }
            }
            Expression::Infix(infix) => {
                self.extract_aggregates_from_expr(&infix.left, aggregations, non_agg_columns, ctx)?;
                self.extract_aggregates_from_expr(
                    &infix.right,
                    aggregations,
                    non_agg_columns,
                    ctx,
                )?;
            }
            Expression::Prefix(prefix) => {
                self.extract_aggregates_from_expr(
                    &prefix.right,
                    aggregations,
                    non_agg_columns,
                    ctx,
                )?;
            }
            Expression::Cast(cast) => {
                self.extract_aggregates_from_expr(&cast.expr, aggregations, non_agg_columns, ctx)?;
            }
            Expression::QuantifiedSet(set) => {
                self.extract_aggregates_from_expr(&set.left, aggregations, non_agg_columns, ctx)?;
            }
            Expression::In(in_expr) => {
                for expr in [&in_expr.left, &in_expr.right] {
                    self.extract_aggregates_from_expr(expr, aggregations, non_agg_columns, ctx)?;
                }
            }
            Expression::AllAny(all_any) => {
                self.extract_aggregates_from_expr(
                    &all_any.left,
                    aggregations,
                    non_agg_columns,
                    ctx,
                )?;
            }
            Expression::Between(between) => {
                for expr in [&between.expr, &between.lower, &between.upper] {
                    self.extract_aggregates_from_expr(expr, aggregations, non_agg_columns, ctx)?;
                }
            }
            Expression::Like(like) => {
                for expr in [&like.left, &like.pattern].into_iter().chain(&like.escape) {
                    self.extract_aggregates_from_expr(expr, aggregations, non_agg_columns, ctx)?;
                }
            }
            Expression::ExpressionList(list) => {
                for expr in &list.expressions {
                    self.extract_aggregates_from_expr(expr, aggregations, non_agg_columns, ctx)?;
                }
            }
            Expression::List(list) => {
                for expr in &list.elements {
                    self.extract_aggregates_from_expr(expr, aggregations, non_agg_columns, ctx)?;
                }
            }
            // An aggregate a window function takes as its argument, or
            // partitions or orders by, is computed like any other
            Expression::Window(window) => {
                for expr in window
                    .function
                    .arguments
                    .iter()
                    .chain(window.partition_by.iter())
                    .chain(window.order_by.iter().map(|o| &o.expression))
                {
                    self.extract_aggregates_from_expr(expr, aggregations, non_agg_columns, ctx)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Extract aggregates from an aliased expression
    fn extract_aggregates_from_aliased(
        &self,
        aliased: &crate::parser::ast::AliasedExpression,
        aggregations: &mut Vec<SqlAggregateFunction>,
        non_agg_columns: &mut Vec<String>,
        ctx: ExtraArgsRead<'_>,
    ) -> Result<()> {
        match aliased.expression.as_ref() {
            Expression::FunctionCall(func) => {
                if is_aggregate_function(&func.function) {
                    // Check for nested aggregates - this is invalid SQL
                    // e.g., SUM(COUNT(*)) AS total should return an error
                    for arg in &func.arguments {
                        if expression_contains_aggregate(arg) {
                            return Err(crate::core::Error::InvalidArgument(format!(
                                "aggregate function calls cannot be nested: {}",
                                func.function
                            )));
                        }
                    }

                    let (column, distinct, (extra_args, extra_error), expression, row_args) =
                        self.extract_agg_column(&func.arguments, ctx)?;
                    let column_lower = column.to_lowercase();
                    aggregations.push(SqlAggregateFunction {
                        name: func.function.to_string(),
                        column,
                        column_lower,
                        alias: Some(aliased.alias.value.to_string()),
                        distinct: distinct || func.is_distinct,
                        extra_args,
                        extra_written: func.arguments.len() > 1,
                        extra_error,
                        extra_exprs: ctx.written(&func.arguments).filter(|_| row_args.is_none()),
                        row_args,
                        expression,
                        order_by: func.order_by.clone(),
                        filter: func.filter.as_ref().map(|f| (**f).clone()),
                        hidden: false,
                        key: ExprKey::of_call(func),
                    });
                } else {
                    // Non-aggregate function: recursively check arguments for nested aggregates
                    // e.g., COALESCE(SUM(val), 0) AS total, ABS(SUM(val)) AS abs_sum
                    for arg in &func.arguments {
                        self.extract_aggregates_from_expr(arg, aggregations, non_agg_columns, ctx)?;
                    }
                }
            }
            _ => {
                self.extract_aggregates_from_expr(
                    &aliased.expression,
                    aggregations,
                    non_agg_columns,
                    ctx,
                )?;
            }
        }
        Ok(())
    }

    /// Extract column name, expression, and extra arguments from aggregate function arguments
    ///
    /// Returns: (column_name, distinct, extra_args, expression)
    /// - column_name: The column or expression string the aggregate operates on (* for COUNT(*))
    /// - distinct: Whether DISTINCT was found in arguments
    /// - extra_args: Additional arguments (e.g., separator for STRING_AGG) and
    ///   the error one gave, see [`aggregate_extra_args`]
    /// - expression: The expression to evaluate (Some for complex expressions like val * 2)
    /// - row_args: The extra arguments when they are read for each row, see [`row_args`]
    fn extract_agg_column(
        &self,
        args: &[Expression],
        ctx: ExtraArgsRead<'_>,
    ) -> Result<(String, bool, ExtraArgs, Option<Expression>, RowArgs)> {
        if args.is_empty() {
            return Ok(("*".to_string(), false, (Vec::new(), None), None, None));
        }

        let (column, distinct, expression) = match &args[0] {
            Expression::Star(_) => ("*".to_string(), false, None),
            Expression::Identifier(id) => (id.value.to_string(), false, None),
            Expression::QualifiedIdentifier(qid) => {
                // Use full qualified name (e.g., "p.price" instead of just "price")
                // This is needed for JOIN queries where columns are qualified with table aliases
                let qualified_name = qualified(&qid.qualifier.value, &qid.name.value);
                (qualified_name, false, None)
            }
            // For expressions like val * 2, a + b, etc. - store the expression
            expr => {
                let expr_str = self.expression_to_string(expr);
                (expr_str, false, Some(expr.clone()))
            }
        };

        let later = args.get(1..).unwrap_or_default();
        let blocks = match ctx {
            ExtraArgsRead::With(_, blocks) => blocks,
            _ => None,
        };
        let row_args = row_args(args, blocks);
        let extra = match ctx {
            _ if row_args.is_some() => (Vec::new(), None),
            ExtraArgsRead::With(ctx, blocks) => aggregate_extra_args(later, ctx, blocks, None)?,
            // A call that reads one of them for each run keeps them all written
            ExtraArgsRead::Block | ExtraArgsRead::Held if written_extra_args(args).is_some() => {
                (Vec::new(), None)
            }
            ExtraArgsRead::Block | ExtraArgsRead::Held => {
                aggregate_extra_args(later, None, None, None)?
            }
            ExtraArgsRead::Unread => (Vec::new(), None),
        };
        Ok((column, distinct, extra, expression, row_args))
    }

    /// Parse GROUP BY clause
    pub(crate) fn parse_group_by(
        &self,
        stmt: &SelectStatement,
        _base_columns: &[String],
    ) -> Result<Vec<GroupByItem>> {
        let mut group_items = Vec::new();

        for expr in grouping_items(stmt) {
            if expression_contains_aggregate(expr) {
                return Err(aggregate_group_key());
            }
            match expr {
                Expression::Identifier(id) => {
                    let named = grouped_item(stmt, expr).map(|item| &stmt.columns[item]);
                    if let Some(Expression::Aliased(aliased)) = named {
                        // Use the aliased expression, with the alias as the display name
                        group_items.push(GroupByItem::Expression {
                            expr: (*aliased.expression).clone(),
                            display_name: id.value.to_string(),
                        });
                    } else {
                        // Regular column reference
                        group_items.push(GroupByItem::Column(id.value.to_string()));
                    }
                }
                Expression::QualifiedIdentifier(qid) => {
                    // Use full qualified name (e.g., "c.name" instead of just "name")
                    let qualified_name = qualified(&qid.qualifier.value, &qid.name.value);
                    group_items.push(GroupByItem::Column(qualified_name));
                }
                Expression::IntegerLiteral(lit) => {
                    // GROUP BY 1 refers to first SELECT column (1-indexed)
                    if let Some(at) = grouped_item(stmt, expr) {
                        // Convert position to the actual SELECT column expression
                        let select_col = &stmt.columns[at];
                        if expression_contains_aggregate(select_col) {
                            return Err(aggregate_group_key());
                        }
                        match select_col {
                            Expression::Identifier(id) => {
                                // Simple column reference - use the column name
                                group_items.push(GroupByItem::Column(id.value.to_string()));
                            }
                            Expression::Aliased(aliased) => {
                                // Aliased expression - extract the underlying expression
                                match aliased.expression.as_ref() {
                                    Expression::Identifier(id) => {
                                        // Aliased column reference
                                        group_items.push(GroupByItem::Column(id.value.to_string()));
                                    }
                                    expr => {
                                        // Complex expression with alias
                                        group_items.push(GroupByItem::Expression {
                                            expr: expr.clone(),
                                            display_name: aliased.alias.value.to_string(),
                                        });
                                    }
                                }
                            }
                            expr => {
                                // Other expressions (e.g., function calls)
                                let display_name = self.find_expression_alias(stmt, expr);
                                group_items.push(GroupByItem::Expression {
                                    expr: expr.clone(),
                                    display_name,
                                });
                            }
                        }
                    } else {
                        return Err(crate::core::Error::invalid_argument(format!(
                            "GROUP BY position {} is not in the select list",
                            lit.value
                        )));
                    }
                }
                Expression::FunctionCall(_) => {
                    // For function expressions, find a matching alias in SELECT
                    let display_name = self.find_expression_alias(stmt, expr);
                    group_items.push(GroupByItem::Expression {
                        expr: expr.clone(),
                        display_name,
                    });
                }
                _ => {
                    // Try to handle other expressions generically
                    let display_name = self.find_expression_alias(stmt, expr);
                    group_items.push(GroupByItem::Expression {
                        expr: expr.clone(),
                        display_name,
                    });
                }
            }
        }

        Ok(group_items)
    }

    /// The keys of a GROUP BY without a modifier whose items each name one
    /// column without a qualifier, a DATE_TRUNC or TIME_TRUNC of one by a
    /// literal, or another expression reading one, bound by
    /// `parse_group_by` as the shared projection binds them; None for any
    /// other item
    pub(crate) fn group_columns(&self, stmt: &SelectStatement) -> Result<Option<Vec<GroupName>>> {
        let items = self.parse_group_by(stmt, &[])?;
        let plain = |column: String| GroupName {
            column,
            bucket: None,
        };
        Ok(stmt
            .group_by
            .columns
            .iter()
            .zip(&items)
            .map(|(written, item)| match (written, item) {
                (Expression::Identifier(_), GroupByItem::Column(name)) => {
                    Some(plain(name.to_lowercase()))
                }
                (
                    Expression::Identifier(_),
                    GroupByItem::Expression {
                        expr: Expression::Identifier(id),
                        ..
                    },
                ) => Some(plain(id.value_lower.to_string())),
                (_, GroupByItem::Expression { expr, display_name }) => {
                    let (key, column) = match bucket_of(expr) {
                        Some((bucket, column)) => (KeyOf::Bucket(bucket, expr.clone()), column),
                        None => (KeyOf::Computed(expr.clone()), sole_column(expr)?),
                    };
                    Some(GroupName {
                        column,
                        bucket: Some((key, display_name.clone(), ExprKey::of(expr))),
                    })
                }
                _ => None,
            })
            .collect())
    }

    /// Find the alias for an expression in the SELECT list
    fn find_expression_alias(&self, stmt: &SelectStatement, target_expr: &Expression) -> String {
        let target = ExprKey::of(target_expr);
        for col_expr in &stmt.columns {
            if let Expression::Aliased(aliased) = col_expr
                && ExprKey::of(&aliased.expression) == target
            {
                return aliased.alias.value.to_string();
            }
        }
        // No alias found, generate a name from the expression
        self.expression_to_string(target_expr)
    }

    /// Convert an expression to a display string: the one stringifier, so
    /// two aggregates over different expressions never share a name
    fn expression_to_string(&self, expr: &Expression) -> String {
        super::utils::expression_to_string(expr)
    }

    /// Execute global aggregation (no GROUP BY): the one group of the
    /// grouped path, there with no rows
    fn execute_global_aggregation(
        &self,
        aggregations: &[SqlAggregateFunction],
        input: FeedInput<'_, impl RowSource>,
        (columns, held): (&[String], HeldNames<'_>),
        ctx: &ExecutionContext,
        run: (Option<&dyn SubqueryExecutor>, Option<&HeldFeed>),
    ) -> Result<(Vec<String>, RowVec)> {
        let rows = self.global_row(aggregations, (columns, held.map), ctx, run, input)?;
        // The names held for the calls alone are the output's
        let result_columns = match held.calls.and_then(|calls| calls.alone.as_ref()) {
            Some(_) => Vec::new(),
            None => aggregations.iter().map(|a| a.get_column_name()).collect(),
        };
        Ok((result_columns, rows))
    }

    /// Execute grouped aggregation (with GROUP BY). With `limit`, no group
    /// past the first `limit` is made, and their rows are not aggregated
    #[allow(clippy::too_many_arguments)]
    fn execute_grouped_aggregation(
        &self,
        aggregations: &[SqlAggregateFunction],
        group_by_items: &[GroupByItem],
        stmt: &SelectStatement,
        input: FeedInput<'_, impl RowSource>,
        columns: &[String],
        col_index_map: &StringMap<usize>,
        ctx: &ExecutionContext,
        limit: Option<usize>,
        (blocks, held): (Option<&dyn SubqueryExecutor>, Option<&HeldFeed>),
    ) -> Result<(Vec<String>, RowVec)> {
        let mut groups =
            GroupedAggregates::new(self.call_templates(aggregations)?, group_by_items.len());
        if let Some(limit) = limit {
            groups = groups.with_group_cap(limit);
        }
        RowFeed::new(
            aggregations,
            group_by_items,
            Some(stmt),
            columns,
            col_index_map,
            ctx,
            (blocks, held),
        )?
        .run_input(&mut groups, input, ctx, blocks)?;

        let mut result_columns: Vec<String> =
            self.resolve_group_by_column_names_new(group_by_items, columns, col_index_map);
        result_columns.extend(aggregations.iter().map(|a| a.get_column_name()));
        Ok((result_columns, groups.into_rows()?))
    }

    /// Execute ROLLUP/CUBE aggregation
    ///
    /// ROLLUP(a, b, c) generates grouping sets:
    ///   (a, b, c) - most detailed
    ///   (a, b)    - subtotal for a, b
    ///   (a)       - subtotal for a
    ///   ()        - grand total
    ///
    /// CUBE(a, b) generates all combinations:
    ///   (a, b), (a), (b), ()
    #[allow(clippy::too_many_arguments)]
    fn execute_rollup_aggregation(
        &self,
        aggregations: &[SqlAggregateFunction],
        group_by_items: &[GroupByItem],
        input: FeedInput<'_, impl RowSource>,
        columns: &[String],
        col_index_map: &StringMap<usize>,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        (blocks, held): (Option<&dyn SubqueryExecutor>, Option<&HeldFeed>),
    ) -> Result<(Vec<String>, RowVec)> {
        // Generate grouping sets based on modifier type
        let grouping_sets = match &stmt.group_by.modifier {
            GroupByModifier::Rollup => Self::generate_rollup_sets(group_by_items.len()),
            GroupByModifier::Cube => Self::generate_cube_sets(group_by_items.len()),
            GroupByModifier::GroupingSets(sets) => {
                Self::generate_explicit_grouping_sets(sets, group_by_items)
            }
            GroupByModifier::None => {
                // Shouldn't happen, but handle it
                vec![GroupingSet {
                    active_columns: vec![true; group_by_items.len()],
                }]
            }
        };

        let feed = RowFeed::new(
            aggregations,
            group_by_items,
            Some(stmt),
            columns,
            col_index_map,
            ctx,
            (blocks, held),
        )?;
        let picks: Vec<Vec<usize>> = grouping_sets
            .iter()
            .map(|set| {
                set.active_columns
                    .iter()
                    .enumerate()
                    .filter(|&(_, &active)| active)
                    .map(|(i, _)| i)
                    .collect()
            })
            .collect();
        let mut sets = picks
            .iter()
            .map(|picks| {
                let calls = self.call_templates(aggregations)?;
                Ok(match picks.len() {
                    0 => GroupedAggregates::global(calls),
                    width => GroupedAggregates::new(calls, width),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        feed.run_sets(&mut sets, &picks, input, ctx, blocks)?;

        // Each group's items where its set groups by them and NULL where the
        // set rolls them up, then its aggregates, then the GROUPING flags
        let mut all_result_rows: RowVec = RowVec::new();
        let mut row_id = 0i64;
        for (grouping_set, groups) in grouping_sets.iter().zip(sets) {
            for (_, row) in groups.into_rows()? {
                let mut slots = row.into_values().into_iter();
                let mut row_values: CompactVec<Value> = CompactVec::with_capacity(
                    group_by_items.len() + aggregations.len() + group_by_items.len(),
                );
                for &is_active in &grouping_set.active_columns {
                    row_values.push(match is_active {
                        true => slots.next().unwrap_or_else(Value::null_unknown),
                        false => Value::null_unknown(),
                    });
                }
                row_values.extend(slots);
                for &is_active in &grouping_set.active_columns {
                    row_values.push(Value::Integer(if is_active { 0 } else { 1 }));
                }
                all_result_rows.push((row_id, Row::from_compact_vec(row_values)));
                row_id += 1;
            }
        }

        // Build result columns
        let mut result_columns: Vec<String> =
            self.resolve_group_by_column_names_new(group_by_items, columns, col_index_map);
        result_columns.extend(aggregations.iter().map(|a| a.get_column_name()));

        // Add hidden grouping flag columns for GROUPING() function support
        // These will be used by the projection phase and stripped from final output
        for i in 0..group_by_items.len() {
            result_columns.push(format!("__grouping_{}__", i));
        }

        Ok((result_columns, all_result_rows))
    }

    /// Generate grouping sets for ROLLUP
    /// ROLLUP(a, b, c) generates: (a,b,c), (a,b), (a), ()
    fn generate_rollup_sets(num_columns: usize) -> Vec<GroupingSet> {
        let mut sets = Vec::with_capacity(num_columns + 1);

        // From most specific to least specific (grand total)
        for active_count in (0..=num_columns).rev() {
            let mut active_columns = vec![false; num_columns];
            for item in active_columns.iter_mut().take(active_count) {
                *item = true;
            }
            sets.push(GroupingSet { active_columns });
        }

        sets
    }

    /// Generate grouping sets for CUBE
    /// CUBE(a, b) generates: (a,b), (a), (b), ()
    fn generate_cube_sets(num_columns: usize) -> Vec<GroupingSet> {
        let mut sets = Vec::with_capacity(1 << num_columns);

        // Generate all 2^n combinations
        for mask in (0..(1 << num_columns)).rev() {
            let mut active_columns = vec![false; num_columns];
            for (i, item) in active_columns.iter_mut().enumerate() {
                if mask & (1 << (num_columns - 1 - i)) != 0 {
                    *item = true;
                }
            }
            sets.push(GroupingSet { active_columns });
        }

        sets
    }

    /// Generate grouping sets from explicit GROUPING SETS clause
    /// GROUPING SETS ((a, b), (a), ()) generates exactly those three sets
    fn generate_explicit_grouping_sets(
        sets: &[Vec<Expression>],
        group_by_items: &[GroupByItem],
    ) -> Vec<GroupingSet> {
        let num_columns = group_by_items.len();
        let mut result = Vec::with_capacity(sets.len());

        let item_to_index: KeyMap<ExprKey, usize> = group_by_items
            .iter()
            .enumerate()
            .map(|(i, item)| (group_by_item_key(item), i))
            .collect();

        for set in sets {
            let mut active_columns = vec![false; num_columns];

            for expr in set {
                if let Some(&idx) = item_to_index.get(&ExprKey::of(expr)) {
                    active_columns[idx] = true;
                }
            }

            result.push(GroupingSet { active_columns });
        }

        result
    }

    /// Resolve GROUP BY column names for result (new version supporting GroupByItem)
    pub(crate) fn resolve_group_by_column_names_new(
        &self,
        group_by_items: &[GroupByItem],
        columns: &[String],
        col_index_map: &StringMap<usize>,
    ) -> Vec<String> {
        let mut names = Vec::new();
        for item in group_by_items {
            match item {
                GroupByItem::Column(col_name) => {
                    // Use lookup_column_index to handle qualified names (e.g., "t.dept" -> "dept")
                    if let Some(idx) =
                        Self::lookup_column_index(&col_name.to_lowercase(), col_index_map)
                    {
                        if idx < columns.len() {
                            names.push(columns[idx].clone());
                        } else {
                            names.push(col_name.clone());
                        }
                    } else {
                        names.push(col_name.clone());
                    }
                }
                GroupByItem::Expression { display_name, .. } => {
                    // Use the display name (alias or generated name)
                    names.push(display_name.clone());
                }
            }
        }
        names
    }

    /// Look up column index, handling both qualified (e.g., "o.amount") and unqualified names,
    /// a qualified one by [`qualified_index`]
    pub(crate) fn lookup_column_index(
        column_lower: &str,
        col_index_map: &StringMap<usize>,
    ) -> Option<usize> {
        match split_qualified(column_lower) {
            Some(_) => qualified_key_index(col_index_map, column_lower),
            None => col_index_map.get(column_lower).copied(),
        }
    }

    /// Apply HAVING clause to aggregated results
    #[allow(clippy::too_many_arguments)]
    fn apply_having(
        &self,
        result: Box<dyn QueryResult>,
        (stmt, having): (&SelectStatement, &Expression),
        columns: &[String],
        slots: &KeyMap<ExprKey, usize>,
        ctx: &ExecutionContext,
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<Box<dyn QueryResult>> {
        // Materialize the result
        let mut rows = RowVec::new();
        let mut result = result;
        let mut row_id = 0i64;
        while result.next() {
            rows.push((row_id, result.take_row()));
            row_id += 1;
        }

        let having_filter = compile_over_groups(
            having,
            (stmt, columns),
            crate::functions::registry::global_registry(),
            slots,
            blocks.is_some(),
            Some(slot_params(ctx, blocks)),
        )?;
        let mut filtered_rows = RowVec::new();
        let mut new_id = 0i64;
        let mut vm = ExprVM::new();
        for (_, row) in rows {
            ctx.charge(DeadlineSite::Aggregate, 1)?;
            if vm.execute_bool_checked(&having_filter, &run_context(&row, ctx, blocks))? {
                filtered_rows.push((new_id, row));
                new_id += 1;
            }
        }

        Ok(Box::new(ExecutorResult::new(
            columns.to_vec(),
            filtered_rows,
        )))
    }

    /// The one group of `aggregations` over the rows of `input`, whose
    /// columns are `columns`, found by name through `held_map` when the
    /// statement holds one; the statement's `blocks` answer what the calls
    /// ask of each row
    pub(super) fn global_row(
        &self,
        aggregations: &[SqlAggregateFunction],
        (columns, held_map): (&[String], Option<&StringMap<usize>>),
        ctx: &ExecutionContext,
        (blocks, held): (Option<&dyn SubqueryExecutor>, Option<&HeldFeed>),
        input: FeedInput<'_, impl RowSource>,
    ) -> Result<RowVec> {
        let built;
        let col_index_map = match held_map {
            Some(map) => map,
            None => {
                built = build_column_index_map(columns);
                &built
            }
        };
        let mut groups = GroupedAggregates::global(self.call_templates(aggregations)?);
        let feed = RowFeed::new(
            aggregations,
            &[],
            None,
            columns,
            col_index_map,
            ctx,
            (blocks, held),
        )?;
        feed.run_input(&mut groups, input, ctx, blocks)?;
        groups.into_rows()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::mvcc::engine::MVCCEngine;
    use std::sync::Arc;

    fn create_test_executor() -> Executor {
        let engine = MVCCEngine::in_memory();
        engine.open_engine().unwrap();
        Executor::new(Arc::new(engine))
    }

    fn setup_test_data(executor: &Executor) {
        executor
            .execute("CREATE TABLE sales (id INTEGER PRIMARY KEY, category TEXT, amount INTEGER)")
            .unwrap();
        executor
            .execute("INSERT INTO sales VALUES (1, 'electronics', 100)")
            .unwrap();
        executor
            .execute("INSERT INTO sales VALUES (2, 'electronics', 200)")
            .unwrap();
        executor
            .execute("INSERT INTO sales VALUES (3, 'clothing', 50)")
            .unwrap();
        executor
            .execute("INSERT INTO sales VALUES (4, 'clothing', 75)")
            .unwrap();
    }

    #[test]
    fn a_group_value_a_hidden_item_carries_is_not_carried_again_for_the_sort() {
        let executor = create_test_executor();
        let carried = |sql: &str| {
            let mut statements = crate::parser::parse_sql(sql).unwrap();
            let Statement::Select(stmt) = statements.remove(0) else {
                panic!("{sql} is no SELECT");
            };
            let classification = crate::executor::query_classification::get_classification(&stmt);
            let keyed = Executor::with_distinct_on_items(&stmt, &classification);
            let stmt = keyed.as_ref().unwrap_or(&stmt);
            let columns = ["id", "a"].map(String::from);
            let items = executor.parse_group_by(stmt, &columns).unwrap();
            let (aggregations, _) = executor.parse_aggregations(stmt, None).unwrap();
            let slots = aggregate_slot_keys(&items, &aggregations, &[]);
            let hidden = (stmt.columns.iter())
                .filter(|item| {
                    matches!(item, Expression::Aliased(aliased)
                        if ExprKey::from_hidden_column_name(&aliased.alias.value).is_some())
                })
                .count();
            (hidden, sort_key_call_slots(stmt, &slots).len())
        };
        for (sql, want) in [
            // The key's a % 4 rides as a hidden item, once
            (
                "SELECT DISTINCT ON (r + a % 4) COUNT(*) % 5 AS r FROM t GROUP BY a % 4",
                (1, 0),
            ),
            (
                "SELECT DISTINCT ON (r + SUM(a)) COUNT(*) % 5 AS r FROM t GROUP BY a % 4",
                (1, 0),
            ),
            // No item carries what only the ORDER BY key reads
            (
                "SELECT COUNT(*) % 5 AS r FROM t GROUP BY a % 4 ORDER BY r + a % 4",
                (0, 1),
            ),
        ] {
            assert_eq!(carried(sql), want, "{sql}");
        }
    }

    /// How often the rows the sort reads hold the value of each group item
    /// and aggregate of `sql`, by its name
    fn held_for_the_sort(executor: &Executor, sql: &str) -> Vec<(String, usize)> {
        let mut statements = crate::parser::parse_sql(sql).unwrap();
        let Statement::Select(stmt) = statements.remove(0) else {
            panic!("{sql} is no SELECT");
        };
        let classification = crate::executor::query_classification::get_classification(&stmt);
        let keyed = Executor::with_distinct_on_items(&stmt, &classification);
        let mut stmt = keyed.unwrap_or(stmt);
        // A key's subquery that rides as an item gives its value there
        for item in &mut stmt.columns {
            if let Expression::Aliased(aliased) = item
                && Executor::has_subqueries(&aliased.expression)
            {
                *aliased.expression = Expression::NullLiteral(NullLiteral {
                    token: aliased.token.clone(),
                });
            }
        }
        let stmt = &stmt;
        let from = ["id", "a"].map(String::from);
        let items = executor.parse_group_by(stmt, &from).unwrap();
        let (aggregations, _) = executor.parse_aggregations(stmt, None).unwrap();
        let names = items.iter().map(|item| match item {
            GroupByItem::Column(name) => name.clone(),
            GroupByItem::Expression { display_name, .. } => display_name.to_string(),
        });
        let columns: Vec<String> = names
            .chain(aggregations.iter().map(|agg| agg.get_column_name()))
            .collect();
        // Values no item computes from another
        let values: Vec<Value> = (0..columns.len() as i64)
            .map(|at| Value::Integer(1001 + at))
            .collect();
        let row = Row::from_values(values.clone());
        let ctx = ExecutionContext::new();
        let mut result = if classification.has_window_functions {
            let mut slots = aggregate_slot_keys(&items, &aggregations, &stmt.columns);
            let item_names = &columns[..items.len()];
            Executor::bind_group_columns(stmt, &from, &items, item_names, &mut slots);
            let groups = [(0, row)];
            executor
                .execute_select_with_window_functions_over_groups(
                    stmt,
                    &ctx,
                    (&groups, &columns),
                    &slots,
                    (None, None),
                )
                .unwrap()
                .0
        } else {
            let slots = AggregateSlots {
                stmt,
                written_stmt: stmt,
                aggregations: &aggregations,
                group_by_count: items.len(),
                source_columns: &from,
                blocks: None,
                alone: None,
                held: None,
            };
            let mut groups = RowVec::new();
            groups.push((0, row));
            executor
                .finish_aggregation(AggregatePath::General, slots, &ctx, columns.clone(), groups)
                .unwrap()
        };
        assert!(result.next(), "{sql}");
        let held = result.row();
        let copies = values
            .iter()
            .map(|value| held.iter().filter(|v| *v == value).count());
        columns.into_iter().zip(copies).collect()
    }

    #[test]
    fn a_sort_that_reads_every_slot_holds_each_value_once() {
        let executor = create_test_executor();
        let mut wrong = Vec::new();
        for value in ["a", "a % 4", "COUNT(*)", "SUM(id)"] {
            for grouped in [" GROUP BY a, a % 4", " GROUP BY a % 4, a", ""] {
                if grouped.is_empty() && value.starts_with('a') {
                    continue;
                }
                // What has the sort read every slot, and whether windows run
                for (every, window) in [
                    ("(SELECT 1)", ""),
                    ("(SELECT 1)", ", ROW_NUMBER() OVER () AS n"),
                    ("ROW_NUMBER() OVER ()", ", ROW_NUMBER() OVER () AS n"),
                ] {
                    let rest = format!("{window} FROM t{grouped} ORDER BY {every}");
                    for sql in [
                        // A hidden item holds the value, a listed one or none
                        format!("SELECT DISTINCT ON (r + {value}) COUNT(*) % 5 AS r{rest}"),
                        format!(
                            "SELECT DISTINCT ON (r + {value}, {every}) COUNT(*) % 5 AS r{window} \
                             FROM t{grouped}"
                        ),
                        format!("SELECT {value} AS x{rest}"),
                        format!("SELECT {value}{rest}"),
                        format!("SELECT COUNT(*) % 5 AS r{rest}, r + {value}"),
                        format!("SELECT COUNT(*) % 5 AS r{rest}, {value}"),
                    ] {
                        for (name, copies) in held_for_the_sort(&executor, &sql) {
                            if copies != 1 {
                                wrong.push(format!("{copies} of {name}: {sql}"));
                            }
                        }
                    }
                }
            }
        }
        assert!(wrong.is_empty(), "{}:\n{}", wrong.len(), wrong.join("\n"));
    }

    #[test]
    fn test_count_star() {
        let executor = create_test_executor();
        setup_test_data(&executor);

        let mut result = executor.execute("SELECT COUNT(*) FROM sales").unwrap();
        assert!(result.next());
        let row = result.row();
        assert_eq!(row.get(0), Some(&Value::Integer(4)));
    }

    #[test]
    fn test_sum_column() {
        let executor = create_test_executor();
        setup_test_data(&executor);

        let mut result = executor.execute("SELECT SUM(amount) FROM sales").unwrap();
        assert!(result.next());
        let row = result.row();
        // SUM(100 + 200 + 50 + 75) = 425
        let value = row.get(0).unwrap();
        match value {
            Value::Integer(n) => assert_eq!(*n, 425),
            Value::Float(f) => assert!((f - 425.0).abs() < 0.01),
            _ => panic!("Expected numeric value, got {:?}", value),
        }
    }

    #[test]
    fn test_avg_column() {
        let executor = create_test_executor();
        setup_test_data(&executor);

        let mut result = executor.execute("SELECT AVG(amount) FROM sales").unwrap();
        assert!(result.next());
        let row = result.row();
        // AVG = 425 / 4 = 106.25
        let value = row.get(0).unwrap();
        match value {
            Value::Float(f) => assert!((f - 106.25).abs() < 0.01),
            Value::Integer(n) => assert_eq!(*n, 106), // Might truncate
            _ => panic!("Expected numeric value, got {:?}", value),
        }
    }

    #[test]
    fn test_min_max() {
        let executor = create_test_executor();
        setup_test_data(&executor);

        let mut result = executor
            .execute("SELECT MIN(amount), MAX(amount) FROM sales")
            .unwrap();
        assert!(result.next());
        let row = result.row();
        assert_eq!(row.get(0), Some(&Value::Integer(50)));
        assert_eq!(row.get(1), Some(&Value::Integer(200)));
    }

    #[test]
    fn test_group_by_simple() {
        let executor = create_test_executor();
        setup_test_data(&executor);

        let mut result = executor
            .execute("SELECT category, SUM(amount) FROM sales GROUP BY category")
            .unwrap();

        let mut found = ahash::AHashMap::new();
        while result.next() {
            let row = result.row();
            if let Some(Value::Text(cat)) = row.get(0) {
                let sum = row.get(1).cloned().unwrap();
                found.insert(cat.clone(), sum);
            }
        }

        // electronics: 100 + 200 = 300
        // clothing: 50 + 75 = 125
        assert_eq!(found.len(), 2);
    }

    #[test]
    fn test_aggregate_with_alias() {
        let executor = create_test_executor();
        setup_test_data(&executor);

        let mut result = executor
            .execute("SELECT COUNT(*) AS cnt FROM sales")
            .unwrap();
        let columns = result.columns();
        assert!(columns.contains(&"cnt".to_string()));

        assert!(result.next());
        assert_eq!(result.row().get(0), Some(&Value::Integer(4)));
    }

    #[test]
    fn test_multiple_aggregates() {
        let executor = create_test_executor();
        setup_test_data(&executor);

        let mut result = executor
            .execute(
                "SELECT COUNT(*), SUM(amount), AVG(amount), MIN(amount), MAX(amount) FROM sales",
            )
            .unwrap();

        assert!(result.next());
        let row = result.row();
        assert_eq!(row.get(0), Some(&Value::Integer(4))); // COUNT
    }

    #[test]
    fn test_is_aggregate_function() {
        assert!(is_aggregate_function("COUNT"));
        assert!(is_aggregate_function("count"));
        assert!(is_aggregate_function("SUM"));
        assert!(is_aggregate_function("AVG"));
        assert!(is_aggregate_function("MIN"));
        assert!(is_aggregate_function("MAX"));
        assert!(!is_aggregate_function("UPPER"));
        assert!(!is_aggregate_function("CONCAT"));
    }

    #[test]
    fn test_min_max_with_index_optimization() {
        // Test that MIN/MAX queries can use index optimization
        let executor = create_test_executor();

        // Create table with an index
        executor
            .execute("CREATE TABLE indexed_values (id INTEGER PRIMARY KEY, value INTEGER)")
            .unwrap();

        // Create index on the value column
        executor
            .execute("CREATE INDEX idx_value ON indexed_values (value)")
            .unwrap();

        // Insert some data
        executor
            .execute("INSERT INTO indexed_values VALUES (1, 100)")
            .unwrap();
        executor
            .execute("INSERT INTO indexed_values VALUES (2, 50)")
            .unwrap();
        executor
            .execute("INSERT INTO indexed_values VALUES (3, 200)")
            .unwrap();
        executor
            .execute("INSERT INTO indexed_values VALUES (4, 75)")
            .unwrap();
        executor
            .execute("INSERT INTO indexed_values VALUES (5, 150)")
            .unwrap();

        // Test MIN with index
        let mut result = executor
            .execute("SELECT MIN(value) FROM indexed_values")
            .unwrap();
        assert!(result.next());
        assert_eq!(result.row().get(0), Some(&Value::Integer(50)));

        // Test MAX with index
        let mut result = executor
            .execute("SELECT MAX(value) FROM indexed_values")
            .unwrap();
        assert!(result.next());
        assert_eq!(result.row().get(0), Some(&Value::Integer(200)));

        // Test MIN with alias
        let mut result = executor
            .execute("SELECT MIN(value) AS min_val FROM indexed_values")
            .unwrap();
        let columns = result.columns();
        assert!(columns.contains(&"min_val".to_string()));
        assert!(result.next());
        assert_eq!(result.row().get(0), Some(&Value::Integer(50)));

        // Test MAX with alias
        let mut result = executor
            .execute("SELECT MAX(value) AS max_val FROM indexed_values")
            .unwrap();
        let columns = result.columns();
        assert!(columns.contains(&"max_val".to_string()));
        assert!(result.next());
        assert_eq!(result.row().get(0), Some(&Value::Integer(200)));
    }
}
