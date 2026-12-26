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

use crate::common::deadline::DeadlineSite;
use crate::common::{CompactArc, CompactVec, KeyMap};
use crate::core::{Result, Row, RowVec, Value};
use crate::executor::context::ExecutionContext;
use crate::executor::expr_key::ExprKey;
use crate::executor::expression::{run_params, SubqueryExecutor};
use crate::executor::prepared_select::PreparedCalls;
use crate::executor::query::uncopied_sort_inputs;
use crate::executor::result::ExecutorResult;
use crate::executor::utils::{
    build_column_index_map, eq_folded, eq_names, item_name, item_spelled_name, qualified,
    qualified_index, split_qualified,
};
use crate::parser::ast::*;
use crate::storage::traits::QueryResult;

use super::calls::SqlAggregateFunction;
use super::grouping::{
    aggregate_slot_keys, column_parts, group_item_read, same_column, ungrouped_column,
    ungrouped_read, GroupByItem,
};
use super::{
    expression_contains_aggregate, grouping_flag_calls, is_aggregate_function, AggregatePath,
    Executor,
};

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
pub(super) fn compile_over_source(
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
pub(super) fn statement_grouping_calls(stmt: &SelectStatement) -> Vec<&FunctionCall> {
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

impl Executor {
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
    pub(super) fn bind_group_columns(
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

    /// Bind each GROUPING() call `stmt` writes to the flag of the item it
    /// names, held after the `items` and `aggregations` slots when `held`:
    /// ROLLUP, CUBE and grouping sets hold one per item, a plain GROUP BY none
    pub(super) fn bind_grouping_flags(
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
}
