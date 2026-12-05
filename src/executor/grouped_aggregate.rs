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

//! A statement that groups one table by its columns: the one rule that
//! says where its groups come from, and the run of that source

use crate::common::deadline::{Deadline, DeadlineSite};
use crate::common::names::eq_names;
use crate::common::SmartString;
use crate::core::{DataType, Error, Result, Row, RowVec, Schema, Value};
use crate::functions::global_registry;
use crate::parser::ast::{Expression, GroupByModifier, SelectStatement};
use crate::storage::expression::Expression as StorageExpr;
use crate::storage::index::id_list::GroupIds;
use crate::storage::mvcc::version_store::GroupBy;
use crate::storage::traits::{QueryResult, Table};

use std::sync::Arc;

use crate::common::CompactArc;
use crate::functions::Volatility;

use super::aggregation::{
    AggregatePath, AggregateSlots, GroupName, KeyOf, Modifiers, SqlAggregateFunction,
};
use super::context::ExecutionContext;
use super::expr_key::ExprKey;
use super::expression::{ArgumentProgram, ExprVM, SubqueryExecutor};
use super::planned_aggregate::{AggregatePlan, AggregateRead};
use super::prepared_select::PreparedCalls;
use super::query_classification::QueryClassification;
use super::row_count::rows_needed;
use super::volatility::statement_draws_per_call;
use super::Executor;

/// Where a statement that groups one table by its columns reads its
/// groups from
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupedSource {
    /// Every group computed by the table over its rows; a run the table
    /// declines walks the column's index when it may
    Storage,
    /// The groups in the order of the column's index, each read by its row
    /// ids, stopping once the LIMIT's groups passed HAVING; a table whose
    /// index keeps no order, or cannot answer for the run, declines it
    SortedStream,
    /// The rows read and grouped by their key
    Hash,
}

/// The names `expr` reads outside aggregate calls and outside the bucket
/// keys `bucket` knows, into `names`
fn names_outside<'e>(
    expr: &'e Expression,
    bucket: &impl Fn(&Expression) -> bool,
    names: &mut Vec<&'e str>,
) {
    match expr {
        expr if bucket(expr) => {}
        Expression::FunctionCall(call) if super::utils::is_aggregate_function(&call.function) => {}
        Expression::Identifier(id) => names.push(&id.value),
        expr => {
            let _ = expr.try_for_each_child(&mut |child| {
                names_outside(child, bucket, names);
                Ok::<(), ()>(())
            });
        }
    }
}

/// The program of a GROUP BY key `expr` reading only the column at `at` of
/// `schema`, as the statement's own path compiles it: for a TEXT, INTEGER
/// or TIMESTAMP column, an expression that answers the same for the same
/// value, reading no parameter, subquery or transaction; None for any other
fn key_program(expr: &Expression, at: usize, schema: &Schema) -> Option<Arc<ArgumentProgram>> {
    use super::expression::{CompileContext, ExprCompiler, Op, Program};
    let registry = crate::functions::registry::global_registry();
    let column = &schema.columns[at];
    let typed = matches!(
        column.data_type,
        DataType::Text | DataType::Integer | DataType::Timestamp
    );
    // The columns an aggregate's argument may read, by the same rule: no
    // function an application registered, which may call back into the
    // database while the table holds its rows
    let read = super::planned_aggregate::named_columns(expr, &schema.column_names_arc());
    if !typed
        || read.as_deref() != Some(&[at])
        || super::volatility::expression_volatility(expr, registry) != Volatility::Fixed
    {
        return None;
    }
    let names = [column.name.clone()];
    let program = ExprCompiler::new(&CompileContext::new(&names, registry))
        .compile(expr)
        .ok()?;
    // A parameter is bound by each run, as an aggregate's argument is
    let row_only = !program.has_subqueries()
        && !program
            .ops()
            .iter()
            .any(|op| matches!(op, Op::LoadTransactionId));
    let program = Program::bound(CompactArc::new(program), &[]);
    let call = (String::new(), super::utils::expression_to_string(expr));
    row_only.then(|| Arc::new(ArgumentProgram::new(program, vec![at], None, call)))
}

impl Executor {
    /// Where `stmt`'s groups come from, a statement grouping one table by
    /// its columns: the rule every run decides it by. `plain` when its
    /// SELECT list reads the group columns and `aggregations` only,
    /// `grouped_names` when every name outside a call is a group column,
    /// `one_column` when it groups by one, whose index the walk may read
    pub(crate) fn grouped_source(
        stmt: &SelectStatement,
        classification: &QueryClassification,
        aggregations: &[SqlAggregateFunction],
        (plain, grouped_names, one_column): (bool, bool, bool),
    ) -> GroupedSource {
        // With no call, the groups are the column's distinct values
        if plain && aggregations.is_empty() {
            return GroupedSource::Storage;
        }
        if !plain
            || aggregations.is_empty()
            || Self::aggregates_hold_subquery(stmt)
            || !aggregations.iter().all(|agg| {
                agg.answered_with(Modifiers::NONE)
                    || agg.order_column().is_some()
                    // A LIMIT's groups leave the other rows' expressions,
                    // and their errors, unrun
                    || (super::planned_aggregate::expression_call(agg)
                        && !Self::limit_caps_groups(stmt))
            })
        {
            return GroupedSource::Hash;
        }
        // The table computes counts, sums, averages and bounds of columns or
        // expressions over them, and the first and last of a column by
        // another; a HAVING the index walk does not judge, naming no column
        // but the group's, judges the groups the table gives
        let sorts =
            one_column && Self::sorts_groups(stmt, classification, aggregations, grouped_names);
        let stored = (stmt.having.is_none() || (grouped_names && !sorts))
            && aggregations.iter().all(|agg| {
                matches!(agg.name.as_str(), "COUNT" | "SUM" | "AVG" | "MIN" | "MAX")
                    || agg.order_column().is_some()
            });
        match (stored, sorts) {
            (true, _) => GroupedSource::Storage,
            (false, true) => GroupedSource::SortedStream,
            (false, false) => GroupedSource::Hash,
        }
    }

    /// Whether the groups may be read in the order of the column's index:
    /// with no ORDER BY to sort them again, a HAVING without subqueries that
    /// names no column but the group's, and COUNT(*), or under a LIMIT the
    /// stop pays for reading each group's rows, SUM, AVG, MIN and MAX of a
    /// column
    fn sorts_groups(
        stmt: &SelectStatement,
        classification: &QueryClassification,
        aggregations: &[SqlAggregateFunction],
        grouped_names: bool,
    ) -> bool {
        let counts = aggregations
            .iter()
            .all(|agg| agg.name == "COUNT" && agg.column == "*");
        grouped_names
            && !classification.has_order_by
            && stmt
                .having
                .as_deref()
                .is_none_or(|h| !Self::has_subqueries(h))
            && aggregations.iter().all(|agg| match agg.name.as_str() {
                "COUNT" => agg.column == "*",
                "SUM" | "AVG" | "MIN" | "MAX" => agg.column != "*",
                _ => false,
            })
            && (counts || stmt.limit.is_some())
    }

    /// The plan of `stmt` when it groups one table of `schema` by its
    /// columns, under a WHERE the table runs whole, and the rule picks a
    /// source other than the hash grouping, which the scan does
    pub(super) fn grouped_read_plan(
        &self,
        stmt: &SelectStatement,
        classification: &QueryClassification,
        (ctx, runs): (&ExecutionContext, bool),
        schema: &Schema,
    ) -> Result<Option<AggregatePlan>> {
        if classification.where_has_subqueries
            || stmt.group_by.columns.is_empty()
            || !matches!(stmt.group_by.modifier, GroupByModifier::None)
        {
            return Ok(None);
        }
        let filtered = stmt.where_clause.is_some();
        if filtered && Self::pushed_where(stmt, schema, ctx, None).is_none() {
            return Ok(None);
        }
        let Some(names) = self.group_columns(stmt)? else {
            return Ok(None);
        };
        // A plain key is named by its column, a bucket or a computed key by
        // its slot
        let mut groups = Vec::with_capacity(names.len());
        let mut buckets = Vec::new();
        // Each TIMESTAMP bucket's place and its call compiled
        let mut timed = Vec::new();
        for GroupName { column, bucket } in names {
            let Some(at) = schema
                .columns
                .iter()
                .position(|c| eq_names(&c.name, &column))
            else {
                return Ok(None);
            };
            let Some((form, slot, key)) = bucket else {
                groups.push((column, GroupBy::column(at)));
                continue;
            };
            // A bucket of a column that holds no TIMESTAMP is computed as
            // the same call with its unit a parameter is
            let read = match form {
                KeyOf::Bucket(bucket, expr)
                    if schema.columns[at].data_type == DataType::Timestamp =>
                {
                    timed.push((groups.len(), key_program(&expr, at, schema)));
                    GroupBy {
                        bucket: Some(bucket),
                        ..GroupBy::column(at)
                    }
                }
                KeyOf::Bucket(_, expr) | KeyOf::Computed(expr) => {
                    match key_program(&expr, at, schema) {
                        Some(program) => GroupBy {
                            program: Some(program),
                            ..GroupBy::column(at)
                        },
                        None => return Ok(None),
                    }
                }
            };
            buckets.push(key);
            groups.push((slot, read));
        }
        // The hash grouping makes no group past the LIMIT; the table makes
        // every pair of several columns, and every value of a computed key,
        // whose calls a group past the LIMIT could fail
        let computed = groups.iter().any(|(_, key)| key.program.is_some());
        let capped = Self::limit_caps_groups(stmt);
        if (groups.len() > 1 || computed) && capped {
            return Ok(None);
        }
        // Equal FLOATs may differ, 0.0 and -0.0, and a group shows the one
        // the statement reads first, an order a computed key's own read
        // keeps only by the hash grouping
        let float = |at: usize| schema.columns[at].data_type == DataType::Float;
        let float_key = (groups.iter()).any(|(_, key)| key.is_plain() && float(key.column));
        if computed && float_key {
            return Ok(None);
        }
        let (aggregations, non_aggregated) = match runs {
            true => self.parse_aggregations(stmt, Some(ctx))?,
            false => self.parse_aggregation_shape(stmt)?,
        };
        // Under a computed key MIN and MAX read a column that holds no
        // FLOAT: equal values that differ, 2 and 2.0 or 0.0 and -0.0, keep
        // the one the statement reads first, an order the key keeps only by
        // the hash grouping. The call's column is found as the run finds
        // it, whatever qualifier names it
        let may_float = |agg: &SqlAggregateFunction| {
            let name = super::utils::bare_name(&agg.column_lower);
            let column = schema.columns.iter().position(|c| eq_names(&c.name, name));
            agg.expression.is_some() || column.is_none_or(float)
        };
        let ordered = |agg: &SqlAggregateFunction| matches!(agg.name.as_str(), "MIN" | "MAX");
        let float_call = (aggregations.iter()).any(|agg| ordered(agg) && may_float(agg));
        if computed && float_call {
            return Ok(None);
        }
        // A bucket reads a volume whose times are no nanoseconds as a
        // computed key, by its program: given only where a computed key may
        // be read, so the same rules hold for it, and its run's errors are
        // the statement's read's to raise
        if !capped && !float_key && !float_call {
            for (at, program) in timed {
                groups[at].1.program = program;
            }
        }
        // A bucket's slot name is its alias when the SELECT list gives one
        let column = |name: &str| groups.iter().any(|(group, _)| eq_names(name, group));
        let bucket = |expr: &Expression| buckets.contains(&ExprKey::of(expr));
        // A name is a group column's, or the alias the SELECT list gives one
        let grouped = |name: &str| {
            column(name)
                || stmt.columns.iter().any(|item| match item {
                    Expression::Aliased(aliased) => {
                        eq_names(&aliased.alias.value, name)
                            && matches!(aliased.expression.as_ref(),
                                Expression::Identifier(id) if column(&id.value))
                    }
                    _ => false,
                })
        };
        // The SELECT list reads the group columns, the buckets and aggregate
        // calls only
        let group_item = |expr: &Expression| {
            let inner = match expr {
                Expression::Aliased(aliased) => aliased.expression.as_ref(),
                other => other,
            };
            match inner {
                Expression::Identifier(id) => grouped(&id.value),
                inner if bucket(inner) => true,
                Expression::FunctionCall(call) => {
                    super::utils::is_aggregate_function(&call.function)
                }
                _ => false,
            }
        };
        let plain = stmt.columns.iter().all(group_item);
        // A name outside a call, from HAVING or an ORDER BY alias, which only
        // the walk reads, and only as a group column; a bucket's column is
        // read only inside the bucket
        let grouped_names = match buckets.is_empty() {
            true => non_aggregated.iter().all(|column| grouped(column)),
            false => {
                let mut names = Vec::new();
                let clauses = stmt.columns.iter().chain(stmt.having.as_deref());
                for expr in clauses.chain(stmt.order_by.iter().map(|o| &o.expression)) {
                    names_outside(expr, &bucket, &mut names);
                }
                let having = stmt.having.as_deref();
                names.iter().all(|name| grouped(name))
                    && having.is_none_or(|having| !Self::has_subqueries(having))
            }
        };
        let one_column = groups.len() == 1 && buckets.is_empty();
        let shape = (plain, grouped_names, one_column);
        let source = Self::grouped_source(stmt, classification, &aggregations, shape);
        // The index walk reads every row of a group: a WHERE is the table's
        // to run, or the scan's
        if source == GroupedSource::Hash || filtered && source != GroupedSource::Storage {
            return Ok(None);
        }
        // A table that declines its own grouping is walked by its index when
        // the walk may read the groups
        let walks = !filtered
            && one_column
            && !aggregations.is_empty()
            && (source == GroupedSource::SortedStream
                || Self::sorts_groups(stmt, classification, &aggregations, grouped_names));
        Ok(Some(AggregatePlan {
            aggregations,
            read: AggregateRead::Grouped {
                source,
                groups,
                walks,
            },
        }))
    }

    /// `stmt`'s groups of `aggregations` over `table` by the keys of
    /// `groups`, each named, from `source`, else by the index walk of the
    /// one column when `walks`;
    /// None for the hash grouping, which the scan does. Its `blocks` answer
    /// the subqueries of its HAVING and SELECT list, its `held` calls hold
    /// its projection, `computed` its WHERE's computed conditions' programs.
    /// The table gives its groups in another order than the scan meets
    /// them, so an error of one of them is the scan's to raise: it meets
    /// the groups in the order the statement's rows give them. A statement
    /// drawing per call would draw again in the scan, so its error stands,
    /// as does one with subqueries, whose blocks `stmt` holds as marks
    /// that may draw
    pub(crate) fn grouped_aggregate(
        &self,
        table: &dyn Table,
        stmt: &SelectStatement,
        aggregations: &[SqlAggregateFunction],
        read: (GroupedSource, &[(SmartString, GroupBy)], bool),
        run: (
            &ExecutionContext,
            Option<&dyn SubqueryExecutor>,
            Option<&PreparedCalls>,
            &super::pushdown::HeldComputed,
        ),
        all_columns: &[String],
    ) -> Result<Option<Box<dyn QueryResult>>> {
        match self.table_groups(table, stmt, aggregations, read, run, all_columns) {
            Err(Error::QueryCancelled) => Err(Error::QueryCancelled),
            Err(e) if run.1.is_some() || statement_draws_per_call(stmt, global_registry()) => {
                Err(e)
            }
            Err(_) => Ok(None),
            answer => answer,
        }
    }

    /// The groups of `grouped_aggregate`, an error raised by the first
    /// group the table gives that fails.
    /// Inlined into the table scan, it costs that scan's loop more per row
    #[inline(never)]
    fn table_groups(
        &self,
        table: &dyn Table,
        stmt: &SelectStatement,
        aggregations: &[SqlAggregateFunction],
        (source, groups, walks): (GroupedSource, &[(SmartString, GroupBy)], bool),
        (ctx, blocks, held, computed): (
            &ExecutionContext,
            Option<&dyn SubqueryExecutor>,
            Option<&PreparedCalls>,
            &super::pushdown::HeldComputed,
        ),
        all_columns: &[String],
    ) -> Result<Option<Box<dyn QueryResult>>> {
        // The rows a WHERE passes in the hot store alone are the scan's
        if stmt.where_clause.is_some() && !table.has_sealed_rows() {
            return Ok(None);
        }
        let places = held.map(|calls| calls.places(all_columns));
        let found;
        let reads: super::planned_aggregate::CallReads<'_> = match places.as_deref() {
            Some(places) => (&places.calls, Some(&places.arguments)),
            None => {
                found = Self::call_columns(aggregations, all_columns);
                (&found, None)
            }
        };
        let stored = match (source, stmt.where_clause.is_some()) {
            (GroupedSource::Storage, filtered) => {
                let pushed = Self::pushed_where(stmt, table.schema(), ctx, Some(computed));
                // A WHERE the table cannot run whole is the scan's
                if filtered && pushed.is_none() {
                    return Ok(None);
                }
                let deadline = ctx.deadline_of_call();
                let read = (groups, pushed.as_deref());
                Self::stored_groups(table, read, aggregations, (reads, ctx), deadline)?
            }
            (GroupedSource::SortedStream | GroupedSource::Hash, _) => None,
        };
        let rows = match (stored, groups) {
            (Some(rows), _) => (AggregatePath::StorageGrouped, rows),
            (None, [(group, key)]) if walks => {
                match self.sorted_groups(
                    table,
                    stmt,
                    (group, key.column),
                    aggregations,
                    reads.0,
                    all_columns,
                    ctx,
                )? {
                    Some(rows) => (AggregatePath::StreamingGroupBy, rows),
                    None => return Ok(None),
                }
            }
            (None, _) => return Ok(None),
        };
        let (path, rows) = rows;
        let mut slot_columns = Vec::with_capacity(groups.len() + aggregations.len());
        // A column's slot is named as the table names it, a bucket's as
        // the projection names its key
        slot_columns.extend(groups.iter().map(|(name, key)| match key.is_plain() {
            true => all_columns[key.column].clone(),
            false => name.to_string(),
        }));
        slot_columns.extend(aggregations.iter().map(|agg| agg.get_column_name()));
        // The walk judged its groups by the HAVING as it read them
        let rows = match path {
            AggregatePath::StorageGrouped if stmt.having.is_some() => {
                let items = self.parse_group_by(stmt, all_columns)?;
                let groups = (items.as_slice(), aggregations);
                self.having_groups(stmt, groups, ctx, (&slot_columns, rows), blocks)?
            }
            _ => rows,
        };
        let slots = AggregateSlots {
            stmt,
            written_stmt: stmt,
            aggregations,
            group_by_count: groups.len(),
            source_columns: all_columns,
            blocks,
            alone: None,
            held,
        };
        self.finish_aggregation(path, slots, ctx, slot_columns, rows)
            .map(Some)
    }

    /// The groups the table computes over its rows, each call reading its
    /// column of `columns`; None when the table declines
    fn stored_groups(
        table: &dyn Table,
        (groups, filter): (&[(SmartString, GroupBy)], Option<&dyn StorageExpr>),
        aggregations: &[SqlAggregateFunction],
        ((columns, held), ctx): (super::planned_aggregate::CallReads<'_>, &ExecutionContext),
        deadline: Deadline,
    ) -> Result<Option<RowVec>> {
        use super::planned_aggregate::call_input;
        use crate::storage::mvcc::version_store::{AggregateInput, AggregateOp};
        let ctx = Some(ctx);
        // One column's values are its groups when no WHERE leaves some out
        if let (
            [(
                _,
                GroupBy {
                    column,
                    bucket: None,
                    program: None,
                    ..
                },
            )],
            true,
            None,
        ) = (groups, aggregations.is_empty(), filter)
        {
            let column = &table.schema().columns[*column].name_lower;
            let values = table.get_partition_values(column, deadline)?;
            // A read whose last charge read no clock is checked once more
            deadline.check()?;
            return Ok(values.map(|values| {
                (0i64..)
                    .zip(values)
                    .map(|(id, value)| (id, Row::from_values(vec![value])))
                    .collect()
            }));
        }
        let mut ops = Vec::with_capacity(aggregations.len());
        let computed = groups.iter().any(|(_, key)| key.program.is_some());
        // The column a FIRST or LAST orders by, and its order
        let order_column = |agg: &SqlAggregateFunction| {
            let (name, order) = agg.order_column()?;
            let schema = table.schema();
            let key = schema
                .columns
                .iter()
                .position(|c| eq_names(&c.name, name))?;
            Some((key, order))
        };
        for (at, (agg, &column)) in aggregations.iter().zip(columns).enumerate() {
            let op = match (agg.name.as_str(), agg.column.as_str(), column) {
                ("FIRST" | "LAST", _, Some(idx)) => {
                    let op = match (order_column(agg), agg.name == "LAST") {
                        (Some((key, order)), false) => AggregateOp::First { key, order },
                        (Some((key, order)), true) => AggregateOp::Last { key, order },
                        (None, _) => return Ok(None),
                    };
                    (op, AggregateInput::Column(idx))
                }
                ("COUNT", "*", _) => (AggregateOp::CountStar, AggregateInput::Column(0)),
                (name, _, column) => {
                    let op = match name {
                        "COUNT" => AggregateOp::Count,
                        "SUM" => AggregateOp::Sum,
                        "AVG" => AggregateOp::Avg,
                        "MIN" => AggregateOp::Min,
                        "MAX" => AggregateOp::Max,
                        _ => return Ok(None),
                    };
                    let argument = held.and_then(|held| held[at].as_ref());
                    match call_input(agg, (column, argument), table.schema(), ctx) {
                        Some(input) => (op, input),
                        None => return Ok(None),
                    }
                }
            };
            ops.push(op);
        }
        // A fresh copy of each key: a computed key's NULL type is this read's,
        // and its program reads this run's parameters
        let params = ctx.map(|ctx| ctx.params_arc());
        let keys: smallvec::SmallVec<[GroupBy; 4]> = groups
            .iter()
            .map(|(_, key)| match (&key.program, params) {
                (Some(program), Some(params)) if !params.is_empty() && program.reads_params() => {
                    GroupBy {
                        program: Some(Arc::new(program.bound_to(params))),
                        ..key.clone()
                    }
                }
                _ => key.clone(),
            })
            .collect();
        let sums = (ops.iter()).any(|(op, _)| matches!(op, AggregateOp::Sum | AggregateOp::Avg));
        let rows = match table.compute_grouped_aggregates(&keys, &ops, filter, deadline)? {
            // A FLOAT sum the order of its rows may take past the range is
            // the rows' to add, in the statement's order
            Some(groups) if !sums || groups.sums_in_any_order() => groups.into_rows(),
            _ => return Ok(None),
        };
        match rows {
            Ok(rows) => Ok(Some(rows)),
            // Under a computed key the rows are read in the table's order,
            // and a call's error may be another row's than the one the
            // statement's own read meets first, so that read decides
            Err(_) if computed => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// The groups in the order of `group`'s index, the column named and its
    /// place, each read by its row ids and passed through HAVING, up to the
    /// ones LIMIT and OFFSET need; None when the table's index cannot answer
    /// for the statement's rows
    #[allow(clippy::too_many_arguments)]
    fn sorted_groups(
        &self,
        table: &dyn Table,
        stmt: &SelectStatement,
        (group, group_index): (&str, usize),
        aggregations: &[SqlAggregateFunction],
        columns: &[Option<usize>],
        all_columns: &[String],
        ctx: &ExecutionContext,
    ) -> Result<Option<RowVec>> {
        // Rows a table that holds volumes may capture under the index lock,
        // and the bytes its keys and ids may take. Either bound stops the
        // capture, and a capture that stopped before the end of the index
        // answers only when the caller stopped on its own count.
        const CAPTURE_ROWS: usize = 4096;
        const CAPTURE_BYTES: usize = 1024 * 1024;

        // COUNT(*) reads no column, and is fed one per row; every other call
        // reads its column
        let agg_columns = columns;
        if aggregations
            .iter()
            .zip(agg_columns)
            .any(|(agg, column)| !agg.counts_rows() && column.is_none())
        {
            return Ok(None);
        }
        let needs_row_fetch = agg_columns.iter().any(Option::is_some);
        let mut slot_columns = Vec::with_capacity(1 + aggregations.len());
        slot_columns.push(all_columns[group_index].clone());
        slot_columns.extend(aggregations.iter().map(|agg| agg.get_column_name()));

        // HAVING over the slot row, compiled as every aggregate path compiles
        // it; a memory table walks under its index lock, so a HAVING that
        // calls a scalar function, which may sleep or write, runs elsewhere
        let having_filter = match stmt.having.as_deref() {
            Some(having) => {
                let slots = super::aggregation::aggregate_slot_keys(
                    &self.parse_group_by(stmt, all_columns)?,
                    aggregations,
                    &stmt.columns,
                );
                let filter = super::aggregation::compile_over_groups(
                    having,
                    (stmt, &slot_columns),
                    crate::functions::registry::global_registry(),
                    &slots,
                    false,
                    Some(ctx.params()),
                )?;
                use super::expression::Op;
                if filter
                    .ops()
                    .iter()
                    .any(|op| matches!(op, Op::CallScalar { .. } | Op::NativeFn1(_)))
                {
                    return Ok(None);
                }
                Some(filter)
            }
            None => None,
        };
        let mut having_vm = ExprVM::new();
        let mut result_rows = RowVec::new();
        let mut result_row_id = 0i64;

        // With streaming aggregation we can stop once LIMIT + OFFSET groups pass
        // HAVING; OFFSET is applied by the caller and must find its groups here
        let limit_for_early_exit = rows_needed(stmt, ctx);

        // Pre-allocate reusable buffer for row fetching (avoids alloc/dealloc per group)
        let mut row_buffer = RowVec::with_capacity(256);
        use crate::storage::expression::logical::ConstBoolExpr;
        let true_expr = ConstBoolExpr::true_expr();

        // One run of each call by the implementation every aggregate path
        // runs, reset for each group
        let mut runs = aggregations
            .iter()
            .map(|agg| {
                Ok(agg
                    .template(crate::functions::global_registry())?
                    .instance())
            })
            .collect::<Result<Vec<_>>>()?;
        let count_star = Value::Integer(1);

        let mut aggregate = |group_value: &Value, row_ids: GroupIds<'_>| -> Result<bool> {
            ctx.charge(DeadlineSite::Aggregate, 1)?;
            for run in runs.iter_mut() {
                run.reset();
            }

            if needs_row_fetch {
                // A page of ids at a time through the one row buffer; the
                // aggregate state carries across the group's pages
                for page in row_ids.pages() {
                    ctx.charge(DeadlineSite::Aggregate, page.len())?;
                    row_buffer.clear();
                    let none = Deadline::NONE;
                    table.fetch_rows_by_ids_into(page, &true_expr, &mut row_buffer, none)?;
                    for (_row_id, row) in &row_buffer {
                        for (run, column) in runs.iter_mut().zip(agg_columns) {
                            match column {
                                Some(idx) => {
                                    if let Some(value) = row.get(*idx) {
                                        run.accumulate(value);
                                    }
                                }
                                None => run.accumulate(&count_star),
                            }
                        }
                    }
                }
            } else {
                // COUNT(*) alone: the group's row count, no row read
                let rows = crate::functions::aggregate::CompiledAggregate::CountStar {
                    count: row_ids.len() as i64,
                };
                for run in runs.iter_mut() {
                    run.merge(&rows);
                }
            }

            // The slot row, then HAVING over it
            let mut values = Vec::with_capacity(1 + runs.len());
            values.push(group_value.clone());
            for run in &runs {
                values.push(run.result()?);
            }
            let row = Row::from_values(values);
            if let Some(filter) = &having_filter
                && !having_vm
                    .execute_bool_checked(filter, &super::aggregation::slot_context(&row, ctx))?
            {
                return Ok(true); // Continue to next group
            }
            result_rows.push((result_row_id, row));
            result_row_id += 1;

            // Early termination: stop once we have LIMIT groups that passed HAVING
            if let Some(limit) = limit_for_early_exit
                && result_rows.len() >= limit
            {
                return Ok(false); // Stop iteration
            }

            Ok(true) // Continue to next group
        };

        // The table owns whether its index can answer for this statement's
        // rows, and for how long it holds the index lock: a memory table
        // walks the index under that lock, a table holding volumes captures
        // a prefix of it first and releases the lock before the fetch above
        let walked = table.walk_btree_groups(group, CAPTURE_ROWS, CAPTURE_BYTES, &mut aggregate)?;
        if walked.is_none() {
            return Ok(None);
        }
        if let Some(keep) = limit_for_early_exit {
            result_rows.truncate(keep);
        }
        Ok(Some(result_rows))
    }
}
