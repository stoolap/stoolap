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

//! What a statement's AS OF reads resolve against, taken as it starts, and
//! the rows of a system-versioned table at a time, read from the table and
//! its history table.

use smallvec::SmallVec;

use super::aggregation::Modifiers;
use super::prepared_select::{each_as_of, each_as_of_in};
use super::utils::needed_columns;
use super::{ExecutionContext, Executor, STATEMENT_RUNS};
use crate::common::deadline::{Deadline, DeadlineSite};
use crate::common::SmartString;
use crate::core::{
    history_table_name, DataType, Error, Operator, Result, Row, RowVec, Schema, Value, VALID_FROM,
    VALID_TO,
};
use crate::functions::aggregate::GroupedAggregates;
use crate::functions::{global_registry, Volatility};
use crate::parser::ast::{
    AsOfClause, Expression, GroupByModifier, InfixOperator, SelectStatement, SimpleTableSource,
    Statement,
};
use crate::parser::expr_key::ExprKey;
use crate::parser::order_keys::{bind_order_key, OrderKey};
use crate::parser::reads::visit_column_refs;
use crate::storage::expression::{
    AndExpr, ComparisonExpr, ConstBoolExpr, Expression as StorageExpr,
};
use crate::storage::mvcc::commit_log::HistoricalCut;
use crate::storage::mvcc::registry::StatementView;
use crate::storage::mvcc::table::pk_conjunct_id;
use crate::storage::mvcc::version_store::{AggregateCall, AggregateInput, AggregateOp};
use crate::storage::traits::table::KeyPast;
use crate::storage::traits::{ScanAccess, Table};

/// One table a statement reads AS OF, in lower case, and how
pub(super) type AsOfRead<'s> = (&'s str, &'s AsOfClause);

/// The bounds the AS OF reads of a statement resolve against, taken as it
/// starts
#[derive(Debug)]
pub(crate) struct StatementCut {
    bounds: HistoricalCut,
    /// The AS OF TIMESTAMP reads of a statement that reads a
    /// system-versioned table by one; None for any other, whose reads
    /// resolve their times themselves
    times: Option<SmallVec<[ReadTime; 1]>>,
}

/// The time a statement reads a table at, resolved once
#[derive(Debug)]
pub(crate) struct ReadTime {
    table: SmartString,
    /// Its value as written: values written alike are one time
    value: ExprKey,
    /// Whether the table was system-versioned as the statement started
    pub(super) versioned: bool,
    /// Nanoseconds, no later than the statement's now; a value without a
    /// time has the error the read raises
    pub(super) time: Result<i64>,
}

impl StatementCut {
    pub(super) fn bounds(&self) -> HistoricalCut {
        self.bounds
    }

    /// The time `table` is read at by `as_of`; None when the read resolves
    /// its point itself, as one AS OF TRANSACTION does
    pub(super) fn time_of(&self, table: &str, as_of: &AsOfClause) -> Result<Option<&ReadTime>> {
        let Some(times) = self.times.as_ref().filter(|_| names_a_time(as_of)) else {
            return Ok(None);
        };
        let value = ExprKey::exact(&as_of.value);
        (times.iter())
            .find(|read| read.value == value && read.table == table)
            .map(Some)
            .ok_or_else(|| Error::internal("an AS OF read its statement did not resolve"))
    }
}

pub(super) fn names_a_time(as_of: &AsOfClause) -> bool {
    as_of.as_of_type.eq_ignore_ascii_case("TIMESTAMP")
}

/// Each table `statement` reads AS OF, at any depth but a view's body, which
/// holds none
pub(super) fn each_as_of_read<'s>(
    statement: &'s Statement,
    f: &mut dyn FnMut(&'s SimpleTableSource, &'s AsOfClause),
) {
    match statement {
        Statement::Select(stmt) => each_as_of(stmt, f),
        Statement::CreateTable(stmt) => {
            if let Some(select) = stmt.as_select.as_deref() {
                each_as_of(select, f);
            }
        }
        Statement::Insert(stmt) => {
            if let Some(select) = stmt.select.as_deref() {
                each_as_of(select, f);
            }
            (stmt.values.iter().flatten())
                .chain(&stmt.update_expressions)
                .chain(stmt.update_where.as_deref())
                .chain(&stmt.returning)
                .for_each(|expr| each_as_of_in(expr, f));
        }
        Statement::Update(stmt) => {
            (stmt.with.iter().flat_map(|with| &with.ctes))
                .for_each(|cte| each_as_of(&cte.query, f));
            (stmt.where_clause.as_deref().into_iter())
                .chain(stmt.updates.values())
                .chain(&stmt.returning)
                .for_each(|expr| each_as_of_in(expr, f));
        }
        Statement::Delete(stmt) => {
            (stmt.with.iter().flat_map(|with| &with.ctes))
                .for_each(|cte| each_as_of(&cte.query, f));
            (stmt.where_clause.as_deref().into_iter())
                .chain(&stmt.returning)
                .for_each(|expr| each_as_of_in(expr, f));
        }
        _ => {}
    }
}

/// The nanoseconds since the epoch the value of an AS OF TIMESTAMP names
pub(super) fn time_of_value(value: Value) -> Result<i64> {
    // Commit times are nanoseconds: a time past their range reads as its end
    let nanos = |ts: chrono::DateTime<chrono::Utc>| match ts.timestamp_nanos_opt() {
        Some(nanos) => Ok(nanos),
        None if !crate::core::value::timestamp_computable(&ts) => Err(Error::Type(format!(
            "AS OF TIMESTAMP {ts} is outside years 0000 to 9999"
        ))),
        None if ts.timestamp() < 0 => Ok(i64::MIN),
        None => Ok(i64::MAX),
    };
    match value {
        Value::Timestamp(ts) => nanos(crate::core::value::without_leap_second(ts)),
        Value::Text(s) => nanos(crate::core::parse_timestamp(&s)?),
        // Nanoseconds since the epoch
        Value::Integer(i) => Ok(i),
        _ => Err(Error::invalid_argument(
            "AS OF TIMESTAMP requires timestamp or string value",
        )),
    }
}

#[derive(Clone, Copy)]
pub(crate) enum AsOfPath {
    KeyOrder,
    Unordered,
    OwnedRows,
    OrderedRows,
    Grouped,
    KeyVersion,
}

impl AsOfPath {
    pub(crate) fn taken(self) {
        let name = match self {
            Self::KeyOrder => "key_order",
            Self::Unordered => "unordered",
            Self::OwnedRows => "owned_rows",
            Self::OrderedRows => "ordered_rows",
            Self::Grouped => "grouped",
            Self::KeyVersion => "key_version",
        };
        crate::common::path_trace::note("as_of", name);
    }
}

/// What a statement asks of a table it reads AS OF. It asks its conditions
/// of the rows itself: these only spare it rows and columns
#[derive(Clone, Copy)]
pub(crate) struct SourceAsks<'a> {
    /// The name that qualifies the table's columns
    pub(crate) scope: &'a str,
    pub(crate) where_: Option<&'a Expression>,
    pub(crate) reads: ColumnsRead<'a>,
    pub(crate) aggregate: bool,
}

pub(crate) enum AsOfAnswer {
    Rows(RowVec, bool),
    Groups(Box<GroupedAggregates>),
}

/// The columns a statement reads of a source's rows
#[derive(Clone, Copy)]
pub(crate) enum ColumnsRead<'a> {
    Every,
    /// Those marked, by position
    Marked(&'a [bool]),
    /// Those this statement over the source alone names
    Of(&'a SelectStatement),
}

impl ColumnsRead<'_> {
    /// The columns read, by their place among `columns`; None for all
    pub(crate) fn mask(self, columns: &[String]) -> Option<Vec<bool>> {
        match self {
            Self::Every => None,
            Self::Marked(needed) => {
                Some(needed.to_vec()).filter(|mask| mask.len() == columns.len())
            }
            Self::Of(stmt) => needed_columns(
                stmt,
                stmt.where_clause.as_deref(),
                columns.iter().map(String::as_str),
            ),
        }
    }

    fn needs_key_order(self, ctx: &ExecutionContext) -> bool {
        let Self::Of(stmt) = self else {
            return true;
        };
        if ctx.query_depth != 0
            || !stmt.order_by.is_empty()
            || !stmt.set_operations.is_empty()
            || stmt.distinct
            || !stmt.distinct_on.is_empty()
        {
            return true;
        }
        let shape = super::query_classification::get_classification(stmt);
        shape.has_aggregation
            || shape.has_group_by
            || shape.has_having
            || shape.has_window_functions
            || shape.has_cte
            || shape.where_has_subqueries
            || shape.output_has_subqueries
    }

    fn asks_primary_key_order(self, schema: &Schema) -> bool {
        let Self::Of(stmt) = self else {
            return false;
        };
        let [order] = stmt.order_by.as_slice() else {
            return false;
        };
        order.ascending
            && matches!(bind_order_key(&order.expression, stmt), OrderKey::Input(_, name)
                if schema.get_column_index(name).is_some_and(|at| schema.primary_key_indices() == [at]))
    }
}

/// The AND operands of `where_` that read only `columns`, lower case, of the
/// source `scope`, ask no subquery and answer alike each time they are asked
pub(crate) fn own_conditions<'e>(
    where_: Option<&'e Expression>,
    scope: &str,
    columns: &[String],
) -> SmallVec<[&'e Expression; 4]> {
    fn add<'e>(
        expr: &'e Expression,
        own: &dyn Fn(&Expression) -> bool,
        out: &mut SmallVec<[&'e Expression; 4]>,
    ) {
        match expr {
            Expression::Infix(infix) if infix.op_type == InfixOperator::And => {
                add(&infix.left, own, out);
                add(&infix.right, own, out);
            }
            other if own(other) => out.push(other),
            _ => {}
        }
    }
    let own = |expr: &Expression| {
        let mut own = true;
        let named = visit_column_refs(expr, &mut |column| {
            let (qualifier, name) = match column {
                Expression::Identifier(id) => (None, &id.value_lower),
                Expression::QualifiedIdentifier(q) => {
                    (Some(&q.qualifier.value_lower), &q.name.value_lower)
                }
                _ => {
                    own = false;
                    return;
                }
            };
            own &= qualifier.is_none_or(|qualifier| qualifier == scope)
                && columns.iter().any(|column| column == name.as_str());
        });
        named
            && own
            && super::volatility::expression_volatility(expr, global_registry())
                == Volatility::Fixed
    };
    let mut found = SmallVec::new();
    if let Some(where_) = where_ {
        add(where_, &own, &mut found);
    }
    found
}

/// `bounds` and those of `conditions` storage asks whole and without an
/// error, over the rows of `schema`. The bounds come first: a condition is
/// not asked of a row of another time
fn asked_of(
    schema: &Schema,
    bounds: impl IntoIterator<Item = ComparisonExpr>,
    conditions: &[&Expression],
    ctx: &ExecutionContext,
) -> AndExpr {
    let mut asked: Vec<Box<dyn StorageExpr>> = Vec::with_capacity(2 + conditions.len());
    for bound in bounds {
        asked.push(Box::new(bound));
    }
    for condition in conditions {
        if let (Some(filter), false) = super::pushdown::try_pushdown(condition, schema, Some(ctx))
            && !filter.can_fail()
        {
            asked.push(filter);
        }
    }
    let mut asked = AndExpr::new(asked);
    asked.prepare_for_schema(schema);
    asked
}

/// The rows of `table` that `asked` keeps, whole but for the columns
/// `needed` does not mark, which may be a NULL
fn rows_asked(
    table: &dyn Table,
    asked: &dyn StorageExpr,
    needed: Option<&[bool]>,
    deadline: Deadline,
) -> Result<RowVec> {
    let plan = table.index_plan(asked);
    let access = plan.as_ref().map_or(ScanAccess::Seq, ScanAccess::Index);
    #[cfg(feature = "test-failpoints")]
    super::failpoints::scan_access_taken(&access);
    let Some(needed) = needed.filter(|_| table.narrows_scans()) else {
        return table.collect_access_rows(access, Some(asked), deadline);
    };
    let all: Vec<usize> = (0..table.schema().columns.len()).collect();
    let mut scan = table.scan_access(access, &all, Some(needed), Some(asked), deadline)?;
    let mut rows = RowVec::new();
    while scan.next() {
        deadline.charge(DeadlineSite::Scan, 1)?;
        rows.push((scan.current_row_id(), scan.take_row()));
    }
    match scan.err() {
        Some(error) => Err(error.clone()),
        None => Ok(rows),
    }
}

impl Executor {
    fn versioned_aggregate_calls(
        &self,
        asks: SourceAsks<'_>,
        schema: &Schema,
    ) -> Option<Vec<AggregateCall>> {
        let ColumnsRead::Of(stmt) = asks.reads else {
            return None;
        };
        if stmt.where_clause.is_some()
            || stmt.having.is_some()
            || !stmt.group_by.columns.is_empty()
            || !matches!(stmt.group_by.modifier, GroupByModifier::None)
            || stmt.distinct
            || !stmt.distinct_on.is_empty()
            || !stmt.order_by.is_empty()
            || !stmt.set_operations.is_empty()
        {
            return None;
        }
        let shape = super::query_classification::get_classification(stmt);
        if !shape.has_aggregation || shape.has_window_functions || shape.output_has_subqueries {
            return None;
        }
        let (calls, others) = self.parse_aggregation_shape(stmt).ok()?;
        if calls.is_empty()
            || !others.is_empty()
            || !calls
                .iter()
                .all(|call| call.counts_rows() || call.answered_with(Modifiers::NONE))
        {
            return None;
        }
        let names = schema.column_names_arc();
        let columns = Self::call_columns(&calls, &names);
        let ops = Self::storage_calls(&calls, (&columns, None), schema, None)?;
        ops.iter()
            .all(|(op, input)| match input {
                AggregateInput::Column(column) => {
                    matches!(op, AggregateOp::Count | AggregateOp::CountStar)
                        || schema.columns[*column].data_type == DataType::Integer
                }
                AggregateInput::Program(_) => false,
            })
            .then_some(ops)
    }

    /// The cut the AS OF reads `reads` of a statement resolve against, taken
    /// now. When one reads a system-versioned table at a time, every time is
    /// resolved here, once, with `ctx`; a time that such a read shares with
    /// a table without system versioning is refused inside a commit, and
    /// the commit those reads may see and that is not visible yet is waited
    /// for: they read what it wrote from both tables
    pub(super) fn statement_cut(
        &self,
        reads: &[AsOfRead<'_>],
        ctx: &ExecutionContext,
    ) -> Result<StatementCut> {
        let registry = self.engine.registry_ref();
        let bounds = registry.historical_cut();
        let at_a_time = || reads.iter().filter(|(_, as_of)| names_a_time(as_of));
        if !self.engine.has_versioned_tables()
            || !at_a_time().any(|(table, _)| self.engine.is_versioned_table(table))
        {
            return Ok(StatementCut {
                bounds,
                times: None,
            });
        }
        let mut times: SmallVec<[ReadTime; 1]> = SmallVec::new();
        for (table, as_of) in at_a_time() {
            let value = ExprKey::exact(&as_of.value);
            let time = match times.iter().find(|read| read.value == value) {
                Some(read) => read.time.clone(),
                None => super::expression::evaluate_once(&as_of.value, Some(ctx))
                    .and_then(time_of_value)
                    .map(|time| time.min(bounds.now())),
            };
            times.push(ReadTime {
                table: SmartString::from(*table),
                value,
                versioned: self.engine.is_versioned_table(table),
                time,
            });
        }
        let (mut versioned, mut plain) = (SmallVec::<[i64; 2]>::new(), SmallVec::<[i64; 2]>::new());
        for read in &times {
            if let Ok(time) = read.time {
                if read.versioned {
                    &mut versioned
                } else {
                    &mut plain
                }
                .push(time);
            }
        }
        for &time in versioned.iter().filter(|time| plain.contains(time)) {
            registry.check_mixed_time(time, &bounds)?;
        }
        let latest = versioned.iter().copied().max();
        if let Some(stamp) = latest.and_then(|time| bounds.stamp_in_flight_at(time)) {
            registry.wait_for_stamp(stamp, ctx.deadline_of_call())?;
        }
        Ok(StatementCut {
            bounds,
            times: Some(times),
        })
    }

    /// `ctx`, in the open transaction `txn_id`, with the cut the AS OF reads
    /// of `statement` resolve against. A CTE read AS OF is refused here,
    /// before a path inlines it
    pub(super) fn with_as_of_cut(
        &self,
        statement: &Statement,
        mut ctx: ExecutionContext,
        txn_id: Option<i64>,
    ) -> Result<ExecutionContext> {
        if let Some(name) = super::cte_read_as_of(statement) {
            return Err(Self::as_of_not_a_table(&name));
        }
        if let Some(id) = txn_id {
            ctx.set_transaction_id(id as u64);
        }
        let mut reads: SmallVec<[AsOfRead<'_>; 2]> = SmallVec::new();
        each_as_of_read(statement, &mut |table, as_of| {
            reads.push((&table.name.value_lower, as_of));
        });
        let cut = self.statement_cut(&reads, &ctx)?;
        Ok(ctx.into_historical_cut(cut))
    }

    /// The rows of the system-versioned table `name`, lower case, valid at
    /// `time`, every column in the table's order; those `asks` has no use
    /// for may be missing, and the columns it does not read a NULL
    pub(super) fn versioned_rows(
        &self,
        name: &str,
        time: i64,
        asks: SourceAsks<'_>,
        ctx: &ExecutionContext,
    ) -> Result<(Vec<String>, AsOfAnswer)> {
        for _ in 0..STATEMENT_RUNS {
            // A fresh view, never the open transaction's own handle: a row
            // the transaction changed is under no stamp yet, and its old
            // image not in the history. Every commit stamped by `time` is
            // complete, and a later one moves a row to the history without
            // changing what it was at `time`: any view gives one answer
            let view = self.capture_view();
            match self.versioned_rows_in(&view, name, time, asks, ctx) {
                Err(Error::ViewOvertaken) => {
                    drop(view);
                    self.wait_out_destruction(ctx)?;
                }
                read => return read,
            }
        }
        Err(Error::ViewOvertaken)
    }

    fn versioned_rows_in(
        &self,
        view: &StatementView,
        name: &str,
        time: i64,
        asks: SourceAsks<'_>,
        ctx: &ExecutionContext,
    ) -> Result<(Vec<String>, AsOfAnswer)> {
        let deadline = ctx.deadline_of_call();
        let changed = || Error::SchemaChanged {
            table: name.to_string(),
        };
        // What was read holds while the table keeps its layout and the view
        // was not overtaken
        let holds = |table: &dyn Table, name: &str| {
            view.held()?;
            deadline.check()?;
            (self.engine.get_version_store(name)?).check_token(table.layout_token())
        };
        let table = self.engine.read_table_in_view(name, view)?;
        let schema = table.schema();
        let (Some(from_at), Some(key_at), Some(since)) = (
            schema.versioning_index(),
            schema.pk_column_index(),
            schema.versioned_since(),
        ) else {
            return Err(changed());
        };
        let moment = chrono::DateTime::from_timestamp_nanos(time);
        if moment < since {
            // As a TIMESTAMP is written, to be read AS OF
            let (moment, since) = (Value::Timestamp(moment), Value::Timestamp(since));
            return Err(Error::invalid_argument(format!(
                "AS OF TIMESTAMP {moment} is before {since}, when the system versioning of \
                 table '{name}' began: it keeps no history of an earlier time"
            )));
        }
        let columns = schema.column_names_owned().to_vec();
        let lower = schema.column_names_lower_arc();
        let conditions = own_conditions(asks.where_, asks.scope, &lower);
        let mut needed = asks.reads.mask(&lower);
        if let Some(needed) = &mut needed {
            needed[from_at] = true;
            needed[key_at] = true;
        }
        let has_begun = |row: &Row, from_at: usize| match row.get(from_at) {
            Some(Value::Timestamp(from)) => *from <= moment,
            _ => false,
        };
        let began = || ComparisonExpr::lte(VALID_FROM, Value::Timestamp(moment));
        let current = asked_of(schema, [began()], &conditions, ctx);
        let mut aggregate = None;
        if asks.aggregate
            && let Some(calls) = self.versioned_aggregate_calls(asks, schema)
            && let Some(groups) =
                table.compute_grouped_aggregates(&[], &calls, Some(&current), deadline)?
        {
            aggregate = Some((calls, groups));
        }
        let key = pk_conjunct_id(&current, schema);
        let mut rows = match key {
            // The current row by its key alone: one valid at `time` is the
            // answer whatever the conditions say of it, and an image of it
            // the history holds is of another time
            Some(id) => {
                let every = ConstBoolExpr::true_expr();
                let mut rows = table.fetch_rows_by_ids(&[id], &every, deadline)?;
                rows.retain(|(_, row)| has_begun(row, from_at));
                if !rows.is_empty() {
                    holds(&*table, name)?;
                    return Ok((columns, AsOfAnswer::Rows(rows, false)));
                }
                rows
            }
            None if aggregate.is_some() => RowVec::new(),
            None => rows_asked(&*table, &current, needed.as_deref(), deadline)?,
        };

        #[cfg(feature = "test-failpoints")]
        super::failpoints::history_reading();
        let history_name = history_table_name(name);
        let history =
            (self.engine.read_table_in_view(&history_name, view)).map_err(|error| match error {
                Error::TableNotFound(_) => changed(),
                other => other,
            })?;
        let kept = history.schema();
        // A column added to the table is in its history after the two times
        let place = |column: &str| kept.column_index_map().get(column).copied();
        let places = (lower.iter().map(|column| place(column))).collect::<Option<Vec<usize>>>();
        let (Some(places), Some(to_at)) = (places, place(VALID_TO)) else {
            return Err(changed());
        };
        let past = || {
            let ended = ComparisonExpr::new(VALID_TO, Operator::Gt, Value::Timestamp(moment));
            asked_of(kept, [began(), ended], &conditions, ctx)
        };
        if let Some((mut calls, mut groups)) = aggregate {
            for (_, input) in &mut calls {
                if let AggregateInput::Column(column) = input {
                    *column = places[*column];
                }
            }
            if let Some(older) =
                history.compute_grouped_aggregates(&[], &calls, Some(&past()), deadline)?
            {
                holds(&*table, name)?;
                holds(&*history, &history_name)?;
                groups.merge(older);
                return Ok((columns, AsOfAnswer::Groups(Box::new(groups))));
            }
            rows = rows_asked(&*table, &current, needed.as_deref(), deadline)?;
        }
        let needed = needed.map(|needed| {
            let mut mask = vec![false; kept.columns.len()];
            for (&place, needed) in places.iter().zip(needed) {
                mask[place] = needed;
            }
            mask[to_at] = true;
            mask
        });
        let images = match key {
            // Of one key's versions, whose ends rise with their row ids, only
            // the first to end after `time` can be of it; it is no version
            // of `time` when the row was deleted then
            Some(id) => {
                AsOfPath::KeyVersion.taken();
                let asks = KeyPast {
                    key: (places[key_at], id),
                    past: (to_at, moment),
                    began: places[from_at],
                };
                let mut images = RowVec::new();
                images.extend(
                    (history.first_row_past(&asks, needed.as_deref(), deadline)?)
                        .filter(|(_, row)| has_begun(row, places[from_at])),
                );
                images
            }
            None => rows_asked(&*history, &past(), needed.as_deref(), deadline)?,
        };
        #[cfg(feature = "test-failpoints")]
        super::failpoints::history_read();
        match deadline.is_none() {
            true => merge_images::<false>(&mut rows, images, &places, key_at, deadline)?,
            false => merge_images::<true>(&mut rows, images, &places, key_at, deadline)?,
        }
        holds(&*table, name)?;
        holds(&*history, &history_name)?;
        // ORDER BY ties and order-sensitive consumers keep row id order.
        if rows.len() > 1 {
            if asks.reads.needs_key_order(ctx) {
                AsOfPath::KeyOrder.taken();
                if !rows.is_sorted_by_key(|(id, _)| *id) {
                    deadline.check()?;
                    rows.sort_by_key(|(id, _)| *id);
                    deadline.check()?;
                }
            } else {
                AsOfPath::Unordered.taken();
            }
        }
        let answers_order = asks.reads.asks_primary_key_order(schema);
        Ok((columns, AsOfAnswer::Rows(rows, answers_order)))
    }
}

/// Adds the history rows `images` to `rows`, each as a row of the table,
/// whose columns stand at `places` and whose key is column `key_at`;
/// `deadline` is charged when `TIMED`
fn merge_images<const TIMED: bool>(
    rows: &mut RowVec,
    images: RowVec,
    places: &[usize],
    key_at: usize,
    deadline: Deadline,
) -> Result<()> {
    if TIMED {
        deadline.check()?;
    }
    let leading = (places.iter().enumerate()).all(|(at, &place)| at == place);
    let mut unpaid = 0;
    rows.reserve(images.len());
    for (_, mut image) in images {
        if TIMED {
            deadline.charge_one(DeadlineSite::StorageRead, &mut unpaid)?;
        }
        let row = match leading && !image.is_shared() {
            true => {
                image.truncate(places.len());
                image
            }
            false => {
                let values = places.iter().map(|&place| image.take_or_clone(place));
                Row::from_values(values.collect())
            }
        };
        // The key is the row's id in the table
        let Some(&Value::Integer(id)) = row.get(key_at) else {
            return Err(Error::internal("a history row without its table's key"));
        };
        rows.push((id, row));
    }
    Ok(())
}

#[cfg(all(test, feature = "test-failpoints"))]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::storage::config::Config;
    use crate::storage::mvcc::MVCCEngine;

    /// A deadline passed as the history was read stops the merge before it
    /// takes room for a row
    #[test]
    fn a_passed_deadline_stops_the_merge_before_it_starts() {
        use crate::common::failpoints::{an_hour_away, keep_deadlines, pass_deadline_checks_here};
        let _guard = crate::storage::failpoints::guard();
        let images = || -> RowVec {
            let row = |id| (id, Row::from_values(vec![Value::Integer(id)]));
            let mut images = RowVec::new();
            images.extend((0..3).map(row));
            images
        };
        let merge = |rows: &mut RowVec| {
            let places = [0];
            merge_images::<true>(rows, images(), &places, 0, an_hour_away())
        };
        let mut rows = RowVec::from_vec(Vec::new());
        pass_deadline_checks_here();
        let stopped = merge(&mut rows);
        keep_deadlines();
        assert_eq!(stopped, Err(Error::QueryCancelled));
        assert_eq!(rows.capacity(), 0);
        merge(&mut rows).unwrap();
        assert_eq!(rows.len(), 3);
    }

    /// The table and its history leave NULL what no one asked for, and give
    /// the rest in the table's column order
    #[test]
    fn a_read_takes_only_the_columns_it_is_asked_for() {
        let dir = tempfile::tempdir().unwrap();
        let mut config = Config::with_path(dir.path().to_str().unwrap());
        config.persistence.checkpoint_interval = 0;
        let engine = MVCCEngine::new(config);
        engine.open_engine().unwrap();
        let executor = Executor::new(Arc::new(engine));
        for sql in [
            "CREATE TABLE t (id INTEGER PRIMARY KEY, a TEXT, b INTEGER) WITH SYSTEM VERSIONING",
            "INSERT INTO t VALUES (1, 'x', 10), (2, 'y', 20)",
            "UPDATE t SET b = 21 WHERE id = 2",
            "PRAGMA CHECKPOINT",
        ] {
            executor.execute(sql).unwrap();
        }
        let mut result = executor
            .execute("SELECT valid_from FROM t WHERE id = 1")
            .unwrap();
        assert!(result.next());
        let since = result.row().get(0).unwrap();
        let Value::Timestamp(at) = since else {
            panic!("{since:?}");
        };
        let read = |reads: ColumnsRead<'_>| {
            let asks = SourceAsks {
                scope: "t",
                where_: None,
                reads,
                aggregate: false,
            };
            let time = at.timestamp_nanos_opt().unwrap();
            let ctx = ExecutionContext::new();
            let (columns, AsOfAnswer::Rows(rows, _)) =
                executor.versioned_rows("t", time, asks, &ctx).unwrap()
            else {
                panic!("expected rows");
            };
            assert_eq!(columns, ["id", "a", "b", "valid_from"]);
            let cells = |row: &Row| row.iter().map(Value::to_string).collect::<Vec<_>>();
            rows.iter()
                .map(|(id, row)| (*id, cells(row)))
                .collect::<Vec<_>>()
        };
        let since = since.to_string();
        assert_eq!(
            read(ColumnsRead::Every),
            [
                (1, vec!["1".into(), "x".into(), "10".into(), since.clone()]),
                (2, vec!["2".into(), "y".into(), "20".into(), since.clone()]),
            ]
        );
        assert_eq!(
            read(ColumnsRead::Marked(&[false, false, true, false])),
            [
                (
                    1,
                    vec!["1".into(), "NULL".into(), "10".into(), since.clone()]
                ),
                (2, vec!["2".into(), "NULL".into(), "20".into(), since]),
            ]
        );
    }
}
