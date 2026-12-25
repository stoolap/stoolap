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

//! SELECT Query Execution
//!
//! This module implements SELECT query execution including:
//! - Simple table scans
//! - WHERE clause filtering
//! - Column projection
//! - ORDER BY sorting
//! - LIMIT/OFFSET
//! - DISTINCT
//! - Aggregate functions and GROUP BY
//! - JOIN operations

use std::cmp::Ordering;
use std::sync::Arc;

use crate::common::SmartString;
use crate::common::{KeyMap, KeySet};
use crate::storage::traits::transaction::{StatementTable, TableUse};

use crate::common::{CompactArc, CompactVec, StringMap};
use crate::core::predicate::{kind, KeySide};
use crate::core::{DataType, Error, Result, Row, RowVec, Schema, Value, ValueSet, ROWID_SLOT};
use crate::optimizer::ExpressionSimplifier;
use crate::parser::ast::*;
use crate::parser::token::{Position, Token, TokenType};
use crate::storage::mvcc::engine::ViewDefinition;
use crate::storage::mvcc::version_store::LayoutToken;
use crate::storage::traits::{Engine, QueryResult};

/// Maximum depth for nested views to prevent stack overflow. Unoptimized
/// code takes more stack per level, so a debug build allows fewer
pub const MAX_VIEW_DEPTH: usize = if cfg!(debug_assertions) { 16 } else { 32 };

/// What one output column of a SELECT holds
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ColumnSource {
    /// The SELECT item that gives it; None for an input column appended
    /// after the list for ORDER BY or DISTINCT ON to read
    pub(crate) item: Option<usize>,
    /// The input column it is a copy of, when it is one
    pub(crate) input: Option<usize>,
}

/// Where each output column of a SELECT comes from, over the input columns
/// it was projected from: the one record an ORDER BY name is bound by
#[derive(Clone, Debug, Default)]
pub(crate) struct OutputLayout {
    /// Shared with the source that names them, where it holds them shared
    pub(crate) input_columns: CompactArc<Vec<String>>,
    /// Held inline up to eight columns, so a short layout costs no allocation
    pub(crate) sources: LayoutSources,
    /// The input columns of the names that read another one than their
    /// spelling finds, as [`bound_sort_inputs`] gives them
    pub(crate) bound: BoundInputs,
}

/// The input column of each sort key name bound by more than its spelling;
/// None, allocating nothing, when there is no such name
pub(crate) type BoundInputs = Option<Box<KeyMap<ExprKey, usize>>>;

pub(crate) type LayoutSources = smallvec::SmallVec<[ColumnSource; 8]>;

impl OutputLayout {
    /// The layout of rows that are the input `columns` themselves, as a
    /// projection deferred past the sort leaves them
    pub(crate) fn of_input(columns: &[String]) -> Self {
        Self::of_shared_input(&CompactArc::new(columns.to_vec()))
    }

    /// `of_input` over input columns a source already holds shared
    pub(crate) fn of_shared_input(columns: &CompactArc<Vec<String>>) -> Self {
        Self {
            input_columns: CompactArc::clone(columns),
            sources: (0..columns.len())
                .map(|idx| ColumnSource {
                    item: None,
                    input: Some(idx),
                })
                .collect(),
            bound: None,
        }
    }

    /// How many columns the first `items` SELECT items show, before those
    /// appended for the sort keys, a hidden key item among them
    fn shown(&self, items: usize) -> usize {
        self.sources
            .iter()
            .take_while(|source| source.item.is_some_and(|item| item < items))
            .count()
    }

    /// The output column of SELECT item `item`, its first under a star
    fn item_position(&self, item: usize) -> Option<usize> {
        self.sources.iter().position(|s| s.item == Some(item))
    }

    /// The output position of what `key`, written as `expr`, reads: the
    /// column its SELECT item gives, or one holding its input column unchanged
    fn position(&self, expr: &Expression, key: &OrderKey) -> Option<usize> {
        if let (OrderKey::Input(..), Some(bound)) = (key, &self.bound)
            && let Some(&input) = bound.get(&ExprKey::of(expr))
        {
            return self.sources.iter().position(|s| s.input == Some(input));
        }
        Self::position_over(&self.sources, &self.input_columns, key)
    }

    /// [`Self::position`] of a layout of `sources` over `input_columns`
    fn position_over(
        sources: &[ColumnSource],
        input_columns: &[String],
        key: &OrderKey,
    ) -> Option<usize> {
        match *key {
            OrderKey::Item(item) => sources.iter().position(|s| s.item == Some(item)),
            OrderKey::Input(qualifier, name) => {
                let input = input_column_index(input_columns, qualifier, name)?;
                sources.iter().position(|s| s.input == Some(input))
            }
            OrderKey::Ordinal(_) | OrderKey::Expression => None,
        }
    }

    /// The input column the sort reads a plain key, `qualifier` and `name`,
    /// from when no output column `sources` lay out over `input_columns`
    /// carries it, as [`Self::position_over`] finds one; None when one does
    fn uncarried_input(
        sources: &[ColumnSource],
        input_columns: &[String],
        qualifier: Option<&str>,
        name: &str,
    ) -> Option<usize> {
        let key = OrderKey::Input(qualifier, name);
        match Self::position_over(sources, input_columns, &key) {
            Some(_) => None,
            None => input_column_index(input_columns, qualifier, name),
        }
    }

    /// Each name `stmt`'s sort keys read, into `slots` at the column this
    /// layout gives it; an error for a qualified name no input column
    /// answers, which no output name stands in for
    fn sort_slots(&self, stmt: &SelectStatement, slots: &mut KeyMap<ExprKey, usize>) -> Result<()> {
        let mut missing = None;
        visit_order_by_inputs(stmt, &mut |column, key| {
            if let Some(position) = self.position(column, &key) {
                slots.entry(ExprKey::of(column)).or_insert(position);
            } else if let OrderKey::Input(Some(qualifier), name) = key
                && input_column_index(&self.input_columns, Some(qualifier), name).is_none()
            {
                missing.get_or_insert_with(|| format!("{qualifier}.{name}"));
            }
        });
        match missing {
            Some(name) => Err(super::aggregation::ungrouped_column(&name)),
            None => Ok(()),
        }
    }
}

/// What one ORDER BY item sorts by, bound once by one rule: a bare name a
/// SELECT alias over anything but that column carries sorts by the alias's
/// column, any other plain name by its input column, an ordinal by the
/// output column at that position
enum OrderKey<'e> {
    Ordinal(usize),
    Item(usize),
    Input(Option<&'e str>, &'e str),
    /// Anything else: read from a column that computes it, or evaluated
    Expression,
}

/// The binding of ORDER BY `expr` of `stmt`
fn bind_order_key<'e>(expr: &'e Expression, stmt: &SelectStatement) -> OrderKey<'e> {
    match expr {
        Expression::IntegerLiteral(lit) => {
            OrderKey::Ordinal((lit.value as usize).saturating_sub(1))
        }
        Expression::Identifier(id) if order_by_names_an_alias(expr, stmt) => stmt
            .columns
            .iter()
            .position(|item| {
                matches!(item, Expression::Aliased(aliased) if aliased.alias.value_lower == id.value_lower)
            })
            .map_or(OrderKey::Expression, OrderKey::Item),
        Expression::Identifier(id) => OrderKey::Input(None, &id.value_lower),
        Expression::QualifiedIdentifier(qid) if reads_input(stmt.table_expr.as_deref(), qid) => {
            OrderKey::Input(Some(&qid.qualifier.value_lower), &qid.name.value_lower)
        }
        _ => OrderKey::Expression,
    }
}

/// Whether ORDER BY `expr` of `stmt` is read from a column computing it,
/// not by a name or a position
pub(crate) fn order_key_is_expression(expr: &Expression, stmt: &SelectStatement) -> bool {
    matches!(bind_order_key(expr, stmt), OrderKey::Expression)
}

/// `column` of the join side `alias` names, the two kept apart: either may
/// hold a dot
fn side_column(alias: &str, column: &str) -> Expression {
    Expression::QualifiedIdentifier(QualifiedIdentifier {
        qualifier: Identifier::new(
            Token::new(TokenType::Identifier, alias, Position::default()),
            alias.to_string(),
        ),
        name: Identifier::new(
            Token::new(TokenType::Identifier, column, Position::default()),
            column.to_string(),
        ),
    })
}

/// Whether a qualified name reads the input of a query whose FROM is `from`:
/// one whose qualifier no entry shows is an enclosing query's column
fn reads_input(from: Option<&Expression>, qid: &QualifiedIdentifier) -> bool {
    from.is_some_and(|from| crate::parser::scope::from_shows(from, &qid.qualifier.value_lower))
}

/// `stmt`'s sort keys: its ORDER BY keys, then its DISTINCT ON keys, which
/// are bound, carried and read as ORDER BY keys are. A set operation's
/// branch carries no DISTINCT ON key: one reads its first branch's items
fn sort_keys(stmt: &SelectStatement) -> impl Iterator<Item = &Expression> {
    let carried = stmt.set_operations.is_empty();
    stmt.order_by
        .iter()
        .map(|ob| &ob.expression)
        .chain(stmt.distinct_on.iter().filter(move |_| carried))
}

/// Each input column `stmt`'s sort keys read by their binding, with the
/// reference that names it: a plain name bound to its input column, and
/// every name inside an expression; false when an expression reads more
/// than its names say, as a subquery does
fn visit_order_by_inputs<'e>(
    stmt: &'e SelectStatement,
    visit: &mut dyn FnMut(&'e Expression, OrderKey<'e>),
) -> bool {
    let mut read_all = true;
    for expr in sort_keys(stmt) {
        match bind_order_key(expr, stmt) {
            key @ OrderKey::Input(..) => visit(expr, key),
            OrderKey::Expression => {
                read_all &= visit_expression_inputs(expr, stmt.table_expr.as_deref(), visit)
            }
            OrderKey::Ordinal(_) | OrderKey::Item(_) => {}
        }
    }
    read_all
}

/// Each name inside a sort expression of a query whose FROM is `from`,
/// bound as an input column; false as `visit_column_refs` says
fn visit_expression_inputs<'e>(
    expr: &'e Expression,
    from: Option<&Expression>,
    visit: &mut dyn FnMut(&'e Expression, OrderKey<'e>),
) -> bool {
    visit_column_refs(expr, &mut |column| match column {
        Expression::Identifier(id) => visit(column, OrderKey::Input(None, &id.value_lower)),
        Expression::QualifiedIdentifier(qid) if reads_input(from, qid) => visit(
            column,
            OrderKey::Input(Some(&qid.qualifier.value_lower), &qid.name.value_lower),
        ),
        _ => {}
    })
}

/// The input columns `stmt`'s sort keys read, as indexes into `columns`, a
/// name `bound` holds as it says; None when the names do not say all it reads
pub(crate) fn order_by_inputs(
    stmt: &SelectStatement,
    columns: &[String],
    bound: &BoundInputs,
) -> Option<Vec<usize>> {
    let mut inputs = Vec::new();
    let read_all = visit_order_by_inputs(stmt, &mut |column, key| {
        let held = (bound.as_ref()).and_then(|bound| bound.get(&ExprKey::of(column)).copied());
        if let OrderKey::Input(qualifier, name) = key
            && let Some(input) = held.or_else(|| input_column_index(columns, qualifier, name))
            && !inputs.contains(&input)
        {
            inputs.push(input);
        }
    });
    read_all.then_some(inputs)
}

/// Each column of the FROM, by its index into `from`, that `stmt`'s sort
/// keys read and no SELECT item copies, once, with the name that reads it;
/// false when the names do not say all the keys read
pub(crate) fn uncopied_sort_inputs<'e>(
    stmt: &'e SelectStatement,
    from: &[String],
) -> (Vec<(usize, &'e Expression)>, bool) {
    let mut named: Vec<(usize, &Expression)> = Vec::new();
    let read_all = visit_order_by_inputs(stmt, &mut |column, key| {
        if let OrderKey::Input(qualifier, name) = key
            && let Some(input) = input_column_index(from, qualifier, name)
            && !named.iter().any(|(at, _)| *at == input)
        {
            named.push((input, column));
        }
    });
    if !named.is_empty() {
        let copied = Executor::select_sources(&stmt.columns, from, None);
        named.retain(|(input, _)| !copied.iter().any(|source| source.input == Some(*input)));
    }
    (named, read_all)
}

/// The names in `stmt`'s sort keys that `slots` binds to another column of
/// the grouped rows than their spelling finds in `columns`: an aggregate's
/// alias there may be spelled as a column a GROUP BY item holds
pub(crate) fn bound_sort_inputs(
    stmt: &SelectStatement,
    columns: &[String],
    slots: &KeyMap<ExprKey, usize>,
) -> BoundInputs {
    let mut bound: BoundInputs = None;
    if slots.is_empty() {
        return bound;
    }
    visit_order_by_inputs(stmt, &mut |column, key| {
        let name = ExprKey::of(column);
        if let OrderKey::Input(qualifier, spelled) = key
            && let Some(&slot) = slots.get(&name)
            && input_column_index(columns, qualifier, spelled) != Some(slot)
        {
            bound.get_or_insert_default().insert(name, slot);
        }
    });
    bound
}

/// An error when `stmt` reads by name an input column of `columns` another
/// one is also named, in its SELECT list, in `read`, the window parts its
/// window functions read, or in a sort key bound to its input, as a
/// compiled name refuses it
pub(crate) fn refuse_ambiguous_inputs<'e>(
    stmt: &'e SelectStatement,
    columns: &[String],
    read: impl Iterator<Item = &'e Expression>,
) -> Result<()> {
    let repeated = super::aggregation::repeated_columns(columns);
    if repeated.is_empty() {
        return Ok(());
    }
    let names = super::expression::CompileContext::new(columns, global_registry())
        .refusing_repeated(&repeated);
    let mut ambiguous = None;
    let mut check = |expr: &Expression| {
        if let Some(super::expression::Reference::Ambiguous(name)) = names.reference(expr) {
            ambiguous.get_or_insert(name);
        }
    };
    let mut refs = Vec::new();
    for expr in stmt.columns.iter().chain(read) {
        super::aggregation::column_refs(expr, &mut refs);
    }
    refs.into_iter().for_each(&mut check);
    visit_order_by_inputs(stmt, &mut |expr, _| check(expr));
    match ambiguous {
        Some(name) => Err(ambiguous_column(&name)),
        None => Ok(()),
    }
}

/// The input column a plain column reference reads, as the projection finds
/// it: a qualified name by [`by_qualifier`]; a bare name, then a qualified
/// column whose last part is the bare name. The names come lowercased
fn input_column_index(columns: &[String], qualifier: Option<&str>, name: &str) -> Option<usize> {
    let bare = |name: &str| {
        columns.iter().position(|c| eq_folded(c, name)).or_else(|| {
            columns
                .iter()
                .position(|c| split_qualified(c).is_some_and(|(_, last)| eq_folded(last, name)))
        })
    };
    let Some(qualifier) = qualifier else {
        return bare(name);
    };
    by_qualifier(
        columns
            .iter()
            .position(|c| eq_folded_qualified(c, qualifier, name)),
        qualifier,
        name,
        bare,
        |qualifier| {
            columns
                .iter()
                .any(|c| split_qualified(c).is_some_and(|(q, _)| eq_folded(q, qualifier)))
        },
        |index| split_qualified(&columns[index]).is_none(),
    )
}

/// `name` as `eq_folded` takes it: borrowed when ASCII, which it compares
/// ignoring case, or when lowercasing changes none of its characters
fn folded(name: &str) -> std::borrow::Cow<'_, str> {
    if !name.is_ascii() && name.chars().any(crate::common::names::changes_lowercased) {
        std::borrow::Cow::Owned(name.to_lowercase())
    } else {
        std::borrow::Cow::Borrowed(name)
    }
}

/// What a SELECT's rows carry to its ORDER BY: the layout of the columns
#[derive(Default)]
pub(crate) struct SelectShape {
    layout: Option<LaidOut>,
    /// How many columns the statement shows, when a star leaves that unknown
    /// and the ORDER BY keys follow them
    visible: Option<usize>,
}

/// A layout the rows carry: built for this execution, or the one a
/// prepared plan holds for all of them. Boxing the built one would be the
/// allocation this type exists to avoid
#[allow(clippy::large_enum_variant)]
pub(crate) enum LaidOut {
    Built(OutputLayout),
    Shared(CompactArc<OutputLayout>),
}

impl std::ops::Deref for LaidOut {
    type Target = OutputLayout;

    fn deref(&self) -> &OutputLayout {
        match self {
            LaidOut::Built(layout) => layout,
            LaidOut::Shared(layout) => layout,
        }
    }
}

impl SelectShape {
    /// The shape of columns laid out as `layout`; none without a layout, as
    /// a statement with no ORDER BY
    fn laid_out(layout: Option<OutputLayout>) -> Option<Self> {
        layout.map(|layout| Self {
            layout: Some(LaidOut::Built(layout)),
            visible: None,
        })
    }

    /// This shape over a statement whose stars were written out, each of
    /// its items the item of the statement as written that `items` gives,
    /// the items past them, which the run adds, following the `written`
    fn written_from(&mut self, items: &[usize], written: usize) {
        let Some(laid_out) = self.layout.take() else {
            return;
        };
        let mut layout = match laid_out {
            LaidOut::Built(layout) => layout,
            LaidOut::Shared(layout) => (*layout).clone(),
        };
        for source in &mut layout.sources {
            source.item = source.item.map(|item| match items.get(item) {
                Some(&from) => from,
                None => item - items.len() + written,
            });
        }
        self.layout = Some(LaidOut::Built(layout));
    }
}

/// Type alias for select execution results: (result, column_names, limit_offset_applied, shape)
/// Using CompactArc<Vec<String>> for column names enables zero-copy sharing across query execution.
type SelectOutput = (
    Box<dyn QueryResult>,
    CompactArc<Vec<String>>,
    bool,
    Option<SelectShape>,
);
type SelectResult = Result<SelectOutput>;

/// An outer side fetched for a join: the result, its qualified columns,
/// whether the limit and offset were applied, and the layout of a table
type OuterFetch = (Box<dyn QueryResult>, Vec<String>, bool, Option<LayoutToken>);

/// How a join reads one of its sides: its conditions as the WHERE gives
/// them, and the statement's run with the side's number when the blocks
/// hold those conditions
#[derive(Clone, Copy)]
struct SideRead<'a> {
    filter: Option<&'a Expression>,
    run: Option<(StatementRun<'a>, usize)>,
    /// The join's plan of the side, when the side runs as a statement
    plan: Option<&'a NestedPlan>,
    /// The join's plan of the side run as a statement without `filter`
    bare: Option<&'a NestedPlan>,
    /// A side that is a join keeps both columns of a pair it merges
    apart: bool,
    read_ahead: CacheReadAhead,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum CacheReadAhead {
    Off,
    Whole,
    SmallProbe,
    /// Whole, and the statement the caller runs itself, whose OFFSET skips
    /// its rows as they come
    Statement,
    /// Off, for a side a join with a limit may stop reading early
    FirstRows,
}

impl CacheReadAhead {
    pub(crate) fn for_consumer(whole: bool) -> Self {
        if whole {
            Self::Whole
        } else {
            Self::Off
        }
    }

    pub(crate) fn whole(self) -> bool {
        matches!(self, Self::Whole | Self::Statement)
    }

    /// Whether the reader is a join side the join may stop reading early
    pub(crate) fn first_rows(self) -> bool {
        matches!(self, Self::FirstRows | Self::SmallProbe)
    }
}

/// A WHERE asked of joined rows, bound to what the statement's run holds
/// and bound again when a row reads a value it asks, so a value no row
/// reaches is never read
struct JoinedWhere<'r, 'p> {
    filter: RowFilter,
    bound: Option<(Bound, &'r super::prepared_select::PreparedRunner<'p>)>,
    ctx: &'r ExecutionContext,
}

impl<'r, 'p> JoinedWhere<'r, 'p> {
    fn new(
        program: SharedProgram,
        run: Option<&'r super::prepared_select::PreparedRunner<'p>>,
        ctx: &'r ExecutionContext,
    ) -> Self {
        let mut bound = run
            .filter(|_| program.has_subqueries())
            .map(|run| (run.bind(&program), run));
        let program = match bound.as_mut() {
            Some((bound, run)) => CompactArc::clone(run.current(bound)),
            None => program,
        };
        Self {
            filter: RowFilter::from_program(program).with_context(ctx),
            bound,
            ctx,
        }
    }

    fn matches(&mut self, row: &Row, blocks: Option<&dyn SubqueryExecutor>) -> Result<bool> {
        let passed = self.filter.matches_checked_with(row, blocks)?;
        if let Some((bound, run)) = self.bound.as_mut()
            && run.rebound(bound)
        {
            let program = CompactArc::clone(run.current(bound));
            self.filter = RowFilter::from_program(program).with_context(self.ctx);
        }
        Ok(passed)
    }

    /// The run whose blocks the WHERE asks, when it holds a subquery
    fn asking(&self) -> Option<&'r super::prepared_select::PreparedRunner<'p>> {
        self.bound.as_ref().map(|(_, run)| *run)
    }
}

/// Whether `expr` gives its value for every row without an error: a column,
/// a literal, a parameter or a star, aliased or not
fn cannot_fail_value(expr: &Expression) -> bool {
    match expr {
        Expression::Aliased(aliased) => cannot_fail_value(&aliased.expression),
        Expression::Identifier(_)
        | Expression::QualifiedIdentifier(_)
        | Expression::Column(_)
        | Expression::IntegerLiteral(_)
        | Expression::FloatLiteral(_)
        | Expression::StringLiteral(_)
        | Expression::BooleanLiteral(_)
        | Expression::NullLiteral(_)
        | Expression::Parameter(_)
        | Expression::Star(_)
        | Expression::QualifiedStar(_) => true,
        _ => false,
    }
}

/// Whether every name in `expr`, at any depth the statement's name check
/// reaches, reads a column of `names`
fn names_bound(names: &CompileContext<'_>, expr: &Expression) -> bool {
    match names.reference(expr) {
        Some(reference) => matches!(reference, super::expression::Reference::Column(_)),
        None => expr
            .try_for_each_child(&mut |child| names_bound(names, child).then_some(()).ok_or(()))
            .is_ok(),
    }
}

/// The values a NATURAL or USING join adds to each joined row: per full join
/// pair (left, right) its left value unless NULL, else its right one, then
/// the value at each place in `appended`
#[derive(Clone, Copy, Default)]
struct MergedValues<'a> {
    coalesced: &'a [(usize, usize)],
    appended: &'a [usize],
}

impl MergedValues<'_> {
    fn push_onto(&self, row: &mut Row) {
        for &(left, right) in self.coalesced {
            let value = match row.get(left) {
                Some(value) if !value.is_null() => value.clone(),
                _ => row.get(right).cloned().unwrap_or_else(Value::null_unknown),
            };
            row.push(value);
        }
        for &read in self.appended {
            let value = row.get(read).cloned().unwrap_or_else(Value::null_unknown);
            row.push(value);
        }
    }

    fn is_empty(&self) -> bool {
        self.coalesced.is_empty() && self.appended.is_empty()
    }
}

/// A join's rows as the join makes them, with the values `merged` adds,
/// those `where_` passes, asking its subqueries through `site`, read a part
/// at a time as an aggregation reads them, each charged against the deadline
struct JoinedRows<'r, 'p> {
    stream: JoinStream<'r>,
    where_: Option<JoinedWhere<'r, 'p>>,
    site: Option<&'r dyn SubqueryExecutor>,
    ctx: &'r ExecutionContext,
    merged: MergedValues<'r>,
    row: Option<Row>,
    /// The run told the joined rows its WHERE asks, before its first ask
    counted: Option<&'r super::prepared_select::PreparedRunner<'p>>,
    /// The passed rows of the part read last, as `next_row` hands them out
    pending: Option<crate::core::row_vec::RowVecIter>,
    more: bool,
}

impl<'r, 'p> JoinedRows<'r, 'p> {
    fn new(
        stream: JoinStream<'r>,
        (where_, site): (
            Option<JoinedWhere<'r, 'p>>,
            Option<&'r dyn SubqueryExecutor>,
        ),
        ctx: &'r ExecutionContext,
    ) -> Self {
        Self {
            stream,
            where_,
            site,
            ctx,
            merged: MergedValues::default(),
            row: None,
            counted: None,
            pending: None,
            more: true,
        }
    }

    fn merging(mut self, merged: MergedValues<'r>) -> Self {
        self.merged = merged;
        self
    }

    /// Tells the blocks its WHERE asks the joined rows before the first ask,
    /// as the gathered path does: their number when the join ends within a
    /// part, else none, which builds a keyed set rather than probing per row
    fn counting(mut self) -> Self {
        self.counted = self.where_.as_ref().and_then(JoinedWhere::asking);
        self
    }

    /// Into the empty `part`, the next part of joined rows the join fills,
    /// with the values `merged` adds, those the WHERE passes, each asked
    /// charged against the deadline; false once every row was made. The
    /// first part tells the counted run how many rows its WHERE asks
    fn fill_passed(&mut self, part: &mut RowVec) -> Result<bool> {
        let more = self.stream.fill(part, join_part_rows(), self.ctx)?;
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::join_part_held(part.len());
        if let Some(run) = self.counted.take() {
            run.ask_rows((!more).then_some(part.len()));
        }
        if !self.merged.is_empty() {
            for (_, row) in part.iter_mut() {
                self.merged.push_onto(row);
            }
        }
        if let Some(where_) = self.where_.as_mut() {
            let (ctx, site) = (self.ctx, self.site);
            let mut failed = None;
            part.retain(|(_, row)| {
                if failed.is_some() {
                    return false;
                }
                let asked = ctx.charge(DeadlineSite::JoinedRows, 1);
                asked
                    .and_then(|()| where_.matches(row, site))
                    .unwrap_or_else(|e| {
                        failed = Some(e);
                        false
                    })
            });
            if let Some(e) = failed {
                return Err(e);
            }
        }
        Ok(more)
    }
}

impl RowSource for JoinedRows<'_, '_> {
    fn next_row(&mut self) -> Result<Option<&Row>> {
        loop {
            if let Some((_, row)) = self.pending.as_mut().and_then(Iterator::next) {
                // The aggregation asks each row as it is handed out, so a
                // deadline passed while asking one stops the next
                self.ctx.charge(DeadlineSite::JoinedRows, 1)?;
                self.row = Some(row);
                return Ok(self.row.as_ref());
            }
            if !self.more {
                self.pending = None;
                return Ok(None);
            }
            let mut part = RowVec::new();
            self.more = self.fill_passed(&mut part)?;
            self.pending = Some(part.into_iter());
        }
    }

    fn held(mut self) -> Result<RowVec> {
        let mut rows = RowVec::new();
        let mut part = RowVec::new();
        loop {
            part.clear();
            let more = self.fill_passed(&mut part)?;
            rows.append(&mut part);
            if !more {
                return Ok(rows);
            }
        }
    }

    fn each_part(mut self, run: &mut PartRun<'_>) -> Result<()> {
        let mut part = RowVec::new();
        loop {
            part.clear();
            let more = self.fill_passed(&mut part)?;
            if !part.is_empty() {
                run(&part)?;
            }
            if !more {
                return Ok(());
            }
        }
    }
}

/// How a joined statement reaching the grouped family reads its joined rows
enum FamilyParts {
    /// Outside the family's reach, in parts as any aggregate
    Outside,
    /// Gathered, as the family runs over held rows
    Gathered,
    /// In parts when its grouped blocks, held with the plan, can run, over
    /// the joined rows' names as the gathered family reads them, when a merge
    /// names them otherwise
    Blocks(
        Arc<Option<super::prepared_select::PreparedGrouped>>,
        Option<Arc<Vec<String>>>,
    ),
}

impl FamilyParts {
    fn in_parts(&self) -> bool {
        match self {
            Self::Outside => true,
            Self::Gathered => false,
            Self::Blocks(held, _) => held.is_some(),
        }
    }

    /// The grouped blocks, and the names they read when a merge renames them
    fn held(
        &self,
    ) -> (
        Option<&super::prepared_select::PreparedGrouped>,
        Option<&[String]>,
    ) {
        match self {
            Self::Blocks(held, names) => (held.as_ref().as_ref(), names.as_deref().map(|n| &n[..])),
            _ => (None, None),
        }
    }
}

/// A semantic cache answer and its output columns
type CachedAnswer = (Box<dyn QueryResult>, CompactArc<Vec<String>>);

/// What a semantic cache lookup before a statement's view came to
pub(crate) enum EarlySemantic {
    /// The statement's whole answer
    Hit(Box<dyn QueryResult>),
    /// A miss, which the statement's scan takes over
    Miss(SemanticMiss),
    /// Not a statement the lookup can answer alone
    NotTried,
}

/// An answer read ahead for the semantic cache
pub(crate) enum ReadAhead {
    /// The whole answer, within the cache's rows per entry
    Fits(RowVec),
    /// A longer answer: the rows read, then the rest of the same result
    Over(Box<dyn QueryResult>),
}

use super::aggregation::{FeedInput, PartRun, RowSource};
use super::context::{ExecutionContext, SemanticMiss, StatementSnapshot};
use super::expr_key::ExprKey;
use super::expression::SubqueryExecutor;
use super::expression::{
    CompileContext, CompileError, ExecuteContext, ExprCompiler, ExprVM, JoinFilter, RowFilter,
    SharedProgram,
};
use super::hash_table::{computed_read, JoinHashTable};
use super::index_optimizer::IN_CANDIDATE_CAP;
use super::join_executor::{
    join_part_rows, JoinExecutor, JoinPath, JoinRows, JoinStream, LimitPlan, StatementRun,
    StreamingJoinRequest,
};
use super::operator::{Operator, QueryResultOperator};
use super::operators::hash_join::JoinType as OperatorJoinType;
use super::operators::index_nested_loop::{
    BatchIndexNestedLoopJoinOperator, IndexLookupStrategy, IndexNestedLoopJoinOperator,
    EQUALITY_CANDIDATE_CAP,
};
use super::operators::BloomFilterOperator;
use super::planned_join::{pick_index_join_side, JoinShape};
use super::prepared_join::{
    BuiltPrograms, JoinFilters, JoinProgramKey, JoinSide, JoinSides, PreparedJoin, WhereSite,
};
use super::prepared_select::{
    ambiguous_column, joined_aliases, mentions_subquery, set_operation_key_column,
    set_operation_key_item, Bound, JoinBlocks, OutOfFamily, PreparedProjection,
};
use super::pushdown;
use super::query_cache::{CachedPlanRef, CompiledExecution, NestedPlan};
use super::query_classification::{get_classification, QueryClassification};
use super::result::{
    AliasedResult, DistinctOnResult, DistinctResult, ExecResult, ExecutorResult, FilteredResult,
    LimitedResult, NarrowedResult, OrderLimitPath, OrderedResult, PrefixedResult, ProjectedResult,
    RadixOrderSpec, TopNResult,
};
use super::row_count::{row_counts, rows_needed, static_row_counts, RowCounts};
use super::utils::compute_join_projection;
use super::utils::{
    add_table_qualifier, bare_name, build_column_index_map, by_qualifier, collect_table_qualifiers,
    collect_unqualified_columns, column_kinds, combine_predicates_with_and, dummy_token, eq_folded,
    eq_folded_qualified, eq_names, expression_contains_aggregate, extract_and_conditions,
    extract_base_column_name, extract_join_keys_and_residual, find_sole_column,
    flatten_and_predicates, flip_operator, for_each_qualified_star_column,
    get_table_alias_from_expr, index_join_residual, infix_to_operator, item_name,
    may_key_on_expressions, needed_columns, order_by_names_an_alias, qualified, qualified_index,
    shown_name, split_qualified, strip_table_qualifier, substitute_filter_column, takes_join_key,
    visit_column_refs, where_without_aggregates,
};
use super::volatility::{expression_volatility, statement_constant};
use super::window::WindowOutput;
use super::Executor;
use crate::common::deadline::{Deadline, DeadlineSite};
use crate::functions::{global_registry, FunctionRegistry, Volatility};
use crate::optimizer::bloom::BloomFilterBuilder;
use crate::planner::join::{IndexProbe, LimitHash};
use crate::storage::volume::side_index::{resolve_known, Domain, Resolved};

/// A table function's rows as a result: each made when it is read, into
/// the row the one before it left, and charged against the deadline
pub(super) struct FunctionRows {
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
    fn new(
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
                crate::test_failpoints::tvf_rows_generated(usize::from(made));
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

/// The layout an ORDER BY or DISTINCT ON projection produces
pub(super) struct OrderByProjection<'e> {
    pub(super) col_index_map_lower: StringMap<usize>,
    /// The column each SELECT expression reads, when it is a plain column
    pub(super) select_column_indices: Vec<Option<usize>>,
    pub(super) extra_order_indices: Vec<usize>,
    pub(super) computed_order_by: Vec<&'e Expression>,
    pub(super) computed_distinct_on: Vec<&'e Expression>,
    pub(super) extra_names: Vec<String>,
    /// The source of each appended column, in the order of `extra_names`
    pub(super) extra_sources: Vec<ColumnSource>,
}

/// A later outer chunk continues the first only as a bounded fetch of the
/// same source in the same layout: a table function has no layout and
/// continues as itself, a table moved to another layout or name does not
fn same_outer_source(
    outer: &Expression,
    first: Option<LayoutToken>,
    now: Option<LayoutToken>,
    bounded: bool,
) -> Result<()> {
    if bounded && now == first {
        return Ok(());
    }
    Err(Error::SchemaChanged {
        table: super::explain::extract_table_name(outer).unwrap_or_default(),
    })
}

/// The next left chunk of a GROUP BY + LIMIT join after `fetched` rows gave
/// `found` of the `want` groups: twice what the rate so far needs, from 32
/// rows up to three times those fetched
fn next_left_chunk(fetched: usize, found: usize, want: usize) -> usize {
    let missing = want.saturating_sub(found);
    let estimate = match found {
        0 => usize::MAX,
        _ => ((missing as f64 * fetched as f64 / found as f64) * 2.0).ceil() as usize,
    };
    estimate.clamp(32, fetched.saturating_mul(3).max(32))
}

/// The CTE names that hide tables of the same name for a join's sides: the
/// ones execution registered, or the ones EXPLAIN reads off the WITH
#[derive(Clone, Copy)]
pub(crate) enum CteNames<'a> {
    Context(&'a ExecutionContext),
    Listed(&'a [String]),
}

impl CteNames<'_> {
    pub(super) fn hides(self, name_lower: &str) -> bool {
        match self {
            CteNames::Context(ctx) => ctx.get_cte_by_lower(name_lower).is_some(),
            CteNames::Listed(names) => names.iter().any(|name| name == name_lower),
        }
    }
}

/// The joined rows of `all_columns`, each NATURAL or USING pair shown once:
/// `excluded` holds each pair's right column and `renames` its left one's
/// place, the column its merged column reads and its bare name. A SELECT *
/// drops the right column and shows the merged one bare in the left one's
/// place; an explicit select list finds the merged one by its bare name too,
/// as a column of its own beside the qualified ones, so `a`, `x.a` and
/// `x.*` all see it
fn merged_columns(
    stmt: &SelectStatement,
    all_columns: &[String],
    filtered_rows: RowVec,
    (excluded_column_indices, join_col_renames): (&[usize], &[(usize, usize, String)]),
) -> (Vec<String>, RowVec) {
    if excluded_column_indices.is_empty() && join_col_renames.is_empty() {
        return (all_columns.to_vec(), filtered_rows);
    }
    // Check if SELECT * is used (need to deduplicate columns)
    let has_star = stmt
        .columns
        .iter()
        .any(|c| matches!(c, Expression::Star(_)));

    if has_star {
        // Create a set for O(1) lookup
        let excluded_set: KeySet<usize> = excluded_column_indices.iter().copied().collect();

        // Create rename map for join columns
        let rename_map: KeyMap<usize, (usize, &String)> = join_col_renames
            .iter()
            .map(|(place, read, name)| (*place, (*read, name)))
            .collect();

        // Build list of indices to keep (all except excluded)
        let kept_indices: Vec<usize> = (0..all_columns.len())
            .filter(|i| !excluded_set.contains(i))
            .collect();

        // Filter columns and apply renames for join columns
        let filtered_columns: Vec<String> = kept_indices
            .iter()
            .map(|&i| {
                if let Some((_, base_name)) = rename_map.get(&i) {
                    // Use unqualified name for join columns per SQL standard
                    (*base_name).clone()
                } else {
                    all_columns[i].clone()
                }
            })
            .collect();
        // A merged column shows the column it reads
        let read_indices: Vec<usize> = kept_indices
            .iter()
            .map(|i| rename_map.get(i).map_or(*i, |(read, _)| *read))
            .collect();

        // Filter row values using clone_subset, preserving row IDs
        let filtered_rows: RowVec = filtered_rows
            .into_iter()
            .map(|(row_id, row)| (row_id, row.clone_subset(&read_indices)))
            .collect();

        (filtered_columns, filtered_rows)
    } else {
        let mut columns = all_columns.to_vec();
        let mut rows = filtered_rows;
        let appended = appended_merges(all_columns, join_col_renames);
        columns.extend(appended.clone().map(|(_, _, name)| name.clone()));
        let reads: Vec<usize> = appended.map(|(_, read, _)| *read).collect();
        let merged = MergedValues {
            coalesced: &[],
            appended: &reads,
        };
        for (_, row) in rows.iter_mut() {
            merged.push_onto(row);
        }
        (columns, rows)
    }
}

/// The merges of `join_col_renames` a select list without a star reads as
/// a column of its own, at the end; a full join's merged column is its own,
/// named bare already
fn appended_merges<'a>(
    all_columns: &'a [String],
    join_col_renames: &'a [(usize, usize, String)],
) -> impl Iterator<Item = &'a (usize, usize, String)> + Clone {
    join_col_renames
        .iter()
        .filter(|(_, read, name)| all_columns[*read] != *name)
}

/// `named`, the names of joined rows holding each of the pairs `merges`
/// apart, renamed in place: the column each pair's merged column reads
/// bare, as the one a bare name reads; the other, when no qualifier names
/// it, takes a name no reference spells, as only that merged column answers
/// its name. A column a later merge reads through as its other column
/// keeps its name: a table's column keeps its qualifier
fn merged_names(mut named: Vec<String>, merges: &[(usize, usize, usize)]) -> Vec<String> {
    if merges.is_empty() {
        return named;
    }
    // Each pair's other column, one bit a column up to the last pair column;
    // a merge's pairs read the columns of the merges under it, so a column
    // read and also another pair's other column is one a later merge reads
    // through. A full join's merged column, past the pairs, is no other
    let last = merges.iter().map(|&(left, right, _)| left.max(right));
    let mut others: smallvec::SmallVec<[u64; 4]> =
        smallvec::smallvec![0; last.max().unwrap_or(0) / 64 + 1];
    for &(left, right, read) in merges {
        for other in [left, right].into_iter().filter(|&at| at != read) {
            others[other / 64] |= 1 << (other % 64);
        }
    }
    let passed = |at: usize| {
        others
            .get(at / 64)
            .is_some_and(|bits| bits & (1 << (at % 64)) != 0)
    };
    for &(left, right, read) in merges {
        if !passed(read) {
            // Its name less the qualifier, in place
            let cut = named[read].len() - bare_name(&named[read]).len();
            named[read].replace_range(..cut, "");
        }
        for other in [left, right].into_iter().filter(|&at| at != read) {
            if split_qualified(&named[other]).is_none() {
                named[other] = format!("\u{0}merged#{other}");
            }
        }
    }
    named
}

/// Into `excluded` and `renames`, as [`merged_columns`] takes them, the pairs
/// `held`'s joined sides merge, which the blocks read apart, over `columns`,
/// for `stmt`'s star or a qualified star; the left columns a clause names
/// bare otherwise, to name bare in place. A column already named is named once
fn side_pairs(
    stmt: &SelectStatement,
    held: &JoinBlocks,
    columns: &[String],
    (excluded, renames): (&mut Vec<usize>, &mut Vec<(usize, usize, String)>),
) -> Vec<(usize, String)> {
    let star = stmt
        .columns
        .iter()
        .any(|c| matches!(c, Expression::Star(_)));
    let qualified_star = stmt
        .columns
        .iter()
        .any(|c| matches!(c, Expression::QualifiedStar(_)));
    let mut in_place: Vec<(usize, String)> = Vec::new();
    for (left, right, slot) in held.side_merges() {
        if star {
            excluded.push(right);
            // A full join's merged column shows in its left column's place
            if slot != left && slot != right {
                excluded.push(slot);
            }
        }
        // A merge over another reads the column at the end of their chain,
        // named once there, the outer join's merge included
        let read = held.side_merged_at(left);
        let name = bare_name(&columns[left]);
        let named = renames
            .iter()
            .any(|(place, at, _)| held.side_merged_at(*place) == read || *at == read)
            || in_place.iter().any(|(at, _)| *at == read);
        if named || !(star || names_bare(stmt, name)) {
            continue;
        }
        match star || qualified_star {
            true => renames.push((left, read, name.to_string())),
            false => in_place.push((read, name.to_string())),
        }
    }
    in_place
}

/// `columns` and `rows`, joined rows of a join path that does not run
/// [`merged_columns`] itself, with the pairs of `held`'s joined sides shown
/// as the join's own are; as they are without `held`
fn merged_side_rows(
    stmt: &SelectStatement,
    held: Option<&JoinBlocks>,
    columns: Vec<String>,
    rows: RowVec,
) -> (Vec<String>, RowVec) {
    let Some(held) = held else {
        return (columns, rows);
    };
    let (mut excluded, mut renames) = (Vec::new(), Vec::new());
    let in_place = side_pairs(stmt, held, &columns, (&mut excluded, &mut renames));
    let (mut columns, rows) = match excluded.is_empty() && renames.is_empty() {
        true => (columns, rows),
        false => merged_columns(stmt, &columns, rows, (&excluded, &renames)),
    };
    for (at, name) in in_place {
        columns[at] = name;
    }
    (columns, rows)
}

/// Whether a clause of `stmt` the projection, grouping or sort reads by name
/// names `name` bare, or reads more than its names say
fn names_bare(stmt: &SelectStatement, name: &str) -> bool {
    if !stmt.window_defs.is_empty() {
        return true;
    }
    let mut named = false;
    let clauses = stmt
        .columns
        .iter()
        .chain(&stmt.group_by.columns)
        .chain(stmt.having.as_deref())
        .chain(stmt.order_by.iter().map(|ob| &ob.expression))
        .chain(&stmt.distinct_on);
    for clause in clauses {
        let read_all = visit_column_refs(clause, &mut |column| {
            if let Expression::Identifier(id) = column {
                named |= eq_folded(name, &id.value_lower);
            }
        });
        if !read_all || named {
            return true;
        }
    }
    false
}

/// Each column a join merges: its place, the column it reads, its bare name
type MergedRenames = Vec<(usize, usize, String)>;

/// The pairs a join merges, each its left and right column in the joined row
/// and the one its merged column reads, past the row for a full join's
type MergedPairs = Vec<(usize, usize, usize)>;

/// The equalities a NATURAL join or a USING list makes of the sides'
/// columns, each spelled by `column(right, index)`, the columns SELECT *
/// leaves out, each merged column's place, the column it reads and its
/// unqualified name, and the pairs; none for any other join
fn natural_join_condition(
    join_type: &str,
    join_source: &JoinTableSource,
    left_columns: &[String],
    right_columns: &[String],
    column: impl Fn(bool, usize) -> Expression,
) -> (Option<Expression>, Vec<usize>, MergedRenames, MergedPairs) {
    if !join_type.contains("NATURAL") && join_source.using_columns.is_empty() {
        return (None, Vec::new(), Vec::new(), Vec::new());
    }
    // Find common columns between left and right tables
    // For this, we extract the base column name (without table qualifier)
    let left_base_cols: Vec<(usize, String)> = left_columns
        .iter()
        .enumerate()
        .map(|(i, c)| (i, extract_base_column_name(c)))
        .collect();

    let right_base_cols: Vec<(usize, String)> = right_columns
        .iter()
        .enumerate()
        .map(|(i, c)| (i, extract_base_column_name(c)))
        .collect();

    // Determine which columns to match
    // For NATURAL JOIN: all common columns
    // For USING clause: only specified columns
    let using_col_names: Vec<String> = join_source
        .using_columns
        .iter()
        .map(|c| c.value_lower.to_string())
        .collect();

    // Find matching column pairs and track excluded right-side columns
    // Also track left columns to rename to unqualified names per SQL standard
    let mut conditions: Vec<Expression> = Vec::new();
    let mut excluded_right_indices: Vec<usize> = Vec::new();
    let mut join_column_renames: Vec<(usize, usize, String)> = Vec::new();

    // Each name the join merges is one column of each side: the one named
    // bare, a side that is a join's merged column, else its first of that name
    let side_column = |columns: &[String], base: &[(usize, String)], name: &str| {
        let bare = columns
            .iter()
            .position(|c| split_qualified(c).is_none() && extract_base_column_name(c) == name);
        bare.or_else(|| base.iter().find(|(_, b)| b == name).map(|(at, _)| *at))
    };
    // The names it merges in the order its scope takes them: the USING
    // list's, else the left side's columns'
    let names: Vec<&str> = match using_col_names.is_empty() {
        true => left_base_cols.iter().map(|(_, b)| b.as_str()).collect(),
        false => using_col_names.iter().map(String::as_str).collect(),
    };
    let width = left_columns.len() + right_columns.len();
    let mut pairs: MergedPairs = Vec::new();
    for left_base in names {
        if join_column_renames
            .iter()
            .any(|(_, _, name)| name.as_str() == left_base)
        {
            continue;
        }
        let (Some(left_idx), Some(right_idx), Some(&(left_place, _))) = (
            side_column(left_columns, &left_base_cols, left_base),
            side_column(right_columns, &right_base_cols, left_base),
            left_base_cols.iter().find(|(_, b)| b.as_str() == left_base),
        ) else {
            continue;
        };

        // Track right-side columns to exclude from SELECT *
        // The index in all_columns is left_columns.len() + right_idx
        let right_at = left_columns.len() + right_idx;
        excluded_right_indices.push(right_at);
        // The merged column, in the left side's first column's place, under
        // its bare name; a full join's past the joined row, which no star shows
        let past = width + pairs.iter().filter(|p| p.2 >= width).count();
        let read = super::prepared_select::merged_slot(join_type, left_idx, right_at, past);
        if read == past {
            excluded_right_indices.push(read);
        }
        pairs.push((left_idx, right_at, read));
        join_column_renames.push((left_place, read, left_base.to_string()));

        // Create equality condition: left_col = right_col
        conditions.push(Expression::Infix(InfixExpression::new(
            Token::new(TokenType::Operator, "=", Position::default()),
            Box::new(column(false, left_idx)),
            "=".to_string(),
            Box::new(column(true, right_idx)),
        )));
    }

    match combine_predicates_with_and(conditions) {
        None => (None, Vec::new(), Vec::new(), Vec::new()),
        combined => (combined, excluded_right_indices, join_column_renames, pairs),
    }
}

/// A join side as its WHERE is split over it: one source by its name, with
/// its columns when they are known, or a joined side by the name and the
/// columns of each table it joins
#[derive(Clone, Copy)]
pub(crate) enum SplitSide<'a> {
    Source(Option<&'a str>, Option<&'a Schema>),
    Joined(&'a [super::prepared_join::SideLeaf]),
}

impl<'a> SplitSide<'a> {
    /// `side` as the blocks read it, `alias` its name when it is one source
    pub(crate) fn of(alias: Option<&'a str>, side: &'a JoinSide) -> Self {
        match side.leaves.as_slice() {
            [(_, schema, _)] => SplitSide::Source(alias, Some(schema)),
            leaves => SplitSide::Joined(leaves),
        }
    }

    /// Both sides of a join: as `sides` reads them when known, else each by
    /// its name, with its columns when it is a base table
    pub(crate) fn both(
        sides: Option<&'a JoinSides>,
        aliases: [Option<&'a str>; 2],
        schemas: [Option<&'a Schema>; 2],
    ) -> [Self; 2] {
        match sides {
            Some([left, right]) => [
                SplitSide::of(aliases[0], left),
                SplitSide::of(aliases[1], right),
            ],
            None => [
                SplitSide::Source(aliases[0], schemas[0]),
                SplitSide::Source(aliases[1], schemas[1]),
            ],
        }
    }

    fn named(&self) -> bool {
        !matches!(self, SplitSide::Source(None, _))
    }

    /// Whether `qualifier`, lowercase, names a table of the side
    fn qualified_by(&self, qualifier: &str) -> bool {
        let names = |name: &str| {
            name.chars()
                .flat_map(char::to_lowercase)
                .eq(qualifier.chars())
        };
        match self {
            SplitSide::Source(alias, _) => alias.is_some_and(names),
            SplitSide::Joined(leaves) => {
                (leaves.iter()).any(|(name, _, _)| name.as_deref().is_some_and(names))
            }
        }
    }

    /// Whether the side has a column `name`; None when its columns are not
    /// known
    fn has_column(&self, name: &str) -> Option<bool> {
        match self {
            SplitSide::Source(_, schema) => schema.map(|s| s.has_column(name)),
            SplitSide::Joined(leaves) => Some(leaves.iter().any(|(_, s, _)| s.has_column(name))),
        }
    }

    /// A filter pushed to the side as its read takes it: one source reads
    /// its columns by their bare names, a joined side by its tables'
    fn pushed(&self, filter: &Expression) -> Expression {
        match self {
            SplitSide::Source(Some(alias), _) => strip_table_qualifier(filter, alias),
            _ => filter.clone(),
        }
    }
}

/// A join's WHERE split as execution pushes it: a filter for each side it
/// may narrow, never the side an outer join pads with NULLs, and the rest,
/// asked of the joined rows
pub(crate) fn split_join_where(
    where_clause: &Expression,
    [left, right]: [SplitSide<'_>; 2],
    join_type: &str,
) -> (Option<Expression>, Option<Expression>, Option<Expression>) {
    if !left.named() || !right.named() {
        return (None, None, Some(where_clause.clone()));
    }
    let (l, r, c) = partition_where_for_join(where_clause, [left, right]);

    // For OUTER JOINs, we can't push filters to the NULL-padded side
    // because rows that don't match need to appear with NULLs
    let can_push_left = !join_type.contains("RIGHT") && !join_type.contains("FULL");
    let can_push_right = !join_type.contains("LEFT") && !join_type.contains("FULL");

    let safe_left = if can_push_left {
        l.as_ref().map(|f| left.pushed(f))
    } else {
        None
    };

    let safe_right = if can_push_right {
        r.as_ref().map(|f| right.pushed(f))
    } else {
        None
    };

    // Any filters we couldn't push need to be applied post-join
    // If we pushed a filter, don't include it in remaining; otherwise include it
    let unpushed_left = if !can_push_left { l } else { None };
    let unpushed_right = if !can_push_right { r } else { None };

    let remaining = match (unpushed_left, unpushed_right, c) {
        (Some(l), Some(r), Some(c)) => combine_predicates_with_and(vec![l, r, c]),
        (Some(l), Some(r), None) => combine_predicates_with_and(vec![l, r]),
        (Some(l), None, Some(c)) => combine_predicates_with_and(vec![l, c]),
        (None, Some(r), Some(c)) => combine_predicates_with_and(vec![r, c]),
        (Some(l), None, None) => Some(l),
        (None, Some(r), None) => Some(r),
        (None, None, c) => c,
    };

    (safe_left, safe_right, remaining)
}

/// The input column a SELECT item names, its alias set aside: a bare name,
/// or a qualified one by its full name and then its bare one; the error for
/// a name no column has; None for any other expression
fn select_column(expr: &Expression, col_index_map: &StringMap<usize>) -> Option<Result<usize>> {
    match unaliased_item(expr) {
        Expression::Identifier(id) => Some(
            col_index_map
                .get(id.value_lower.as_str())
                .copied()
                .ok_or_else(|| Error::ColumnNotFound(id.value.to_string())),
        ),
        Expression::QualifiedIdentifier(qid) => Some(
            qualified_index(
                col_index_map,
                &qid.qualifier.value_lower,
                &qid.name.value_lower,
            )
            .ok_or_else(|| {
                Error::ColumnNotFound(format!("{}.{}", qid.qualifier.value, qid.name.value))
            }),
        ),
        _ => None,
    }
}

/// How a SELECT list without correlated subqueries projects its input rows
#[derive(Debug)]
enum SelectProjection {
    /// The rows are their own projection
    Whole,
    /// The columns at these positions, cloned
    Subset(Vec<usize>),
    /// The columns at these positions, moved; none appears twice
    Take(Vec<usize>),
}

/// What a projection keeping ORDER BY and DISTINCT ON values reads per row
#[derive(Debug)]
enum OrderedProjection {
    /// Columns only: the SELECT list's, every one a column, then the extra ORDER BY ones
    Columns {
        select: Vec<Option<usize>>,
        extra: Vec<usize>,
    },
    /// Each output value's source; a failed compile is raised by the first row
    Items(Vec<Result<ItemSource>>),
}

/// A join statement's output over joined rows of one layout: how each row
/// is projected, the output column names, and where each comes from
#[derive(Debug)]
pub(crate) struct JoinOutput {
    projection: JoinProjection,
    columns: CompactArc<Vec<String>>,
    layout: Option<CompactArc<OutputLayout>>,
    /// The columns shown, when ORDER BY keys follow a star's
    visible: Option<usize>,
}

#[derive(Debug)]
enum OutputProjection {
    Select(SelectProjection),
    /// Keeps the ORDER BY and DISTINCT ON values the SELECT list leaves out
    Ordered(OrderedProjection),
}

#[derive(Debug)]
enum JoinProjection {
    General(OutputProjection),
    /// A SELECT list or ORDER BY holding subqueries the statement's blocks run
    Prepared(PreparedProjection),
}

/// Where one projected value comes from: a column of the input row, or a
/// program compiled once for the statement
#[derive(Debug, Clone)]
enum ItemSource {
    Column(usize),
    Program(SharedProgram),
}

/// `items` with each program `program_of` finds bound to `params`, None
/// when none binds: a plan may be held, so each run binds its own copy.
/// Out of line, so the row loop after it compiles as it would without it
#[inline(never)]
fn bound_items<T: Clone>(
    items: &[T],
    params: &[Value],
    program_of: impl Fn(&T) -> Option<&SharedProgram>,
    with_program: impl Fn(SharedProgram) -> T,
) -> Option<Vec<T>> {
    let mut bound: Option<Vec<T>> = None;
    for (at, item) in items.iter().enumerate() {
        if let Some(program) = program_of(item).and_then(|program| program.bind(params)) {
            bound.get_or_insert_with(|| items.to_vec())[at] =
                with_program(CompactArc::new(program));
        }
    }
    bound
}

/// Where a projection puts the rows it builds
trait RowSink {
    /// Room for a row of `width` values
    fn storage(&mut self, width: usize) -> CompactVec<Value>;
    fn put(&mut self, id: i64, row: Row);
}

impl RowSink for RowVec {
    #[inline]
    fn storage(&mut self, width: usize) -> CompactVec<Value> {
        CompactVec::with_capacity(width)
    }

    #[inline]
    fn put(&mut self, id: i64, row: Row) {
        self.push((id, row));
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

/// Whether `id` is the alias of a SELECT item of `stmt`
fn select_alias(stmt: &SelectStatement, id: &Identifier) -> bool {
    (stmt.columns.iter())
        .any(|item| matches!(item, Expression::Aliased(a) if a.alias.value_lower == id.value_lower))
}

/// A SELECT item without its aliases
fn unaliased_item(mut expr: &Expression) -> &Expression {
    while let Expression::Aliased(aliased) = expr {
        expr = &aliased.expression;
    }
    expr
}

fn is_star_item(expr: &Expression) -> bool {
    matches!(expr, Expression::Star(_) | Expression::QualifiedStar(_))
}

/// Whether `each` holds for one of a WHERE's AND terms that is a statement
/// constant over the functions of `registry`, so no column reads as the
/// text of its name; asked in order
pub(crate) fn any_constant_term<'e>(
    expr: &'e Expression,
    registry: &FunctionRegistry,
    each: &mut impl FnMut(&'e Expression) -> bool,
) -> bool {
    if let Expression::Infix(infix) = expr
        && infix.op_type == InfixOperator::And
    {
        return any_constant_term(&infix.left, registry, each)
            || any_constant_term(&infix.right, registry, each);
    }
    statement_constant(expr, registry) && each(expr)
}

/// Whether one of a WHERE's AND terms is a statement constant: only such a
/// WHERE can be [`true_for_no_row`]
pub(crate) fn has_constant_term(expr: &Expression, registry: &FunctionRegistry) -> bool {
    any_constant_term(expr, registry, &mut |_| true)
}

/// Whether a WHERE `expr` keeps no row: one of its constant AND terms
/// evaluates to false or NULL with the functions of `registry`
pub(crate) fn true_for_no_row(
    expr: &Expression,
    ctx: &ExecutionContext,
    registry: &FunctionRegistry,
) -> bool {
    any_constant_term(expr, registry, &mut |term| {
        matches!(
            super::expression::evaluate_once_in(term, Some(ctx), registry),
            Ok(Value::Boolean(false) | Value::Null(_))
        )
    })
}

/// Partition WHERE clause predicates for JOIN filter pushdown.
/// Returns (left_filter, right_filter, cross_table_filter).
/// - left_filter: predicates referencing only left table
/// - right_filter: predicates referencing only right table
/// - cross_table_filter: predicates referencing both tables (must be applied post-join)
///
/// An unqualified column belongs to a side only when both sides' columns
/// are known and only that one has it; otherwise its predicate stays post-join
fn partition_where_for_join(
    where_clause: &Expression,
    [left, right]: [SplitSide<'_>; 2],
) -> (Option<Expression>, Option<Expression>, Option<Expression>) {
    // Collect AND-ed predicates
    let predicates = flatten_and_predicates(where_clause);

    let mut left_preds = Vec::new();
    let mut right_preds = Vec::new();
    let mut cross_preds = Vec::new();

    for pred in predicates {
        let qualifiers = collect_table_qualifiers(&pred);
        let mut unqualified = KeySet::default();
        collect_unqualified_columns(&pred, &mut unqualified);

        let mut refs_left = qualifiers.iter().any(|q| left.qualified_by(q));
        let mut refs_right = qualifiers.iter().any(|q| right.qualified_by(q));
        let mut unowned = false;
        for column in &unqualified {
            match (left.has_column(column), right.has_column(column)) {
                (Some(true), Some(false)) => refs_left = true,
                (Some(false), Some(true)) => refs_right = true,
                _ => unowned = true,
            }
        }

        // The qualifiers inside a subquery are not collected, so a correlated
        // one may read either side and is evaluated on the joined row, as is
        // a predicate that draws a new value for every row it is asked of
        if (refs_left && refs_right)
            || unowned
            || Executor::has_correlated_subqueries(&pred)
            || expression_volatility(&pred, global_registry()) == Volatility::PerCall
        {
            // References both tables - must be applied post-join
            cross_preds.push(pred);
        } else if refs_left {
            // Only references left table - push to left
            left_preds.push(pred);
        } else if refs_right {
            // Only references right table - push to right
            right_preds.push(pred);
        } else {
            // No table references (constants) - push to left arbitrarily
            left_preds.push(pred);
        }
    }

    (
        combine_predicates_with_and(left_preds),
        combine_predicates_with_and(right_preds),
        combine_predicates_with_and(cross_preds),
    )
}

/// The index join operator a statement's join runs on, for EXPLAIN
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum JoinIndexUse {
    None,
    /// `rows` marks a side the blocks read as rows, which no index probes
    Streaming {
        bounded: bool,
        rows: [bool; 2],
    },
    Grouped,
}

/// A GROUP BY + LIMIT join whose left side is fetched in a limited chunk
struct SemijoinReduction {
    cap: usize,
    want: usize,
    offset: usize,
    limit: usize,
    left_key_col: String,
    right_key_col: String,
}

/// The left chunk a reduction pass read: `read` of the `cap` rows it asked
/// for, the last of them, the layout it read them in and the groups the
/// statement wants; `moved` when a commit moved the rows passes before read
struct ReductionPass {
    cap: usize,
    read: usize,
    bounded: bool,
    last: Option<Row>,
    token: Option<LayoutToken>,
    want: usize,
    moved: bool,
}

impl ReductionPass {
    fn moved() -> Self {
        ReductionPass {
            cap: 0,
            read: 0,
            bounded: false,
            last: None,
            token: None,
            want: 0,
            moved: true,
        }
    }
}

/// The left chunk a GROUP BY + LIMIT join reads: `cap` rows after the
/// `offset` the chunks before it read, the last of which was `boundary`
struct LeftWindow {
    offset: usize,
    cap: usize,
    boundary: Option<Row>,
}

/// The most rows an outer side may hold for a join without a LIMIT to
/// narrow its inner side by the inner table's candidates
pub(super) const SMALL_OUTER_ROWS: usize = 1024;

/// Inner rows a table without sealed rows must hold per row of the largest
/// small outer before a small outer narrows it: a key read costs about what
/// its scan pays for 17 rows, 45 under a pushed filter
pub(super) const HOT_INNER_ROWS_PER_KEY: usize = 64;

/// A small outer side the join ran and handed on to the standard join
struct PreparedSide {
    rows: PreparedRows,
    columns: Vec<String>,
    /// The side is the join's right side
    is_right: bool,
}

/// A prepared side's rows: unread, read in part with the rest still in
/// its result, or held for more than one reader
enum PreparedRows {
    Unread(Box<dyn QueryResult>),
    Partial(Vec<Row>, Box<dyn QueryResult>),
    Shared(CompactArc<Vec<Row>>),
}

impl PreparedRows {
    /// The rows of `result` held when there are at most `SMALL_OUTER_ROWS`,
    /// else the result as far as it was read. A result that knows its length
    /// is taken whole or not at all; any other is read one row past the cap
    fn read_small(mut result: Box<dyn QueryResult>) -> Result<Self> {
        match result.exact_len() {
            Some(len) if len > SMALL_OUTER_ROWS => return Ok(PreparedRows::Unread(result)),
            Some(_) => {
                if let Some(rows) = result.try_into_arc_rows() {
                    return Ok(PreparedRows::Shared(rows));
                }
                return Ok(PreparedRows::Unread(result));
            }
            None => {}
        }
        let mut head = Vec::new();
        while head.len() <= SMALL_OUTER_ROWS && result.next() {
            head.push(result.take_row());
        }
        if let Some(error) = result.last_error() {
            return Err(error);
        }
        if head.len() <= SMALL_OUTER_ROWS {
            Ok(PreparedRows::Shared(CompactArc::new(head)))
        } else {
            Ok(PreparedRows::Partial(head, result))
        }
    }

    fn into_rows(self, deadline: Deadline) -> Result<CompactArc<Vec<Row>>> {
        match self {
            PreparedRows::Unread(result) => Executor::materialize_result_arc(result, deadline),
            PreparedRows::Partial(mut rows, mut rest) => {
                while rest.next() {
                    deadline.charge(DeadlineSite::Result, 1)?;
                    rows.push(rest.take_row());
                }
                if let Some(error) = rest.last_error() {
                    return Err(error);
                }
                Ok(CompactArc::new(rows))
            }
            PreparedRows::Shared(rows) => Ok(rows),
        }
    }
}

impl Executor {
    /// Multi-column ORDER BY comparator over precomputed sort keys, with
    /// NULLS FIRST/LAST semantics (default: NULLS LAST for ASC, FIRST for
    /// DESC)
    fn compare_by_sort_keys_impl(
        a_keys: &[Value],
        b_keys: &[Value],
        order_by: &[crate::parser::ast::OrderByExpression],
        num_order_cols: usize,
    ) -> Ordering {
        for (i, ob) in order_by.iter().take(num_order_cols).enumerate() {
            let cmp = crate::core::value::compare_order_key(
                a_keys.get(i),
                b_keys.get(i),
                ob.ascending,
                ob.nulls_first,
            );
            if cmp != Ordering::Equal {
                return cmp;
            }
        }
        Ordering::Equal
    }

    /// `ctx` with the snapshot a statement reading its LIMIT or OFFSET
    /// subqueries, or its CTEs before its prepared subqueries, reads; None in
    /// an explicit transaction, read through itself
    #[cold]
    #[inline(never)]
    fn with_counts_snapshot(&self, ctx: &ExecutionContext) -> Result<Option<ExecutionContext>> {
        let in_transaction = self.active_transaction.lock().is_some();
        if in_transaction {
            return Ok(None);
        }
        let snapshot = self.new_statement_snapshot(self.isolation_level(), ctx.statement_view())?;
        Ok(Some(ctx.with_statement_snapshot(snapshot)))
    }

    /// `ctx` with `stmt`'s LIMIT and OFFSET read once when one draws a new
    /// value per call and none holds a subquery, which is read after the
    /// statement's CTEs instead; None otherwise
    pub(crate) fn read_volatile_counts(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
    ) -> Result<Option<ExecutionContext>> {
        let counts = [stmt.limit.as_deref(), stmt.offset.as_deref()];
        let volatile = counts.into_iter().flatten().any(|count| {
            !matches!(
                count,
                Expression::IntegerLiteral(_) | Expression::Parameter(_)
            ) && expression_volatility(count, global_registry()) == Volatility::PerCall
        });
        if !volatile || counts.into_iter().flatten().any(Self::has_subqueries) {
            return Ok(None);
        }
        self.read_row_counts(stmt, ctx, None).map(Some)
    }

    /// `ctx` with the counts the subqueries of `stmt`'s LIMIT and OFFSET
    /// answer, read once before the statement reads a row, under its
    /// snapshot; their blocks are held in `stmt`'s plan `compiled`
    #[cold]
    #[inline(never)]
    fn read_row_counts(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        compiled: Option<&NestedPlan>,
    ) -> Result<ExecutionContext> {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::row_counts_read();
        let clauses = [
            (stmt.limit.as_deref(), "LIMIT"),
            (stmt.offset.as_deref(), "OFFSET"),
        ];
        let counts = clauses.iter().filter_map(|(count, _)| *count);
        // Counts without a subquery are evaluated as they are written
        if !counts.clone().any(Self::has_subqueries) {
            let mut read = smallvec::SmallVec::new();
            for (count, clause) in clauses {
                if let Some(count) = count {
                    read.push(super::context::ReadCount {
                        clause,
                        address: count as *const Expression as usize,
                        key: ExprKey::of(count),
                        count: super::row_count::row_count(count, ctx, clause)?,
                    });
                }
            }
            return Ok(ctx.with_read_counts(super::context::ReadCounts {
                depth: ctx.query_depth,
                counts: read,
            }));
        }
        if let Err(reason) = self.dml_family(None, counts) {
            return Err(Error::invalid_argument(format!(
                "a LIMIT or OFFSET subquery is not supported here: {reason}"
            )));
        }
        // A count is read before any row: its scope is a table without columns
        let slot = compiled.map(|plan| plan.counts(stmt));
        let values = clauses.map(|(count, _)| count.map_or(&[][..], std::slice::from_ref));
        let (prepared, tables) = self.open_prepared_dml(
            slot.map(|slot| slot.compiled.slot()),
            None,
            &super::prepared_select::NO_COLUMNS,
            &SmartString::default(),
            None,
            &[],
            &values,
            None,
            None,
            None,
            ctx,
        )?;
        let run = super::prepared_select::DmlRunner::new(self, &prepared, ctx, tables, 0)?;
        let mut vm = super::expression::ExprVM::new();
        let no_row = Row::new();
        let exec = run.context(&no_row);
        // A plan keeps the expressions' identities; only a statement run
        // without one hashes them here
        let keys = match slot {
            Some(slot) => slot.keys,
            None => clauses.map(|(count, _)| count.map(ExprKey::of)),
        };
        let mut counts = smallvec::SmallVec::new();
        for (((count, clause), key), programs) in clauses.iter().zip(keys).zip(run.values()) {
            if let (Some(count), Some(key), Some(Some(program))) = (count, key, programs.first()) {
                let value = vm.execute(program, &exec)?;
                counts.push(super::context::ReadCount {
                    clause,
                    address: *count as *const Expression as usize,
                    key,
                    count: super::row_count::count_of(value, clause)?,
                });
            }
        }
        drop(run);
        Ok(ctx.with_read_counts(super::context::ReadCounts {
            depth: ctx.query_depth,
            counts,
        }))
    }

    /// `execute_select` with the cached plan's classification slot, so
    /// repeated executions skip the AST hash and the global
    /// classification-cache mutex after the first resolution. `read_ahead`
    /// as [`Self::select_for_consumer`] takes it
    pub(crate) fn execute_select_with_plan(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        plan_classification: Option<&std::sync::OnceLock<Arc<QueryClassification>>>,
        compiled: Option<&NestedPlan>,
        read_ahead: CacheReadAhead,
    ) -> Result<Box<dyn QueryResult>> {
        let result =
            self.select_for_consumer(stmt, ctx, plan_classification, compiled, read_ahead)?;
        // A column read through a FROM entry shows as `entry.name`
        if !result
            .columns()
            .iter()
            .any(|c| split_qualified(c).is_some())
        {
            return Ok(result);
        }
        let shown = result
            .columns()
            .iter()
            .map(|c| shown_name(c).into_owned())
            .collect();
        Ok(Box::new(AliasedResult::renamed(result, shown)))
    }

    /// `stmt` run as the source a FROM entry reads: each column by its own
    /// name, as a qualifier a join's star gives only shows the statement's
    /// output, so a derived table, CTE or view over it reads `k` and `d.k`
    pub(crate) fn execute_source_statement(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        plan_classification: Option<&std::sync::OnceLock<Arc<QueryClassification>>>,
        compiled: Option<&NestedPlan>,
        read_ahead: CacheReadAhead,
    ) -> Result<Box<dyn QueryResult>> {
        let result =
            self.select_for_consumer(stmt, ctx, plan_classification, compiled, read_ahead)?;
        if !result
            .columns()
            .iter()
            .any(|c| split_qualified(c).is_some())
        {
            return Ok(result);
        }
        let own = result
            .columns()
            .iter()
            .map(|c| bare_name(c).to_string())
            .collect();
        Ok(Box::new(AliasedResult::renamed(result, own)))
    }

    /// The rows of the derived table `source`, its columns named as a source's
    /// are, or as its statement shows them when it keeps those names
    pub(crate) fn execute_derived(
        &self,
        source: &SubqueryTableSource,
        ctx: &ExecutionContext,
        compiled: Option<&NestedPlan>,
        read_ahead: bool,
    ) -> Result<Box<dyn QueryResult>> {
        let stmt = &source.subquery;
        let read_ahead = CacheReadAhead::for_consumer(read_ahead);
        match source.keeps_names {
            true => self.select_for_consumer(stmt, ctx, None, compiled, read_ahead),
            false => self.execute_source_statement(stmt, ctx, None, compiled, read_ahead),
        }
    }

    /// `execute_select_with_plan` with each column under its internal name,
    /// which its caller shows as a statement's output or a source's columns.
    /// A miss reads ahead for a whole reader or a qualifying small probe.
    /// A reader that stops early can still use a hit.
    pub(crate) fn select_for_consumer(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        plan_classification: Option<&std::sync::OnceLock<Arc<QueryClassification>>>,
        compiled: Option<&NestedPlan>,
        read_ahead: CacheReadAhead,
    ) -> Result<Box<dyn QueryResult>> {
        ctx.check_deadline()?;

        where_without_aggregates(stmt.where_clause.as_deref())?;

        // A LIMIT or OFFSET subquery reads the snapshot the statement's CTEs
        // and rows read, so it is taken before the CTEs run
        let reads_blocks = [stmt.limit.as_deref(), stmt.offset.as_deref()]
            .into_iter()
            .flatten()
            .any(Self::has_subqueries);
        let snapshot_ctx;
        let ctx = if reads_blocks && ctx.statement_snapshot().is_none() {
            snapshot_ctx = self.with_counts_snapshot(ctx)?;
            snapshot_ctx.as_ref().unwrap_or(ctx)
        } else {
            ctx
        };
        // Without a subquery a count reads no CTE, so it is read before the
        // CTEs, whose statement may take a path of its own
        let volatile_ctx = self.read_volatile_counts(stmt, ctx)?;
        let ctx = volatile_ctx.as_ref().unwrap_or(ctx);

        // A run of INNER joins runs in the order its plan decided
        if let Some(ordered) = self.ordered_plan(stmt, ctx, compiled) {
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::join_order_ran();
            return self.select_for_consumer(
                &ordered.order.stmt,
                ctx,
                None,
                Some(&ordered.plan),
                read_ahead,
            );
        }

        // A FROM subquery that only names columns and filters is read as
        // its table, under every path the table's statement takes
        if let Some(merged) = self.held_merge(stmt, ctx, compiled) {
            return self.select_for_consumer(&merged, ctx, None, compiled, read_ahead);
        }

        // Check for CTEs (WITH clause). A statement with one keeps every
        // subquery for the aggregation entry, which runs with the CTEs bound
        // A statement of the prepared or grouped family keeps its plan: its
        // CTEs inline as the CTE path inlines them, or are read from the
        // context, materialized under the snapshot its subqueries read and
        // cut as the CTE path cuts them
        if self.has_cte(stmt) {
            let classified = std::cell::OnceCell::new();
            let shape = || classified.get_or_init(|| get_classification(stmt));
            let grouped =
                || Self::grouped_family_reach(stmt, shape()) && self.grouped_family(stmt).is_ok();
            let with = stmt
                .with
                .as_ref()
                .ok_or_else(|| Error::internal("a statement with CTEs without WITH"))?;
            let slot = compiled.map(NestedPlan::slot);
            if !self.holds_prepared_select(slot, ctx)
                && !self.holds_prepared_grouped(slot, ctx)
                && self.prepared_family(stmt, shape()).is_err()
                && !(slot.is_some()
                    && self.reads_source(stmt, ctx)
                    && self.planned_family(stmt, shape()).is_ok())
                && !grouped()
                && !self.run_keeps_join_plan(slot, stmt, with, ctx)
            {
                return self.execute_select_with_ctes(stmt, ctx, compiled, read_ahead);
            }
            if let Some(inlined) = self.try_inline_ctes(stmt, with) {
                return self.select_for_consumer(&inlined, ctx, None, compiled, read_ahead);
            }
            let snapshot = match ctx.statement_snapshot() {
                Some(_) => None,
                None => self.with_counts_snapshot(ctx)?,
            };
            let ctx = snapshot.as_ref().unwrap_or(ctx);
            return self.run_over_cut_ctes(stmt, with, compiled, ctx, |ctes| {
                let ctx = ctx.with_cte_data(ctes.data());
                let at = (reads_blocks, false);
                self.select_rows_with_plan(
                    stmt,
                    &ctx,
                    at,
                    plan_classification,
                    compiled,
                    read_ahead,
                )
            });
        }
        self.select_rows_with_plan(
            stmt,
            ctx,
            (reads_blocks, false),
            plan_classification,
            compiled,
            read_ahead,
        )
    }

    /// `select_with_plan` past its CTEs, which `ctx` holds; `spelled` when
    /// `stmt` is its entry's spelling of the statement
    fn select_rows_with_plan(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        (reads_blocks, spelled): (bool, bool),
        plan_classification: Option<&std::sync::OnceLock<Arc<QueryClassification>>>,
        compiled: Option<&NestedPlan>,
        read_ahead: CacheReadAhead,
    ) -> Result<Box<dyn QueryResult>> {
        // The subquery is read once, before any path reads a row, with the
        // CTEs of the statement bound
        let counts_ctx;
        let ctx = if reads_blocks {
            counts_ctx = self.read_row_counts(stmt, ctx, compiled)?;
            &counts_ctx
        } else {
            ctx
        };

        // OPTIMIZATION: Get cached query classification ONCE at entry point
        // This classification is passed through the call chain to avoid
        // redundant hash computations and cache lookups (was 10+ calls per query)
        // A plan holds the classification of its entry's statement, not of
        // that statement's spelling
        let own = compiled
            .filter(|_| !spelled)
            .map(NestedPlan::classification);
        let held = plan_classification.or(own);
        let classification = match held {
            Some(slot) => slot.get_or_init(|| get_classification(stmt)).clone(),
            None => get_classification(stmt),
        };
        // Every path reads a rowid as the column it is, spelled once here
        if classification.names_rowid
            && !spelled
            && let Some(spelled) = self.rowids_spelled(stmt, ctx)?
        {
            debug_assert!(
                self.rowids_spelled(&spelled, ctx)
                    .is_ok_and(|again| again.is_none()),
                "a statement's rowid spelled twice"
            );
            return self.select_rows_with_plan(
                &spelled,
                ctx,
                (false, true),
                None,
                compiled,
                read_ahead,
            );
        }

        // A statement of the prepared family runs on that path and no other,
        // and so does one over a single source with a plan slot to keep
        let slot = compiled.map(NestedPlan::slot);
        // A nested statement is planned into its slot as the router plans
        // the statement it runs
        let held = self.holds_prepared_select(slot, ctx)
            || match slot {
                Some(slot) => self.plan_for_select_run(stmt, slot, plan_classification, ctx)?,
                None => false,
            };
        let in_family = held
            || ((classification.where_has_subqueries || classification.output_has_subqueries)
                && self.prepared_family(stmt, &classification).is_ok())
            || (slot.is_some()
                && self.reads_source(stmt, ctx)
                && self.planned_family(stmt, &classification).is_ok());
        // A grouped or windowed statement whose clauses hold subqueries runs
        // them as its blocks
        let grouped_family = Self::grouped_family_reach(stmt, &classification)
            && !in_family
            && (self.holds_prepared_grouped(slot, ctx) || self.grouped_family(stmt).is_ok());

        // A SELECT * the runner answers is kept in the semantic cache as the
        // general path keeps it, under a stamp taken before its snapshot
        let semantic_stamp = match (in_family, stmt.table_expr.as_deref()) {
            (true, Some(Expression::TableSource(source)))
                if !self.active_transaction.is_open()
                    && Self::semantic_source(
                        ctx,
                        &source.name.value_lower,
                        source.as_of.as_ref(),
                        classification.is_select_star,
                        || {
                            stmt.where_clause.is_some()
                                && classification.semantic_cacheable(ctx.literal_params())
                        },
                    ) =>
            {
                self.semantic_write_stamp(&source.name.value_lower, ctx)
                    .map(|stamp| (source, stamp))
            }
            _ => None,
        };

        // Correlated probes read the statement's tables through one transaction
        let snapshot_ctx;
        let ctx = if (classification.where_has_correlated_subqueries
            || classification.select_has_correlated_subqueries
            || classification.order_by_has_correlated_subqueries
            || in_family
            || grouped_family)
            && ctx.statement_snapshot().is_none()
            && !self.active_transaction.is_open()
        {
            let snapshot =
                self.new_statement_snapshot(self.isolation_level(), ctx.statement_view())?;
            snapshot_ctx = ctx.with_statement_snapshot(snapshot);
            &snapshot_ctx
        } else {
            ctx
        };

        // The LIMIT and OFFSET are read before any path reads a row, a grouped
        // statement's source included
        let RowCounts { limit, offset } = row_counts(stmt, ctx)?;

        // A join prepares its grouped blocks once it has laid out its rows
        let grouped_join =
            grouped_family && matches!(stmt.table_expr.as_deref(), Some(Expression::JoinSource(_)));
        let grouped = match grouped_family && !grouped_join {
            true => self.prepared_grouped(compiled, stmt, ctx)?,
            false => None,
        };

        // Execute the main query
        // The third return value indicates if LIMIT/OFFSET was already applied (by storage-level pushdown)
        // A pure UNION ALL without ORDER BY or DISTINCT needs LIMIT + OFFSET
        // rows at most from each branch, so that many bound the first
        // branch and the set operation; the whole is cut below
        let set_limit = if super::prepared_select::bounds_first_branch(stmt) {
            // A sum past i64 is no bound the branch can take
            limit
                .and_then(|l| l.checked_add(offset))
                .filter(|bound| i64::try_from(*bound).is_ok())
        } else {
            None
        };

        // ORDER BY, LIMIT and OFFSET belong to the whole set operation, so
        // the first branch runs without them, apart from that bound. With
        // no ORDER BY or OFFSET the statement's own LIMIT is that bound,
        // so the statement runs as it is, without a copy
        let branch_stmt;
        let branch = if stmt.set_operations.is_empty()
            || (stmt.order_by.is_empty()
                && stmt.offset.is_none()
                && (stmt.limit.is_none() || set_limit.is_some()))
        {
            stmt
        } else {
            branch_stmt = SelectStatement {
                order_by: Vec::new(),
                limit: set_limit.map(|l| {
                    Box::new(Expression::IntegerLiteral(IntegerLiteral {
                        token: dummy_token(&l.to_string(), TokenType::Integer),
                        value: l as i64,
                    }))
                }),
                offset: None,
                ..stmt.clone()
            };
            &branch_stmt
        };
        // A DISTINCT ON key the aggregation or window path computes rides along
        // as a hidden item, which the visible column count trims after
        let keyed_stmt;
        let keyed_classification;
        let written_items = branch.columns.len();
        let (branch, branch_classification) =
            match Self::with_distinct_on_items(branch, &classification) {
                Some(keyed) => {
                    keyed_stmt = keyed;
                    keyed_classification = get_classification(&keyed_stmt);
                    (&keyed_stmt, &keyed_classification)
                }
                None => (branch, &classification),
            };
        // The columns past the visible ones: the carried keys, and the ORDER BY
        // windows no item, a carried key included, computes
        let hidden_keys = branch.columns.len() - written_items;
        let hidden_windows = match branch_classification.has_window_functions {
            true => Self::hidden_order_by_windows(branch).len(),
            false => 0,
        };
        // A prepared statement knows how many columns it shows, a star included
        let mut prepared_visible = None;
        let mut distinct_applied = false;
        // The WHERE as the cache reads and keeps it, simplified by the
        // statement's start or here
        let simplified = match (semantic_stamp, stmt.where_clause.as_deref()) {
            (Some(_), Some(where_expr)) if ctx.semantic_miss(stmt).is_none() => {
                ExpressionSimplifier::new().try_simplify(where_expr)
            }
            _ => None,
        };
        // A statement of the family the start did not look up, a nested one,
        // reads the cache first, as the table scan does, unless its snapshot
        // keeps a point of its own, which the stamp may predate
        let cached = match (in_family, semantic_stamp, stmt.where_clause.as_deref()) {
            (true, Some((source, stamp)), Some(where_expr))
                if ctx.semantic_miss(stmt).is_none() && Self::reads_cacheable_rows(ctx) =>
            {
                let predicate = simplified.as_ref().unwrap_or(where_expr);
                let params = classification.where_has_parameters.then(|| ctx.params());
                // Filtered at once where a miss below reads ahead
                let whole = read_ahead.whole();
                self.semantic_source_answer(source, stmt, predicate, params, stamp, ctx, whole)?
            }
            _ => None,
        };
        let executed = if let Some(answer) = cached {
            answer
        } else if in_family {
            // DISTINCT reads every row before a LIMIT counts them; a set
            // operation's branch takes the bound its whole one allows
            let (limit, offset) = match (stmt.set_operations.is_empty(), stmt.distinct) {
                (false, _) => (set_limit, 0),
                (true, true) => (None, 0),
                (true, false) => (limit, offset),
            };
            // An answer kept for the cache is the WHERE's whole one, read
            // ahead up to the rows an entry keeps; the caller then skips the
            // OFFSET's rows
            let whole = read_ahead.whole();
            let offset = if whole && semantic_stamp.is_some() {
                0
            } else {
                offset
            };
            // Only the statement the caller runs itself skips an OFFSET's
            // rows as they come; a join's side it may stop reading early
            // reads an index's rows as they are asked for
            let skips = (
                offset,
                read_ahead == CacheReadAhead::Statement,
                read_ahead.first_rows(),
            );
            let (result, columns, applied, visible, layout, distinct) =
                self.execute_prepared_select((stmt, &classification), ctx, compiled, limit, skips)?;
            let result = match (semantic_stamp, stmt.where_clause.as_deref()) {
                (Some((source, stamp)), Some(where_expr))
                    if !distinct
                        && (whole
                            || (read_ahead == CacheReadAhead::SmallProbe
                                && self.small_probe_can_read_ahead(source, where_expr, stamp))) =>
                {
                    let limit = self.semantic_cache.max_rows();
                    match Self::semantic_read_ahead(result, limit, ctx.deadline_of_call())? {
                        // A longer answer is not kept, and comes as it is read
                        ReadAhead::Over(result) => result,
                        ReadAhead::Fits(rows) => {
                            let predicate = match ctx.semantic_miss(stmt) {
                                Some(miss) => miss.simplified.as_deref().unwrap_or(where_expr),
                                None => simplified.as_ref().unwrap_or(where_expr),
                            };
                            let table_name = &source.name.value_lower;
                            let params = classification.where_has_parameters.then(|| ctx.params());
                            self.semantic_write(
                                table_name,
                                &columns,
                                rows.rows(),
                                predicate,
                                params,
                                stamp,
                            );
                            let rows = ExecutorResult::with_arc_columns(columns.clone(), rows);
                            Box::new(rows.with_deadline(ctx.deadline_of_call()))
                        }
                    }
                }
                _ => result,
            };
            prepared_visible = Some(visible);
            distinct_applied = distinct;
            let shape = SelectShape {
                layout: layout.map(LaidOut::Shared),
                visible: None,
            };
            (result, columns, applied, Some(shape))
        } else if let Some(grouped) = grouped {
            self.execute_prepared_grouped(grouped, branch, ctx)?
        } else {
            self.execute_select_internal(branch, ctx, branch_classification, compiled)?
        };
        self.finish_select(
            (stmt, ctx, compiled),
            (executed, prepared_visible, distinct_applied),
            (limit, offset, set_limit),
            (written_items, hidden_keys, hidden_windows),
        )
    }

    /// `stmt`'s rows from what its executor gave, `executed`, with the
    /// output columns a prepared statement shows and whether it applied the
    /// DISTINCT: its DISTINCT, set operations, ORDER BY, DISTINCT ON and
    /// LIMIT, each unless the executor applied it, and only its own columns
    fn finish_select(
        &self,
        (stmt, ctx, compiled): (&SelectStatement, &ExecutionContext, Option<&NestedPlan>),
        (executed, prepared_visible, distinct_applied): (SelectOutput, Option<usize>, bool),
        (limit, offset, set_limit): (Option<usize>, usize, Option<usize>),
        (written_items, hidden_keys, hidden_windows): (usize, usize, usize),
    ) -> Result<Box<dyn QueryResult>> {
        let (mut result, columns, limit_offset_applied, shape) = executed;
        let SelectShape { layout, visible } = shape.unwrap_or_default();
        let prepared_visible = prepared_visible.or(visible);

        // Count expected SELECT columns (before any extra ORDER BY columns).
        // Beside a star the count is unknown: the layout says which columns
        // a SELECT item gives; without one, the only columns past the
        // visible ones are the window functions ORDER BY had computed for
        // it, so those are counted off the end
        let expected_columns =
            match prepared_visible.unwrap_or_else(|| self.count_select_columns(stmt)) {
                0 if stmt.set_operations.is_empty() && layout.is_some() => {
                    layout.as_deref().map_or(0, |l| l.shown(written_items))
                }
                0 if hidden_windows + hidden_keys > 0 => {
                    let hidden = hidden_windows + hidden_keys;
                    if hidden > 0 {
                        columns.len().saturating_sub(hidden)
                    } else {
                        0
                    }
                }
                counted => counted,
            };
        // Beside a star only the rows know the width an ORDER BY position
        // counts in: the columns before those appended for the sort
        if stmt.columns.iter().any(is_star_item) {
            let width = match expected_columns {
                0 => columns.len(),
                shown => shown,
            };
            if let Some(position) = crate::parser::scope::order_position_outside(stmt, Some(width))
            {
                return Err(Error::invalid_argument(
                    crate::parser::scope::order_position_message(position.value),
                ));
            }
        }

        // Apply DISTINCT (skip for DISTINCT ON — it's applied after ORDER BY)
        // When ORDER BY references columns not in SELECT, we add extra columns for sorting.
        // DISTINCT should only consider the original SELECT columns, not the extra ORDER BY columns.
        // A set operation's DISTINCT is its first SELECT's, so it comes first
        if stmt.distinct && stmt.distinct_on.is_empty() && !distinct_applied {
            if columns.len() > expected_columns && expected_columns > 0 {
                // Extra ORDER BY columns present - only hash SELECT columns for distinctness
                result = Box::new(DistinctResult::with_column_count(
                    result,
                    Some(expected_columns),
                ));
            } else {
                result = Box::new(DistinctResult::new(result));
            }
        }

        // Apply set operations (UNION, INTERSECT, EXCEPT)
        // Pass limit+offset to enable early termination for UNION ALL
        let mut limit_offset_applied = limit_offset_applied;
        if !stmt.set_operations.is_empty() {
            result = self.execute_set_operations(result, stmt, compiled, ctx, set_limit)?;

            // The set operation gathers LIMIT + OFFSET rows at most; the
            // OFFSET is skipped and the LIMIT cut below, on the whole
            limit_offset_applied = false;
        }

        // Apply ORDER BY (with TOP-N optimization if LIMIT is present)
        // Note: LIMIT/OFFSET was already evaluated earlier for set operations optimization
        // Skip ORDER BY if storage-level optimization already applied sorting + LIMIT/OFFSET
        // classification was already obtained at entry point and passed through
        // A DISTINCT ON key reads only where the first branch put its items,
        // which a set operation's rows keep
        let item_layout = layout.as_deref();
        // A name two of a set operation's columns carry is ambiguous, as in a derived table
        if !stmt.set_operations.is_empty() {
            // Beside a star over a join the count is unknown: every column is shown
            let shown = match expected_columns {
                0 => &columns[..],
                count => &columns[..count.min(columns.len())],
            };
            let reads = |c: &str, name: &str| {
                eq_folded(c, name)
                    || split_qualified(c).is_some_and(|(_, last)| eq_folded(last, name))
            };
            let mut twice = None;
            let registry = global_registry();
            for ob in &stmt.order_by {
                if set_operation_key_column(&ob.expression, stmt, registry).is_some() {
                    continue;
                }
                visit_column_refs(&ob.expression, &mut |column| {
                    if let Expression::Identifier(id) = column {
                        let named = shown.iter().filter(|c| reads(c, &id.value_lower));
                        if twice.is_none() && named.count() > 1 {
                            twice = Some(id);
                        }
                    }
                });
            }
            if let Some(id) = twice {
                return Err(ambiguous_column(&id.value));
            }
        }
        if !stmt.order_by.is_empty() && !limit_offset_applied {
            // A set operation's rows come from other branches too: there a
            // column stands for a sort key only when aliased or an aggregate,
            // as on main, and aggregates are not read inside keys
            let set_operation = !stmt.set_operations.is_empty();
            // The rows' layout names each column's source; a set operation's
            // rows are the branches' too, so there only output names stand
            let layout = layout.as_ref().filter(|_| !set_operation);
            // Mapped once: the correlated path below asks for every row
            let (mapped_columns, aggregate_slots) =
                self.order_by_columns(stmt, &columns, layout.map(|l| &**l), set_operation);

            // Check if any ORDER BY expression needs evaluation (not just column refs or position)
            let has_complex_order_by = mapped_columns.iter().any(Option::is_none);

            // If ORDER BY has complex expressions, evaluate them and sort by keys
            if has_complex_order_by {
                // Materialize current result if needed
                let mut rows = RowVec::new();
                let mut row_id_counter = 0i64;
                while result.next() {
                    rows.push((row_id_counter, result.take_row()));
                    row_id_counter += 1;
                }
                if let Some(err) = result.last_error() {
                    return Err(err);
                }

                // Create evaluator for ORDER BY expressions
                #[cfg(feature = "test-failpoints")]
                crate::test_failpoints::general_path_reached(
                    crate::test_failpoints::GeneralPath::OrderByEvaluator,
                );
                // What a sort expression reads from the row: an aggregate the
                // column computing it, a name the input column at the
                // position the layout gives it
                let mut sort_slots = aggregate_slots;
                if let Some(layout) = layout {
                    layout.sort_slots(stmt, &mut sort_slots)?;
                }
                let mut vm = ExprVM::new();

                // OPTIMIZATION: Instead of cloning rows and appending sort keys,
                // compute sort keys separately and use index-based sorting.
                // This avoids O(n * row_size) cloning overhead.
                let num_order_cols = stmt.order_by.len();

                let sort_keys: Vec<Vec<Value>> = {
                    // A key the projection already put in a column is read
                    // from it: the row no longer carries what it was
                    // computed from. The rest are compiled once, so per row
                    // only the VM runs (no row clone, no expression re-hash)
                    #[allow(clippy::type_complexity)]
                    let key_sources: Vec<(
                        Option<usize>,
                        Option<super::expression::SharedProgram>,
                    )> = stmt
                        .order_by
                        .iter()
                        .zip(mapped_columns.iter())
                        .map(|(ob, mapped)| {
                            Ok(match *mapped {
                                Some(idx) => (Some(idx), None),
                                None => (
                                    None,
                                    // A set operation's rows are its branches', no groups
                                    Some(match set_operation {
                                        false => super::aggregation::compile_over_groups(
                                            &ob.expression,
                                            (stmt, &columns),
                                            global_registry(),
                                            &sort_slots,
                                            false,
                                            Some(ctx.params()),
                                        ),
                                        true => super::aggregation::compile_over_slots(
                                            &ob.expression,
                                            &columns,
                                            global_registry(),
                                            Some(&sort_slots),
                                            false,
                                            Some(ctx.params()),
                                        ),
                                    }?),
                                ),
                            })
                        })
                        .collect::<Result<_>>()?;
                    rows.iter()
                        .map(|(_, row)| {
                            ctx.charge(DeadlineSite::Sort, 1)?;
                            key_sources
                                .iter()
                                .map(|source| match source {
                                    (Some(idx), _) => Ok(row
                                        .get(*idx)
                                        .cloned()
                                        .unwrap_or_else(Value::null_unknown)),
                                    (None, Some(p)) => {
                                        vm.execute(p, &super::aggregation::slot_context(row, ctx))
                                    }
                                    (None, None) => Ok(Value::null_unknown()),
                                })
                                .collect::<Result<Vec<Value>>>()
                        })
                        .collect::<Result<_>>()?
                };

                // Create indices and sort them based on sort_keys
                let mut indices: Vec<usize> = (0..rows.len()).collect();
                ctx.charge(DeadlineSite::Sort, indices.len())?;

                // Top-K: with LIMIT (and no DISTINCT ON, which dedups after
                // the sort), select the needed prefix in O(n) and sort only
                // that, instead of sorting all n rows
                let top_k = if stmt.distinct_on.is_empty() {
                    limit
                        .map(|l| l.saturating_add(offset))
                        .filter(|&k| k > 0 && k < indices.len())
                } else {
                    None
                };
                // A tie keeps the order the rows came in: the indices'
                // until a selection moves them, then by their value
                let by_keys = |&a_idx: &usize, &b_idx: &usize| {
                    Self::compare_by_sort_keys_impl(
                        &sort_keys[a_idx],
                        &sort_keys[b_idx],
                        &stmt.order_by,
                        num_order_cols,
                    )
                };
                let tied = |a: &usize, b: &usize| by_keys(a, b).then(a.cmp(b));
                match top_k {
                    Some(k) => {
                        indices.select_nth_unstable_by(k - 1, tied);
                        indices.truncate(k);
                        indices.sort_unstable_by(tied);
                    }
                    None => indices.sort_by(by_keys),
                }
                // A sort runs to its end; a deadline it outlasted fails it after
                ctx.check_deadline()?;

                // Reorder rows using sorted indices
                // OPTIMIZATION: For LIMIT queries without DISTINCT ON, only collect needed rows
                // For full results, use in-place cycle-based permutation
                // When DISTINCT ON is active, skip early LIMIT (applied after dedup)
                let has_distinct_on = !stmt.distinct_on.is_empty();
                let final_rows: RowVec = if (limit.is_some() || offset > 0) && !has_distinct_on {
                    OrderLimitPath::ComputedKeys.taken();
                    // With LIMIT/OFFSET: Only collect the rows we actually need
                    let take_count = limit.unwrap_or(usize::MAX);
                    indices
                        .into_iter()
                        .skip(offset)
                        .take(take_count)
                        .enumerate()
                        .map(|(new_idx, i)| (new_idx as i64, std::mem::take(&mut rows[i].1)))
                        .collect()
                } else {
                    // No LIMIT or DISTINCT ON active: Use in-place cycle-based permutation
                    let n = rows.len();
                    for start in 0..n {
                        // Skip if already in correct position or already processed
                        if indices[start] == start || indices[start] == usize::MAX {
                            continue;
                        }

                        // Follow the cycle
                        let mut current = start;
                        loop {
                            let target = indices[current];
                            if target == start {
                                // Cycle complete
                                indices[current] = usize::MAX; // Mark as processed
                                break;
                            }
                            rows.swap(current, target);
                            indices[current] = usize::MAX; // Mark as processed
                            current = target;
                        }
                    }
                    rows
                };

                // Project to expected columns if needed
                // When DISTINCT ON is active, keep extra columns until after dedup
                let mut result_rows = final_rows;
                let needs_extra_col_removal =
                    columns.len() > expected_columns && expected_columns > 0;
                if needs_extra_col_removal && !has_distinct_on {
                    for (_, row) in result_rows.iter_mut() {
                        row.truncate(expected_columns);
                    }
                }

                // Use original column names if expected_columns matches
                let output_columns = if needs_extra_col_removal && !has_distinct_on {
                    CompactArc::new(columns[..expected_columns].to_vec())
                } else {
                    CompactArc::clone(&columns)
                };
                let mut result: Box<dyn QueryResult> = Box::new(ExecutorResult::with_arc_columns(
                    CompactArc::clone(&output_columns),
                    result_rows,
                ));

                // Apply DISTINCT ON if active
                if has_distinct_on {
                    result = self.distinct_on_result(stmt, result, item_layout, ctx)?;

                    // Remove extra columns after DISTINCT ON dedup
                    if needs_extra_col_removal {
                        result = Box::new(ProjectedResult::new(result, expected_columns));
                    }

                    // Apply LIMIT/OFFSET after DISTINCT ON
                    if limit.is_some() || offset > 0 {
                        result = Box::new(LimitedResult::new(result, limit, offset));
                    }
                }

                return Ok(result);
            }

            // Pre-compute column indices to avoid string comparisons during sort
            // OPTIMIZATION: Use eq_ignore_ascii_case to avoid allocations
            // Tuple: (col_idx, ascending, nulls_first)
            let order_specs: Vec<(Option<usize>, bool, Option<bool>)> = stmt
                .order_by
                .iter()
                .zip(mapped_columns.iter())
                .map(|(ob, mapped)| (*mapped, ob.ascending, ob.nulls_first))
                .collect();

            // TOP-N OPTIMIZATION: Use bounded heap when LIMIT is present
            // This is O(n log k) instead of O(n log n), where k = limit
            // Skip when DISTINCT ON is active: DISTINCT ON must happen between ORDER BY and LIMIT
            if let Some(lim) = limit
                && stmt.distinct_on.is_empty()
            {
                // Use TopNResult for ORDER BY + LIMIT (5-50x faster for large datasets)
                result = Box::new(TopNResult::new(
                    result,
                    move |a, b| Self::compare_rows_with_indices(a, b, &order_specs),
                    lim,
                    offset,
                    ctx.deadline_of_call(),
                )?);

                OrderLimitPath::TopN.taken();
                if columns.len() > expected_columns && expected_columns > 0 {
                    // Remove extra ORDER BY columns if needed
                    result = Box::new(ProjectedResult::new(result, expected_columns));
                }

                // LIMIT/OFFSET already applied by TopNResult
                return Ok(result);
            }
            // DISTINCT ON with LIMIT: fall through to full sort
            // (DISTINCT ON is applied after ORDER BY, LIMIT after DISTINCT ON)
            {
                // No LIMIT - use full sort
                // OPTIMIZATION: Try radix sort for integer columns (O(n) vs O(n log n))
                // Build RadixOrderSpec only if all columns have valid indices
                let radix_specs: Vec<RadixOrderSpec> = order_specs
                    .iter()
                    .filter_map(|(col_idx, ascending, nulls_first)| {
                        col_idx.map(|idx| RadixOrderSpec {
                            col_idx: idx,
                            ascending: *ascending,
                            nulls_first: *nulls_first,
                        })
                    })
                    .collect();

                // Use radix sort if all columns have valid indices
                if radix_specs.len() == order_specs.len() {
                    // All columns have valid indices - try radix sort
                    result = Box::new(OrderedResult::new_radix(
                        result,
                        &radix_specs,
                        move |a, b| Self::compare_rows_with_indices(a, b, &order_specs),
                        ctx.deadline_of_call(),
                    )?);
                } else {
                    // Some columns missing - use comparison sort
                    result = Box::new(OrderedResult::new(
                        result,
                        move |a, b| Self::compare_rows_with_indices(a, b, &order_specs),
                        ctx.deadline_of_call(),
                    )?);
                }
            }
        }

        // Apply DISTINCT ON before removing extra columns, so keys can reference
        // columns not in SELECT (they may be among the extra ORDER BY columns or
        // the full source columns).
        if !stmt.distinct_on.is_empty() {
            result = self.distinct_on_result(stmt, result, item_layout, ctx)?;
        }

        // Remove extra ORDER BY columns that were added for sorting
        // This happens when ORDER BY references columns not in SELECT
        if columns.len() > expected_columns && expected_columns > 0 {
            result = Box::new(ProjectedResult::new(result, expected_columns));
        }

        // Apply LIMIT/OFFSET (only if not already applied by TopNResult or storage-level pushdown)
        if !limit_offset_applied && (limit.is_some() || offset > 0) {
            result = Box::new(LimitedResult::new(result, limit, offset));
        }

        Ok(result)
    }

    /// `result` deduplicated on `stmt`'s DISTINCT ON keys, each bound and
    /// read as an ORDER BY key is: from the column holding it, else computed
    /// for each row as the sort computes one
    fn distinct_on_result(
        &self,
        stmt: &SelectStatement,
        mut result: Box<dyn QueryResult>,
        layout: Option<&OutputLayout>,
        ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        let columns = CompactArc::new(result.columns().to_vec());
        let set_operation = !stmt.set_operations.is_empty();
        // A set operation's rows keep where its first branch put its items,
        // which the layout says; only without one do output names stand. A
        // key reads any item computing it, not only the ones ORDER BY reads
        let (mut mapped, mut slots) = self.key_columns(
            stmt,
            stmt.distinct_on.iter(),
            &columns,
            layout,
            set_operation && layout.is_none(),
            true,
        );
        // A position names one of the columns the SELECT list shows
        let shown = layout.map_or(columns.len(), |l| l.shown(stmt.columns.len()));
        for (column, key) in mapped.iter_mut().zip(&stmt.distinct_on) {
            if let Expression::IntegerLiteral(lit) = key {
                *column = column.filter(|&c| lit.value >= 1 && c < shown);
            }
        }
        if let Some(indices) = mapped.iter().copied().collect::<Option<Vec<_>>>() {
            return Ok(Box::new(DistinctOnResult::new(result, indices)));
        }
        if let Some(layout) = layout {
            layout.sort_slots(stmt, &mut slots)?;
        }
        // Each key no column holds is computed into a column appended to the
        // row, which the dedup reads and the projection below drops
        let width = columns.len();
        let mut programs: Vec<SharedProgram> = Vec::new();
        let mut indices = Vec::with_capacity(mapped.len());
        for (key, column) in stmt.distinct_on.iter().zip(mapped) {
            if let Some(column) = column {
                indices.push(column);
                continue;
            }
            // A set operation's branch carries no key column for its rows
            if set_operation || matches!(bind_order_key(key, stmt), OrderKey::Ordinal(_)) {
                return Err(Error::invalid_argument(format!(
                    "DISTINCT ON key {key} names no column"
                )));
            }
            indices.push(width + programs.len());
            programs.push(super::aggregation::compile_over_groups(
                key,
                (stmt, &columns),
                global_registry(),
                &slots,
                false,
                Some(ctx.params()),
            )?);
        }
        let mut vm = ExprVM::new();
        let mut rows = RowVec::new();
        let mut row_id = 0i64;
        while result.next() {
            let mut row = result.take_row();
            for program in &programs {
                let value = vm.execute(program, &super::aggregation::slot_context(&row, ctx))?;
                row.push(value);
            }
            rows.push((row_id, row));
            row_id += 1;
        }
        if let Some(err) = result.last_error() {
            return Err(err);
        }
        let mut keyed_columns = columns.to_vec();
        keyed_columns.extend(
            stmt.distinct_on
                .iter()
                .zip(&indices)
                .filter(|&(_, &index)| index >= width)
                .map(|(key, _)| ExprKey::of(key).hidden_column_name()),
        );
        let keyed = Box::new(ExecutorResult::new(keyed_columns, rows));
        Ok(Box::new(ProjectedResult::new(
            Box::new(DistinctOnResult::new(keyed, indices)),
            width,
        )))
    }

    /// The SELECT item computing `key`, aliased or not
    pub(super) fn item_computing(stmt: &SelectStatement, key: &Expression) -> Option<usize> {
        stmt.columns
            .iter()
            .position(|c| ExprKey::of(unaliased_item(c)) == ExprKey::of(key))
    }

    /// Whether `expr`, a DISTINCT ON key, reads a SELECT alias from the row
    /// its statement returns. Its aggregates, windows and expressions of
    /// `groups`, and the `aliases` of these, go into `parts`: only the slots
    /// of a group hold them
    fn alias_key_parts<'e>(
        expr: &'e Expression,
        aliases: &KeyMap<String, &Expression>,
        groups: &KeySet<ExprKey>,
        parts: &mut Vec<&'e Expression>,
    ) -> bool {
        let slot = |expr: &Expression| match expr {
            Expression::FunctionCall(call) if global_registry().is_aggregate(&call.function) => {
                true
            }
            // An integer in a GROUP BY is a position
            Expression::IntegerLiteral(_) => false,
            _ => !groups.is_empty() && groups.contains(&ExprKey::of(expr)),
        };
        match expr {
            Expression::Identifier(id) => match aliases.get(id.value_lower.as_str()) {
                Some(item) if !slot(item) => return true,
                Some(_) => parts.push(expr),
                None => {}
            },
            Expression::QualifiedIdentifier(_) => {}
            Expression::Window(_) => parts.push(expr),
            _ if slot(expr) => parts.push(expr),
            _ => {
                let mut reads = false;
                let _ = super::prepared_select::for_each_child(expr, &mut |child| {
                    reads |= Self::alias_key_parts(child, aliases, groups, parts);
                    Ok(())
                });
                return reads;
            }
        }
        false
    }

    /// `stmt` with each DISTINCT ON key that is no SELECT position or alias
    /// appended as a hidden item named by its identity, when the aggregation
    /// or window path computes its rows: a key is then computed where its row
    /// is, reading groups, aggregates and windows as a SELECT item does. A
    /// key over an alias is computed after, as an ORDER BY key is, reading
    /// the value its row returns: only its other parts are appended
    pub(crate) fn with_distinct_on_items(
        stmt: &SelectStatement,
        classification: &QueryClassification,
    ) -> Option<SelectStatement> {
        if stmt.distinct_on.is_empty()
            || !stmt.set_operations.is_empty()
            || !(classification.has_aggregation || classification.has_window_functions)
        {
            return None;
        }
        // A position past the SELECT list stays an error, not a hidden item;
        // beside a star the list's width is the star's, which ORDER BY reads
        let star = stmt.columns.iter().any(is_star_item);
        let past_list = |expr: &Expression| {
            matches!(expr, Expression::IntegerLiteral(lit)
                if usize::try_from(lit.value).map_or(true, |p| p > stmt.columns.len()))
        };
        let order_by = stmt
            .order_by
            .iter()
            .map(|ob| &ob.expression)
            .filter(|_| !star);
        if super::aggregation::grouping_items(stmt)
            .into_iter()
            .chain(order_by)
            .any(past_list)
        {
            return None;
        }
        let aliases = Self::build_alias_map_excluding(&stmt.columns, None);
        let alias = |name: &str| aliases.contains_key(name);
        let groups = std::cell::OnceCell::new();
        let mut computed = Vec::new();
        for key in &stmt.distinct_on {
            match key {
                Expression::IntegerLiteral(_) => continue,
                Expression::Identifier(id) if alias(&id.value_lower) => continue,
                // A key the SELECT list computes is read from that item
                _ if Self::item_computing(stmt, key).is_some() => continue,
                _ => {}
            }
            let whole = computed.len();
            let reads =
                !Self::has_subqueries(key) && super::prepared_select::names_any(key, &alias) && {
                    // An alias or a position there groups by its item
                    let groups = groups.get_or_init(|| {
                        (super::aggregation::grouping_items(stmt).into_iter())
                            .map(|item| {
                                super::aggregation::grouped_item(stmt, item)
                                    .map_or(item, |at| unaliased_item(&stmt.columns[at]))
                            })
                            .map(ExprKey::of)
                            .collect()
                    });
                    Self::alias_key_parts(key, &aliases, groups, &mut computed)
                };
            if !reads {
                computed.truncate(whole);
                computed.push(key);
            }
        }
        let mut columns = stmt.columns.clone();
        for key in computed {
            let name = ExprKey::of(key).hidden_column_name();
            if columns
                .iter()
                .any(|c| matches!(c, Expression::Aliased(a) if a.alias.value == name))
            {
                continue;
            }
            let token = dummy_token(&name, TokenType::Identifier);
            columns.push(Expression::Aliased(AliasedExpression {
                token: token.clone(),
                expression: Box::new(key.clone()),
                alias: Identifier::new(token, name),
            }));
        }
        (columns.len() > stmt.columns.len()).then(|| SelectStatement {
            columns,
            ..stmt.clone()
        })
    }

    /// The grouped `stmt` with each ORDER BY key computed over its groups,
    /// which no column holds, as a hidden item named by its identity that the
    /// sort reads as a column. A key holding a subquery, a name a SELECT alias
    /// has or a qualified name outside its aggregates stays, and so do keys
    /// under ROLLUP, CUBE or GROUPING SETS
    pub(crate) fn with_order_by_items(&self, stmt: &SelectStatement) -> Option<SelectStatement> {
        let windowed = stmt
            .columns
            .iter()
            .chain(stmt.order_by.iter().map(|ob| &ob.expression))
            .any(QueryClassification::expression_has_window_function);
        if stmt.order_by.is_empty()
            || !stmt.set_operations.is_empty()
            || windowed
            || stmt.columns.iter().any(is_star_item)
            || stmt.group_by.modifier != GroupByModifier::None
        {
            return None;
        }
        let registry = global_registry();
        let alias = |name: &str| {
            stmt.columns.iter().any(
                |column| matches!(column, Expression::Aliased(item) if item.alias.value_lower == name),
            )
        };
        // Built with the first key carried, as a statement with none allocates nothing
        let mut columns: Option<Vec<Expression>> = None;
        for ob in &stmt.order_by {
            let key = &ob.expression;
            let read = match key {
                Expression::Identifier(_)
                | Expression::QualifiedIdentifier(_)
                | Expression::IntegerLiteral(_) => true,
                Expression::FunctionCall(call) => registry.is_aggregate(&call.function),
                _ => false,
            };
            if read
                || Self::item_computing(stmt, key).is_some()
                || Self::has_subqueries(key)
                || super::prepared_select::names_any(key, &alias)
                || super::prepared_select::qualifies_outside_aggregates(key, registry)
            {
                continue;
            }
            let name = ExprKey::of(key).hidden_column_name();
            let columns = columns.get_or_insert_with(|| stmt.columns.clone());
            if columns
                .iter()
                .any(|c| matches!(c, Expression::Aliased(a) if a.alias.value == name))
            {
                continue;
            }
            let token = dummy_token(&name, TokenType::Identifier);
            columns.push(Expression::Aliased(AliasedExpression {
                token: token.clone(),
                expression: Box::new(key.clone()),
                alias: Identifier::new(token, name),
            }));
        }
        columns.map(|columns| SelectStatement {
            columns,
            ..stmt.clone()
        })
    }

    /// Count the number of columns in the SELECT clause
    pub(crate) fn count_select_columns(&self, stmt: &SelectStatement) -> usize {
        // Check for SELECT * or SELECT t.* anywhere in the select list
        // If there's any Star or QualifiedStar, we can't determine the exact count
        // without knowing the table columns, so return 0 to disable projection truncation
        for col in &stmt.columns {
            if matches!(col, Expression::Star(_) | Expression::QualifiedStar(_)) {
                return 0; // Don't project - star expansion makes count unknown
            }
        }
        stmt.columns.len()
    }

    /// Execute the core SELECT logic
    /// Returns (result, columns, limit_offset_applied)
    /// The third value indicates if LIMIT/OFFSET was already applied at the storage level
    pub(crate) fn execute_select_internal(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        classification: &std::sync::Arc<QueryClassification>,
        compiled: Option<&NestedPlan>,
    ) -> SelectResult {
        // Get table source
        let table_expr = match &stmt.table_expr {
            Some(expr) => expr.as_ref(),
            None => {
                // SELECT without FROM (e.g., SELECT 1+1)
                return self.execute_expression_select(stmt, ctx, classification);
            }
        };

        // A statement over one source runs on its plan
        match table_expr {
            Expression::JoinSource(join_source) => {
                let slot = compiled.map(NestedPlan::slot);
                self.execute_join_source(join_source, stmt, ctx, classification, slot, false)
            }
            _ => Err(Error::internal(
                "a statement over one source ran without its plan",
            )),
        }
    }

    /// LIMIT + OFFSET of a positive LIMIT, for fetch paths that stop early and
    /// leave OFFSET to be applied afterwards; None when either is not a count,
    /// which the general path reports
    pub(crate) fn fetch_limit(stmt: &SelectStatement, ctx: &ExecutionContext) -> Option<usize> {
        let counts = row_counts(stmt, ctx).ok()?;
        let limit = counts.limit.filter(|limit| *limit > 0)?;
        Some(limit.saturating_add(counts.offset))
    }

    /// The rows, made as they are read, and columns a TVF source gives a
    /// statement whose WHERE is `where_clause`: none when it holds for no
    /// row, else the range its conjuncts on the TVF's column allow, up to
    /// `limit`
    pub(super) fn tvf_rows(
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
    pub(super) fn tvf_range_hint(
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
    pub(super) fn tvf_of(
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
    pub(super) fn tvf_columns(tvf_source: &FunctionTableSource) -> Result<Vec<String>> {
        Ok(Self::tvf_source_columns(
            tvf_source,
            &*Self::tvf_of(tvf_source)?,
        ))
    }

    fn tvf_source_columns(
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
    pub(super) fn evaluate_tvf_with_range(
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
    pub(super) fn narrow_tvf_arguments(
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
    pub(super) fn generate_tvf(
        tvf_source: &FunctionTableSource,
        tvf: &dyn crate::functions::tvf::TableValuedFunction,
        args: &[Value],
        ctx: &ExecutionContext,
        limit: Option<usize>,
    ) -> Result<(FunctionRows, Vec<String>)> {
        let made = tvf.generate(args, limit)?;
        let columns = Self::tvf_source_columns(tvf_source, tvf);
        let rows = FunctionRows::new(columns.clone(), made, ctx.deadline_of_call());
        Ok((rows, columns))
    }

    pub(super) fn tvf_arguments(
        tvf_source: &FunctionTableSource,
        ctx: &ExecutionContext,
    ) -> Result<Vec<Value>> {
        tvf_source
            .arguments
            .iter()
            .map(|arg| super::expression::evaluate_once(arg, Some(ctx)))
            .collect()
    }

    /// Execute SELECT without FROM (expressions only)
    fn execute_expression_select(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        classification: &std::sync::Arc<QueryClassification>,
    ) -> SelectResult {
        // classification is passed from caller to avoid redundant cache lookups

        // The one row without columns, unless the WHERE keeps it out
        let mut passes = true;
        if let Some(where_clause) = &stmt.where_clause {
            let where_result = super::expression::evaluate_once(where_clause, Some(ctx))?;
            passes = ExprVM::passes(&where_result)?;
        }

        // Aggregates and windows read the row the WHERE passed, as in
        // SELECT SUM(3+5); over none, an aggregate still answers one row
        if classification.has_aggregation || classification.has_window_functions {
            let mut rows = RowVec::new();
            if passes {
                rows.push((0, Row::from_values(vec![])));
            }
            return self.grouped_select(stmt, ctx, classification, rows, &[], None, None);
        }
        if !passes {
            // Still need to determine column names for the schema
            let columns = CompactArc::new(stmt.columns.iter().map(item_name).collect());
            let result =
                ExecutorResult::with_arc_columns(CompactArc::clone(&columns), RowVec::new());
            let shape = SelectShape::laid_out(Self::result_layout(stmt, &[], None, &columns));
            return Ok((Box::new(result), columns, false, shape));
        }

        let mut columns = Vec::new();
        let mut values = Vec::new();

        for col_expr in &stmt.columns {
            columns.push(item_name(col_expr));
            values.push(super::expression::evaluate_once(col_expr, Some(ctx))?);
        }

        let row = Row::from_values(values);
        let columns = CompactArc::new(columns);
        let mut rows = RowVec::with_capacity(1);
        rows.push((0, row));
        let result = ExecutorResult::with_arc_columns(CompactArc::clone(&columns), rows);

        let shape = SelectShape::laid_out(Self::result_layout(stmt, &[], None, &columns));
        Ok((Box::new(result), columns, false, shape))
    }

    /// Check if ORDER BY or DISTINCT ON references columns not in SELECT
    fn order_by_needs_extra_columns(&self, stmt: &SelectStatement, all_columns: &[String]) -> bool {
        if stmt.order_by.is_empty() && stmt.distinct_on.is_empty() {
            return false;
        }

        // Check if SELECT contains * or t.* - it includes all columns, so ORDER BY is always covered
        // This handles both "SELECT *" and "SELECT *, expr" cases
        let has_star = stmt
            .columns
            .iter()
            .any(|c| matches!(c, Expression::Star(_)));
        if has_star {
            return false;
        }

        // For t.*, check if all ORDER BY columns are covered by the qualified star
        let has_qualified_star = stmt.columns.iter().any(|c| {
            if let Expression::QualifiedStar(qs) = c {
                // Check if the sort keys match this qualifier
                sort_keys(stmt).all(|key| {
                    if let Expression::QualifiedIdentifier(qid) = key {
                        qid.qualifier.value_lower == qs.qualifier.to_lowercase()
                    } else if let Expression::Identifier(_) = key {
                        // Simple identifier might be covered by qualified star
                        true
                    } else {
                        false
                    }
                })
            } else {
                false
            }
        });
        if has_qualified_star {
            return false;
        }

        // A correlated subquery in a sort key reads the parent row, all of
        // it, so every column is carried until the sort has run
        if sort_keys(stmt).any(Self::has_correlated_subqueries) {
            return true;
        }

        // Check if any ORDER BY or DISTINCT ON key is not in SELECT
        let mut sources = None;
        for key in sort_keys(stmt) {
            match key {
                // A name is carried when the sort finds the input column it
                // binds to in an output column, by the rule the sort reads it
                Expression::Identifier(_) | Expression::QualifiedIdentifier(_) => {
                    let OrderKey::Input(qualifier, name) = bind_order_key(key, stmt) else {
                        continue;
                    };
                    let sources = sources.get_or_insert_with(|| {
                        Self::select_sources(&stmt.columns, all_columns, None)
                    });
                    if OutputLayout::uncarried_input(sources, all_columns, qualifier, name)
                        .is_some()
                    {
                        return true;
                    }
                }
                Expression::IntegerLiteral(_) => {}
                // An expression is read from a column of its own, unless a
                // SELECT item computes it. A subquery reads
                // the parent row per row, which the sort does for itself
                other if !Self::has_subqueries(other) => {
                    let key = ExprKey::of(other);
                    if !stmt
                        .columns
                        .iter()
                        .any(|item| ExprKey::of(unaliased_item(item)) == key)
                    {
                        return true;
                    }
                }
                // One the sort evaluates reads its input columns from the row
                other if Self::has_subqueries(other) => {
                    let mut names_input = false;
                    visit_expression_inputs(other, stmt.table_expr.as_deref(), &mut |_, key| {
                        if let OrderKey::Input(qualifier, name) = key {
                            names_input |=
                                input_column_index(all_columns, qualifier, name).is_some();
                        }
                    });
                    if names_input {
                        return true;
                    }
                }
                _ => {}
            }
        }

        false
    }

    /// The distinct values of `column`, lowercase, the table keeps in its
    /// index or volumes; None when it keeps none
    pub(crate) fn distinct_column_values(
        table: &dyn crate::storage::traits::Table,
        column: &str,
        deadline: crate::common::deadline::Deadline,
    ) -> Result<Option<Vec<Value>>> {
        let values = table.get_partition_values(column, deadline)?;
        // A read whose last charge read no clock is checked once more
        deadline.check()?;
        if values.is_some() {
            super::result::DistinctPath::Values.taken();
        }
        Ok(values)
    }

    /// The semantic cache answer to a read committed autocommit `SELECT *`
    /// over one base table, looked up before the statement takes its view.
    /// Only a statement nothing completes or reshapes after its scan is tried
    pub(crate) fn semantic_cache_before_view(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        classification: &QueryClassification,
    ) -> Result<EarlySemantic> {
        let source = match stmt.table_expr.as_deref() {
            Some(Expression::TableSource(source)) => source,
            _ => return Ok(EarlySemantic::NotTried),
        };
        let Some(where_expr) = stmt.where_clause.as_deref() else {
            return Ok(EarlySemantic::NotTried);
        };
        let table_name = source.name.value_lower.as_str();
        if !Self::semantic_source(
            ctx,
            table_name,
            source.as_of.as_ref(),
            classification.is_select_star,
            || classification.semantic_cacheable(ctx.literal_params()),
        ) || classification.has_offset
            || classification.has_cte
            || classification.has_set_operations
            || classification.has_having
            || classification.has_distinct_on
            || ctx.statement_view().is_some()
            || ctx.statement_snapshot().is_some()
            || ctx.query_depth > 0
            || expression_contains_aggregate(where_expr)
            || self.isolation_level() != crate::core::IsolationLevel::ReadCommitted
        {
            return Ok(EarlySemantic::NotTried);
        }
        // The one entry that runs before the name is resolved to a table:
        // the others reach the cache only by a base table's read
        if self.engine.get_view_lowercase(table_name)?.is_some() {
            return Ok(EarlySemantic::NotTried);
        }
        ctx.check_deadline()?;
        let Some(statement) = std::num::NonZeroUsize::new(stmt as *const _ as usize) else {
            return Ok(EarlySemantic::NotTried);
        };
        let miss = SemanticMiss {
            statement,
            simplified: ExpressionSimplifier::new()
                .try_simplify(where_expr)
                .map(Arc::new),
        };
        let Some((stamp, schema)) =
            self.semantic_cache_stamp(table_name, None, |store| store.schema())
        else {
            return Ok(EarlySemantic::Miss(miss));
        };
        let alias = source
            .alias
            .as_ref()
            .map_or(table_name, |alias| alias.value_lower.as_str());
        let predicate = miss.simplified.as_deref().unwrap_or(where_expr);
        let params = classification.where_has_parameters.then(|| ctx.params());
        let output_columns = || {
            CompactArc::new(self.get_output_column_names(
                &stmt.columns,
                schema.column_names_owned(),
                Some(alias),
            ))
        };
        // A statement's own read, which a miss reads ahead
        match self.semantic_cache_answer(
            table_name,
            (&schema, alias),
            predicate,
            params,
            stamp,
            (ctx.deadline_of_call(), true),
            output_columns,
        )? {
            Some((result, _)) => Ok(EarlySemantic::Hit(result)),
            None => Ok(EarlySemantic::Miss(miss)),
        }
    }

    /// Whether the semantic cache answers, and keeps, a read of base table
    /// `table`'s rows: no AS OF point, whole rows asked for (`whole_rows`:
    /// a statement's SELECT *, or a join side with no condition, LIMIT or
    /// OFFSET of its own; the join checks the columns its scan reads once
    /// the table is open), by reads no older than a stamp taken before them, as
    /// a cached subquery's are, and by a filter the cache's rule takes,
    /// asked only once the cheaper checks pass; a CTE of the same name is
    /// not the table the stamp names. Each entry to the cache asks this one
    /// decision
    pub(crate) fn semantic_source(
        ctx: &ExecutionContext,
        table: &str,
        as_of: Option<&AsOfClause>,
        whole_rows: bool,
        filter: impl FnOnce() -> bool,
    ) -> bool {
        whole_rows
            && as_of.is_none()
            && Self::reads_cacheable_rows(ctx)
            && filter()
            && !ctx.has_cte_by_lower(table)
    }

    /// The stamp a semantic cache entry of `table_name` is written under,
    /// taken before the rows it keeps are read, so an entry is never older
    /// than its stamp; None while the cache cannot take one
    pub(crate) fn semantic_write_stamp(
        &self,
        table_name: &str,
        ctx: &ExecutionContext,
    ) -> Option<super::semantic_cache::CacheStamp> {
        self.semantic_cache_stamp(table_name, ctx.statement_view(), |_| ())
            .map(|(stamp, ())| stamp)
    }

    fn small_probe_can_read_ahead(
        &self,
        source: &SimpleTableSource,
        predicate: &Expression,
        stamp: super::semantic_cache::CacheStamp,
    ) -> bool {
        let table = &source.name.value_lower;
        // This bounds speculative work on a partial read, not cache admission.
        if self
            .engine
            .row_count_hint(table)
            .is_none_or(|rows| rows > self.semantic_cache.max_rows())
        {
            return false;
        }
        let scope = source.alias.as_ref().unwrap_or(&source.name);
        self.engine.get_table_schema(table).is_ok_and(|schema| {
            self.engine.schema_epoch() == stamp.schema
                && super::derived_merge::typed_filter_cannot_fail(predicate, &schema, &|name| {
                    name.value_lower == scope.value_lower
                })
        })
    }

    /// Keeps `rows`, the answer over the columns `columns` of `table_name`
    /// to a WHERE the cache's lookup reads as `predicate`, under `stamp`;
    /// `params` are the values of a predicate holding parameters
    pub(crate) fn semantic_write<'r>(
        &self,
        table_name: &str,
        columns: &CompactArc<Vec<String>>,
        rows: impl Iterator<Item = &'r Row>,
        predicate: &Expression,
        params: Option<&[Value]>,
        stamp: super::semantic_cache::CacheStamp,
    ) {
        let predicate = match params {
            Some(params) => match super::prepared_select::parameters_as_literals(predicate, params)
            {
                Some(bound) => bound,
                None => return,
            },
            None => predicate.clone(),
        };
        self.semantic_cache.insert(
            table_name,
            CompactArc::clone(columns),
            rows.cloned().collect(),
            Some(predicate),
            stamp,
        );
    }

    /// The cached answer to `stmt`, a SELECT * of `source` filtered by
    /// `where_expr`, shaped as the table scan shapes the answers it takes
    /// from the cache; None on a miss. `whole`: its reader reads every row,
    /// as [`Self::semantic_cache_answer`] takes it
    #[allow(clippy::too_many_arguments)]
    fn semantic_source_answer(
        &self,
        source: &SimpleTableSource,
        stmt: &SelectStatement,
        where_expr: &Expression,
        params: Option<&[Value]>,
        stamp: super::semantic_cache::CacheStamp,
        ctx: &ExecutionContext,
        whole: bool,
    ) -> Result<Option<SelectOutput>> {
        let table_name = &source.name.value_lower;
        let table = self.prepared_table(table_name, ctx, None)?;
        let all_columns = table.schema().column_names_arc();
        let alias = source.alias.as_ref().map_or(table_name, |a| &a.value_lower);
        let output_columns = || {
            CompactArc::new(self.get_output_column_names(&stmt.columns, &all_columns, Some(alias)))
        };
        let Some((result, columns)) = self.semantic_cache_answer(
            table_name,
            (table.schema(), alias),
            where_expr,
            params,
            stamp,
            (ctx.deadline_of_call(), whole),
            output_columns,
        )?
        else {
            return Ok(None);
        };
        let shape = SelectShape::laid_out(Self::shared_result_layout(
            stmt,
            &all_columns,
            Some(alias),
            &columns,
        ));
        Ok(Some((result, columns, false, shape)))
    }

    /// The cached rows of `table_name` over `schema` whose WHERE the
    /// cache reads as `where_expr`, shown under `output_columns`; `params`
    /// are the values of one holding parameters, which the cache reads as
    /// the literals they are written as; the rows are charged to `deadline`
    /// as they are given. A wider answer is filtered as it is read, unless
    /// `whole`: a reader of every row, which a miss reads ahead, is told of
    /// the filter's error before the answer returns, as the miss tells it
    #[allow(clippy::too_many_arguments)]
    pub(super) fn semantic_cache_answer(
        &self,
        table_name: &str,
        (schema, alias): (&Schema, &str),
        where_expr: &Expression,
        params: Option<&[Value]>,
        stamp: super::semantic_cache::CacheStamp,
        (deadline, whole): (Deadline, bool),
        output_columns: impl FnOnce() -> CompactArc<Vec<String>>,
    ) -> Result<Option<CachedAnswer>> {
        use super::semantic_cache::CacheLookupResult;
        if self.engine.schema_epoch() != stamp.schema {
            return Ok(None);
        }
        let all_columns = schema.column_names_owned();
        let bound;
        let where_expr = match params {
            Some(params) => {
                match super::prepared_select::parameters_as_literals(where_expr, params) {
                    Some(expr) => {
                        bound = expr;
                        &bound
                    }
                    None => return Ok(None),
                }
            }
            None => where_expr,
        };
        match self
            .semantic_cache
            .lookup(table_name, all_columns, Some(where_expr), stamp)
        {
            CacheLookupResult::ExactHit(rows) => {
                // Zero-copy sharing of the cached rows
                let columns = output_columns();
                let result =
                    ExecutorResult::with_arc_columns_shared_rows(CompactArc::clone(&columns), rows);
                Ok(Some((Box::new(result.with_deadline(deadline)), columns)))
            }
            CacheLookupResult::SubsumptionHit { rows, filter, .. } => {
                // Judged as read, so a reader that stops early judges no
                // row past its last; a reader of every row, at once
                let filter = super::prepared_select::narrowing_filter(&filter, schema, alias)?;
                let columns = output_columns();
                let result =
                    NarrowedResult::new(CompactArc::clone(&columns), rows, filter, deadline);
                let result = match whole {
                    true => result.judged()?,
                    false => result,
                };
                Ok(Some((Box::new(result), columns)))
            }
            CacheLookupResult::Miss => Ok(None),
        }
    }

    /// Execute a JOIN source. A GROUP BY + LIMIT join reads its left side in
    /// chunks, each group from one left row: while the groups fall short of
    /// the ones the statement wants and a chunk came full, the next chunk is
    /// joined and its groups follow. Run `apart`, it and each join it holds
    /// keep both columns of a pair they merge
    fn execute_join_source(
        &self,
        join_source: &JoinTableSource,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        classification: &std::sync::Arc<QueryClassification>,
        compiled: Option<&parking_lot::RwLock<CompiledExecution>>,
        apart: bool,
    ) -> SelectResult {
        let reduction = std::cell::Cell::new(None);
        let mut window: Option<(LeftWindow, bool)> = None;
        // After a commit moved the chunks' boundary, under a snapshot that
        // keeps the rows
        let mut consistent_ctx = None;
        // The first chunk's columns, flag and shape, the groups so far and
        // the layout the chunks read the left table in
        type Head = (CompactArc<Vec<String>>, bool, Option<SelectShape>);
        let mut groups: Option<(Head, RowVec, Option<LayoutToken>)> = None;
        let mut fetched = 0usize;
        loop {
            let run_ctx = consistent_ctx.as_ref().unwrap_or(ctx);
            let sent = window.take();
            let asked = sent.as_ref().map_or(0, |(window, _)| window.cap);
            let output = self.execute_join_source_capped(
                join_source,
                stmt,
                run_ctx,
                classification,
                compiled,
                (sent, apart),
                &reduction,
            )?;
            let Some(pass) = reduction.take() else {
                return Ok(output);
            };
            if pass.moved {
                let all = fetched.saturating_add(asked);
                let in_transaction = self.active_transaction.lock().is_some();
                let cap = match in_transaction {
                    true => i64::MAX as usize,
                    false => {
                        let snapshot = self.new_statement_snapshot(
                            crate::core::IsolationLevel::SnapshotIsolation,
                            ctx.statement_view(),
                        )?;
                        consistent_ctx = Some(ctx.with_statement_snapshot(snapshot));
                        all.min(i64::MAX as usize)
                    }
                };
                let restart = LeftWindow {
                    offset: 0,
                    cap,
                    boundary: None,
                };
                window = Some((restart, consistent_ctx.is_some()));
                groups = None;
                fetched = 0;
                continue;
            }
            fetched = fetched.saturating_add(pass.read);
            let full = pass.bounded && pass.read == pass.cap;
            let (result, columns, flag, shape) = output;
            let (head, mut rows, token) = match groups.take() {
                // A first chunk that ends the read or gives enough groups is
                // the answer as it came
                None if !full || result.exact_len().is_some_and(|n| n >= pass.want) => {
                    return Ok((result, columns, flag, shape));
                }
                None => (
                    (columns, flag, shape),
                    Self::materialize_result(result, ctx.deadline_of_call())?,
                    pass.token,
                ),
                Some((head, mut rows, token)) => {
                    same_outer_source(&join_source.left, token, pass.token, true)?;
                    for (_, row) in Self::materialize_result(result, ctx.deadline_of_call())? {
                        rows.push((rows.len() as i64, row));
                    }
                    (head, rows, token)
                }
            };
            if !full || rows.len() >= pass.want {
                let (columns, flag, shape) = head;
                let result = ExecutorResult::with_arc_columns(CompactArc::clone(&columns), rows);
                return Ok((Box::new(result), columns, flag, shape));
            }
            let next = LeftWindow {
                offset: fetched,
                cap: next_left_chunk(fetched, rows.len(), pass.want).min(i64::MAX as usize),
                boundary: pass.last,
            };
            window = Some((next, consistent_ctx.is_some()));
            groups = Some((head, std::mem::take(&mut rows), token));
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::join_next_chunk();
        }
    }

    /// The join programs `slot` holds for `stmt`, the join's statement, as
    /// the schemas now are and for the CTEs `ctx` binds; a slot holding none
    /// for them holds an empty set from now on
    fn prepared_join(
        &self,
        slot: &parking_lot::RwLock<CompiledExecution>,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
    ) -> Option<std::sync::Arc<PreparedJoin>> {
        let epoch = self.engine.schema_epoch();
        let current = |guard: &CompiledExecution| match guard {
            CompiledExecution::PreparedJoin(held)
                if held.validity.holds(&*self.engine, epoch) && held.cte_scope.holds(ctx) =>
            {
                Some(std::sync::Arc::clone(held))
            }
            _ => None,
        };
        let held = current(&slot.read());
        if let Some(held) = held {
            return Some(held);
        }
        let mut guard = slot.write();
        if let Some(held) = current(&guard) {
            return Some(held);
        }
        let validity = self.select_validity(stmt, epoch);
        let held = std::sync::Arc::new(PreparedJoin::new(validity, ctx.cte_scope()));
        *guard = CompiledExecution::PreparedJoin(std::sync::Arc::clone(&held));
        Some(held)
    }

    /// Whether the join's ON is an INNER join's written one, which a WHERE
    /// condition may join without changing what it answers
    fn inner_on(join_source: &JoinTableSource, join_type: &str) -> bool {
        join_source.condition.is_some()
            && join_source.using_columns.is_empty()
            && !["LEFT", "RIGHT", "FULL", "NATURAL", "CROSS"]
                .iter()
                .any(|kind| join_type.contains(kind))
    }

    /// Where a join's runs ask its conditions: the WHERE's `split`, each
    /// side's as the `blocks` wrote it when they hold them, a side read as
    /// rows asking its own without a subquery, and the conditions the blocks
    /// moved, in an INNER join's ON, else on the joined row
    fn join_filters(
        [left, right, cross]: [Option<Expression>; 3],
        blocks: Option<&JoinBlocks>,
        join_source: &JoinTableSource,
        join_type: &str,
    ) -> JoinFilters {
        let sides = match blocks.and_then(|held| held.written.as_ref()) {
            Some([left, right]) => [left.clone(), right.clone()],
            None => [left.clone(), right.clone()],
        };
        // One the blocks read from its source asks them all
        let rows_sides = blocks.map_or([false; 2], |held| held.rows_sides());
        let sourced = blocks.map_or([false; 2], |held| [0, 1].map(|i| held.side_sourced(i)));
        let joined = [&join_source.left, &join_source.right]
            .map(|side| matches!(**side, Expression::JoinSource(_)));
        let plain = [0, 1].map(|i| match !joined[i] && rows_sides[i] && !sourced[i] {
            true => sides[i].as_ref().and_then(|filter| {
                combine_predicates_with_and(
                    flatten_and_predicates(filter)
                        .into_iter()
                        .filter(|part| !Self::has_subqueries(part))
                        .collect(),
                )
            }),
            false => None,
        });
        let (on, moved_cross) = match blocks.and_then(|held| held.moved.clone()) {
            Some(moved) if Self::inner_on(join_source, join_type) => {
                let on = join_source.condition.as_deref().cloned();
                let on = combine_predicates_with_and(on.into_iter().chain([moved]).collect());
                (Some(on), cross.clone())
            }
            Some(moved) => (
                None,
                combine_predicates_with_and(cross.clone().into_iter().chain([moved]).collect()),
            ),
            None => (None, cross.clone()),
        };
        JoinFilters {
            split: [left, right, cross],
            sides,
            plain,
            on,
            cross: moved_cross,
        }
    }

    /// Whether a join keeps its plan, its CTEs bound or inlined, so its
    /// blocks may run; a join with a CTE not named before it runs stays
    /// there; a view only its run names runs under the call that `runs` it
    pub(crate) fn join_keeps_plan(
        &self,
        stmt: &SelectStatement,
        with: &WithClause,
        runs: Option<&ExecutionContext>,
    ) -> bool {
        matches!(stmt.table_expr.as_deref(), Some(Expression::JoinSource(_)))
            && self.named_ctes(with, runs).is_ok()
    }

    /// `join_keeps_plan` for a run, found once by the join `slot` holds for
    /// this context
    fn run_keeps_join_plan(
        &self,
        slot: Option<&parking_lot::RwLock<CompiledExecution>>,
        stmt: &SelectStatement,
        with: &WithClause,
        ctx: &ExecutionContext,
    ) -> bool {
        let epoch = self.engine.schema_epoch();
        let held = slot
            .map(|slot| slot.read())
            .and_then(|guard| match &*guard {
                CompiledExecution::PreparedJoin(held)
                    if held.validity.holds(&*self.engine, epoch) && held.cte_scope.holds(ctx) =>
                {
                    Some(std::sync::Arc::clone(held))
                }
                _ => None,
            });
        match held {
            Some(held) => held.ctes_named(|| self.join_keeps_plan(stmt, with, Some(ctx))),
            None => self.join_keeps_plan(stmt, with, Some(ctx)),
        }
    }

    /// `join_side_schemas` without running anything, its CTEs `with` named
    /// by their bodies, for a caller that reports a join and does not run it
    pub(crate) fn unrun_join_sides(
        &self,
        join: &JoinTableSource,
        with: Option<&WithClause>,
    ) -> Option<JoinSides> {
        let ctx = match with {
            Some(with) => self.named_ctes(with, None).ok()?,
            None => ExecutionContext::new(),
        };
        self.join_side_schemas(join, &ctx, false)
    }

    /// Each side's columns as the join's blocks read them, a base table's
    /// schema or the names a FROM gives any other source, and whether it is
    /// read as rows; a side that is a join, read as rows, has its tables'
    /// columns side by side; a table read AS OF is read as rows. None when a
    /// source is not named without reading it; a view only its run names
    /// runs when the caller `runs`
    pub(crate) fn join_side_schemas(
        &self,
        join_source: &JoinTableSource,
        ctx: &ExecutionContext,
        runs: bool,
    ) -> Option<JoinSides> {
        Some([
            self.join_side(&join_source.left, ctx, runs)?,
            self.join_side(&join_source.right, ctx, runs)?,
        ])
    }

    pub(crate) fn join_side(
        &self,
        expr: &Expression,
        ctx: &ExecutionContext,
        runs: bool,
    ) -> Option<JoinSide> {
        match expr {
            // A table read AS OF is a row source in the table's columns; a
            // view or a CTE of the name has no history to read
            Expression::TableSource(ts) if ts.as_of.is_some() => {
                let schema = self.base_table_side_schema(expr, CteNames::Context(ctx))?;
                let name = get_table_alias_from_expr(expr).map(SmartString::from);
                Some(JoinSide {
                    leaves: smallvec::smallvec![(name, schema, false)],
                    rows: true,
                })
            }
            Expression::TableSource(_)
            | Expression::SubquerySource(_)
            | Expression::ValuesSource(_)
            | Expression::FunctionTableSource(_) => {
                let name = get_table_alias_from_expr(expr).map(SmartString::from);
                let (schema, rows) = match self.base_table_side_schema(expr, CteNames::Context(ctx))
                {
                    Some(schema) => (schema, false),
                    None => (self.join_side_schema(expr, ctx, runs).ok()?, true),
                };
                Some(JoinSide {
                    leaves: smallvec::smallvec![(name, schema, !rows)],
                    rows,
                })
            }
            // Its rows lay out each table's columns in turn, both of a pair
            // a NATURAL or USING join merges among them, then a full join's
            // merged columns
            Expression::JoinSource(join) => {
                let sides = [
                    self.join_side(&join.left, ctx, runs)?,
                    self.join_side(&join.right, ctx, runs)?,
                ];
                let merged = super::prepared_select::merged_leaf(join, &sides).ok()?;
                let mut leaves = smallvec::SmallVec::new();
                for side in sides {
                    leaves.extend(side.leaves);
                }
                leaves.extend(merged);
                Some(JoinSide { leaves, rows: true })
            }
            _ => None,
        }
    }

    /// Whether the ON of `join`, or of a join it holds as a side, holds a
    /// subquery
    pub(crate) fn ons_hold_subqueries(join: &JoinTableSource) -> bool {
        let nested = |side: &Expression| match side {
            Expression::JoinSource(join) => Self::ons_hold_subqueries(join),
            _ => false,
        };
        join.condition.as_deref().is_some_and(Self::has_subqueries)
            || nested(&join.left)
            || nested(&join.right)
    }

    /// Whether a join, `sides` as `join_side_schemas` finds them, runs on its
    /// prepared blocks: named sides, and subqueries in
    /// its ONs, a joined side's included, its WHERE and its output all of the
    /// forms the blocks run; or why not
    pub(crate) fn join_blocks_family(
        &self,
        stmt: &SelectStatement,
        join_source: &JoinTableSource,
        join_type: &str,
        (left_alias, right_alias): (Option<&str>, Option<&str>),
        sides: Option<&JoinSides>,
    ) -> std::result::Result<(), OutOfFamily> {
        let Some(sides @ [left, right]) = sides else {
            return Err("a side not named before it is read");
        };
        let split = [
            SplitSide::of(left_alias, left),
            SplitSide::of(right_alias, right),
        ];
        if let Some(on) = join_source
            .condition
            .as_deref()
            .filter(|on| Self::has_subqueries(on))
        {
            self.join_where_family(on)?;
        }
        // A joined side runs as a join of its own, its ON's subqueries as
        // its blocks
        for side in [&*join_source.left, &*join_source.right] {
            if let Expression::JoinSource(join) = side {
                self.joined_side_family(join)?;
            }
        }
        self.join_output_family(stmt)?;
        // Each WHERE part as its site reads it, the SELECT aliases it names
        // opened over the joined columns the sides lay out
        let columns: Vec<String> = sides.iter().flat_map(JoinSide::column_texts).collect();
        let Some(where_clause) = stmt.where_clause.as_deref() else {
            return Ok(());
        };
        let (left, right, cross) = split_join_where(where_clause, split, join_type);
        let opened = |part: Option<Expression>| {
            part.map(|part| Self::with_select_aliases(stmt, &part, &columns).unwrap_or(part))
        };
        let parts = [opened(left), opened(right), opened(cross)];
        for part in parts.iter().flatten() {
            if Self::has_subqueries(part) {
                self.join_where_family(part)?;
            }
        }
        Ok(())
    }

    /// Why the subqueries of the ON of `join`, a joined side, or of a join it
    /// holds are not all of the forms the prepared blocks run
    fn joined_side_family(&self, join: &JoinTableSource) -> std::result::Result<(), OutOfFamily> {
        if let Some(on) = join
            .condition
            .as_deref()
            .filter(|on| Self::has_subqueries(on))
        {
            self.join_where_family(on)?;
        }
        for side in [&*join.left, &*join.right] {
            if let Expression::JoinSource(join) = side {
                self.joined_side_family(join)?;
            }
        }
        Ok(())
    }

    /// Whether a join's output groups its rows or computes windows over them,
    /// so the grouped blocks or the general path run its subqueries after
    /// the join, never its join blocks
    fn grouped_join_output(stmt: &SelectStatement) -> bool {
        let classification = get_classification(stmt);
        classification.has_aggregation || classification.has_window_functions
    }

    /// Why the subqueries of the SELECT list, the ORDER BY or the DISTINCT ON
    /// of a join are not all of the forms the prepared blocks run over the
    /// joined rows
    fn join_output_family(&self, stmt: &SelectStatement) -> std::result::Result<(), OutOfFamily> {
        if Self::grouped_join_output(stmt) {
            return Ok(());
        }
        let classification = get_classification(stmt);
        let items = stmt
            .columns
            .iter()
            .filter(|c| !matches!(c, Expression::Star(_) | Expression::QualifiedStar(_)))
            .map(unaliased_item);
        let keys = stmt
            .order_by
            .iter()
            .map(|ob| &ob.expression)
            .chain(&stmt.distinct_on);
        let mut found = false;
        for expr in items.chain(keys) {
            if Self::has_subqueries(expr) {
                self.join_where_family(expr)?;
                found = true;
            }
        }
        if !found {
            return Ok(());
        }
        if classification.has_aggregation
            || classification.has_window_functions
            || !stmt.group_by.columns.is_empty()
            || stmt.having.is_some()
        {
            return Err("a grouped statement whose output holds a subquery");
        }
        Ok(())
    }

    /// The program of the WHERE `cross` a join asks at `site` of its joined
    /// rows named `all_columns`, held with the plan when it has one. With
    /// the statement's `blocks`, the WHERE they rewrote; else `cross` as
    /// written, its SELECT aliases opened here, once
    #[allow(clippy::too_many_arguments)]
    fn join_where(
        &self,
        prepared: Option<&PreparedJoin>,
        site: WhereSite,
        stmt: &SelectStatement,
        cross: &Expression,
        all_columns: &[String],
        blocks: Option<&JoinBlocks>,
    ) -> Result<SharedProgram> {
        let compile = || match blocks.and_then(|blocks| Some((blocks, blocks.cross.as_ref()?))) {
            Some((blocks, cross)) => blocks.compile(cross, false, global_registry()),
            None => {
                let resolved = Self::with_select_aliases(stmt, cross, all_columns);
                let cross = resolved.as_ref().unwrap_or(cross);
                super::aggregation::compile_over_slots(
                    cross,
                    all_columns,
                    global_registry(),
                    None,
                    false,
                    None,
                )
            }
        };
        match prepared {
            Some(prepared) => prepared.where_program(site, all_columns, compile),
            None => compile(),
        }
    }

    /// The statement's blocks, prepared once with its plan from its ON, the
    /// WHERE `cross` it asks of the joined rows and the WHERE's conditions on
    /// one side, `side_filters`; none without them
    #[allow(clippy::too_many_arguments)]
    fn statement_blocks(
        &self,
        prepared: Option<&PreparedJoin>,
        stmt: &SelectStatement,
        (join_source, join_type): (&JoinTableSource, &str),
        cross: Option<&Expression>,
        side_filters: [Option<&Expression>; 2],
        (left_alias, right_alias): (Option<&str>, Option<&str>),
        sides: Option<&JoinSides>,
        ctx: &ExecutionContext,
    ) -> Result<Option<std::sync::Arc<JoinBlocks>>> {
        let (Some(prepared), Some(sides)) = (prepared, sides) else {
            return Ok(None);
        };
        let [left_side, right_side] = sides;
        prepared.join_blocks(|| {
            // The WHERE's SELECT aliases open over the columns the sides lay
            // out, as the decision to run blocks read them, then a full
            // join's merged columns
            let merged = super::prepared_select::merged_leaf(join_source, sides)?;
            let merged_names = (merged.iter())
                .flat_map(|(_, schema, _)| schema.columns.iter().map(|c| c.name.clone()));
            let columns: Vec<String> = (left_side.column_texts())
                .chain(right_side.column_texts())
                .chain(merged_names)
                .collect();
            // The equalities of a NATURAL join or a USING list stand for its
            // ON, each column read by its place, as two sides without a name
            // spell theirs alike
            let natural = super::prepared_select::merged_condition(join_source, sides)?;
            let on = natural.as_ref().or(join_source.condition.as_deref());
            // A table side's scan reads only the columns the statement names
            let lower = (sides.iter().flat_map(|side| &side.leaves))
                .flat_map(|(_, schema, _)| schema.columns.iter().map(|c| c.name_lower.as_str()));
            let filters = stmt.where_clause.as_deref().into_iter().chain(on);
            let needed = needed_columns(stmt, filters, lower);
            let opened = cross.map(|cross| {
                Self::with_select_aliases(stmt, cross, &columns).unwrap_or_else(|| cross.clone())
            });
            // A side's conditions come without their qualifier; it is put
            // back, as the index join puts it back on its inner side's. A
            // joined side's keep their tables'
            let qualified = |filter: Option<&Expression>, alias: Option<&str>| {
                filter.map(|f| match alias {
                    Some(alias) => add_table_qualifier(f, alias),
                    None => f.clone(),
                })
            };
            let [left_filter, right_filter] = side_filters;
            let left_filter = qualified(left_filter, left_alias);
            let right_filter = qualified(right_filter, right_alias);
            // The SELECT items and sort keys whose subqueries the blocks run
            let output = !Self::grouped_join_output(stmt);
            let select: Vec<Option<&Expression>> = stmt
                .columns
                .iter()
                .map(|c| Some(unaliased_item(c)).filter(|e| output && Self::has_subqueries(e)))
                .collect();
            let keys: Vec<Option<&Expression>> = stmt
                .order_by
                .iter()
                .map(|ob| Some(&ob.expression).filter(|e| output && Self::has_subqueries(e)))
                .collect();
            let distinct: Vec<Option<&Expression>> = stmt
                .distinct_on
                .iter()
                .map(|key| Some(key).filter(|e| output && Self::has_subqueries(e)))
                .collect();
            let blocks = self.prepare_join_blocks(
                (join_source, on, Self::inner_on(join_source, join_type)),
                opened.as_ref(),
                [left_filter.as_ref(), right_filter.as_ref()],
                [&select, &keys, &distinct],
                |star| joined_aliases(stmt, &columns, star),
                sides,
                (columns.len(), needed),
                ctx,
            )?;
            if let Some(blocks) = blocks.as_ref() {
                blocks.check_output_names(self, stmt)?;
            }
            Ok(blocks)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_join_source_capped(
        &self,
        join_source: &JoinTableSource,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        classification: &std::sync::Arc<QueryClassification>,
        compiled: Option<&parking_lot::RwLock<CompiledExecution>>,
        (left_window, apart): (Option<(LeftWindow, bool)>, bool),
        reduction: &std::cell::Cell<Option<ReductionPass>>,
    ) -> SelectResult {
        // classification is passed from caller to avoid redundant cache lookups

        // Get table aliases for filter pushdown
        let left_alias = get_table_alias_from_expr(&join_source.left);
        let right_alias = get_table_alias_from_expr(&join_source.right);

        // Determine join type early for filter pushdown decisions
        let join_type = join_source.join_type.to_uppercase();
        let left_schema = self.base_table_side_schema(&join_source.left, CteNames::Context(ctx));
        let right_schema = self.base_table_side_schema(&join_source.right, CteNames::Context(ctx));

        // The plan holds what the join compiles. A join whose ON and WHERE
        // subqueries the blocks run runs them so
        let on_subqueries = join_source
            .condition
            .as_deref()
            .is_some_and(Self::has_subqueries);
        let plan = compiled.and_then(|slot| self.prepared_join(slot, stmt, ctx));
        let block_sides = plan.as_ref().and_then(|plan| {
            plan.sides(|| self.join_side_schemas(join_source, ctx, true))
                .cloned()
        });
        let blocks_where = plan.as_ref().is_some_and(|plan| {
            plan.blocks_where(|| {
                self.join_blocks_family(
                    stmt,
                    join_source,
                    &join_type,
                    (left_alias.as_deref(), right_alias.as_deref()),
                    block_sides.as_ref(),
                )
                .is_ok()
            })
        });
        let on_condition: Option<&Expression> = join_source.condition.as_deref();
        let prepared = plan
            .as_deref()
            .filter(|_| (!classification.where_has_subqueries && !on_subqueries) || blocks_where);
        // The sides and the blocks read one snapshot, as correlated probes do
        let snapshot_ctx;
        let ctx = if blocks_where
            && ctx.statement_snapshot().is_none()
            && self.active_transaction.lock().is_none()
        {
            let snapshot =
                self.new_statement_snapshot(self.isolation_level(), ctx.statement_view())?;
            snapshot_ctx = ctx.with_statement_snapshot(snapshot);
            &snapshot_ctx
        } else {
            ctx
        };

        let where_for_join = stmt.where_clause.as_deref();
        // The WHERE split over the columns each side is read with, a joined
        // side's by its tables', as the plan holds it after its first run
        let held = plan.as_deref().and_then(PreparedJoin::held_filters);
        let fresh_split = held.is_none().then(|| {
            let sides = SplitSide::both(
                block_sides.as_ref(),
                [left_alias.as_deref(), right_alias.as_deref()],
                [left_schema.as_deref(), right_schema.as_deref()],
            );
            let (left, right, cross) = match where_for_join {
                Some(where_clause) => split_join_where(where_clause, sides, &join_type),
                None => (None, None, None),
            };
            [left, right, cross]
        });
        let unsplit = [None, None, None];
        let split = match held {
            Some(held) => &held.split,
            None => fresh_split.as_ref().unwrap_or(&unsplit),
        };
        // The statement's blocks, and the one run of them every site calls
        let blocks = match blocks_where {
            true => self.statement_blocks(
                prepared,
                stmt,
                (join_source, join_type.as_str()),
                split[2].as_ref(),
                [split[0].as_ref(), split[1].as_ref()],
                (left_alias.as_deref(), right_alias.as_deref()),
                block_sides.as_ref(),
                ctx,
            )?,
            false => None,
        };
        let where_split = split[0].is_some() || split[1].is_some();
        let built;
        let filters = match held {
            Some(held) => held,
            None => {
                let split = fresh_split.unwrap_or_default();
                let filters = Self::join_filters(split, blocks.as_deref(), join_source, &join_type);
                match plan.as_deref() {
                    Some(plan) => plan.hold_filters(filters),
                    None => {
                        built = filters;
                        &built
                    }
                }
            }
        };
        let [left_filter, right_filter] = &filters.sides;
        let [left_plain, right_plain] = &filters.plain;
        let cross_filter = &filters.cross;
        let on_condition = match &filters.on {
            Some(moved_on) => moved_on.as_ref(),
            None => on_condition,
        };
        // A side read as rows reads its conditions without a block; the
        // blocks ask those of its others that bind as it is read, and the
        // rest of the joined row with the WHERE's conditions on both sides
        let rows_sides = blocks
            .as_deref()
            .map_or([false; 2], |held| held.rows_sides());
        let joined = [&join_source.left, &join_source.right]
            .map(|side| matches!(**side, Expression::JoinSource(_)));
        // One the blocks read from its source asks them all
        let sourced = blocks
            .as_deref()
            .map_or([false; 2], |held| [0, 1].map(|i| held.side_sourced(i)));
        let reads_plain = [0, 1].map(|i| !joined[i] && rows_sides[i] && !sourced[i]);
        let side_plan = |side: usize| plan.as_deref().map(|plan| plan.side_plan(side));
        let bare_plan = |side: usize| plan.as_deref().map(|plan| plan.bare_side_plan(side));
        let blocks_run = match blocks.as_deref() {
            Some(blocks) => Some(self.join_runner(blocks, ctx)?.ok_or_else(|| {
                Error::internal("a table's columns changed while the statement prepared")
            })?),
            None => None,
        };
        let sites = match (blocks.as_deref(), blocks_run.as_ref()) {
            (Some(blocks), Some(run)) => StatementRun::sites(blocks, run),
            _ => None,
        };
        let statement_run = match (blocks.as_deref(), blocks_run.as_ref()) {
            (Some(blocks), Some(run)) => Some(StatementRun::new(blocks, run, sites.as_ref())),
            _ => None,
        };
        // A joined side whose merged pairs the blocks read apart has each pair
        // shown and named as the join's own, which only the standard path does
        let side_merged = blocks
            .as_deref()
            .is_some_and(|held| held.side_merges().next().is_some());
        // Run apart, the output shows both columns of each pair, as only the
        // standard path does; else one the blocks run reads every pair apart
        // and shows it merged
        let output_blocks = blocks.as_deref().filter(|_| !apart);
        let output_apart = !classification.has_aggregation
            && !classification.has_window_functions
            && output_blocks.is_some();
        let side_merged = side_merged && !output_apart;
        let left_read = SideRead {
            filter: match (sourced[0], reads_plain[0]) {
                (true, _) => None,
                (false, true) => left_plain.as_ref(),
                (false, false) => left_filter.as_ref(),
            },
            run: statement_run.map(|run| (run, 0)),
            plan: side_plan(0),
            bare: bare_plan(0),
            apart,
            read_ahead: CacheReadAhead::Off,
        };
        let right_read = SideRead {
            filter: match (sourced[1], reads_plain[1]) {
                (true, _) => None,
                (false, true) => right_plain.as_ref(),
                (false, false) => right_filter.as_ref(),
            },
            run: statement_run.map(|run| (run, 1)),
            plan: side_plan(1),
            bare: bare_plan(1),
            apart,
            read_ahead: CacheReadAhead::Off,
        };
        let where_blocks = statement_run.and_then(|run| run.site(false));
        let pair_blocks = statement_run.and_then(|run| run.site(true));
        // The result a held output builds, its blocks told how many rows ask
        let output_result = |output: &JoinOutput, rows: RowVec, applied: bool| {
            if let Some(run) = &blocks_run {
                run.ask_rows(Some(rows.len()));
            }
            Self::join_output_result(output, rows, applied, ctx, blocks_run.as_ref())
        };
        // A WHERE that keeps no row joins no rows whatever the join type; the
        // sides run with no rows only to name their columns
        let never = where_for_join
            .as_ref()
            .filter(|_| !classification.where_has_subqueries)
            .is_some_and(|w| true_for_no_row(w, ctx, global_registry()));

        let shape = JoinShape {
            stmt,
            classification,
            join: join_source,
            condition: on_condition,
            join_type: &join_type,
            aliases: [left_alias.as_deref(), right_alias.as_deref()],
            filters: [left_filter.as_ref(), right_filter.as_ref()],
            cross_filter: cross_filter.as_ref(),
            rows_sides,
            blocks: statement_run.is_some(),
            ctes: CteNames::Context(ctx),
            sides: block_sides.as_ref(),
        };
        let planned;
        let join_plan = match prepared {
            Some(prepared) => prepared.join_plan(|| self.plan_join(&shape))?,
            None => {
                planned = self.plan_join(&shape)?;
                &planned
            }
        };
        // A GROUP BY + LIMIT reads the left side in a chunk, then the right
        // side narrowed by its keys
        let semijoin_limit = join_plan
            .reduction
            .as_ref()
            .and_then(|keys| Self::semijoin_reduction(stmt, &join_type, keys, Some(ctx)));

        let (left_rows, left_columns, right_rows, right_columns) = if never {
            // Not every side honours the filter or the limit, so its rows are
            // dropped and only its columns kept. The filter reads no column,
            // as a side knows only its own
            let none = Expression::BooleanLiteral(BooleanLiteral {
                token: dummy_token("FALSE", TokenType::Keyword),
                value: false,
            });
            // Each read as the blocks check it, without the side's own filter
            let columns_of = |expr: &Expression, side: SideRead<'_>| {
                let side = SideRead {
                    filter: None,
                    ..side
                };
                self.read_join_side(expr, ctx, side, Some(&none), Some(0), 0)
                    .map(|(_, columns, _, _)| columns)
            };
            // The blocks name the sides' columns and bound the WHERE when
            // they prepared; without them each side is read for its names
            let (left_cols, right_cols) = match (statement_run, block_sides.as_ref()) {
                (Some(run), Some(sides)) => {
                    let reads = [
                        (&join_source.left, left_read),
                        (&join_source.right, right_read),
                    ];
                    for (i, (entry, side)) in reads.into_iter().enumerate() {
                        match (rows_sides[i], &**entry) {
                            // A table side still has the columns they were prepared over
                            (false, Expression::TableSource(ts)) => {
                                let schema = self.engine.get_table_schema(&ts.name.value_lower)?;
                                run.blocks.side_fits(i, &schema)?;
                            }
                            // Any other is read as the general path reads it, none of
                            // its conditions asked: a derived table to its last row
                            _ => {
                                let name = get_table_alias_from_expr(entry).unwrap_or_default();
                                let read = self.join_side_source_rows(
                                    run.blocks,
                                    i,
                                    (name.as_str(), ctx),
                                    (Some(0), 0),
                                )?;
                                if read.is_none() {
                                    let side = SideRead {
                                        filter: None,
                                        run: None,
                                        apart: side.apart || rows_sides[i],
                                        ..side
                                    };
                                    // A table function generates no row, as the
                                    // source read above takes one
                                    let limit =
                                        matches!(&**entry, Expression::FunctionTableSource(_))
                                            .then_some(0);
                                    let (rows, ..) =
                                        self.read_join_side(entry, ctx, side, None, limit, 0)?;
                                    run.blocks.rows_fit(i, &name, rows.columns())?;
                                    if let Expression::SubquerySource(_) = &**entry {
                                        Self::materialize_result(rows, ctx.deadline_of_call())?;
                                    }
                                }
                            }
                        }
                    }
                    let names = |side: &JoinSide| -> Vec<String> { side.column_texts().collect() };
                    (names(&sides[0]), names(&sides[1]))
                }
                _ => {
                    let left_cols = columns_of(&join_source.left, left_read)?;
                    let right_cols = columns_of(&join_source.right, right_read)?;
                    if let Some(where_clause) = &where_for_join {
                        let joined: Vec<String> =
                            left_cols.iter().chain(&right_cols).cloned().collect();
                        Self::bind_empty_where(stmt, where_clause, &joined)?;
                    }
                    (left_cols, right_cols)
                }
            };
            (
                CompactArc::new(Vec::new()),
                left_cols,
                CompactArc::new(Vec::new()),
                right_cols,
            )
        } else if let Some(plan) = semijoin_limit {
            // A later chunk goes on with the reduction an earlier one took
            let grouped_probe = join_plan.probes[0]
                .as_ref()
                .filter(|_| join_plan.grouped_index && left_window.is_none());
            if let Some(probe) = grouped_probe
                && let Some(result) = self.try_grouped_index_join(
                    stmt,
                    ctx,
                    join_source,
                    &join_type,
                    right_alias.as_deref(),
                    left_read,
                    right_filter.as_ref(),
                    cross_filter.as_ref(),
                    prepared,
                    (&plan, probe),
                )?
            {
                return Ok(result);
            }
            // Semi-join reduction for INNER/LEFT JOIN + GROUP BY: fetch the left
            // side with the limit, then the right side through an IN filter on
            // the join key (uses the index)
            let SemijoinReduction {
                cap,
                want,
                left_key_col,
                right_key_col,
                ..
            } = plan;
            let (window, consistent) = left_window.unwrap_or((
                LeftWindow {
                    offset: 0,
                    cap,
                    boundary: None,
                },
                false,
            ));
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::test_failpoints::join_side_ran();
            let Some((left_result, left_cols, left_bounded, left_token)) =
                self.left_chunk(&join_source.left, ctx, left_read, &window, consistent)?
            else {
                reduction.set(Some(ReductionPass::moved()));
                let none = ExecutorResult::new(Vec::new(), RowVec::new());
                return Ok((Box::new(none), CompactArc::new(Vec::new()), false, None));
            };
            // A read after its boundary row goes on from where it stands
            let left_rows = match window.offset {
                0 => Self::materialize_result_arc(left_result, ctx.deadline_of_call())?,
                _ => CompactArc::new(
                    Self::materialize_result(left_result, ctx.deadline_of_call())?
                        .into_iter()
                        .map(|(_, row)| row)
                        .collect(),
                ),
            };
            let left_key_idx = find_sole_column(&left_key_col, &left_cols);
            let join_key_values: Vec<Value> = if let Some(idx) = left_key_idx {
                left_rows
                    .iter()
                    .filter_map(|row| row.get(idx).cloned())
                    .filter(|v| !v.is_null())
                    .collect()
            } else {
                Vec::new()
            };
            let keys_in = match join_key_values.is_empty() {
                true => None,
                false => self.build_in_filter_expression(&right_key_col, &join_key_values),
            };
            #[cfg(any(test, feature = "test-failpoints"))]
            crate::test_failpoints::join_side_ran();
            let right_read = SideRead {
                read_ahead: CacheReadAhead::Whole,
                ..right_read
            };
            let (right_result, right_cols, _, _) = self.read_join_side(
                &join_source.right,
                ctx,
                right_read,
                keys_in.as_ref(),
                None,
                0,
            )?;
            let right_rows = Self::materialize_result_arc(right_result, ctx.deadline_of_call())?;
            reduction.set(Some(ReductionPass {
                cap: window.cap,
                read: left_rows.len(),
                bounded: left_bounded,
                last: left_rows.last().cloned(),
                token: left_token,
                want,
                moved: false,
            }));
            (left_rows, left_cols, right_rows, right_cols)
        } else {
            // Check if we can use Index Nested Loop Join
            // This optimization avoids materializing the right side entirely.
            // The join is chosen alike whatever reads its rows: an aggregate
            // or a window takes the index join's rows as it takes the hash join's
            let pushed_limit = self.pushed_join_limit(stmt, Some(ctx), classification, &join_type);
            // An INNER join without a limit narrows its inner side by a table's
            // candidates only for an outer side found small once it runs
            let small_outer = pushed_limit.is_none() && join_type == "INNER";
            let picked = {
                let left_is_table = left_schema.is_some();
                let right_is_table = right_schema.is_some();
                // The probe a side offers, when this run takes it
                let probe = |side: usize, outer_materialized: bool| {
                    join_plan.probes[side].as_ref().and_then(|probe| {
                        let bounded = pushed_limit.is_some();
                        self.probe_strategy(probe, bounded, small_outer, outer_materialized)
                    })
                };
                pick_index_join_side(
                    &join_type,
                    right_is_table,
                    right_filter.is_some(),
                    left_filter.is_some(),
                    probe(0, !left_is_table),
                    || probe(1, !right_is_table),
                    || {
                        let sides = [&*join_source.left, &*join_source.right];
                        let filters = [left_filter.as_ref(), right_filter.as_ref()];
                        let shares =
                            self.join_side_shares(plan.as_deref(), sides, filters, ctx.params());
                        self.right_small_beside(sides, shares)
                    },
                    |(_, strategy, _, _)| matches!(strategy, IndexLookupStrategy::PrimaryKey),
                )
            };
            // A swapped join reads the right side as its outer, with its filter
            let (index_nl_info, nl_right_filter, swapped) = match picked {
                Some((info, true)) => (Some(info), left_filter.clone(), true),
                picked => (picked.map(|(info, _)| info), right_filter.clone(), false),
            };

            // A join the inner table stops answering leaves through the label
            // to the hash join below, with the side it ran and its context
            let mut prepared_side: Option<PreparedSide> = None;
            let mut prepared_ctx: Option<ExecutionContext> = None;
            // The small outer's keys the inner side's read is narrowed by
            let mut inner_keys: Option<Expression> = None;
            'index_nl: {
                let Some((table_name, lookup_strategy, inner_col, outer_col)) = index_nl_info
                else {
                    break 'index_nl;
                };
                let small_outer = small_outer
                    && matches!(lookup_strategy, IndexLookupStrategy::TableEquality { .. });
                // Index Nested Loop path: stream outer side for early termination
                // When swapped, execute right side as outer (with original right filter, now in outer_read)
                let outer_expr = if swapped {
                    &join_source.right
                } else {
                    &join_source.left
                };

                // JOIN KEY EQUIVALENCE OPTIMIZATION:
                // When right filter references the inner join key column, we can push an
                // equivalent filter to the outer side. This dramatically reduces iterations.
                //
                // Example: SELECT * FROM users u JOIN orders o ON u.id = o.user_id WHERE o.user_id IN (1,2,3)
                //
                // Without optimization: Scan ALL 10000 users, lookup orders for each, filter by user_id
                // With optimization: Scan only users with id IN (1,2,3), then lookup their orders
                //
                // The join condition u.id = o.user_id means:
                //   Filter "o.user_id IN (1,2,3)" is equivalent to "u.id IN (1,2,3)" for join results
                // A small outer keeps the filter the standard join gives it
                // The equivalence holds only for two keys of one type or both
                // numbers: a comparison reads a constant against each by its own type
                let same_family = || {
                    let column_type = |expr: &Expression, column: &str| {
                        let name = bare_name(column);
                        self.base_table_side_schema(expr, CteNames::Context(ctx))
                            .and_then(|schema| schema.get_column_type(name))
                    };
                    let inner_expr = if swapped {
                        &join_source.left
                    } else {
                        &join_source.right
                    };
                    match (
                        column_type(inner_expr, &inner_col),
                        column_type(outer_expr, &outer_col),
                    ) {
                        (Some(inner), Some(outer)) => {
                            inner == outer || (inner.is_numeric() && outer.is_numeric())
                        }
                        _ => false,
                    }
                };
                // The inner filter's conjuncts a subquery holds stay with the
                // blocks that read them on their own side
                let transferable = nl_right_filter.as_ref().and_then(|right_f| {
                    combine_predicates_with_and(
                        flatten_and_predicates(right_f)
                            .into_iter()
                            .filter(|pred| !Self::has_subqueries(pred))
                            .collect(),
                    )
                });
                let outer_extra = if small_outer {
                    None
                } else if let Some(ref right_f) = transferable {
                    // Only a filter whose one column is the inner key holds on the outer key
                    let key = extract_base_column_name(&inner_col);
                    let (mut refs, mut is_key) = (0, false);
                    let read = visit_column_refs(right_f, &mut |column| {
                        refs += 1;
                        is_key = match column {
                            Expression::Identifier(id) => id.value_lower == key.as_str(),
                            Expression::QualifiedIdentifier(q) => {
                                q.name.value_lower == key.as_str()
                            }
                            _ => false,
                        };
                    });
                    let key_alone = read && refs == 1 && is_key;
                    if key_alone && same_family() {
                        // Create equivalent filter for outer side by substituting the column
                        substitute_filter_column(right_f, &inner_col, &outer_col)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let outer_read = if swapped { right_read } else { left_read };

                // The limit the join is bounded by, decided with the strategy
                let join_limit = pushed_limit;

                // The outer side is fetched in chunks: the first one is the limit
                // plus an eighth of slack, so the odd outer row without a match
                // needs no second fetch, and the join below fetches more when it
                // stops short. Only a plain table takes the limit and can be
                // fetched again from an offset; the fetch says whether it did.
                // One snapshot serves every outer fetch and the inner probes
                // Read committed is the cheap default; snapshot isolation costs
                // about two microseconds per join, so it is taken only when a
                // continuation finds that a commit moved rows under it
                let mut snapshot = match ctx.statement_snapshot() {
                    Some(snapshot) => snapshot.clone(),
                    None => {
                        self.new_statement_snapshot(self.isolation_level(), ctx.statement_view())?
                    }
                };
                let mut ctx_join = ctx.with_statement_snapshot(snapshot.clone());
                if small_outer {
                    #[cfg(any(test, feature = "test-failpoints"))]
                    crate::test_failpoints::join_side_ran();
                    let (result, columns, _, _) =
                        self.read_join_side(outer_expr, &ctx_join, outer_read, None, None, 0)?;
                    // A small outer's keys narrow the inner side to the rows
                    // its candidates name; the standard join runs either way
                    let rows = match PreparedRows::read_small(result)? {
                        PreparedRows::Shared(rows) => {
                            let inner_alias = if swapped {
                                left_alias.as_deref().unwrap_or(&table_name)
                            } else {
                                right_alias.as_deref().unwrap_or(&table_name)
                            };
                            let inner_schema = if swapped {
                                left_schema.as_deref()
                            } else {
                                right_schema.as_deref()
                            };
                            let inner_type = |column: &str| {
                                inner_schema.and_then(|s| s.get_column_type(bare_name(column)))
                            };
                            // A literal list for the IN list path: integer keys narrow
                            // any column, others only one of their own type, NaN none
                            let mut members_of = |(inner_col, outer_col): &(String, String)| {
                                let idx = find_sole_column(outer_col, &columns)?;
                                let inner_type = inner_type(inner_col);
                                let mut seen = ValueSet::default();
                                let mut keys = Vec::new();
                                for key in rows.iter().filter_map(|row| row.get(idx)) {
                                    let narrows = match key {
                                        Value::Null(_) => continue,
                                        Value::Integer(_) => true,
                                        Value::Text(_) => inner_type == Some(DataType::Text),
                                        Value::Float(f) => {
                                            !f.is_nan() && inner_type == Some(DataType::Float)
                                        }
                                        Value::Timestamp(_) => {
                                            inner_type == Some(DataType::Timestamp)
                                        }
                                        _ => false,
                                    };
                                    if !narrows {
                                        return None;
                                    }
                                    if seen.insert(key.clone()) {
                                        keys.push(key.clone());
                                    }
                                }
                                Self::in_list_expression(side_column(inner_alias, inner_col), &keys)
                            };
                            // Each key pair of the ON narrows by its own list; a
                            // pair whose keys narrow nothing leaves the others
                            let probe = join_plan.probes[usize::from(swapped)].as_ref();
                            let pairs = probe.map(|probe| &probe.keys[..]).unwrap_or_default();
                            let mut members: Vec<Expression> =
                                pairs.iter().filter_map(&mut members_of).collect();
                            // The rows an index over the pairs' columns names for
                            // the outer keys go first, read by their keys
                            let named = self.tuple_members(
                                (&snapshot, ctx),
                                &table_name,
                                inner_alias,
                                pairs,
                                &rows,
                                &columns,
                            )?;
                            if let Some(named) = named {
                                members.insert(0, named);
                            }
                            if let Some(members) = combine_predicates_with_and(members) {
                                inner_keys = Some(members);
                                #[cfg(any(test, feature = "test-failpoints"))]
                                crate::test_failpoints::small_outer_joined();
                            }
                            PreparedRows::Shared(rows)
                        }
                        rows => rows,
                    };
                    prepared_side = Some(PreparedSide {
                        rows,
                        columns,
                        is_right: swapped,
                    });
                    prepared_ctx = Some(ctx_join);
                    break 'index_nl;
                }
                // The inner table opens before the outer side is read, so one
                // whose index is no longer the planned one joins by hash with
                // nothing read twice
                #[cfg(feature = "test-failpoints")]
                if statement_run.is_some() {
                    crate::test_failpoints::join_side_opening();
                }
                let Some(inner_table) = self.index_join_inner(
                    &snapshot,
                    ctx,
                    &table_name,
                    &lookup_strategy,
                    &inner_col,
                    None,
                )?
                else {
                    break 'index_nl;
                };
                // An explicit transaction reads through its own transaction, whose
                // isolation may let a commit move rows between two fetches, so
                // the outer side is fetched whole there
                let in_explicit_transaction = self.active_transaction.lock().is_some();
                let mut outer_limit = if in_explicit_transaction {
                    None
                } else {
                    join_limit.map(|l| {
                        let l = l as usize;
                        l.saturating_add(l / 16).max(100)
                    })
                };

                // Execute outer side with limit optimization for true early
                // termination; without a limit the join below collects every
                // joined row, reading the outer side whole. The blocks are
                // asked the outer side's rows, which a read in steps only bounds
                let outer_read = SideRead {
                    read_ahead: match (outer_limit, &blocks_run) {
                        (Some(_), None) => CacheReadAhead::FirstRows,
                        _ => CacheReadAhead::for_consumer(join_limit.is_none()),
                    },
                    ..outer_read
                };
                #[cfg(any(test, feature = "test-failpoints"))]
                crate::test_failpoints::join_side_ran();
                let (outer_result, outer_cols, outer_bounded, outer_token) = self.read_join_side(
                    outer_expr,
                    &ctx_join,
                    outer_read,
                    outer_extra.as_ref(),
                    outer_limit,
                    0,
                )?;
                if !outer_bounded {
                    outer_limit = None;
                }

                // The outer key's column; a name more than one column could
                // mean leaves the join to the hash join below
                let outer_key_idx = find_sole_column(&outer_col, &outer_cols);

                if let Some(outer_idx) = outer_key_idx {
                    let inner_token = inner_table.layout_token();
                    let inner_schema = inner_table.schema();
                    if let Some(run) = statement_run {
                        run.blocks
                            .side_fits(usize::from(!swapped), &inner_table.schema_arc())?;
                    }
                    // The WHERE's conditions on the inner table, fetched through
                    // when its scan takes them whole, else asked with the residual
                    let inner_taken = match statement_run {
                        Some(run) => self.join_side_filter(
                            run.blocks,
                            run.run,
                            usize::from(!swapped),
                            &*inner_table,
                            &ctx_join,
                        )?,
                        None => None,
                    };
                    let taken = inner_taken.is_some();
                    #[cfg(feature = "test-failpoints")]
                    if taken {
                        crate::test_failpoints::inner_fetch_filtered();
                    }

                    // Build inner columns list (qualified)
                    // When swapped, inner table alias is the original left alias
                    let inner_alias = if swapped {
                        left_alias.as_deref().unwrap_or(&table_name)
                    } else {
                        right_alias.as_deref().unwrap_or(&table_name)
                    };
                    let inner_cols: Vec<String> = inner_schema
                        .columns
                        .iter()
                        .map(|col| qualified(inner_alias, &col.name))
                        .collect();

                    // Joined rows read the sides in the statement's order
                    let (left_cols, right_cols) = if swapped {
                        (&inner_cols, &outer_cols)
                    } else {
                        (&outer_cols, &inner_cols)
                    };
                    let all_columns = {
                        let mut all = left_cols.clone();
                        all.extend(right_cols.iter().cloned());
                        all
                    };

                    // The probe answers one equality out of the ON clause, so
                    // the whole clause is asked of each pair it returns, next
                    // to the filter the WHERE put on the inner table. The
                    // operator asks it where the pair is formed, so a pair it
                    // turns away leaves an outer row still unmatched. The
                    // filter is built per pass since the operator owns it
                    // The inner key column, checked on each fetched row in
                    // place of the equality the residual filter leaves out
                    let inner_key_idx = inner_cols
                        .iter()
                        .position(|c| eq_names(bare_name(c), &inner_col));
                    #[cfg(feature = "test-failpoints")]
                    crate::test_failpoints::join_inner_opened();
                    // The program is held with the plan, by the key equality
                    // it leaves out and the columns it reads
                    let compile_residual = || -> Result<BuiltPrograms> {
                        // With the statement's blocks, the clauses they
                        // rewrote, over the scope's names for each side
                        let (on, outer_names, inner_names, inner_filter) = match blocks.as_deref() {
                            Some(blocks) => {
                                let (outer, inner) = match swapped {
                                    true => (&blocks.right, &blocks.left),
                                    false => (&blocks.left, &blocks.right),
                                };
                                let inner_filter = match taken {
                                    true => None,
                                    false => blocks.sides[usize::from(!swapped)].clone(),
                                };
                                (blocks.on.as_ref(), outer, inner, inner_filter)
                            }
                            None => (
                                on_condition,
                                &outer_cols,
                                &inner_cols,
                                nl_right_filter
                                    .as_ref()
                                    .map(|rf| add_table_qualifier(rf, inner_alias)),
                            ),
                        };
                        // The equality the probe answers is left out, so
                        // only the rest of the clause is asked of each pair
                        let rest = on.and_then(|on| match swapped {
                            true => index_join_residual(
                                on,
                                inner_names,
                                outer_names,
                                (inner_key_idx, Some(outer_idx)),
                            ),
                            false => index_join_residual(
                                on,
                                outer_names,
                                inner_names,
                                (Some(outer_idx), inner_key_idx),
                            ),
                        });
                        let combined = match (rest, inner_filter) {
                            (Some(on), Some(f)) => Some(Expression::Infix(InfixExpression::new(
                                Token::new(TokenType::Operator, "AND", Position::default()),
                                Box::new(on),
                                "AND".to_string(),
                                Box::new(f),
                            ))),
                            (Some(on), None) => Some(on),
                            (None, Some(f)) => Some(f),
                            (None, None) => None,
                        };
                        combined
                            .map(|expr| match blocks.as_deref() {
                                Some(blocks) => blocks.compile(&expr, true, global_registry()),
                                None => super::aggregation::compile_over_pair(
                                    &expr, left_cols, right_cols,
                                ),
                            })
                            .into_iter()
                            .collect()
                    };
                    let build_residual_filter = || -> Result<Option<JoinFilter>> {
                        let read = |programs: &[SharedProgram]| {
                            programs.first().map(|p| {
                                JoinFilter::from_program(CompactArc::clone(p)).with_context(ctx)
                            })
                        };
                        Ok(match &prepared {
                            Some(prepared) => prepared.programs(
                                |held| {
                                    matches!(held, JoinProgramKey::IndexResidual {
                                        swapped: s, outer_col: oc, inner_col: ic,
                                        outer_cols: ocs, inner_cols: ics, inner_taken: t,
                                    } if *s == swapped && *oc == outer_col && *ic == inner_col
                                        && *ocs == outer_cols && *ics == inner_cols && *t == taken)
                                },
                                || JoinProgramKey::IndexResidual {
                                    swapped,
                                    outer_col: outer_col.clone(),
                                    inner_col: inner_col.clone(),
                                    outer_cols: outer_cols.clone(),
                                    inner_cols: inner_cols.clone(),
                                    inner_taken: taken,
                                },
                                compile_residual,
                                read,
                            )?,
                            None => read(&compile_residual()?),
                        })
                    };

                    // Execute Index Nested Loop Join using operators
                    // Use batch version for NO LIMIT (reduces lock overhead from O(N) to O(1))
                    // Use streaming version for LIMIT queries (supports early termination)

                    let op_join_type = OperatorJoinType::parse(&join_type);

                    // Try to push projection into the join operator for ~2.3x speedup
                    // Eligibility: no cross filter, no ORDER BY, DISTINCT ON keys
                    // the projection carries, no aggregation/window, simple
                    // column references only
                    // Note: JoinProjection uses ColumnSource enum to preserve SELECT column order
                    // regardless of whether the join was swapped (outer/inner assignment)
                    let projection_pushdown = if cross_filter.is_none()
                        && stmt.order_by.is_empty()
                        && !classification.has_aggregation
                        && !classification.has_window_functions
                    {
                        compute_join_projection(&stmt.columns, &outer_cols, &inner_cols)
                    } else {
                        None
                    };
                    // Where each projected column comes from in the joined
                    // row, for DISTINCT ON to read the projected rows by
                    let pushdown_sources: Option<LayoutSources> = projection_pushdown
                        .as_ref()
                        .filter(|_| !stmt.distinct_on.is_empty())
                        .map(|proj| {
                            use crate::executor::operators::index_nested_loop::ColumnSource as Side;
                            proj.columns
                                .iter()
                                .enumerate()
                                .map(|(item, side)| ColumnSource {
                                    item: Some(item),
                                    input: Some(match (*side, swapped) {
                                        (Side::Outer(idx), false) | (Side::Inner(idx), true) => idx,
                                        (Side::Outer(idx), true) => inner_cols.len() + idx,
                                        (Side::Inner(idx), false) => outer_cols.len() + idx,
                                    }),
                                })
                                .collect()
                        });
                    let projection_pushdown = projection_pushdown.filter(|_| {
                        pushdown_sources.as_ref().is_none_or(|sources| {
                            stmt.distinct_on
                                .iter()
                                .all(|key| match bind_order_key(key, stmt) {
                                    OrderKey::Ordinal(_) => true,
                                    key => OutputLayout::position_over(sources, &all_columns, &key)
                                        .is_some(),
                                })
                        })
                    });

                    // A cross-table WHERE filter counts toward LIMIT, so it is
                    // applied per joined row rather than after collection
                    let mut cross_row_filter = match cross_filter {
                        Some(cross) => Some(JoinedWhere::new(
                            self.join_where(
                                prepared,
                                WhereSite::IndexJoin,
                                stmt,
                                cross,
                                &all_columns,
                                blocks.as_deref(),
                            )?,
                            blocks_run.as_ref(),
                            ctx,
                        )),
                        None => None,
                    };
                    if let Some(run) = &blocks_run {
                        run.ask_rows(outer_result.estimated_count());
                    }
                    // An aggregate reads the joined rows in parts as the join
                    // makes them, under the general path's conditions; the
                    // blocks were told the rows they ask before the join
                    let parts_shape = classification.has_aggregation && !(side_merged && !apart);
                    let family = match parts_shape {
                        true => match self.parts_family(
                            plan.as_deref(),
                            (stmt, classification),
                            ctx,
                            &all_columns,
                            (left_cols.len(), blocks.as_deref(), side_merged),
                        )? {
                            // A merge here keeps the gathered path
                            FamilyParts::Blocks(_, Some(_)) => FamilyParts::Gathered,
                            family => family,
                        },
                        false => FamilyParts::Gathered,
                    };
                    let in_parts = parts_shape && family.in_parts();
                    let family = family.held().0;
                    let mut result_rows = RowVec::new();
                    // Whether the join kept the rows its ORDER BY's top-N holds
                    let mut joined_top = false;
                    // A primary key join without a limit fetches its rows in one
                    // batch; an index lookup streams, which costs less than the
                    // batch's key maps for it
                    let batch = join_limit.is_none()
                        && matches!(lookup_strategy, IndexLookupStrategy::PrimaryKey);
                    if !batch {
                        // Streaming INL for early termination with LIMIT. When the
                        // joined rows stop short of the limit and the outer chunk
                        // was full, the next pass continues with the outer rows
                        // after the chunk, sized from the match rate so far
                        let mut outer_result = outer_result;
                        let mut inner_table = Some(inner_table);
                        let mut fetched = 0usize;
                        let mut consistent = false;
                        loop {
                            let outer_op: Box<dyn Operator> =
                                Box::new(QueryResultOperator::new(outer_result, outer_cols.len()));
                            let table = match inner_table.take() {
                                Some(table) => table,
                                None => match self.index_join_inner(
                                    &snapshot,
                                    ctx,
                                    &table_name,
                                    &lookup_strategy,
                                    &inner_col,
                                    Some(inner_token),
                                )? {
                                    Some(table) => table,
                                    // The rows joined so far are dropped too
                                    None => break 'index_nl,
                                },
                            };
                            JoinPath::IndexNestedLoop.taken();
                            let mut op = IndexNestedLoopJoinOperator::new(
                                outer_op,
                                table,
                                inner_cols.len(),
                                op_join_type,
                                outer_idx,
                                lookup_strategy.clone(),
                                build_residual_filter()?,
                            )
                            .with_inner_key(inner_key_idx)
                            .with_blocks(pair_blocks)
                            .with_deadline(ctx.deadline_of_call());
                            if let Some(Some(filter)) = &inner_taken {
                                op = op.with_inner_filter(filter.clone_box());
                            }
                            if swapped {
                                op = op.with_outer_on_right();
                            }
                            // A swap is chosen by estimates; a probe past the
                            // cap a join without a limit fills shows one wrong
                            let keeps_outer = swapped && join_limit.is_none();
                            if keeps_outer {
                                op = op.with_probe_cap(EQUALITY_CANDIDATE_CAP);
                            }
                            if let Some(ref proj) = projection_pushdown {
                                op = op.with_projection(proj.columns.clone());
                            }
                            // With no limit, no probe cap and the inner key known,
                            // the join never falls back, so no row read is undone
                            if in_parts
                                && join_limit.is_none()
                                && !keeps_outer
                                && inner_key_idx.is_some()
                            {
                                let stream = JoinStream::of_index(op)?;
                                let where_ = (cross_row_filter, where_blocks);
                                let source = JoinedRows::new(stream, where_, ctx);
                                return self.aggregate_joined(
                                    plan.as_deref(),
                                    stmt,
                                    ctx,
                                    source,
                                    &all_columns,
                                    (classification, family),
                                );
                            }
                            Self::collect_join_rows(
                                &mut op,
                                join_limit,
                                cross_row_filter.as_mut(),
                                where_blocks,
                                &mut result_rows,
                            )?;
                            // A probe the inner table could not answer: the rows
                            // joined so far are dropped, and the whole join runs
                            // once more on the hash path
                            if op.needs_fallback() {
                                // A join that kept its outer rows hands them on, so
                                // its outer side is read once
                                if keeps_outer {
                                    let rows = op.take_outer_rows();
                                    drop(op);
                                    prepared_side = Some(PreparedSide {
                                        rows: PreparedRows::Shared(CompactArc::new(rows)),
                                        columns: outer_cols.clone(),
                                        is_right: swapped,
                                    });
                                    prepared_ctx = Some(ctx_join.clone());
                                }
                                break 'index_nl;
                            }
                            let lim = join_limit.unwrap_or(0) as usize;
                            let cap = match outer_limit {
                                Some(cap) if op.outer_rows_seen() == cap => cap,
                                _ => break,
                            };
                            if result_rows.len() >= lim {
                                break;
                            }
                            let boundary = op.last_outer_row().cloned();
                            fetched = fetched.saturating_add(cap);
                            let missing = lim - result_rows.len();
                            let rate = result_rows.len() as f64 / fetched as f64;
                            let estimate = if rate > 0.0 {
                                ((missing as f64 / rate) * 2.0).ceil() as usize
                            } else {
                                usize::MAX
                            };
                            let next = estimate.clamp(32, fetched.saturating_mul(3));
                            outer_limit = Some(next);
                            #[cfg(feature = "test-failpoints")]
                            crate::test_failpoints::join_next_chunk();
                            if consistent {
                                let (more, _, bounded, token) = self.read_join_side(
                                    outer_expr,
                                    &ctx_join,
                                    outer_read,
                                    outer_extra.as_ref(),
                                    Some(next),
                                    fetched,
                                )?;
                                same_outer_source(outer_expr, outer_token, token, bounded)?;
                                outer_result = more;
                                continue;
                            }
                            // Under read committed a commit may have moved rows before
                            // the boundary. Fetch one row of overlap: when it is still
                            // the row the chunk ended on, the rows after it are the
                            // continuation; otherwise the join restarts on snapshot
                            // isolation, where the chunks line up by construction
                            let (mut more, _, bounded, token) = self.read_join_side(
                                outer_expr,
                                &ctx_join,
                                outer_read,
                                outer_extra.as_ref(),
                                Some(next + 1),
                                fetched - 1,
                            )?;
                            same_outer_source(outer_expr, outer_token, token, bounded)?;
                            let unmoved = more.next()
                                && boundary
                                    .as_ref()
                                    .is_some_and(|row| row.as_slice() == more.row().as_slice());
                            if unmoved {
                                outer_result = more;
                                continue;
                            }
                            snapshot = self.new_statement_snapshot(
                                crate::core::IsolationLevel::SnapshotIsolation,
                                ctx.statement_view(),
                            )?;
                            ctx_join = ctx.with_statement_snapshot(snapshot.clone());
                            consistent = true;
                            result_rows.clear();
                            outer_limit = Some(fetched.saturating_add(next));
                            fetched = 0;
                            let (restarted, _, bounded, token) = self.read_join_side(
                                outer_expr,
                                &ctx_join,
                                outer_read,
                                outer_extra.as_ref(),
                                outer_limit,
                                0,
                            )?;
                            same_outer_source(outer_expr, outer_token, token, bounded)?;
                            outer_result = restarted;
                        }
                    } else {
                        // Batch INL for NO LIMIT - single batch fetch, O(1) lock overhead
                        let outer_op: Box<dyn Operator> =
                            Box::new(QueryResultOperator::new(outer_result, outer_cols.len()));
                        JoinPath::BatchIndexNestedLoop.taken();
                        let mut op = BatchIndexNestedLoopJoinOperator::new(
                            outer_op,
                            inner_table,
                            inner_cols.len(),
                            op_join_type,
                            outer_idx,
                            lookup_strategy.clone(),
                            build_residual_filter()?,
                        )
                        .with_inner_key(inner_key_idx)
                        .with_blocks(pair_blocks)
                        .with_deadline(ctx.deadline_of_call());
                        if let Some(Some(filter)) = inner_taken {
                            op = op.with_inner_filter(filter);
                        }
                        if swapped {
                            op = op.with_outer_on_right();
                        }
                        if let Some(ref proj) = projection_pushdown {
                            op = op.with_projection(proj.columns.clone());
                        }
                        if in_parts {
                            let stream = JoinStream::of_index_batch(op)?;
                            let where_ = (cross_row_filter, where_blocks);
                            let source = JoinedRows::new(stream, where_, ctx);
                            return self.aggregate_joined(
                                plan.as_deref(),
                                stmt,
                                ctx,
                                source,
                                &all_columns,
                                (classification, family),
                            );
                        }
                        // An ORDER BY the join answers under a LIMIT or OFFSET
                        // keeps only the rows its top-N holds as they are made
                        let conditioned = cross_row_filter.is_some() || op.filters_pairs();
                        let bounds = Self::join_top_bounds(
                            stmt,
                            classification,
                            ctx,
                            (&all_columns, blocks.as_deref()),
                            conditioned,
                        );
                        let top = bounds.and_then(|bounds| {
                            let mut keep = |programs: &[SharedProgram]| -> Result<RowVec> {
                                op.open()?;
                                let rows = Self::top_joined_rows(
                                    |row| op.next_joined_into(row),
                                    cross_row_filter.as_mut(),
                                    where_blocks,
                                    programs,
                                    &stmt.order_by,
                                    bounds,
                                    ctx,
                                )?;
                                op.close()?;
                                Ok(rows)
                            };
                            // A key that does not compile leaves the rows to the sort
                            let held = blocks.as_deref();
                            Self::join_order_programs(prepared, held, stmt, &all_columns, |p| {
                                keep(p)
                            })
                            .ok()
                        });
                        match top {
                            Some(rows) => {
                                result_rows = rows?;
                                // A sort runs to its end; a deadline it outlasted fails it after
                                ctx.check_deadline()?;
                                joined_top = true;
                            }
                            None => Self::collect_join_rows(
                                &mut op,
                                None,
                                cross_row_filter.as_mut(),
                                where_blocks,
                                &mut result_rows,
                            )?,
                        }
                    }

                    let mut final_rows = result_rows;

                    // Check for aggregation/window functions that need special handling
                    let has_agg = classification.has_aggregation;
                    let has_window = classification.has_window_functions;

                    // Apply ORDER BY if present, where the join orders its
                    // rows. An ORDER BY expression the join-local evaluator
                    // cannot resolve (SELECT aliases, positions) also defers
                    // ordering to the standard path. Rows the join kept as
                    // it made them are ordered already, LIMIT and OFFSET applied
                    let mut order_limit_applied = joined_top;
                    if joined_top {
                        OrderLimitPath::JoinIndexSort.taken();
                    }
                    if !joined_top && Self::join_sorts_rows(stmt, classification) {
                        // Compute sort keys and indices; compile and
                        // evaluation errors both defer to the standard path
                        let counts = row_counts(stmt, ctx)?;
                        let offset = counts.offset;
                        let limit = counts.limit.unwrap_or(usize::MAX);
                        let bounded = offset > 0 || limit != usize::MAX;
                        // The joined rows' places in the order: under a LIMIT
                        // or OFFSET, those the statement's top-N keeps past the
                        // offset, each kept with its keys and its place last
                        let order_of = |programs: &[SharedProgram]| -> Option<Vec<usize>> {
                            let mut vm = ExprVM::new();
                            if bounded {
                                let order: Vec<(Option<usize>, bool, Option<bool>)> =
                                    (stmt.order_by.iter().enumerate())
                                        .map(|(at, ob)| (Some(at), ob.ascending, ob.nulls_first))
                                        .collect();
                                let compare = move |a: &Row, b: &Row| {
                                    Self::compare_rows_with_indices(a, b, &order)
                                };
                                let mut top = super::result::TopN::new(compare, limit, offset);
                                // A row the top-N does not keep lends its storage
                                let mut spare: Vec<Value> = Vec::new();
                                for (at, (_, row)) in final_rows.iter().enumerate() {
                                    let exec = super::aggregation::slot_context(row, ctx);
                                    let mut keys = std::mem::take(&mut spare);
                                    keys.clear();
                                    for p in programs {
                                        keys.push(vm.execute(p, &exec).ok()?);
                                    }
                                    keys.push(Value::Integer(at as i64));
                                    let keyed = Row::from_values(keys);
                                    if !top.admits(&keyed) {
                                        spare = keyed.into_values();
                                    } else if let Some(dropped) = top.push(keyed) {
                                        spare = dropped.into_values();
                                    }
                                }
                                let place = |keyed: &Row| match keyed.get(programs.len()) {
                                    Some(Value::Integer(at)) => Some(*at as usize),
                                    _ => None,
                                };
                                return top.into_rows().iter().map(place).collect();
                            }
                            let mut sort_keys: Vec<Vec<Value>> =
                                Vec::with_capacity(final_rows.len());
                            for (_, row) in final_rows.iter() {
                                let exec = super::aggregation::slot_context(row, ctx);
                                let mut keys = Vec::with_capacity(programs.len());
                                for p in programs {
                                    keys.push(vm.execute(p, &exec).ok()?);
                                }
                                sort_keys.push(keys);
                            }
                            // The shared NULL-aware comparator, the standard path's
                            let mut indices: Vec<usize> = (0..final_rows.len()).collect();
                            indices.sort_unstable_by(|&a, &b| {
                                Self::compare_by_sort_keys_impl(
                                    &sort_keys[a],
                                    &sort_keys[b],
                                    &stmt.order_by,
                                    stmt.order_by.len(),
                                )
                            });
                            Some(indices)
                        };
                        ctx.charge(DeadlineSite::Sort, final_rows.len())?;
                        let ordered = Self::join_order_programs(
                            prepared,
                            blocks.as_deref(),
                            stmt,
                            &all_columns,
                            order_of,
                        );
                        // A sort runs to its end; a deadline it outlasted fails it after
                        ctx.check_deadline()?;
                        if let Ok(Some(indices)) = ordered {
                            // Sorted here, and LIMIT/OFFSET applied below, so
                            // the standard path must not apply OFFSET again
                            order_limit_applied = true;

                            // The top-N's rows move; without a limit the whole
                            // order is applied in place instead of deep-cloning
                            // every joined row
                            if bounded {
                                OrderLimitPath::JoinIndexSort.taken();
                                final_rows = indices
                                    .into_iter()
                                    .map(|i| {
                                        (final_rows[i].0, std::mem::take(&mut final_rows[i].1))
                                    })
                                    .collect();
                            } else {
                                // In-place cycle-based permutation (same
                                // pattern as the single-table ORDER BY path)
                                let n = final_rows.len();
                                let mut indices = indices;
                                for start in 0..n {
                                    if indices[start] == start || indices[start] == usize::MAX {
                                        continue;
                                    }
                                    let mut current = start;
                                    loop {
                                        let target = indices[current];
                                        if target == start {
                                            indices[current] = usize::MAX;
                                            break;
                                        }
                                        final_rows.swap(current, target);
                                        indices[current] = usize::MAX;
                                        current = target;
                                    }
                                }
                            }
                        }
                    }

                    let merging = blocks
                        .as_deref()
                        .filter(|_| side_merged && !apart && projection_pushdown.is_none());
                    if has_agg || has_window {
                        let laid_out = blocks.as_deref().filter(|_| projection_pushdown.is_none());
                        return self.grouped_join_select(
                            plan.as_deref(),
                            stmt,
                            ctx,
                            classification,
                            (final_rows, all_columns),
                            |columns, rows| merged_side_rows(stmt, merging, columns, rows),
                            (left_cols.len(), laid_out),
                        );
                    }
                    let (all_columns, final_rows) =
                        merged_side_rows(stmt, merging, all_columns, final_rows);
                    let held = if projection_pushdown.is_some() {
                        None
                    } else {
                        self.held_join_output(
                            prepared,
                            stmt,
                            &all_columns,
                            order_limit_applied,
                            output_blocks,
                        )?
                    };
                    if let Some(output) = held.as_deref().and_then(Option::as_ref) {
                        return output_result(output, final_rows, order_limit_applied);
                    } else if let Some(proj) = projection_pushdown {
                        // Projection was pushed down - rows are already projected
                        let output_columns = CompactArc::new(proj.output_columns);
                        let result = ExecutorResult::with_arc_columns(
                            CompactArc::clone(&output_columns),
                            final_rows,
                        );
                        return Ok((
                            Box::new(result),
                            output_columns,
                            order_limit_applied,
                            SelectShape::laid_out(pushdown_sources.map(|sources| OutputLayout {
                                input_columns: CompactArc::new(all_columns),
                                sources,
                                bound: None,
                            })),
                        ));
                    } else if !order_limit_applied
                        && self.order_by_needs_extra_columns(stmt, &all_columns)
                    {
                        // Ordering left to the standard path keeps the ORDER BY
                        // and DISTINCT ON columns the SELECT does not hold
                        let (projected_rows, extra_names, layout) = self
                            .project_rows_with_order_by(
                                &stmt.columns,
                                &stmt.order_by,
                                &stmt.distinct_on,
                                stmt.table_expr.as_deref(),
                                final_rows,
                                &CompactArc::new(all_columns.clone()),
                                None,
                                ctx,
                            )?;
                        let mut output_columns =
                            self.get_output_column_names(&stmt.columns, &all_columns, None);
                        output_columns.extend(extra_names);
                        let output_columns = CompactArc::new(output_columns);
                        let result = ExecutorResult::with_arc_columns(
                            CompactArc::clone(&output_columns),
                            projected_rows,
                        );
                        return Ok((
                            Box::new(result),
                            output_columns,
                            false,
                            SelectShape::laid_out(Some(layout)),
                        ));
                    } else {
                        // Project rows according to SELECT expressions
                        let projected_rows = self.project_rows_with_alias(
                            &stmt.columns,
                            final_rows,
                            &all_columns,
                            None,
                        )?;
                        let output_columns = CompactArc::new(self.get_output_column_names(
                            &stmt.columns,
                            &all_columns,
                            None,
                        ));

                        // Return with projected results
                        let result = ExecutorResult::with_arc_columns(
                            CompactArc::clone(&output_columns),
                            projected_rows,
                        );
                        let layout = Self::output_layout(stmt, &all_columns, None);
                        return Ok((
                            Box::new(result),
                            output_columns,
                            order_limit_applied,
                            SelectShape::laid_out(layout),
                        ));
                    }
                }
            }

            // =================================================================
            // STREAMING HASH JOIN OPTIMIZATION
            // =================================================================
            // For queries with small LIMIT, use streaming execution to avoid
            // materializing the probe side. This enables true early termination.
            //
            // Eligibility:
            // - LIMIT ≤ 100 (small limit benefits from early termination)
            // - INNER JOIN (simpler, no NULL padding needed)
            // - Has equality keys, or no condition at all (every pair joins)
            // - No ORDER BY, GROUP BY, aggregation (would negate early termination)
            // - No window function, which only the standard path evaluates
            // - No DISTINCT, which reads every joined row before the LIMIT
            // - No cross-table predicates (applied after join)

            // OFFSET rows are skipped after collection, so the early-termination
            // budget is LIMIT + OFFSET, for a LIMIT of at most 100
            let streaming = match join_plan.limit_hash {
                Some(pairs) => row_counts(stmt, ctx).ok().and_then(|counts| {
                    let limit = counts.limit.filter(|limit| *limit <= 100)?;
                    let sides = [&*join_source.left, &*join_source.right];
                    let filters = [left_filter.as_ref(), right_filter.as_ref()];
                    let shares =
                        self.join_side_shares(plan.as_deref(), sides, filters, ctx.params());
                    let build_left = self.limit_hash_builds_left(sides, shares);
                    #[cfg(feature = "test-failpoints")]
                    crate::test_failpoints::limit_hash_built(build_left);
                    // The probe is read ahead only where it streams through
                    // a hash key: else the join may stop at its first row
                    let small_probe = limit > 0
                        && counts.offset == 0
                        && pairs == LimitHash::Keyed
                        && match (on_condition, left_alias.as_deref(), right_alias.as_deref()) {
                            (Some(cond), Some(left), Some(right)) => {
                                takes_join_key(cond, [left, right])
                            }
                            _ => false,
                        };
                    Some((
                        limit.saturating_add(counts.offset),
                        build_left,
                        pairs,
                        small_probe,
                    ))
                }),
                None => None,
            };

            // Use streaming path if eligible; sides it ran but could not join
            // by hash go on to the standard path
            let streamed = 'streaming: {
                let Some((limit, build_left, pairs, small_probe)) = streaming else {
                    break 'streaming None;
                };
                // Every pair joining, the build side reads no more than the limit
                let build_limit = (pairs == LimitHash::EveryPair).then_some(limit);
                let (left_limit, right_limit) = match build_left {
                    true => (build_limit, None),
                    false => (None, build_limit),
                };
                // The build side is read whole below unless cut at the
                // limit, the probe side as it streams
                let policy = |build: bool| {
                    if !build && small_probe {
                        CacheReadAhead::SmallProbe
                    } else if build && build_limit.is_none() {
                        CacheReadAhead::Whole
                    } else {
                        CacheReadAhead::FirstRows
                    }
                };
                let left_read = SideRead {
                    read_ahead: policy(build_left),
                    ..left_read
                };
                let right_read = SideRead {
                    read_ahead: policy(!build_left),
                    ..right_read
                };
                let limit = limit as u64;
                // Execute both sides
                #[cfg(any(test, feature = "test-failpoints"))]
                crate::test_failpoints::join_side_ran();
                let (left_result, left_cols, left_bounded, _) =
                    self.read_join_side(&join_source.left, ctx, left_read, None, left_limit, 0)?;

                #[cfg(any(test, feature = "test-failpoints"))]
                crate::test_failpoints::join_side_ran();
                let (right_result, right_cols, right_bounded, _) =
                    self.read_join_side(&join_source.right, ctx, right_read, None, right_limit, 0)?;

                // Extract join keys BEFORE moving columns (uses original left/right positions)
                let (left_key_indices, right_key_indices, _) = if let Some(cond) = on_condition {
                    extract_join_keys_and_residual(cond, &left_cols, &right_cols)
                } else {
                    (Vec::new(), Vec::new(), Vec::new())
                };

                // Build combined columns (always left-first for consistent output schema)
                let mut all_cols = left_cols.clone();
                all_cols.extend(right_cols.iter().cloned());

                // Materialize the smaller side as build, stream the larger as
                // probe; a build side whose read did not take the limit is cut
                // as it is collected
                let build = |result, bounded: bool| match build_limit {
                    Some(cap) if !bounded => Self::first_rows(result, cap),
                    _ => Self::materialize_result_arc(result, ctx.deadline_of_call()),
                };
                let (build_rows, build_cols, probe_result, probe_cols, build_is_left) =
                    if build_left {
                        let build = build(left_result, left_bounded)?;
                        (build, left_cols, right_result, right_cols, true)
                    } else {
                        let build = build(right_result, right_bounded)?;
                        (build, right_cols, left_result, left_cols, false)
                    };
                #[cfg(feature = "test-failpoints")]
                crate::test_failpoints::limit_hash_build_read(build_rows.len());

                // Map key indices based on which side is build
                let (build_key_indices, probe_key_indices) = if build_is_left {
                    (left_key_indices, right_key_indices)
                } else {
                    (right_key_indices, left_key_indices)
                };

                // A key pair where a number may meet a TEXT is no hash key.
                // A base table side's schema says what it holds, else the
                // build rows do. One key over a build column of one family
                // has a probe key of the other answered as it streams; any
                // other such pair has the probe read whole and joined by
                // the standard path
                let (build_expr, probe_expr) = if build_is_left {
                    (&join_source.left, &join_source.right)
                } else {
                    (&join_source.right, &join_source.left)
                };
                let build_schema = self.base_table_side_schema(build_expr, CteNames::Context(ctx));
                let probe_schema = self.base_table_side_schema(probe_expr, CteNames::Context(ctx));

                // A build side key expression that meets a probe column joins
                // the hash keys, computed once per build row
                let mut limit_plan = match on_condition {
                    Some(cond) if may_key_on_expressions(cond) => {
                        Some(Box::new(JoinExecutor::new().limit_keys(
                            (&build_rows, &build_cols, build_schema.as_ref()),
                            (&probe_cols, probe_schema.as_ref()),
                            build_is_left,
                            (cond, &join_type),
                            ctx,
                            (prepared, statement_run),
                        )?))
                    }
                    _ => None,
                };
                let keyed =
                    |plan: &Option<Box<LimitPlan>>| matches!(plan.as_deref(), Some((_, Some(_))));

                // Skip bloom filter for small LIMIT queries - the overhead of building
                // a bloom filter for thousands of rows isn't worth it when we only
                // need a few results. With streaming + early termination, we don't
                // probe many rows anyway.
                let skip_bloom_for_small_limit = limit <= 500;
                ctx.charge(DeadlineSite::HashJoin, build_rows.len())?;
                let wants_bloom = build_rows.len() >= 100
                    && !build_key_indices.is_empty()
                    && !skip_bloom_for_small_limit;
                let new_bloom = || {
                    BloomFilterBuilder::new(
                        "join_key".to_string(),
                        "build".to_string(),
                        build_rows.len(),
                    )
                };
                // One key no schema types: the pass that builds its hash table
                // tells what the build column holds
                let typed = |idx: usize| {
                    let name = bare_name(&build_cols[idx]);
                    build_schema
                        .as_ref()
                        .and_then(|s| s.get_column_type(name))
                        .is_some()
                };
                let one_key_built = match build_key_indices.as_slice() {
                    &[build_idx] if !keyed(&limit_plan) && !typed(build_idx) => {
                        let mut builder = wants_bloom.then(new_bloom);
                        let (table, kinds) =
                            JoinHashTable::build_one_key(&build_rows, build_idx, builder.as_mut());
                        Some((table, builder, kinds))
                    }
                    _ => None,
                };
                let mut cross_key = None;
                let mut unverified = false;
                for (&build_idx, &probe_idx) in build_key_indices.iter().zip(&probe_key_indices) {
                    let build = match &one_key_built {
                        Some((_, _, kinds)) => *kinds,
                        None => column_kinds(
                            &build_rows,
                            &build_cols,
                            build_schema.as_deref(),
                            build_idx,
                        ),
                    };
                    if build & (kind::TEXT | kind::READ_FROM_TEXT) == 0 {
                        continue;
                    }
                    let probe_column = &probe_cols[probe_idx];
                    let name = bare_name(probe_column);
                    let crosses = probe_schema
                        .as_ref()
                        .and_then(|s| s.get_column_type(name))
                        .is_none_or(|probe| kind::crosses(build, kind::of_type(probe)));
                    match KeySide::of_kinds(build) {
                        Some(side) if crosses && build_key_indices.len() == 1 => {
                            cross_key = Some(side);
                        }
                        _ if crosses => unverified = true,
                        _ => {}
                    }
                }
                if (cross_key.is_some() || unverified) && keyed(&limit_plan) {
                    limit_plan = None;
                }
                if unverified {
                    let probe_rows =
                        Self::materialize_result_arc(probe_result, ctx.deadline_of_call())?;
                    break 'streaming Some(if build_is_left {
                        (build_rows, build_cols, probe_rows, probe_cols)
                    } else {
                        (probe_rows, probe_cols, build_rows, build_cols)
                    });
                }

                // Convert probe side to streaming operator
                let probe_source: Box<dyn Operator> =
                    Box::new(QueryResultOperator::new(probe_result, probe_cols.len()));

                // Build hash table and bloom filter together in a single pass
                // This avoids iterating build_rows twice (once for bloom, once for hash table)
                // A probe key the comparison reads as another type would miss
                // a bloom filter of the build keys as they are
                let (bloom_filter, pre_built_hash_table) =
                    if let Some((analysis, Some(keys))) = limit_plan.as_deref() {
                        let build_keys = match build_is_left {
                            true => &analysis.left_key_indices,
                            false => &analysis.right_key_indices,
                        };
                        let read = computed_read(Some(keys));
                        (
                            None,
                            Some(JoinHashTable::build_read(&build_rows, build_keys, &read)),
                        )
                    } else if let Some((table, builder, _)) = one_key_built {
                        let bloom = builder
                            .filter(|_| cross_key.is_none())
                            .map(BloomFilterBuilder::build)
                            .filter(|bf| bf.is_effective());
                        (bloom, Some(table))
                    } else if wants_bloom && cross_key.is_none() {
                        let mut builder = new_bloom();
                        // Single-pass: build hash table and populate bloom filter
                        let hash_table = JoinHashTable::build_with_bloom(
                            &build_rows,
                            &build_key_indices,
                            &mut builder,
                        );
                        let bf = builder.build();
                        let bloom = if bf.is_effective() { Some(bf) } else { None };
                        (bloom, Some(hash_table))
                    } else if !build_key_indices.is_empty() {
                        // No bloom filter, but still pre-build hash table
                        let hash_table = JoinHashTable::build(&build_rows, &build_key_indices);
                        (None, Some(hash_table))
                    } else {
                        (None, None)
                    };

                // Wrap probe with bloom filter if available
                let probe_source: Box<dyn Operator> = match bloom_filter {
                    Some(bf) if !probe_key_indices.is_empty() => Box::new(
                        BloomFilterOperator::new(probe_source, bf, probe_key_indices)
                            .with_deadline(ctx.deadline_of_call()),
                    ),
                    _ => probe_source,
                };

                #[cfg(feature = "test-failpoints")]
                crate::test_failpoints::limit_hash_keyed(match limit_plan.as_deref() {
                    Some((analysis, Some(_))) => analysis.left_key_indices.len(),
                    _ => build_key_indices.len(),
                });

                // Execute streaming hash join
                let join_executor = JoinExecutor::new();
                let streaming_request = StreamingJoinRequest {
                    build_rows,
                    build_columns: &build_cols,
                    probe_source,
                    probe_columns: probe_cols.clone(),
                    condition: on_condition,
                    join_type: &join_type,
                    build_is_left,
                    limit: Some(limit),
                    ctx,
                    pre_built_hash_table,
                    cross_key,
                    prepared,
                    blocks: statement_run,
                    analysis: limit_plan,
                };

                #[cfg(any(test, feature = "test-failpoints"))]
                crate::test_failpoints::streaming_join_streamed();
                let join_result = join_executor.execute_streaming(streaming_request)?;
                let merging = blocks.as_deref().filter(|_| side_merged && !apart);
                let (all_cols, joined_rows) =
                    merged_side_rows(stmt, merging, all_cols, join_result.rows);
                let held =
                    self.held_join_output(prepared, stmt, &all_cols, false, output_blocks)?;
                if let Some(output) = held.as_deref().and_then(Option::as_ref) {
                    return output_result(output, joined_rows, false);
                }

                // Project and return results
                let projected_rows =
                    self.project_rows_with_alias(&stmt.columns, joined_rows, &all_cols, None)?;
                let output_columns =
                    CompactArc::new(self.get_output_column_names(&stmt.columns, &all_cols, None));

                let result = ExecutorResult::with_arc_columns(
                    CompactArc::clone(&output_columns),
                    projected_rows,
                );
                return Ok((Box::new(result), output_columns, false, None));
            };

            // =================================================================
            // STANDARD PATH: Materialize both sides
            // =================================================================

            if let Some(sides) = streamed {
                sides
            } else {
                // Execute both sides; a side the index join already ran is taken
                // as it left it, and the other side is read in the same context
                let side_ctx = prepared_ctx.as_ref().unwrap_or(ctx);
                let deadline = ctx.deadline_of_call();
                let run_side =
                    |expr: &Expression, read: SideRead<'_>, keys: Option<&Expression>| {
                        #[cfg(any(test, feature = "test-failpoints"))]
                        crate::test_failpoints::join_side_ran();
                        let read = SideRead {
                            read_ahead: CacheReadAhead::Whole,
                            ..read
                        };
                        let (result, columns, _, _) =
                            self.read_join_side(expr, side_ctx, read, keys, None, 0)?;
                        Ok::<_, Error>((Self::materialize_result_arc(result, deadline)?, columns))
                    };
                match prepared_side.take() {
                    Some(PreparedSide {
                        rows,
                        columns,
                        is_right: true,
                    }) => {
                        let (left_rows, left_cols) =
                            run_side(&join_source.left, left_read, inner_keys.as_ref())?;
                        (left_rows, left_cols, rows.into_rows(deadline)?, columns)
                    }
                    Some(PreparedSide {
                        rows,
                        columns,
                        is_right: false,
                    }) => {
                        let (right_rows, right_cols) =
                            run_side(&join_source.right, right_read, inner_keys.as_ref())?;
                        (rows.into_rows(deadline)?, columns, right_rows, right_cols)
                    }
                    None => {
                        let (left_rows, left_cols) = run_side(&join_source.left, left_read, None)?;
                        let (right_rows, right_cols) =
                            run_side(&join_source.right, right_read, None)?;
                        (left_rows, left_cols, right_rows, right_cols)
                    }
                }
            }
        };

        // Combine column names (qualified with table aliases)
        let mut all_columns = left_columns.clone();
        all_columns.extend(right_columns.clone());

        // A joined side whose pairs the blocks hold apart keys a merge with its
        // own merged column, the one each of its pairs reads, the only one of
        // their columns named bare
        let keyed_left: std::borrow::Cow<'_, [String]> =
            match blocks.as_deref().filter(|_| side_merged && !apart) {
                Some(held) => {
                    let mut named = left_columns.clone();
                    let left_width = left_columns.len();
                    let merges = || held.side_merges().filter(|&(l, ..)| l < left_width);
                    for (left, right, read) in merges() {
                        for at in [left, right, read] {
                            if split_qualified(&named[at]).is_none() {
                                named[at] = format!("\u{0}merged#{at}");
                            }
                        }
                    }
                    for (left, ..) in merges() {
                        let read = held.side_merged_at(left);
                        named[read] = bare_name(&left_columns[read]).to_string();
                    }
                    std::borrow::Cow::Owned(named)
                }
                None => std::borrow::Cow::Borrowed(&left_columns),
            };

        // Handle NATURAL JOIN or USING clause by automatically finding common columns
        let natural_join_condition = natural_join_condition(
            &join_type,
            join_source,
            &keyed_left,
            &right_columns,
            |right, i| {
                let name = if right {
                    &right_columns[i]
                } else {
                    &keyed_left[i]
                };
                Expression::Identifier(Identifier::new(
                    Token::new(TokenType::Identifier, name.clone(), Position::default()),
                    name.clone(),
                ))
            },
        );

        // Destructure the tuple: (condition, excluded_column_indices, column_renames)
        let (natural_join_cond, mut excluded_column_indices, mut join_col_renames, pairs) =
            natural_join_condition;
        // A full join's merged columns follow the sides', each under its bare name
        let width = all_columns.len();
        let coalesced: smallvec::SmallVec<[(usize, usize); 1]> = (pairs.iter())
            .filter(|p| p.2 >= width)
            .map(|&(left, right, _)| (left, right))
            .collect();
        all_columns.extend(
            (join_col_renames.iter())
                .filter(|(_, read, _)| *read >= width)
                .map(|(_, _, name)| name.clone()),
        );
        // Run apart, it keeps both columns of each pair it merges
        if apart || output_apart {
            excluded_column_indices.clear();
            join_col_renames.clear();
        }
        let side_names = match blocks.as_deref().filter(|_| side_merged && !apart) {
            Some(held) => {
                let lists = (&mut excluded_column_indices, &mut join_col_renames);
                side_pairs(stmt, held, &all_columns, lists)
            }
            None => Vec::new(),
        };
        // Shown merged, a bare name reads only the column at the end of each
        // chain of merges, its sides' held apart and its own
        if !apart {
            let held = blocks.as_deref().filter(|_| side_merged);
            let side = held.into_iter().flat_map(JoinBlocks::side_merges);
            let merges: smallvec::SmallVec<[(usize, usize, usize); 2]> =
                side.chain(pairs.iter().copied()).collect();
            let end = |mut at: usize| {
                for &(left, right, read) in &merges {
                    if at == left || at == right {
                        at = read;
                    }
                }
                at
            };
            for &(left, right, read) in &merges {
                for at in [left, right, read].into_iter().filter(|&at| end(at) != at) {
                    if split_qualified(&all_columns[at]).is_none() {
                        all_columns[at] = format!("\u{0}merged#{at}");
                    }
                }
            }
        }

        // Use natural join condition if present, otherwise use explicit
        // condition, whose subqueries were read at the top of the function
        let effective_condition = natural_join_cond.as_ref().or(on_condition);

        // =================================================================
        // Execute JOIN using streaming JoinExecutor
        // =================================================================
        // JoinExecutor handles:
        // - Algorithm selection (Hash Join, Merge Join, Nested Loop)
        // - Build/probe side optimization for hash joins
        // - Merge join for pre-sorted inputs
        // - Residual filter application (non-equality conditions)
        // - Early termination with LIMIT

        // Compute LIMIT for early termination pushdown
        // Safe to push when: no ORDER BY, no GROUP BY/aggregation, no window
        // function or DISTINCT, which read every joined row, no FULL OUTER
        let can_push_limit = !join_type.contains("FULL")
            && !classification.has_order_by
            && cross_filter.is_none()
            && !classification.has_group_by
            && !classification.has_aggregation
            && !classification.has_window_functions
            && !stmt.distinct
            && stmt.distinct_on.is_empty();

        let join_limit = if can_push_limit {
            // OFFSET rows are skipped after collection, so early termination
            // must gather LIMIT + OFFSET rows
            rows_needed(stmt, ctx).map(|rows| rows as u64)
        } else {
            None
        };

        // Apply remaining WHERE clause if present (after filter pushdown)
        // IMPORTANT: When predicates were pushed to left/right (left_filter or right_filter is Some),
        // we should ONLY apply cross_filter (predicates that reference both tables).
        // If cross_filter is None and any pushdown happened, we don't need post-join filtering.
        // Only use stmt.where_clause when NO pushdown happened at all.
        let did_any_pushdown = where_split;
        let effective_where = if did_any_pushdown {
            // Pushdown happened - only apply cross predicates (if any)
            cross_filter.as_ref()
        } else {
            // No pushdown - apply full WHERE clause
            where_for_join
        };

        // A grouped statement that reads the joined rows as the join makes
        // them, with no star over merged columns, aggregates them in parts as
        // they are made, its windows run over its groups
        let shows_star = (stmt.columns.iter()).any(|c| matches!(c, Expression::Star(_)));
        let parts_shape = classification.has_aggregation
            && !(shows_star
                && !(excluded_column_indices.is_empty() && join_col_renames.is_empty()));
        let merged = !(coalesced.is_empty()
            && excluded_column_indices.is_empty()
            && join_col_renames.is_empty()
            && side_names.is_empty());
        let family = match parts_shape {
            true => self.parts_family(
                plan.as_deref(),
                (stmt, classification),
                ctx,
                &all_columns,
                (left_columns.len(), blocks.as_deref(), merged),
            )?,
            false => FamilyParts::Gathered,
        };
        let in_parts = parts_shape && family.in_parts();
        // The family over the blocks reads each pair apart, as gathered
        let apart_family = matches!(family, FamilyParts::Blocks(..)) && blocks.is_some();
        let appended: Vec<usize> = match in_parts && !apart_family {
            true => (appended_merges(&all_columns, &join_col_renames))
                .map(|(_, read, _)| *read)
                .collect(),
            false => Vec::new(),
        };

        // Execute join using JoinExecutor (takes ownership of rows), each row
        // made with room for the merged columns it adds
        let join_executor = JoinExecutor::with_room(coalesced.len() + appended.len());
        let join_request = super::join_executor::JoinRequest {
            left_rows,
            right_rows,
            left_columns: &keyed_left,
            right_columns: &right_columns,
            condition: effective_condition,
            join_type: &join_type,
            limit: join_limit,
            ctx,
            left_schema: self.base_table_side_schema(&join_source.left, CteNames::Context(ctx)),
            right_schema: self.base_table_side_schema(&join_source.right, CteNames::Context(ctx)),
            prepared,
            blocks: statement_run,
        };

        let (mut result_rows, stream) = match in_parts {
            true => match join_executor.execute_each(join_request)? {
                JoinRows::Held(rows) => (rows, None),
                JoinRows::Streamed(stream) => (RowVec::new(), Some(stream)),
            },
            false => (join_executor.execute(join_request)?.rows, None),
        };
        if !coalesced.is_empty() {
            let merged = MergedValues {
                coalesced: &coalesced,
                appended: &[],
            };
            for (_, row) in result_rows.iter_mut() {
                merged.push_onto(row);
            }
        }

        if let Some(stream) = stream {
            let where_ = match effective_where {
                Some(where_expr) => {
                    let program = self.join_where(
                        prepared,
                        WhereSite::AfterJoin,
                        stmt,
                        where_expr,
                        &all_columns,
                        blocks.as_deref(),
                    )?;
                    Some(JoinedWhere::new(program, blocks_run.as_ref(), ctx))
                }
                None => None,
            };
            let merged = MergedValues {
                coalesced: &coalesced,
                appended: &appended,
            };
            let source = JoinedRows::new(stream, (where_, where_blocks), ctx)
                .merging(merged)
                .counting();
            let (family, named) = family.held();
            let mut columns = all_columns;
            if !apart_family {
                let bare: Vec<String> = appended_merges(&columns, &join_col_renames)
                    .map(|(_, _, name)| name.clone())
                    .collect();
                columns.extend(bare);
                for (at, name) in side_names {
                    columns[at] = name;
                }
            }
            let columns = named.unwrap_or(&columns);
            let run = (&**classification, family);
            return self.aggregate_joined(plan.as_deref(), stmt, ctx, source, columns, run);
        }

        // Apply WHERE clause if present
        let filtered_rows = if let Some(where_expr) = effective_where {
            // Its subqueries run as the plan's blocks
            let program = self.join_where(
                prepared,
                WhereSite::AfterJoin,
                stmt,
                where_expr,
                &all_columns,
                blocks.as_deref(),
            )?;
            let mut where_filter = JoinedWhere::new(program, blocks_run.as_ref(), ctx);
            if let Some(run) = &blocks_run {
                run.ask_rows(Some(result_rows.len()));
            }
            let mut filtered = RowVec::with_capacity(result_rows.len());
            for (id, row) in result_rows {
                if where_filter.matches(&row, where_blocks)? {
                    filtered.push((id, row));
                }
            }
            filtered
        } else {
            result_rows
        };

        let merged = (&excluded_column_indices[..], &join_col_renames[..]);
        let merge = |all_columns: Vec<String>, rows| {
            let (mut columns, rows) = merged_columns(stmt, &all_columns, rows, merged);
            for (at, name) in side_names {
                columns[at] = name;
            }
            (columns, rows)
        };
        if classification.has_aggregation || classification.has_window_functions {
            return self.grouped_join_select(
                plan.as_deref(),
                stmt,
                ctx,
                classification,
                (filtered_rows, all_columns),
                merge,
                (left_columns.len(), blocks.as_deref()),
            );
        }
        let (final_columns, final_rows) = merge(all_columns, filtered_rows);

        let held = self.held_join_output(prepared, stmt, &final_columns, false, output_blocks)?;
        if let Some(output) = held.as_deref().and_then(Option::as_ref) {
            return output_result(output, final_rows, false);
        }

        // Check if ORDER BY or DISTINCT ON references columns not in SELECT
        let join_needs_extra_columns = self.order_by_needs_extra_columns(stmt, &final_columns);

        // Project rows according to SELECT expressions
        let (projected_rows, output_columns, layout) = if join_needs_extra_columns {
            // Use projection that preserves extra ORDER BY / DISTINCT ON columns
            let (projected_rows, extra_names, layout) = self.project_rows_with_order_by(
                &stmt.columns,
                &stmt.order_by,
                &stmt.distinct_on,
                stmt.table_expr.as_deref(),
                final_rows,
                &CompactArc::new(final_columns.clone()),
                None,
                ctx,
            )?;
            let mut output_columns =
                self.get_output_column_names(&stmt.columns, &final_columns, None);
            output_columns.extend(extra_names);
            (
                projected_rows,
                CompactArc::new(output_columns),
                Some(layout),
            )
        } else {
            let projected_rows =
                self.project_rows_with_alias(&stmt.columns, final_rows, &final_columns, None)?;
            // Determine output column names
            // Note: For JOIN results, columns are already qualified (e.g., "a.id", "b.id"),
            // so we pass None for table_alias - the prefix matching will work
            let output_columns =
                CompactArc::new(self.get_output_column_names(&stmt.columns, &final_columns, None));
            let layout = Self::output_layout(stmt, &final_columns, None);
            (projected_rows, output_columns, layout)
        };

        let result =
            ExecutorResult::with_arc_columns(CompactArc::clone(&output_columns), projected_rows);
        Ok((
            Box::new(result),
            output_columns,
            false,
            SelectShape::laid_out(layout),
        ))
    }

    /// Parse a view's SQL query and return its cached plan.
    /// Uses the query cache to avoid re-parsing the same view query multiple times.
    /// The plan's statement is a SELECT - caller should extract it via pattern match.
    pub(super) fn parse_view_statement(&self, view_query: &str) -> Result<CachedPlanRef> {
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
    pub(super) fn check_view_depth(ctx: &ExecutionContext) -> Result<()> {
        if ctx.view_depth() >= MAX_VIEW_DEPTH {
            return Err(Error::InvalidArgument(format!(
                "Maximum view nesting depth ({}) exceeded",
                MAX_VIEW_DEPTH
            )));
        }
        Ok(())
    }

    /// The rows of a view's own query, one view deeper than `ctx`
    pub(super) fn execute_view_body(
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
    pub(super) fn values_columns(values_source: &ValuesTableSource) -> Vec<String> {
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
        apart: bool,
    ) -> Result<(Box<dyn QueryResult>, Vec<String>)> {
        let select_all = Self::joined_side_statement(join, filter);
        let classification = get_classification(&select_all);
        let (result, columns, _, _) =
            self.execute_join_source(join, &select_all, ctx, &classification, compiled, apart)?;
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
                        Box::new(super::result::ExecutorResult::new(
                            columns.to_vec(),
                            filtered_rows,
                        ))
                    } else {
                        // Convert CTE CompactArc<Vec<(i64, Row)>> to RowVec
                        let rows_vec = RowVec::from_vec((**rows).clone());
                        Box::new(super::result::ExecutorResult::new(
                            columns.to_vec(),
                            rows_vec,
                        ))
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
    fn left_chunk(
        &self,
        expr: &Expression,
        ctx: &ExecutionContext,
        side: SideRead<'_>,
        window: &LeftWindow,
        consistent: bool,
    ) -> Result<Option<OuterFetch>> {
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
        let unmoved = more.next() && more.row().as_slice() == boundary.as_slice();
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
    fn read_join_side(
        &self,
        expr: &Expression,
        ctx: &ExecutionContext,
        side: SideRead<'_>,
        extra: Option<&Expression>,
        limit: Option<usize>,
        offset: usize,
    ) -> Result<OuterFetch> {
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
            let cut = match extra {
                Some(_) => (None, 0),
                None => (limit, offset),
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
                    return Ok((result, columns, bounded, None));
                };
                let filter = Self::side_filter(extra, &columns, ctx)?;
                let result = Box::new(FilteredResult::from_filter(result, filter));
                return Ok((result, columns, false, None));
            }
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
                let (result, columns) =
                    self.joined_side_rows(join, ctx, side.filter, compiled, apart)?;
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
        Ok(fetched)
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
                Some(super::expression::Program::bound(program, ctx.params()))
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
                Box::new(super::result::ExecutorResult::new(columns, materialized));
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

    /// `result`'s rows when it ends within `limit` of them, so the semantic
    /// cache may keep them; past that, the rows read and then the rest of
    /// the same result. Each row read is charged to `deadline`, and an error
    /// within the rows read is returned here
    pub(crate) fn semantic_read_ahead(
        mut result: Box<dyn QueryResult>,
        limit: usize,
        deadline: Deadline,
    ) -> Result<ReadAhead> {
        let estimate = result.estimated_count();
        let capacity = estimate.unwrap_or(0).min(limit + 1);
        let mut rows = RowVec::with_capacity(capacity);
        let mut row_id = 0i64;
        while result.next() {
            deadline.charge(DeadlineSite::Result, 1)?;
            rows.push((row_id, result.take_row()));
            row_id += 1;
            if rows.len() > limit {
                let result = PrefixedResult::new(rows, result, estimate, deadline);
                return Ok(ReadAhead::Over(Box::new(result)));
            }
        }
        if let Some(err) = result.last_error() {
            return Err(err);
        }
        Ok(ReadAhead::Fits(rows))
    }

    /// The inner table of a join: from the explicit transaction when one is
    /// active, so the join sees what the transaction changed, otherwise from
    /// the statement snapshot the outer side reads through; through `view`,
    /// the statement's, which writes what `table_use` says beside it
    pub(super) fn join_table(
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
    fn tuple_members(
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
        crate::test_failpoints::tuple_members_read(ids.len());
        let ids: Vec<Value> = ids.into_iter().map(Value::Integer).collect();
        let column = side_column(inner_alias, &schema.columns[pk].name);
        Ok(Self::in_list_expression(column, &ids))
    }

    /// The inner table of an index join for one pass: a later pass reads it
    /// in the layout of the first, and the strategy planned on another
    /// handle must still name its key. None when it does not
    fn index_join_inner(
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

    /// One transaction for every read of a statement. Under the statement's
    /// view its reads already keep one point, so the view stands in for a
    /// snapshot isolation that is asked for
    pub(super) fn new_statement_snapshot(
        &self,
        isolation: crate::core::IsolationLevel,
        view: Option<&crate::storage::mvcc::registry::StatementView>,
    ) -> Result<StatementSnapshot> {
        let isolation = if view.is_some() {
            crate::core::IsolationLevel::ReadCommitted
        } else {
            isolation
        };
        StatementSnapshot::for_reads(&self.engine, isolation, view.cloned())
    }

    /// The aggregation and window functions of `stmt` over a source's rows,
    /// the one dispatch every source hands its rows to: GROUP BY and then
    /// the windows over the groups, the windows alone, or the aggregation
    /// alone, whose layout `aggregate_layout` builds from its columns; the
    /// calls fed by the `held` feed when a plan holds one
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn group_and_window_rows(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        classification: &QueryClassification,
        rows: RowVec,
        columns: &[String],
        aggregate_layout: impl FnOnce(&[String]) -> Option<OutputLayout>,
        held: Option<&super::aggregation::HeldFeed>,
    ) -> Result<WindowOutput> {
        match (
            classification.has_aggregation,
            classification.has_window_functions,
        ) {
            (true, true) => {
                let input = FeedInput::<JoinedRows<'_, '_>>::Rows(&rows);
                self.execute_aggregation_then_windows(stmt, ctx, input, columns, held)
            }
            (false, true) => self.execute_select_with_window_functions(stmt, ctx, &rows, columns),
            _ => {
                let result =
                    self.execute_select_with_aggregation(stmt, ctx, rows, columns, held)?;
                let layout = aggregate_layout(result.columns());
                Ok((result, layout))
            }
        }
    }

    /// `group_and_window_rows` as the SELECT's output, its layout over the
    /// input `columns` named under `table_alias`, fed by the `held` feed
    #[allow(clippy::too_many_arguments)]
    fn grouped_select(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        classification: &QueryClassification,
        rows: RowVec,
        columns: &[String],
        table_alias: Option<&str>,
        held: Option<&super::aggregation::HeldFeed>,
    ) -> SelectResult {
        let layout = |out: &[String]| Self::result_layout(stmt, columns, table_alias, out);
        let (result, layout) =
            self.group_and_window_rows(stmt, ctx, classification, rows, columns, layout, held)?;
        let columns = CompactArc::new(result.columns().to_vec());
        Ok((result, columns, false, SelectShape::laid_out(layout)))
    }

    /// A join's aggregate over the rows of `source`, of `columns`, read in
    /// parts as the join makes them: through the grouped blocks `family` of
    /// the statement's family, else its calls fed by programs the `plan`
    /// holds, its windows, as `classification` says, run over its groups
    fn aggregate_joined(
        &self,
        plan: Option<&PreparedJoin>,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        source: JoinedRows<'_, '_>,
        columns: &[String],
        (classification, family): (
            &QueryClassification,
            Option<&super::prepared_select::PreparedGrouped>,
        ),
    ) -> SelectResult {
        if let Some(held) = family {
            let input = FeedInput::Each(source, usize::MAX);
            return self.grouped_family_output(held, stmt, ctx, input, columns);
        }
        let feed = plan.map(|plan| plan.feed(columns));
        if classification.has_window_functions {
            let input = FeedInput::Each(source, usize::MAX);
            let (result, layout) =
                self.execute_aggregation_then_windows(stmt, ctx, input, columns, feed.as_deref())?;
            let names = CompactArc::new(result.columns().to_vec());
            return Ok((result, names, false, SelectShape::laid_out(layout)));
        }
        let result = self.aggregate_each(stmt, ctx, source, columns, feed.as_deref())?;
        let layout = Self::result_layout(stmt, columns, None, result.columns());
        let names = CompactArc::new(result.columns().to_vec());
        Ok((result, names, false, SelectShape::laid_out(layout)))
    }

    /// A join's grouped output over its joined `rows` of `columns`, each
    /// merged pair apart, the first `left_width` its left side's as read:
    /// through the grouped blocks when the statement belongs to their family,
    /// held with the `plan`, over the scope its `blocks` laid out when it has
    /// them; else over the rows `merge` shows, as any grouped statement, its
    /// calls fed by programs the `plan` holds
    #[allow(clippy::too_many_arguments)]
    fn grouped_join_select(
        &self,
        plan: Option<&PreparedJoin>,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        classification: &QueryClassification,
        (rows, columns): (RowVec, Vec<String>),
        merge: impl FnOnce(Vec<String>, RowVec) -> (Vec<String>, RowVec),
        (left_width, blocks): (usize, Option<&JoinBlocks>),
    ) -> SelectResult {
        let in_family = self.in_grouped_family(plan, stmt, classification);
        let apart = blocks.filter(|_| in_family);
        let mut merge = Some(merge);
        // Apart, a bare name reads each pair's left column, as the blocks do
        let (columns, rows) = match apart {
            Some(blocks) => (merged_names(columns, blocks.merges()), rows),
            None => match merge.take() {
                Some(merge) => merge(columns, rows),
                None => (columns, rows),
            },
        };
        if in_family {
            let held =
                self.grouped_family_blocks(plan, stmt, ctx, &columns, (left_width, blocks))?;
            if let Some(held) = held.as_ref() {
                let input = FeedInput::<JoinedRows<'_, '_>>::Rows(&rows);
                return self.grouped_family_output(held, stmt, ctx, input, &columns);
            }
        }
        let (columns, rows) = match merge {
            Some(merge) => merge(columns, rows),
            None => (columns, rows),
        };
        let feed = plan.map(|plan| plan.feed(&columns));
        let held = feed.as_deref();
        self.grouped_select(stmt, ctx, classification, rows, &columns, None, held)
    }

    /// How a joined `stmt` of the grouped family reads the joined rows of
    /// `columns`: in parts through its grouped blocks, over the names the
    /// gathered family reads, each pair its `blocks` merge apart; gathered
    /// when it is out of the family, or a `merged` column has no blocks
    fn parts_family(
        &self,
        plan: Option<&PreparedJoin>,
        (stmt, classification): (&SelectStatement, &QueryClassification),
        ctx: &ExecutionContext,
        columns: &[String],
        (left_width, blocks, merged): (usize, Option<&JoinBlocks>, bool),
    ) -> Result<FamilyParts> {
        if !Self::grouped_family_reach(stmt, classification) {
            return Ok(FamilyParts::Outside);
        }
        if (merged && blocks.is_none()) || !self.in_grouped_family(plan, stmt, classification) {
            return Ok(FamilyParts::Gathered);
        }
        let names = blocks.filter(|held| !held.merges().is_empty()).map(|held| {
            let name = || merged_names(columns.to_vec(), held.merges());
            match plan {
                Some(plan) => plan.apart_names(columns, name),
                None => Arc::new(name()),
            }
        });
        let read = names.as_deref().map_or(columns, |names| &names[..]);
        let held = self.grouped_family_blocks(plan, stmt, ctx, read, (left_width, blocks))?;
        Ok(FamilyParts::Blocks(held, names))
    }

    /// Whether the joined `stmt`, as `classification` says, runs through the
    /// grouped blocks of its family, decided once with the `plan`
    fn in_grouped_family(
        &self,
        plan: Option<&PreparedJoin>,
        stmt: &SelectStatement,
        classification: &QueryClassification,
    ) -> bool {
        Self::grouped_family_reach(stmt, classification) && {
            let decide = || self.grouped_family(stmt).is_ok();
            plan.map_or_else(decide, |plan| plan.grouped(decide))
        }
    }

    /// The grouped blocks of the joined `stmt` over its joined `columns`, the
    /// first `left_width` its left side's, held with the `plan`, over the
    /// scope its `blocks` laid out when it has them; none when they cannot run
    fn grouped_family_blocks(
        &self,
        plan: Option<&PreparedJoin>,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        columns: &[String],
        (left_width, blocks): (usize, Option<&JoinBlocks>),
    ) -> Result<Arc<Option<super::prepared_select::PreparedGrouped>>> {
        let build = || {
            let mut leaves = Vec::new();
            let mut left_leaves = 0;
            if let Some(Expression::JoinSource(join)) = stmt.table_expr.as_deref() {
                self.join_leaves(&join.left, ctx, &mut leaves);
                left_leaves = leaves.len();
                self.join_leaves(&join.right, ctx, &mut leaves);
            }
            let sides = (left_leaves, left_width);
            self.prepare_grouped_join(stmt, columns, (&leaves, sides), blocks, ctx)
        };
        match plan {
            Some(plan) => plan.grouped_blocks(columns, ctx.params().len(), build),
            None => Ok(Arc::new(build()?)),
        }
    }

    /// The output of the joined `stmt` through its grouped blocks `held`,
    /// over the joined rows of `columns` held or read as they come in `input`
    fn grouped_family_output(
        &self,
        held: &super::prepared_select::PreparedGrouped,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        input: FeedInput<'_, impl RowSource>,
        columns: &[String],
    ) -> SelectResult {
        let run = self.grouped_runner(held, ctx)?.ok_or_else(|| {
            Error::internal("a table's columns changed while the statement prepared")
        })?;
        let held_run = (held, Self::branch_bound(stmt, ctx));
        let (result, names, applied, mut shape) =
            self.group_held_rows(held_run, &run, ctx, input, columns, |out| {
                Self::result_layout(&held.stmt, columns, None, out)
            })?;
        // The rows were laid out by the items the stars were written out in,
        // each of which stands for the item it comes from
        if let (Some(items), Some(shape)) = (held.star_items(), shape.as_mut()) {
            shape.written_from(items, stmt.columns.len());
        }
        Self::with_late_keys(held, &run, (result, names, applied, shape), ctx)
    }

    /// Each source the join `expr` reads, left to right, with its column
    /// names when known before the join reads it, a table's or a CTE's, and
    /// their count, also known for a derived table selecting no star and a
    /// VALUES list
    fn join_leaves(
        &self,
        expr: &Expression,
        ctx: &ExecutionContext,
        leaves: &mut Vec<super::prepared_select::JoinLeaf>,
    ) {
        if let Expression::JoinSource(join) = expr {
            self.join_leaves(&join.left, ctx, leaves);
            self.join_leaves(&join.right, ctx, leaves);
            return;
        }
        let columns = match expr {
            Expression::TableSource(ts) => match ctx.get_cte_by_lower(&ts.name.value_lower) {
                Some((columns, _)) => Some(columns.to_vec()),
                None => self
                    .base_table_side_schema(expr, CteNames::Context(ctx))
                    .map(|schema| schema.column_names_arc().to_vec()),
            },
            _ => None,
        };
        let width = match expr {
            _ if columns.is_some() => columns.as_ref().map(Vec::len),
            Expression::SubquerySource(ss) => {
                let items = &ss.subquery.columns;
                let star = |c: &Expression| {
                    matches!(c, Expression::Star(_) | Expression::QualifiedStar(_))
                };
                (!items.iter().any(star)).then_some(items.len())
            }
            Expression::ValuesSource(values) => values.rows.first().map(Vec::len),
            _ => None,
        };
        leaves.push(super::prepared_select::JoinLeaf {
            name: get_table_alias_from_expr(expr).map(|name| name.to_lowercase()),
            columns,
            width,
        });
    }

    /// The rows of `columns` in `input` grouped as `held` prepared them,
    /// asking the `run`'s blocks, as many groups as `bound` when it is a set
    /// operation's branch
    fn group_held_rows(
        &self,
        (held, bound): (
            &super::prepared_select::PreparedGrouped,
            super::prepared_select::BranchBound,
        ),
        run: &super::prepared_select::PreparedRunner<'_>,
        ctx: &ExecutionContext,
        input: FeedInput<'_, impl RowSource>,
        columns: &[String],
        layout: impl FnOnce(&[String]) -> Option<OutputLayout>,
    ) -> SelectResult {
        let slots_ctx;
        let ctx = match held.reads_run_slots() {
            true => {
                slots_ctx = ctx
                    .with_slot_params(run.params().unwrap_or_default().iter().cloned().collect());
                &slots_ctx
            }
            false => ctx,
        };
        let (result, windows) = self.grouped_rows((held, bound), run, input, columns, ctx)?;
        // The windows lay out their own rows
        let layout = match held.classification.has_window_functions {
            true => windows,
            false => layout(result.columns()),
        };
        let columns = CompactArc::new(result.columns().to_vec());
        Ok((result, columns, false, SelectShape::laid_out(layout)))
    }

    /// A grouped statement whose subqueries run as `grouped` prepared them:
    /// over a source's rows, or a table's, the runner's aggregation asking
    /// the blocks of each group
    fn execute_prepared_grouped(
        &self,
        grouped: super::prepared_select::GroupedRun<'_>,
        branch: &SelectStatement,
        ctx: &ExecutionContext,
    ) -> SelectResult {
        let held = Arc::clone(&grouped.held);
        let held = &*held;
        let run = self.grouped_runner(held, ctx)?.ok_or_else(|| {
            Error::internal("a table's columns changed while the statement prepared")
        })?;
        let held_run = (held, Self::branch_bound(branch, ctx));
        let output = self.grouped_output(held_run, &run, grouped, ctx)?;
        Self::with_late_keys(held, &run, output, ctx)
    }

    /// The rows a set operation needs from `branch`, its first branch as the
    /// general path runs it, which carries that bound as its LIMIT; a
    /// statement of its own holds its LIMIT in the prepared one
    fn branch_bound(
        branch: &SelectStatement,
        ctx: &ExecutionContext,
    ) -> super::prepared_select::BranchBound {
        (!branch.set_operations.is_empty()).then(|| super::row_count::rows_needed(branch, ctx))
    }

    /// `output`, the rows the run `run` of `held` returned, with each late key
    /// written into its column of every row, which a sort reads whole anyway
    fn with_late_keys(
        held: &super::prepared_select::PreparedGrouped,
        run: &super::prepared_select::PreparedRunner<'_>,
        output: SelectOutput,
        ctx: &ExecutionContext,
    ) -> SelectResult {
        let Some(late) = held.late_keys() else {
            return Ok(output);
        };
        let (result, columns, applied, shape) = output;
        let mut rows = Self::materialize_result(result, ctx.deadline_of_call())?;
        late.fill(run, &mut rows, ctx)?;
        let result = ExecutorResult::with_arc_columns(CompactArc::clone(&columns), rows);
        Ok((Box::new(result), columns, applied, shape))
    }

    /// The rows the grouped run `run` of `held` returns, its groups as many
    /// as `bound` when it is a set operation's branch
    fn grouped_output(
        &self,
        (held, bound): (
            &super::prepared_select::PreparedGrouped,
            super::prepared_select::BranchBound,
        ),
        run: &super::prepared_select::PreparedRunner<'_>,
        grouped: super::prepared_select::GroupedRun<'_>,
        ctx: &ExecutionContext,
    ) -> SelectResult {
        // A value read once for the statement reads its run slot as a parameter
        let slots_ctx;
        let ctx = match held.reads_run_slots() {
            true => {
                slots_ctx = ctx
                    .with_slot_params(run.params().unwrap_or_default().iter().cloned().collect());
                &slots_ctx
            }
            false => ctx,
        };
        let alias = grouped.scope_name().map(SmartString::from);
        if let Some(((result, layout), columns)) =
            self.grouped_over_source((held, bound), run, grouped, ctx)?
        {
            let output = CompactArc::new(result.columns().to_vec());
            // The windows lay out their own rows
            let layout = match held.classification.has_window_functions {
                true => layout,
                false => {
                    Self::shared_result_layout(&held.stmt, &columns, alias.as_deref(), &output)
                }
            };
            return Ok((result, output, false, SelectShape::laid_out(layout)));
        }
        let Some(Expression::TableSource(table_source)) = held.stmt.table_expr.as_deref() else {
            return Err(Error::internal("a grouped statement without its table"));
        };
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::grouped_table_opening();
        let name = &table_source.name.value_lower;
        let table = self.prepared_table(name, ctx, None)?;
        held.table_fits(&table.schema_arc())?;
        let (result, layout) = self.grouped_table((held, bound), run, &*table, ctx)?;
        let columns = CompactArc::new(result.columns().to_vec());
        // The windows lay out their own rows
        let layout = match held.classification.has_window_functions {
            true => layout,
            false => {
                let names = held.read_names(table.schema());
                let alias = table_source.alias.as_ref().map_or(name, |a| &a.value_lower);
                Self::shared_result_layout(&held.stmt, &names, Some(alias), &columns)
            }
        };
        Ok((result, columns, false, SelectShape::laid_out(layout)))
    }

    /// True when a filter carries a subquery anywhere inside it. The grouped
    /// stream compiles its filters raw, where a subquery has no executor
    pub(super) fn filter_has_subquery(expr: &Expression) -> bool {
        use crate::parser::ast::Expression as E;
        let any = |exprs: &[Expression]| exprs.iter().any(Self::filter_has_subquery);
        match expr {
            E::ScalarSubquery(_) | E::Exists(_) | E::AllAny(_) => true,
            E::Identifier(_)
            | E::QualifiedIdentifier(_)
            | E::Column(_)
            | E::IntegerLiteral(_)
            | E::FloatLiteral(_)
            | E::StringLiteral(_)
            | E::BooleanLiteral(_)
            | E::NullLiteral(_)
            | E::IntervalLiteral(_)
            | E::Parameter(_)
            | E::Star(_)
            | E::QualifiedStar(_)
            | E::Default(_) => false,
            E::Prefix(p) => Self::filter_has_subquery(&p.right),
            E::Infix(i) => {
                Self::filter_has_subquery(&i.left) || Self::filter_has_subquery(&i.right)
            }
            E::List(l) => any(&l.elements),
            E::ExpressionList(l) => any(&l.expressions),
            E::In(i) => Self::filter_has_subquery(&i.left) || Self::filter_has_subquery(&i.right),
            E::QuantifiedSet(q) => Self::filter_has_subquery(&q.left),
            E::Between(b) => {
                Self::filter_has_subquery(&b.expr)
                    || Self::filter_has_subquery(&b.lower)
                    || Self::filter_has_subquery(&b.upper)
            }
            E::Like(l) => {
                Self::filter_has_subquery(&l.left)
                    || Self::filter_has_subquery(&l.pattern)
                    || l.escape.as_deref().is_some_and(Self::filter_has_subquery)
            }
            E::Case(c) => {
                c.value.as_deref().is_some_and(Self::filter_has_subquery)
                    || c.when_clauses.iter().any(|w| {
                        Self::filter_has_subquery(&w.condition)
                            || Self::filter_has_subquery(&w.then_result)
                    })
                    || c.else_value
                        .as_deref()
                        .is_some_and(Self::filter_has_subquery)
            }
            E::Cast(c) => Self::filter_has_subquery(&c.expr),
            E::FunctionCall(f) => Self::function_has_subquery(f),
            E::Aliased(a) => Self::filter_has_subquery(&a.expression),
            E::Window(w) => {
                Self::function_has_subquery(&w.function)
                    || any(&w.partition_by)
                    || w.order_by
                        .iter()
                        .any(|o| Self::filter_has_subquery(&o.expression))
            }
            E::TableSource(_)
            | E::JoinSource(_)
            | E::SubquerySource(_)
            | E::ValuesSource(_)
            | E::FunctionTableSource(_) => true,
        }
    }

    fn function_has_subquery(f: &crate::parser::ast::FunctionCall) -> bool {
        f.arguments.iter().any(Self::filter_has_subquery)
            || f.filter.as_deref().is_some_and(Self::filter_has_subquery)
            || f.order_by
                .iter()
                .any(|o| Self::filter_has_subquery(&o.expression))
    }

    /// A GROUP BY + LIMIT join whose groups are the left rows: the right side
    /// is probed per left row through its index, each group is folded as the
    /// joined rows stream past, HAVING runs on the group at once, and the
    /// scan stops after LIMIT + OFFSET groups. Nothing is materialised or
    /// hashed and the answer is complete by construction. None when the shape
    /// needs something this path does not do; the caller then reduces and
    /// hashes as before.
    #[allow(clippy::too_many_arguments)]
    fn try_grouped_index_join(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        join_source: &JoinTableSource,
        join_type: &str,
        right_alias: Option<&str>,
        left: SideRead<'_>,
        right_filter: Option<&Expression>,
        cross_filter: Option<&Expression>,
        prepared: Option<&PreparedJoin>,
        (plan, probe): (&SemijoinReduction, &IndexProbe),
    ) -> Result<Option<SelectOutput>> {
        // The statement's blocks run the filters' subqueries, on each site
        let run = left.run.map(|(run, _)| run);
        let filters_have_subquery = run.is_none()
            && [left.filter, right_filter, cross_filter]
                .into_iter()
                .flatten()
                .any(Self::filter_has_subquery);
        let Some((aggregations, group_names)) = self.grouped_index_join_applies(
            stmt,
            join_type,
            join_source.condition.as_deref(),
            right_filter.is_some(),
            filters_have_subquery,
            Some(ctx),
        )?
        else {
            return Ok(None);
        };
        let Some((table_name, lookup_strategy, inner_key_col, outer_key_col)) =
            self.probe_strategy(probe, true, false, false)
        else {
            return Ok(None);
        };

        // One transaction for the outer fetches and the inner probes; inside an
        // explicit transaction the outer side is read whole
        let mut snapshot = match ctx.statement_snapshot() {
            Some(snapshot) => snapshot.clone(),
            None => self.new_statement_snapshot(self.isolation_level(), ctx.statement_view())?,
        };
        let mut ctx_join = ctx.with_statement_snapshot(snapshot.clone());
        // Opened before the outer side is read, so an index no longer the
        // planned one leaves the reduction nothing read twice
        let Some(inner_table) = self.index_join_inner(
            &snapshot,
            ctx,
            &table_name,
            &lookup_strategy,
            &inner_key_col,
            None,
        )?
        else {
            return Ok(None);
        };
        // The outer side is the left table, read whole row: its columns are
        // named from its schema, so every column below is found before it is
        // read, and a read under another schema is a schema change
        let (Expression::TableSource(left_ts), Some(left_schema)) = (
            join_source.left.as_ref(),
            self.base_table_side_schema(&join_source.left, CteNames::Context(ctx)),
        ) else {
            return Ok(None);
        };
        let left_alias = left_ts
            .alias
            .as_ref()
            .unwrap_or(&left_ts.name)
            .value
            .as_str();
        let outer_cols: Vec<String> = left_schema
            .columns
            .iter()
            .map(|col| qualified(left_alias, &col.name))
            .collect();
        let Some(outer_key_idx) = find_sole_column(&outer_key_col, &outer_cols) else {
            return Ok(None);
        };
        if let Some(run) = run {
            run.blocks.side_fits(1, &inner_table.schema_arc())?;
        }
        let inner_token = inner_table.layout_token();
        let inner_alias = right_alias.unwrap_or(&table_name);
        let inner_cols: Vec<String> = inner_table
            .schema()
            .columns
            .iter()
            .map(|col| qualified(inner_alias, &col.name))
            .collect();
        // The inner key column, checked on each fetched row: the ids name the
        // rows the index held for the key, not the rows' keys now
        let inner_key_idx = inner_cols
            .iter()
            .position(|c| eq_names(bare_name(c), &inner_key_col));
        let outer_len = outer_cols.len();
        let mut all_columns = outer_cols;
        all_columns.extend(inner_cols.iter().cloned());

        // Where each group column and aggregate argument lives in the joined row
        let mut group_idx = Vec::with_capacity(group_names.len());
        for name in &group_names {
            match Self::find_column_index_by_name(name, &all_columns) {
                Some(idx) => group_idx.push(idx),
                None => return Ok(None),
            }
        }
        let mut agg_idx = Vec::with_capacity(aggregations.len());
        for agg in &aggregations {
            if agg.column == "*" {
                agg_idx.push(None);
            } else {
                match Self::find_column_index_by_name(&agg.column, &all_columns) {
                    Some(idx) => agg_idx.push(Some(idx)),
                    None => return Ok(None),
                }
            }
        }
        let in_explicit_transaction = self.active_transaction.lock().is_some();
        let mut outer_limit = if in_explicit_transaction {
            None
        } else {
            Some(plan.cap)
        };
        #[cfg(any(test, feature = "test-failpoints"))]
        crate::test_failpoints::join_side_ran();
        let (outer_result, outer_cols, outer_bounded, outer_token) =
            self.read_join_side(&join_source.left, &ctx_join, left, None, outer_limit, 0)?;
        if outer_cols[..] != all_columns[..outer_len] {
            return Err(Error::SchemaChanged {
                table: left_ts.name.value.to_string(),
            });
        }
        if !outer_bounded {
            outer_limit = None;
        }
        // Without a cross filter the operator builds only the columns the
        // groups and aggregates read
        let projection = if cross_filter.is_none() {
            use crate::executor::operators::index_nested_loop::ColumnSource;
            let mut sources: Vec<ColumnSource> = Vec::new();
            let mut place = |idx: usize| -> usize {
                let source = if idx < outer_cols.len() {
                    ColumnSource::Outer(idx)
                } else {
                    ColumnSource::Inner(idx - outer_cols.len())
                };
                match sources.iter().position(|s| *s == source) {
                    Some(at) => at,
                    None => {
                        sources.push(source);
                        sources.len() - 1
                    }
                }
            };
            for idx in group_idx.iter_mut() {
                *idx = place(*idx);
            }
            for idx in agg_idx.iter_mut().flatten() {
                *idx = place(*idx);
            }
            Some(sources)
        } else {
            None
        };
        let mut result_columns: Vec<String> = group_names.clone();
        for agg in &aggregations {
            result_columns.push(
                agg.alias
                    .clone()
                    .unwrap_or_else(|| agg.get_expression_name()),
            );
        }
        let having = match &stmt.having {
            Some(having) => {
                let group_items: Vec<crate::executor::aggregation::GroupByItem> = group_names
                    .iter()
                    .map(|name| crate::executor::aggregation::GroupByItem::Column(name.clone()))
                    .collect();
                let slots = crate::executor::aggregation::aggregate_slot_keys(
                    &group_items,
                    &aggregations,
                    &stmt.columns,
                );
                // Bound after compiling: a value that fails to fold, such as
                // an invalid pattern, errs only where the run reaches it
                let program = super::aggregation::compile_over_groups(
                    having,
                    (stmt, &result_columns),
                    global_registry(),
                    &slots,
                    false,
                    None,
                )?;
                Some(super::expression::Program::bound(program, ctx.params()))
            }
            None => None,
        };
        let mut cross = match cross_filter {
            Some(cross) => {
                let blocks = run.map(|run| run.blocks);
                let program = self.join_where(
                    prepared,
                    WhereSite::IndexJoin,
                    stmt,
                    cross,
                    &all_columns,
                    blocks,
                )?;
                Some(JoinedWhere::new(program, run.map(|run| run.run), ctx))
            }
            None => None,
        };
        let cross_blocks = run.and_then(|run| run.site(false));
        let pair_blocks = run.and_then(|run| run.site(true));
        // A right-side filter the storage layer takes whole runs inside the
        // inner fetch, built once so every chunk sees the same predicate; a
        // partial or refused one stays a residual on the joined row
        let inner_filter = right_filter
            .filter(|rf| run.is_none() || !Self::has_subqueries(rf))
            .and_then(|rf| {
                let rf = crate::executor::utils::strip_table_qualifier(rf, inner_alias);
                match pushdown::try_pushdown(&rf, inner_table.schema(), Some(ctx)) {
                    (Some(expr), false) => Some(expr),
                    _ => None,
                }
            });
        // The probe answers one equality, so the rest of the ON clause and a
        // right-side filter the fetch did not take are asked of each pair;
        // with the statement's blocks, the clauses they rewrote
        let (on, outer_names, inner_names, right) = match run {
            Some(run) => (
                run.blocks.on.as_ref(),
                &run.blocks.left,
                &run.blocks.right,
                run.blocks.sides[1].clone(),
            ),
            None => (
                join_source.condition.as_deref(),
                &outer_cols,
                &inner_cols,
                right_filter.map(|rf| add_table_qualifier(rf, inner_alias)),
            ),
        };
        let residual = combine_predicates_with_and(
            on.and_then(|on| {
                // The left side is the outer one here
                index_join_residual(
                    on,
                    outer_names,
                    inner_names,
                    (Some(outer_key_idx), inner_key_idx),
                )
            })
            .into_iter()
            .chain(right.filter(|_| inner_filter.is_none()))
            .collect(),
        );
        let build_residual_filter = || {
            residual
                .as_ref()
                .map(|expr| match run {
                    Some(run) => run
                        .blocks
                        .compile(expr, true, global_registry())
                        .map(|p| JoinFilter::from_program(p).with_context(ctx)),
                    None => super::aggregation::compile_over_pair(expr, &outer_cols, &inner_cols)
                        .map(|p| JoinFilter::from_program(p).with_context(ctx)),
                })
                .transpose()
        };
        let mut funcs: Vec<crate::functions::aggregate::AggregateState> =
            Vec::with_capacity(aggregations.len());
        for agg in &aggregations {
            funcs.push(
                agg.state(global_registry())
                    .ok_or_else(|| Error::internal(format!("aggregate {} vanished", agg.name)))?,
            );
        }
        let count_star = Value::Integer(1);
        let op_join_type = OperatorJoinType::parse(join_type);
        let want = plan.want;
        let failed = crate::executor::aggregation::extra_args_failure(&aggregations);

        // Fold one finished group into an output row; true when HAVING kept it
        let finish = |first: &Row,
                      funcs: &mut [crate::functions::aggregate::AggregateState],
                      groups: &mut RowVec|
         -> Result<bool> {
            if let Some(error) = failed {
                return Err(error.clone());
            }
            let mut values = Vec::with_capacity(result_columns.len());
            for &idx in &group_idx {
                values.push(first.get(idx).cloned().unwrap_or_else(Value::null_unknown));
            }
            for func in funcs.iter() {
                values.push(func.result()?);
            }
            let row = Row::from_values(values);
            if let Some(having) = &having {
                thread_local! {
                    static VM: std::cell::RefCell<ExprVM> = std::cell::RefCell::new(ExprVM::new());
                }
                let exec = super::aggregation::slot_context(&row, ctx);
                // A function HAVING calls may run such a join again on this thread
                let passes = VM.with(|vm| match vm.try_borrow_mut() {
                    Ok(mut vm) => vm.execute_bool_checked(having, &exec),
                    Err(_) => ExprVM::new().execute_bool_checked(having, &exec),
                })?;
                if !passes {
                    return Ok(false);
                }
            }
            groups.push((groups.len() as i64, row));
            Ok(true)
        };

        let mut groups = RowVec::new();
        let mut outer_result = outer_result;
        let mut inner_table = Some(inner_table);
        let mut fetched = 0usize;
        let mut consistent = false;
        loop {
            let outer_op: Box<dyn Operator> =
                Box::new(QueryResultOperator::new(outer_result, outer_cols.len()));
            let table = match inner_table.take() {
                Some(table) => table,
                None => match self.index_join_inner(
                    &snapshot,
                    ctx,
                    &table_name,
                    &lookup_strategy,
                    &inner_key_col,
                    Some(inner_token),
                )? {
                    Some(table) => table,
                    None => return Ok(None),
                },
            };
            JoinPath::GroupedIndexJoin.taken();
            let mut op = IndexNestedLoopJoinOperator::new(
                outer_op,
                table,
                inner_cols.len(),
                op_join_type,
                outer_key_idx,
                lookup_strategy.clone(),
                build_residual_filter()?,
            )
            .with_inner_key(inner_key_idx)
            .with_blocks(pair_blocks)
            .with_deadline(ctx.deadline_of_call());
            if let Some(filter) = &inner_filter {
                op = op.with_inner_filter(filter.clone());
            }
            if let Some(sources) = &projection {
                op = op.with_projection(sources.clone());
            }
            op.open()?;
            // The group columns cover the left primary key, so a change in them
            // is a new left row
            let mut current: Option<Row> = None;
            let mut enough = false;
            while let Some(row_ref) = op.next()? {
                let row = row_ref.into_owned();
                if let Some(cross) = cross.as_mut()
                    && !cross.matches(&row, cross_blocks)?
                {
                    continue;
                }
                let new_group = match &current {
                    Some(first) => group_idx.iter().any(|&idx| first.get(idx) != row.get(idx)),
                    None => true,
                };
                if new_group {
                    if let Some(first) = current.take()
                        && finish(&first, &mut funcs, &mut groups)?
                        && groups.len() >= want
                    {
                        enough = true;
                        break;
                    }
                    for func in funcs.iter_mut() {
                        func.reset();
                    }
                    current = Some(row.clone());
                }
                for (i, func) in funcs.iter_mut().enumerate() {
                    let value = match agg_idx[i] {
                        Some(idx) => row.get(idx),
                        None => Some(&count_star),
                    };
                    if let Some(value) = value {
                        func.accumulate(value);
                    }
                }
            }
            if !enough && let Some(first) = current.take() {
                finish(&first, &mut funcs, &mut groups)?;
            }
            op.close()?;
            // A probe the inner table could not answer: the groups so far are
            // no answer, and the caller reduces and hashes instead
            if op.needs_fallback() {
                return Ok(None);
            }
            if enough || groups.len() >= want {
                break;
            }
            let cap = match outer_limit {
                Some(cap) if op.outer_rows_seen() == cap => cap,
                _ => break,
            };
            let boundary = op.last_outer_row().cloned();
            fetched = fetched.saturating_add(cap);
            let next = next_left_chunk(fetched, groups.len(), want);
            outer_limit = Some(next);
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::join_next_chunk();
            let window = LeftWindow {
                offset: fetched,
                cap: next,
                boundary,
            };
            if let Some((more, _, bounded, token)) =
                self.left_chunk(&join_source.left, &ctx_join, left, &window, consistent)?
            {
                same_outer_source(&join_source.left, outer_token, token, bounded)?;
                outer_result = more;
                continue;
            }
            snapshot = self.new_statement_snapshot(
                crate::core::IsolationLevel::SnapshotIsolation,
                ctx.statement_view(),
            )?;
            ctx_join = ctx.with_statement_snapshot(snapshot.clone());
            consistent = true;
            groups.clear();
            outer_limit = Some(fetched.saturating_add(next));
            fetched = 0;
            let (restarted, _, bounded, token) =
                self.read_join_side(&join_source.left, &ctx_join, left, None, outer_limit, 0)?;
            same_outer_source(&join_source.left, outer_token, token, bounded)?;
            outer_result = restarted;
        }

        let (final_columns, final_rows) = self.apply_post_aggregation_expressions(
            stmt,
            ctx,
            &all_columns,
            &aggregations,
            result_columns,
            groups,
            None,
        )?;
        let mut rows = final_rows.into_vec();
        rows.drain(..plan.offset.min(rows.len()));
        rows.truncate(plan.limit);
        let columns = CompactArc::new(final_columns);
        let result =
            ExecutorResult::with_arc_columns(CompactArc::clone(&columns), RowVec::from_vec(rows));
        Ok(Some((Box::new(result), columns, true, None)))
    }

    /// Runs a join operator to completion or to `limit` rows. The cross-table
    /// filter is applied per row so filtered rows never count toward the limit.
    fn collect_join_rows(
        join_op: &mut dyn Operator,
        limit: Option<u64>,
        mut cross: Option<&mut JoinedWhere<'_, '_>>,
        blocks: Option<&dyn SubqueryExecutor>,
        out: &mut RowVec,
    ) -> Result<()> {
        join_op.open()?;
        while let Some(row_ref) = join_op.next()? {
            let row = row_ref.into_owned();
            if let Some(filter) = cross.as_deref_mut()
                && !filter.matches(&row, blocks)?
            {
                continue;
            }
            out.push((out.len() as i64, row));
            if limit.is_some_and(|lim| out.len() >= lim as usize) {
                break;
            }
        }
        join_op.close()
    }

    /// Whether a join orders its rows itself: an ORDER BY, without an
    /// aggregate or window function, which order after aggregating and so
    /// see the untruncated rows, without DISTINCT, which merges rows before
    /// the LIMIT counts them, and without a key reading the output (an
    /// ordinal, or a name bound to an alias's column), which only the
    /// standard path holds
    fn join_sorts_rows(stmt: &SelectStatement, classification: &QueryClassification) -> bool {
        let reads_output = stmt.order_by.iter().any(|ob| {
            matches!(
                bind_order_key(&ob.expression, stmt),
                OrderKey::Ordinal(_) | OrderKey::Item(_)
            )
        });
        !classification.has_aggregation
            && !classification.has_window_functions
            && !reads_output
            && !stmt.distinct
            && stmt.distinct_on.is_empty()
            && !stmt.order_by.is_empty()
    }

    /// What `read` makes of the programs of `stmt`'s ORDER BY keys over the
    /// joined rows' `columns`, held by the `prepared` join when there is one;
    /// Err when a key does not compile. A joined side's merged column is not
    /// among `columns` by its bare name, so over a side's merge the keys are
    /// bound by `held`'s joined scope instead, as the standard path's names
    /// are, and a SELECT item naming what that scope does not answer is Err
    /// too; the programs held, the names are not checked again
    fn join_order_programs<R>(
        prepared: Option<&PreparedJoin>,
        held: Option<&JoinBlocks>,
        stmt: &SelectStatement,
        columns: &[String],
        read: impl FnOnce(&[SharedProgram]) -> R,
    ) -> Result<R> {
        // No programs when a key's names or a subquery refuse it, which the
        // same plan and columns decide again on every run; a refusal a
        // function registered later may lift is not held
        let compile = || -> Result<Option<BuiltPrograms>> {
            let registry = global_registry();
            let scoped = held.filter(|held| held.sides_merge());
            let compile_ctx = match scoped {
                Some(_) => CompileContext::bound(registry),
                None => CompileContext::new(columns, registry),
            };
            let unbound = |held: &JoinBlocks| {
                (stmt.columns.iter()).any(|item| held.bind_joined(item, &|_| false).is_err())
            };
            if scoped.is_some_and(unbound) {
                return Ok(None);
            }
            let alias = |id: &Identifier| select_alias(stmt, id);
            let mut programs = BuiltPrograms::new();
            for ob in &stmt.order_by {
                // A subquery runs only in a prepared plan, never here
                if Self::has_subqueries(&ob.expression) {
                    return Ok(None);
                }
                let Ok(key) =
                    (scoped.map(|held| held.bind_joined(&ob.expression, &alias))).transpose()
                else {
                    return Ok(None);
                };
                match ExprCompiler::new(&compile_ctx)
                    .compile(key.as_ref().unwrap_or(&ob.expression))
                {
                    Ok(program) => programs.push(CompactArc::new(program)),
                    Err(CompileError::ColumnNotFound(_) | CompileError::Ambiguous(_)) => {
                        return Ok(None)
                    }
                    // A function registered later may compile on the next run
                    Err(e) => return Err(Error::internal(format!("Compile error: {}", e))),
                }
            }
            Ok(Some(programs))
        };
        let refused = || Error::internal("ORDER BY keys the join does not compile");
        match prepared {
            // Keys the names refuse are held as no programs, so a run again
            // leaves the rows to the sort unasked
            Some(prepared) => prepared
                .programs(
                    |held| matches!(held, JoinProgramKey::OrderKeys { columns: held } if held == columns),
                    || JoinProgramKey::OrderKeys {
                        columns: columns.to_vec(),
                    },
                    || compile().map(Option::unwrap_or_default),
                    |programs| (!programs.is_empty()).then(|| read(programs)),
                )?
                .ok_or_else(refused),
            None => compile()?.map(|programs| read(&programs)).ok_or_else(refused),
        }
    }

    /// The LIMIT and OFFSET under which a join keeps only the rows its
    /// top-N holds as it makes them, from the joined rows' `columns`. A LIMIT
    /// bounds them; with an OFFSET alone every row would be kept. The rows
    /// it lets go are gone, so a key that fails cannot hand them to the
    /// standard path as a sort over every row does; there the SELECT list
    /// and keys run row by row after every row's conditions. A failing key
    /// is the statement's error only where nothing else can fail first: no
    /// SELECT item, no name of an item or key that no joined column answers,
    /// no condition on the joined rows (`conditioned` tells), so a key that
    /// may fail beside them, or that draws per call, leaves the rows to that
    /// sort
    fn join_top_bounds(
        stmt: &SelectStatement,
        classification: &QueryClassification,
        ctx: &ExecutionContext,
        (columns, held): (&[String], Option<&JoinBlocks>),
        conditioned: bool,
    ) -> Option<(usize, usize)> {
        if !Self::join_sorts_rows(stmt, classification) {
            return None;
        }
        // An error here is the standard path's, after the rows
        let counts = row_counts(stmt, ctx).ok()?;
        let limit = counts.limit?;
        let bounds = (limit, counts.offset);
        let keys = || stmt.order_by.iter().map(|ob| &ob.expression);
        if keys().all(cannot_fail_value) {
            return Some(bounds);
        }
        if conditioned || !stmt.columns.iter().all(cannot_fail_value) {
            return None;
        }
        // A key drawing per call is drawn again by the sort over every row
        // after its error, which may then give rows
        let registry = global_registry();
        if keys().any(|key| expression_volatility(key, registry) == Volatility::PerCall) {
            return None;
        }
        // Over a side's merge the keys' programs are bound by the joined
        // scope, which checks the items' and keys' names once, with them
        if held.is_some_and(JoinBlocks::sides_merge) {
            return Some(bounds);
        }
        let names = CompileContext::new(columns, registry);
        let mut every = stmt.columns.iter().chain(keys());
        every
            .all(|expr| names_bound(&names, expr))
            .then_some(bounds)
    }

    /// The rows of the opened join `next` writes that the statement's top-N
    /// keeps past `offset`, at most `limit`, by the keys `programs` compute
    /// in the order of `order_by`, each row first asked `cross`; a row the
    /// top-N lets go lends its storage to the next row. A key's error is the
    /// statement's
    #[allow(clippy::too_many_arguments)]
    fn top_joined_rows(
        mut next: impl FnMut(&mut Row) -> Result<bool>,
        mut cross: Option<&mut JoinedWhere<'_, '_>>,
        blocks: Option<&dyn SubqueryExecutor>,
        programs: &[SharedProgram],
        order_by: &[OrderByExpression],
        (limit, offset): (usize, usize),
        ctx: &ExecutionContext,
    ) -> Result<RowVec> {
        let order: Vec<(Option<usize>, bool, Option<bool>)> = (order_by.iter().enumerate())
            .map(|(at, ob)| (Some(at), ob.ascending, ob.nulls_first))
            .collect();
        let compare = move |a: &Row, b: &Row| Self::compare_rows_with_indices(a, b, &order);
        let mut top = super::result::TopN::new(compare, limit, offset);
        // The rows kept, each with its place among the joined rows, in the
        // slot its keys name after them; a slot let go is taken again
        let mut held: Vec<(i64, Row)> = Vec::new();
        let mut free: Vec<usize> = Vec::new();
        let slot_of = |keyed: &Row| match keyed.get(programs.len()) {
            Some(Value::Integer(slot)) => *slot as usize,
            _ => usize::MAX,
        };
        let mut vm = ExprVM::new();
        let mut row = Row::new();
        let mut spare: Vec<Value> = Vec::new();
        let mut joined = 0usize;
        while next(&mut row)? {
            let place = joined as i64;
            joined += 1;
            if let Some(filter) = cross.as_deref_mut()
                && !filter.matches(&row, blocks)?
            {
                continue;
            }
            let mut keys = std::mem::take(&mut spare);
            keys.clear();
            let exec = super::aggregation::slot_context(&row, ctx);
            for program in programs {
                // A deadline the keys outlasted comes before their error, as
                // after a sort over every row
                let key = vm.execute(program, &exec);
                keys.push(key.map_err(|e| ctx.check_deadline().err().unwrap_or(e))?);
            }
            let slot = free.last().copied().unwrap_or(held.len());
            keys.push(Value::Integer(slot as i64));
            let keyed = Row::from_values(keys);
            if !top.admits(&keyed) {
                spare = keyed.into_values();
                continue;
            }
            match free.pop() {
                Some(slot) => {
                    held[slot].0 = place;
                    std::mem::swap(&mut held[slot].1, &mut row);
                }
                None => held.push((place, std::mem::take(&mut row))),
            }
            if let Some(dropped) = top.push(keyed) {
                free.push(slot_of(&dropped));
                spare = dropped.into_values();
            }
        }
        ctx.charge(DeadlineSite::Sort, joined)?;
        let mut rows = RowVec::new();
        for keyed in top.into_rows() {
            if let Some((place, row)) = held.get_mut(slot_of(&keyed)) {
                rows.push((*place, std::mem::take(row)));
            }
        }
        Ok(rows)
    }

    /// The first `cap` rows of `result`, shared as they are when it holds no
    /// more; an error in the rows read is the result's
    fn first_rows(mut result: Box<dyn QueryResult>, cap: usize) -> Result<CompactArc<Vec<Row>>> {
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

    /// Project rows with optional table alias
    pub(crate) fn project_rows_with_alias(
        &self,
        select_exprs: &[Expression],
        rows: RowVec,
        all_columns: &[String],
        table_alias: Option<&str>,
    ) -> Result<RowVec> {
        let plan = self.select_projection(select_exprs, all_columns, table_alias)?;
        Ok(Self::run_select_projection(&plan, rows))
    }

    /// How a SELECT list projects rows of `all_columns`, found before any row
    fn select_projection(
        &self,
        select_exprs: &[Expression],
        all_columns: &[String],
        table_alias: Option<&str>,
    ) -> Result<SelectProjection> {
        // Check if this is SELECT * (no projection needed)
        // Note: QualifiedStar (t.*) DOES need projection to filter columns
        if select_exprs.len() == 1 && matches!(&select_exprs[0], Expression::Star(_)) {
            return Ok(SelectProjection::Whole);
        }

        // Handle SELECT t.* - filter to only columns matching the qualifier
        if select_exprs.len() == 1
            && let Expression::QualifiedStar(qs) = &select_exprs[0]
        {
            let mut indices_to_use = Vec::new();
            for_each_qualified_star_column(all_columns, &qs.qualifier, table_alias, |idx, _| {
                indices_to_use.push(idx)
            });

            // OPTIMIZATION: If selecting all columns in order (identity), pass through directly
            let is_identity = indices_to_use.len() == all_columns.len()
                && indices_to_use.iter().enumerate().all(|(i, &idx)| i == idx);

            if is_identity {
                return Ok(SelectProjection::Whole);
            }
            return Ok(SelectProjection::Subset(indices_to_use));
        }

        // OPTIMIZATION: For fast path check, use linear search to avoid HashMap allocation.
        // Linear search with eq_names is faster than HashMap for small N
        // due to cache locality and zero allocation overhead.
        // HashMap will be built lazily only if we need project_rows_optimized.

        // Helper function for column lookup using linear search
        let find_column_index = |name: &str, columns: &[String]| -> Option<usize> {
            // Linear search with case-insensitive comparison
            columns.iter().position(|c| eq_names(c, name)).or_else(|| {
                // Try unqualified match for qualified column names
                columns
                    .iter()
                    .position(|c| split_qualified(c).is_some_and(|(_, bare)| eq_names(bare, name)))
            })
        };
        let find_qualified = |qid: &QualifiedIdentifier| {
            input_column_index(
                all_columns,
                Some(&qid.qualifier.value_lower),
                &qid.name.value_lower,
            )
        };

        // Fast path: Check if all expressions are simple column references
        // If so, we can use direct index-based projection without creating Evaluators
        let mut simple_column_indices: Vec<usize> = Vec::with_capacity(select_exprs.len());
        let mut all_simple = true;

        for expr in select_exprs.iter() {
            match expr {
                Expression::Star(_) => {
                    // Expand all columns
                    for idx in 0..all_columns.len() {
                        simple_column_indices.push(idx);
                    }
                }
                Expression::QualifiedStar(qs) => {
                    for_each_qualified_star_column(
                        all_columns,
                        &qs.qualifier,
                        table_alias,
                        |idx, _| simple_column_indices.push(idx),
                    );
                }
                Expression::Identifier(id) => {
                    // Use linear search for fast path check
                    if let Some(idx) = find_column_index(&id.value_lower, all_columns) {
                        simple_column_indices.push(idx);
                    } else {
                        all_simple = false;
                        break;
                    }
                }
                Expression::QualifiedIdentifier(qid) => {
                    if let Some(idx) = find_qualified(qid) {
                        simple_column_indices.push(idx);
                    } else {
                        all_simple = false;
                        break;
                    }
                }
                Expression::Aliased(aliased) => {
                    // Check if the inner expression is a simple column reference
                    match &*aliased.expression {
                        Expression::Identifier(id) => {
                            if let Some(idx) = find_column_index(&id.value_lower, all_columns) {
                                simple_column_indices.push(idx);
                            } else {
                                all_simple = false;
                                break;
                            }
                        }
                        Expression::QualifiedIdentifier(qid) => {
                            if let Some(idx) = find_qualified(qid) {
                                simple_column_indices.push(idx);
                            } else {
                                all_simple = false;
                                break;
                            }
                        }
                        _ => {
                            all_simple = false;
                            break;
                        }
                    }
                }
                _ => {
                    all_simple = false;
                    break;
                }
            }
        }

        // Use fast path if all columns are simple references
        // IMPORTANT: Only use take_columns if no index appears twice, otherwise
        // the second take of the same index would get null (value already moved)
        if all_simple && !simple_column_indices.is_empty() {
            // Check for duplicate indices (can happen with ambiguous column names after JOIN)
            let mut seen_indices: KeySet<usize> = KeySet::default();
            let has_duplicates = simple_column_indices
                .iter()
                .any(|&idx| !seen_indices.insert(idx));

            if !has_duplicates {
                // OPTIMIZATION: Check if this is an identity projection (all columns in order)
                // If so, skip the map entirely - no transformation needed
                let is_identity = simple_column_indices.len() == all_columns.len()
                    && simple_column_indices
                        .iter()
                        .enumerate()
                        .all(|(i, &idx)| i == idx);

                if is_identity {
                    return Ok(SelectProjection::Whole);
                }

                // OPTIMIZATION: Use take_columns to move values instead of cloning
                return Ok(SelectProjection::Take(simple_column_indices));
            }
            // Fall through to slow path if there are duplicates
        }

        // A computed item is projected by the statement's plan
        Err(Error::internal(
            "a SELECT list computing its items was projected without its plan",
        ))
    }

    /// The rows `plan` projects
    fn run_select_projection(plan: &SelectProjection, rows: RowVec) -> RowVec {
        if let SelectProjection::Whole = plan {
            return rows;
        }
        let mut projected = RowVec::with_capacity(rows.len());
        Self::project_select_into(plan, rows, &mut projected);
        projected
    }

    /// The rows `plan` projects, put into `out`
    fn project_select_into(plan: &SelectProjection, rows: RowVec, out: &mut impl RowSink) {
        match plan {
            SelectProjection::Whole => {
                for (id, row) in rows.into_iter() {
                    out.put(id, row);
                }
            }
            SelectProjection::Subset(indices) => {
                // Project rows to only include matching columns
                for (id, row) in rows.into_iter() {
                    out.put(id, row.clone_subset(indices));
                }
            }
            SelectProjection::Take(indices) => {
                for (id, row) in rows.into_iter() {
                    out.put(id, row.take_columns(indices));
                }
            }
        }
    }

    /// Project rows including ORDER BY columns not in SELECT
    /// Returns rows with SELECT columns followed by ORDER BY columns
    /// True when an expression names a SELECT alias that no source column
    /// carries. Inside an expression a source column wins over an alias of
    /// the same name, so only a name the source lacks counts here.
    fn reads_a_select_alias(
        expr: &Expression,
        aliases: &KeySet<String>,
        source_columns: &crate::common::StringMap<usize>,
    ) -> bool {
        let check = |e: &Expression| Self::reads_a_select_alias(e, aliases, source_columns);
        let only_an_alias =
            |name: &str| aliases.contains(name) && !source_columns.contains_key(name);

        match expr {
            Expression::Identifier(id) => only_an_alias(id.value_lower.as_str()),
            // An alias is never qualified
            Expression::QualifiedIdentifier(_) => false,
            Expression::IntegerLiteral(_)
            | Expression::FloatLiteral(_)
            | Expression::StringLiteral(_)
            | Expression::BooleanLiteral(_)
            | Expression::NullLiteral(_)
            | Expression::IntervalLiteral(_)
            | Expression::Parameter(_)
            | Expression::Star(_)
            | Expression::QualifiedStar(_)
            | Expression::Default(_) => false,
            Expression::Prefix(p) => check(&p.right),
            Expression::Infix(inf) => check(&inf.left) || check(&inf.right),
            Expression::FunctionCall(fc) => fc.arguments.iter().any(check),
            Expression::Cast(c) => check(&c.expr),
            Expression::Aliased(a) => check(&a.expression),
            Expression::Case(case) => {
                case.value.as_ref().is_some_and(|v| check(v))
                    || case
                        .when_clauses
                        .iter()
                        .any(|w| check(&w.condition) || check(&w.then_result))
                    || case.else_value.as_ref().is_some_and(|e| check(e))
            }
            Expression::Between(b) => check(&b.expr) || check(&b.lower) || check(&b.upper),
            Expression::In(i) => check(&i.left) || check(&i.right),
            Expression::List(list) => list.elements.iter().any(check),
            Expression::ExpressionList(list) => list.expressions.iter().any(check),
            Expression::Like(l) => {
                check(&l.left) || check(&l.pattern) || l.escape.as_deref().is_some_and(check)
            }
            Expression::Window(w) => w.function.arguments.iter().any(check),
            // Anything else is left to the sort, which reads the projected row
            _ => true,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn project_rows_with_order_by(
        &self,
        select_exprs: &[Expression],
        order_by: &[crate::parser::ast::OrderByExpression],
        distinct_on: &[Expression],
        from: Option<&Expression>,
        rows: RowVec,
        all_columns: &CompactArc<Vec<String>>,
        table_alias: Option<&str>,
        ctx: &ExecutionContext,
    ) -> Result<(RowVec, Vec<String>, OutputLayout)> {
        let (plan, extra_names, layout) = self.ordered_projection(
            select_exprs,
            order_by,
            distinct_on,
            from,
            all_columns,
            table_alias,
        );
        let projected = Self::run_ordered_projection(&plan, rows, ctx)?;
        Ok((projected, extra_names, layout))
    }

    /// What a projection keeping the ORDER BY and DISTINCT ON values the
    /// SELECT list leaves out reads per row, the names it appends, and
    /// where each output column comes from
    #[allow(clippy::too_many_arguments)]
    fn ordered_projection(
        &self,
        select_exprs: &[Expression],
        order_by: &[crate::parser::ast::OrderByExpression],
        distinct_on: &[Expression],
        from: Option<&Expression>,
        shared_columns: &CompactArc<Vec<String>>,
        table_alias: Option<&str>,
    ) -> (OrderedProjection, Vec<String>, OutputLayout) {
        let all_columns: &[String] = shared_columns;
        let OrderByProjection {
            col_index_map_lower,
            select_column_indices,
            extra_order_indices,
            computed_order_by,
            computed_distinct_on,
            extra_names,
            extra_sources,
        } = self.order_by_projection(
            select_exprs,
            order_by,
            distinct_on,
            from,
            all_columns,
            false,
        );
        let mut layout = Self::shared_select_layout(
            select_exprs,
            CompactArc::clone(shared_columns),
            table_alias,
        );
        layout.sources.extend(extra_sources);

        // Check if we can use fast path (all simple column refs, no computed DISTINCT ON)
        let all_simple = select_column_indices.iter().all(|idx| idx.is_some())
            && computed_distinct_on.is_empty()
            && computed_order_by.is_empty();

        if all_simple {
            let columns = OrderedProjection::Columns {
                select: select_column_indices,
                extra: extra_order_indices,
            };
            return (columns, extra_names, layout);
        }

        // Each value's source is found once for the statement; an error
        // is raised by the first row that reads it, as evaluating raised it
        let compile_ctx = CompileContext::new(all_columns, global_registry());
        let compile = |expr: &Expression| -> Result<SharedProgram> {
            ExprCompiler::new(&compile_ctx)
                .compile(expr)
                .map(CompactArc::new)
                .map_err(|e| Error::internal(format!("Compile error: {}", e)))
        };
        let mut sources: Vec<Result<ItemSource>> = Vec::with_capacity(select_exprs.len());
        for expr in select_exprs {
            match expr {
                Expression::Star(_) => {
                    sources.extend((0..all_columns.len()).map(|i| Ok(ItemSource::Column(i))))
                }
                Expression::QualifiedStar(star) => for_each_qualified_star_column(
                    all_columns,
                    &star.qualifier,
                    table_alias,
                    |i, _| sources.push(Ok(ItemSource::Column(i))),
                ),
                _ => sources.push(match select_column(expr, &col_index_map_lower) {
                    Some(idx) => idx.map(ItemSource::Column),
                    None => compile(unaliased_item(expr)).map(ItemSource::Program),
                }),
            }
        }
        sources.extend(
            extra_order_indices
                .iter()
                .map(|&idx| Ok(ItemSource::Column(idx))),
        );
        sources.extend(
            computed_order_by
                .iter()
                .chain(&computed_distinct_on)
                .map(|expr| compile(expr).map(ItemSource::Program)),
        );
        (OrderedProjection::Items(sources), extra_names, layout)
    }

    /// The output `stmt` builds from joined rows of `all_columns`, ordered
    /// already when `sorted`, its subqueries run by the statement's
    /// `blocks`; none for a SELECT list holding a subquery the blocks do
    /// not run, whose values each execution finds again
    fn join_output(
        &self,
        stmt: &SelectStatement,
        all_columns: &[String],
        sorted: bool,
        blocks: Option<&JoinBlocks>,
    ) -> Result<Option<JoinOutput>> {
        if let Some(blocks) = blocks {
            debug_assert_eq!(
                blocks.all.len(),
                all_columns.len(),
                "joined rows of {all_columns:?} for blocks over another layout"
            );
            // A set operation's keys sort its whole rows, not its first branch's
            let sorted = sorted || !stmt.set_operations.is_empty();
            return self
                .blocks_output(stmt, all_columns, sorted, blocks)
                .map(Some);
        }
        if stmt.columns.iter().any(Self::has_subqueries) {
            return Ok(None);
        }
        let mut columns = self.get_output_column_names(&stmt.columns, all_columns, None);
        if !sorted && self.order_by_needs_extra_columns(stmt, all_columns) {
            let (plan, extra_names, layout) = self.ordered_projection(
                &stmt.columns,
                &stmt.order_by,
                &stmt.distinct_on,
                stmt.table_expr.as_deref(),
                &CompactArc::new(all_columns.to_vec()),
                None,
            );
            columns.extend(extra_names);
            return Ok(Some(JoinOutput {
                projection: JoinProjection::General(OutputProjection::Ordered(plan)),
                columns: CompactArc::new(columns),
                layout: Some(CompactArc::new(layout)),
                visible: None,
            }));
        }
        let plan = self.select_projection(&stmt.columns, all_columns, None)?;
        Ok(Some(JoinOutput {
            projection: JoinProjection::General(OutputProjection::Select(plan)),
            columns: CompactArc::new(columns),
            layout: Self::output_layout(stmt, all_columns, None).map(CompactArc::new),
            visible: None,
        }))
    }

    /// The output of a join whose SELECT list or ORDER BY holds subqueries
    /// the statement's `blocks` run, projected as a prepared statement's is
    fn blocks_output(
        &self,
        stmt: &SelectStatement,
        all_columns: &[String],
        sorted: bool,
        blocks: &JoinBlocks,
    ) -> Result<JoinOutput> {
        // The rows hold each merged pair apart: a bare name reads its left
        // column, and a star shows that one alone, as the general path does
        let named = merged_names(all_columns.to_vec(), blocks.merges());
        let shown = blocks.star_columns();
        let star = Some((&shown[..], &named[..]));
        let (projection, extra_names, extra_sources) = PreparedProjection::prepare_joined(
            self,
            stmt,
            (&named, all_columns),
            &shown,
            sorted,
            blocks,
        )?;
        let mut columns = Self::output_columns(&stmt.columns, all_columns, None, star, None);
        let layout = || {
            let mut sources = LayoutSources::new();
            Self::output_columns(&stmt.columns, all_columns, None, star, Some(&mut sources));
            OutputLayout {
                input_columns: CompactArc::new(named.clone()),
                sources,
                bound: None,
            }
        };
        if extra_names.is_empty() {
            let keyed = !stmt.order_by.is_empty() || !stmt.distinct_on.is_empty();
            return Ok(JoinOutput {
                projection: JoinProjection::Prepared(projection),
                columns: CompactArc::new(columns),
                layout: keyed.then(|| CompactArc::new(layout())),
                visible: None,
            });
        }
        let visible = columns.len();
        let mut layout = layout();
        layout.sources.extend(extra_sources);
        columns.extend(extra_names);
        Ok(JoinOutput {
            projection: JoinProjection::Prepared(projection),
            columns: CompactArc::new(columns),
            layout: Some(CompactArc::new(layout)),
            visible: Some(visible),
        })
    }

    /// The output the statement's plan holds for joined rows of
    /// `all_columns`, its subqueries run by `blocks`; none without a plan
    fn held_join_output(
        &self,
        prepared: Option<&PreparedJoin>,
        stmt: &SelectStatement,
        all_columns: &[String],
        sorted: bool,
        blocks: Option<&JoinBlocks>,
    ) -> Result<Option<Arc<Option<JoinOutput>>>> {
        prepared
            .map(|prepared| {
                prepared.output(all_columns, sorted, || {
                    self.join_output(stmt, all_columns, sorted, blocks)
                })
            })
            .transpose()
    }

    /// The result `output` builds from joined rows, its subqueries answered
    /// by the statement's `run`; `applied` when the join applied the LIMIT
    /// and OFFSET
    fn join_output_result(
        output: &JoinOutput,
        rows: RowVec,
        applied: bool,
        ctx: &ExecutionContext,
        run: Option<&super::prepared_select::PreparedRunner<'_>>,
    ) -> SelectResult {
        let rows = match &output.projection {
            JoinProjection::General(OutputProjection::Select(plan)) => {
                Self::run_select_projection(plan, rows)
            }
            JoinProjection::General(OutputProjection::Ordered(plan)) => {
                Self::run_ordered_projection(plan, rows, ctx)?
            }
            JoinProjection::Prepared(projection) => {
                let run =
                    run.ok_or_else(|| Error::internal("a join's blocks output without a run"))?;
                projection.project(rows, run)?
            }
        };
        let result = ExecutorResult::with_arc_columns(CompactArc::clone(&output.columns), rows);
        let shape = output.layout.as_ref().map(|layout| SelectShape {
            layout: Some(LaidOut::Shared(CompactArc::clone(layout))),
            visible: output.visible,
        });
        Ok((
            Box::new(result),
            CompactArc::clone(&output.columns),
            applied,
            shape,
        ))
    }

    /// The rows `plan` projects, each with its position as its id
    fn run_ordered_projection(
        plan: &OrderedProjection,
        rows: RowVec,
        ctx: &ExecutionContext,
    ) -> Result<RowVec> {
        let mut projected = RowVec::with_capacity(rows.len());
        Self::project_ordered_into(plan, rows, ctx, &mut projected)?;
        Ok(projected)
    }

    /// The rows `plan` projects, put into `projected` with their positions
    fn project_ordered_into(
        plan: &OrderedProjection,
        mut rows: RowVec,
        ctx: &ExecutionContext,
        projected: &mut impl RowSink,
    ) -> Result<()> {
        let params = ctx.params();
        match plan {
            OrderedProjection::Columns { select, extra } => {
                for (row_id, row) in rows.drain_rows().enumerate() {
                    let mut values = projected.storage(select.len() + extra.len()).into_vec();
                    for &idx in select.iter().flatten().chain(extra) {
                        values.push(row.get(idx).cloned().unwrap_or(Value::null_unknown()));
                    }
                    projected.put(row_id as i64, Row::from_values(values));
                }
            }
            OrderedProjection::Items(sources) => {
                // Slow path: Use Evaluator for complex expressions
                #[cfg(feature = "test-failpoints")]
                crate::test_failpoints::general_path_reached(
                    crate::test_failpoints::GeneralPath::ProjectionEvaluator,
                );
                let bound = bound_items(
                    sources,
                    params,
                    |source| match source {
                        Ok(ItemSource::Program(program)) => Some(program),
                        _ => None,
                    },
                    |program| Ok(ItemSource::Program(program)),
                );
                let sources = bound.as_deref().unwrap_or(sources);
                Self::project_items_into(sources, rows, ctx, params, projected)?;
            }
        }
        Ok(())
    }

    /// The rows `sources` project, read with `params`, put into `projected`
    /// with their positions
    fn project_items_into(
        sources: &[Result<ItemSource>],
        mut rows: RowVec,
        ctx: &ExecutionContext,
        params: &[Value],
        projected: &mut impl RowSink,
    ) -> Result<()> {
        let mut vm = ExprVM::new();
        let transaction_id = ctx.transaction_id();
        for (row_id, row) in rows.drain_rows().enumerate() {
            let exec = ExecuteContext::new(&row).with_run(params, transaction_id, None);
            let mut values = projected.storage(sources.len());
            for source in sources {
                values.push(match source {
                    Ok(ItemSource::Column(idx)) => {
                        row.get(*idx).cloned().unwrap_or(Value::null_unknown())
                    }
                    Ok(ItemSource::Program(program)) => vm.execute(program, &exec)?,
                    Err(e) => return Err(e.clone()),
                });
            }
            projected.put(row_id as i64, Row::from_compact_vec(values));
        }
        Ok(())
    }

    /// Which columns an ORDER BY or DISTINCT ON projection reads by index,
    /// which it computes, and the names of what it appends after the SELECT;
    /// a key holding a subquery is computed too with `computes_subqueries`
    pub(super) fn order_by_projection<'e>(
        &self,
        select_exprs: &'e [Expression],
        order_by: &'e [crate::parser::ast::OrderByExpression],
        distinct_on: &'e [Expression],
        from: Option<&Expression>,
        all_columns: &[String],
        computes_subqueries: bool,
    ) -> OrderByProjection<'e> {
        // Build column index map ONCE with KeyMap for O(1) lookup
        let col_index_map_lower = build_column_index_map(all_columns);
        // The names below are read for the keys only
        let keyed = !order_by.is_empty() || !distinct_on.is_empty();

        // Where each SELECT item reads from, which carries a key it reads
        let sources = match keyed {
            true => Self::select_sources(select_exprs, all_columns, None),
            false => LayoutSources::new(),
        };
        let uncarried = |qualifier: Option<&str>, name: &str| {
            OutputLayout::uncarried_input(&sources, all_columns, qualifier, name)
        };

        // The names the projection alone brings into scope
        let select_aliases: KeySet<String> = select_exprs
            .iter()
            .filter(|_| keyed)
            .filter_map(|e| match e {
                Expression::Aliased(a) => Some(a.alias.value_lower.to_string()),
                _ => None,
            })
            .collect();

        // Find ORDER BY and DISTINCT ON columns not in SELECT
        let mut extra_order_indices: Vec<usize> = Vec::new();
        // A key expression is read from a column of its own, so the sort
        // and DISTINCT ON have something to read once the projection has run
        let mut computed_order_by: Vec<&Expression> = Vec::new();
        let mut computed_distinct_on: Vec<&Expression> = Vec::new();
        let keys = order_by
            .iter()
            .map(|ob| (&ob.expression, false))
            .chain(distinct_on.iter().map(|expr| (expr, true)));
        for (expr, distinct) in keys {
            match expr {
                Expression::Identifier(id) => {
                    if let Some(idx) = uncarried(None, &id.value_lower)
                        && !extra_order_indices.contains(&idx)
                    {
                        extra_order_indices.push(idx);
                    }
                }
                Expression::QualifiedIdentifier(qi) if reads_input(from, qi) => {
                    if let Some(idx) =
                        uncarried(Some(&qi.qualifier.value_lower), &qi.name.value_lower)
                        && !extra_order_indices.contains(&idx)
                    {
                        extra_order_indices.push(idx);
                    }
                }
                // A subquery is read per row against the parent, which the
                // sort does for itself, so it is not read from a column here.
                // Neither is an expression naming an alias, which the row
                // only carries once the projection has run
                other
                    if !matches!(
                        other,
                        Expression::Identifier(_) | Expression::QualifiedIdentifier(_)
                    ) && match Self::has_subqueries(other) {
                        // The blocks' family keeps out a key naming an alias
                        true => computes_subqueries,
                        false => !Self::reads_a_select_alias(
                            other,
                            &select_aliases,
                            &col_index_map_lower,
                        ),
                    } =>
                {
                    let key = ExprKey::of(other);
                    if !select_exprs
                        .iter()
                        .any(|item| ExprKey::of(unaliased_item(item)) == key)
                        && !computed_order_by
                            .iter()
                            .chain(&computed_distinct_on)
                            .any(|e| ExprKey::of(e) == key)
                    {
                        match distinct {
                            true => computed_distinct_on.push(other),
                            false => computed_order_by.push(other),
                        }
                    }
                }
                // An expression the sort evaluates carries the input columns
                // it names, which the sort reads by the layout
                other if Self::has_subqueries(other) => {
                    visit_expression_inputs(other, from, &mut |_, key| {
                        if let OrderKey::Input(qualifier, name) = key
                            && let Some(idx) = input_column_index(all_columns, qualifier, name)
                            && !extra_order_indices.contains(&idx)
                        {
                            extra_order_indices.push(idx);
                        }
                    });
                }
                _ => {}
            }
        }

        // A correlated subquery in a sort key reads the parent row, so every
        // column rides along until the sort has run
        if !computes_subqueries
            && order_by
                .iter()
                .map(|ob| &ob.expression)
                .chain(distinct_on)
                .any(Self::has_correlated_subqueries)
        {
            for idx in 0..all_columns.len() {
                if !extra_order_indices.contains(&idx) {
                    extra_order_indices.push(idx);
                }
            }
        }

        // Build column indices for SELECT expressions
        let mut select_column_indices: Vec<Option<usize>> = Vec::with_capacity(select_exprs.len());
        for expr in select_exprs.iter() {
            match expr {
                Expression::Identifier(id) => {
                    select_column_indices
                        .push(col_index_map_lower.get(id.value_lower.as_str()).copied());
                }
                Expression::QualifiedIdentifier(qid) => {
                    select_column_indices.push(qualified_index(
                        &col_index_map_lower,
                        &qid.qualifier.value_lower,
                        &qid.name.value_lower,
                    ));
                }
                Expression::Aliased(aliased) => match &*aliased.expression {
                    Expression::Identifier(id) => {
                        select_column_indices
                            .push(col_index_map_lower.get(id.value_lower.as_str()).copied());
                    }
                    Expression::QualifiedIdentifier(qid) => {
                        select_column_indices.push(qualified_index(
                            &col_index_map_lower,
                            &qid.qualifier.value_lower,
                            &qid.name.value_lower,
                        ));
                    }
                    _ => select_column_indices.push(None),
                },
                _ => select_column_indices.push(None),
            }
        }

        // The names of the columns appended below, in the order they are
        // appended, so the caller can put them on the end of its own list
        let mut extra_names: Vec<String> = extra_order_indices
            .iter()
            .map(|idx| all_columns[*idx].clone())
            .collect();
        extra_names.extend(
            computed_order_by
                .iter()
                .chain(&computed_distinct_on)
                .map(|expr| ExprKey::of(expr).hidden_column_name()),
        );
        let computed = computed_order_by.len() + computed_distinct_on.len();
        let extra_sources = extra_order_indices
            .iter()
            .map(|&idx| Some(idx))
            .chain(std::iter::repeat_n(None, computed))
            .map(|input| ColumnSource { item: None, input })
            .collect();

        OrderByProjection {
            col_index_map_lower,
            select_column_indices,
            extra_order_indices,
            computed_order_by,
            computed_distinct_on,
            extra_names,
            extra_sources,
        }
    }

    /// Get output column names from SELECT expressions
    pub(crate) fn get_output_column_names(
        &self,
        select_exprs: &[Expression],
        all_columns: &[String],
        table_alias: Option<&str>,
    ) -> Vec<String> {
        Self::output_columns(select_exprs, all_columns, table_alias, None, None)
    }

    /// The layout of the output columns `select_exprs` give over the input
    /// `all_columns`, from the expansion that names them
    pub(crate) fn select_layout(
        select_exprs: &[Expression],
        all_columns: &[String],
        table_alias: Option<&str>,
    ) -> OutputLayout {
        Self::shared_select_layout(
            select_exprs,
            CompactArc::new(all_columns.to_vec()),
            table_alias,
        )
    }

    /// `select_layout` over input columns a source already holds shared
    pub(crate) fn shared_select_layout(
        select_exprs: &[Expression],
        all_columns: CompactArc<Vec<String>>,
        table_alias: Option<&str>,
    ) -> OutputLayout {
        OutputLayout {
            sources: Self::select_sources(select_exprs, &all_columns, table_alias),
            input_columns: all_columns,
            bound: None,
        }
    }

    /// The source of each output column `select_exprs` give over the input
    /// `all_columns`, without the input names a layout holds
    pub(crate) fn select_sources(
        select_exprs: &[Expression],
        all_columns: &[String],
        table_alias: Option<&str>,
    ) -> LayoutSources {
        let mut sources = LayoutSources::new();
        Self::output_columns(
            select_exprs,
            all_columns,
            table_alias,
            None,
            Some(&mut sources),
        );
        sources
    }

    /// The layout of `stmt`'s output columns over the input `all_columns`,
    /// for its ORDER BY and DISTINCT ON to read; None without either
    pub(crate) fn output_layout(
        stmt: &SelectStatement,
        all_columns: &[String],
        table_alias: Option<&str>,
    ) -> Option<OutputLayout> {
        (!stmt.order_by.is_empty() || !stmt.distinct_on.is_empty())
            .then(|| Self::select_layout(&stmt.columns, all_columns, table_alias))
    }

    /// `output_layout` over input columns a source already holds shared
    pub(crate) fn shared_output_layout(
        stmt: &SelectStatement,
        all_columns: &CompactArc<Vec<String>>,
        table_alias: Option<&str>,
    ) -> Option<OutputLayout> {
        (!stmt.order_by.is_empty() || !stmt.distinct_on.is_empty()).then(|| {
            Self::shared_select_layout(&stmt.columns, CompactArc::clone(all_columns), table_alias)
        })
    }

    /// The layout of a grouped or windowed result of `stmt`: its first
    /// columns those of the SELECT list over `all_columns`, the rest appended
    /// for ORDER BY, a hidden key computing an expression and any other
    /// column carrying the input column it is named after. None without an
    /// ORDER BY or a DISTINCT ON
    pub(crate) fn result_layout(
        stmt: &SelectStatement,
        all_columns: &[String],
        table_alias: Option<&str>,
        result_columns: &[String],
    ) -> Option<OutputLayout> {
        let layout = Self::output_layout(stmt, all_columns, table_alias)?;
        Some(Self::appended_layout(layout, all_columns, result_columns))
    }

    /// `result_layout` over input columns a source already holds shared
    pub(crate) fn shared_result_layout(
        stmt: &SelectStatement,
        all_columns: &CompactArc<Vec<String>>,
        table_alias: Option<&str>,
        result_columns: &[String],
    ) -> Option<OutputLayout> {
        let layout = Self::shared_output_layout(stmt, all_columns, table_alias)?;
        Some(Self::appended_layout(layout, all_columns, result_columns))
    }

    /// `layout` with a source for each of `result_columns` past its own
    fn appended_layout(
        mut layout: OutputLayout,
        all_columns: &[String],
        result_columns: &[String],
    ) -> OutputLayout {
        let appended = result_columns
            .get(layout.sources.len()..)
            .unwrap_or_default();
        for name in appended {
            let input = match ExprKey::from_hidden_column_name(name) {
                Some(_) => None,
                None => match split_qualified(&folded(name)) {
                    Some((qualifier, bare)) => {
                        input_column_index(all_columns, Some(qualifier), bare)
                    }
                    None => input_column_index(all_columns, None, name),
                },
            };
            layout.sources.push(ColumnSource { item: None, input });
        }
        layout
    }

    /// The names of the output columns `select_exprs` give over the input
    /// `all_columns`, a star expanded, and into `sources` the source of each.
    /// With `star`, a `*` shows the columns at its positions, by its names
    fn output_columns(
        select_exprs: &[Expression],
        all_columns: &[String],
        table_alias: Option<&str>,
        star: Option<(&[usize], &[String])>,
        mut sources: Option<&mut LayoutSources>,
    ) -> Vec<String> {
        // A layout reads the sources alone: no name is built for it
        let laid_out = sources.is_some();
        let mut names = Vec::with_capacity(if laid_out { 0 } else { select_exprs.len() });
        let mut source = |item: usize, input: Option<usize>| {
            if let Some(sources) = sources.as_deref_mut() {
                sources.push(ColumnSource {
                    item: Some(item),
                    input,
                });
            }
        };

        for (i, expr) in select_exprs.iter().enumerate() {
            match expr {
                Expression::Star(_) => {
                    // SELECT * - add all column names
                    match star {
                        Some((shown, named)) => {
                            if !laid_out {
                                names.extend(shown.iter().map(|&at| named[at].clone()));
                            }
                            shown.iter().for_each(|&at| source(i, Some(at)));
                        }
                        // A row id slot a row carries is no column a star shows
                        None => {
                            let shown =
                                (0..all_columns.len()).filter(|&at| all_columns[at] != ROWID_SLOT);
                            if !laid_out {
                                names.extend(shown.clone().map(|at| all_columns[at].clone()));
                            }
                            shown.for_each(|idx| source(i, Some(idx)));
                        }
                    }
                    continue;
                }
                Expression::QualifiedStar(qs) => {
                    // SELECT t.*: the columns t names, each under its bare name
                    for_each_qualified_star_column(
                        all_columns,
                        &qs.qualifier,
                        table_alias,
                        |idx, start| {
                            if all_columns[idx] == ROWID_SLOT {
                                return;
                            }
                            if !laid_out {
                                names.push(all_columns[idx][start..].to_string());
                            }
                            source(i, Some(idx));
                        },
                    );
                    continue;
                }
                _ => {}
            }
            // A plain column, aliased or not, is a copy of its input column
            if laid_out {
                let copied = match expr {
                    Expression::Aliased(aliased) => aliased.expression.as_ref(),
                    other => other,
                };
                let input = match copied {
                    Expression::Identifier(id) => {
                        input_column_index(all_columns, None, &id.value_lower)
                    }
                    Expression::QualifiedIdentifier(qid) => input_column_index(
                        all_columns,
                        Some(&qid.qualifier.value_lower),
                        &qid.name.value_lower,
                    ),
                    _ => None,
                };
                source(i, input);
                continue;
            }
            names.push(item_name(expr));
        }

        names
    }

    /// Each ORDER BY item's column among `columns`, the rows `layout` laid
    /// out, None when no column holds it; and the aggregate columns a sort
    /// key may read by identity
    pub(crate) fn order_by_columns(
        &self,
        stmt: &SelectStatement,
        columns: &[String],
        layout: Option<&OutputLayout>,
        set_operation: bool,
    ) -> (Vec<Option<usize>>, KeyMap<ExprKey, usize>) {
        let keys = stmt.order_by.iter().map(|ob| &ob.expression);
        self.key_columns(stmt, keys, columns, layout, set_operation, false)
    }

    /// `order_by_columns` for any of `stmt`'s sort keys; `any_item` lets a
    /// set operation's key read every item, not only an aliased or aggregate one
    fn key_columns<'k>(
        &self,
        stmt: &SelectStatement,
        keys: impl Iterator<Item = &'k Expression>,
        columns: &[String],
        layout: Option<&OutputLayout>,
        set_operation: bool,
        any_item: bool,
    ) -> (Vec<Option<usize>>, KeyMap<ExprKey, usize>) {
        // Each column by the identity of what computed it: the SELECT
        // list in order (unless a star moves the positions), then the
        // aggregates carried only for this sort
        let mut column_slots: KeyMap<ExprKey, usize> = KeyMap::default();
        // Only aggregates stand in for themselves inside a sort key: a
        // literal or a name there is read as written
        let mut aggregate_slots: KeyMap<ExprKey, usize> = KeyMap::default();
        let star = stmt
            .columns
            .iter()
            .any(|c| matches!(c, Expression::Star(_) | Expression::QualifiedStar(_)));
        // A set operation's rows hold its first branch's items alone, so a
        // single star fills the columns the other items leave
        let star_fill = match star && set_operation && any_item && layout.is_none() {
            true => {
                let mut stars = (0..stmt.columns.len()).filter(|&i| is_star_item(&stmt.columns[i]));
                match (stars.next(), stars.next()) {
                    (Some(at), None) => columns
                        .len()
                        .checked_sub(stmt.columns.len() - 1)
                        .map(|fill| (at, fill)),
                    _ => None,
                }
            }
            false => None,
        };
        for (i, col) in stmt.columns.iter().enumerate() {
            // No sort key names a star
            if matches!(col, Expression::Star(_) | Expression::QualifiedStar(_)) {
                continue;
            }
            if set_operation && !any_item && !set_operation_key_item(col, global_registry()) {
                continue;
            }
            // An item's column by the layout; without one, by its index
            // while no star moves the positions
            let Some(position) = (match (layout, star_fill) {
                (Some(layout), _) => layout.item_position(i),
                (None, Some((at, fill))) => Some(if i < at { i } else { i + fill - 1 }),
                (None, None) => (!star).then_some(i),
            }) else {
                continue;
            };
            let key = ExprKey::of(col);
            column_slots.entry(key).or_insert(position);
            let inner = match col {
                Expression::Aliased(aliased) => aliased.expression.as_ref(),
                other => other,
            };
            if !set_operation
                && matches!(inner, Expression::FunctionCall(f) if global_registry().is_aggregate(&f.function))
            {
                aggregate_slots.entry(key).or_insert(position);
            }
        }
        for (i, name) in columns.iter().enumerate() {
            if let Some(key) = ExprKey::from_hidden_column_name(name) {
                column_slots.entry(key).or_insert(i);
                aggregate_slots.entry(key).or_insert(i);
            }
        }

        // An expression an item computes, or one the projection carried in a
        // column named after its identity, never an output name spelled
        // like it
        let find_column_for =
            |expr: &Expression| -> Option<usize> { column_slots.get(&ExprKey::of(expr)).copied() };

        // Each ORDER BY item by its binding: an ordinal by position, a
        // plain name by the column the layout says holds what it reads,
        // a name the input lacks or anything else by a column computing it
        let try_map_to_column = |expr: &Expression| -> Option<usize> {
            let key = bind_order_key(expr, stmt);
            match (&key, layout) {
                (OrderKey::Ordinal(position), _) => Some(*position),
                (OrderKey::Expression, _) => find_column_for(expr),
                (_, Some(layout)) => {
                    (layout.position(expr, &key)).or_else(|| find_column_for(expr))
                }
                // A set operation's rows carry only output names
                (OrderKey::Item(_) | OrderKey::Input(..), None) => {
                    debug_assert!(
                        set_operation,
                        "rows reached ORDER BY {expr} without a layout"
                    );
                    let name = match expr {
                        Expression::QualifiedIdentifier(qid) => &qid.name.value_lower,
                        Expression::Identifier(id) => &id.value_lower,
                        _ => return None,
                    };
                    columns.iter().position(|c| eq_names(c, name))
                }
            }
        };
        let mapped = keys.map(try_map_to_column).collect();
        (mapped, aggregate_slots)
    }

    /// Compare two rows for ORDER BY using pre-computed column indices
    /// This avoids string allocations during sort comparisons
    #[inline]
    pub(crate) fn compare_rows_with_indices(
        a: &Row,
        b: &Row,
        order_specs: &[(Option<usize>, bool, Option<bool>)],
    ) -> Ordering {
        for (col_idx, ascending, nulls_first) in order_specs {
            if let Some(idx) = col_idx {
                let cmp = crate::core::value::compare_order_key(
                    a.get(*idx),
                    b.get(*idx),
                    *ascending,
                    *nulls_first,
                );
                if cmp != Ordering::Equal {
                    return cmp;
                }
            }
        }

        Ordering::Equal
    }

    /// Execute BEGIN statement
    /// Note: Nested BEGIN is a no-op when a transaction is already active
    pub(crate) fn execute_begin(
        &self,
        stmt: &BeginStatement,
        _ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        use super::ActiveTransaction;

        let mut active_tx = self.active_transaction.lock();

        // If there's already an active transaction, treat as no-op
        if active_tx.is_some() {
            return Ok(Box::new(ExecResult::empty()));
        }

        // Start a new transaction, with isolation level if specified
        let transaction = if let Some(ref level) = stmt.isolation_level {
            let isolation = Self::parse_isolation_level(level)?;
            self.engine.begin_transaction_with_level(isolation)?
        } else {
            self.begin_transaction()?
        };
        // Each statement's unique keys are judged when it ends
        self.engine.track_keys(transaction.id());

        *active_tx = Some(ActiveTransaction {
            transaction,
            tables: KeyMap::default(),
        });

        Ok(Box::new(ExecResult::empty()))
    }

    /// Execute COMMIT statement
    pub(crate) fn execute_commit_stmt(
        &self,
        _stmt: &CommitStatement,
        _ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        let mut active_tx = self.active_transaction.lock();

        if let Some(mut tx_state) = active_tx.take() {
            // Commit the transaction - it will commit all tables via commit_all_tables()
            tx_state.transaction.commit()?;
            Ok(Box::new(ExecResult::empty()))
        } else {
            // No active transaction - this is a no-op (auto-commit mode)
            Ok(Box::new(ExecResult::empty()))
        }
    }

    /// Execute ROLLBACK statement
    pub(crate) fn execute_rollback_stmt(
        &self,
        stmt: &RollbackStatement,
        _ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        let mut active_tx = self.active_transaction.lock();

        // Check if this is a ROLLBACK TO SAVEPOINT
        if let Some(ref savepoint_name) = stmt.savepoint_name {
            if let Some(ref mut tx_state) = *active_tx {
                tx_state
                    .transaction
                    .rollback_to_savepoint(&savepoint_name.value)?;

                Ok(Box::new(ExecResult::empty()))
            } else {
                Err(Error::internal(
                    "ROLLBACK TO SAVEPOINT can only be used within a transaction",
                ))
            }
        } else {
            drop(active_tx);
            self.rollback_active()?;
            Ok(Box::new(ExecResult::empty()))
        }
    }

    /// Rolls back and ends the open transaction, its tables first; a no-op
    /// when none is open
    pub(crate) fn rollback_active(&self) -> Result<()> {
        let taken = self.active_transaction.lock().take();
        if let Some(mut tx_state) = taken {
            for (_name, mut table) in tx_state.tables.drain() {
                table.rollback();
            }
            tx_state.transaction.rollback()?;
        }
        Ok(())
    }

    /// The names `execute_set` takes, as its match arms spell them
    const SET_NAMES: &[&str] = &["ISOLATION_LEVEL", "TRANSACTION_ISOLATION"];

    /// The names `execute_pragma` takes, as its match arms spell them
    const PRAGMA_NAMES: &[&str] = &[
        "SNAPSHOT",
        "CHECKPOINT",
        "RESTORE",
        "DEDUP_SEGMENTS",
        "SNAPSHOT_INTERVAL",
        "CHECKPOINT_INTERVAL",
        "COMPACT_THRESHOLD",
        "TARGET_VOLUME_ROWS",
        "HOT_MAX_ROWS",
        "HOT_MAX_BYTES",
        "MEMORY_STATS",
        "SYNC_MODE",
        "WAL_FLUSH_TRIGGER",
        "KEEP_SNAPSHOTS",
        "HEAP_PROFILE",
        "QUERY_TIMEOUT",
        "GROUP_CACHE_MB",
        "INDEX_CACHE_MB",
        "INDEX_BUILD_MB",
        "INDEX_BACKFILL",
        "INDEX_READ_STATS",
        "INDEX_STATS",
        "GROUP_CACHE_STATS",
        "VOLUME_STATS",
        "VERIFY",
        "VACUUM",
    ];

    /// The error for a `kind` statement naming `name`, which is none of `names`
    fn unknown_setting(kind: &str, name: &str, names: &[&str]) -> Error {
        let known: Vec<String> = names.iter().map(|name| name.to_lowercase()).collect();
        Error::InvalidArgument(format!(
            "unknown {kind}: {name}. Known: {}",
            known.join(", ")
        ))
    }

    /// Execute SET statement
    pub(crate) fn execute_set(
        &self,
        stmt: &SetStatement,
        _ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        let name = stmt.name.value.to_uppercase();

        match name.as_str() {
            "ISOLATION_LEVEL" | "TRANSACTION_ISOLATION" => {
                // Extract the value as a string
                let level_str = match &stmt.value {
                    Expression::StringLiteral(lit) => lit.value.to_uppercase(),
                    Expression::Identifier(id) => id.value.to_uppercase(),
                    _ => {
                        return Err(Error::internal(
                            "SET isolation_level requires a string value (e.g., 'READ COMMITTED', 'SNAPSHOT')",
                        ));
                    }
                };

                let isolation = Self::parse_isolation_level(&level_str)?;

                // If there's an active transaction, set on the transaction
                let mut active_tx = self.active_transaction.lock();
                if let Some(ref mut tx_state) = *active_tx {
                    tx_state.transaction.set_isolation_level(isolation)?;
                } else {
                    self.store_isolation_level(isolation);
                }

                Ok(Box::new(ExecResult::empty()))
            }
            _ => Err(Self::unknown_setting(
                "SET",
                &stmt.name.value,
                Self::SET_NAMES,
            )),
        }
    }

    /// Parse an isolation level string into an IsolationLevel enum
    fn parse_isolation_level(level: &str) -> Result<crate::core::IsolationLevel> {
        use crate::core::IsolationLevel;
        match level {
            "READ COMMITTED" => Ok(IsolationLevel::ReadCommitted),
            "SNAPSHOT" | "SERIALIZABLE" | "REPEATABLE READ" => {
                Ok(IsolationLevel::SnapshotIsolation)
            }
            "READ UNCOMMITTED" => {
                // Treat as READ COMMITTED (closest supported level)
                Ok(IsolationLevel::ReadCommitted)
            }
            _ => Err(Error::internal(format!(
                "unsupported isolation level: '{}'. Supported: READ COMMITTED, SNAPSHOT, REPEATABLE READ, SERIALIZABLE",
                level
            ))),
        }
    }

    /// Execute PRAGMA statement
    pub(crate) fn execute_pragma(
        &self,
        stmt: &PragmaStatement,
        ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        let pragma_name = stmt.name.value.to_uppercase();

        match pragma_name.as_str() {
            "SNAPSHOT" => {
                // PRAGMA SNAPSHOT: Create a full backup snapshot of all tables.
                // Writes .bin files to snapshots/ directory. keep_snapshots limits retention.
                if stmt.value.is_some() {
                    return Err(Error::internal("PRAGMA SNAPSHOT does not accept values"));
                }

                {
                    let active_tx = self.active_transaction.lock();
                    if active_tx.is_some() {
                        return Err(Error::internal(
                            "PRAGMA SNAPSHOT cannot run inside a transaction. \
                             Commit or rollback first.",
                        ));
                    }
                }

                self.engine.create_snapshot()?;

                let columns = vec!["result".to_string()];
                let mut rows = RowVec::with_capacity(1);
                rows.push((
                    0,
                    Row::from_values(vec![Value::text("Snapshot created successfully")]),
                ));
                Ok(Box::new(ExecutorResult::new(columns, rows)))
            }
            "CHECKPOINT" => {
                // PRAGMA CHECKPOINT: Run the checkpoint cycle (seal hot to volumes,
                // persist manifests, compact, WAL truncate).
                if stmt.value.is_some() {
                    return Err(Error::internal("PRAGMA CHECKPOINT does not accept values"));
                }

                {
                    let active_tx = self.active_transaction.lock();
                    if active_tx.is_some() {
                        return Err(Error::internal(
                            "PRAGMA CHECKPOINT cannot run inside a transaction. \
                             Commit or rollback first.",
                        ));
                    }
                }

                self.engine.force_checkpoint_cycle()?;

                let columns = vec!["result".to_string()];
                let mut rows = RowVec::with_capacity(1);
                rows.push((
                    0,
                    Row::from_values(vec![Value::text("Checkpoint completed successfully")]),
                ));
                Ok(Box::new(ExecutorResult::new(columns, rows)))
            }
            "RESTORE" => {
                // PRAGMA RESTORE: Restore database from latest backup snapshot.
                // PRAGMA RESTORE = 'YYYYMMDD-HHMMSS.fff': Restore from specific snapshot.
                {
                    let active_tx = self.active_transaction.lock();
                    if active_tx.is_some() {
                        return Err(Error::internal(
                            "PRAGMA RESTORE cannot run inside a transaction. \
                             Commit or rollback first.",
                        ));
                    }
                }

                let timestamp = if let Some(ref value) = stmt.value {
                    Some(self.extract_pragma_string_value(value)?)
                } else {
                    None
                };

                let result_msg = self.engine.restore_snapshot(timestamp.as_deref())?;

                // Clear all query caches since all data has changed
                self.semantic_cache.clear();
                self.query_cache.clear();
                crate::executor::context::clear_block_answer_cache();

                let columns = vec!["result".to_string()];
                let mut rows = RowVec::with_capacity(1);
                rows.push((0, Row::from_values(vec![Value::text(&result_msg)])));
                Ok(Box::new(ExecutorResult::new(columns, rows)))
            }
            "DEDUP_SEGMENTS" => {
                let columns = vec!["message".to_string()];
                let mut rows = RowVec::with_capacity(1);
                rows.push((
                    0,
                    Row::from_values(vec![Value::text(
                        "Dedup segments is no longer needed (handled automatically)",
                    )]),
                ));
                Ok(Box::new(ExecutorResult::new(columns, rows)))
            }
            "SNAPSHOT_INTERVAL" | "CHECKPOINT_INTERVAL" => {
                let config = self.engine.config();
                let columns: Vec<String> = vec![pragma_name.to_lowercase().into()];

                if let Some(ref value) = stmt.value {
                    // Set mode: PRAGMA checkpoint_interval = 60
                    let new_value = self.extract_pragma_int_value(value)?;
                    if new_value < 0 {
                        return Err(Error::internal("checkpoint_interval must be non-negative"));
                    }
                    let mut new_config = config.clone();
                    new_config.persistence.checkpoint_interval = new_value as u32;
                    self.engine.update_engine_config(new_config)?;
                    let mut rows = RowVec::with_capacity(1);
                    rows.push((0, Row::from_values(vec![Value::Integer(new_value)])));
                    Ok(Box::new(ExecutorResult::new(columns, rows)))
                } else {
                    // Read mode: PRAGMA checkpoint_interval
                    let mut rows = RowVec::with_capacity(1);
                    rows.push((
                        0,
                        Row::from_values(vec![Value::Integer(
                            config.persistence.checkpoint_interval as i64,
                        )]),
                    ));
                    Ok(Box::new(ExecutorResult::new(columns, rows)))
                }
            }
            "COMPACT_THRESHOLD" => {
                let config = self.engine.config();
                let columns: Vec<String> = vec![pragma_name.to_lowercase().into()];

                if let Some(ref value) = stmt.value {
                    let new_value = self.extract_pragma_int_value(value)?;
                    if new_value < 0 {
                        return Err(Error::internal("compact_threshold must be non-negative"));
                    }
                    let mut new_config = config.clone();
                    new_config.persistence.compact_threshold = new_value as u32;
                    self.engine.update_engine_config(new_config)?;
                    let mut rows = RowVec::with_capacity(1);
                    rows.push((0, Row::from_values(vec![Value::Integer(new_value)])));
                    Ok(Box::new(ExecutorResult::new(columns, rows)))
                } else {
                    let mut rows = RowVec::with_capacity(1);
                    rows.push((
                        0,
                        Row::from_values(vec![Value::Integer(
                            config.persistence.compact_threshold as i64,
                        )]),
                    ));
                    Ok(Box::new(ExecutorResult::new(columns, rows)))
                }
            }
            "TARGET_VOLUME_ROWS" => {
                let config = self.engine.config();
                let columns: Vec<String> = vec![pragma_name.to_lowercase().into()];

                if let Some(ref value) = stmt.value {
                    let new_value = self.extract_pragma_int_value(value)?;
                    if new_value < 65536 {
                        return Err(Error::internal("target_volume_rows must be at least 65536"));
                    }
                    let mut new_config = config.clone();
                    new_config.persistence.target_volume_rows = new_value as usize;
                    self.engine.update_engine_config(new_config)?;
                    let mut rows = RowVec::with_capacity(1);
                    rows.push((0, Row::from_values(vec![Value::Integer(new_value)])));
                    Ok(Box::new(ExecutorResult::new(columns, rows)))
                } else {
                    let mut rows = RowVec::with_capacity(1);
                    rows.push((
                        0,
                        Row::from_values(vec![Value::Integer(
                            config.persistence.target_volume_rows as i64,
                        )]),
                    ));
                    Ok(Box::new(ExecutorResult::new(columns, rows)))
                }
            }
            "HOT_MAX_ROWS" | "HOT_MAX_BYTES" => {
                let config = self.engine.config();
                let columns: Vec<String> = vec![pragma_name.to_lowercase().into()];
                let is_rows = pragma_name == "HOT_MAX_ROWS";

                if let Some(ref value) = stmt.value {
                    let new_value = self.extract_pragma_int_value(value)?;
                    if new_value < 0 {
                        return Err(Error::internal(format!(
                            "{} must be non-negative",
                            pragma_name.to_lowercase()
                        )));
                    }
                    let mut new_config = config.clone();
                    if is_rows {
                        new_config.persistence.hot_max_rows = new_value as usize;
                    } else {
                        new_config.persistence.hot_max_bytes = new_value as usize;
                    }
                    self.engine.update_engine_config(new_config)?;
                    let mut rows = RowVec::with_capacity(1);
                    rows.push((0, Row::from_values(vec![Value::Integer(new_value)])));
                    Ok(Box::new(ExecutorResult::new(columns, rows)))
                } else {
                    let current = if is_rows {
                        config.persistence.hot_max_rows
                    } else {
                        config.persistence.hot_max_bytes
                    };
                    let mut rows = RowVec::with_capacity(1);
                    rows.push((0, Row::from_values(vec![Value::Integer(current as i64)])));
                    Ok(Box::new(ExecutorResult::new(columns, rows)))
                }
            }
            "MEMORY_STATS" => {
                if stmt.value.is_some() {
                    return Err(Error::internal(
                        "PRAGMA MEMORY_STATS does not accept values",
                    ));
                }

                let columns = vec![
                    "table_name".to_string(),
                    "hot_rows".to_string(),
                    "hot_bytes".to_string(),
                    "arena_slots".to_string(),
                    "arena_capacity_bytes".to_string(),
                    "chain_entries".to_string(),
                    "volume_bytes".to_string(),
                    "admission_waits".to_string(),
                ];

                let stats = self.engine.memory_stats();
                let mut rows = RowVec::with_capacity(stats.len());
                for (i, stat) in stats.into_iter().enumerate() {
                    rows.push((
                        i as i64,
                        Row::from_values(vec![
                            Value::text(&stat.table_name),
                            Value::Integer(stat.hot_rows as i64),
                            Value::Integer(stat.hot_bytes as i64),
                            Value::Integer(stat.arena_slots as i64),
                            Value::Integer(stat.arena_capacity_bytes as i64),
                            Value::Integer(stat.chain_entries as i64),
                            Value::Integer(stat.volume_bytes as i64),
                            Value::Integer(stat.admission_waits as i64),
                        ]),
                    ));
                }
                Ok(Box::new(ExecutorResult::new(columns, rows)))
            }
            "SYNC_MODE" => {
                let config = self.engine.config();
                let columns: Vec<String> = vec![pragma_name.to_lowercase().into()];

                if stmt.value.is_some() {
                    return Err(Error::NotSupported(
                        "sync_mode cannot be changed at runtime. Set it in the connection string: file:///path?sync_mode=none|normal|full".to_string(),
                    ));
                }
                let mut rows = RowVec::with_capacity(1);
                rows.push((
                    0,
                    Row::from_values(vec![Value::Integer(config.persistence.sync_mode as i64)]),
                ));
                Ok(Box::new(ExecutorResult::new(columns, rows)))
            }
            "WAL_FLUSH_TRIGGER" => {
                let config = self.engine.config();
                let columns: Vec<String> = vec![pragma_name.to_lowercase().into()];

                if stmt.value.is_some() {
                    return Err(Error::NotSupported(
                        "wal_flush_trigger cannot be changed at runtime. Set it in the connection string: file:///path?wal_flush_trigger=N".to_string(),
                    ));
                }
                let mut rows = RowVec::with_capacity(1);
                rows.push((
                    0,
                    Row::from_values(vec![Value::Integer(
                        config.persistence.wal_flush_trigger as i64,
                    )]),
                ));
                Ok(Box::new(ExecutorResult::new(columns, rows)))
            }
            "KEEP_SNAPSHOTS" => {
                let config = self.engine.config();
                let columns: Vec<String> = vec![pragma_name.to_lowercase().into()];

                if let Some(ref value) = stmt.value {
                    let new_value = self.extract_pragma_int_value(value)?;
                    if new_value < 0 {
                        return Err(Error::internal("keep_snapshots must be non-negative"));
                    }
                    let mut new_config = config.clone();
                    new_config.persistence.keep_snapshots = new_value as u32;
                    self.engine.update_engine_config(new_config)?;
                    let mut rows = RowVec::with_capacity(1);
                    rows.push((0, Row::from_values(vec![Value::Integer(new_value)])));
                    Ok(Box::new(ExecutorResult::new(columns, rows)))
                } else {
                    let mut rows = RowVec::with_capacity(1);
                    rows.push((
                        0,
                        Row::from_values(vec![Value::Integer(
                            config.persistence.keep_snapshots as i64,
                        )]),
                    ));
                    Ok(Box::new(ExecutorResult::new(columns, rows)))
                }
            }
            "HEAP_PROFILE" => {
                // Writes the heap profile, in gzipped pprof format, to the
                // file named; a build with the heap-profile feature only
                let Some(ref value) = stmt.value else {
                    return Err(Error::internal("PRAGMA HEAP_PROFILE needs a file path"));
                };
                let path = self.extract_pragma_string_value(value)?;
                let bytes = crate::heap_profile::write_heap_profile(&path)?;
                let mut rows = RowVec::with_capacity(1);
                rows.push((0, Row::from_values(vec![Value::Integer(bytes as i64)])));
                Ok(Box::new(ExecutorResult::new(
                    vec!["heap_profile_bytes".to_string()],
                    rows,
                )))
            }
            "QUERY_TIMEOUT" => {
                // This session's timeout in milliseconds for a statement whose
                // call sets none; zero runs them to their end
                if let Some(ref value) = stmt.value {
                    let negative = matches!(
                        value,
                        crate::parser::Expression::FloatLiteral(lit) if lit.value < 0.0
                    );
                    let timeout_ms = self.extract_pragma_int_value(value)?;
                    if negative || timeout_ms < 0 {
                        return Err(Error::invalid_argument(
                            "query_timeout must not be negative",
                        ));
                    }
                    self.set_query_timeout_ms(timeout_ms as u64);
                }
                let mut rows = RowVec::with_capacity(1);
                rows.push((
                    0,
                    Row::from_values(vec![Value::Integer(self.query_timeout_ms() as i64)]),
                ));
                Ok(Box::new(ExecutorResult::new(
                    vec!["query_timeout".to_string()],
                    rows,
                )))
            }
            "GROUP_CACHE_MB" => {
                // Budget of the decoded row-group column cache, in megabytes;
                // zero disables it
                use crate::storage::volume::group_cache::DECODED_GROUPS;
                let columns: Vec<String> = vec![pragma_name.to_lowercase().into()];
                if let Some(ref value) = stmt.value {
                    let mb = self.extract_pragma_int_value(value)?;
                    if mb < 0 {
                        return Err(Error::internal("group_cache_mb must not be negative"));
                    }
                    DECODED_GROUPS.set_budget_bytes((mb as usize).saturating_mul(1024 * 1024));
                }
                let mut rows = RowVec::with_capacity(1);
                rows.push((
                    0,
                    Row::from_values(vec![Value::Integer(
                        (DECODED_GROUPS.budget_bytes() / (1024 * 1024)) as i64,
                    )]),
                ));
                Ok(Box::new(ExecutorResult::new(columns, rows)))
            }
            "INDEX_CACHE_MB" | "INDEX_BUILD_MB" => {
                // Budgets of the secondary index side files, in megabytes:
                // the pages readers hold and cache, and the workspaces of
                // the builds in flight; a request over a budget is refused
                use crate::storage::volume::secondary::{INDEX_BUILDS, INDEX_PAGES};
                let columns: Vec<String> = vec![pragma_name.to_lowercase().into()];
                let pages = pragma_name == "INDEX_CACHE_MB";
                if let Some(ref value) = stmt.value {
                    let mb = self.extract_pragma_int_value(value)?;
                    if mb < 0 {
                        return Err(Error::internal(format!(
                            "{} must not be negative",
                            pragma_name.to_lowercase()
                        )));
                    }
                    let bytes = (mb as u64).saturating_mul(1024 * 1024);
                    if pages {
                        INDEX_PAGES.set_budget_bytes(bytes);
                    } else {
                        INDEX_BUILDS.set_budget_bytes(bytes);
                    }
                }
                let budget = if pages {
                    INDEX_PAGES.stats().budget_bytes
                } else {
                    INDEX_BUILDS.stats().budget_bytes
                };
                let mut rows = RowVec::with_capacity(1);
                rows.push((
                    0,
                    Row::from_values(vec![Value::Integer((budget / (1024 * 1024)) as i64)]),
                ));
                Ok(Box::new(ExecutorResult::new(columns, rows)))
            }
            "INDEX_BACKFILL" => {
                // PRAGMA INDEX_BACKFILL [= n]: builds side files for up to n
                // volumes the query path cannot serve, all of them by default
                let limit = match stmt.value {
                    Some(ref value) => {
                        let n = self.extract_pragma_int_value(value)?;
                        if n < 0 {
                            return Err(Error::internal("index_backfill must not be negative"));
                        }
                        n as usize
                    }
                    None => usize::MAX,
                };
                let report = self.engine.backfill_side_files(limit)?;
                let columns: Vec<String> = [
                    "examined",
                    "built",
                    "refused",
                    "discarded",
                    "failed",
                    "left",
                ]
                .iter()
                .map(|c| c.to_string())
                .collect();
                let mut rows = RowVec::with_capacity(1);
                rows.push((
                    0,
                    Row::from_values(vec![
                        Value::Integer(report.examined as i64),
                        Value::Integer(report.built as i64),
                        Value::Integer(report.refused as i64),
                        Value::Integer(report.discarded as i64),
                        Value::Integer(report.failed as i64),
                        Value::Integer(report.left as i64),
                    ]),
                ));
                Ok(Box::new(ExecutorResult::new(columns, rows)))
            }
            "INDEX_READ_STATS" => {
                // One row: what the reads through side files did since the
                // process started
                if stmt.value.is_some() {
                    return Err(Error::internal(
                        "PRAGMA INDEX_READ_STATS does not accept values",
                    ));
                }
                let snapshot = crate::storage::volume::secondary::READS.snapshot();
                let columns: Vec<String> =
                    snapshot.iter().map(|(name, _)| name.to_string()).collect();
                let mut rows = RowVec::with_capacity(1);
                rows.push((
                    0,
                    Row::from_values(
                        snapshot
                            .iter()
                            .map(|(_, value)| Value::Integer(*value as i64))
                            .collect(),
                    ),
                ));
                Ok(Box::new(ExecutorResult::new(columns, rows)))
            }
            "INDEX_STATS" => {
                // One row per ledger of the secondary index side files
                use crate::storage::volume::secondary::{
                    BUILDS_FAILED, INDEX_BUILDS, INDEX_DIRECTORIES, INDEX_PAGES, SIDES_DISCARDED,
                };
                if stmt.value.is_some() {
                    return Err(Error::internal("PRAGMA INDEX_STATS does not accept values"));
                }
                let columns = vec![
                    "ledger".to_string(),
                    "budget_bytes".to_string(),
                    "charged_bytes".to_string(),
                    "peak_bytes".to_string(),
                    "refused".to_string(),
                    "cached_pages".to_string(),
                    "loads".to_string(),
                    "hits".to_string(),
                    "evictions".to_string(),
                    "over_budget".to_string(),
                    "builds_failed".to_string(),
                    "sides_discarded".to_string(),
                ];
                let pages = INDEX_PAGES.stats();
                let builds = INDEX_BUILDS.stats();
                let directories = INDEX_DIRECTORIES.stats();
                let ledger = |name: &str,
                              budget: u64,
                              charged: usize,
                              peak: usize,
                              refused: u64,
                              rest: [i64; 7]| {
                    let mut values = vec![
                        Value::text(name),
                        Value::Integer(budget as i64),
                        Value::Integer(charged as i64),
                        Value::Integer(peak as i64),
                        Value::Integer(refused as i64),
                    ];
                    values.extend(rest.into_iter().map(Value::Integer));
                    Row::from_values(values)
                };
                let mut rows = RowVec::with_capacity(3);
                rows.push((
                    0,
                    ledger(
                        "index_cache",
                        pages.budget_bytes,
                        pages.charged_bytes,
                        pages.peak_bytes,
                        pages.refused,
                        [
                            pages.cached_pages as i64,
                            pages.loads as i64,
                            pages.hits as i64,
                            pages.evictions as i64,
                            pages.over_budget as i64,
                            0,
                            0,
                        ],
                    ),
                ));
                rows.push((
                    1,
                    ledger(
                        "index_builds",
                        builds.budget_bytes,
                        builds.charged_bytes,
                        builds.peak_bytes,
                        builds.refused,
                        [
                            0,
                            0,
                            0,
                            0,
                            0,
                            BUILDS_FAILED.load(std::sync::atomic::Ordering::Relaxed) as i64,
                            SIDES_DISCARDED.load(std::sync::atomic::Ordering::Relaxed) as i64,
                        ],
                    ),
                ));
                rows.push((
                    2,
                    ledger(
                        "index_directories",
                        directories.budget_bytes,
                        directories.charged_bytes,
                        directories.peak_bytes,
                        directories.refused,
                        [0; 7],
                    ),
                ));
                Ok(Box::new(ExecutorResult::new(columns, rows)))
            }
            "GROUP_CACHE_STATS" => {
                if stmt.value.is_some() {
                    return Err(Error::internal(
                        "PRAGMA GROUP_CACHE_STATS does not accept values",
                    ));
                }
                let stats = crate::storage::volume::group_cache::DECODED_GROUPS.stats();
                let columns = vec![
                    "budget_bytes".to_string(),
                    "bytes".to_string(),
                    "entries".to_string(),
                    "hits".to_string(),
                    "misses".to_string(),
                ];
                let mut rows = RowVec::with_capacity(1);
                rows.push((
                    0,
                    Row::from_values(vec![
                        Value::Integer(stats.budget_bytes as i64),
                        Value::Integer(stats.bytes as i64),
                        Value::Integer(stats.entries as i64),
                        Value::Integer(stats.hits as i64),
                        Value::Integer(stats.misses as i64),
                    ]),
                ));
                Ok(Box::new(ExecutorResult::new(columns, rows)))
            }
            "VOLUME_STATS" => {
                if stmt.value.is_some() {
                    return Err(Error::internal(
                        "PRAGMA VOLUME_STATS does not accept values",
                    ));
                }

                let columns = vec![
                    "table_name".to_string(),
                    "segment_id".to_string(),
                    "tier".to_string(),
                    "row_count".to_string(),
                    "memory_bytes".to_string(),
                    "idle_cycles".to_string(),
                    "tombstones".to_string(),
                ];

                let stats = self.engine.volume_stats();
                let mut rows = RowVec::with_capacity(stats.len());
                for (i, (table, seg_id, tier, row_count, mem, idle, ts)) in
                    stats.into_iter().enumerate()
                {
                    rows.push((
                        i as i64,
                        Row::from_values(vec![
                            Value::text(&table),
                            Value::Integer(seg_id as i64),
                            Value::text(tier),
                            Value::Integer(row_count as i64),
                            Value::Integer(mem as i64),
                            Value::Integer(idle as i64),
                            Value::Integer(ts as i64),
                        ]),
                    ));
                }
                Ok(Box::new(ExecutorResult::new(columns, rows)))
            }
            "VERIFY" => {
                if stmt.value.is_some() {
                    return Err(Error::internal("PRAGMA VERIFY does not accept values"));
                }
                use crate::storage::volume::io::VolumeCheck;
                let columns = vec![
                    "table_name".to_string(),
                    "segment_id".to_string(),
                    "status".to_string(),
                    "blocks".to_string(),
                    "detail".to_string(),
                ];
                let checks = self.engine.verify_volumes();
                let mut rows = RowVec::with_capacity(checks.len());
                for (i, (table, seg_id, check)) in checks.into_iter().enumerate() {
                    let (status, blocks, detail) = match check {
                        VolumeCheck::Verified { blocks } => ("ok", blocks as i64, None),
                        VolumeCheck::Damaged(why) => ("damaged", 0, Some(why)),
                        VolumeCheck::Unreadable(why) => ("unreadable", 0, Some(why)),
                        VolumeCheck::Failed(why) => ("failed", 0, Some(why)),
                    };
                    rows.push((
                        i as i64,
                        Row::from_values(vec![
                            Value::text(&table),
                            Value::Integer(seg_id as i64),
                            Value::text(status),
                            Value::Integer(blocks),
                            detail.map_or(Value::Null(DataType::Text), Value::text),
                        ]),
                    ));
                }
                Ok(Box::new(ExecutorResult::new(columns, rows)))
            }
            "VACUUM" => {
                if stmt.value.is_some() {
                    return Err(Error::internal("PRAGMA VACUUM does not accept values"));
                }
                // Delegate to the unified VACUUM implementation (no table filter)
                let vacuum_stmt = crate::parser::ast::VacuumStatement {
                    token: stmt.token.clone(),
                    table_name: None,
                };
                self.execute_vacuum(&vacuum_stmt, ctx)
            }
            _ => Err(Self::unknown_setting(
                "PRAGMA",
                &stmt.name.value,
                Self::PRAGMA_NAMES,
            )),
        }
    }

    /// Execute VACUUM statement — manual cleanup of deleted rows and index compaction
    ///
    /// VACUUM aggressively reclaims storage by removing deleted rows, pruning old
    /// version chains, and cleaning up stale transaction metadata. Unlike background
    /// cleanup (which uses a 5-minute retention), VACUUM uses zero retention so all
    /// historical versions not needed by active transactions are removed.
    ///
    /// Safety: `cleanup_deleted_rows` and `cleanup_old_previous_versions_with_retention`
    /// check active transaction visibility before removing any version, so concurrent
    /// readers are never disrupted. However, AS OF TIMESTAMP queries that reference
    /// timestamps before the VACUUM will no longer work — this is intentional.
    pub(crate) fn execute_vacuum(
        &self,
        stmt: &VacuumStatement,
        _ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        // VACUUM must not run inside an explicit transaction
        let active_tx = self.active_transaction.lock();
        if active_tx.is_some() {
            return Err(Error::internal(
                "VACUUM cannot be executed within an active transaction",
            ));
        }
        drop(active_tx);

        let retention = std::time::Duration::ZERO;
        let table_name = stmt.table_name.as_ref().map(|id| id.value_lower.as_str());

        let cleaned = self.engine.vacuum(table_name, retention)?;

        let columns = vec![
            "deleted_rows_cleaned".to_string(),
            "old_versions_cleaned".to_string(),
            "transactions_cleaned".to_string(),
        ];
        let mut rows = RowVec::with_capacity(1);
        rows.push((
            0,
            Row::from_values(vec![
                Value::Integer(cleaned.0 as i64),
                Value::Integer(cleaned.1 as i64),
                Value::Integer(cleaned.2 as i64),
            ]),
        ));
        Ok(Box::new(ExecutorResult::new(columns, rows)))
    }

    /// Extract integer value from PRAGMA value expression
    fn extract_pragma_int_value(&self, value: &crate::parser::Expression) -> Result<i64> {
        match value {
            crate::parser::Expression::IntegerLiteral(lit) => Ok(lit.value),
            crate::parser::Expression::FloatLiteral(lit) => Ok(lit.value as i64),
            _ => Err(Error::internal("PRAGMA value must be an integer")),
        }
    }

    fn extract_pragma_string_value(&self, value: &crate::parser::Expression) -> Result<String> {
        match value {
            crate::parser::Expression::StringLiteral(lit) => Ok(lit.value.to_string()),
            _ => Err(Error::internal(
                "PRAGMA value must be a quoted string, e.g. 'YYYYMMDD-HHMMSS.fff'",
            )),
        }
    }

    /// Execute SAVEPOINT statement
    pub(crate) fn execute_savepoint(
        &self,
        stmt: &SavepointStatement,
        _ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        let mut active_tx = self.active_transaction.lock();

        if let Some(ref mut tx_state) = *active_tx {
            // Create savepoint in the transaction
            tx_state
                .transaction
                .create_savepoint(&stmt.savepoint_name.value)?;
            Ok(Box::new(ExecResult::empty()))
        } else {
            // No active transaction - return error
            Err(Error::internal(
                "SAVEPOINT can only be used within a transaction (after BEGIN)",
            ))
        }
    }

    /// Execute RELEASE SAVEPOINT statement
    pub(crate) fn execute_release_savepoint(
        &self,
        stmt: &ReleaseSavepointStatement,
        _ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        let mut active_tx = self.active_transaction.lock();

        if let Some(ref mut tx_state) = *active_tx {
            tx_state
                .transaction
                .release_savepoint(&stmt.savepoint_name.value)?;
            Ok(Box::new(ExecResult::empty()))
        } else {
            Err(Error::internal(
                "RELEASE SAVEPOINT can only be used within a transaction (after BEGIN)",
            ))
        }
    }

    /// Execute an expression statement (SELECT 1+1)
    pub(crate) fn execute_expression_stmt(
        &self,
        stmt: &ExpressionStatement,
        ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        let value = super::expression::evaluate_once(&stmt.expression, Some(ctx))?;
        let columns = vec!["result".to_string()];
        let mut rows = RowVec::with_capacity(1);
        rows.push((0, Row::from_values(vec![value])));

        Ok(Box::new(ExecutorResult::new(columns, rows)))
    }

    /// Every row of table `name` read AS OF, every column in the table's
    /// order, read through the statement's transaction at the point `as_of`
    /// names under the statement's cut
    pub(crate) fn as_of_rows(
        &self,
        name: &str,
        as_of: &AsOfClause,
        ctx: &ExecutionContext,
    ) -> Result<(Vec<String>, RowVec)> {
        let point = self.as_of_point(as_of, ctx)?;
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
        Ok((columns, rows))
    }

    /// The error for AS OF on `name`, a view or a CTE: AS OF reads a table
    pub(crate) fn as_of_not_a_table(name: &str) -> Error {
        Error::invalid_argument(format!(
            "AS OF reads a table, and '{name}' is a view or a CTE"
        ))
    }

    /// The point an AS OF value names, resolved against the statement's cut
    fn as_of_point(
        &self,
        as_of: &AsOfClause,
        ctx: &ExecutionContext,
    ) -> Result<crate::storage::mvcc::commit_log::ReadPoint> {
        let value = super::expression::evaluate_once(&as_of.value, Some(ctx))?;
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::as_of_resolving();
        let registry = self.engine.registry();
        // A statement entered without one, through a caller's own plan, takes its own
        let cut = ctx
            .historical_cut()
            .unwrap_or_else(|| registry.historical_cut());
        match as_of.as_of_type.to_uppercase().as_str() {
            "TRANSACTION" => match value {
                Value::Integer(txn_id) => registry.point_of_transaction(txn_id, cut),
                _ => Err(Error::invalid_argument(
                    "AS OF TRANSACTION requires integer value",
                )),
            },
            "TIMESTAMP" => {
                // Commit times are nanoseconds: a time past their range reads as its end
                let nanos = |ts: chrono::DateTime<chrono::Utc>| match ts.timestamp_nanos_opt() {
                    Some(nanos) => Ok(nanos),
                    None if !crate::core::value::timestamp_computable(&ts) => Err(Error::Type(
                        format!("AS OF TIMESTAMP {ts} is outside years 0000 to 9999"),
                    )),
                    None if ts.timestamp() < 0 => Ok(i64::MIN),
                    None => Ok(i64::MAX),
                };
                let nanos = match value {
                    Value::Timestamp(ts) => nanos(crate::core::value::without_leap_second(ts))?,
                    Value::Text(s) => nanos(crate::core::parse_timestamp(&s)?)?,
                    // Nanoseconds since the epoch
                    Value::Integer(i) => i,
                    _ => {
                        return Err(Error::invalid_argument(
                            "AS OF TIMESTAMP requires timestamp or string value",
                        ))
                    }
                };
                registry.point_at_time(nanos, cut)
            }
            _ => Err(Error::invalid_argument(format!(
                "Unsupported AS OF type: {}",
                as_of.as_of_type
            ))),
        }
    }

    /// Build a map of column aliases to their underlying expressions from SELECT columns
    /// Build alias map, optionally excluding aliases that shadow real table columns.
    ///
    /// In SQL, WHERE is evaluated before SELECT, so WHERE references table columns,
    /// not SELECT aliases. When an alias name matches a real column name, the column
    /// must take priority in WHERE context. Pass `base_columns` to exclude such aliases.
    pub(super) fn build_alias_map_excluding<'a>(
        columns: &'a [Expression],
        base_columns: Option<&[String]>,
    ) -> KeyMap<String, &'a Expression> {
        // Count aliases first to pre-size HashMap and avoid rehashing
        let alias_count = columns
            .iter()
            .filter(|e| matches!(e, Expression::Aliased(_)))
            .count();

        if alias_count == 0 {
            return KeyMap::default();
        }

        let mut alias_map = KeyMap::with_capacity_and_hasher(alias_count, Default::default());
        for col_expr in columns {
            if let Expression::Aliased(aliased) = col_expr {
                let alias_name = aliased.alias.value_lower.to_string();

                // Skip aliases that shadow real table column names.
                // In standard SQL, WHERE references FROM columns, not SELECT aliases.
                // When alias "time" shadows column "time", WHERE time >= '...' must
                // reference the column, not the aliased expression.
                if let Some(base_cols) = base_columns {
                    // Check both fully qualified ("t.time") and unqualified ("time") names.
                    // Join columns are qualified (e.g., "t1.time"), but aliases are
                    // unqualified (e.g., "time"), so we must also compare against
                    // the part after the dot.
                    if base_cols
                        .iter()
                        .any(|c| eq_names(c, &alias_name) || eq_names(bare_name(c), &alias_name))
                    {
                        continue;
                    }
                }

                // Store reference instead of clone - avoids expensive Expression clone/drop
                alias_map.insert(alias_name, aliased.expression.as_ref());
            }
        }
        alias_map
    }

    /// A predicate over the join's `columns` with the SELECT aliases it names
    /// spelled as their expressions, None when there is none to spell; an
    /// alias a column of the join holds stays that column
    fn with_select_aliases(
        stmt: &SelectStatement,
        predicate: &Expression,
        columns: &[String],
    ) -> Option<Expression> {
        let alias_map = Self::build_alias_map_excluding(&stmt.columns, Some(columns));
        (!alias_map.is_empty()).then(|| Self::substitute_aliases(predicate, &alias_map))
    }

    /// Binds a WHERE that keeps no row over the `columns` it would filter,
    /// as the filter of their rows would, without reading one: a column it
    /// cannot find is the error the filter gives
    fn bind_empty_where(
        stmt: &SelectStatement,
        where_clause: &Expression,
        columns: &[String],
    ) -> Result<()> {
        let resolved = Self::with_select_aliases(stmt, where_clause, columns);
        let predicate = resolved.as_ref().unwrap_or(where_clause);
        super::aggregation::compile_over_slots(
            predicate,
            columns,
            global_registry(),
            None,
            false,
            None,
        )
        .map(|_| ())
    }

    /// Whether alias substitution recurses into the ordinary operands
    pub(super) fn alias_substitution_operands(expr: &Expression) -> bool {
        matches!(
            expr,
            Expression::Infix(_)
                | Expression::Prefix(_)
                | Expression::Between(_)
                | Expression::In(_)
                | Expression::AllAny(_)
                | Expression::Case(_)
                | Expression::List(_)
                | Expression::ExpressionList(_)
                | Expression::Cast(_)
                | Expression::Like(_)
        )
    }

    /// Substitute column aliases in an expression with their underlying expressions
    pub(super) fn substitute_aliases(
        expr: &Expression,
        alias_map: &KeyMap<String, &Expression>,
    ) -> Expression {
        // Cloned only where an alias matches
        let read = &mut |name: &str| {
            Ok::<_, std::convert::Infallible>(alias_map.get(name).map(|item| (*item).clone()))
        };
        match Self::try_substitute_aliases(expr, &|_| false, read) {
            Ok(expr) => expr,
            Err(never) => match never {},
        }
    }

    /// [`Self::substitute_aliases`] with what `read` gives for each bare name,
    /// asked left to right, but the right side first where `right_first` says
    /// so; None leaves the name
    pub(super) fn try_substitute_aliases<E>(
        expr: &Expression,
        right_first: &dyn Fn(&InfixExpression) -> bool,
        read: &mut dyn FnMut(&str) -> std::result::Result<Option<Expression>, E>,
    ) -> std::result::Result<Expression, E> {
        Ok(match expr {
            Expression::Infix(infix) if right_first(infix) => {
                let right = Self::try_substitute_aliases(&infix.right, right_first, read)?;
                let left = Self::try_substitute_aliases(&infix.left, right_first, read)?;
                Expression::Infix(InfixExpression {
                    token: infix.token.clone(),
                    left: Box::new(left),
                    operator: infix.operator.clone(),
                    op_type: infix.op_type,
                    right: Box::new(right),
                })
            }
            Expression::Identifier(id) => {
                read(id.value_lower.as_str())?.unwrap_or_else(|| expr.clone())
            }
            Expression::FunctionCall(func) => Expression::FunctionCall(Box::new(FunctionCall {
                token: func.token.clone(),
                function: func.function.clone(),
                arguments: func
                    .arguments
                    .iter()
                    .map(|e| Self::try_substitute_aliases(e, right_first, read))
                    .collect::<std::result::Result<_, E>>()?,
                is_distinct: func.is_distinct,
                order_by: func.order_by.clone(),
                filter: func.filter.clone(),
            })),
            other if Self::alias_substitution_operands(other) => {
                other.try_map_children(&mut |child| {
                    Self::try_substitute_aliases(child, right_first, read)
                })?
            }
            _ => expr.clone(),
        })
    }

    /// LIMIT and OFFSET of a GROUP BY + LIMIT join as (initial left chunk, rows
    /// expected after OFFSET). The first chunk is doubled for an INNER JOIN,
    /// where a left row without a match forms no group, and doubled again
    /// under HAVING, which drops groups after the fact. The counts are read
    /// with `ctx`'s parameters; without `ctx` only a written count is read
    fn semijoin_caps(
        stmt: &SelectStatement,
        is_inner: bool,
        ctx: Option<&ExecutionContext>,
    ) -> Option<(usize, usize, usize, usize)> {
        let counts = match ctx {
            Some(ctx) => row_counts(stmt, ctx).ok()?,
            None => static_row_counts(stmt)?,
        };
        let (limit, offset) = (counts.limit.filter(|limit| *limit > 0)?, counts.offset);
        let want = limit.saturating_add(offset);
        let mut cap = want;
        if is_inner {
            cap = cap.saturating_mul(2);
        }
        if stmt.having.is_some() {
            cap = cap.saturating_mul(2);
        }
        // The chunk becomes a LIMIT literal, which is an i64
        Some((cap.min(i64::MAX as usize), want, offset, limit))
    }

    /// The reduction a run of a plan with reduction `keys` takes: the first
    /// left chunk is the limit, doubled for an INNER JOIN since some left
    /// rows may not have matches and doubled again under HAVING; the join
    /// reruns with twice the chunk when the result stops short. `ctx` gives
    /// the statement's parameters when it runs; EXPLAIN gives none
    fn semijoin_reduction(
        stmt: &SelectStatement,
        join_type: &str,
        (left_key_col, right_key_col): &(String, String),
        ctx: Option<&ExecutionContext>,
    ) -> Option<SemijoinReduction> {
        let (cap, want, offset, limit) = Self::semijoin_caps(stmt, join_type == "INNER", ctx)?;
        Some(SemijoinReduction {
            cap,
            want,
            offset,
            limit,
            left_key_col: left_key_col.clone(),
            right_key_col: right_key_col.clone(),
        })
    }

    /// The limit the executor pushes into a join of `stmt`: the statement's
    /// LIMIT plus OFFSET when nothing orders, groups or aggregates the joined
    /// rows and both evaluate; None when the join runs unbounded. Without a
    /// context, as EXPLAIN asks, only literal counts are read
    pub(crate) fn pushed_join_limit(
        &self,
        stmt: &SelectStatement,
        ctx: Option<&ExecutionContext>,
        classification: &QueryClassification,
        join_type: &str,
    ) -> Option<u64> {
        // A window function and DISTINCT read every joined row before the
        // LIMIT counts any
        if join_type.contains("FULL")
            || classification.has_order_by
            || classification.has_group_by
            || classification.has_aggregation
            || classification.has_window_functions
            || stmt.distinct
            || !stmt.distinct_on.is_empty()
        {
            return None;
        }
        // OFFSET rows are skipped after collection, so early termination
        // must gather LIMIT + OFFSET rows
        let rows = match ctx {
            Some(ctx) => rows_needed(stmt, ctx)?,
            None => {
                let counts = static_row_counts(stmt)?;
                counts.limit?.saturating_add(counts.offset)
            }
        };
        Some(rows as u64)
    }

    /// Whether the grouped index join takes the statement's shape: an INNER
    /// join, or one whose right side carries no filter; plain aggregates the
    /// registry knows, without expressions, FILTER, ORDER BY or hidden
    /// ones; a plain GROUP BY over columns; no subquery in the filters.
    /// The executor and EXPLAIN ask the same question; the executor passes
    /// `ctx`, whose parameters the calls it runs read
    pub(super) fn grouped_index_join_applies(
        &self,
        stmt: &SelectStatement,
        join_type: &str,
        join_condition: Option<&Expression>,
        right_filter_present: bool,
        filters_have_subquery: bool,
        ctx: Option<&ExecutionContext>,
    ) -> Result<
        Option<(
            Vec<crate::executor::aggregation::SqlAggregateFunction>,
            Vec<String>,
        )>,
    > {
        // A right-side filter on a LEFT JOIN changes what an unmatched left row
        // means; the reduction handles that shape
        if join_type != "INNER" && right_filter_present {
            return Ok(None);
        }
        // A HAVING that reads the group it is asked about runs per group,
        // which this streaming path does not
        // The ON clause compiles into the residual, where a subquery has no executor
        if stmt.group_by.modifier != crate::parser::ast::GroupByModifier::None
            || filters_have_subquery
            || join_condition.is_some_and(Self::filter_has_subquery)
            || stmt
                .having
                .as_deref()
                .is_some_and(Self::has_correlated_subqueries)
        {
            return Ok(None);
        }
        let (aggregations, _) = self.parse_aggregations(stmt, ctx)?;
        // The operator reads columns and keeps each call's DISTINCT and
        // extra arguments in its state
        let supported = crate::executor::aggregation::Modifiers::DISTINCT
            .and(crate::executor::aggregation::Modifiers::EXTRA_ARGS);
        if aggregations.iter().any(|agg| {
            !agg.answered_with(supported)
                || agg.hidden
                || global_registry().get_aggregate(&agg.name).is_none()
        }) {
            return Ok(None);
        }
        // The group columns, which the operator then groups by: parsed once
        // here for both the shape and the run
        let mut group_names = Vec::new();
        for item in self.parse_group_by(stmt, &[])? {
            match item {
                crate::executor::aggregation::GroupByItem::Column(name) => group_names.push(name),
                _ => return Ok(None),
            }
        }
        Ok(Some((aggregations, group_names)))
    }

    /// Which index join operator, if any, a join in the FROM clause of
    /// `stmt` runs on: the grouped index join when the reduction plan bounds
    /// the join and its shape is the grouped operator's, no index join for
    /// the other shapes of that plan, else the streaming or batch index join,
    /// bounded when the executor pushes the limit. EXPLAIN asks this so it
    /// reports the strategy execution would choose; `blocks` when the join
    /// runs its subqueries as prepared blocks.
    pub(crate) fn join_index_use(&self, stmt: &SelectStatement, blocks: bool) -> JoinIndexUse {
        let Some(Expression::JoinSource(join)) = stmt.table_expr.as_deref() else {
            return JoinIndexUse::None;
        };
        let classification = get_classification(stmt);
        let join_type = join.join_type.to_uppercase();
        // A WHERE that reaches into the outer query outside the blocks keeps
        // both operators out
        if classification.where_has_correlated_subqueries && !blocks {
            return JoinIndexUse::None;
        }
        let ctes = super::explain::cte_names(stmt);
        let schemas = [&join.left, &join.right]
            .map(|side| self.base_table_side_schema(side, CteNames::Listed(&ctes)));
        let rows = [0, 1].map(|side| blocks && schemas[side].is_none());
        let aliases = [&join.left, &join.right].map(|side| get_table_alias_from_expr(side));
        let sides = self.unrun_join_sides(join, stmt.with.as_ref());
        let (left, right, cross) = match stmt.where_clause.as_deref() {
            Some(where_clause) => split_join_where(
                where_clause,
                SplitSide::both(
                    sides.as_ref(),
                    [aliases[0].as_deref(), aliases[1].as_deref()],
                    [schemas[0].as_deref(), schemas[1].as_deref()],
                ),
                &join_type,
            ),
            None => (None, None, None),
        };
        let shape = JoinShape {
            stmt,
            classification: &classification,
            join,
            condition: join.condition.as_deref(),
            join_type: &join_type,
            aliases: [aliases[0].as_deref(), aliases[1].as_deref()],
            filters: [left.as_ref(), right.as_ref()],
            cross_filter: cross.as_ref(),
            rows_sides: rows,
            blocks,
            ctes: CteNames::Listed(&ctes),
            sides: sides.as_ref(),
        };
        let Ok(plan) = self.plan_join(&shape) else {
            return JoinIndexUse::None;
        };
        let reduced = plan
            .reduction
            .as_ref()
            .is_some_and(|keys| Self::semijoin_reduction(stmt, &join_type, keys, None).is_some());
        if !reduced {
            let bounded = self
                .pushed_join_limit(stmt, None, &classification, &join_type)
                .is_some();
            return JoinIndexUse::Streaming { bounded, rows };
        }
        match plan.grouped_index {
            true => JoinIndexUse::Grouped,
            false => JoinIndexUse::None,
        }
    }

    /// The schema of a join side that reads a base table directly; None for
    /// a CTE, a view, a subquery or any other source
    pub(crate) fn base_table_side_schema(
        &self,
        expr: &Expression,
        ctes: CteNames<'_>,
    ) -> Option<CompactArc<Schema>> {
        let ts = match expr {
            Expression::TableSource(ts) => ts,
            Expression::Aliased(aliased) => match aliased.expression.as_ref() {
                Expression::TableSource(ts) => ts,
                _ => return None,
            },
            _ => return None,
        };
        if ctes.hides(&ts.name.value_lower) {
            return None;
        }
        self.engine.get_table_schema(&ts.name.value_lower).ok()
    }

    /// Build an IN filter expression: column_name IN (v1, v2, ..., vN)
    pub(crate) fn build_in_filter_expression(
        &self,
        column_name: &str,
        values: &[Value],
    ) -> Option<Expression> {
        // A timestamp member compiled into a filter over a derived side reads
        // as TEXT and matches nothing, so those keys keep the unfiltered read
        if values.is_empty() || values.iter().any(|v| matches!(v, Value::Timestamp(_))) {
            return None;
        }

        // Parse the column name to handle qualified names like "o.user_id"
        let col_expr = if let Some((qualifier, name)) = split_qualified(column_name) {
            Expression::QualifiedIdentifier(QualifiedIdentifier {
                qualifier: Identifier::new(
                    Token::new(TokenType::Identifier, qualifier, Position::default()),
                    qualifier.to_string(),
                ),
                name: Identifier::new(
                    Token::new(TokenType::Identifier, name, Position::default()),
                    name.to_string(),
                ),
            })
        } else {
            Expression::Identifier(Identifier::new(
                Token::new(TokenType::Identifier, column_name, Position::default()),
                column_name.to_string(),
            ))
        };
        Self::in_list_expression(col_expr, values)
    }

    /// `col_expr IN (values...)`, the values written as literals, a
    /// timestamp as a typed one to the nanosecond; None for no values, or
    /// for a value no literal here writes exactly
    fn in_list_expression(col_expr: Expression, values: &[Value]) -> Option<Expression> {
        if values.is_empty() {
            return None;
        }

        // Build list of value literals.
        // IntegerLiteral uses "0" token (Display uses self.value, not token.literal).
        // FloatLiteral must use f.to_string() (Display uses token.literal).
        let mut value_exprs: Vec<Expression> = Vec::with_capacity(values.len());
        for v in values {
            value_exprs.push(match v {
                Value::Integer(i) => Expression::IntegerLiteral(IntegerLiteral {
                    token: Token::new(TokenType::Integer, "0", Position::default()),
                    value: *i,
                }),
                Value::Float(f) => Expression::FloatLiteral(FloatLiteral {
                    token: Token::new(TokenType::Float, f.to_string(), Position::default()),
                    value: *f,
                }),
                Value::Text(s) => Expression::StringLiteral(StringLiteral {
                    token: Token::new(TokenType::String, s.as_str(), Position::default()),
                    value: s.as_str().into(),
                    type_hint: None,
                }),
                Value::Timestamp(t) => {
                    let text = t.to_rfc3339_opts(chrono::SecondsFormat::Nanos, true);
                    Expression::StringLiteral(StringLiteral {
                        token: Token::new(TokenType::String, &text, Position::default()),
                        value: text.as_str().into(),
                        type_hint: Some("TIMESTAMP".into()),
                    })
                }
                Value::Boolean(b) => Expression::BooleanLiteral(BooleanLiteral {
                    token: Token::new(
                        TokenType::Keyword,
                        if *b { "true" } else { "false" },
                        Position::default(),
                    ),
                    value: *b,
                }),
                _ => return None,
            });
        }

        // Create IN expression
        Some(Expression::In(InExpression {
            token: Token::new(TokenType::Keyword, "IN", Position::default()),
            left: Box::new(col_expr),
            right: Box::new(Expression::ExpressionList(Box::new(ExpressionList {
                token: Token::new(TokenType::Punctuator, "(", Position::default()),
                expressions: value_exprs,
            }))),
            not: false,
        }))
    }

    /// Find column index by name (case-insensitive), supporting qualified names like "t.col"
    fn find_column_index_by_name(col_name: &str, columns: &[String]) -> Option<usize> {
        let col_lower = col_name.to_lowercase();
        columns.iter().position(|c| {
            let c_lower = c.to_lowercase();
            // Exact match
            if c_lower == col_lower {
                return true;
            }
            // Match qualified to qualified: "t.col" matches "t.col"
            // Match qualified to unqualified: "t.col" -> check if "col" matches
            match (split_qualified(&col_lower), split_qualified(&c_lower)) {
                // Both qualified, which the exact match above compared
                (Some(_), Some(_)) => false,
                (Some((_, unqualified)), None) => c_lower == unqualified,
                (None, Some((_, bare))) => bare == col_lower,
                (None, None) => false,
            }
        })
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

    #[test]
    fn every_listed_pragma_and_set_name_is_one_the_statement_takes() {
        let executor = create_test_executor();
        let statements = (Executor::PRAGMA_NAMES
            .iter()
            .map(|name| format!("PRAGMA {name}")))
        .chain(
            Executor::SET_NAMES
                .iter()
                .map(|name| format!("SET {name} = 'SNAPSHOT'")),
        );
        for sql in statements {
            if let Err(error) = executor.execute(&sql) {
                assert!(!error.to_string().contains("unknown"), "{sql}: {error}");
            }
        }
    }

    #[test]
    fn test_show_tables() {
        let executor = create_test_executor();

        executor
            .execute("CREATE TABLE test (id INTEGER PRIMARY KEY)")
            .unwrap();

        let mut result = executor.execute("SHOW TABLES").unwrap();
        assert_eq!(result.columns().len(), 1);

        let mut found = false;
        while result.next() {
            let row = result.row();
            if let Some(Value::Text(name)) = row.get(0)
                && &**name == "test"
            {
                found = true;
            }
        }
        assert!(found);
    }

    #[cfg(feature = "test-failpoints")]
    #[test]
    fn a_statement_snapshot_is_protected_with_its_sequence() {
        let engine = Arc::new(MVCCEngine::in_memory());
        engine.open_engine().unwrap();
        let executor = Executor::new(Arc::clone(&engine));
        executor
            .execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)")
            .unwrap();
        executor.execute("INSERT INTO t VALUES (1, 0)").unwrap();
        let writer = Executor::new(Arc::clone(&engine));
        crate::test_failpoints::after_transaction_begun(move || {
            writer.execute("UPDATE t SET v = 10 WHERE id = 1").unwrap();
        });
        let snapshot = executor
            .new_statement_snapshot(crate::core::IsolationLevel::SnapshotIsolation, None)
            .unwrap();
        let rows = snapshot
            .get_table("t")
            .unwrap()
            .collect_rows_by_ids(&[1])
            .unwrap();
        let seen: Vec<Value> = rows
            .iter()
            .map(|(_, row)| row.get(1).cloned().unwrap())
            .collect();
        assert_eq!(
            seen,
            vec![Value::Integer(0)],
            "the statement snapshot saw a commit made after its sequence"
        );
    }

    #[test]
    fn a_view_named_for_a_run_runs_under_the_call_deadline() {
        let engine = Arc::new(MVCCEngine::in_memory());
        engine.open_engine().unwrap();
        let executor = Executor::new(Arc::clone(&engine));
        executor
            .execute("CREATE TABLE big (id INTEGER PRIMARY KEY, k INTEGER)")
            .unwrap();
        let view = "SELECT k, COUNT(*) AS c FROM big GROUP BY k".to_string();
        engine.create_view("v", view, None, false).unwrap();
        let Statement::Select(select) = crate::parser::parse_sql(
            "WITH w AS (SELECT * FROM v) SELECT * FROM w JOIN w AS x ON w.k = x.k",
        )
        .unwrap()
        .remove(0) else {
            panic!("not a SELECT");
        };
        let with = select.with.as_ref().unwrap();
        let mut passed = ExecutionContext::new();
        passed.set_deadline(Some(crate::common::time_compat::Instant::now()));
        let run = executor.named_ctes(with, Some(&passed));
        assert!(
            matches!(run, Err(Error::QueryCancelled)),
            "a view run to name its columns outlived the deadline: {:?}",
            run.map(|_| ())
        );
        assert!(executor.named_ctes(with, None).is_ok());
    }
}
