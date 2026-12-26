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

use std::cmp::Ordering;
use std::sync::Arc;

use crate::common::names::{eq_folded, eq_names};
use crate::common::{CompactArc, CompactVec, KeyMap, KeySet, StringMap};
use crate::core::{Error, Result, Row, RowVec, Value, ROWID_SLOT};
use crate::executor::context::ExecutionContext;
use crate::executor::prepared_join::PreparedJoin;
use crate::executor::prepared_select::{ambiguous_column, JoinBlocks, PreparedProjection};
use crate::executor::result::{DistinctOnResult, ProjectedResult};
use crate::executor::utils::{
    build_column_index_map, by_qualifier, eq_folded_qualified, for_each_qualified_star_column,
    item_name, qualified_index,
};
use crate::executor::Executor;
use crate::expr::compiler::{CompileContext, ExprCompiler, Reference};
use crate::expr::program::SharedProgram;
use crate::expr::subquery::has_subqueries;
use crate::expr::vm::{ExecuteContext, ExprVM};
use crate::functions::global_registry;
use crate::parser::ast::*;
use crate::parser::expr_key::ExprKey;
use crate::parser::order_keys::{bind_order_key, reads_input, set_operation_key_item, OrderKey};
use crate::parser::reads::visit_column_refs;
use crate::parser::text::{dummy_token, split_qualified};
use crate::parser::token::TokenType;
use crate::planner::QueryClassification;
use crate::storage::traits::result::ExecutorResult;
use crate::storage::traits::QueryResult;

use super::aliases::{is_star_item, unaliased_item};
use super::join_columns::merged_names;
use super::SelectResult;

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
    pub(super) fn shown(&self, items: usize) -> usize {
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
    pub(super) fn position_over(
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
    pub(super) fn sort_slots(
        &self,
        stmt: &SelectStatement,
        slots: &mut KeyMap<ExprKey, usize>,
    ) -> Result<()> {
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
    let names = CompileContext::new(columns, global_registry()).refusing_repeated(&repeated);
    let mut ambiguous = None;
    let mut check = |expr: &Expression| {
        if let Some(Reference::Ambiguous(name)) = names.reference(expr) {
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
    pub(super) layout: Option<LaidOut>,
    /// How many columns the statement shows, when a star leaves that unknown
    /// and the ORDER BY keys follow them
    pub(super) visible: Option<usize>,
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
    pub(super) fn laid_out(layout: Option<OutputLayout>) -> Option<Self> {
        layout.map(|layout| Self {
            layout: Some(LaidOut::Built(layout)),
            visible: None,
        })
    }

    /// This shape over a statement whose stars were written out, each of
    /// its items the item of the statement as written that `items` gives,
    /// the items past them, which the run adds, following the `written`
    pub(super) fn written_from(&mut self, items: &[usize], written: usize) {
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

/// The layout an ORDER BY or DISTINCT ON projection produces
pub(in crate::executor) struct OrderByProjection<'e> {
    pub(in crate::executor) col_index_map_lower: StringMap<usize>,
    /// The column each SELECT expression reads, when it is a plain column
    pub(in crate::executor) select_column_indices: Vec<Option<usize>>,
    pub(in crate::executor) extra_order_indices: Vec<usize>,
    pub(in crate::executor) computed_order_by: Vec<&'e Expression>,
    pub(in crate::executor) computed_distinct_on: Vec<&'e Expression>,
    pub(in crate::executor) extra_names: Vec<String>,
    /// The source of each appended column, in the order of `extra_names`
    pub(in crate::executor) extra_sources: Vec<ColumnSource>,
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

impl Executor {
    /// Multi-column ORDER BY comparator over precomputed sort keys, with
    /// NULLS FIRST/LAST semantics (default: NULLS LAST for ASC, FIRST for
    /// DESC)
    pub(super) fn compare_by_sort_keys_impl(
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

    /// `result` deduplicated on `stmt`'s DISTINCT ON keys, each bound and
    /// read as an ORDER BY key is: from the column holding it, else computed
    /// for each row as the sort computes one
    pub(super) fn distinct_on_result(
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
    pub(in crate::executor) fn item_computing(
        stmt: &SelectStatement,
        key: &Expression,
    ) -> Option<usize> {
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
                let _ = crate::parser::reads::for_each_child(expr, &mut |child| {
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
            let reads = !has_subqueries(key) && super::prepared_select::names_any(key, &alias) && {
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
                || has_subqueries(key)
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

    /// Check if ORDER BY or DISTINCT ON references columns not in SELECT
    pub(super) fn order_by_needs_extra_columns(
        &self,
        stmt: &SelectStatement,
        all_columns: &[String],
    ) -> bool {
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
                other if !has_subqueries(other) => {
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
                other if has_subqueries(other) => {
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
    pub(super) fn project_rows_with_order_by(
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
        if stmt.columns.iter().any(has_subqueries) {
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
    pub(super) fn held_join_output(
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
    pub(super) fn join_output_result(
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
                crate::executor::failpoints::general_path_reached(
                    crate::executor::failpoints::GeneralPath::ProjectionEvaluator,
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
    pub(in crate::executor) fn order_by_projection<'e>(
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
                    ) && match has_subqueries(other) {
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
                other if has_subqueries(other) => {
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

    /// Find column index by name (case-insensitive), supporting qualified names like "t.col"
    pub(super) fn find_column_index_by_name(col_name: &str, columns: &[String]) -> Option<usize> {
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
