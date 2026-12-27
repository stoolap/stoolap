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

use crate::common::{CompactArc, KeySet, SmartString};
use crate::core::{Error, Result, Row, Schema, Value};
use crate::executor::context::ExecutionContext;
use crate::executor::planned_join::JoinShape;
use crate::executor::prepared_join::{JoinFilters, JoinSide, JoinSides, PreparedJoin, WhereSite};
use crate::executor::prepared_select::{is_comparison, joined_aliases, JoinBlocks, OutOfFamily};
use crate::executor::query_cache::CompiledExecution;
use crate::executor::query_classification::get_classification;
use crate::executor::row_count::{row_counts, rows_needed, static_row_counts};
use crate::executor::utils::{
    add_table_qualifier, collect_table_qualifiers, collect_unqualified_columns,
    combine_predicates_with_and, flatten_and_predicates, get_table_alias_from_expr, needed_columns,
    strip_table_qualifier,
};
use crate::executor::volatility::{expression_volatility, statement_constant};
use crate::executor::Executor;
use crate::expr::program::SharedProgram;
use crate::expr::subquery::has_subqueries;
use crate::functions::{global_registry, FunctionRegistry, Volatility};
use crate::parser::ast::*;
use crate::parser::text::split_qualified;
use crate::parser::token::{Position, Token, TokenType};
use crate::planner::QueryClassification;
use crate::storage::mvcc::version_store::LayoutToken;
use crate::storage::traits::Engine;

use super::aliases::unaliased_item;

/// The CTE names that hide tables of the same name for a join's sides: the
/// ones execution registered, or the ones EXPLAIN reads off the WITH
#[derive(Clone, Copy)]
pub(crate) enum CteNames<'a> {
    Context(&'a ExecutionContext),
    Listed(&'a [String]),
}

impl CteNames<'_> {
    pub(in crate::executor) fn hides(self, name_lower: &str) -> bool {
        match self {
            CteNames::Context(ctx) => ctx.get_cte_by_lower(name_lower).is_some(),
            CteNames::Listed(names) => names.iter().any(|name| name == name_lower),
        }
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

    let mut after_volatile = false;
    for pred in predicates {
        let volatile = expression_volatility(&pred, global_registry()) == Volatility::PerCall;
        let guarded = after_volatile && has_subqueries(&pred) && !column_block_test(&pred);
        after_volatile |= volatile;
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
            || volatile
            || guarded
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

/// A direct column test that may read its block to narrow the scan
fn column_block_test(expr: &Expression) -> bool {
    let column = |expr: &Expression| {
        matches!(
            expr,
            Expression::Identifier(_) | Expression::QualifiedIdentifier(_)
        )
    };
    let scalar = |expr: &Expression| matches!(expr, Expression::ScalarSubquery(_));
    match expr {
        Expression::In(test) => column(&test.left) && scalar(&test.right),
        Expression::AllAny(test) => column(&test.left),
        Expression::Infix(test) if is_comparison(test.op_type) => {
            column(&test.left) && scalar(&test.right) || column(&test.right) && scalar(&test.left)
        }
        _ => false,
    }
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
pub(super) struct SemijoinReduction {
    pub(super) cap: usize,
    pub(super) want: usize,
    pub(super) offset: usize,
    pub(super) limit: usize,
    pub(super) left_key_col: String,
    pub(super) right_key_col: String,
}

/// The left chunk a reduction pass read: `read` of the `cap` rows it asked
/// for, the last of them, the layout it read them in and the groups the
/// statement wants; `moved` when a commit moved the rows passes before read
pub(super) struct ReductionPass {
    pub(super) cap: usize,
    pub(super) read: usize,
    pub(super) bounded: bool,
    pub(super) last: Option<Row>,
    pub(super) token: Option<LayoutToken>,
    pub(super) want: usize,
    pub(super) moved: bool,
}

impl ReductionPass {
    pub(super) fn moved() -> Self {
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

impl Executor {
    /// The join programs `slot` holds for `stmt`, the join's statement, as
    /// the schemas now are and for the CTEs `ctx` binds; a slot holding none
    /// for them holds an empty set from now on
    pub(super) fn prepared_join(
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
    pub(super) fn join_filters(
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
                        .filter(|part| !has_subqueries(part))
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
    pub(super) fn run_keeps_join_plan(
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

    /// Reject a missing table before an unplanned join tries to read either side.
    pub(super) fn check_join_side_tables(
        &self,
        side: &Expression,
        ctx: &ExecutionContext,
    ) -> Result<()> {
        match side {
            Expression::TableSource(ts) => {
                if let Err(Error::TableOrViewNotFound(_)) = self.join_side_schema(side, ctx, false)
                {
                    return Err(Error::TableOrViewNotFound(ts.name.value_lower.to_string()));
                }
            }
            Expression::JoinSource(join) => {
                self.check_join_side_tables(&join.left, ctx)?;
                self.check_join_side_tables(&join.right, ctx)?;
            }
            _ => {}
        }
        Ok(())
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
        join.condition.as_deref().is_some_and(has_subqueries)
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
            .filter(|on| has_subqueries(on))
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
            if has_subqueries(part) {
                self.join_where_family(part)?;
            }
        }
        Ok(())
    }

    /// Why the subqueries of the ON of `join`, a joined side, or of a join it
    /// holds are not all of the forms the prepared blocks run
    fn joined_side_family(&self, join: &JoinTableSource) -> std::result::Result<(), OutOfFamily> {
        if let Some(on) = join.condition.as_deref().filter(|on| has_subqueries(on)) {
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
            if has_subqueries(expr) {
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
    pub(super) fn join_where(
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
    pub(super) fn statement_blocks(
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
                .map(|c| Some(unaliased_item(c)).filter(|e| output && has_subqueries(e)))
                .collect();
            let keys: Vec<Option<&Expression>> = stmt
                .order_by
                .iter()
                .map(|ob| Some(&ob.expression).filter(|e| output && has_subqueries(e)))
                .collect();
            let distinct: Vec<Option<&Expression>> = stmt
                .distinct_on
                .iter()
                .map(|key| Some(key).filter(|e| output && has_subqueries(e)))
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

    /// True when a filter carries a subquery anywhere inside it. The grouped
    /// stream compiles its filters raw, where a subquery has no executor
    pub(in crate::executor) fn filter_has_subquery(expr: &Expression) -> bool {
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
    pub(super) fn semijoin_reduction(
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
    pub(in crate::executor) fn grouped_index_join_applies(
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
    pub(super) fn in_list_expression(col_expr: Expression, values: &[Value]) -> Option<Expression> {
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
}
