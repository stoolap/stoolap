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

//! The one place a join's way of running is decided: `plan_join` over the
//! statement, its schemas and its indexes, and the arms a run picks from

use std::sync::Arc;

use crate::core::{Result, Value};
use crate::parser::ast::{Expression, InfixOperator, JoinTableSource, SelectStatement};
use crate::planner::join::{IndexProbe, JoinPlan, LimitHash, ProbeIndex};
use crate::storage::traits::transaction::{StatementTable, TableUse};
use crate::storage::traits::Engine;

use super::aggregation::grouped_item;
use super::operators::index_nested_loop::IndexLookupStrategy;
use super::prepared_join::{JoinSide, JoinSides, PreparedJoin, SideArms, SideLeaf};
use super::query::{CteNames, HOT_INNER_ROWS_PER_KEY, SMALL_OUTER_ROWS};
use super::utils::{bare_name, probes_by_equality};
use super::Executor;
use crate::common::names::eq_names;
use crate::parser::text::{qualified, split_qualified};
use crate::planner::QueryClassification;

/// What a join's plan is decided from: the statement, and its WHERE as the
/// join split it over the sides
pub(crate) struct JoinShape<'a> {
    pub stmt: &'a SelectStatement,
    pub classification: &'a QueryClassification,
    pub join: &'a JoinTableSource,
    /// The ON as the join runs it, with what the blocks moved into it
    pub condition: Option<&'a Expression>,
    pub join_type: &'a str,
    pub aliases: [Option<&'a str>; 2],
    /// Each side's conditions, left then right
    pub filters: [Option<&'a Expression>; 2],
    pub cross_filter: Option<&'a Expression>,
    /// Which sides the statement's blocks read as rows
    pub rows_sides: [bool; 2],
    /// Whether the statement's blocks run its subqueries
    pub blocks: bool,
    pub ctes: CteNames<'a>,
    /// The sides' sources as the caller named them already, if it did
    pub sides: Option<&'a JoinSides>,
}

impl Executor {
    /// The plan of the join `shape` describes
    pub(crate) fn plan_join(&self, shape: &JoinShape<'_>) -> Result<JoinPlan> {
        let condition = shape.join.condition.as_deref();
        let reduction = self.reduction_keys(shape);
        let probes = self.join_probes(
            shape.ctes,
            [&shape.join.left, &shape.join.right],
            shape.condition,
            shape.join_type,
            shape.aliases,
            (shape.rows_sides, shape.sides),
        );
        let filters_have_subquery = !shape.blocks
            && [shape.filters[0], shape.filters[1], shape.cross_filter]
                .into_iter()
                .flatten()
                .any(Self::filter_has_subquery);
        let grouped_index = reduction.is_some()
            && probes[0].is_some()
            && self
                .grouped_index_join_applies(
                    shape.stmt,
                    shape.join_type,
                    condition,
                    shape.filters[1].is_some(),
                    filters_have_subquery,
                    None,
                )?
                .is_some();
        Ok(JoinPlan {
            reduction,
            grouped_index,
            probes,
            limit_hash: Self::limit_hash(shape),
        })
    }

    /// The probe each of the `sides` of a join on `condition` offers as the
    /// inner side of an index join, the right side's first; none for a side
    /// read as rows. `named` are the sides' sources as the caller named them
    /// already; without them a run names a joined side in its own context
    pub(crate) fn join_probes(
        &self,
        ctes: CteNames<'_>,
        [left, right]: [&Expression; 2],
        condition: Option<&Expression>,
        join_type: &str,
        [left_alias, right_alias]: [Option<&str>; 2],
        (rows_sides, named): ([bool; 2], Option<&JoinSides>),
    ) -> [Option<IndexProbe>; 2] {
        let probe = |sides, outer: usize, aliases, rows: bool| match rows {
            true => None,
            false => {
                let outer_named = named.map(|named| &named[outer]);
                let sides = (sides, outer_named);
                self.index_probe(ctes, sides, condition, join_type, aliases)
            }
        };
        [
            probe([left, right], 0, [left_alias, right_alias], rows_sides[1]),
            probe([right, left], 1, [right_alias, left_alias], rows_sides[0]),
        ]
    }

    /// The key columns, left then right, of a GROUP BY + LIMIT join whose
    /// left side can be fetched in a chunk and the right side narrowed by
    /// its keys: an INNER or LEFT join, a plain GROUP BY over the left
    /// side's columns covering its primary key, a LIMIT without ORDER BY,
    /// window or DISTINCT, and a simple equality key
    fn reduction_keys(&self, shape: &JoinShape<'_>) -> Option<(String, String)> {
        let (stmt, join_type) = (shape.stmt, shape.join_type);
        let is_inner = join_type == "INNER";
        let is_left = join_type.contains("LEFT") && !join_type.contains("FULL");
        if !is_inner && !is_left {
            return None;
        }
        // ROLLUP, CUBE and GROUPING SETS add groups of many left rows, which
        // a cut left side would count short
        if stmt.group_by.columns.is_empty()
            || stmt.group_by.modifier != crate::parser::ast::GroupByModifier::None
        {
            return None;
        }
        // Without ORDER BY the groups come in no order, so any LIMIT of
        // them is an answer
        if stmt.limit.is_none() || !stmt.order_by.is_empty() {
            return None;
        }
        // A window function or DISTINCT runs on the grouped rows afterwards and
        // needs every group, not a chunk that already meets the limit
        if shape.classification.has_window_functions
            || stmt.distinct
            || !stmt.distinct_on.is_empty()
        {
            return None;
        }
        // Each group must come from one left row, or a partial chunk would
        // give partial aggregates: GROUP BY has to cover the left primary key.
        // A key naming a SELECT item groups by that item's expression
        let keys: Vec<&Expression> = stmt
            .group_by
            .columns
            .iter()
            .map(
                |key| match grouped_item(stmt, key).map(|at| &stmt.columns[at]) {
                    Some(Expression::Aliased(aliased)) => &*aliased.expression,
                    Some(item) => item,
                    None => key,
                },
            )
            .collect();
        let left_alias = shape.aliases[0]?;
        let left_table = match shape.join.left.as_ref() {
            Expression::TableSource(ts) => ts.name.value.as_str(),
            _ => return None,
        };
        let left_schema = self.engine.get_table_schema(left_table).ok()?;
        let pk_columns = left_schema.primary_key_columns();
        let pk_covered = !pk_columns.is_empty()
            && pk_columns.iter().all(|pk| {
                keys.iter().any(|col| match col {
                    Expression::QualifiedIdentifier(qid) => {
                        eq_names(&qid.qualifier.value, left_alias)
                            && eq_names(&qid.name.value, &pk.name)
                    }
                    Expression::Identifier(id) => eq_names(&id.value, &pk.name),
                    _ => false,
                })
            });
        if !pk_covered {
            return None;
        }
        // An unqualified GROUP BY column could be either side's; it is
        // taken as the left side's
        let of_left = |col: &Expression| match col {
            Expression::QualifiedIdentifier(qid) => eq_names(&qid.qualifier.value, left_alias),
            Expression::Identifier(_) => true,
            _ => false,
        };
        if !keys.iter().all(|key| of_left(key)) {
            return None;
        }
        let (left_key, right_key) = simple_join_key(shape.join.condition.as_deref()?)?;
        let left_alias_lower = left_alias.to_lowercase();
        let qualified_by_left = |key: &str| {
            split_qualified(&key.to_lowercase()).is_some_and(|(q, _)| q == left_alias_lower)
        };
        if qualified_by_left(&left_key) {
            Some((left_key, right_key))
        } else if qualified_by_left(&right_key) {
            Some((right_key, left_key))
        } else {
            None
        }
    }

    /// How an index join finds the rows of `inner_expr` for a key: its
    /// primary key, an index on the key column, or, when neither has it,
    /// the table's candidates for the key, which a run takes only where
    /// they pay. `sides` and `aliases` are the outer side's and the inner
    /// side's, with the outer side's sources when the caller named them. Only
    /// an INNER or LEFT join probes, with an equality between the sides
    fn index_probe(
        &self,
        ctes: CteNames<'_>,
        ([outer_expr, inner_expr], outer_named): ([&Expression; 2], Option<&JoinSide>),
        condition: Option<&Expression>,
        join_type: &str,
        [outer_alias, inner_alias]: [Option<&str>; 2],
    ) -> Option<IndexProbe> {
        // A RIGHT join would track every unmatched inner row
        if join_type.contains("RIGHT") || join_type.contains("FULL") {
            return None;
        }
        // A table, or a subquery that passes one through under its alias
        let (table_name, effective_alias) = match inner_expr {
            Expression::TableSource(_) => (index_join_table_name(inner_expr)?, None),
            Expression::Aliased(aliased) => match aliased.expression.as_ref() {
                Expression::TableSource(_) => (index_join_table_name(inner_expr)?, None),
                Expression::SubquerySource(sq) => (
                    self.passthrough_table(&sq.subquery)?,
                    sq.alias.as_ref().map(|a| a.value.to_string()),
                ),
                _ => return None,
            },
            Expression::SubquerySource(sq) => (
                self.passthrough_table(&sq.subquery)?,
                sq.alias.as_ref().map(|a| a.value.to_string()),
            ),
            _ => return None,
        };
        // A CTE of the same name hides the table and has no index
        if ctes.hides(&table_name) {
            return None;
        }
        let mut pairs = Vec::new();
        join_key_pairs(condition?, &mut pairs);
        let inner_alias_lower = effective_alias
            .as_deref()
            .or(inner_alias)
            .unwrap_or(&table_name)
            .to_lowercase();
        let qualified_by = |col: &str, alias: &str| {
            split_qualified(&col.to_lowercase()).is_some_and(|(qualifier, _)| qualifier == alias)
        };
        // A pair's inner column, unqualified, and its outer column
        let sides = |(left, right): &(String, String)| {
            let (inner, outer) = if qualified_by(left, &inner_alias_lower) {
                (left, right)
            } else if qualified_by(right, &inner_alias_lower) {
                (right, left)
            } else {
                return None;
            };
            // An equality between two columns of the inner table joins nothing
            (!qualified_by(outer, &inner_alias_lower))
                .then(|| (bare_name(inner).to_string(), outer.clone()))
        };
        // The table opens only for a pair whose one side is its own
        let sided: Vec<(String, String)> = pairs.iter().filter_map(sides).collect();
        if sided.is_empty() {
            return None;
        }
        let txn = self.begin_transaction().ok()?;
        let table = txn
            .get_read_table_at(&table_name, None, TableUse::Read)
            .ok()?;
        let schema = table.schema();
        // The outer column is the outer side's: qualified by its name, or a
        // bare name the inner table has no column of
        let outer_side = |outer_col: &str| match split_qualified(outer_col) {
            Some(_) => {
                outer_alias.is_none_or(|alias| qualified_by(outer_col, &alias.to_lowercase()))
            }
            None => !(schema.columns.iter()).any(|c| eq_names(&c.name_lower, outer_col)),
        };
        // A joined outer side's sources, as the caller named them, else as a
        // run names them without running one
        let ran;
        let joined = matches!(outer_expr, Expression::JoinSource(_));
        let outer_named = match (outer_named, ctes) {
            (Some(named), _) => Some(named),
            (None, CteNames::Context(ctx)) if joined => {
                ran = self.join_side(outer_expr, ctx, false);
                ran.as_ref()
            }
            _ => None,
        };
        // The probe takes the first pair that joins the two sides by an
        // outer column the run finds alone
        let keys: Vec<(String, String)> = (sided.into_iter())
            .filter(|(_, outer)| outer_side(outer) && names_once(joined, outer_named, outer))
            .collect();
        let (inner_col, outer_col) = keys.first()?.clone();
        let is_pk = schema
            .pk_column_index()
            .is_some_and(|pk| schema.columns[pk].name_lower == inner_col.to_lowercase());
        let index = if is_pk {
            ProbeIndex::PrimaryKey
        } else if let Some(index) = table.lookup_index_on_column(&inner_col) {
            ProbeIndex::Secondary(index)
        } else {
            ProbeIndex::Equality
        };
        Some(IndexProbe {
            table: table_name,
            index,
            inner_col,
            outer_col,
            keys,
        })
    }

    /// Whether the right side of an INNER join is small beside its left one,
    /// each estimated under its own conditions: at most SMALL_OUTER_ROWS rows
    /// against HOT_INNER_ROWS_PER_KEY times as many, so a probe for each of
    /// its rows reads less than a join that scans the left side
    pub(crate) fn right_small_beside(
        &self,
        [left, right]: [&Expression; 2],
        shares: [f64; 2],
    ) -> bool {
        let right_rows = self.estimate_side_rows(right, shares[1]);
        right_rows <= SMALL_OUTER_ROWS as u64
            && self.estimate_side_rows(left, shares[0])
                >= right_rows
                    .max(1)
                    .saturating_mul(HOT_INNER_ROWS_PER_KEY as u64)
    }

    /// The lookup `probe` runs with, when this run takes it. The table's
    /// candidates answer a probe while they can, deciding per probe: a join
    /// bounded by a limit asks them of a column a probe reads, and a small
    /// outer narrows a large table, a sealed one through its side file, or
    /// the scan of a column no probe reads, from an outer side whose size
    /// only running it tells
    pub(crate) fn probe_strategy(
        &self,
        probe: &IndexProbe,
        bounded: bool,
        small_outer: bool,
        outer_materialized: bool,
    ) -> Option<(String, IndexLookupStrategy, String, String)> {
        let strategy = match &probe.index {
            ProbeIndex::PrimaryKey => IndexLookupStrategy::PrimaryKey,
            ProbeIndex::Secondary(index) => IndexLookupStrategy::SecondaryIndex(Arc::clone(index)),
            ProbeIndex::Equality => {
                let txn = self.begin_transaction().ok()?;
                let table = txn
                    .get_read_table_at(&probe.table, None, TableUse::Read)
                    .ok()?;
                let large = table.row_count_hint()
                    >= SMALL_OUTER_ROWS.saturating_mul(HOT_INNER_ROWS_PER_KEY);
                let probes = probes_by_equality(&*table, &probe.inner_col);
                let narrows =
                    large || (probes && table.has_sealed_rows()) || (outer_materialized && !probes);
                if !((bounded && probes) || (small_outer && narrows)) {
                    return None;
                }
                return Some((
                    probe.table.clone(),
                    IndexLookupStrategy::TableEquality {
                        column: probe.inner_col.clone(),
                    },
                    probe.inner_col.clone(),
                    probe.outer_col.clone(),
                ));
            }
        };
        #[cfg(feature = "test-failpoints")]
        crate::executor::failpoints::join_index_chosen();
        Some((
            probe.table.clone(),
            strategy,
            probe.inner_col.clone(),
            probe.outer_col.clone(),
        ))
    }

    /// How a small LIMIT streams the join through a hash table: an INNER
    /// join with an equality or with no condition at all, nothing that
    /// orders, groups, aggregates or merges the joined rows, and no
    /// condition across sides
    fn limit_hash(shape: &JoinShape<'_>) -> Option<LimitHash> {
        let (stmt, class, join_type) = (shape.stmt, shape.classification, shape.join_type);
        let streams = !join_type.contains("FULL")
            && !join_type.contains("LEFT")
            && !join_type.contains("RIGHT")
            && !class.has_order_by
            && !class.has_group_by
            && !class.has_aggregation
            && !class.has_window_functions
            && !stmt.distinct
            && stmt.distinct_on.is_empty()
            && shape.cross_filter.is_none();
        let join = shape.join;
        match join.condition.as_deref() {
            _ if !streams => None,
            Some(condition) => has_equality(condition).then_some(LimitHash::Keyed),
            None if join.using_columns.is_empty() && !join_type.starts_with("NATURAL") => {
                Some(LimitHash::EveryPair)
            }
            None => None,
        }
    }

    /// Whether a LIMIT hash join builds on its left side: the side estimated
    /// smaller under its conditions
    pub(crate) fn limit_hash_builds_left(
        &self,
        [left, right]: [&Expression; 2],
        shares: [f64; 2],
    ) -> bool {
        self.estimate_side_rows(left, shares[0]) < self.estimate_side_rows(right, shares[1])
    }

    /// The rows a base table side is estimated to give: the rows its table
    /// holds now, times `share`, the share of them its conditions keep;
    /// u64::MAX for any other side
    pub(crate) fn estimate_side_rows(&self, side: &Expression, share: f64) -> u64 {
        let Some(table) = base_table_lower(side) else {
            return u64::MAX;
        };
        self.engine
            .row_count_hint(table)
            .map_or(u64::MAX, |rows| (rows as f64 * share).ceil() as u64)
    }

    /// The share of each side's rows its own conditions keep on a run with
    /// `params`, by the share arms the join's `plan` holds for the current
    /// statistics, resolved anew without one
    pub(crate) fn join_side_shares(
        &self,
        plan: Option<&PreparedJoin>,
        sides: [&Expression; 2],
        filters: [Option<&Expression>; 2],
        params: &[Value],
    ) -> [f64; 2] {
        let planner = self.get_query_planner();
        let resolve = || {
            [0, 1].map(|i| match (base_table_lower(sides[i]), filters[i]) {
                (Some(table), Some(filter)) => Some(planner.share_arms(table, filter)),
                _ => None,
            })
        };
        let shares = |arms: &SideArms| {
            arms.each_ref().map(|arms| {
                arms.as_ref()
                    .map_or(1.0, |arms| planner.arms_share(arms, params))
            })
        };
        match plan {
            Some(plan) => shares(&plan.side_arms(self.engine.stats_epoch(), resolve)),
            None => shares(&resolve()),
        }
    }

    /// The table a subquery passes through: one table, every column in its
    /// order under its own name, and no clause that filters, orders, groups,
    /// limits or merges, since an index join reads the table itself
    fn passthrough_table(&self, stmt: &SelectStatement) -> Option<String> {
        if stmt.with.is_some()
            || !stmt.set_operations.is_empty()
            || !stmt.group_by.columns.is_empty()
            || stmt.having.is_some()
            || !stmt.order_by.is_empty()
            || stmt.limit.is_some()
            || stmt.offset.is_some()
            || stmt.where_clause.is_some()
            || stmt.distinct
            || !stmt.window_defs.is_empty()
        {
            return None;
        }
        let table = index_join_table_name(stmt.table_expr.as_ref()?)?;
        if !matches!(
            stmt.columns.as_slice(),
            [Expression::Star(_)] | [Expression::QualifiedStar(_)]
        ) {
            let schema = self.engine.get_table_schema(&table).ok()?;
            // The output name as written, since the probe names the column
            // as the schema spells it
            let own_name = |column: &Expression| match column {
                Expression::Identifier(id) => Some(id.value.to_string()),
                Expression::QualifiedIdentifier(q) => Some(q.name.value.to_string()),
                Expression::Aliased(aliased) => match aliased.expression.as_ref() {
                    Expression::Identifier(id) if id.value_lower == aliased.alias.value_lower => {
                        Some(aliased.alias.value.to_string())
                    }
                    Expression::QualifiedIdentifier(q)
                        if q.name.value_lower == aliased.alias.value_lower =>
                    {
                        Some(aliased.alias.value.to_string())
                    }
                    _ => None,
                },
                _ => None,
            };
            let same = stmt.columns.len() == schema.columns.len()
                && stmt
                    .columns
                    .iter()
                    .zip(&schema.columns)
                    .all(|(column, table_column)| {
                        own_name(column).is_some_and(|name| name == table_column.name)
                    });
            if !same {
                return None;
            }
        }
        Some(table)
    }
}

/// The first equality between two columns in `condition`'s AND chain,
/// each as the ON names it
fn simple_join_key(condition: &Expression) -> Option<(String, String)> {
    let mut pairs = Vec::new();
    join_key_pairs(condition, &mut pairs);
    pairs.into_iter().next()
}

/// Each equality between two columns in `condition`'s AND chain, in order,
/// each as the ON names it
fn join_key_pairs(condition: &Expression, pairs: &mut Vec<(String, String)>) {
    match condition {
        Expression::Infix(infix) if infix.op_type == InfixOperator::Equal => {
            if let (Some(left), Some(right)) = (column_name(&infix.left), column_name(&infix.right))
            {
                pairs.push((left, right));
            }
        }
        Expression::Infix(infix) if infix.op_type == InfixOperator::And => {
            join_key_pairs(&infix.left, pairs);
            join_key_pairs(&infix.right, pairs);
        }
        _ => {}
    }
}

/// Whether `column`, an outer key as the ON names it, means one column of
/// the outer side, whose tables are `named` when it is `joined`: a bare
/// name one of them has, never a USING merge's; a qualified one a column
/// its table has. A joined side whose tables are not named carries no bare
/// name; any other side names its columns once
fn names_once(joined: bool, named: Option<&JoinSide>, column: &str) -> bool {
    if !joined {
        return true;
    }
    let Some(named) = named else {
        return split_qualified(column).is_some();
    };
    let has = |leaf: &SideLeaf, name: &str| {
        (leaf.1.columns.iter()).any(|c| eq_names(&c.name_lower, name))
    };
    match split_qualified(column) {
        Some((qualifier, name)) => (named.leaves.iter())
            .find(|leaf| leaf.0.as_deref().is_some_and(|n| eq_names(n, qualifier)))
            .is_none_or(|leaf| has(leaf, name)),
        None => named.leaves.iter().filter(|leaf| has(leaf, column)).count() == 1,
    }
}

/// A column as the ON names it, qualified when it is
fn column_name(expr: &Expression) -> Option<String> {
    match expr {
        Expression::QualifiedIdentifier(qid) => {
            Some(qualified(&qid.qualifier.value, &qid.name.value))
        }
        Expression::Identifier(id) => Some(id.value.to_string()),
        _ => None,
    }
}

/// Whether `expr` holds an `=` at its top or in its AND and OR branches
fn has_equality(expr: &Expression) -> bool {
    match expr {
        Expression::Infix(infix) => {
            let op = infix.operator.as_str();
            if op == "=" {
                return true;
            }
            if op.eq_ignore_ascii_case("AND") || op.eq_ignore_ascii_case("OR") {
                return has_equality(&infix.left) || has_equality(&infix.right);
            }
            false
        }
        _ => false,
    }
}

/// The lowercase name of the base table `side` reads, when it reads one
fn base_table_lower(side: &Expression) -> Option<&str> {
    match side {
        Expression::TableSource(ts) => Some(ts.name.value_lower.as_str()),
        Expression::Aliased(aliased) => match aliased.expression.as_ref() {
            Expression::TableSource(ts) => Some(ts.name.value_lower.as_str()),
            _ => None,
        },
        _ => None,
    }
}

/// The table an index join can probe on a side that names one: never a table
/// read AS OF, whose past rows no index holds
fn index_join_table_name(side: &Expression) -> Option<String> {
    let table = match side {
        Expression::TableSource(ts) => ts,
        Expression::Aliased(aliased) => match aliased.expression.as_ref() {
            Expression::TableSource(ts) => ts,
            _ => return None,
        },
        _ => return None,
    };
    table
        .as_of
        .is_none()
        .then(|| table.name.value_lower.to_string())
}

/// The side an index join probes, given what the right table offers
/// (`unswapped`): an INNER join probes its left table instead from a right
/// side that is not a base table (a subquery, a CTE, a view), from a right
/// table offering nothing that is small beside the left (`right_small`), or
/// for a primary key when only the right side is filtered. Some((probe,
/// true)) when the sides swap
#[allow(clippy::too_many_arguments)]
pub(crate) fn pick_index_join_side<T>(
    join_type: &str,
    right_is_table: bool,
    right_filtered: bool,
    left_filtered: bool,
    unswapped: Option<T>,
    probe_left: impl FnOnce() -> Option<T>,
    right_small: impl FnOnce() -> bool,
    is_primary_key: impl Fn(&T) -> bool,
) -> Option<(T, bool)> {
    // Only an INNER join reads the same with its sides exchanged; a LEFT
    // join would go on preserving the side it was given
    if join_type != "INNER" {
        return unswapped.map(|probe| (probe, false));
    }
    if unswapped.is_none() && (!right_is_table || right_small()) {
        return probe_left().map(|probe| (probe, true));
    }
    if right_filtered
        && !left_filtered
        && let Some(probe) = probe_left().filter(&is_primary_key)
    {
        return Some((probe, true));
    }
    unswapped.map(|probe| (probe, false))
}
