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

use crate::common::names::{eq_folded, eq_names};
use crate::common::{KeyMap, KeySet, StringMap};
use crate::core::Result;
use crate::executor::utils::{bare_name, qualified_key_index};
use crate::expr::subquery::has_subqueries;
use crate::functions::scalar::TimeBucket;
use crate::parser::ast::*;
use crate::parser::expr_key::ExprKey;
use crate::parser::text::{qualified, split_qualified};

use super::calls::SqlAggregateFunction;
use super::Executor;
use crate::expr::compiler::{CompileContext, CompileError};
use crate::parser::order_keys::order_by_names_an_alias;
use crate::parser::reads::{
    expression_contains_aggregate, is_aggregate_function, visit_column_refs_outside,
};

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
pub(super) fn group_by_item_key(item: &GroupByItem) -> ExprKey {
    match item {
        GroupByItem::Column(name) => ExprKey::column(name),
        GroupByItem::Expression { expr, .. } => ExprKey::of(expr),
    }
}

/// The error of a column a query that aggregates reads outside its groups
pub(crate) fn ungrouped_column(name: &str) -> crate::core::Error {
    crate::core::Error::internal(format!(
        "Compile error: {}",
        CompileError::ColumnNotFound(name.to_string())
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
pub(super) fn ungrouped_read(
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
    let compile: OnceCell<CompileContext<'_>> = OnceCell::new();
    let column_of = |reference: &Expression| {
        let compile = compile.get_or_init(|| {
            CompileContext::new(source, crate::functions::registry::global_registry())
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
        visit_column_refs_outside(column, &skip, &mut |r| check(r, false));
    }
    if let Some(having) = stmt.having.as_deref() {
        visit_column_refs_outside(having, &skip, &mut |r| check(r, true));
    }
    // A set operation's DISTINCT ON keys read its first branch's items alone
    for key in (stmt.distinct_on.iter()).filter(|_| stmt.set_operations.is_empty()) {
        if !is_alias(key) && !(keyed && has_subqueries(key)) {
            visit_column_refs_outside(key, &skip, &mut |r| check(r, false));
        }
    }
    for ob in &stmt.order_by {
        if order_by_names_an_alias(&ob.expression, stmt) {
            continue;
        }
        visit_column_refs_outside(&ob.expression, &skip, &mut |r| check(r, false));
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
    item_names: &CompileContext<'_>,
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
pub(super) fn column_parts(item: &GroupByItem) -> Option<(Option<&str>, &str)> {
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
pub(super) fn same_column(a: &GroupByItem, b: &GroupByItem) -> bool {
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

impl Executor {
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
}
