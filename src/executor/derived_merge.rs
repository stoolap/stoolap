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

//! A FROM subquery that only names columns of one table and filters its rows,
//! merged into the statement that reads it, which then reads the table

use crate::common::SmartString;
use crate::core::{DataType, Schema};
use crate::parser::ast::{
    AliasedExpression, Expression, GroupByModifier, Identifier, InfixExpression, InfixOperator,
    PrefixOperator, SelectStatement,
};
use crate::parser::token::{Token, TokenType};
use crate::storage::traits::Engine;

use std::sync::Arc;

use super::context::ExecutionContext;
use super::query_cache::NestedPlan;
use super::utils::item_name;
use super::Executor;

/// A column the subquery gives: its name as the statement reads it, and the
/// item that names it in the subquery
struct Given<'a> {
    name: &'a str,
    item: &'a Expression,
    read: &'a Expression,
}

impl Executor {
    /// `merge_derived` of `stmt`, held in `compiled` for the runs after the
    /// first under the same schema
    pub(crate) fn held_merge(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        compiled: Option<&NestedPlan>,
    ) -> Option<Arc<SelectStatement>> {
        if !matches!(
            stmt.table_expr.as_deref(),
            Some(Expression::SubquerySource(_))
        ) || ctx.cte_data().is_some()
        {
            return None;
        }
        let Some(compiled) = compiled else {
            return self.merge_derived(stmt, ctx).map(Arc::new);
        };
        let epoch = self.engine.schema_epoch();
        if let Some((held, merged)) = &*compiled.merged().read()
            && *held == epoch
        {
            return merged.clone();
        }
        let merged = self.merge_derived(stmt, ctx).map(Arc::new);
        *compiled.merged().write() = Some((epoch, merged.clone()));
        merged
    }

    /// `stmt` over its FROM subquery's table, the subquery's columns read in
    /// its place and its WHERE before the statement's; None when the merge
    /// could change an answer, a name or an error, which the subquery's own
    /// run then gives
    pub(crate) fn merge_derived(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
    ) -> Option<SelectStatement> {
        let Some(Expression::SubquerySource(source)) = stmt.table_expr.as_deref() else {
            return None;
        };
        let inner = &*source.subquery;
        if source.keeps_names
            || ctx.cte_data().is_some()
            || stmt.with.is_some()
            || !stmt.set_operations.is_empty()
            || !stmt.window_defs.is_empty()
            || !matches!(stmt.group_by.modifier, GroupByModifier::None)
            || !merges_inner(inner)
        {
            return None;
        }
        let Some(Expression::TableSource(table)) = inner.table_expr.as_deref() else {
            return None;
        };
        let schema = self.engine.get_table_schema(&table.name.value_lower).ok()?;
        let own = |qualifier: &Identifier| {
            let named = table.alias.as_ref().unwrap_or(&table.name);
            qualifier.value_lower == named.value_lower
        };
        let mut given: Vec<Given<'_>> = Vec::with_capacity(inner.columns.len());
        for item in &inner.columns {
            let (read, name) = match item {
                Expression::Aliased(aliased) => (&*aliased.expression, &aliased.alias.value_lower),
                other => (other, column_named(other)?),
            };
            let column = match read {
                Expression::Identifier(id) => &id.value_lower,
                Expression::QualifiedIdentifier(q) if own(&q.qualifier) => &q.name.value_lower,
                _ => return None,
            };
            if !schema.has_column(column) || given.iter().any(|g| g.name == name.as_str()) {
                return None;
            }
            given.push(Given {
                name: name.as_str(),
                item,
                read,
            });
        }
        let derived = source
            .alias
            .as_ref()
            .map(|alias| alias.value_lower.as_str());
        let aliases: Vec<&str> = (stmt.columns.iter())
            .filter_map(|item| match item {
                Expression::Aliased(aliased) => Some(aliased.alias.value_lower.as_str()),
                _ => None,
            })
            .collect();
        if aliases.iter().any(|a| given.iter().any(|g| g.name == *a)) {
            return None;
        }
        let read = Reads {
            given: &given,
            derived,
            aliases: &[],
        };
        let after = Reads {
            aliases: &aliases,
            ..read
        };

        let mut columns = Vec::with_capacity(stmt.columns.len());
        for item in &stmt.columns {
            match item {
                Expression::Star(_) => columns.extend(given.iter().map(|g| g.item.clone())),
                Expression::QualifiedStar(star)
                    if derived.is_some_and(|d| star.qualifier.to_lowercase() == d) =>
                {
                    columns.extend(given.iter().map(|g| g.item.clone()))
                }
                Expression::Aliased(aliased) => {
                    columns.push(Expression::Aliased(AliasedExpression {
                        expression: Box::new(read.map(&aliased.expression)?),
                        ..aliased.clone()
                    }))
                }
                other => {
                    let mapped = read.map(other)?;
                    columns.push(match mapped == *other {
                        true => mapped,
                        false => named(mapped, item_name(other)),
                    });
                }
            }
        }
        // A key reads a select alias before a column of its name, so no
        // item may give a column's name to anything but that column
        for item in &columns {
            let clash = match item {
                Expression::Aliased(aliased) => {
                    let name = aliased.alias.value_lower.as_str();
                    schema.has_column(name) && named_column(&aliased.expression, &own) != Some(name)
                }
                column if named_column(column, &own).is_some() => false,
                other => schema.has_column(&item_name(other).to_lowercase()),
            };
            if clash {
                return None;
            }
        }
        let column_type = |expr: &Expression| {
            named_column(expr, &own).and_then(|name| schema.get_column_type(name))
        };
        let of_table = |atom: &Expression| !is_column(atom) || column_type(atom).is_some();
        let columns_of_table = |a: &Expression, b: &Expression| of_table(a) && of_table(b);
        // The subquery's WHERE reads its table's columns, never its own
        // aliases, and raises no error the statement's WHERE, judged
        // beside it, could spare a row of
        if (inner.where_clause.as_deref())
            .is_some_and(|condition| !cannot_fail(condition, &columns_of_table))
        {
            return None;
        }
        // The statement's WHERE compares the table's columns as it compared
        // the subquery's, which have no type: with literals of their type,
        // and with columns of the same type
        let outer_where = match stmt.where_clause.as_deref() {
            Some(condition) => match read.map(condition)? {
                mapped if typed_filter_cannot_fail(&mapped, &schema, &own) => Some(mapped),
                _ => return None,
            },
            None => None,
        };
        let where_clause = match (inner.where_clause.as_deref(), outer_where) {
            (Some(inner), Some(outer)) => Some(Box::new(Expression::Infix(InfixExpression::new(
                stmt.token.clone(),
                Box::new(inner.clone()),
                "AND",
                Box::new(outer),
            )))),
            (Some(inner), None) => Some(Box::new(inner.clone())),
            (None, outer) => outer.map(Box::new),
        };
        let mut group_by = stmt.group_by.clone();
        for column in &mut group_by.columns {
            *column = after.map(column)?;
        }
        let having = match stmt.having.as_deref() {
            Some(having) => Some(Box::new(after.map(having)?)),
            None => None,
        };
        let mut order_by = stmt.order_by.clone();
        for order in &mut order_by {
            order.expression = after.map(&order.expression)?;
        }
        let mut distinct_on = stmt.distinct_on.clone();
        for on in &mut distinct_on {
            *on = read.map(on)?;
        }
        for bound in [stmt.limit.as_deref(), stmt.offset.as_deref()]
            .into_iter()
            .flatten()
        {
            read.map(bound)?;
        }
        Some(SelectStatement {
            columns,
            table_expr: inner.table_expr.clone(),
            where_clause,
            group_by,
            having,
            order_by,
            distinct_on,
            ..stmt.clone()
        })
    }
}

/// Whether `inner` only names columns of one table and filters its rows
pub(super) fn merges_inner(inner: &SelectStatement) -> bool {
    inner.with.is_none()
        && !inner.distinct
        && inner.distinct_on.is_empty()
        && inner.group_by.columns.is_empty()
        && matches!(inner.group_by.modifier, GroupByModifier::None)
        && inner.having.is_none()
        && inner.window_defs.is_empty()
        && inner.order_by.is_empty()
        && inner.limit.is_none()
        && inner.offset.is_none()
        && inner.set_operations.is_empty()
}

/// The name a subquery's unaliased column item gives its column
fn column_named(item: &Expression) -> Option<&SmartString> {
    match item {
        Expression::Identifier(id) => Some(&id.value_lower),
        Expression::QualifiedIdentifier(q) => Some(&q.name.value_lower),
        _ => None,
    }
}

/// `expr` under the name `name` it had before the merge
fn named(expr: Expression, name: String) -> Expression {
    let position = expr.position();
    Expression::Aliased(AliasedExpression {
        token: Token {
            token_type: TokenType::Identifier,
            literal: name.as_str().into(),
            position,
            quoted: true,
            keyword: None,
        },
        expression: Box::new(expr),
        alias: Identifier {
            value_lower: name.to_lowercase().into(),
            value: name.into(),
            position,
            quoted: true,
        },
    })
}

/// A filter over table columns and literals that need no conversion.
pub(super) fn typed_filter_cannot_fail(
    condition: &Expression,
    schema: &Schema,
    own: &impl Fn(&Identifier) -> bool,
) -> bool {
    let column_type =
        |expr: &Expression| named_column(expr, own).and_then(|name| schema.get_column_type(name));
    let typed = |a: &Expression, b: &Expression| match (a, b) {
        (Expression::Parameter(_), _) | (_, Expression::Parameter(_)) => false,
        _ => match (is_column(a), is_column(b)) {
            (true, true) => column_type(a).is_some_and(|t| column_type(b) == Some(t)),
            (true, false) => column_type(a).is_some_and(|t| literal_fits(t, b)),
            (false, true) => column_type(b).is_some_and(|t| literal_fits(t, a)),
            (false, false) => true,
        },
    };
    cannot_fail(condition, &typed)
}

/// Whether `condition` gives a truth value for every row without an error:
/// comparisons, IS tests, IN lists and BETWEENs of columns, literals and
/// parameters, joined by AND, OR and NOT, each pair of atoms one test
/// compares passing `fits`: an IN list compares its left side with each
/// member, a BETWEEN its value with each bound
fn cannot_fail(condition: &Expression, fits: &dyn Fn(&Expression, &Expression) -> bool) -> bool {
    let test = |a: &Expression, b: &Expression| atom(a) && atom(b) && fits(a, b);
    match condition {
        Expression::Infix(infix) => match infix.op_type {
            InfixOperator::And | InfixOperator::Or => {
                cannot_fail(&infix.left, fits) && cannot_fail(&infix.right, fits)
            }
            InfixOperator::Equal
            | InfixOperator::NotEqual
            | InfixOperator::LessThan
            | InfixOperator::LessEqual
            | InfixOperator::GreaterThan
            | InfixOperator::GreaterEqual
            | InfixOperator::Is
            | InfixOperator::IsNot
            | InfixOperator::IsDistinctFrom
            | InfixOperator::IsNotDistinctFrom => test(&infix.left, &infix.right),
            _ => false,
        },
        Expression::Prefix(prefix) => {
            matches!(prefix.op_type, PrefixOperator::Not) && cannot_fail(&prefix.right, fits)
        }
        Expression::In(list) => {
            let members = match list.right.as_ref() {
                Expression::List(l) => &l.elements,
                Expression::ExpressionList(l) => &l.expressions,
                _ => return false,
            };
            // An empty list compares its left side with nothing, which
            // `fits` then never judges
            !members.is_empty() && members.iter().all(|member| test(&list.left, member))
        }
        Expression::Between(between) => {
            test(&between.expr, &between.lower) && test(&between.expr, &between.upper)
        }
        _ => false,
    }
}

/// Whether a literal compares with a column of type `column` as it stands:
/// a value the comparison would first convert, such as text that names a
/// timestamp, may compare otherwise once the column is the table's
fn literal_fits(column: DataType, literal: &Expression) -> bool {
    matches!(
        (column, literal),
        (_, Expression::NullLiteral(_))
            | (DataType::Integer, Expression::IntegerLiteral(_))
            | (
                DataType::Float,
                Expression::FloatLiteral(_) | Expression::IntegerLiteral(_)
            )
            | (DataType::Text, Expression::StringLiteral(_))
            | (DataType::Boolean, Expression::BooleanLiteral(_))
    )
}

/// The table column `expr` names, unqualified or under the table's name
/// as `own` judges it
fn named_column<'e>(expr: &'e Expression, own: &impl Fn(&Identifier) -> bool) -> Option<&'e str> {
    match expr {
        Expression::Identifier(id) => Some(id.value_lower.as_str()),
        Expression::QualifiedIdentifier(q) if own(&q.qualifier) => {
            Some(q.name.value_lower.as_str())
        }
        _ => None,
    }
}

/// Whether `expr` names a column
fn is_column(expr: &Expression) -> bool {
    matches!(
        expr,
        Expression::Identifier(_) | Expression::QualifiedIdentifier(_)
    )
}

/// A column, a literal or a parameter
fn atom(expr: &Expression) -> bool {
    matches!(
        expr,
        Expression::Identifier(_)
            | Expression::QualifiedIdentifier(_)
            | Expression::IntegerLiteral(_)
            | Expression::FloatLiteral(_)
            | Expression::StringLiteral(_)
            | Expression::BooleanLiteral(_)
            | Expression::NullLiteral(_)
            | Expression::Parameter(_)
    )
}

/// How the statement's names read the subquery's columns: `given` by name or
/// under the subquery's name `derived`, and in GROUP BY, HAVING and ORDER BY
/// also its own select aliases
#[derive(Clone, Copy)]
struct Reads<'r, 'a> {
    given: &'r [Given<'a>],
    derived: Option<&'r str>,
    aliases: &'r [&'r str],
}

impl Reads<'_, '_> {
    /// `expr` with each name of a subquery column replaced by the column it
    /// reads; None for a name it does not give, a subquery or a window
    fn map(&self, expr: &Expression) -> Option<Expression> {
        let given = |name: &str| self.given.iter().find(|g| g.name == name);
        match expr {
            Expression::Identifier(id) => match given(&id.value_lower) {
                Some(g) => Some(g.read.clone()),
                None if self.aliases.contains(&id.value_lower.as_str()) => Some(expr.clone()),
                None => None,
            },
            Expression::QualifiedIdentifier(q) => (self.derived
                == Some(q.qualifier.value_lower.as_str()))
            .then(|| given(&q.name.value_lower))
            .flatten()
            .map(|g| g.read.clone()),
            Expression::Exists(_)
            | Expression::ScalarSubquery(_)
            | Expression::AllAny(_)
            | Expression::QuantifiedSet(_)
            | Expression::Window(_)
            | Expression::Column(_)
            | Expression::QualifiedStar(_)
            | Expression::TableSource(_)
            | Expression::JoinSource(_)
            | Expression::SubquerySource(_)
            | Expression::ValuesSource(_)
            | Expression::FunctionTableSource(_) => None,
            other => other
                .try_map_children(&mut |child| self.map(child).ok_or(()))
                .ok(),
        }
    }
}
