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

//! What an ORDER BY key is bound to, and the form a set operation ordered
//! by a subquery takes

use super::ast::{
    Expression, GroupByClause, IntegerLiteral, QualifiedIdentifier, SelectStatement,
    StarExpression, SubqueryTableSource,
};
use super::expr_key::ExprKey;
use super::reads::mentions_subquery;
use crate::functions::FunctionRegistry;

/// Whether an ORDER BY `expr` of `stmt` sorts by a SELECT alias rather than
/// the input column of its name: a bare name the list gives to anything but
/// that column, which only the same bare name proves, or over a single
/// table also that name qualified. A qualified name or an expression always
/// reads the input, so a path that orders input rows can answer every item
/// this is false for
pub fn order_by_names_an_alias(expr: &Expression, stmt: &SelectStatement) -> bool {
    let Expression::Identifier(id) = expr else {
        return false;
    };
    let one_table = matches!(stmt.table_expr.as_deref(), Some(Expression::TableSource(_)));
    stmt.columns.iter().any(|item| match item {
        Expression::Aliased(aliased) if aliased.alias.value_lower == id.value_lower => {
            match &*aliased.expression {
                Expression::Identifier(column) => column.value_lower != id.value_lower,
                Expression::QualifiedIdentifier(column) => {
                    !one_table || column.name.value_lower != id.value_lower
                }
                _ => true,
            }
        }
        _ => false,
    })
}

/// What one ORDER BY item sorts by, bound once by one rule: a bare name a
/// SELECT alias over anything but that column carries sorts by the alias's
/// column, any other plain name by its input column, an ordinal by the
/// output column at that position
pub(crate) enum OrderKey<'e> {
    Ordinal(usize),
    Item(usize),
    Input(Option<&'e str>, &'e str),
    /// Anything else: read from a column that computes it, or evaluated
    Expression,
}

/// The binding of ORDER BY `expr` of `stmt`
pub(crate) fn bind_order_key<'e>(expr: &'e Expression, stmt: &SelectStatement) -> OrderKey<'e> {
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

/// Whether a qualified name reads the input of a query whose FROM is `from`:
/// one whose qualifier no entry shows is an enclosing query's column
pub(crate) fn reads_input(from: Option<&Expression>, qid: &QualifiedIdentifier) -> bool {
    from.is_some_and(|from| crate::parser::scope::from_shows(from, &qid.qualifier.value_lower))
}

/// A set operation whose ORDER BY holds a subquery, as the statement that
/// orders and limits its rows read as a derived table, whose columns the keys
/// read; any other statement as it is
pub(crate) fn set_operation_ordered(stmt: SelectStatement) -> SelectStatement {
    if stmt.set_operations.is_empty()
        || !stmt.distinct_on.is_empty()
        || !stmt
            .order_by
            .iter()
            .any(|ob| mentions_subquery(&ob.expression))
    {
        return stmt;
    }
    let mut rows = stmt;
    let mut order_by = std::mem::take(&mut rows.order_by);
    let registry = crate::functions::registry::global_registry();
    for ob in order_by.iter_mut() {
        if let Some(at) = set_operation_key_column(&ob.expression, &rows, registry) {
            ob.expression = Expression::IntegerLiteral(IntegerLiteral {
                token: rows.token.clone(),
                value: at as i64 + 1,
            });
        }
    }
    let limit = rows.limit.take();
    let offset = rows.offset.take();
    let with = rows.with.take();
    let param_count = std::mem::take(&mut rows.param_count);
    let prepared = rows.prepared.take();
    let token = rows.token.clone();
    SelectStatement {
        token: token.clone(),
        param_count,
        distinct: false,
        distinct_on: Vec::new(),
        columns: vec![Expression::Star(StarExpression {
            token: token.clone(),
        })],
        with,
        table_expr: Some(Box::new(Expression::SubquerySource(Box::new(
            SubqueryTableSource {
                token,
                subquery: Box::new(rows),
                alias: None,
                keeps_names: true,
            },
        )))),
        where_clause: None,
        group_by: GroupByClause::default(),
        having: None,
        window_defs: Vec::new(),
        order_by,
        limit,
        offset,
        set_operations: Vec::new(),
        prepared,
    }
}

/// The item of `stmt`'s first SELECT whose column its set operation's ORDER
/// BY `key` reads, the key being computed as that item; None for a name, a
/// position or a key no item computes
pub(crate) fn set_operation_key_column(
    key: &Expression,
    stmt: &SelectStatement,
    registry: &FunctionRegistry,
) -> Option<usize> {
    let star = stmt
        .columns
        .iter()
        .any(|c| matches!(c, Expression::Star(_) | Expression::QualifiedStar(_)));
    if star || !order_key_is_expression(key, stmt) {
        return None;
    }
    let key = ExprKey::of(key);
    stmt.columns
        .iter()
        .position(|item| set_operation_key_item(item, registry) && ExprKey::of(item) == key)
}

/// Whether a set operation's ORDER BY key that is `item` reads the item's
/// column: an aliased item or an aggregate call, as the rows name no other
pub(crate) fn set_operation_key_item(item: &Expression, registry: &FunctionRegistry) -> bool {
    match item {
        Expression::Aliased(_) => true,
        Expression::FunctionCall(f) => registry.is_aggregate(&f.function),
        _ => false,
    }
}
