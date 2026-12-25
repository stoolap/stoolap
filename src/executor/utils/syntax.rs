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

use crate::common::{KeySet, SmartString};
use crate::core::Value;
use crate::parser::ast::{
    AliasedExpression, BetweenExpression, BooleanLiteral, CastExpression, Expression, FloatLiteral,
    FunctionCall, Identifier, InExpression, InfixExpression, InfixOperator, IntegerLiteral,
    LikeExpression, ListExpression, NullLiteral, PrefixExpression, QualifiedIdentifier,
    SelectStatement, StringLiteral,
};
use crate::parser::text::{name_text, written_call};
use crate::parser::token::{Position, Token, TokenType};

use super::{expression_to_string, item_spelled_name};

// ============================================================================
// Token Creation Utilities
// ============================================================================

/// Helper to create a dummy token for internal AST construction.
#[inline]
pub fn dummy_token(literal: &str, token_type: TokenType) -> Token {
    Token::new(token_type, literal, Position::default())
}

// ============================================================================
// Value-to-Expression Conversion
// ============================================================================

/// Convert a Value to an Expression for use in subquery result replacement
/// and other internal AST manipulation.
pub fn value_to_expression(v: &Value) -> Expression {
    match v {
        Value::Integer(i) => Expression::IntegerLiteral(IntegerLiteral {
            token: dummy_token(&i.to_string(), TokenType::Integer),
            value: *i,
        }),
        Value::Float(f) => Expression::FloatLiteral(FloatLiteral {
            token: dummy_token(&f.to_string(), TokenType::Float),
            value: *f,
        }),
        Value::Text(s) => Expression::StringLiteral(StringLiteral {
            token: dummy_token(&format!("'{}'", s), TokenType::String),
            value: s.as_str().into(),
            type_hint: None,
        }),
        Value::Boolean(b) => Expression::BooleanLiteral(BooleanLiteral {
            token: dummy_token(if *b { "TRUE" } else { "FALSE" }, TokenType::Keyword),
            value: *b,
        }),
        Value::Null(_) => Expression::NullLiteral(NullLiteral {
            token: dummy_token("NULL", TokenType::Keyword),
        }),
        // A timestamp keeps its type through the literal's hint, the way
        // TIMESTAMP '...' does when written
        Value::Timestamp(_) => Expression::StringLiteral(StringLiteral {
            token: dummy_token(&format!("TIMESTAMP '{}'", v), TokenType::String),
            value: v.to_string().into(),
            type_hint: Some("TIMESTAMP".into()),
        }),
        // JSON and a vector keep theirs through an explicit CAST; a hint
        // alone would read as the loose one the parser puts on any text
        // shaped like an object
        Value::Extension(_) => {
            let type_name = match v.data_type() {
                crate::core::DataType::Vector => "VECTOR",
                _ => "JSON",
            };
            Expression::Cast(CastExpression {
                token: dummy_token("CAST", TokenType::Keyword),
                expr: Box::new(Expression::StringLiteral(StringLiteral {
                    token: dummy_token(&format!("'{}'", v), TokenType::String),
                    value: v.to_string().into(),
                    type_hint: None,
                })),
                type_name: type_name.into(),
            })
        }
    }
}

// ============================================================================
// Expression Analysis Utilities
// ============================================================================

/// Check if an expression contains any Parameter nodes ($1, $2, etc.)
/// Parameterized queries cannot be semantically cached because the cache
/// stores results tied to specific parameter values, but the AST only
/// contains parameter indices, not values.
pub fn expression_has_parameters(expr: &Expression) -> bool {
    matches!(expr, Expression::Parameter(_))
        || expr
            .try_for_each_child(&mut |child| match expression_has_parameters(child) {
                true => Err(()),
                false => Ok(()),
            })
            .is_err()
}

// ============================================================================
// Predicate Manipulation Utilities
// ============================================================================

/// Flatten AND predicates into a list of individual predicates.
/// E.g., `a AND b AND c` becomes `[a, b, c]`.
pub fn flatten_and_predicates(expr: &Expression) -> Vec<Expression> {
    match expr {
        Expression::Infix(infix) if infix.operator.to_uppercase() == "AND" => {
            let mut result = flatten_and_predicates(&infix.left);
            result.extend(flatten_and_predicates(&infix.right));
            result
        }
        _ => vec![expr.clone()],
    }
}

/// Combine predicates with AND operator.
/// Returns None if the input is empty.
pub fn combine_predicates_with_and(preds: Vec<Expression>) -> Option<Expression> {
    let mut preds = preds.into_iter();
    let first = preds.next()?;
    let and = |pred| {
        let token = Token::new(TokenType::Keyword, "AND", Position::default());
        (token, SmartString::const_new("AND"), pred)
    };
    Some(InfixExpression::balanced_chain(first, preds.map(and)))
}

/// Extract all AND-ed conditions from an expression as references.
/// Similar to flatten_and_predicates but returns references.
pub fn extract_and_conditions(expr: &Expression) -> Vec<&Expression> {
    let mut conditions = Vec::new();

    fn collect<'a>(expr: &'a Expression, out: &mut Vec<&'a Expression>) {
        if let Expression::Infix(infix) = expr
            && matches!(infix.op_type, InfixOperator::And)
        {
            collect(&infix.left, out);
            collect(&infix.right, out);
            return;
        }
        out.push(expr);
    }

    collect(expr, &mut conditions);
    conditions
}

// ============================================================================
// Table Qualifier Utilities
// ============================================================================

/// Extract all table qualifiers (aliases) referenced in an expression.
/// Returns a set of lowercase table names/aliases.
pub fn collect_table_qualifiers(expr: &Expression) -> KeySet<String> {
    let mut qualifiers = KeySet::default();
    collect_table_qualifiers_impl(expr, &mut qualifiers);
    qualifiers
}

fn collect_table_qualifiers_impl(expr: &Expression, qualifiers: &mut KeySet<String>) {
    match expr {
        Expression::QualifiedIdentifier(qi) => {
            qualifiers.insert(qi.qualifier.value_lower.to_string());
        }
        Expression::Infix(infix) => {
            collect_table_qualifiers_impl(&infix.left, qualifiers);
            collect_table_qualifiers_impl(&infix.right, qualifiers);
        }
        Expression::Prefix(prefix) => {
            collect_table_qualifiers_impl(&prefix.right, qualifiers);
        }
        Expression::In(in_expr) => {
            collect_table_qualifiers_impl(&in_expr.left, qualifiers);
            match in_expr.right.as_ref() {
                Expression::ExpressionList(el) => {
                    for elem in &el.expressions {
                        collect_table_qualifiers_impl(elem, qualifiers);
                    }
                }
                Expression::List(list) => {
                    for elem in &list.elements {
                        collect_table_qualifiers_impl(elem, qualifiers);
                    }
                }
                other => {
                    collect_table_qualifiers_impl(other, qualifiers);
                }
            }
        }
        Expression::QuantifiedSet(quantified) => {
            collect_table_qualifiers_impl(&quantified.left, qualifiers);
        }
        Expression::AllAny(all_any) => {
            collect_table_qualifiers_impl(&all_any.left, qualifiers);
        }
        Expression::ExpressionList(el) => {
            for elem in &el.expressions {
                collect_table_qualifiers_impl(elem, qualifiers);
            }
        }
        Expression::List(list) => {
            for elem in &list.elements {
                collect_table_qualifiers_impl(elem, qualifiers);
            }
        }
        Expression::Between(between) => {
            collect_table_qualifiers_impl(&between.expr, qualifiers);
            collect_table_qualifiers_impl(&between.lower, qualifiers);
            collect_table_qualifiers_impl(&between.upper, qualifiers);
        }
        Expression::Like(like) => {
            collect_table_qualifiers_impl(&like.left, qualifiers);
            collect_table_qualifiers_impl(&like.pattern, qualifiers);
            if let Some(escape) = &like.escape {
                collect_table_qualifiers_impl(escape, qualifiers);
            }
        }
        Expression::FunctionCall(func) => {
            for arg in &func.arguments {
                collect_table_qualifiers_impl(arg, qualifiers);
            }
        }
        Expression::Aliased(aliased) => {
            collect_table_qualifiers_impl(&aliased.expression, qualifiers);
        }
        Expression::Cast(cast) => {
            collect_table_qualifiers_impl(&cast.expr, qualifiers);
        }
        Expression::Case(case) => {
            if let Some(ref val) = case.value {
                collect_table_qualifiers_impl(val, qualifiers);
            }
            for when in &case.when_clauses {
                collect_table_qualifiers_impl(&when.condition, qualifiers);
                collect_table_qualifiers_impl(&when.then_result, qualifiers);
            }
            if let Some(ref else_val) = case.else_value {
                collect_table_qualifiers_impl(else_val, qualifiers);
            }
        }
        _ => {}
    }
}

/// Collect the unqualified (bare) column names of an expression, lowercase,
/// through the same expressions `collect_table_qualifiers` reads
pub fn collect_unqualified_columns(expr: &Expression, columns: &mut KeySet<String>) {
    match expr {
        Expression::Identifier(id) => {
            columns.insert(id.value_lower.to_string());
        }
        Expression::Infix(infix) => {
            collect_unqualified_columns(&infix.left, columns);
            collect_unqualified_columns(&infix.right, columns);
        }
        Expression::Prefix(prefix) => {
            collect_unqualified_columns(&prefix.right, columns);
        }
        Expression::In(in_expr) => {
            collect_unqualified_columns(&in_expr.left, columns);
            match in_expr.right.as_ref() {
                Expression::ExpressionList(el) => {
                    for elem in &el.expressions {
                        collect_unqualified_columns(elem, columns);
                    }
                }
                Expression::List(list) => {
                    for elem in &list.elements {
                        collect_unqualified_columns(elem, columns);
                    }
                }
                other => {
                    collect_unqualified_columns(other, columns);
                }
            }
        }
        Expression::QuantifiedSet(quantified) => {
            collect_unqualified_columns(&quantified.left, columns);
        }
        Expression::AllAny(all_any) => {
            collect_unqualified_columns(&all_any.left, columns);
        }
        Expression::ExpressionList(el) => {
            for elem in &el.expressions {
                collect_unqualified_columns(elem, columns);
            }
        }
        Expression::List(list) => {
            for elem in &list.elements {
                collect_unqualified_columns(elem, columns);
            }
        }
        Expression::Between(between) => {
            collect_unqualified_columns(&between.expr, columns);
            collect_unqualified_columns(&between.lower, columns);
            collect_unqualified_columns(&between.upper, columns);
        }
        Expression::Like(like) => {
            collect_unqualified_columns(&like.left, columns);
            collect_unqualified_columns(&like.pattern, columns);
            if let Some(escape) = &like.escape {
                collect_unqualified_columns(escape, columns);
            }
        }
        Expression::FunctionCall(func) => {
            for arg in &func.arguments {
                collect_unqualified_columns(arg, columns);
            }
        }
        Expression::Aliased(aliased) => {
            collect_unqualified_columns(&aliased.expression, columns);
        }
        Expression::Cast(cast) => {
            collect_unqualified_columns(&cast.expr, columns);
        }
        Expression::Case(case) => {
            if let Some(ref val) = case.value {
                collect_unqualified_columns(val, columns);
            }
            for when in &case.when_clauses {
                collect_unqualified_columns(&when.condition, columns);
                collect_unqualified_columns(&when.then_result, columns);
            }
            if let Some(ref else_val) = case.else_value {
                collect_unqualified_columns(else_val, columns);
            }
        }
        _ => {}
    }
}

/// Get table alias from a table expression.
/// Returns the alias if specified, otherwise the table name.
pub fn get_table_alias_from_expr(expr: &Expression) -> Option<String> {
    match expr {
        Expression::TableSource(ts) => Some(
            ts.alias
                .as_ref()
                .map(|a| a.value.to_string())
                .unwrap_or_else(|| ts.name.value.to_string()),
        ),
        Expression::SubquerySource(ss) => ss.alias.as_ref().map(|a| a.value.to_string()),
        Expression::FunctionTableSource(fs) => Some(
            fs.alias
                .as_ref()
                .map(|a| a.value.to_string())
                .unwrap_or_else(|| fs.function.value.to_string()),
        ),
        Expression::ValuesSource(vs) => vs.alias.as_ref().map(|a| a.value.to_string()),
        _ => None,
    }
}

/// Strip table qualifier from an expression, replacing qualified identifiers
/// with unqualified ones. Used when pushing filters to individual table scans.
pub fn strip_table_qualifier(expr: &Expression, table_alias: &str) -> Expression {
    let alias_lower = table_alias.to_lowercase();

    match expr {
        Expression::QualifiedIdentifier(qi) if qi.qualifier.value_lower.as_str() == alias_lower => {
            // Convert to simple identifier
            Expression::Identifier(qi.name.clone())
        }
        Expression::Infix(infix) => Expression::Infix(InfixExpression::new(
            infix.token.clone(),
            Box::new(strip_table_qualifier(&infix.left, table_alias)),
            infix.operator.clone(),
            Box::new(strip_table_qualifier(&infix.right, table_alias)),
        )),
        Expression::Prefix(prefix) => Expression::Prefix(PrefixExpression::new(
            prefix.token.clone(),
            prefix.operator.clone(),
            Box::new(strip_table_qualifier(&prefix.right, table_alias)),
        )),
        Expression::In(in_expr) => {
            let new_left = strip_table_qualifier(&in_expr.left, table_alias);
            let new_right = match in_expr.right.as_ref() {
                Expression::List(list) => Expression::List(Box::new(ListExpression {
                    token: list.token.clone(),
                    elements: list
                        .elements
                        .iter()
                        .map(|e| strip_table_qualifier(e, table_alias))
                        .collect(),
                })),
                other => strip_table_qualifier(other, table_alias),
            };
            Expression::In(InExpression {
                token: in_expr.token.clone(),
                left: Box::new(new_left),
                right: Box::new(new_right),
                not: in_expr.not,
            })
        }
        Expression::QuantifiedSet(quantified) => {
            quantified.with_left(strip_table_qualifier(&quantified.left, table_alias))
        }
        Expression::Between(between) => Expression::Between(BetweenExpression {
            token: between.token.clone(),
            expr: Box::new(strip_table_qualifier(&between.expr, table_alias)),
            lower: Box::new(strip_table_qualifier(&between.lower, table_alias)),
            upper: Box::new(strip_table_qualifier(&between.upper, table_alias)),
            not: between.not,
        }),
        Expression::Like(like) => Expression::Like(LikeExpression {
            token: like.token.clone(),
            left: Box::new(strip_table_qualifier(&like.left, table_alias)),
            pattern: Box::new(strip_table_qualifier(&like.pattern, table_alias)),
            operator: like.operator.clone(),
            escape: like
                .escape
                .as_ref()
                .map(|e| Box::new(strip_table_qualifier(e, table_alias))),
        }),
        Expression::FunctionCall(func) => Expression::FunctionCall(Box::new(FunctionCall {
            token: func.token.clone(),
            function: func.function.clone(),
            arguments: func
                .arguments
                .iter()
                .map(|a| strip_table_qualifier(a, table_alias))
                .collect(),
            is_distinct: func.is_distinct,
            order_by: func.order_by.clone(),
            filter: func
                .filter
                .as_ref()
                .map(|f| Box::new(strip_table_qualifier(f, table_alias))),
        })),
        // Return unchanged for other expression types
        other => other.clone(),
    }
}

/// Add table qualifier to an expression, converting simple identifiers
/// to qualified ones. Used when applying filters post-join that were
/// originally stripped for pushdown.
pub fn add_table_qualifier(expr: &Expression, table_alias: &str) -> Expression {
    match expr {
        Expression::Identifier(id) => {
            // Convert to qualified identifier
            Expression::QualifiedIdentifier(QualifiedIdentifier {
                qualifier: Identifier::new(
                    Token::new(TokenType::Identifier, table_alias, Position::default()),
                    table_alias.to_string(),
                ),
                name: id.clone(),
            })
        }
        Expression::Infix(infix) => Expression::Infix(InfixExpression::new(
            infix.token.clone(),
            Box::new(add_table_qualifier(&infix.left, table_alias)),
            infix.operator.clone(),
            Box::new(add_table_qualifier(&infix.right, table_alias)),
        )),
        Expression::Prefix(prefix) => Expression::Prefix(PrefixExpression::new(
            prefix.token.clone(),
            prefix.operator.clone(),
            Box::new(add_table_qualifier(&prefix.right, table_alias)),
        )),
        Expression::In(in_expr) => {
            let new_left = add_table_qualifier(&in_expr.left, table_alias);
            let new_right = match in_expr.right.as_ref() {
                Expression::List(list) => Expression::List(Box::new(ListExpression {
                    token: list.token.clone(),
                    elements: list
                        .elements
                        .iter()
                        .map(|e| add_table_qualifier(e, table_alias))
                        .collect(),
                })),
                other => add_table_qualifier(other, table_alias),
            };
            Expression::In(InExpression {
                token: in_expr.token.clone(),
                left: Box::new(new_left),
                right: Box::new(new_right),
                not: in_expr.not,
            })
        }
        Expression::QuantifiedSet(quantified) => {
            quantified.with_left(add_table_qualifier(&quantified.left, table_alias))
        }
        Expression::Between(between) => Expression::Between(BetweenExpression {
            token: between.token.clone(),
            expr: Box::new(add_table_qualifier(&between.expr, table_alias)),
            lower: Box::new(add_table_qualifier(&between.lower, table_alias)),
            upper: Box::new(add_table_qualifier(&between.upper, table_alias)),
            not: between.not,
        }),
        Expression::Like(like) => Expression::Like(LikeExpression {
            token: like.token.clone(),
            left: Box::new(add_table_qualifier(&like.left, table_alias)),
            pattern: Box::new(add_table_qualifier(&like.pattern, table_alias)),
            operator: like.operator.clone(),
            escape: like
                .escape
                .as_ref()
                .map(|e| Box::new(add_table_qualifier(e, table_alias))),
        }),
        Expression::FunctionCall(func) => Expression::FunctionCall(Box::new(FunctionCall {
            token: func.token.clone(),
            function: func.function.clone(),
            arguments: func
                .arguments
                .iter()
                .map(|a| add_table_qualifier(a, table_alias))
                .collect(),
            is_distinct: func.is_distinct,
            order_by: func.order_by.clone(),
            filter: func
                .filter
                .as_ref()
                .map(|f| Box::new(add_table_qualifier(f, table_alias))),
        })),
        // Return unchanged for other expression types (literals, qualified identifiers, etc.)
        other => other.clone(),
    }
}

// ============================================================================
// Expression Display Utilities
// ============================================================================

/// A function call as a result column names it: `COUNT(DISTINCT g)`
pub fn function_call_to_string(func: &crate::parser::ast::FunctionCall) -> String {
    name_text(written_call(func))
}

/// The name a result column takes from its SELECT item on every path: its
/// alias, a column's own name, any other item as written
pub fn item_name(expr: &Expression) -> String {
    match item_spelled_name(expr) {
        Some(name) => name.to_string(),
        None => expression_to_string(expr),
    }
}

/// Whether `expr`, or a statement inside it, names an unquoted rowid, or the
/// row id slot a spelled one reads
pub(crate) fn expr_names_rowid(expr: &Expression) -> bool {
    let names = expr_names_rowid;
    let rowid = |name: &str| crate::core::is_rowid_name(name) || name == crate::core::ROWID_SLOT;
    match expr {
        Expression::Identifier(id) => !id.quoted && rowid(&id.value_lower),
        Expression::QualifiedIdentifier(q) => !q.name.quoted && rowid(&q.name.value_lower),
        Expression::ScalarSubquery(sq) => names_rowid(&sq.subquery),
        Expression::Exists(exists) => names_rowid(&exists.subquery),
        Expression::AllAny(all_any) => names(&all_any.left) || names_rowid(&all_any.subquery),
        Expression::SubquerySource(source) => names_rowid(&source.subquery),
        Expression::JoinSource(join) => {
            names(&join.left) || names(&join.right) || join.condition.as_deref().is_some_and(names)
        }
        Expression::ValuesSource(values) => values.rows.iter().flatten().any(names),
        Expression::FunctionTableSource(function) => function.arguments.iter().any(names),
        other => other
            .try_for_each_child(&mut |child| match names(child) {
                true => Err(()),
                false => Ok(()),
            })
            .is_err(),
    }
}

/// Whether `stmt`, or a statement inside it, names an unquoted rowid
pub(crate) fn names_rowid(stmt: &SelectStatement) -> bool {
    let names = expr_names_rowid;
    stmt.columns
        .iter()
        .chain(&stmt.distinct_on)
        .chain(stmt.table_expr.as_deref())
        .chain(stmt.where_clause.as_deref())
        .chain(&stmt.group_by.columns)
        .chain(stmt.having.as_deref())
        .chain(stmt.order_by.iter().map(|o| &o.expression))
        .chain(stmt.window_defs.iter().flat_map(|w| w.expressions()))
        .any(names)
        || stmt
            .with
            .iter()
            .flat_map(|w| &w.ctes)
            .any(|cte| names_rowid(&cte.query))
        || stmt.set_operations.iter().any(|op| names_rowid(&op.right))
}

/// `expr` with each unquoted rowid name outside its subqueries replaced by
/// what `spelled` gives for it
pub(crate) fn rowids_respelled(
    expr: &Expression,
    spelled: &mut dyn FnMut(&Expression) -> crate::core::Result<Option<Expression>>,
) -> crate::core::Result<Expression> {
    let name = match expr {
        Expression::Identifier(id) if !id.quoted => &id.value_lower,
        Expression::QualifiedIdentifier(q) if !q.name.quoted => &q.name.value_lower,
        other => return other.try_map_children(&mut |child| rowids_respelled(child, spelled)),
    };
    match crate::core::is_rowid_name(name) {
        true => Ok(spelled(expr)?.unwrap_or_else(|| expr.clone())),
        false => Ok(expr.clone()),
    }
}

/// `column` of the FROM entry named `table`, as a qualified reference, which
/// no SELECT alias and no literal can stand for
pub(crate) fn qualified_reference(table: &str, column: &str) -> Expression {
    let named = |name: &str| Identifier::new(dummy_token(name, TokenType::Identifier), name);
    Expression::QualifiedIdentifier(QualifiedIdentifier {
        qualifier: named(table),
        name: named(column),
    })
}

/// `item`, standing for the SELECT item `written`, under the name `written`
/// gives when `item`'s own would differ
pub fn named_as_written(item: Expression, written: &Expression) -> Expression {
    match written {
        Expression::Aliased(_) => item,
        _ if item == *written => item,
        _ => {
            let name = item_name(written);
            let token = dummy_token(&name, TokenType::Identifier);
            Expression::Aliased(AliasedExpression {
                token: token.clone(),
                expression: Box::new(item),
                alias: Identifier::new(token, name),
            })
        }
    }
}
