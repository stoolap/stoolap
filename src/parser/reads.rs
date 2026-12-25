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

//! What an expression reads: its column references, its operands, an
//! aggregate call, a subquery

use super::ast::Expression;
use crate::core::Result;

/// Each column reference an expression reads, a bare or a qualified name,
/// passed to `visit`, the parts past one it cannot read included; false as
/// `collect_column_names` says
pub(crate) fn visit_column_refs<'e>(
    expr: &'e Expression,
    visit: &mut dyn FnMut(&'e Expression),
) -> bool {
    visit_column_refs_outside(expr, &|_| false, visit)
}

/// `visit_column_refs` past every part `skip` takes, whose references are not visited
pub(crate) fn visit_column_refs_outside<'e>(
    expr: &'e Expression,
    skip: &dyn Fn(&Expression) -> bool,
    visit: &mut dyn FnMut(&'e Expression),
) -> bool {
    fn all<'e>(
        exprs: impl IntoIterator<Item = &'e Expression>,
        skip: &dyn Fn(&Expression) -> bool,
        visit: &mut dyn FnMut(&'e Expression),
    ) -> bool {
        exprs.into_iter().fold(true, |read, e| {
            visit_column_refs_outside(e, skip, visit) & read
        })
    }
    if skip(expr) {
        return true;
    }
    let one = |e: &'e Expression, visit: &mut dyn FnMut(&'e Expression)| {
        visit_column_refs_outside(e, skip, visit)
    };
    match expr {
        Expression::Identifier(_) | Expression::QualifiedIdentifier(_) => {
            visit(expr);
            true
        }
        Expression::IntegerLiteral(_)
        | Expression::FloatLiteral(_)
        | Expression::StringLiteral(_)
        | Expression::BooleanLiteral(_)
        | Expression::NullLiteral(_)
        | Expression::IntervalLiteral(_)
        | Expression::Parameter(_) => true,
        Expression::Prefix(p) => one(&p.right, visit),
        Expression::Infix(i) => all([&*i.left, &*i.right], skip, visit),
        Expression::List(l) => all(&l.elements, skip, visit),
        Expression::ExpressionList(l) => all(&l.expressions, skip, visit),
        Expression::In(i) => all([&*i.left, &*i.right], skip, visit),
        Expression::QuantifiedSet(q) => one(&q.left, visit),
        Expression::Between(b) => all([&*b.expr, &*b.lower, &*b.upper], skip, visit),
        Expression::Like(l) => all(
            [&*l.left, &*l.pattern]
                .into_iter()
                .chain(l.escape.as_deref()),
            skip,
            visit,
        ),
        Expression::Case(c) => all(
            c.value
                .as_deref()
                .into_iter()
                .chain(
                    c.when_clauses
                        .iter()
                        .flat_map(|w| [&w.condition, &w.then_result]),
                )
                .chain(c.else_value.as_deref()),
            skip,
            visit,
        ),
        Expression::Cast(c) => one(&c.expr, visit),
        Expression::FunctionCall(f) => all(
            f.arguments
                .iter()
                .filter(|a| !matches!(a, Expression::Star(_)))
                .chain(f.filter.as_deref())
                .chain(f.order_by.iter().map(|o| &o.expression)),
            skip,
            visit,
        ),
        Expression::Aliased(a) => one(&a.expression, visit),
        _ => false,
    }
}

/// Check if a function name is an aggregate function.
/// Uses the function registry to determine this.
#[inline]
pub fn is_aggregate_function(name: &str) -> bool {
    crate::functions::registry::global_registry().is_aggregate(name)
}

/// Check if an expression contains an aggregate function.
/// Used for detecting nested aggregates and determining query structure.
pub fn expression_contains_aggregate(expr: &Expression) -> bool {
    match expr {
        Expression::FunctionCall(func) => {
            if is_aggregate_function(&func.function) {
                return true;
            }
            // Check arguments recursively
            func.arguments.iter().any(expression_contains_aggregate)
        }
        Expression::Aliased(aliased) => expression_contains_aggregate(&aliased.expression),
        Expression::Infix(infix) => {
            expression_contains_aggregate(&infix.left)
                || expression_contains_aggregate(&infix.right)
        }
        Expression::Prefix(prefix) => expression_contains_aggregate(&prefix.right),
        Expression::Cast(cast) => expression_contains_aggregate(&cast.expr),
        Expression::QuantifiedSet(set) => expression_contains_aggregate(&set.left),
        Expression::In(in_expr) => {
            expression_contains_aggregate(&in_expr.left)
                || expression_contains_aggregate(&in_expr.right)
        }
        Expression::List(list) => list.elements.iter().any(expression_contains_aggregate),
        Expression::ExpressionList(list) => {
            list.expressions.iter().any(expression_contains_aggregate)
        }
        Expression::Between(between) => {
            expression_contains_aggregate(&between.expr)
                || expression_contains_aggregate(&between.lower)
                || expression_contains_aggregate(&between.upper)
        }
        Expression::Like(like) => {
            expression_contains_aggregate(&like.left)
                || expression_contains_aggregate(&like.pattern)
                || like
                    .escape
                    .as_deref()
                    .is_some_and(expression_contains_aggregate)
        }
        Expression::AllAny(all_any) => expression_contains_aggregate(&all_any.left),
        Expression::Case(case) => {
            if case
                .value
                .as_deref()
                .is_some_and(expression_contains_aggregate)
            {
                return true;
            }
            for when_clause in &case.when_clauses {
                if expression_contains_aggregate(&when_clause.condition)
                    || expression_contains_aggregate(&when_clause.then_result)
                {
                    return true;
                }
            }
            if let Some(ref else_val) = case.else_value
                && expression_contains_aggregate(else_val)
            {
                return true;
            }
            false
        }
        _ => false,
    }
}

/// Each direct operand of an expression, by the one children rule
pub(crate) fn for_each_child<'e>(
    expr: &'e Expression,
    f: &mut impl FnMut(&'e Expression) -> Result<()>,
) -> Result<()> {
    expr.try_for_each_child(f)
}

/// Whether `expr` holds a subquery anywhere in it
pub(crate) fn mentions_subquery(expr: &Expression) -> bool {
    match expr {
        Expression::ScalarSubquery(_) | Expression::Exists(_) | Expression::AllAny(_) => true,
        other => {
            let mut found = false;
            let _ = for_each_child(other, &mut |child| {
                found |= mentions_subquery(child);
                Ok(())
            });
            found
        }
    }
}
