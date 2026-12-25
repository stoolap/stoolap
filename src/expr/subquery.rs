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

//! Whether an expression holds a subquery

use crate::parser::ast::Expression;

/// Check if an expression contains EXISTS or other subqueries that need processing
pub(crate) fn has_subqueries(expr: &Expression) -> bool {
    match expr {
        Expression::Exists(_) => true,
        Expression::ScalarSubquery(_) => true,
        Expression::AllAny(_) => true,
        Expression::Prefix(prefix) => has_subqueries(&prefix.right),
        Expression::Infix(infix) => has_subqueries(&infix.left) || has_subqueries(&infix.right),
        Expression::In(in_expr) => has_subqueries(&in_expr.left) || has_subqueries(&in_expr.right),
        Expression::Between(between) => {
            has_subqueries(&between.expr)
                || has_subqueries(&between.lower)
                || has_subqueries(&between.upper)
        }
        Expression::Aliased(aliased) => has_subqueries(&aliased.expression),
        Expression::FunctionCall(func) => {
            func.arguments.iter().any(has_subqueries)
                || func.filter.as_deref().is_some_and(has_subqueries)
                || func
                    .order_by
                    .iter()
                    .any(|order| has_subqueries(&order.expression))
        }
        Expression::Case(case) => {
            case.value.as_deref().is_some_and(has_subqueries)
                || case
                    .when_clauses
                    .iter()
                    .any(|w| has_subqueries(&w.condition) || has_subqueries(&w.then_result))
                || case.else_value.as_deref().is_some_and(has_subqueries)
        }
        Expression::Cast(cast) => has_subqueries(&cast.expr),
        Expression::Like(like) => {
            has_subqueries(&like.left)
                || has_subqueries(&like.pattern)
                || like.escape.as_deref().is_some_and(has_subqueries)
        }
        Expression::List(list) => list.elements.iter().any(has_subqueries),
        Expression::ExpressionList(list) => list.expressions.iter().any(has_subqueries),
        Expression::Window(window) => window
            .function
            .arguments
            .iter()
            .chain(window.function.filter.as_deref())
            .chain(window.function.order_by.iter().map(|o| &o.expression))
            .chain(window.partition_by.iter())
            .chain(window.order_by.iter().map(|o| &o.expression))
            .chain(window.frame_offsets())
            .any(has_subqueries),
        _ => false,
    }
}
