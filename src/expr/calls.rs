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

//! Rules of a function call: the column name an aggregate takes, the
//! modifiers only an aggregate takes, the flags a GROUPING call reads

use crate::parser::ast::{Expression, FunctionCall};
use crate::parser::reads::is_aggregate_function;
use crate::parser::text::expression_to_string;

/// The name a derived table gives an aggregate column it leaves unaliased,
/// unless a TEXT literal in it would match a column of the other case
pub fn derived_aggregate_column_name(expr: &Expression) -> Option<String> {
    let Expression::FunctionCall(func) = expr else {
        return None;
    };
    if !is_aggregate_function(&func.function) || holds_text_literal(expr) {
        return None;
    }
    Some(expression_to_string(expr))
}

/// Whether a TEXT literal may sit anywhere in `expr`; a kind not walked here counts as holding one
fn holds_text_literal(expr: &Expression) -> bool {
    match expr {
        Expression::StringLiteral(_) => true,
        Expression::Identifier(_)
        | Expression::QualifiedIdentifier(_)
        | Expression::IntegerLiteral(_)
        | Expression::FloatLiteral(_)
        | Expression::BooleanLiteral(_)
        | Expression::NullLiteral(_)
        | Expression::IntervalLiteral(_)
        | Expression::Parameter(_)
        | Expression::Star(_) => false,
        Expression::FunctionCall(func) => {
            func.arguments.iter().any(holds_text_literal)
                || func.filter.as_deref().is_some_and(holds_text_literal)
                || func
                    .order_by
                    .iter()
                    .any(|o| holds_text_literal(&o.expression))
        }
        Expression::Infix(infix) => {
            holds_text_literal(&infix.left) || holds_text_literal(&infix.right)
        }
        Expression::Prefix(prefix) => holds_text_literal(&prefix.right),
        Expression::Cast(cast) => holds_text_literal(&cast.expr),
        Expression::Aliased(aliased) => holds_text_literal(&aliased.expression),
        Expression::Case(case) => {
            case.value.as_deref().is_some_and(holds_text_literal)
                || case
                    .when_clauses
                    .iter()
                    .any(|w| holds_text_literal(&w.condition) || holds_text_literal(&w.then_result))
                || case.else_value.as_deref().is_some_and(holds_text_literal)
        }
        Expression::Between(between) => {
            holds_text_literal(&between.expr)
                || holds_text_literal(&between.lower)
                || holds_text_literal(&between.upper)
        }
        Expression::In(in_expr) => {
            holds_text_literal(&in_expr.left) || holds_text_literal(&in_expr.right)
        }
        Expression::List(list) => list.elements.iter().any(holds_text_literal),
        Expression::ExpressionList(list) => list.expressions.iter().any(holds_text_literal),
        Expression::Like(like) => {
            holds_text_literal(&like.left)
                || holds_text_literal(&like.pattern)
                || like.escape.as_deref().is_some_and(holds_text_literal)
        }
        _ => true,
    }
}

/// The error of `call` written with DISTINCT, ORDER BY or FILTER to a
/// function `registry` holds no aggregate of: those modifiers shape the
/// rows an aggregate reads, and no other call reads rows
pub(crate) fn modifier_outside_aggregate(
    call: &FunctionCall,
    registry: &crate::functions::FunctionRegistry,
) -> Option<String> {
    let modifier = call.aggregate_modifier()?;
    (!registry.is_aggregate(&call.function)).then(|| {
        format!(
            "{modifier} is allowed only in an aggregate call, and {} is not an aggregate function",
            call.function.to_uppercase()
        )
    })
}

/// The one-argument GROUPING() calls whose flags `call` reads: itself, or
/// one per argument of a GROUPING() call of several, whose value is their
/// bits; any other call is itself
pub(crate) fn grouping_flag_calls(
    call: &FunctionCall,
) -> smallvec::SmallVec<[std::borrow::Cow<'_, FunctionCall>; 1]> {
    use std::borrow::Cow;
    if call.arguments.len() < 2 || !call.function.eq_ignore_ascii_case("GROUPING") {
        return smallvec::smallvec![Cow::Borrowed(call)];
    }
    (call.arguments.iter())
        .map(|arg| {
            Cow::Owned(FunctionCall {
                token: call.token.clone(),
                function: call.function.clone(),
                arguments: vec![arg.clone()],
                is_distinct: false,
                order_by: Vec::new(),
                filter: None,
            })
        })
        .collect()
}
