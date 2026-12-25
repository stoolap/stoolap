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

//! Expressions a statement evaluates once, over no row: compiled for that
//! one evaluation and kept nowhere, so they never enter a program cache

use crate::core::{Result, Row, Value};
use crate::executor::context::ExecutionContext;
use crate::expr::once::{evaluate_with, run};
use crate::expr::program::Program;
use crate::expr::vm::{ExecuteContext, SubqueryExecutor};
use crate::functions::{global_registry, FunctionRegistry};
use crate::parser::ast::Expression;

/// The value of `expr` over no row, with `ctx`'s parameters and transaction
pub(crate) fn evaluate_once(expr: &Expression, ctx: Option<&ExecutionContext>) -> Result<Value> {
    evaluate_once_in(expr, ctx, global_registry())
}

/// [`evaluate_once`] with the functions of `registry`
pub(crate) fn evaluate_once_in(
    expr: &Expression,
    ctx: Option<&ExecutionContext>,
    registry: &FunctionRegistry,
) -> Result<Value> {
    let (params, transaction_id) = run_of(ctx);
    evaluate_with(expr, registry, params, transaction_id)
}

/// The parameters and transaction `ctx` gives a run
fn run_of(ctx: Option<&ExecutionContext>) -> (&[Value], Option<u64>) {
    match ctx {
        Some(ctx) => (ctx.params(), ctx.transaction_id()),
        None => (&[], None),
    }
}

/// What [`evaluate_once`] does after compiling, the program's subqueries
/// answered by `blocks`
pub(crate) fn execute_once(
    program: &Program,
    ctx: Option<&ExecutionContext>,
    blocks: Option<&dyn SubqueryExecutor>,
) -> Result<Value> {
    let row = Row::new();
    run(program, &execute_context(&row, ctx, blocks))
}

/// The VM context for `row` with `ctx`'s parameters and transaction, its
/// subqueries answered by `blocks`
pub(crate) fn execute_context<'a>(
    row: &'a Row,
    ctx: Option<&'a ExecutionContext>,
    blocks: Option<&'a dyn SubqueryExecutor>,
) -> ExecuteContext<'a> {
    let (params, transaction_id) = run_of(ctx);
    ExecuteContext::new(row).with_run(params, transaction_id, blocks)
}

/// A column-free expression's value for pushdown, or None when it reads
/// columns, needs the transaction, or fails to evaluate. NOW() and RANDOM()
/// are evaluated: pushdown resolves them once per statement
pub(crate) fn try_eval_constant_expr_with_context(
    expr: &Expression,
    context: Option<&ExecutionContext>,
) -> Option<Value> {
    if contains_context_dependent_function(expr) {
        return None;
    }
    evaluate_once(expr, context).ok()
}

/// Whether `expr` calls CURRENT_TRANSACTION_ID, which reads the transaction
fn contains_context_dependent_function(expr: &Expression) -> bool {
    match expr {
        Expression::FunctionCall(func) => {
            func.function.eq_ignore_ascii_case("CURRENT_TRANSACTION_ID")
                || func
                    .arguments
                    .iter()
                    .any(contains_context_dependent_function)
        }
        Expression::Infix(infix) => {
            contains_context_dependent_function(&infix.left)
                || contains_context_dependent_function(&infix.right)
        }
        Expression::Prefix(prefix) => contains_context_dependent_function(&prefix.right),
        Expression::Cast(cast) => contains_context_dependent_function(&cast.expr),
        Expression::Case(case) => {
            case.value
                .as_ref()
                .is_some_and(|v| contains_context_dependent_function(v))
                || case.when_clauses.iter().any(|w| {
                    contains_context_dependent_function(&w.condition)
                        || contains_context_dependent_function(&w.then_result)
                })
                || case
                    .else_value
                    .as_ref()
                    .is_some_and(|v| contains_context_dependent_function(v))
        }
        Expression::Between(between) => {
            contains_context_dependent_function(&between.expr)
                || contains_context_dependent_function(&between.lower)
                || contains_context_dependent_function(&between.upper)
        }
        Expression::In(in_expr) => {
            contains_context_dependent_function(&in_expr.left)
                || contains_context_dependent_function(&in_expr.right)
        }
        Expression::Like(like) => {
            contains_context_dependent_function(&like.left)
                || contains_context_dependent_function(&like.pattern)
                || like
                    .escape
                    .as_ref()
                    .is_some_and(|e| contains_context_dependent_function(e))
        }
        Expression::List(list) => list
            .elements
            .iter()
            .any(contains_context_dependent_function),
        Expression::ExpressionList(list) => list
            .expressions
            .iter()
            .any(contains_context_dependent_function),
        Expression::Aliased(aliased) => contains_context_dependent_function(&aliased.expression),
        Expression::AllAny(all_any) => contains_context_dependent_function(&all_any.left),
        Expression::QuantifiedSet(quantified) => {
            contains_context_dependent_function(&quantified.left)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use crate::parser::ast::Statement;

    #[test]
    fn a_one_shot_evaluation_keeps_no_value_it_read() {
        let vector = crate::core::Value::vector(vec![1.0; 1024]);
        let crate::core::Value::Extension(bytes) = &vector else {
            panic!("a vector is an extension value");
        };
        let bytes = crate::common::CompactArc::clone(bytes);
        let ctx = crate::executor::context::ExecutionContextBuilder::new()
            .params(vec![vector].into_iter().collect())
            .build();
        let distance =
            super::evaluate_once(&expression("VEC_DISTANCE_L2($1, $1)"), Some(&ctx)).unwrap();
        assert_eq!(distance, crate::core::Value::Float(0.0));
        drop(ctx);
        assert_eq!(
            crate::common::CompactArc::strong_count(&bytes),
            1,
            "the evaluation still holds the parameter it read"
        );
    }

    /// The SELECT expression of `SELECT {text}`
    fn expression(text: &str) -> crate::parser::ast::Expression {
        match &crate::parser::parse_sql(&format!("SELECT {text}")).unwrap()[0] {
            Statement::Select(select) => select.columns[0].clone(),
            other => panic!("not a SELECT: {other:?}"),
        }
    }
}
