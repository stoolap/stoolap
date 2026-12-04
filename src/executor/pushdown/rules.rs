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

//! Pushdown Rule Implementations
//!
//! Each rule handles a specific type of expression and converts it to
//! a storage-layer expression when possible.

use crate::core::{Operator, Value};
use crate::executor::volatility::statement_constant;
use crate::functions::global_registry;
use crate::functions::scalar::vector::read_as_vector;
use crate::parser::ast::{self as ast, InfixOperator, PrefixOperator};
use crate::storage::expression::{
    AndExpr, BetweenExpr, ColumnPairExpr, ComparisonExpr, ComputedConditionExpr, ConstBoolExpr,
    Expression as StorageExpr, FunctionArg, FunctionExpr, InListExpr, LikeExpr, NotExpr,
    NullCheckExpr, OrExpr,
};
use std::sync::Arc;

use super::{registry, runs_ahead, PushdownContext, PushdownResult, PushdownRule};
use crate::common::SmartString;
use crate::executor::utils::{
    column_name_of, extract_column_name, extract_literal_value, flip_operator, infix_to_operator,
};

// =============================================================================
// Helper Functions
// =============================================================================

/// Extract a literal value with context (handles parameters and constant expressions)
fn extract_literal_with_ctx(expr: &ast::Expression, ctx: &PushdownContext<'_>) -> Option<Value> {
    // First try simple literal
    if let Some(value) = extract_literal_value(expr) {
        return Some(value);
    }

    // Try parameter reference
    if let ast::Expression::Parameter(param) = expr
        && let Some(exec_ctx) = ctx.exec_ctx
    {
        // Slots are 1-indexed
        return exec_ctx.params().get(param.index.checked_sub(1)?).cloned();
    }

    // A statement constant is frozen (NOW() - INTERVAL '24 hours'); a value that
    // reads the row or rolls per call is not (WHERE x = "y" || '', id < RANDOM() * 20)
    if !statement_constant(expr, global_registry()) {
        return None;
    }
    #[cfg(feature = "test-failpoints")]
    if matches!(expr, ast::Expression::Infix(_) | ast::Expression::Prefix(_))
        || matches!(expr, ast::Expression::FunctionCall(fc) if fc.arguments.is_empty())
    {
        crate::test_failpoints::general_path_reached(
            crate::test_failpoints::GeneralPath::PushdownConstant,
        );
    }
    match expr {
        ast::Expression::Infix(_) | ast::Expression::Prefix(_) => {
            crate::executor::expression::try_eval_constant_expr_with_context(expr, ctx.exec_ctx)
        }
        ast::Expression::FunctionCall(fc) if fc.arguments.is_empty() => {
            crate::executor::expression::try_eval_constant_expr_with_context(expr, ctx.exec_ctx)
        }
        _ => None,
    }
}

/// Extract column and value from a comparison (handles both col op val and val op col)
/// Returns None if column doesn't exist in schema (forces fallback to memory filter which errors)
fn extract_comparison_parts(
    left: &ast::Expression,
    right: &ast::Expression,
    ctx: &PushdownContext<'_>,
) -> Option<(SmartString, Value, bool)> {
    // Try column on left, value on right
    if let Some(column) = column_name_of(left)
        && ctx.has_column(column)
        && let Some(value) = extract_literal_with_ctx(right, ctx)
    {
        let coerced = ctx.coerce_to_column_type(column, value)?;
        return Some((column.clone(), coerced, false)); // false = not flipped
    }

    // Try value on left, column on right (will need to flip operator)
    if let Some(column) = column_name_of(right)
        && ctx.has_column(column)
        && let Some(value) = extract_literal_with_ctx(left, ctx)
    {
        let coerced = ctx.coerce_to_column_type(column, value)?;
        return Some((column.clone(), coerced, true)); // true = flipped
    }

    None
}

/// Extract values from an IN list
fn extract_in_list_values(expr: &ast::Expression, ctx: &PushdownContext<'_>) -> Option<Vec<Value>> {
    match expr {
        ast::Expression::ExpressionList(list) => list
            .expressions
            .iter()
            .map(|e| extract_literal_with_ctx(e, ctx))
            .collect(),
        ast::Expression::List(list) => list
            .elements
            .iter()
            .map(|e| extract_literal_with_ctx(e, ctx))
            .collect(),
        // Subquery - cannot push down
        ast::Expression::ScalarSubquery(_) => None,
        // Single value
        _ => extract_literal_with_ctx(expr, ctx).map(|v| vec![v]),
    }
}

// =============================================================================
// Comparison Rule: col = val, col > val, etc.
// =============================================================================

pub struct ComparisonRule;

impl PushdownRule for ComparisonRule {
    fn try_convert(&self, expr: &ast::Expression, ctx: &PushdownContext<'_>) -> PushdownResult {
        let infix = match expr {
            ast::Expression::Infix(i) => i,
            _ => return PushdownResult::NotApplicable,
        };

        // Check if this is a comparison operator
        let base_op = match infix_to_operator(infix.op_type) {
            Some(op) => op,
            None => return PushdownResult::NotApplicable,
        };

        // Extract column and value
        // If extraction fails, return NotApplicable so FunctionRule can try
        let (column, value, flipped) =
            match extract_comparison_parts(&infix.left, &infix.right, ctx) {
                Some(parts) => parts,
                None => return PushdownResult::NotApplicable,
            };

        let operator = if flipped {
            flip_operator(base_op)
        } else {
            base_op
        };

        let mut expr = ComparisonExpr::new(column, operator, value);
        expr.prepare_for_schema(ctx.schema);
        PushdownResult::Converted(Box::new(expr))
    }
}

// =============================================================================
// Column Pair Rule: col op col, two unqualified columns of the table
// =============================================================================

pub struct ColumnPairRule;

impl PushdownRule for ColumnPairRule {
    fn try_convert(&self, expr: &ast::Expression, ctx: &PushdownContext<'_>) -> PushdownResult {
        let ast::Expression::Infix(infix) = expr else {
            return PushdownResult::NotApplicable;
        };
        let Some(operator) = infix_to_operator(infix.op_type) else {
            return PushdownResult::NotApplicable;
        };
        // A qualified name may be another table's in a join
        fn column<'e>(side: &'e ast::Expression, ctx: &PushdownContext<'_>) -> Option<&'e str> {
            match side {
                ast::Expression::Identifier(id) => Some(id.value.as_str()),
                ast::Expression::Column(column) => Some(column.name.value.as_str()),
                _ => None,
            }
            .filter(|name| ctx.has_column(name))
        }
        let (Some(left), Some(right)) = (column(&infix.left, ctx), column(&infix.right, ctx))
        else {
            return PushdownResult::NotApplicable;
        };
        match ColumnPairExpr::new(left, operator, right) {
            Some(mut pair) => {
                pair.prepare_for_schema(ctx.schema);
                PushdownResult::Converted(Box::new(pair))
            }
            None => PushdownResult::NotApplicable,
        }
    }
}

// =============================================================================
// Computed Comparison Rule: arithmetic over columns compared, c * a > 100
// =============================================================================

pub struct ComputedComparisonRule;

impl PushdownRule for ComputedComparisonRule {
    fn try_convert(&self, expr: &ast::Expression, ctx: &PushdownContext<'_>) -> PushdownResult {
        use crate::executor::expression::{ArgumentProgram, CompileContext, ExprCompiler, Program};
        let ast::Expression::Infix(infix) = expr else {
            return PushdownResult::NotApplicable;
        };
        if !ctx.computed || infix_to_operator(infix.op_type).is_none() {
            return PushdownResult::NotApplicable;
        }
        let (Some(left), Some(right)) =
            (arithmetic(&infix.left, ctx), arithmetic(&infix.right, ctx))
        else {
            return PushdownResult::NotApplicable;
        };
        if !(left || right) {
            return PushdownResult::NotApplicable;
        }
        let names = ctx.schema.column_names_arc();
        let Some(columns) = crate::executor::planned_aggregate::named_columns(expr, &names) else {
            return PushdownResult::NotApplicable;
        };
        // The program reads column `k` of a row holding the named columns alone
        let compile = || {
            let named: Vec<String> = columns.iter().map(|&at| names[at].clone()).collect();
            let compile = CompileContext::new(&named, global_registry());
            let program = ExprCompiler::new(&compile).compile(expr).ok()?;
            Some(crate::common::CompactArc::new(program))
        };
        let program = match ctx.held {
            Some(held) => super::held_program(held, expr, compile),
            None => compile(),
        };
        let Some(program) = program else {
            return PushdownResult::NotApplicable;
        };
        let params = ctx
            .exec_ctx
            .map(|c| c.params().to_vec())
            .unwrap_or_default();
        let program = Program::bound(program, &params);
        let names = (columns.iter())
            .map(|&at| SmartString::from(names[at].as_str()))
            .collect();
        let program = ArgumentProgram::new(program, columns, params, Default::default());
        let mut condition = ComputedConditionExpr::new(Arc::new(program), names);
        condition.prepare_for_schema(ctx.schema);
        PushdownResult::Converted(Box::new(condition))
    }
}

/// Whether `expr` is arithmetic over unqualified INTEGER and FLOAT columns
/// of the table, numbers and a run's parameters that hold numbers:
/// Some(true) when it holds an operator, Some(false) for one such operand
/// alone, None otherwise
fn arithmetic(expr: &ast::Expression, ctx: &PushdownContext<'_>) -> Option<bool> {
    use crate::core::DataType;
    let number = |name: &str| {
        matches!(
            ctx.column_type(name),
            Some(DataType::Integer | DataType::Float)
        )
    };
    match expr {
        ast::Expression::Identifier(id) => number(&id.value).then_some(false),
        ast::Expression::IntegerLiteral(_) | ast::Expression::FloatLiteral(_) => Some(false),
        // A parameter is taken as the number it holds would be written
        ast::Expression::Parameter(param) => {
            let params = ctx.exec_ctx?.params();
            let value = params.get(param.index.checked_sub(1)?)?;
            matches!(value, Value::Integer(_) | Value::Float(_)).then_some(false)
        }
        ast::Expression::Prefix(prefix) if prefix.op_type == PrefixOperator::Negate => {
            arithmetic(&prefix.right, ctx).map(|_| true)
        }
        ast::Expression::Infix(infix)
            if matches!(
                infix.op_type,
                InfixOperator::Add
                    | InfixOperator::Subtract
                    | InfixOperator::Multiply
                    | InfixOperator::Divide
                    | InfixOperator::Modulo
            ) =>
        {
            (arithmetic(&infix.left, ctx).is_some() && arithmetic(&infix.right, ctx).is_some())
                .then_some(true)
        }
        _ => None,
    }
}

// =============================================================================
// Quantified Rule: col op ANY / ALL (members) as col op bound
// =============================================================================

pub struct QuantifiedSetRule;

impl PushdownRule for QuantifiedSetRule {
    fn try_convert(&self, expr: &ast::Expression, ctx: &PushdownContext<'_>) -> PushdownResult {
        use crate::executor::expression::QuantifiedMembers;
        let ast::Expression::QuantifiedSet(quantified) = expr else {
            return PushdownResult::NotApplicable;
        };
        // With a NULL member a FALSE comparison is UNKNOWN, which NOT reads otherwise
        if quantified.has_null {
            return PushdownResult::CannotPush;
        }
        let Some(column) = column_name_of(&quantified.left) else {
            return PushdownResult::CannotPush;
        };
        let Some(op) = QuantifiedMembers::operator(&quantified.operator) else {
            return PushdownResult::CannotPush;
        };
        match quantified_filter(column.clone(), op, quantified.all, &quantified.members, ctx) {
            Some(filter) => PushdownResult::Converted(filter),
            None => PushdownResult::CannotPush,
        }
    }
}

/// `column op ANY|ALL (members)`, the members holding no NULL, as the scan
/// takes it: `column op bound` over a number column; None when it cannot
pub(crate) fn quantified_filter(
    column: SmartString,
    op: crate::executor::expression::CompareOp,
    all: bool,
    members: &[Value],
    ctx: &PushdownContext<'_>,
) -> Option<Box<dyn StorageExpr>> {
    use crate::executor::expression::{CompareOp, QuantifiedMembers};
    // Only a number column orders as the bound does; a NaN fails both here and in storage
    let column_type = ctx.column_type(&column);
    if !matches!(
        column_type,
        Some(crate::core::DataType::Integer | crate::core::DataType::Float)
    ) {
        return None;
    }
    let bound = QuantifiedMembers::bound(op, all, members)?;
    let bound = super::coerce_constant(column_type, bound)?;
    let operator = match op {
        CompareOp::Lt => Operator::Lt,
        CompareOp::Le => Operator::Lte,
        CompareOp::Gt => Operator::Gt,
        CompareOp::Ge => Operator::Gte,
        CompareOp::Eq | CompareOp::Ne => return None,
    };
    let mut comparison = ComparisonExpr::new(column, operator, bound);
    comparison.prepare_for_schema(ctx.schema);
    Some(Box::new(comparison))
}

// =============================================================================
// Logical AND Rule: a AND b
// =============================================================================

pub struct LogicalAndRule;

impl PushdownRule for LogicalAndRule {
    fn try_convert(&self, expr: &ast::Expression, ctx: &PushdownContext<'_>) -> PushdownResult {
        let infix = match expr {
            ast::Expression::Infix(i) if i.op_type == InfixOperator::And => i,
            _ => return PushdownResult::NotApplicable,
        };

        // For AND: try both sides, combine what we can push
        let (left_pushable, left_needs_mem) = registry().try_pushdown_with_ctx(&infix.left, ctx);
        let (right_pushable, right_needs_mem) = registry().try_pushdown_with_ctx(&infix.right, ctx);

        let needs_memory_filter = left_needs_mem || right_needs_mem;

        let left_whole = left_pushable.is_some() && !left_needs_mem;
        let right_pushable = right_pushable.filter(|right| runs_ahead(&**right, left_whole));

        match (left_pushable, right_pushable) {
            (Some(mut left), Some(mut right)) => {
                // Both sides pushable - combine with AND
                left.prepare_for_schema(ctx.schema);
                right.prepare_for_schema(ctx.schema);
                let and_expr = match left.can_fail() || right.can_fail() {
                    true => AndExpr::new(failing_last(vec![left, right])),
                    false => AndExpr::new(vec![left, right]),
                };
                if needs_memory_filter {
                    // We pushed both sides but one or both had partial pushdown
                    PushdownResult::Partial(Box::new(and_expr))
                } else {
                    // Fully pushed
                    PushdownResult::Converted(Box::new(and_expr))
                }
            }
            (Some(expr), None) | (None, Some(expr)) => {
                // Only one side pushable - partial pushdown (definitely needs memory filter)
                PushdownResult::Partial(expr)
            }
            (None, None) => {
                // Neither side pushable - need full memory filter
                PushdownResult::CannotPush
            }
        }
    }
}

/// The conjuncts of `operands`, the ANDs among them opened, those that can
/// raise an error after those that cannot, each kept in its order: storage
/// asks one that can fail only of a row every one that cannot has passed
fn failing_last(operands: Vec<Box<dyn StorageExpr>>) -> Vec<Box<dyn StorageExpr>> {
    let mut conjuncts = Vec::with_capacity(operands.len());
    for operand in operands {
        match operand.get_and_operands() {
            Some(children) => conjuncts.extend(children.iter().map(|child| child.clone_box())),
            None => conjuncts.push(operand),
        }
    }
    conjuncts.sort_by_key(|conjunct| conjunct.can_fail());
    conjuncts
}

// =============================================================================
// Logical OR Rule: a OR b
// =============================================================================

pub struct LogicalOrRule;

impl PushdownRule for LogicalOrRule {
    fn try_convert(&self, expr: &ast::Expression, ctx: &PushdownContext<'_>) -> PushdownResult {
        let infix = match expr {
            ast::Expression::Infix(i) if i.op_type == InfixOperator::Or => i,
            _ => return PushdownResult::NotApplicable,
        };

        // For OR: can only push if BOTH sides are fully pushable
        // (partial pushdown of OR would change semantics)
        let left = registry().convert_expr_exact(&infix.left, ctx);
        let right = registry().convert_expr_exact(&infix.right, ctx);

        match (left, right) {
            (Some(mut l), Some(mut r)) => {
                l.prepare_for_schema(ctx.schema);
                r.prepare_for_schema(ctx.schema);
                PushdownResult::Converted(Box::new(OrExpr::new(vec![l, r])))
            }
            _ => PushdownResult::CannotPush,
        }
    }
}

// =============================================================================
// Logical NOT Rule: NOT a
// =============================================================================

pub struct LogicalNotRule;

impl PushdownRule for LogicalNotRule {
    fn try_convert(&self, expr: &ast::Expression, ctx: &PushdownContext<'_>) -> PushdownResult {
        let prefix = match expr {
            ast::Expression::Prefix(p) if p.op_type == PrefixOperator::Not => p,
            _ => return PushdownResult::NotApplicable,
        };

        // NOT requires the inner expression to be fully pushable
        match registry().convert_expr_exact(&prefix.right, ctx) {
            Some(inner) if inner.hides_unknown() => PushdownResult::CannotPush,
            Some(mut inner) => {
                inner.prepare_for_schema(ctx.schema);
                PushdownResult::Converted(Box::new(NotExpr::new(inner)))
            }
            None => PushdownResult::CannotPush,
        }
    }
}

// =============================================================================
// Logical XOR Rule: a XOR b
// =============================================================================

pub struct LogicalXorRule;

impl PushdownRule for LogicalXorRule {
    fn try_convert(&self, expr: &ast::Expression, ctx: &PushdownContext<'_>) -> PushdownResult {
        let infix = match expr {
            ast::Expression::Infix(i) if i.op_type == InfixOperator::Xor => i,
            _ => return PushdownResult::NotApplicable,
        };

        // XOR is equivalent to: (A AND NOT B) OR (NOT A AND B)
        let left = registry().convert_expr_exact(&infix.left, ctx);
        let right = registry().convert_expr_exact(&infix.right, ctx);

        match (left, right) {
            (Some(l), Some(r)) if l.hides_unknown() || r.hides_unknown() => {
                PushdownResult::CannotPush
            }
            (Some(mut l1), Some(mut r1)) => {
                l1.prepare_for_schema(ctx.schema);
                r1.prepare_for_schema(ctx.schema);
                // Each operand converted once, so both places carry the same value
                let l2 = l1.clone();
                let r2 = r1.clone();

                // (left AND NOT right) OR (NOT left AND right)
                let left_and_not_right = AndExpr::new(vec![l1, Box::new(NotExpr::new(r1))]);
                let not_left_and_right = AndExpr::new(vec![Box::new(NotExpr::new(l2)), r2]);
                PushdownResult::Converted(Box::new(OrExpr::new(vec![
                    Box::new(left_and_not_right),
                    Box::new(not_left_and_right),
                ])))
            }
            _ => PushdownResult::CannotPush,
        }
    }
}

// =============================================================================
// BETWEEN Rule: col BETWEEN a AND b
// =============================================================================

pub struct BetweenRule;

impl PushdownRule for BetweenRule {
    fn try_convert(&self, expr: &ast::Expression, ctx: &PushdownContext<'_>) -> PushdownResult {
        let between = match expr {
            ast::Expression::Between(b) => b,
            _ => return PushdownResult::NotApplicable,
        };

        let column = match extract_column_name(&between.expr) {
            Some(c) => c,
            None => return PushdownResult::CannotPush,
        };

        // Validate column exists in schema
        if !ctx.has_column(&column) {
            return PushdownResult::CannotPush;
        }

        let lower = match extract_literal_with_ctx(&between.lower, ctx)
            .and_then(|v| ctx.coerce_to_column_type(&column, v))
        {
            Some(v) => v,
            None => return PushdownResult::CannotPush,
        };

        let upper = match extract_literal_with_ctx(&between.upper, ctx)
            .and_then(|v| ctx.coerce_to_column_type(&column, v))
        {
            Some(v) => v,
            None => return PushdownResult::CannotPush,
        };
        // A NULL bound leaves the other bound to decide, which the storage
        // between does not follow under NOT
        if lower.is_null() || upper.is_null() {
            return PushdownResult::CannotPush;
        }

        let mut expr = if between.not {
            BetweenExpr::not_between(column, lower, upper)
        } else {
            BetweenExpr::new(column, lower, upper)
        };
        expr.prepare_for_schema(ctx.schema);
        PushdownResult::Converted(Box::new(expr))
    }
}

// =============================================================================
// IN List Rule: col IN (a, b, c)
// =============================================================================

pub struct InListRule;

impl PushdownRule for InListRule {
    fn try_convert(&self, expr: &ast::Expression, ctx: &PushdownContext<'_>) -> PushdownResult {
        let in_expr = match expr {
            ast::Expression::In(i) => i,
            _ => return PushdownResult::NotApplicable,
        };

        let column = match extract_column_name(&in_expr.left) {
            Some(c) => c,
            None => return PushdownResult::CannotPush,
        };

        // Validate column exists in schema
        if !ctx.has_column(&column) {
            return PushdownResult::CannotPush;
        }

        let values = match extract_in_list_values(&in_expr.right, ctx) {
            Some(v) if !v.is_empty() => v,
            _ => return PushdownResult::CannotPush,
        };

        match in_list_filter(column, values, in_expr.not, ctx) {
            Some(filter) => PushdownResult::Converted(Box::new(filter)),
            None => PushdownResult::CannotPush,
        }
    }
}

/// `column [NOT] IN (values)` as the scan takes it, each value read as the
/// column's type; None when one cannot be
pub(crate) fn in_list_filter(
    column: String,
    values: impl IntoIterator<Item = Value>,
    not: bool,
    ctx: &PushdownContext<'_>,
) -> Option<InListExpr> {
    // Coerce values to column type
    let coerced_values: Vec<Value> = values
        .into_iter()
        .map(|v| ctx.coerce_to_column_type(&column, v))
        .collect::<Option<_>>()?;

    let mut expr = if not {
        InListExpr::not_in(column, coerced_values)
    } else {
        InListExpr::new(column, coerced_values)
    };
    expr.prepare_for_schema(ctx.schema);
    Some(expr)
}

// =============================================================================
// LIKE Rule: col LIKE pattern
// =============================================================================

pub struct LikeRule;

impl PushdownRule for LikeRule {
    fn try_convert(&self, expr: &ast::Expression, ctx: &PushdownContext<'_>) -> PushdownResult {
        // Handle both ast::Like and Infix LIKE/ILIKE
        match expr {
            ast::Expression::Like(like) => self.convert_like_expr(like, ctx),
            ast::Expression::Infix(infix) => self.convert_infix_like(infix, ctx),
            _ => PushdownResult::NotApplicable,
        }
    }
}

impl LikeRule {
    fn convert_like_expr(
        &self,
        like: &ast::LikeExpression,
        ctx: &PushdownContext<'_>,
    ) -> PushdownResult {
        // Parse operator to determine type
        let op_upper = like.operator.to_uppercase();

        // GLOB and REGEXP use different pattern matching semantics than LIKE
        // They must be evaluated in memory by the expression VM
        if op_upper.contains("GLOB") || op_upper.contains("REGEXP") || op_upper.contains("RLIKE") {
            return PushdownResult::CannotPush;
        }

        // ESCAPE clause requires special processing not supported in pushdown
        if like.escape.is_some() {
            return PushdownResult::CannotPush;
        }

        let Some(column) = extract_column_name(&like.left) else {
            return PushdownResult::CannotPush;
        };

        // Validate column exists in schema
        if !ctx.has_column(&column) {
            return PushdownResult::CannotPush;
        }

        let Some(pattern) = extract_pattern(&like.pattern, ctx) else {
            return PushdownResult::CannotPush;
        };

        let is_not = op_upper.contains("NOT");
        let is_ilike = op_upper.contains("ILIKE");

        let mut expr = match (is_not, is_ilike) {
            (true, true) => LikeExpr::not_ilike(column, pattern),
            (true, false) => LikeExpr::not_like(column, pattern),
            (false, true) => LikeExpr::new_ilike(column, pattern),
            (false, false) => LikeExpr::new(column, pattern),
        };
        expr.prepare_for_schema(ctx.schema);
        PushdownResult::Converted(Box::new(expr))
    }

    fn convert_infix_like(
        &self,
        infix: &ast::InfixExpression,
        ctx: &PushdownContext<'_>,
    ) -> PushdownResult {
        // Check operator type FIRST - must be a LIKE operator
        // This is critical: we must return NotApplicable for non-LIKE operators
        // so that ComparisonRule gets a chance to handle them
        let is_like_op = matches!(
            infix.op_type,
            InfixOperator::Like
                | InfixOperator::ILike
                | InfixOperator::NotLike
                | InfixOperator::NotILike
        );
        if !is_like_op {
            return PushdownResult::NotApplicable;
        }

        let Some(column) = extract_column_name(&infix.left) else {
            return PushdownResult::CannotPush;
        };

        // Validate column exists in schema
        if !ctx.has_column(&column) {
            return PushdownResult::CannotPush;
        }

        let pattern = match extract_pattern(&infix.right, ctx) {
            Some(p) => p,
            None => return PushdownResult::CannotPush,
        };

        let (is_ilike, is_not) = match infix.op_type {
            InfixOperator::Like => (false, false),
            InfixOperator::ILike => (true, false),
            InfixOperator::NotLike => (false, true),
            InfixOperator::NotILike => (true, true),
            _ => return PushdownResult::NotApplicable, // Should never reach here due to check above
        };

        let mut like_expr = if is_ilike {
            LikeExpr::new_ilike(column, pattern)
        } else {
            LikeExpr::new(column, pattern)
        };
        like_expr.prepare_for_schema(ctx.schema);

        if is_not {
            PushdownResult::Converted(Box::new(NotExpr::new(Box::new(like_expr))))
        } else {
            PushdownResult::Converted(Box::new(like_expr))
        }
    }
}

/// A pattern known for the statement, a literal, a parameter or a constant,
/// read as its text form; None for a NULL or a pattern read per row, which
/// stays in memory
fn extract_pattern(expr: &ast::Expression, ctx: &PushdownContext<'_>) -> Option<String> {
    extract_literal_with_ctx(expr, ctx)?.as_string()
}

// =============================================================================
// NULL Check Rule: col IS NULL, col IS NOT NULL
// =============================================================================

pub struct NullCheckRule;

impl PushdownRule for NullCheckRule {
    fn try_convert(&self, expr: &ast::Expression, ctx: &PushdownContext<'_>) -> PushdownResult {
        let infix = match expr {
            ast::Expression::Infix(i) => i,
            _ => return PushdownResult::NotApplicable,
        };

        match infix.op_type {
            InfixOperator::Is | InfixOperator::IsNot => {
                // Check if right side is NULL
                if !matches!(&*infix.right, ast::Expression::NullLiteral(_)) {
                    return PushdownResult::NotApplicable;
                }

                let column = match extract_column_name(&infix.left) {
                    Some(c) => c,
                    None => return PushdownResult::CannotPush,
                };

                // Validate column exists in schema - unknown columns must fall through
                // to memory filter where the expression compiler will properly error
                if !ctx.has_column(&column) {
                    return PushdownResult::CannotPush;
                }

                let mut expr = if infix.op_type == InfixOperator::IsNot {
                    NullCheckExpr::is_not_null(column)
                } else {
                    NullCheckExpr::is_null(column)
                };
                expr.prepare_for_schema(ctx.schema);
                PushdownResult::Converted(Box::new(expr))
            }
            _ => PushdownResult::NotApplicable,
        }
    }
}

// =============================================================================
// Boolean Check Rule: col IS TRUE, col IS FALSE, col IS NOT TRUE, etc.
// =============================================================================

pub struct BooleanCheckRule;

impl PushdownRule for BooleanCheckRule {
    fn try_convert(&self, expr: &ast::Expression, ctx: &PushdownContext<'_>) -> PushdownResult {
        let infix = match expr {
            ast::Expression::Infix(i) => i,
            _ => return PushdownResult::NotApplicable,
        };

        match infix.op_type {
            InfixOperator::Is => {
                // IS TRUE or IS FALSE
                let bool_val = match &*infix.right {
                    ast::Expression::BooleanLiteral(b) => b.value,
                    _ => return PushdownResult::NotApplicable,
                };

                let column = match column_name_of(&infix.left) {
                    Some(c) => c,
                    None => return PushdownResult::CannotPush,
                };

                // Validate column exists in schema
                if !ctx.has_column(column) {
                    return PushdownResult::CannotPush;
                }

                let mut expr = ComparisonExpr::eq(column.clone(), Value::Boolean(bool_val));
                expr.prepare_for_schema(ctx.schema);
                PushdownResult::Converted(Box::new(expr))
            }
            InfixOperator::IsNot => {
                // IS NOT TRUE or IS NOT FALSE
                // This is equivalent to (col <> TRUE/FALSE OR col IS NULL)
                let bool_val = match &*infix.right {
                    ast::Expression::BooleanLiteral(b) => b.value,
                    _ => return PushdownResult::NotApplicable,
                };

                let column = match column_name_of(&infix.left) {
                    Some(c) => c,
                    None => return PushdownResult::CannotPush,
                };

                // Validate column exists in schema
                if !ctx.has_column(column) {
                    return PushdownResult::CannotPush;
                }

                let mut ne_expr = ComparisonExpr::ne(column.clone(), Value::Boolean(bool_val));
                ne_expr.prepare_for_schema(ctx.schema);
                let mut null_expr = NullCheckExpr::is_null(column.as_str());
                null_expr.prepare_for_schema(ctx.schema);

                PushdownResult::Converted(Box::new(OrExpr::new(vec![
                    Box::new(ne_expr),
                    Box::new(null_expr),
                ])))
            }
            _ => PushdownResult::NotApplicable,
        }
    }
}

// =============================================================================
// Boolean Literal Rule: TRUE, FALSE
// =============================================================================

pub struct BooleanLiteralRule;

impl PushdownRule for BooleanLiteralRule {
    fn try_convert(&self, expr: &ast::Expression, _ctx: &PushdownContext<'_>) -> PushdownResult {
        match expr {
            ast::Expression::BooleanLiteral(b) => {
                PushdownResult::Converted(Box::new(ConstBoolExpr::new(b.value)))
            }
            _ => PushdownResult::NotApplicable,
        }
    }
}

// =============================================================================
// Function Rule: LENGTH(col) > 5, UPPER(col) = 'X', etc.
// =============================================================================

pub struct FunctionRule;

impl PushdownRule for FunctionRule {
    fn try_convert(&self, expr: &ast::Expression, ctx: &PushdownContext<'_>) -> PushdownResult {
        // Handle: FUNC(col) op value or value op FUNC(col)
        let infix = match expr {
            ast::Expression::Infix(i) => i,
            _ => return PushdownResult::NotApplicable,
        };

        // Check if this is a comparison operator
        let base_op = match infix_to_operator(infix.op_type) {
            Some(op) => op,
            None => return PushdownResult::NotApplicable,
        };

        // Try: FUNC(args) op value
        if let Some((func_expr, flipped)) =
            self.try_extract_function_comparison(&infix.left, &infix.right, base_op, ctx)
        {
            let _ = flipped; // We handle flipping in try_extract_function_comparison
            return PushdownResult::Converted(func_expr);
        }

        // Try: value op FUNC(args) - need to flip operator since operands are reversed
        // e.g., "5 < LENGTH(name)" becomes "LENGTH(name) > 5"
        if let Some((func_expr, _)) = self.try_extract_function_comparison(
            &infix.right,
            &infix.left,
            flip_operator(base_op),
            ctx,
        ) {
            return PushdownResult::Converted(func_expr);
        }

        PushdownResult::NotApplicable
    }
}

impl FunctionRule {
    /// Try to extract a function comparison expression
    /// Returns (FunctionExpr, flipped) if successful
    fn try_extract_function_comparison(
        &self,
        func_side: &ast::Expression,
        value_side: &ast::Expression,
        operator: crate::core::Operator,
        ctx: &PushdownContext<'_>,
    ) -> Option<(Box<dyn StorageExpr>, bool)> {
        // Check if func_side is a function call
        let func_call = match func_side {
            ast::Expression::FunctionCall(fc) => fc,
            _ => return None,
        };

        // Get the scalar function from registry
        let func_name = func_call.function.to_uppercase();
        let scalar_func = global_registry().get_scalar(&func_name)?;

        // Convert function arguments to FunctionArg
        let mut args = Vec::with_capacity(func_call.arguments.len());
        for arg in &func_call.arguments {
            // Bail out when an argument can't be converted.
            args.push(self.convert_func_arg(arg, scalar_func.reads_vectors(), ctx)?);
        }

        // Get the comparison value
        let compare_value = extract_literal_with_ctx(value_side, ctx)?;

        // Create FunctionExpr
        let mut func_expr =
            FunctionExpr::new(Arc::from(scalar_func), args, operator, compare_value);
        func_expr.prepare_for_schema(ctx.schema);

        Some((Box::new(func_expr), false))
    }

    /// Convert AST expression to FunctionArg; a literal of a function that
    /// `reads_vectors` is read as a vector once here
    fn convert_func_arg(
        &self,
        expr: &ast::Expression,
        reads_vectors: bool,
        ctx: &PushdownContext<'_>,
    ) -> Option<FunctionArg> {
        // Column reference: a name the table has not is left to the executor
        if let Some(col_name) = extract_column_name(expr) {
            return ctx
                .has_column(&col_name)
                .then_some(FunctionArg::Column(col_name));
        }

        // Literal value
        if let Some(value) = extract_literal_with_ctx(expr, ctx) {
            return Some(FunctionArg::Literal(match reads_vectors {
                true => read_as_vector(value),
                false => value,
            }));
        }

        // Nested function call
        if let ast::Expression::FunctionCall(fc) = expr {
            let func_name = fc.function.to_uppercase();
            if let Some(scalar_func) = global_registry().get_scalar(&func_name) {
                let mut nested_args = Vec::with_capacity(fc.arguments.len());
                for arg in &fc.arguments {
                    nested_args.push(self.convert_func_arg(
                        arg,
                        scalar_func.reads_vectors(),
                        ctx,
                    )?);
                }
                return Some(FunctionArg::Function {
                    function: Arc::from(scalar_func),
                    arguments: nested_args,
                    indices: Vec::new(),
                });
            }
        }

        None
    }
}
