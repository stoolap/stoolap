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

//! Predicate Pushdown Framework
//!
//! This module provides a clean, extensible architecture for predicate pushdown.
//! Each pushdown rule is self-contained and implements the `PushdownRule` trait.
//!
//! ## Adding a New Pushdown Rule
//!
//! 1. Create a new struct implementing `PushdownRule`
//! 2. Register it in `PushdownRegistry::new()`
//! 3. Done!
//!
//! ## Example
//!
//! ```ignore
//! pub struct MyCustomRule;
//!
//! impl PushdownRule for MyCustomRule {
//!     fn try_convert(
//!         &self,
//!         expr: &ast::Expression,
//!         ctx: &PushdownContext<'_>,
//!     ) -> PushdownResult {
//!         // Check if this rule applies and convert
//!     }
//! }
//! ```

mod rules;

use crate::core::{Schema, Value};
use crate::executor::context::ExecutionContext;
use crate::executor::expression::SharedProgram;
use crate::parser::ast::{self as ast};
use crate::storage::expression::Expression as StorageExpr;

pub use rules::*;

/// Result of a pushdown attempt
#[derive(Debug)]
pub enum PushdownResult {
    /// Successfully converted to storage expression (fully pushed)
    Converted(Box<dyn StorageExpr>),
    /// Partially converted - some parts pushed, but still needs memory filter
    Partial(Box<dyn StorageExpr>),
    /// This rule doesn't apply to this expression (try next rule)
    NotApplicable,
    /// Expression cannot be pushed down (needs memory filter)
    CannotPush,
}

/// The programs of the computed conditions a prepared statement's filter
/// holds, each with its conjunct, compiled by the first run that builds it
pub(crate) type HeldComputed = parking_lot::Mutex<Vec<(ast::Expression, SharedProgram)>>;

/// The program `held` holds for `conjunct`, else what `compile` makes, held
pub(crate) fn held_program(
    held: &HeldComputed,
    conjunct: &ast::Expression,
    compile: impl FnOnce() -> Option<SharedProgram>,
) -> Option<SharedProgram> {
    let mut held = held.lock();
    if let Some((_, program)) = held.iter().find(|(written, _)| written == conjunct) {
        return Some(program.clone());
    }
    let program = compile()?;
    held.push((conjunct.clone(), program.clone()));
    Some(program)
}

/// Context for pushdown operations
pub struct PushdownContext<'a> {
    /// Schema for type coercion and column index lookup
    pub schema: &'a Schema,
    /// Execution context for parameter resolution
    pub exec_ctx: Option<&'a ExecutionContext>,
    /// Whether a comparison of arithmetic over columns is the table's: for
    /// its aggregates, which compute it from the column data, and not for
    /// a scan, which judges it in memory on the thread pool
    pub(crate) computed: bool,
    /// The programs a prepared statement holds for its computed conditions
    pub(crate) held: Option<&'a HeldComputed>,
}

impl<'a> PushdownContext<'a> {
    pub fn new(schema: &'a Schema, exec_ctx: Option<&'a ExecutionContext>) -> Self {
        Self {
            schema,
            exec_ctx,
            computed: false,
            held: None,
        }
    }

    /// The type of the column `name` names in any case, as `has_column` finds it
    pub fn column_type(&self, name: &str) -> Option<crate::core::DataType> {
        // A lower-case name is found without lowering it again
        match self.schema.column_index_map().get(name) {
            Some(&idx) => self.schema.columns.get(idx).map(|c| c.data_type),
            None => self.schema.get_column_type(name),
        }
    }

    /// Check if a column exists in the schema
    pub fn has_column(&self, name: &str) -> bool {
        self.schema.has_column(name)
    }

    /// Coerce a WHERE-clause constant to the column type for pushdown.
    ///
    /// This must preserve COMPARISON semantics, not storage semantics:
    /// `into_coerce_to_type` truncates Float to Integer the way an INSERT
    /// would, which would turn `n = 5.5` into `n = 5` and match the wrong
    /// rows. A float constant against an INTEGER column converts only when
    /// lossless; otherwise it stays a Float and the storage comparison
    /// compares numerically.
    ///
    /// A TEXT against a numeric, BOOLEAN or TIMESTAMP column is read as the
    /// column's type by the predicate comparison's own rule. None, so nothing
    /// is pushed, for a value the comparison does not read as the column's
    /// type and for a column the scan does not compare.
    pub fn coerce_to_column_type(&self, column: &str, value: Value) -> Option<Value> {
        let column_type = self.column_type(column);
        if column_type.is_some_and(|t| !scan_compares(t)) {
            return None;
        }
        coerce_constant(column_type, value)
    }
}

/// Whether the scan compares values of `data_type` by the predicate rule;
/// a JSON or VECTOR comparison is left to the program
pub(crate) fn scan_compares(data_type: crate::core::DataType) -> bool {
    !matches!(
        data_type,
        crate::core::DataType::Json | crate::core::DataType::Vector
    )
}

/// A value compared with a column of `column_type` as the scan reads it,
/// for a program that compares it itself. A value the comparison does not
/// read as the column's type stays as it is for the comparison's own rule.
/// Out of line: inlined into the VM's op loop, it costs every op registers
#[inline(never)]
pub(crate) fn read_as_column(column_type: crate::core::DataType, value: Value) -> Value {
    if !reads_as_column(column_type, &value) {
        return value;
    }
    coerce_constant(Some(column_type), value).unwrap_or_else(Value::null_unknown)
}

/// Whether the comparison reads `value` as a value of `column_type`, so
/// converting it keeps the answer: a NULL, a value of that type or of the
/// same number domain, or a TEXT read as a number, BOOLEAN or TIMESTAMP
fn reads_as_column(column_type: crate::core::DataType, value: &Value) -> bool {
    use crate::core::DataType;
    match value {
        Value::Null(_) => true,
        Value::Integer(_) | Value::Float(_) => column_type.is_numeric(),
        Value::Text(text) => match column_type {
            DataType::Integer | DataType::Float => {
                crate::core::predicate::parse_sql_number(text).is_some()
            }
            DataType::Text | DataType::Boolean | DataType::Timestamp => true,
            _ => false,
        },
        other => other.data_type() == column_type,
    }
}

/// A constant as an equality against a column of `column_type` reads it,
/// by the rules `PushdownContext::coerce_to_column_type` states
pub(crate) fn coerce_constant(
    column_type: Option<crate::core::DataType>,
    value: Value,
) -> Option<Value> {
    use crate::core::DataType;
    // A value of the column's own type reads as it is
    if column_type.is_some_and(|t| !value.is_null() && value.data_type() == t) {
        return Some(value);
    }
    if column_type.is_some_and(|t| !reads_as_column(t, &value)) {
        return None;
    }
    let value = match (column_type, value) {
        (Some(DataType::Integer | DataType::Float), Value::Text(text)) => {
            crate::core::predicate::parse_sql_number(&text)?
        }
        (_, value) => value,
    };
    Some(match (column_type, &value) {
        (Some(DataType::Integer), Value::Float(f)) => {
            match crate::executor::Executor::lossless_float_key(*f) {
                Some(i) => Value::Integer(i),
                None => value,
            }
        }
        // Same rule in the other direction: `i as f64` rounds above
        // 2^53, so a large integer constant against a FLOAT column
        // stays an Integer and compares exactly downstream.
        (Some(DataType::Float), Value::Integer(i)) => {
            match crate::core::value::lossless_f64_from_i64(*i) {
                Some(f) => Value::Float(f),
                None => value,
            }
        }
        (Some(col_type), _) => value.into_coerce_to_type(col_type),
        (None, _) => value,
    })
}

/// Trait for pushdown rules
///
/// Each rule is responsible for:
/// 1. Checking if it can handle an expression
/// 2. Converting the expression to a storage expression
pub trait PushdownRule: Send + Sync {
    /// Try to convert an expression to a storage expression.
    ///
    /// Returns:
    /// - `Converted(expr)` if successfully converted
    /// - `NotApplicable` if this rule doesn't handle this expression type
    /// - `CannotPush` if the expression matches but cannot be pushed down
    fn try_convert(&self, expr: &ast::Expression, ctx: &PushdownContext<'_>) -> PushdownResult;
}

/// Registry of all pushdown rules
///
/// The registry tries rules in order and returns the first successful conversion.
/// Rules are ordered from most specific to most general.
pub struct PushdownRegistry {
    rules: Vec<Box<dyn PushdownRule>>,
}

impl Default for PushdownRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl PushdownRegistry {
    /// Create a new registry with all built-in rules
    pub fn new() -> Self {
        let mut registry = Self { rules: vec![] };

        // Register rules in priority order (most specific first)
        // Logical operators (handle compound expressions)
        registry.register(Box::new(LogicalAndRule));
        registry.register(Box::new(LogicalOrRule));
        registry.register(Box::new(LogicalNotRule));
        registry.register(Box::new(LogicalXorRule));

        // Specific expression types
        registry.register(Box::new(BetweenRule));
        registry.register(Box::new(InListRule));
        registry.register(Box::new(LikeRule));
        registry.register(Box::new(NullCheckRule));
        registry.register(Box::new(BooleanCheckRule));

        // Comparison operators (most common, should be fast)
        registry.register(Box::new(ComparisonRule));
        registry.register(Box::new(ColumnPairRule));
        registry.register(Box::new(ComputedComparisonRule));
        registry.register(Box::new(QuantifiedSetRule));

        // Function expressions (LENGTH(col) > 5, etc.)
        registry.register(Box::new(FunctionRule));

        // Boolean literals (constant expressions)
        registry.register(Box::new(BooleanLiteralRule));

        registry
    }

    /// Register a custom pushdown rule
    pub fn register(&mut self, rule: Box<dyn PushdownRule>) {
        self.rules.push(rule);
    }

    /// Try to push down an expression to storage layer
    ///
    /// Returns `(Option<StorageExpr>, needs_memory_filter)`
    pub fn try_pushdown(
        &self,
        expr: &ast::Expression,
        schema: &Schema,
        exec_ctx: Option<&ExecutionContext>,
    ) -> (Option<Box<dyn StorageExpr>>, bool) {
        let ctx = PushdownContext::new(schema, exec_ctx);
        self.try_pushdown_with_ctx(expr, &ctx)
    }

    /// Internal pushdown with pre-built context (for recursive calls)
    pub(crate) fn try_pushdown_with_ctx(
        &self,
        expr: &ast::Expression,
        ctx: &PushdownContext<'_>,
    ) -> (Option<Box<dyn StorageExpr>>, bool) {
        // A volatile function is judged once, in memory: pushed beside a
        // conjunct the memory filter re-evaluates, it would roll twice
        let is_logical = matches!(
            expr,
            ast::Expression::Infix(infix)
                if matches!(infix.op_type, ast::InfixOperator::And | ast::InfixOperator::Or)
        );
        if !is_logical
            && crate::executor::volatility::expression_volatility(
                expr,
                crate::functions::global_registry(),
            ) == crate::functions::Volatility::PerCall
        {
            return (None, true);
        }

        for rule in &self.rules {
            match rule.try_convert(expr, ctx) {
                PushdownResult::Converted(storage_expr) => {
                    return (Some(storage_expr), false);
                }
                PushdownResult::Partial(storage_expr) => {
                    // Partially pushed - have storage expr but also need memory filter
                    return (Some(storage_expr), true);
                }
                PushdownResult::CannotPush => {
                    // Expression matched but can't be pushed - need memory filter
                    return (None, true);
                }
                PushdownResult::NotApplicable => {
                    // Try next rule
                    continue;
                }
            }
        }

        // No rule matched - need memory filter
        (None, true)
    }

    /// A child converted whole, for a rule whose result would be wider than
    /// the predicate with a partial child inside it
    pub(crate) fn convert_expr_exact(
        &self,
        expr: &ast::Expression,
        ctx: &PushdownContext<'_>,
    ) -> Option<Box<dyn StorageExpr>> {
        match self.try_pushdown_with_ctx(expr, ctx) {
            (Some(storage_expr), false) => Some(storage_expr),
            _ => None,
        }
    }
}

// Global registry instance (lazily initialized)
use std::sync::OnceLock;

static REGISTRY: OnceLock<PushdownRegistry> = OnceLock::new();

/// Get the global pushdown registry
pub fn registry() -> &'static PushdownRegistry {
    REGISTRY.get_or_init(PushdownRegistry::new)
}

/// Convenience function to try pushdown using the global registry
pub fn try_pushdown(
    expr: &ast::Expression,
    schema: &Schema,
    exec_ctx: Option<&ExecutionContext>,
) -> (Option<Box<dyn StorageExpr>>, bool) {
    registry().try_pushdown(expr, schema, exec_ctx)
}

/// [`try_pushdown`] for the table's aggregates, which also take comparisons
/// of arithmetic over columns; a prepared statement's `held` keeps their
/// programs across its runs
pub(crate) fn try_pushdown_computed(
    expr: &ast::Expression,
    schema: &Schema,
    exec_ctx: Option<&ExecutionContext>,
    held: Option<&HeldComputed>,
) -> (Option<Box<dyn StorageExpr>>, bool) {
    let mut ctx = PushdownContext::new(schema, exec_ctx);
    ctx.computed = true;
    ctx.held = held;
    registry().try_pushdown_with_ctx(expr, &ctx)
}

/// Whether `filter`, an AND's operand, goes to storage after the operands
/// before it, `taken` when storage takes them all: storage runs it first, so
/// it goes past one kept in memory only if it cannot raise an error the
/// other would have prevented
pub(crate) fn runs_ahead(filter: &dyn StorageExpr, taken: bool) -> bool {
    taken || !filter.can_fail()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{DataType, Row, SchemaBuilder};
    use crate::parser::token::{Position, Token, TokenType};

    fn test_schema() -> Schema {
        SchemaBuilder::new("test")
            .add_primary_key("id", DataType::Integer)
            .add("name", DataType::Text)
            .add("age", DataType::Integer)
            .add_nullable("email", DataType::Text)
            .add("active", DataType::Boolean)
            .add("price", DataType::Float)
            .build()
    }

    fn test_row() -> Row {
        Row::from_values(vec![
            Value::integer(1),
            Value::text("Alice"),
            Value::integer(30),
            Value::text("alice@example.com"),
            Value::Boolean(true),
            Value::Float(99.99),
        ])
    }

    fn dummy_token() -> Token {
        Token::new(TokenType::Error, "", Position::new(0, 1, 1))
    }

    fn make_ident(name: &str) -> ast::Expression {
        ast::Expression::Identifier(ast::Identifier::new(dummy_token(), name.to_string()))
    }

    fn make_int(value: i64) -> ast::Expression {
        ast::Expression::IntegerLiteral(ast::IntegerLiteral {
            token: dummy_token(),
            value,
        })
    }

    fn make_str(value: &str) -> ast::Expression {
        ast::Expression::StringLiteral(ast::StringLiteral {
            token: dummy_token(),
            value: value.into(),
            type_hint: None,
        })
    }

    fn make_infix(left: ast::Expression, op: &str, right: ast::Expression) -> ast::Expression {
        ast::Expression::Infix(ast::InfixExpression::new(
            dummy_token(),
            Box::new(left),
            op,
            Box::new(right),
        ))
    }

    #[test]
    fn test_simple_equality() {
        let schema = test_schema();
        let expr = make_infix(make_ident("id"), "=", make_int(1));

        let (storage_expr, needs_mem) = try_pushdown(&expr, &schema, None);
        assert!(storage_expr.is_some());
        assert!(!needs_mem);

        let mut expr = storage_expr.unwrap();
        expr.prepare_for_schema(&schema);
        assert!(expr.evaluate(&test_row()).unwrap());
    }

    #[test]
    fn test_and_expression() {
        let schema = test_schema();
        let left = make_infix(make_ident("id"), "=", make_int(1));
        let right = make_infix(make_ident("age"), ">", make_int(20));
        let expr = make_infix(left, "AND", right);

        let (storage_expr, needs_mem) = try_pushdown(&expr, &schema, None);
        assert!(storage_expr.is_some());
        assert!(!needs_mem);

        let mut expr = storage_expr.unwrap();
        expr.prepare_for_schema(&schema);
        assert!(expr.evaluate(&test_row()).unwrap());
    }

    #[test]
    fn test_function_pushable() {
        let schema = test_schema();
        let func = ast::Expression::FunctionCall(Box::new(ast::FunctionCall {
            token: dummy_token(),
            function: "LENGTH".into(),
            arguments: vec![make_ident("name")],
            is_distinct: false,
            order_by: vec![],
            filter: None,
        }));
        let expr = make_infix(func, ">", make_int(5));

        let (storage_expr, needs_mem) = try_pushdown(&expr, &schema, None);
        // Functions are now pushable to storage layer
        assert!(storage_expr.is_some());
        assert!(!needs_mem);
    }

    #[test]
    fn test_full_pushdown_with_function() {
        let schema = test_schema();
        // id = 1 AND LENGTH(name) > 5
        let pushable = make_infix(make_ident("id"), "=", make_int(1));
        let func = ast::Expression::FunctionCall(Box::new(ast::FunctionCall {
            token: dummy_token(),
            function: "LENGTH".into(),
            arguments: vec![make_ident("name")],
            is_distinct: false,
            order_by: vec![],
            filter: None,
        }));
        let also_pushable = make_infix(func, ">=", make_int(5)); // "Alice" has length 5
        let expr = make_infix(pushable, "AND", also_pushable);

        let (storage_expr, needs_mem) = try_pushdown(&expr, &schema, None);
        // Both parts should be pushed now (functions are pushable)
        assert!(storage_expr.is_some());
        // No memory filter needed
        assert!(!needs_mem);

        let mut expr = storage_expr.unwrap();
        expr.prepare_for_schema(&schema);
        // id=1 AND LENGTH("Alice")>=5 should be true (1=1 AND 5>=5)
        assert!(expr.evaluate(&test_row()).unwrap());
    }

    #[test]
    fn test_between() {
        let schema = test_schema();
        let expr = ast::Expression::Between(ast::BetweenExpression {
            token: dummy_token(),
            expr: Box::new(make_ident("age")),
            lower: Box::new(make_int(25)),
            upper: Box::new(make_int(35)),
            not: false,
        });

        let (storage_expr, needs_mem) = try_pushdown(&expr, &schema, None);
        assert!(storage_expr.is_some());
        assert!(!needs_mem);

        let mut expr = storage_expr.unwrap();
        expr.prepare_for_schema(&schema);
        assert!(expr.evaluate(&test_row()).unwrap()); // age = 30
    }

    #[test]
    fn test_in_list() {
        let schema = test_schema();
        let expr = ast::Expression::In(ast::InExpression {
            token: dummy_token(),
            left: Box::new(make_ident("id")),
            right: Box::new(ast::Expression::ExpressionList(Box::new(
                ast::ExpressionList {
                    token: dummy_token(),
                    expressions: vec![make_int(1), make_int(2), make_int(3)],
                },
            ))),
            not: false,
        });

        let (storage_expr, needs_mem) = try_pushdown(&expr, &schema, None);
        assert!(storage_expr.is_some());
        assert!(!needs_mem);

        let mut expr = storage_expr.unwrap();
        expr.prepare_for_schema(&schema);
        assert!(expr.evaluate(&test_row()).unwrap()); // id = 1
    }

    #[test]
    fn test_like() {
        let schema = test_schema();
        let expr = ast::Expression::Like(ast::LikeExpression {
            token: dummy_token(),
            left: Box::new(make_ident("name")),
            operator: "LIKE".into(),
            pattern: Box::new(make_str("Ali%")),
            escape: None,
        });

        let (storage_expr, needs_mem) = try_pushdown(&expr, &schema, None);
        assert!(storage_expr.is_some());
        assert!(!needs_mem);

        let mut expr = storage_expr.unwrap();
        expr.prepare_for_schema(&schema);
        assert!(expr.evaluate(&test_row()).unwrap()); // name = "Alice"
    }

    #[test]
    fn test_is_null() {
        let schema = test_schema();
        let expr = make_infix(
            make_ident("email"),
            "IS",
            ast::Expression::NullLiteral(ast::NullLiteral {
                token: dummy_token(),
            }),
        );

        let (storage_expr, needs_mem) = try_pushdown(&expr, &schema, None);
        assert!(storage_expr.is_some());
        assert!(!needs_mem);

        let mut expr = storage_expr.unwrap();
        expr.prepare_for_schema(&schema);
        // email is not null in test_row
        assert!(!expr.evaluate(&test_row()).unwrap());
    }

    #[test]
    fn test_or_fully_pushable() {
        let schema = test_schema();
        let left = make_infix(make_ident("id"), "=", make_int(1));
        let right = make_infix(make_ident("id"), "=", make_int(2));
        let expr = make_infix(left, "OR", right);

        let (storage_expr, needs_mem) = try_pushdown(&expr, &schema, None);
        assert!(storage_expr.is_some());
        assert!(!needs_mem);
    }

    #[test]
    fn test_or_with_function_pushable() {
        let schema = test_schema();
        let left = make_infix(make_ident("id"), "=", make_int(1));
        let func = ast::Expression::FunctionCall(Box::new(ast::FunctionCall {
            token: dummy_token(),
            function: "LENGTH".into(),
            arguments: vec![make_ident("name")],
            is_distinct: false,
            order_by: vec![],
            filter: None,
        }));
        let right = make_infix(func, ">", make_int(5));
        let expr = make_infix(left, "OR", right);

        // Both sides are pushable, so OR can be fully pushed
        let (storage_expr, needs_mem) = try_pushdown(&expr, &schema, None);
        assert!(storage_expr.is_some());
        assert!(!needs_mem);

        let mut expr = storage_expr.unwrap();
        expr.prepare_for_schema(&schema);
        // id=1 OR LENGTH("Alice")>5 should be true (1=1, so left side is true)
        assert!(expr.evaluate(&test_row()).unwrap());
    }

    fn make_quantified(
        column: &str,
        op: &str,
        all: bool,
        members: Vec<Value>,
        has_null: bool,
    ) -> ast::Expression {
        ast::Expression::QuantifiedSet(Box::new(ast::QuantifiedSetExpression {
            token: dummy_token(),
            left: Box::new(make_ident(column)),
            operator: op.into(),
            all,
            members: crate::common::CompactArc::new(members),
            has_null,
        }))
    }

    #[test]
    fn test_quantified_set_on_a_number_column_pushes_its_bound() {
        let schema = test_schema();
        let members = vec![Value::integer(25), Value::integer(40)];
        for (op, all, passes) in [
            (">", true, false),
            (">", false, true),
            ("<", false, true),
            ("<", true, false),
        ] {
            let expr = make_quantified("age", op, all, members.clone(), false);
            let (storage_expr, needs_mem) = try_pushdown(&expr, &schema, None);
            let mut storage_expr = storage_expr.expect("pushed as a comparison with the bound");
            assert!(
                !needs_mem,
                "age {op} {} needs no memory filter",
                if all { "ALL" } else { "ANY" }
            );
            storage_expr.prepare_for_schema(&schema);
            assert_eq!(
                storage_expr.evaluate(&test_row()).unwrap(),
                passes,
                "30 {op} {} (25, 40)",
                if all { "ALL" } else { "ANY" }
            );
        }
        for (column, members, has_null) in [
            ("age", vec![Value::integer(25)], true),
            ("name", vec![Value::integer(25)], false),
            ("age", vec![Value::text("25")], false),
        ] {
            let expr = make_quantified(column, ">", false, members, has_null);
            let (storage_expr, needs_mem) = try_pushdown(&expr, &schema, None);
            assert!(
                storage_expr.is_none() && needs_mem,
                "{column}: left to the memory filter"
            );
        }
        for op in ["<", "<=", ">", ">="] {
            let expr = make_quantified("price", op, false, vec![Value::integer(25)], false);
            let (storage_expr, needs_mem) = try_pushdown(&expr, &schema, None);
            assert!(
                storage_expr.is_some() && !needs_mem,
                "price {op} ANY: a NaN price fails it in storage and in the VM alike"
            );
        }
    }
}
