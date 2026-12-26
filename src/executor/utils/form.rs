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

use crate::core::Error;
use crate::parser::ast::{Expression, FunctionCall, GroupByModifier, SelectStatement};

use crate::expr::calls::modifier_outside_aggregate;
use crate::parser::reads::expression_contains_aggregate;

// ============================================================================
// Aggregate Function Utilities
// ============================================================================

/// The first form in `statement`, at any depth, that no path answers: a call
/// [`modifier_outside_aggregate`] refuses, a window function outside a SELECT
/// list, DISTINCT ON and ORDER BY or inside another call's input, ANY or ALL
/// with an operator that does not compare. Checked before any path runs; a
/// table's CHECK and DEFAULT take the modifier rule where they compile
pub(crate) fn statement_form_error(
    statement: &crate::parser::ast::Statement,
    registry: &crate::functions::FunctionRegistry,
) -> crate::core::Result<()> {
    FormWalk { registry }
        .statement(statement)
        .map_err(crate::core::Error::invalid_argument)
}

/// Where an expression stands, for the window functions it may hold
#[derive(Clone, Copy)]
enum At<'e> {
    /// A SELECT list, DISTINCT ON or ORDER BY item
    Output,
    /// Any other place a statement reads
    Elsewhere,
    /// The input of the aggregate or window call named
    Inside(&'e str),
}

struct FormWalk<'a> {
    registry: &'a crate::functions::FunctionRegistry,
}

impl FormWalk<'_> {
    fn statement(&self, statement: &crate::parser::ast::Statement) -> Result<(), String> {
        use crate::parser::ast::Statement;
        let at = At::Elsewhere;
        match statement {
            Statement::Select(stmt) => self.select(stmt),
            Statement::Insert(stmt) => {
                stmt.values.iter().try_for_each(|row| self.all(row, at))?;
                stmt.select.as_deref().map_or(Ok(()), |s| self.select(s))?;
                self.all(&stmt.update_expressions, at)?;
                self.optional(stmt.update_where.as_deref(), at)?;
                self.all(&stmt.returning, at)
            }
            Statement::Update(stmt) => {
                self.with(stmt.with.as_ref())?;
                stmt.updates
                    .values()
                    .try_for_each(|e| self.expression(e, at))?;
                self.optional(stmt.where_clause.as_deref(), at)?;
                self.all(&stmt.returning, at)
            }
            Statement::Delete(stmt) => {
                self.with(stmt.with.as_ref())?;
                self.optional(stmt.where_clause.as_deref(), at)?;
                self.all(&stmt.returning, at)
            }
            Statement::CreateView(stmt) => self.select(&stmt.query),
            Statement::CreateTable(stmt) => {
                stmt.as_select.as_deref().map_or(Ok(()), |s| self.select(s))
            }
            Statement::Explain(stmt) => self.statement(&stmt.statement),
            Statement::Expression(stmt) => self.expression(&stmt.expression, at),
            Statement::Set(stmt) => self.expression(&stmt.value, at),
            Statement::Pragma(stmt) => self.optional(stmt.value.as_ref(), at),
            Statement::Truncate(_)
            | Statement::DropTable(_)
            | Statement::AlterTable(_)
            | Statement::CreateIndex(_)
            | Statement::DropIndex(_)
            | Statement::DropView(_)
            | Statement::Begin(_)
            | Statement::Commit(_)
            | Statement::Rollback(_)
            | Statement::Savepoint(_)
            | Statement::ReleaseSavepoint(_)
            | Statement::ShowTables(_)
            | Statement::ShowViews(_)
            | Statement::ShowCreateTable(_)
            | Statement::ShowCreateView(_)
            | Statement::ShowIndexes(_)
            | Statement::Describe(_)
            | Statement::Analyze(_)
            | Statement::Vacuum(_)
            | Statement::Copy(_) => Ok(()),
        }
    }

    fn select(&self, stmt: &SelectStatement) -> Result<(), String> {
        let SelectStatement {
            token: _,
            param_count: _,
            distinct: _,
            distinct_on,
            columns,
            with,
            table_expr,
            where_clause,
            group_by,
            having,
            window_defs: _,
            order_by,
            limit,
            offset,
            set_operations,
            prepared: _,
        } = stmt;
        let at = At::Elsewhere;
        self.all(distinct_on, At::Output)?;
        self.all(columns, At::Output)?;
        self.with(with.as_ref())?;
        self.optional(table_expr.as_deref(), at)?;
        self.optional(where_clause.as_deref(), at)?;
        self.all(&group_by.columns, at)?;
        if let GroupByModifier::GroupingSets(sets) = &group_by.modifier {
            sets.iter().try_for_each(|set| self.all(set, at))?;
        }
        self.optional(having.as_deref(), at)?;
        // Only the parts of a named window that a window function reads are read
        super::Executor::try_for_each_used_window_value(stmt, &mut |e| self.expression(e, at))?;
        self.ordered(order_by, At::Output)?;
        self.optional(limit.as_deref(), at)?;
        self.optional(offset.as_deref(), at)?;
        set_operations
            .iter()
            .try_for_each(|op| self.select(&op.right))
    }

    fn with(&self, with: Option<&crate::parser::ast::WithClause>) -> Result<(), String> {
        with.map_or(Ok(()), |with| {
            with.ctes.iter().try_for_each(|cte| self.select(&cte.query))
        })
    }

    fn expression<'e>(&self, expr: &'e Expression, at: At<'e>) -> Result<(), String> {
        match expr {
            Expression::Identifier(_)
            | Expression::QualifiedIdentifier(_)
            | Expression::Column(_)
            | Expression::Star(_)
            | Expression::QualifiedStar(_)
            | Expression::Default(_)
            | Expression::IntegerLiteral(_)
            | Expression::FloatLiteral(_)
            | Expression::StringLiteral(_)
            | Expression::BooleanLiteral(_)
            | Expression::NullLiteral(_)
            | Expression::IntervalLiteral(_)
            | Expression::Parameter(_) => Ok(()),
            Expression::Prefix(prefix) => self.expression(&prefix.right, at),
            Expression::Infix(infix) => {
                self.expression(&infix.left, at)?;
                self.expression(&infix.right, at)
            }
            Expression::List(list) => self.all(&list.elements, at),
            Expression::ExpressionList(list) => self.all(&list.expressions, at),
            Expression::Exists(exists) => self.select(&exists.subquery),
            Expression::AllAny(all_any) => {
                if crate::expr::ops::QuantifiedMembers::operator(&all_any.operator).is_none() {
                    return Err(format!(
                        "{} takes a comparison operator (=, <>, <, <=, >, >=), not {}",
                        all_any.all_any_type, all_any.operator
                    ));
                }
                self.expression(&all_any.left, at)?;
                self.select(&all_any.subquery)
            }
            Expression::In(in_expr) => {
                self.expression(&in_expr.left, at)?;
                self.expression(&in_expr.right, at)
            }
            Expression::QuantifiedSet(set) => self.expression(&set.left, at),
            Expression::Between(between) => {
                self.expression(&between.expr, at)?;
                self.expression(&between.lower, at)?;
                self.expression(&between.upper, at)
            }
            Expression::Like(like) => {
                self.expression(&like.left, at)?;
                self.expression(&like.pattern, at)?;
                self.optional(like.escape.as_deref(), at)
            }
            Expression::ScalarSubquery(subquery) => self.select(&subquery.subquery),
            Expression::Case(case) => {
                self.optional(case.value.as_deref(), at)?;
                for when in &case.when_clauses {
                    self.expression(&when.condition, at)?;
                    self.expression(&when.then_result, at)?;
                }
                self.optional(case.else_value.as_deref(), at)
            }
            Expression::Cast(cast) => self.expression(&cast.expr, at),
            // Which calls aggregate matters only to a window function under one
            Expression::FunctionCall(call)
                if !matches!(at, At::Inside(_))
                    && expr.holds_window()
                    && self.registry.is_aggregate(&call.function) =>
            {
                self.call(call, At::Inside(&call.function))
            }
            Expression::FunctionCall(call) => self.call(call, at),
            Expression::Aliased(aliased) => self.expression(&aliased.expression, at),
            Expression::Window(window) => {
                let name = || window.function.function.to_uppercase();
                match at {
                    At::Output => {}
                    At::Elsewhere => return Err(format!(
                        "the window function {} is allowed only in a SELECT list, DISTINCT ON or ORDER BY",
                        name()
                    )),
                    At::Inside(outer) => {
                        return Err(format!(
                            "the window function {} cannot be read inside a call of {}",
                            name(),
                            outer.to_uppercase()
                        ))
                    }
                }
                let inner = At::Inside(&window.function.function);
                self.call(&window.function, inner)?;
                self.all(&window.partition_by, inner)?;
                self.ordered(&window.order_by, inner)?;
                window
                    .frame_offsets()
                    .try_for_each(|e| self.expression(e, inner))
            }
            Expression::TableSource(table) => {
                self.optional(table.as_of.as_ref().map(|as_of| &*as_of.value), at)
            }
            Expression::JoinSource(join) => {
                self.expression(&join.left, at)?;
                self.expression(&join.right, at)?;
                self.optional(join.condition.as_deref(), at)
            }
            Expression::SubquerySource(source) => self.select(&source.subquery),
            Expression::ValuesSource(values) => {
                values.rows.iter().try_for_each(|row| self.all(row, at))
            }
            Expression::FunctionTableSource(source) => self.all(&source.arguments, at),
        }
    }

    fn call<'e>(&self, call: &'e FunctionCall, at: At<'e>) -> Result<(), String> {
        if let Some(error) = modifier_outside_aggregate(call, self.registry) {
            return Err(error);
        }
        self.all(&call.arguments, at)?;
        self.ordered(&call.order_by, at)?;
        self.optional(call.filter.as_deref(), at)
    }

    fn all<'e>(&self, exprs: &'e [Expression], at: At<'e>) -> Result<(), String> {
        exprs.iter().try_for_each(|e| self.expression(e, at))
    }

    fn optional<'e>(&self, expr: Option<&'e Expression>, at: At<'e>) -> Result<(), String> {
        expr.map_or(Ok(()), |e| self.expression(e, at))
    }

    fn ordered<'e>(
        &self,
        order: &'e [crate::parser::ast::OrderByExpression],
        at: At<'e>,
    ) -> Result<(), String> {
        order
            .iter()
            .try_for_each(|o| self.expression(&o.expression, at))
    }
}

/// An error when `where_clause`, a statement's WHERE, holds an aggregate
pub(crate) fn where_without_aggregates(
    where_clause: Option<&Expression>,
) -> crate::core::Result<()> {
    match where_clause.is_some_and(expression_contains_aggregate) {
        true => Err(Error::invalid_argument(
            "aggregate functions are not allowed in WHERE clause (use HAVING instead)",
        )),
        false => Ok(()),
    }
}
