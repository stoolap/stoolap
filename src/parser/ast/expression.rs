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

//! The expression node and the walks over its children

use super::functions::map_order_by;
use super::{
    AliasedExpression, AllAnyExpression, BetweenExpression, BooleanLiteral, CaseExpression,
    CastExpression, ColumnRef, DefaultExpression, ExistsExpression, ExpressionList, FloatLiteral,
    FunctionCall, FunctionTableSource, Identifier, InExpression, InfixExpression, IntegerLiteral,
    IntervalLiteral, JoinTableSource, LikeExpression, ListExpression, NullLiteral, Parameter,
    PrefixExpression, QualifiedIdentifier, QualifiedStarExpression, QuantifiedSetExpression,
    ScalarSubquery, SimpleTableSource, StarExpression, StringLiteral, SubqueryTableSource,
    ValuesTableSource, WhenClause, WindowExpression, WindowFrame, WindowFrameBound,
};
use crate::common::SmartString;
use crate::parser::token::Position;
use std::fmt;

// ============================================================================
// Expressions
// ============================================================================

/// Expression enum representing all expression types
#[derive(Debug, Clone, PartialEq)]
pub enum Expression {
    /// Identifier (column name, table name)
    Identifier(Identifier),
    /// Qualified identifier (table.column)
    QualifiedIdentifier(QualifiedIdentifier),
    /// A name the prepared builder bound to a column of the row it reads
    Column(ColumnRef),
    /// Integer literal
    IntegerLiteral(IntegerLiteral),
    /// Float literal
    FloatLiteral(FloatLiteral),
    /// String literal
    StringLiteral(StringLiteral),
    /// Boolean literal (TRUE/FALSE)
    BooleanLiteral(BooleanLiteral),
    /// NULL literal
    NullLiteral(NullLiteral),
    /// INTERVAL literal
    IntervalLiteral(IntervalLiteral),
    /// Parameter ($1, ?)
    Parameter(Parameter),
    /// Prefix expression (-x, NOT x)
    Prefix(PrefixExpression),
    /// Infix expression (a + b, a = b)
    Infix(InfixExpression),
    /// List of expressions (for IN clause) - Boxed to reduce enum size
    List(Box<ListExpression>),
    /// EXISTS subquery
    Exists(ExistsExpression),
    /// ALL/ANY/SOME subquery comparison (e.g., x > ALL (SELECT ...))
    AllAny(AllAnyExpression),
    /// IN expression
    In(InExpression),
    /// `x op ANY` or `x op ALL` over a subquery's members, read once
    QuantifiedSet(Box<QuantifiedSetExpression>),
    /// BETWEEN expression
    Between(BetweenExpression),
    /// LIKE expression (with optional ESCAPE clause)
    Like(LikeExpression),
    /// Scalar subquery
    ScalarSubquery(ScalarSubquery),
    /// Expression list (for IN values) - Boxed to reduce enum size
    ExpressionList(Box<ExpressionList>),
    /// CASE expression - Boxed to reduce enum size
    Case(Box<CaseExpression>),
    /// CAST expression
    Cast(CastExpression),
    /// Function call - Boxed to reduce enum size (has 2 Vecs)
    FunctionCall(Box<FunctionCall>),
    /// Aliased expression (expr AS alias)
    Aliased(AliasedExpression),
    /// Window expression - Boxed to reduce enum size (has 2 Vecs)
    Window(Box<WindowExpression>),
    /// Simple table source - Boxed to reduce enum size
    TableSource(Box<SimpleTableSource>),
    /// Join table source
    JoinSource(Box<JoinTableSource>),
    /// Subquery table source - Boxed to reduce enum size (216 bytes unboxed)
    SubquerySource(Box<SubqueryTableSource>),
    /// VALUES table source - Boxed to reduce enum size (256 bytes unboxed)
    ValuesSource(Box<ValuesTableSource>),
    /// Function table source (table-valued function in FROM clause) - Boxed to reduce enum size
    FunctionTableSource(Box<FunctionTableSource>),
    /// Star (*) for SELECT *
    Star(StarExpression),
    /// Qualified star (table.*) for SELECT table.*
    QualifiedStar(QualifiedStarExpression),
    /// DEFAULT keyword (for INSERT VALUES)
    Default(DefaultExpression),
}

impl fmt::Display for Expression {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Expression::Identifier(e) => write!(f, "{}", e),
            Expression::QualifiedIdentifier(e) => write!(f, "{}", e),
            Expression::Column(e) => write!(f, "{}", e.name),
            Expression::IntegerLiteral(e) => write!(f, "{}", e),
            Expression::FloatLiteral(e) => write!(f, "{}", e),
            Expression::StringLiteral(e) => write!(f, "{}", e),
            Expression::BooleanLiteral(e) => write!(f, "{}", e),
            Expression::NullLiteral(e) => write!(f, "{}", e),
            Expression::IntervalLiteral(e) => write!(f, "{}", e),
            Expression::Parameter(e) => write!(f, "{}", e),
            Expression::Prefix(e) => write!(f, "{}", e),
            Expression::Infix(e) => write!(f, "{}", e),
            Expression::List(e) => write!(f, "{}", e),
            Expression::Exists(e) => write!(f, "{}", e),
            Expression::AllAny(e) => write!(f, "{}", e),
            Expression::In(e) => write!(f, "{}", e),
            Expression::QuantifiedSet(e) => write!(f, "{}", e),
            Expression::Between(e) => write!(f, "{}", e),
            Expression::Like(e) => write!(f, "{}", e),
            Expression::ScalarSubquery(e) => write!(f, "{}", e),
            Expression::ExpressionList(e) => write!(f, "{}", e),
            Expression::Case(e) => write!(f, "{}", e),
            Expression::Cast(e) => write!(f, "{}", e),
            Expression::FunctionCall(e) => write!(f, "{}", e),
            Expression::Aliased(e) => write!(f, "{}", e),
            Expression::Window(e) => write!(f, "{}", e),
            Expression::TableSource(e) => write!(f, "{}", e),
            Expression::JoinSource(e) => write!(f, "{}", e),
            Expression::SubquerySource(e) => write!(f, "{}", e),
            Expression::ValuesSource(e) => write!(f, "{}", e),
            Expression::FunctionTableSource(e) => write!(f, "{}", e),
            Expression::Star(e) => write!(f, "{}", e),
            Expression::QualifiedStar(e) => write!(f, "{}", e),
            Expression::Default(e) => write!(f, "{}", e),
        }
    }
}

impl Expression {
    /// Replaces each name, bare or qualified, that `binds` says reads the
    /// renamed column with the bare name `new`. A subquery is a scope of its
    /// own and keeps its names; every variant is matched, so a new one has
    /// to say what it reads
    pub fn rename_references(&mut self, binds: &dyn Fn(&Expression) -> bool, new: &str) {
        let each = |exprs: &mut [&mut Expression]| {
            for expr in exprs {
                expr.rename_references(binds, new);
            }
        };
        match self {
            Expression::Identifier(_) | Expression::QualifiedIdentifier(_) => {
                if binds(self) {
                    *self = Expression::Identifier(Identifier {
                        value: SmartString::from(new),
                        value_lower: SmartString::from(new.to_lowercase()),
                        position: self.position(),
                        quoted: false,
                    });
                }
            }
            Expression::Prefix(e) => e.right.rename_references(binds, new),
            Expression::Infix(e) => each(&mut [&mut *e.left, &mut *e.right]),
            Expression::List(e) => e
                .elements
                .iter_mut()
                .for_each(|e| e.rename_references(binds, new)),
            Expression::ExpressionList(e) => e
                .expressions
                .iter_mut()
                .for_each(|e| e.rename_references(binds, new)),
            Expression::AllAny(e) => e.left.rename_references(binds, new),
            Expression::In(e) => each(&mut [&mut *e.left, &mut *e.right]),
            Expression::QuantifiedSet(e) => e.left.rename_references(binds, new),
            Expression::Between(e) => each(&mut [&mut *e.expr, &mut *e.lower, &mut *e.upper]),
            Expression::Like(e) => {
                each(&mut [&mut *e.left, &mut *e.pattern]);
                if let Some(escape) = e.escape.as_deref_mut() {
                    escape.rename_references(binds, new);
                }
            }
            Expression::Case(e) => {
                if let Some(value) = e.value.as_deref_mut() {
                    value.rename_references(binds, new);
                }
                for when in &mut e.when_clauses {
                    each(&mut [&mut when.condition, &mut when.then_result]);
                }
                if let Some(other) = e.else_value.as_deref_mut() {
                    other.rename_references(binds, new);
                }
            }
            Expression::Cast(e) => e.expr.rename_references(binds, new),
            Expression::FunctionCall(call) => call.rename_references(binds, new),
            Expression::Aliased(e) => e.expression.rename_references(binds, new),
            Expression::Window(e) => {
                e.function.rename_references(binds, new);
                e.partition_by
                    .iter_mut()
                    .for_each(|e| e.rename_references(binds, new));
                e.order_by
                    .iter_mut()
                    .for_each(|o| o.expression.rename_references(binds, new));
            }
            Expression::Column(_)
            | Expression::IntegerLiteral(_)
            | Expression::FloatLiteral(_)
            | Expression::StringLiteral(_)
            | Expression::BooleanLiteral(_)
            | Expression::NullLiteral(_)
            | Expression::IntervalLiteral(_)
            | Expression::Parameter(_)
            | Expression::Exists(_)
            | Expression::ScalarSubquery(_)
            | Expression::TableSource(_)
            | Expression::JoinSource(_)
            | Expression::SubquerySource(_)
            | Expression::ValuesSource(_)
            | Expression::FunctionTableSource(_)
            | Expression::Star(_)
            | Expression::QualifiedStar(_)
            | Expression::Default(_) => {}
        }
    }

    /// Each direct operand of this expression, every field that holds one, in
    /// the order written: the one children rule, which `try_map_children`
    /// follows. A subquery's statement and a FROM entry are no operand
    pub fn try_for_each_child<'e, E>(
        &'e self,
        f: &mut impl FnMut(&'e Expression) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        match self {
            Expression::Prefix(PrefixExpression {
                token: _,
                operator: _,
                op_type: _,
                right,
            }) => f(right),
            Expression::Infix(InfixExpression {
                token: _,
                left,
                operator: _,
                op_type: _,
                right,
            }) => {
                f(left)?;
                f(right)
            }
            Expression::List(list) => {
                let ListExpression { token: _, elements } = &**list;
                elements.iter().try_for_each(f)
            }
            Expression::ExpressionList(list) => {
                let ExpressionList {
                    token: _,
                    expressions,
                } = &**list;
                expressions.iter().try_for_each(f)
            }
            Expression::AllAny(AllAnyExpression {
                token: _,
                left,
                operator: _,
                all_any_type: _,
                subquery: _,
            }) => f(left),
            // An IN list's members are the test's operands, not the list
            Expression::In(InExpression {
                token: _,
                left,
                right,
                not: _,
            }) => {
                f(left)?;
                match &**right {
                    Expression::List(list) => {
                        let ListExpression { token: _, elements } = &**list;
                        elements.iter().try_for_each(f)
                    }
                    Expression::ExpressionList(list) => {
                        let ExpressionList {
                            token: _,
                            expressions,
                        } = &**list;
                        expressions.iter().try_for_each(f)
                    }
                    other => f(other),
                }
            }
            Expression::QuantifiedSet(set) => {
                let QuantifiedSetExpression {
                    token: _,
                    left,
                    operator: _,
                    all: _,
                    members: _,
                    has_null: _,
                } = &**set;
                f(left)
            }
            Expression::Between(BetweenExpression {
                token: _,
                expr,
                lower,
                upper,
                not: _,
            }) => {
                f(expr)?;
                f(lower)?;
                f(upper)
            }
            Expression::Like(LikeExpression {
                token: _,
                left,
                pattern,
                operator: _,
                escape,
            }) => {
                f(left)?;
                f(pattern)?;
                escape.as_deref().map_or(Ok(()), f)
            }
            Expression::Case(case) => {
                let CaseExpression {
                    token: _,
                    value,
                    when_clauses,
                    else_value,
                } = &**case;
                if let Some(value) = value.as_deref() {
                    f(value)?;
                }
                for WhenClause {
                    token: _,
                    condition,
                    then_result,
                } in when_clauses
                {
                    f(condition)?;
                    f(then_result)?;
                }
                else_value.as_deref().map_or(Ok(()), f)
            }
            Expression::Cast(CastExpression {
                token: _,
                expr,
                type_name: _,
            }) => f(expr),
            Expression::FunctionCall(call) => call.try_for_each_operand(f),
            Expression::Aliased(AliasedExpression {
                token: _,
                expression,
                alias: _,
            }) => f(expression),
            Expression::Window(window) => {
                let WindowExpression {
                    token: _,
                    function,
                    window_ref: _,
                    partition_by,
                    order_by,
                    frame,
                } = &**window;
                function.try_for_each_operand(f)?;
                partition_by.iter().try_for_each(&mut *f)?;
                order_by.iter().try_for_each(|o| f(&o.expression))?;
                frame.iter().flat_map(WindowFrame::offsets).try_for_each(f)
            }
            Expression::Identifier(_)
            | Expression::QualifiedIdentifier(_)
            | Expression::Column(_)
            | Expression::IntegerLiteral(_)
            | Expression::FloatLiteral(_)
            | Expression::StringLiteral(_)
            | Expression::BooleanLiteral(_)
            | Expression::NullLiteral(_)
            | Expression::IntervalLiteral(_)
            | Expression::Parameter(_)
            | Expression::Exists(_)
            | Expression::ScalarSubquery(_)
            | Expression::TableSource(_)
            | Expression::JoinSource(_)
            | Expression::SubquerySource(_)
            | Expression::ValuesSource(_)
            | Expression::FunctionTableSource(_)
            | Expression::Star(_)
            | Expression::QualifiedStar(_)
            | Expression::Default(_) => Ok(()),
        }
    }

    /// Each window function of this expression outside its subqueries, in the
    /// order `try_for_each_child` meets them; one inside a window's operands
    /// belongs to that window
    pub fn try_for_each_window<'e, E>(
        &'e self,
        f: &mut impl FnMut(&'e WindowExpression) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        match self {
            Expression::Window(window) => f(window),
            other => other.try_for_each_child(&mut |child| child.try_for_each_window(f)),
        }
    }

    /// Whether this expression holds a window function outside its subqueries
    pub fn holds_window(&self) -> bool {
        self.try_for_each_window(&mut |_| Err(())).is_err()
    }

    /// This expression with each direct operand `try_for_each_child` names
    /// replaced by what `f` makes of it, the rest kept
    pub fn try_map_children<E>(
        &self,
        f: &mut impl FnMut(&Expression) -> std::result::Result<Expression, E>,
    ) -> std::result::Result<Expression, E> {
        fn boxed<E>(
            f: &mut impl FnMut(&Expression) -> std::result::Result<Expression, E>,
            e: &Expression,
        ) -> std::result::Result<Box<Expression>, E> {
            f(e).map(Box::new)
        }
        fn each<E>(
            f: &mut impl FnMut(&Expression) -> std::result::Result<Expression, E>,
            exprs: &[Expression],
        ) -> std::result::Result<Vec<Expression>, E> {
            exprs.iter().map(f).collect()
        }
        Ok(match self {
            Expression::Prefix(PrefixExpression {
                token,
                operator,
                op_type,
                right,
            }) => Expression::Prefix(PrefixExpression {
                token: token.clone(),
                operator: operator.clone(),
                op_type: *op_type,
                right: boxed(f, right)?,
            }),
            Expression::Infix(InfixExpression {
                token,
                left,
                operator,
                op_type,
                right,
            }) => Expression::Infix(InfixExpression {
                token: token.clone(),
                left: boxed(f, left)?,
                operator: operator.clone(),
                op_type: *op_type,
                right: boxed(f, right)?,
            }),
            Expression::List(list) => {
                let ListExpression { token, elements } = &**list;
                Expression::List(Box::new(ListExpression {
                    token: token.clone(),
                    elements: each(f, elements)?,
                }))
            }
            Expression::ExpressionList(list) => {
                let ExpressionList { token, expressions } = &**list;
                Expression::ExpressionList(Box::new(ExpressionList {
                    token: token.clone(),
                    expressions: each(f, expressions)?,
                }))
            }
            Expression::AllAny(AllAnyExpression {
                token,
                left,
                operator,
                all_any_type,
                subquery,
            }) => Expression::AllAny(AllAnyExpression {
                token: token.clone(),
                left: boxed(f, left)?,
                operator: operator.clone(),
                all_any_type: *all_any_type,
                subquery: subquery.clone(),
            }),
            Expression::In(InExpression {
                token,
                left,
                right,
                not,
            }) => {
                let left = boxed(f, left)?;
                let right = match &**right {
                    Expression::List(list) => {
                        let ListExpression { token, elements } = &**list;
                        Expression::List(Box::new(ListExpression {
                            token: token.clone(),
                            elements: each(f, elements)?,
                        }))
                    }
                    Expression::ExpressionList(list) => {
                        let ExpressionList { token, expressions } = &**list;
                        Expression::ExpressionList(Box::new(ExpressionList {
                            token: token.clone(),
                            expressions: each(f, expressions)?,
                        }))
                    }
                    other => f(other)?,
                };
                Expression::In(InExpression {
                    token: token.clone(),
                    left,
                    right: Box::new(right),
                    not: *not,
                })
            }
            Expression::QuantifiedSet(set) => {
                let QuantifiedSetExpression {
                    token,
                    left,
                    operator,
                    all,
                    members,
                    has_null,
                } = &**set;
                Expression::QuantifiedSet(Box::new(QuantifiedSetExpression {
                    token: token.clone(),
                    left: boxed(f, left)?,
                    operator: operator.clone(),
                    all: *all,
                    members: members.clone(),
                    has_null: *has_null,
                }))
            }
            Expression::Between(BetweenExpression {
                token,
                expr,
                lower,
                upper,
                not,
            }) => Expression::Between(BetweenExpression {
                token: token.clone(),
                expr: boxed(f, expr)?,
                lower: boxed(f, lower)?,
                upper: boxed(f, upper)?,
                not: *not,
            }),
            Expression::Like(LikeExpression {
                token,
                left,
                pattern,
                operator,
                escape,
            }) => Expression::Like(LikeExpression {
                token: token.clone(),
                left: boxed(f, left)?,
                pattern: boxed(f, pattern)?,
                operator: operator.clone(),
                escape: escape.as_deref().map(|e| boxed(f, e)).transpose()?,
            }),
            Expression::Case(case) => {
                let CaseExpression {
                    token,
                    value,
                    when_clauses,
                    else_value,
                } = &**case;
                let value = value.as_deref().map(|e| boxed(f, e)).transpose()?;
                let when_clauses = when_clauses
                    .iter()
                    .map(
                        |WhenClause {
                             token,
                             condition,
                             then_result,
                         }| {
                            Ok(WhenClause {
                                token: token.clone(),
                                condition: f(condition)?,
                                then_result: f(then_result)?,
                            })
                        },
                    )
                    .collect::<std::result::Result<_, E>>()?;
                Expression::Case(Box::new(CaseExpression {
                    token: token.clone(),
                    value,
                    when_clauses,
                    else_value: else_value.as_deref().map(|e| boxed(f, e)).transpose()?,
                }))
            }
            Expression::Cast(CastExpression {
                token,
                expr,
                type_name,
            }) => Expression::Cast(CastExpression {
                token: token.clone(),
                expr: boxed(f, expr)?,
                type_name: type_name.clone(),
            }),
            Expression::FunctionCall(call) => {
                Expression::FunctionCall(Box::new(call.try_map_operands(f)?))
            }
            Expression::Aliased(AliasedExpression {
                token,
                expression,
                alias,
            }) => Expression::Aliased(AliasedExpression {
                token: token.clone(),
                expression: boxed(f, expression)?,
                alias: alias.clone(),
            }),
            Expression::Window(window) => {
                let WindowExpression {
                    token,
                    function,
                    window_ref,
                    partition_by,
                    order_by,
                    frame,
                } = &**window;
                let function = Box::new(function.try_map_operands(f)?);
                let partition_by = each(f, partition_by)?;
                let order_by = map_order_by(f, order_by)?;
                let frame = match frame {
                    Some(WindowFrame { unit, start, end }) => {
                        let mut bound = |bound: &WindowFrameBound| {
                            Ok(match bound {
                                WindowFrameBound::Preceding(offset) => {
                                    WindowFrameBound::Preceding(boxed(f, offset)?)
                                }
                                WindowFrameBound::Following(offset) => {
                                    WindowFrameBound::Following(boxed(f, offset)?)
                                }
                                WindowFrameBound::CurrentRow => WindowFrameBound::CurrentRow,
                                WindowFrameBound::UnboundedPreceding => {
                                    WindowFrameBound::UnboundedPreceding
                                }
                                WindowFrameBound::UnboundedFollowing => {
                                    WindowFrameBound::UnboundedFollowing
                                }
                            })
                        };
                        let start = bound(start)?;
                        let end = end.as_ref().map(&mut bound).transpose()?;
                        Some(WindowFrame {
                            unit: *unit,
                            start,
                            end,
                        })
                    }
                    None => None,
                };
                Expression::Window(Box::new(WindowExpression {
                    token: token.clone(),
                    function,
                    window_ref: window_ref.clone(),
                    partition_by,
                    order_by,
                    frame,
                }))
            }
            Expression::Identifier(_)
            | Expression::QualifiedIdentifier(_)
            | Expression::Column(_)
            | Expression::IntegerLiteral(_)
            | Expression::FloatLiteral(_)
            | Expression::StringLiteral(_)
            | Expression::BooleanLiteral(_)
            | Expression::NullLiteral(_)
            | Expression::IntervalLiteral(_)
            | Expression::Parameter(_)
            | Expression::Exists(_)
            | Expression::ScalarSubquery(_)
            | Expression::TableSource(_)
            | Expression::JoinSource(_)
            | Expression::SubquerySource(_)
            | Expression::ValuesSource(_)
            | Expression::FunctionTableSource(_)
            | Expression::Star(_)
            | Expression::QualifiedStar(_)
            | Expression::Default(_) => self.clone(),
        })
    }

    /// Get the position of this expression
    pub fn position(&self) -> Position {
        match self {
            Expression::Identifier(e) => e.position,
            Expression::QualifiedIdentifier(e) => e.qualifier.position,
            Expression::Column(e) => e.name.position,
            Expression::IntegerLiteral(e) => e.token.position,
            Expression::FloatLiteral(e) => e.token.position,
            Expression::StringLiteral(e) => e.token.position,
            Expression::BooleanLiteral(e) => e.token.position,
            Expression::NullLiteral(e) => e.token.position,
            Expression::IntervalLiteral(e) => e.token.position,
            Expression::Parameter(e) => e.token.position,
            Expression::Prefix(e) => e.token.position,
            Expression::Infix(e) => e.token.position,
            Expression::List(e) => e.token.position,
            Expression::Exists(e) => e.token.position,
            Expression::AllAny(e) => e.token.position,
            Expression::In(e) => e.token.position,
            Expression::QuantifiedSet(e) => e.token.position,
            Expression::Between(e) => e.token.position,
            Expression::Like(e) => e.token.position,
            Expression::ScalarSubquery(e) => e.token.position,
            Expression::ExpressionList(e) => e.token.position,
            Expression::Case(e) => e.token.position,
            Expression::Cast(e) => e.token.position,
            Expression::FunctionCall(e) => e.token.position,
            Expression::Aliased(e) => e.token.position,
            Expression::Window(e) => e.token.position,
            Expression::TableSource(e) => e.token.position,
            Expression::JoinSource(e) => e.token.position,
            Expression::SubquerySource(e) => e.token.position,
            Expression::ValuesSource(e) => e.token.position,
            Expression::FunctionTableSource(e) => e.token.position,
            Expression::Star(e) => e.token.position,
            Expression::QualifiedStar(e) => e.token.position,
            Expression::Default(e) => e.token.position,
        }
    }
}
