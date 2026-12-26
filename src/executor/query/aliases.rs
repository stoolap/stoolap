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

use crate::common::names::eq_names;
use crate::common::KeyMap;
use crate::core::Result;
use crate::executor::utils::bare_name;
use crate::executor::Executor;
use crate::functions::global_registry;
use crate::parser::ast::{Expression, FunctionCall, Identifier, InfixExpression, SelectStatement};

/// Whether `id` is the alias of a SELECT item of `stmt`
pub(super) fn select_alias(stmt: &SelectStatement, id: &Identifier) -> bool {
    (stmt.columns.iter())
        .any(|item| matches!(item, Expression::Aliased(a) if a.alias.value_lower == id.value_lower))
}

/// A SELECT item without its aliases
pub(super) fn unaliased_item(mut expr: &Expression) -> &Expression {
    while let Expression::Aliased(aliased) = expr {
        expr = &aliased.expression;
    }
    expr
}

pub(super) fn is_star_item(expr: &Expression) -> bool {
    matches!(expr, Expression::Star(_) | Expression::QualifiedStar(_))
}

impl Executor {
    /// Build a map of column aliases to their underlying expressions from SELECT columns
    /// Build alias map, optionally excluding aliases that shadow real table columns.
    ///
    /// In SQL, WHERE is evaluated before SELECT, so WHERE references table columns,
    /// not SELECT aliases. When an alias name matches a real column name, the column
    /// must take priority in WHERE context. Pass `base_columns` to exclude such aliases.
    pub(in crate::executor) fn build_alias_map_excluding<'a>(
        columns: &'a [Expression],
        base_columns: Option<&[String]>,
    ) -> KeyMap<String, &'a Expression> {
        // Count aliases first to pre-size HashMap and avoid rehashing
        let alias_count = columns
            .iter()
            .filter(|e| matches!(e, Expression::Aliased(_)))
            .count();

        if alias_count == 0 {
            return KeyMap::default();
        }

        let mut alias_map = KeyMap::with_capacity_and_hasher(alias_count, Default::default());
        for col_expr in columns {
            if let Expression::Aliased(aliased) = col_expr {
                let alias_name = aliased.alias.value_lower.to_string();

                // Skip aliases that shadow real table column names.
                // In standard SQL, WHERE references FROM columns, not SELECT aliases.
                // When alias "time" shadows column "time", WHERE time >= '...' must
                // reference the column, not the aliased expression.
                if let Some(base_cols) = base_columns {
                    // Check both fully qualified ("t.time") and unqualified ("time") names.
                    // Join columns are qualified (e.g., "t1.time"), but aliases are
                    // unqualified (e.g., "time"), so we must also compare against
                    // the part after the dot.
                    if base_cols
                        .iter()
                        .any(|c| eq_names(c, &alias_name) || eq_names(bare_name(c), &alias_name))
                    {
                        continue;
                    }
                }

                // Store reference instead of clone - avoids expensive Expression clone/drop
                alias_map.insert(alias_name, aliased.expression.as_ref());
            }
        }
        alias_map
    }

    /// A predicate over the join's `columns` with the SELECT aliases it names
    /// spelled as their expressions, None when there is none to spell; an
    /// alias a column of the join holds stays that column
    pub(super) fn with_select_aliases(
        stmt: &SelectStatement,
        predicate: &Expression,
        columns: &[String],
    ) -> Option<Expression> {
        let alias_map = Self::build_alias_map_excluding(&stmt.columns, Some(columns));
        (!alias_map.is_empty()).then(|| Self::substitute_aliases(predicate, &alias_map))
    }

    /// Binds a WHERE that keeps no row over the `columns` it would filter,
    /// as the filter of their rows would, without reading one: a column it
    /// cannot find is the error the filter gives
    pub(super) fn bind_empty_where(
        stmt: &SelectStatement,
        where_clause: &Expression,
        columns: &[String],
    ) -> Result<()> {
        let resolved = Self::with_select_aliases(stmt, where_clause, columns);
        let predicate = resolved.as_ref().unwrap_or(where_clause);
        super::aggregation::compile_over_slots(
            predicate,
            columns,
            global_registry(),
            None,
            false,
            None,
        )
        .map(|_| ())
    }

    /// Whether alias substitution recurses into the ordinary operands
    pub(in crate::executor) fn alias_substitution_operands(expr: &Expression) -> bool {
        matches!(
            expr,
            Expression::Infix(_)
                | Expression::Prefix(_)
                | Expression::Between(_)
                | Expression::In(_)
                | Expression::AllAny(_)
                | Expression::Case(_)
                | Expression::List(_)
                | Expression::ExpressionList(_)
                | Expression::Cast(_)
                | Expression::Like(_)
        )
    }

    /// Substitute column aliases in an expression with their underlying expressions
    pub(in crate::executor) fn substitute_aliases(
        expr: &Expression,
        alias_map: &KeyMap<String, &Expression>,
    ) -> Expression {
        // Cloned only where an alias matches
        let read = &mut |name: &str| {
            Ok::<_, std::convert::Infallible>(alias_map.get(name).map(|item| (*item).clone()))
        };
        match Self::try_substitute_aliases(expr, &|_| false, read) {
            Ok(expr) => expr,
            Err(never) => match never {},
        }
    }

    /// [`Self::substitute_aliases`] with what `read` gives for each bare name,
    /// asked left to right, but the right side first where `right_first` says
    /// so; None leaves the name
    pub(in crate::executor) fn try_substitute_aliases<E>(
        expr: &Expression,
        right_first: &dyn Fn(&InfixExpression) -> bool,
        read: &mut dyn FnMut(&str) -> std::result::Result<Option<Expression>, E>,
    ) -> std::result::Result<Expression, E> {
        Ok(match expr {
            Expression::Infix(infix) if right_first(infix) => {
                let right = Self::try_substitute_aliases(&infix.right, right_first, read)?;
                let left = Self::try_substitute_aliases(&infix.left, right_first, read)?;
                Expression::Infix(InfixExpression {
                    token: infix.token.clone(),
                    left: Box::new(left),
                    operator: infix.operator.clone(),
                    op_type: infix.op_type,
                    right: Box::new(right),
                })
            }
            Expression::Identifier(id) => {
                read(id.value_lower.as_str())?.unwrap_or_else(|| expr.clone())
            }
            Expression::FunctionCall(func) => Expression::FunctionCall(Box::new(FunctionCall {
                token: func.token.clone(),
                function: func.function.clone(),
                arguments: func
                    .arguments
                    .iter()
                    .map(|e| Self::try_substitute_aliases(e, right_first, read))
                    .collect::<std::result::Result<_, E>>()?,
                is_distinct: func.is_distinct,
                order_by: func.order_by.clone(),
                filter: func.filter.clone(),
            })),
            other if Self::alias_substitution_operands(other) => {
                other.try_map_children(&mut |child| {
                    Self::try_substitute_aliases(child, right_first, read)
                })?
            }
            _ => expr.clone(),
        })
    }
}
