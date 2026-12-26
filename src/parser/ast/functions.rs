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

//! Function calls, aliases and windows

use super::{Expression, Identifier, OrderByExpression};
use crate::common::SmartString;
use crate::parser::token::Token;
use std::fmt;

/// Function call
#[derive(Debug, Clone, PartialEq)]
pub struct FunctionCall {
    pub token: Token,
    pub function: SmartString,
    pub arguments: Vec<Expression>,
    pub is_distinct: bool,
    pub order_by: Vec<OrderByExpression>,
    /// FILTER clause for aggregate functions (e.g., COUNT(*) FILTER (WHERE condition))
    pub filter: Option<Box<Expression>>,
}

impl FunctionCall {
    /// The first of DISTINCT, ORDER BY and FILTER the call is written with,
    /// which shape the rows an aggregate reads
    pub fn aggregate_modifier(&self) -> Option<&'static str> {
        match () {
            _ if self.is_distinct => Some("DISTINCT"),
            _ if !self.order_by.is_empty() => Some("ORDER BY"),
            _ if self.filter.is_some() => Some("FILTER"),
            _ => None,
        }
    }

    /// `Expression::rename_references` over the call's arguments, FILTER and ORDER BY
    pub fn rename_references(&mut self, binds: &dyn Fn(&Expression) -> bool, new: &str) {
        self.arguments
            .iter_mut()
            .for_each(|e| e.rename_references(binds, new));
        if let Some(filter) = self.filter.as_deref_mut() {
            filter.rename_references(binds, new);
        }
        self.order_by
            .iter_mut()
            .for_each(|o| o.expression.rename_references(binds, new));
    }

    /// The call's operands as `Expression::try_for_each_child` names them:
    /// its arguments, FILTER and ORDER BY
    pub(super) fn try_for_each_operand<'e, E>(
        &'e self,
        f: &mut impl FnMut(&'e Expression) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        let FunctionCall {
            token: _,
            function: _,
            arguments,
            is_distinct: _,
            order_by,
            filter,
        } = self;
        arguments.iter().try_for_each(&mut *f)?;
        if let Some(filter) = filter.as_deref() {
            f(filter)?;
        }
        order_by.iter().try_for_each(|o| f(&o.expression))
    }

    /// The call with each operand replaced by what `f` makes of it
    pub(super) fn try_map_operands<E>(
        &self,
        f: &mut impl FnMut(&Expression) -> std::result::Result<Expression, E>,
    ) -> std::result::Result<FunctionCall, E> {
        let FunctionCall {
            token,
            function,
            arguments,
            is_distinct,
            order_by,
            filter,
        } = self;
        let arguments = arguments
            .iter()
            .map(&mut *f)
            .collect::<std::result::Result<_, E>>()?;
        let filter = match filter.as_deref() {
            Some(filter) => Some(Box::new(f(filter)?)),
            None => None,
        };
        Ok(FunctionCall {
            token: token.clone(),
            function: function.clone(),
            arguments,
            is_distinct: *is_distinct,
            order_by: map_order_by(f, order_by)?,
            filter,
        })
    }
}

/// `order_by` with each key replaced by what `f` makes of it
pub(super) fn map_order_by<E>(
    f: &mut impl FnMut(&Expression) -> std::result::Result<Expression, E>,
    order_by: &[OrderByExpression],
) -> std::result::Result<Vec<OrderByExpression>, E> {
    order_by
        .iter()
        .map(
            |OrderByExpression {
                 expression,
                 ascending,
                 nulls_first,
             }| {
                Ok(OrderByExpression {
                    expression: f(expression)?,
                    ascending: *ascending,
                    nulls_first: *nulls_first,
                })
            },
        )
        .collect()
}

impl fmt::Display for FunctionCall {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut args = String::new();
        if self.is_distinct && !self.arguments.is_empty() {
            args.push_str("DISTINCT ");
            args.push_str(&self.arguments[0].to_string());
            for arg in &self.arguments[1..] {
                args.push_str(", ");
                args.push_str(&arg.to_string());
            }
        } else {
            let arg_strs: Vec<String> = self
                .arguments
                .iter()
                .map(|a| {
                    if matches!(a, Expression::Star(_)) {
                        "*".to_string()
                    } else {
                        a.to_string()
                    }
                })
                .collect();
            args = arg_strs.join(", ");
        }
        if !self.order_by.is_empty() {
            args.push_str(" ORDER BY ");
            let order_strs: Vec<String> = self.order_by.iter().map(|o| o.to_string()).collect();
            args.push_str(&order_strs.join(", "));
        }
        write!(f, "{}({})", self.function, args)?;
        if let Some(filter) = &self.filter {
            write!(f, " FILTER (WHERE {})", filter)?;
        }
        Ok(())
    }
}

/// Aliased expression (expr AS alias)
#[derive(Debug, Clone, PartialEq)]
pub struct AliasedExpression {
    pub token: Token,
    pub expression: Box<Expression>,
    pub alias: Identifier,
}

impl fmt::Display for AliasedExpression {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} AS {}", self.expression, self.alias)
    }
}

/// Window expression
#[derive(Debug, Clone, PartialEq)]
pub struct WindowExpression {
    pub token: Token,
    pub function: Box<FunctionCall>,
    /// Named window reference (e.g., OVER w)
    pub window_ref: Option<SmartString>,
    pub partition_by: Vec<Expression>,
    pub order_by: Vec<OrderByExpression>,
    pub frame: Option<WindowFrame>,
}

impl WindowExpression {
    /// The PARTITION BY, ORDER BY and frame the window runs with: a named
    /// window's partition, and its ORDER BY and frame where the OVER gives
    /// none of its own; None when it names no window of `defs`
    pub fn resolved<'a>(
        &'a self,
        defs: &'a [WindowDefinition],
    ) -> Option<(
        &'a [Expression],
        &'a [OrderByExpression],
        Option<&'a WindowFrame>,
    )> {
        if self.window_ref.is_none() {
            return Some((&self.partition_by, &self.order_by, self.frame.as_ref()));
        }
        let (_, def) = self.named(defs)?;
        let order_by = match self.order_by.is_empty() {
            true => &def.order_by,
            false => &self.order_by,
        };
        Some((
            &def.partition_by,
            order_by,
            self.frame.as_ref().or(def.frame.as_ref()),
        ))
    }

    /// The window of `defs` its OVER names, and where it stands
    pub fn named<'a>(&self, defs: &'a [WindowDefinition]) -> Option<(usize, &'a WindowDefinition)> {
        let name = self.window_ref.as_deref()?;
        defs.iter()
            .enumerate()
            .find(|(_, def)| crate::common::names::eq_names(&def.name, name))
    }

    /// The offsets of the frame's bounds
    pub fn frame_offsets(&self) -> impl Iterator<Item = &Expression> {
        self.frame
            .iter()
            .flat_map(|frame| std::iter::once(&frame.start).chain(&frame.end))
            .filter_map(|bound| match bound {
                WindowFrameBound::Preceding(offset) | WindowFrameBound::Following(offset) => {
                    Some(offset.as_ref())
                }
                _ => None,
            })
    }
}

impl fmt::Display for WindowExpression {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut result = self.function.to_string();
        let extends_named = self.window_ref.is_some()
            && (!self.partition_by.is_empty() || !self.order_by.is_empty() || self.frame.is_some());
        if let (Some(win_ref), false) = (&self.window_ref, extends_named) {
            result.push_str(" OVER ");
            result.push_str(win_ref);
        } else {
            result.push_str(" OVER (");
            // OVER (w ...) names the window it builds on first
            if let Some(ref win_ref) = self.window_ref {
                result.push_str(win_ref);
                if !self.partition_by.is_empty()
                    || !self.order_by.is_empty()
                    || self.frame.is_some()
                {
                    result.push(' ');
                }
            }
            if !self.partition_by.is_empty() {
                result.push_str("PARTITION BY ");
                let parts: Vec<String> = self.partition_by.iter().map(|e| e.to_string()).collect();
                result.push_str(&parts.join(", "));
            }
            if !self.order_by.is_empty() {
                if !self.partition_by.is_empty() {
                    result.push(' ');
                }
                result.push_str("ORDER BY ");
                let orders: Vec<String> = self.order_by.iter().map(|o| o.to_string()).collect();
                result.push_str(&orders.join(", "));
            }
            if let Some(ref frame) = self.frame {
                result.push(' ');
                result.push_str(&frame.to_string());
            }
            result.push(')');
        }
        write!(f, "{}", result)
    }
}

/// Window frame specification
#[derive(Debug, Clone, PartialEq)]
pub struct WindowFrame {
    pub unit: WindowFrameUnit,
    pub start: WindowFrameBound,
    pub end: Option<WindowFrameBound>,
}

impl WindowFrame {
    /// The offsets of its bounds
    pub fn offsets(&self) -> impl Iterator<Item = &Expression> {
        std::iter::once(&self.start)
            .chain(&self.end)
            .filter_map(|bound| match bound {
                WindowFrameBound::Preceding(offset) | WindowFrameBound::Following(offset) => {
                    Some(offset.as_ref())
                }
                _ => None,
            })
    }

    /// The offsets of its bounds, to rewrite
    pub fn offsets_mut(&mut self) -> impl Iterator<Item = &mut Expression> {
        std::iter::once(&mut self.start)
            .chain(self.end.as_mut())
            .filter_map(|bound| match bound {
                WindowFrameBound::Preceding(offset) | WindowFrameBound::Following(offset) => {
                    Some(offset.as_mut())
                }
                _ => None,
            })
    }
}

impl fmt::Display for WindowFrame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let unit = match self.unit {
            WindowFrameUnit::Rows => "ROWS",
            WindowFrameUnit::Range => "RANGE",
        };
        if let Some(ref end) = self.end {
            write!(f, "{} BETWEEN {} AND {}", unit, self.start, end)
        } else {
            write!(f, "{} {}", unit, self.start)
        }
    }
}

/// Window frame unit
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowFrameUnit {
    Rows,
    Range,
}

/// Window frame bound
#[derive(Debug, Clone, PartialEq)]
pub enum WindowFrameBound {
    CurrentRow,
    UnboundedPreceding,
    UnboundedFollowing,
    Preceding(Box<Expression>),
    Following(Box<Expression>),
}

impl fmt::Display for WindowFrameBound {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WindowFrameBound::CurrentRow => write!(f, "CURRENT ROW"),
            WindowFrameBound::UnboundedPreceding => write!(f, "UNBOUNDED PRECEDING"),
            WindowFrameBound::UnboundedFollowing => write!(f, "UNBOUNDED FOLLOWING"),
            WindowFrameBound::Preceding(e) => write!(f, "{} PRECEDING", e),
            WindowFrameBound::Following(e) => write!(f, "{} FOLLOWING", e),
        }
    }
}

/// Named window definition (WINDOW w AS (...))
#[derive(Debug, Clone, PartialEq)]
pub struct WindowDefinition {
    pub name: SmartString,
    pub partition_by: Vec<Expression>,
    pub order_by: Vec<OrderByExpression>,
    pub frame: Option<WindowFrame>,
}

impl WindowDefinition {
    /// Every expression it holds: its PARTITION BY and ORDER BY keys and its
    /// frame's offsets
    pub fn expressions(&self) -> impl Iterator<Item = &Expression> {
        self.partition_by
            .iter()
            .chain(self.order_by.iter().map(|ob| &ob.expression))
            .chain(self.frame.iter().flat_map(WindowFrame::offsets))
    }
}

impl fmt::Display for WindowDefinition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut result = format!("{} AS (", self.name);
        if !self.partition_by.is_empty() {
            result.push_str("PARTITION BY ");
            let parts: Vec<String> = self.partition_by.iter().map(|e| e.to_string()).collect();
            result.push_str(&parts.join(", "));
        }
        if !self.order_by.is_empty() {
            if !self.partition_by.is_empty() {
                result.push(' ');
            }
            result.push_str("ORDER BY ");
            let orders: Vec<String> = self.order_by.iter().map(|o| o.to_string()).collect();
            result.push_str(&orders.join(", "));
        }
        if let Some(ref frame) = self.frame {
            result.push(' ');
            result.push_str(&frame.to_string());
        }
        result.push(')');
        write!(f, "{}", result)
    }
}
