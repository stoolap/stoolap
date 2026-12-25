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

//! An expression as the text that names its column, and the column text of
//! a qualified name

use super::ast::{Expression, InfixOperator};
use super::token::{Position, Token, TokenType};

/// `function_call_to_string` before `name_text`, as `written_text` nests it
pub(crate) fn written_call(func: &crate::parser::ast::FunctionCall) -> String {
    let args: Vec<String> = func.arguments.iter().map(written_text).collect();
    let distinct = if func.is_distinct { "DISTINCT " } else { "" };
    format!("{}({}{})", func.function, distinct, args.join(", "))
}

/// The name `item_name` gives an alias or a column, as the item spells it;
/// None for an item named as written
pub fn item_spelled_name(expr: &Expression) -> Option<&str> {
    match expr {
        Expression::Aliased(aliased) => Some(aliased.alias.value.as_str()),
        Expression::Identifier(id) => Some(id.value.as_str()),
        Expression::QualifiedIdentifier(qid) => Some(qid.name.value.as_str()),
        _ => None,
    }
}

/// Convert expression to string representation.
/// Used for expression alias matching and display purposes.
pub fn expression_to_string(expr: &Expression) -> String {
    name_text(written_text(expr))
}

/// `text` as a column name: no qualifier separator, which a text value may
/// hold, and still apart from every other text. U+FFFD escapes, so the
/// separator shows as U+FFFD then `1`, and U+FFFD itself shows twice
pub(crate) fn name_text(text: String) -> String {
    const ESCAPE: char = '\u{FFFD}';
    if !text.contains([QUALIFIER_SEP, ESCAPE]) {
        return text;
    }
    let mut name = String::with_capacity(text.len() + 4);
    for c in text.chars() {
        match c {
            QUALIFIER_SEP => name.extend([ESCAPE, '1']),
            ESCAPE => name.extend([ESCAPE, ESCAPE]),
            c => name.push(c),
        }
    }
    name
}

fn written_text(expr: &Expression) -> String {
    match expr {
        // A name as the statement's own text spells it, quoted where it must be
        Expression::Identifier(id) => id.to_string(),
        Expression::QualifiedIdentifier(qid) => qid.to_string(),
        Expression::IntegerLiteral(lit) => lit.value.to_string(),
        Expression::FloatLiteral(lit) => lit.value.to_string(),
        Expression::StringLiteral(lit) => lit.to_string(),
        Expression::BooleanLiteral(lit) => lit.value.to_string(),
        Expression::FunctionCall(func) => written_call(func),
        // An operand bound less tightly than its operator keeps its
        // parentheses, or (a + b) * 2 and a + b * 2 would read the same; a
        // right operand of the same precedence keeps them too unless it is
        // the same associative operator, or a * (b % 3) and a * b % 3 would
        Expression::Infix(infix) => {
            let precedence = infix_precedence(&infix.op_type);
            let side = |operand: &Expression, on_the_right: bool| -> String {
                let text = written_text(operand);
                match operand {
                    Expression::Infix(inner) => {
                        let inner_precedence = infix_precedence(&inner.op_type);
                        // Arithmetic is not associative in floats or at the
                        // limits of an integer, so only these fold
                        let same_associative = inner.op_type == infix.op_type
                            && matches!(
                                infix.op_type,
                                InfixOperator::Or
                                    | InfixOperator::And
                                    | InfixOperator::Xor
                                    | InfixOperator::Concat
                            );
                        if inner_precedence < precedence
                            || (on_the_right && inner_precedence == precedence && !same_associative)
                        {
                            format!("({text})")
                        } else {
                            text
                        }
                    }
                    _ => text,
                }
            };
            format!(
                "{} {} {}",
                side(&infix.left, false),
                infix.operator,
                side(&infix.right, true)
            )
        }
        Expression::Prefix(prefix) => {
            let operand = written_text(&prefix.right);
            let operand = match prefix.right.as_ref() {
                Expression::Infix(_) => format!("({operand})"),
                _ => operand,
            };
            if prefix.operator == "-" || prefix.operator == "+" {
                format!("{}{}", prefix.operator, operand)
            } else {
                format!("{} {}", prefix.operator, operand)
            }
        }
        Expression::Cast(cast) => {
            format!("CAST({} AS {})", written_text(&cast.expr), cast.type_name)
        }
        // The call as an aggregate names it, then OVER as the query wrote it
        Expression::Window(window) => {
            let mut parts: Vec<String> = Vec::new();
            if !window.partition_by.is_empty() {
                let keys: Vec<String> = window.partition_by.iter().map(written_text).collect();
                parts.push(format!("PARTITION BY {}", keys.join(", ")));
            }
            if !window.order_by.is_empty() {
                let keys: Vec<String> = window.order_by.iter().map(order_key_to_string).collect();
                parts.push(format!("ORDER BY {}", keys.join(", ")));
            }
            if let Some(frame) = &window.frame {
                parts.push(frame.to_string());
            }
            let over = match (&window.window_ref, parts.is_empty()) {
                (Some(name), true) => name.to_string(),
                (name, _) => {
                    let name = name.iter().map(|n| n.to_string());
                    format!("({})", name.chain(parts).collect::<Vec<_>>().join(" "))
                }
            };
            format!("{} OVER {}", written_call(&window.function), over)
        }
        _ => format!("{}", expr),
    }
}

/// An ORDER BY key as written: ASC is the default and is left out
fn order_key_to_string(key: &crate::parser::ast::OrderByExpression) -> String {
    let mut text = written_text(&key.expression);
    if !key.ascending {
        text.push_str(" DESC");
    }
    match key.nulls_first {
        Some(true) => text.push_str(" NULLS FIRST"),
        Some(false) => text.push_str(" NULLS LAST"),
        None => {}
    }
    text
}

/// How tightly an infix operator binds, higher first
fn infix_precedence(op: &InfixOperator) -> u8 {
    match op {
        InfixOperator::Or => 1,
        InfixOperator::And | InfixOperator::Xor => 2,
        InfixOperator::Multiply | InfixOperator::Divide | InfixOperator::Modulo => 5,
        InfixOperator::Add | InfixOperator::Subtract | InfixOperator::Concat => 4,
        _ => 3,
    }
}

/// What separates a column's qualifier from its own name in the column
/// text the executor binds by. No identifier holds it, so a dot inside a
/// quoted qualifier or name never splits them otherwise. A caller handing
/// column names to the compiler names a qualified column with `qualified`
pub const QUALIFIER_SEP: char = '\u{1F}';

/// The column text of `name` read through the FROM entry `qualifier`
pub fn qualified(qualifier: &str, name: &str) -> String {
    let mut column = String::with_capacity(qualifier.len() + 1 + name.len());
    column.push_str(qualifier);
    column.push(QUALIFIER_SEP);
    column.push_str(name);
    column
}

/// A column text's qualifier and own name; None for a column no FROM
/// entry qualifies, whatever dots its name holds
#[inline]
pub fn split_qualified(column: &str) -> Option<(&str, &str)> {
    column.split_once(QUALIFIER_SEP)
}

/// Helper to create a dummy token for internal AST construction.
#[inline]
pub fn dummy_token(literal: &str, token_type: TokenType) -> Token {
    Token::new(token_type, literal, Position::default())
}
