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

//! The value a literal stands for, the type a name spells, and a constant
//! as the column it is compared with reads it

use crate::core::{DataType, Value};
use crate::parser::ast::{
    BooleanLiteral, CastExpression, Expression, FloatLiteral, IntegerLiteral, NullLiteral,
    StringLiteral,
};
use crate::parser::text::dummy_token;
use crate::parser::token::TokenType;

/// Extract a literal value from an expression.
/// Converts AST literal expressions to runtime Values.
/// Note: double-quoted identifiers are NOT treated as literals here.
/// They may refer to actual column names, so pushdown should not assume
/// they are string constants. The VM/compiler handles them correctly via
/// column-resolution-first-then-string-fallback.
#[inline]
pub fn extract_literal_value(expr: &Expression) -> Option<Value> {
    match expr {
        Expression::IntegerLiteral(i) => Some(Value::Integer(i.value)),
        Expression::FloatLiteral(f) => Some(Value::Float(f.value)),
        Expression::StringLiteral(s) => Some(string_literal_value(s)),
        Expression::BooleanLiteral(b) => Some(Value::Boolean(b.value)),
        Expression::NullLiteral(_) => Some(Value::Null(DataType::Text)),
        _ => None,
    }
}

/// The value a string literal stands for: a TIMESTAMP for `TIMESTAMP '...'`,
/// `DATETIME '...'` and `DATE '...'` when the text parses, a TEXT otherwise
pub fn string_literal_value(lit: &StringLiteral) -> Value {
    lit.type_hint
        .as_deref()
        .and_then(|hint| crate::core::value::typed_literal_timestamp(hint, &lit.value))
        .unwrap_or_else(|| Value::Text(lit.value.clone()))
}

/// Convert type string to DataType.
/// Handles common SQL type names like INTEGER, VARCHAR, BOOLEAN, etc.
pub fn string_to_datatype(type_str: &str) -> DataType {
    let upper = type_str.to_uppercase();
    match upper.as_str() {
        "INTEGER" | "INT" | "BIGINT" | "SMALLINT" | "TINYINT" => DataType::Integer,
        "FLOAT" | "DOUBLE" | "REAL" | "DECIMAL" | "NUMERIC" => DataType::Float,
        "TEXT" | "VARCHAR" | "CHAR" | "STRING" => DataType::Text,
        "BOOLEAN" | "BOOL" => DataType::Boolean,
        "TIMESTAMP" | "DATETIME" | "DATE" | "TIME" => DataType::Timestamp,
        "JSON" | "JSONB" => DataType::Json,
        _ => {
            // Handle VECTOR or VECTOR(N) pattern
            if upper.starts_with("VECTOR") {
                DataType::Vector
            } else {
                DataType::Text
            }
        }
    }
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
            match crate::core::value::lossless_float_key(*f) {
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

/// Whether the scan compares values of `data_type` by the predicate rule;
/// a JSON or VECTOR comparison is left to the program
pub(crate) fn scan_compares(data_type: crate::core::DataType) -> bool {
    !matches!(
        data_type,
        crate::core::DataType::Json | crate::core::DataType::Vector
    )
}

/// Convert a Value to an Expression for use in subquery result replacement
/// and other internal AST manipulation.
pub fn value_to_expression(v: &Value) -> Expression {
    match v {
        Value::Integer(i) => Expression::IntegerLiteral(IntegerLiteral {
            token: dummy_token(&i.to_string(), TokenType::Integer),
            value: *i,
        }),
        Value::Float(f) => Expression::FloatLiteral(FloatLiteral {
            token: dummy_token(&f.to_string(), TokenType::Float),
            value: *f,
        }),
        Value::Text(s) => Expression::StringLiteral(StringLiteral {
            token: dummy_token(&format!("'{}'", s), TokenType::String),
            value: s.as_str().into(),
            type_hint: None,
        }),
        Value::Boolean(b) => Expression::BooleanLiteral(BooleanLiteral {
            token: dummy_token(if *b { "TRUE" } else { "FALSE" }, TokenType::Keyword),
            value: *b,
        }),
        Value::Null(_) => Expression::NullLiteral(NullLiteral {
            token: dummy_token("NULL", TokenType::Keyword),
        }),
        // A timestamp keeps its type through the literal's hint, the way
        // TIMESTAMP '...' does when written
        Value::Timestamp(_) => Expression::StringLiteral(StringLiteral {
            token: dummy_token(&format!("TIMESTAMP '{}'", v), TokenType::String),
            value: v.to_string().into(),
            type_hint: Some("TIMESTAMP".into()),
        }),
        // JSON and a vector keep theirs through an explicit CAST; a hint
        // alone would read as the loose one the parser puts on any text
        // shaped like an object
        Value::Extension(_) => {
            let type_name = match v.data_type() {
                crate::core::DataType::Vector => "VECTOR",
                _ => "JSON",
            };
            Expression::Cast(CastExpression {
                token: dummy_token("CAST", TokenType::Keyword),
                expr: Box::new(Expression::StringLiteral(StringLiteral {
                    token: dummy_token(&format!("'{}'", v), TokenType::String),
                    value: v.to_string().into(),
                    type_hint: None,
                })),
                type_name: type_name.into(),
            })
        }
    }
}
