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

//! The value a column's stored DEFAULT text gives, read as the column's type

use super::once::evaluate_with;
use crate::core::{DataType, Error, Result, Value};
use crate::functions::global_registry;
use crate::parser::parse_stored_expression;

/// Validate type coercion didn't silently fail.
/// Returns an error if a non-null value became null during coercion.
pub(crate) fn validate_coercion(
    original: &Value,
    coerced: &Value,
    column_name: &str,
    target_type: DataType,
    vector_dimensions: u16,
) -> Result<()> {
    // If original was non-null but coerced is null, the conversion failed
    if !original.is_null() && coerced.is_null() {
        return Err(Error::Type(format!(
            "cannot convert value '{}' to {:?} for column '{}'",
            original, target_type, column_name
        )));
    }
    if target_type == DataType::Vector {
        coerced.check_vector_column(column_name, vector_dimensions, true)?;
    }
    Ok(())
}

/// The error `validate_coercion` raises for a value `column_name`'s type
/// cannot read, for a DEFAULT of that value
#[cold]
#[inline(never)]
pub(crate) fn unconvertible_default(
    value: &Value,
    target_type: DataType,
    column_name: &str,
) -> Error {
    let unread = Value::Null(target_type);
    validate_coercion(value, &unread, column_name, target_type, 0)
        .err()
        .unwrap_or_else(|| Error::internal("a NULL default is taken as it is"))
}

/// The value of column `column`'s default text, evaluated once; an
/// error when the column's type cannot read it
pub(crate) fn evaluate_default_expr(
    default_expr: &str,
    column: &str,
    target_type: crate::core::DataType,
) -> Result<Value> {
    let expr = parse_stored_expression(default_expr, "default", column)?;
    evaluate_parsed_default(&expr, column, target_type)
}

/// The value a DEFAULT text kept without its value gives, computed as
/// [`evaluate_default_expr`] does; none for a text that does not
/// evaluate, or whose value depends on when it is evaluated
pub(crate) fn default_of_stored_text(
    default_expr: &str,
    column: &str,
    target_type: crate::core::DataType,
) -> Option<Value> {
    let expr = parse_stored_expression(default_expr, "default", column).ok()?;
    let registry = crate::functions::registry::global_registry();
    if super::volatility::expression_volatility(&expr, registry)
        != crate::functions::Volatility::Fixed
    {
        return None;
    }
    evaluate_parsed_default(&expr, column, target_type).ok()
}

fn evaluate_parsed_default(
    expr: &crate::parser::ast::Expression,
    column: &str,
    target_type: crate::core::DataType,
) -> Result<Value> {
    // Constant expression - no row context needed
    let value = evaluate_with(expr, global_registry(), &[], None)?;
    match value.try_coerce_to_type(target_type)? {
        read if !value.is_null() && read.is_null() => {
            Err(unconvertible_default(&value, target_type, column))
        }
        read => Ok(read),
    }
}
