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

//! A conjunct that compares a column with a value, its column resolved

use crate::common::SmartString;
use crate::core::{DataType, Operator, Schema, Value};
use crate::expr::constant::{
    coerce_constant, extract_literal_value, scan_compares, value_to_expression,
};
use crate::parser::ast::Expression;
use crate::parser::comparison::{flip_operator, infix_to_operator};

/// `column operator value` with the column resolved at preparation; only
/// the value is bound per call
#[derive(Debug, Clone)]
pub struct PreparedComparison {
    pub(crate) column: SmartString,
    pub(crate) index: usize,
    data_type: DataType,
    pub(crate) operator: Operator,
    value: PreparedValue,
}

#[derive(Debug, Clone)]
pub(crate) enum PreparedValue {
    Const(Value),
    /// A parameter or a slot, zero-based
    Slot(usize),
}

impl PreparedComparison {
    /// The conjunct as `own column operator value`, when it is one
    pub(crate) fn from_conjunct(conjunct: &Expression, schema: &Schema) -> Option<Self> {
        let Expression::Infix(infix) = conjunct else {
            return None;
        };
        let operator = infix_to_operator(infix.op_type)?;
        for (column, value, operator) in [
            (&infix.left, &infix.right, operator),
            (&infix.right, &infix.left, flip_operator(operator)),
        ] {
            let Some(column) = bound_column(column) else {
                continue;
            };
            let value = match value.as_ref() {
                Expression::Parameter(p) if p.index > 0 => PreparedValue::Slot(p.index - 1),
                other => PreparedValue::Const(extract_literal_value(other)?),
            };
            let read = schema.columns.get(column)?;
            if !scan_compares(read.data_type) {
                return None;
            }
            return Some(Self {
                column: SmartString::new(&read.name),
                index: column,
                data_type: read.data_type,
                operator,
                value,
            });
        }
        None
    }

    /// Whether it is `column = value` on the column at `index`
    pub(crate) fn equates(&self, index: usize) -> bool {
        self.index == index && self.operator == Operator::Eq
    }

    /// The position of the column compared
    pub(crate) fn column(&self) -> usize {
        self.index
    }

    /// The integer this call compares against, by [`Self::value`]'s rule;
    /// an integer is read as it is
    pub(crate) fn integer(&self, params: &[Value]) -> Option<i64> {
        let value = match &self.value {
            PreparedValue::Const(value) => value,
            PreparedValue::Slot(slot) => params.get(*slot)?,
        };
        match value {
            Value::Integer(key) => Some(*key),
            _ => match self.value(params)? {
                Value::Integer(key) => Some(key),
                _ => None,
            },
        }
    }

    /// The comparison as EXPLAIN shows it
    pub(crate) fn describe(&self) -> String {
        match &self.value {
            PreparedValue::Const(value) => {
                format!("{} = {}", self.column, value_to_expression(value))
            }
            PreparedValue::Slot(slot) => format!("{} = ${}", self.column, slot + 1),
        }
    }

    /// The value this call compares against, as the scan reads it, or
    /// None when the scan cannot read it by the comparison's own rule
    pub(crate) fn value(&self, params: &[Value]) -> Option<Value> {
        let value = match &self.value {
            PreparedValue::Const(value) => value.clone(),
            PreparedValue::Slot(slot) => params.get(*slot)?.clone(),
        };
        coerce_constant(Some(self.data_type), value)
    }

    /// Whether the value compared with is NULL, which equals no row
    pub(crate) fn compares_null(&self, params: &[Value]) -> bool {
        match &self.value {
            PreparedValue::Const(value) => value.is_null(),
            PreparedValue::Slot(slot) => params.get(*slot).is_some_and(Value::is_null),
        }
    }
}

/// The column of its scope's row a name the builder bound reads
pub(crate) fn bound_column(expr: &Expression) -> Option<usize> {
    match expr {
        Expression::Column(c) => Some(c.index as usize),
        _ => None,
    }
}
