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

use super::stack::STACK_INLINE_CAPACITY;
use super::*;
use crate::common::CompactArc;
use crate::core::predicate::PredicateSet;
use crate::core::ValueSet;
use crate::expr::ops::CompareOp;
use crate::Row;
use std::sync::Arc;

fn pset(set: ValueSet, has_null: bool) -> CompactArc<PredicateSet> {
    CompactArc::new(PredicateSet::new(CompactArc::new(set), has_null))
}

#[test]
fn test_simple_comparison() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadColumn(0),
        Op::LoadConst(Value::Integer(5)),
        Op::Gt,
        Op::Return,
    ]);

    // Test with row where column 0 > 5
    let row = Row::from_values(vec![Value::Integer(10)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));

    // Test with row where column 0 <= 5
    let row = Row::from_values(vec![Value::Integer(3)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(false));
}

#[test]
fn test_and_short_circuit() {
    let mut vm = ExprVM::new();
    // WHERE col0 > 5 AND col1 < 10
    let program = Program::new(vec![
        Op::LoadColumn(0),
        Op::LoadConst(Value::Integer(5)),
        Op::Gt,
        Op::And(8), // Jump to return false if first condition is false
        Op::LoadColumn(1),
        Op::LoadConst(Value::Integer(10)),
        Op::Lt,
        Op::AndFinalize,
        Op::Return,
    ]);

    let row = Row::from_values(vec![Value::Integer(10), Value::Integer(5)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));

    let row = Row::from_values(vec![Value::Integer(3), Value::Integer(5)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(false));
}

#[test]
fn test_in_set() {
    let mut vm = ExprVM::new();
    let set: ValueSet = [Value::Integer(1), Value::Integer(2), Value::Integer(3)]
        .into_iter()
        .collect();

    let program = Program::new(vec![
        Op::LoadColumn(0),
        Op::InSet(pset(set, false)),
        Op::Return,
    ]);

    let row = Row::from_values(vec![Value::Integer(2)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));

    let row = Row::from_values(vec![Value::Integer(5)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(false));
}

// =========================================================================
// ExecuteContext tests
// =========================================================================

#[test]
fn test_context_new() {
    let row = Row::from_values(vec![Value::Integer(1), Value::Text("test".into())]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(ctx.row.len(), 2);
    assert!(ctx.row2.is_none());
    assert!(ctx.params.is_empty());
}

#[test]
fn test_context_for_join() {
    let row1 = Row::from_values(vec![Value::Integer(1)]);
    let row2 = Row::from_values(vec![Value::Integer(2)]);
    let ctx = ExecuteContext::for_join(&row1, &row2);
    assert_eq!(ctx.row.len(), 1);
    assert!(ctx.row2.is_some());
    assert_eq!(*ctx.row2.unwrap().get(0).unwrap(), Value::Integer(2));
}

#[test]
fn test_context_with_params() {
    let row = Row::from_values(vec![Value::Integer(1)]);
    let params = vec![Value::Text("param1".into())];
    let ctx = ExecuteContext::new(&row).with_run(&params, None, None);
    assert_eq!(ctx.params.len(), 1);
}

#[test]
fn test_context_with_transaction_id() {
    let row = Row::from_values(vec![Value::Integer(1)]);
    let ctx = ExecuteContext::new(&row).with_run(&[], Some(12345), None);
    assert_eq!(ctx.transaction_id, Some(12345));
}

// =========================================================================
// ExprVM creation tests
// =========================================================================

#[test]
fn test_vm_new() {
    let vm = ExprVM::new();
    assert_eq!(vm.args_buffer.len(), 0);
}

#[test]
fn test_vm_default() {
    let vm = ExprVM::default();
    assert_eq!(vm.args_buffer.len(), 0);
}

// =========================================================================
// Load operations tests
// =========================================================================

#[test]
fn test_load_column() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![Op::LoadColumn(1), Op::Return]);
    let row = Row::from_values(vec![
        Value::Integer(10),
        Value::Integer(20),
        Value::Integer(30),
    ]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Integer(20));
}

#[test]
fn test_load_column_out_of_bounds() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![Op::LoadColumn(10), Op::Return]);
    let row = Row::from_values(vec![Value::Integer(1)]);
    let ctx = ExecuteContext::new(&row);
    // Out of bounds returns null
    assert!(vm.execute(&program, &ctx).unwrap().is_null());
}

#[test]
fn test_load_column2() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![Op::LoadColumn2(0), Op::Return]);
    let row1 = Row::from_values(vec![Value::Integer(1)]);
    let row2 = Row::from_values(vec![Value::Integer(2)]);
    let ctx = ExecuteContext::for_join(&row1, &row2);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Integer(2));
}

#[test]
fn test_load_const() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![Op::LoadConst(Value::Float(1.23)), Op::Return]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Float(1.23));
}

#[test]
fn test_load_param() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![Op::LoadParam(0), Op::Return]);
    let row = Row::new();
    let params = vec![Value::Text("hello".into())];
    let ctx = ExecuteContext::new(&row).with_run(&params, None, None);
    assert_eq!(
        vm.execute(&program, &ctx).unwrap(),
        Value::Text("hello".into())
    );
}

#[test]
fn test_load_param_without_a_value_is_an_error() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![Op::LoadParam(1), Op::Return]);
    let row = Row::new();
    let params = [Value::Integer(1)];
    let ctx = ExecuteContext::new(&row).with_run(&params, None, None);
    assert!(vm.execute(&program, &ctx).is_err());
}

#[test]
fn test_load_null() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![Op::LoadNull(DataType::Integer), Op::Return]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert!(vm.execute(&program, &ctx).unwrap().is_null());
}

// =========================================================================
// Comparison operations tests
// =========================================================================

#[test]
fn test_eq() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadConst(Value::Integer(5)),
        Op::LoadConst(Value::Integer(5)),
        Op::Eq,
        Op::Return,
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));
}

#[test]
fn test_ne() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadConst(Value::Integer(5)),
        Op::LoadConst(Value::Integer(10)),
        Op::Ne,
        Op::Return,
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));
}

#[test]
fn test_lt() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadConst(Value::Integer(3)),
        Op::LoadConst(Value::Integer(5)),
        Op::Lt,
        Op::Return,
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));
}

#[test]
fn test_le() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadConst(Value::Integer(5)),
        Op::LoadConst(Value::Integer(5)),
        Op::Le,
        Op::Return,
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));
}

#[test]
fn test_ge() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadConst(Value::Integer(5)),
        Op::LoadConst(Value::Integer(5)),
        Op::Ge,
        Op::Return,
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));
}

// =========================================================================
// Null checks tests
// =========================================================================

#[test]
fn test_is_null() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![Op::LoadColumn(0), Op::IsNull, Op::Return]);

    // Test with null
    let row = Row::from_values(vec![Value::Null(DataType::Integer)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));

    // Test with non-null
    let row = Row::from_values(vec![Value::Integer(5)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(false));
}

#[test]
fn test_is_not_null() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![Op::LoadColumn(0), Op::IsNotNull, Op::Return]);

    let row = Row::from_values(vec![Value::Integer(5)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));

    let row = Row::from_values(vec![Value::Null(DataType::Integer)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(false));
}

#[test]
fn test_is_distinct_from() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadColumn(0),
        Op::LoadColumn(1),
        Op::IsDistinctFrom,
        Op::Return,
    ]);

    // Two nulls are NOT distinct
    let row = Row::from_values(vec![
        Value::Null(DataType::Integer),
        Value::Null(DataType::Integer),
    ]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(false));

    // Null and non-null ARE distinct
    let row = Row::from_values(vec![Value::Null(DataType::Integer), Value::Integer(5)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));

    // Same values are NOT distinct
    let row = Row::from_values(vec![Value::Integer(5), Value::Integer(5)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(false));

    // Different values ARE distinct
    let row = Row::from_values(vec![Value::Integer(5), Value::Integer(10)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));
}

#[test]
fn test_is_not_distinct_from() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadColumn(0),
        Op::LoadColumn(1),
        Op::IsNotDistinctFrom,
        Op::Return,
    ]);

    // Two nulls ARE "not distinct"
    let row = Row::from_values(vec![
        Value::Null(DataType::Integer),
        Value::Null(DataType::Integer),
    ]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));

    // Same values ARE "not distinct"
    let row = Row::from_values(vec![Value::Integer(5), Value::Integer(5)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));
}

// =========================================================================
// Fused comparison operations tests
// =========================================================================

#[test]
fn test_eq_column_const() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![Op::EqColumnConst(0, Value::Integer(42)), Op::Return]);

    let row = Row::from_values(vec![Value::Integer(42)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));

    let row = Row::from_values(vec![Value::Integer(100)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(false));
}

#[test]
fn test_ne_column_const() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![Op::NeColumnConst(0, Value::Integer(42)), Op::Return]);

    let row = Row::from_values(vec![Value::Integer(100)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));
}

#[test]
fn test_lt_column_const() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![Op::LtColumnConst(0, Value::Integer(10)), Op::Return]);

    let row = Row::from_values(vec![Value::Integer(5)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));

    let row = Row::from_values(vec![Value::Integer(15)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(false));
}

#[test]
fn test_le_column_const() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![Op::LeColumnConst(0, Value::Integer(10)), Op::Return]);

    let row = Row::from_values(vec![Value::Integer(10)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));
}

#[test]
fn test_gt_column_const() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![Op::GtColumnConst(0, Value::Integer(10)), Op::Return]);

    let row = Row::from_values(vec![Value::Integer(15)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));
}

#[test]
fn test_ge_column_const() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![Op::GeColumnConst(0, Value::Integer(10)), Op::Return]);

    let row = Row::from_values(vec![Value::Integer(10)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));
}

#[test]
fn test_is_null_column() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![Op::IsNullColumn(0), Op::Return]);

    let row = Row::from_values(vec![Value::Null(DataType::Integer)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));

    let row = Row::from_values(vec![Value::Integer(1)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(false));
}

#[test]
fn test_is_not_null_column() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![Op::IsNotNullColumn(0), Op::Return]);

    let row = Row::from_values(vec![Value::Integer(1)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));
}

#[test]
fn test_between_column_const() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::BetweenColumnConst(0, Value::Integer(5), Value::Integer(15)),
        Op::Return,
    ]);

    let row = Row::from_values(vec![Value::Integer(10)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));

    let row = Row::from_values(vec![Value::Integer(20)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(false));

    // Edge case: value equals lower bound
    let row = Row::from_values(vec![Value::Integer(5)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));

    // Edge case: value equals upper bound
    let row = Row::from_values(vec![Value::Integer(15)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));
}

// =========================================================================
// Logical operations tests
// =========================================================================

#[test]
fn test_or_short_circuit() {
    let mut vm = ExprVM::new();
    // WHERE col0 = 1 OR col1 = 2
    let program = Program::new(vec![
        Op::LoadColumn(0),
        Op::LoadConst(Value::Integer(1)),
        Op::Eq,
        Op::Or(8), // Jump if first condition is true
        Op::LoadColumn(1),
        Op::LoadConst(Value::Integer(2)),
        Op::Eq,
        Op::OrFinalize,
        Op::Return,
    ]);

    // First condition true
    let row = Row::from_values(vec![Value::Integer(1), Value::Integer(0)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));

    // Second condition true
    let row = Row::from_values(vec![Value::Integer(0), Value::Integer(2)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));

    // Both conditions false
    let row = Row::from_values(vec![Value::Integer(0), Value::Integer(0)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(false));
}

#[test]
fn test_not() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadConst(Value::Boolean(true)),
        Op::Not,
        Op::Return,
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(false));
}

#[test]
fn test_xor() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadConst(Value::Boolean(true)),
        Op::LoadConst(Value::Boolean(false)),
        Op::Xor,
        Op::Return,
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));

    // Both true = false
    let program = Program::new(vec![
        Op::LoadConst(Value::Boolean(true)),
        Op::LoadConst(Value::Boolean(true)),
        Op::Xor,
        Op::Return,
    ]);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(false));
}

// =========================================================================
// Arithmetic operations tests
// =========================================================================

#[test]
fn test_add() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadConst(Value::Integer(10)),
        Op::LoadConst(Value::Integer(5)),
        Op::Add,
        Op::Return,
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Integer(15));
}

#[test]
fn test_add_floats() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadConst(Value::Float(2.5)),
        Op::LoadConst(Value::Float(3.5)),
        Op::Add,
        Op::Return,
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Float(6.0));
}

#[test]
fn test_sub() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadConst(Value::Integer(10)),
        Op::LoadConst(Value::Integer(3)),
        Op::Sub,
        Op::Return,
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Integer(7));
}

#[test]
fn test_mul() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadConst(Value::Integer(6)),
        Op::LoadConst(Value::Integer(7)),
        Op::Mul,
        Op::Return,
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Integer(42));
}

#[test]
fn test_div() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadConst(Value::Integer(20)),
        Op::LoadConst(Value::Integer(4)),
        Op::Div,
        Op::Return,
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Integer(5));
}

#[test]
fn test_mod() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadConst(Value::Integer(17)),
        Op::LoadConst(Value::Integer(5)),
        Op::Mod,
        Op::Return,
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Integer(2));
}

#[test]
fn test_neg() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![Op::LoadConst(Value::Integer(5)), Op::Neg, Op::Return]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Integer(-5));
}

// =========================================================================
// Bitwise operations tests
// =========================================================================

#[test]
fn test_bit_and() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadConst(Value::Integer(0b1100)),
        Op::LoadConst(Value::Integer(0b1010)),
        Op::BitAnd,
        Op::Return,
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Integer(0b1000));
}

#[test]
fn test_bit_or() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadConst(Value::Integer(0b1100)),
        Op::LoadConst(Value::Integer(0b1010)),
        Op::BitOr,
        Op::Return,
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Integer(0b1110));
}

#[test]
fn test_bit_xor() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadConst(Value::Integer(0b1100)),
        Op::LoadConst(Value::Integer(0b1010)),
        Op::BitXor,
        Op::Return,
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Integer(0b0110));
}

#[test]
fn test_bit_not() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadConst(Value::Integer(0b0000_0000_0000_0101)),
        Op::BitNot,
        Op::Return,
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    let result = vm.execute(&program, &ctx).unwrap();
    // Bitwise NOT of 5 is -6 in two's complement
    assert_eq!(result, Value::Integer(!5));
}

#[test]
fn test_shl() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadConst(Value::Integer(1)),
        Op::LoadConst(Value::Integer(4)),
        Op::Shl,
        Op::Return,
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Integer(16));
}

#[test]
fn test_shr() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadConst(Value::Integer(16)),
        Op::LoadConst(Value::Integer(2)),
        Op::Shr,
        Op::Return,
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Integer(4));
}

// =========================================================================
// String operations tests
// =========================================================================

#[test]
fn test_concat() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadConst(Value::Text("Hello".into())),
        Op::LoadConst(Value::Text(" World".into())),
        Op::Concat,
        Op::Return,
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert_eq!(
        vm.execute(&program, &ctx).unwrap(),
        Value::Text("Hello World".into())
    );
}

#[test]
fn test_like_pattern() {
    let mut vm = ExprVM::new();
    let pattern = Pattern::like("%world%", false);
    let program = Program::new(vec![
        Op::LoadColumn(0),
        Op::Like(Arc::new(pattern)),
        Op::Return,
    ]);

    let row = Row::from_values(vec![Value::Text("hello world!".into())]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));

    let row = Row::from_values(vec![Value::Text("hello there!".into())]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(false));
}

#[test]
fn test_glob_pattern() {
    let mut vm = ExprVM::new();
    let pattern = Pattern::glob("*.txt");
    let program = Program::new(vec![
        Op::LoadColumn(0),
        Op::Glob(Arc::new(pattern)),
        Op::Return,
    ]);

    let row = Row::from_values(vec![Value::Text("document.txt".into())]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));

    let row = Row::from_values(vec![Value::Text("document.pdf".into())]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(false));
}

// =========================================================================
// Between tests
// =========================================================================

#[test]
fn test_between() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadColumn(0),
        Op::LoadConst(Value::Integer(5)),
        Op::LoadConst(Value::Integer(15)),
        Op::Between,
        Op::Return,
    ]);

    let row = Row::from_values(vec![Value::Integer(10)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));

    let row = Row::from_values(vec![Value::Integer(3)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(false));
}

#[test]
fn test_not_between() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadColumn(0),
        Op::LoadConst(Value::Integer(5)),
        Op::LoadConst(Value::Integer(15)),
        Op::NotBetween,
        Op::Return,
    ]);

    let row = Row::from_values(vec![Value::Integer(3)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));

    let row = Row::from_values(vec![Value::Integer(10)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(false));
}

// =========================================================================
// Not In Set tests
// =========================================================================

#[test]
fn test_not_in_set() {
    let mut vm = ExprVM::new();
    let set: ValueSet = [Value::Integer(1), Value::Integer(2), Value::Integer(3)]
        .into_iter()
        .collect();

    let program = Program::new(vec![
        Op::LoadColumn(0),
        Op::NotInSet(pset(set, false)),
        Op::Return,
    ]);

    let row = Row::from_values(vec![Value::Integer(5)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));

    let row = Row::from_values(vec![Value::Integer(2)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(false));
}

#[test]
fn test_in_set_with_null() {
    let mut vm = ExprVM::new();
    let set: ValueSet = [Value::Integer(1), Value::Integer(2)].into_iter().collect();

    // has_null = true means the set conceptually contains NULL
    let program = Program::new(vec![
        Op::LoadColumn(0),
        Op::InSet(pset(set, true)),
        Op::Return,
    ]);

    // Value not in set, but set has null -> returns NULL
    let row = Row::from_values(vec![Value::Integer(5)]);
    let ctx = ExecuteContext::new(&row);
    let result = vm.execute(&program, &ctx).unwrap();
    assert!(result.is_null());
}

// =========================================================================
// In Set Column (fused) tests
// =========================================================================

#[test]
fn test_in_set_column() {
    let mut vm = ExprVM::new();
    let set: ValueSet = [Value::Integer(1), Value::Integer(2), Value::Integer(3)]
        .into_iter()
        .collect();

    let program = Program::new(vec![Op::InSetColumn(0, pset(set, false)), Op::Return]);

    let row = Row::from_values(vec![Value::Integer(2)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));

    let row = Row::from_values(vec![Value::Integer(5)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(false));
}

// =========================================================================
// Boolean checks (IS TRUE, IS FALSE, etc.)
// =========================================================================

#[test]
fn test_is_true() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![Op::LoadColumn(0), Op::IsTrue, Op::Return]);

    let row = Row::from_values(vec![Value::Boolean(true)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));

    let row = Row::from_values(vec![Value::Boolean(false)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(false));

    let row = Row::from_values(vec![Value::Null(DataType::Boolean)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(false));
}

#[test]
fn test_is_not_true() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![Op::LoadColumn(0), Op::IsNotTrue, Op::Return]);

    let row = Row::from_values(vec![Value::Boolean(true)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(false));

    let row = Row::from_values(vec![Value::Boolean(false)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));

    let row = Row::from_values(vec![Value::Null(DataType::Boolean)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));
}

#[test]
fn test_is_false() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![Op::LoadColumn(0), Op::IsFalse, Op::Return]);

    let row = Row::from_values(vec![Value::Boolean(false)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));

    let row = Row::from_values(vec![Value::Boolean(true)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(false));
}

#[test]
fn test_is_not_false() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![Op::LoadColumn(0), Op::IsNotFalse, Op::Return]);

    let row = Row::from_values(vec![Value::Boolean(false)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(false));

    let row = Row::from_values(vec![Value::Boolean(true)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));

    let row = Row::from_values(vec![Value::Null(DataType::Boolean)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));
}

// =========================================================================
// Coalesce, NullIf, Greatest, Least tests
// =========================================================================

#[test]
fn test_nullif() {
    let mut vm = ExprVM::new();
    // NULLIF(5, 5) -> NULL
    let program = Program::new(vec![
        Op::LoadConst(Value::Integer(5)),
        Op::LoadConst(Value::Integer(5)),
        Op::NullIf,
        Op::Return,
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert!(vm.execute(&program, &ctx).unwrap().is_null());

    // NULLIF(5, 10) -> 5
    let program = Program::new(vec![
        Op::LoadConst(Value::Integer(5)),
        Op::LoadConst(Value::Integer(10)),
        Op::NullIf,
        Op::Return,
    ]);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Integer(5));
}

#[test]
fn test_greatest() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadConst(Value::Integer(3)),
        Op::LoadConst(Value::Integer(7)),
        Op::LoadConst(Value::Integer(2)),
        Op::Greatest(3),
        Op::Return,
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Integer(7));
}

#[test]
fn test_least() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadConst(Value::Integer(3)),
        Op::LoadConst(Value::Integer(7)),
        Op::LoadConst(Value::Integer(2)),
        Op::Least(3),
        Op::Return,
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Integer(2));
}

// =========================================================================
// Stack operations tests
// =========================================================================

#[test]
fn test_pop() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadConst(Value::Integer(100)),
        Op::LoadConst(Value::Integer(42)),
        Op::Pop, // Discard 42
        Op::Return,
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Integer(100));
}

// =========================================================================
// Jump operations tests
// =========================================================================

#[test]
fn test_jump_if_not_null() {
    let mut vm = ExprVM::new();
    // Test 1: Non-null value should jump
    let program = Program::new(vec![
        Op::LoadConst(Value::Integer(42)),
        Op::JumpIfNotNull(4),
        Op::LoadConst(Value::Integer(0)), // Skipped
        Op::Return,
        Op::LoadConst(Value::Integer(1)), // Executed
        Op::Return,
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Integer(1));

    // Test 2: Null value should NOT jump
    let program2 = Program::new(vec![
        Op::LoadNull(DataType::Integer),
        Op::JumpIfNotNull(4),
        Op::LoadConst(Value::Integer(99)), // Executed (no jump)
        Op::Return,
        Op::LoadConst(Value::Integer(0)), // Not reached
        Op::Return,
    ]);
    assert_eq!(vm.execute(&program2, &ctx).unwrap(), Value::Integer(99));
}

#[test]
fn test_coalesce_short_circuit() {
    // Test short-circuit COALESCE compilation pattern:
    // COALESCE(NULL, NULL, 42) should return 42 without evaluating further
    let mut vm = ExprVM::new();

    // Simulates: COALESCE(NULL, NULL, 42)
    // Bytecode: LoadNull, JumpIfNotNull(end), Pop, LoadNull, JumpIfNotNull(end), Pop, LoadConst(42)
    let program = Program::new(vec![
        Op::LoadNull(DataType::Integer),   // arg1: NULL
        Op::JumpIfNotNull(8),              // if not null, jump to end (position 8)
        Op::Pop,                           // pop the null
        Op::LoadNull(DataType::Integer),   // arg2: NULL
        Op::JumpIfNotNull(8),              // if not null, jump to end
        Op::Pop,                           // pop the null
        Op::LoadConst(Value::Integer(42)), // arg3: 42
        Op::Return,                        // end
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Integer(42));

    // Test COALESCE(100, NULL, 42) - first non-null wins
    let program2 = Program::new(vec![
        Op::LoadConst(Value::Integer(100)), // arg1: 100 (not null)
        Op::JumpIfNotNull(8),               // jump to end
        Op::Pop,
        Op::LoadNull(DataType::Integer), // arg2: NULL (skipped)
        Op::JumpIfNotNull(8),
        Op::Pop,
        Op::LoadConst(Value::Integer(42)), // arg3: 42 (skipped)
        Op::Return,
    ]);
    assert_eq!(vm.execute(&program2, &ctx).unwrap(), Value::Integer(100));

    // Test COALESCE(NULL, 50, 42) - second wins
    let program3 = Program::new(vec![
        Op::LoadNull(DataType::Integer),   // arg1: NULL
        Op::JumpIfNotNull(8),              // no jump (is null)
        Op::Pop,                           // pop the null
        Op::LoadConst(Value::Integer(50)), // arg2: 50 (not null)
        Op::JumpIfNotNull(8),              // jump to end
        Op::Pop,
        Op::LoadConst(Value::Integer(42)), // arg3: 42 (skipped)
        Op::Return,
    ]);
    assert_eq!(vm.execute(&program3, &ctx).unwrap(), Value::Integer(50));
}

// =========================================================================
// Nop tests
// =========================================================================

#[test]
fn test_nop() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadConst(Value::Integer(42)),
        Op::Nop,
        Op::Nop,
        Op::Return,
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Integer(42));
}

// =========================================================================
// Empty program tests
// =========================================================================

#[test]
fn test_empty_program() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    let result = vm.execute(&program, &ctx).unwrap();
    assert!(result.is_null());
}

// =========================================================================
// execute_bool tests
// =========================================================================

#[test]
fn test_execute_bool_simple() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![Op::GtColumnConst(0, Value::Integer(5)), Op::Return]);

    let row = Row::from_values(vec![Value::Integer(10)]);
    let ctx = ExecuteContext::new(&row);
    assert!(vm.execute_bool(&program, &ctx));

    let row = Row::from_values(vec![Value::Integer(3)]);
    let ctx = ExecuteContext::new(&row);
    assert!(!vm.execute_bool(&program, &ctx));
}

#[test]
fn test_execute_bool_with_null() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![Op::GtColumnConst(0, Value::Integer(5)), Op::Return]);

    // Null comparison returns false (not true)
    let row = Row::from_values(vec![Value::Null(DataType::Integer)]);
    let ctx = ExecuteContext::new(&row);
    assert!(!vm.execute_bool(&program, &ctx));
}

#[test]
fn test_execute_bool_between() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::BetweenColumnConst(0, Value::Integer(5), Value::Integer(15)),
        Op::Return,
    ]);

    let row = Row::from_values(vec![Value::Integer(10)]);
    let ctx = ExecuteContext::new(&row);
    assert!(vm.execute_bool(&program, &ctx));

    let row = Row::from_values(vec![Value::Integer(20)]);
    let ctx = ExecuteContext::new(&row);
    assert!(!vm.execute_bool(&program, &ctx));
}

#[test]
fn test_execute_bool_is_null_column() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![Op::IsNullColumn(0), Op::Return]);

    let row = Row::from_values(vec![Value::Null(DataType::Integer)]);
    let ctx = ExecuteContext::new(&row);
    assert!(vm.execute_bool(&program, &ctx));

    let row = Row::from_values(vec![Value::Integer(1)]);
    let ctx = ExecuteContext::new(&row);
    assert!(!vm.execute_bool(&program, &ctx));
}

#[test]
fn test_execute_bool_load_const_true() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![Op::LoadConst(Value::Boolean(true)), Op::Return]);

    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert!(vm.execute_bool(&program, &ctx));
}

// =========================================================================
// Cast tests
// =========================================================================

#[test]
fn test_cast_int_to_float() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadConst(Value::Integer(42)),
        Op::Cast(DataType::Float),
        Op::Return,
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Float(42.0));
}

#[test]
fn test_cast_float_to_int() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadConst(Value::Float(42.7)),
        Op::Cast(DataType::Integer),
        Op::Return,
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Integer(42));
}

#[test]
fn test_cast_text_to_int() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadConst(Value::Text("123".into())),
        Op::Cast(DataType::Integer),
        Op::Return,
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Integer(123));
}

// =========================================================================
// LikeColumn (fused) tests
// =========================================================================

#[test]
fn test_like_column() {
    let mut vm = ExprVM::new();
    let pattern = Pattern::like("test%", false);
    let program = Program::new(vec![Op::LikeColumn(0, Arc::new(pattern)), Op::Return]);

    let row = Row::from_values(vec![Value::Text("testing".into())]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));

    let row = Row::from_values(vec![Value::Text("other".into())]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(false));
}

// =========================================================================
// TruncateToDate tests
// =========================================================================

#[test]
fn test_truncate_to_date() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadConst(Value::Text("2024-01-15 14:30:00".into())),
        Op::TruncateToDate,
        Op::Return,
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    let result = vm.execute(&program, &ctx).unwrap();
    // TruncateToDate returns a Timestamp with time set to 00:00:00
    if let Value::Timestamp(t) = result {
        use chrono::Datelike;
        assert_eq!(t.year(), 2024);
        assert_eq!(t.month(), 1);
        assert_eq!(t.day(), 15);
    } else {
        panic!("Expected Timestamp result, got {:?}", result);
    }
}

// =========================================================================
// Mixed type arithmetic
// =========================================================================

#[test]
fn test_add_int_and_float() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadConst(Value::Integer(10)),
        Op::LoadConst(Value::Float(2.5)),
        Op::Add,
        Op::Return,
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Float(12.5));
}

// =========================================================================
// String concatenation with non-strings
// =========================================================================

#[test]
fn test_concat_int_to_string() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![
        Op::LoadConst(Value::Text("Value: ".into())),
        Op::LoadConst(Value::Integer(42)),
        Op::Concat,
        Op::Return,
    ]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    assert_eq!(
        vm.execute(&program, &ctx).unwrap(),
        Value::Text("Value: 42".into())
    );
}

// =========================================================================
// Float comparisons
// =========================================================================

#[test]
fn test_gt_column_const_float() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![Op::GtColumnConst(0, Value::Float(2.5)), Op::Return]);

    let row = Row::from_values(vec![Value::Float(3.5)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(true));

    let row = Row::from_values(vec![Value::Float(1.5)]);
    let ctx = ExecuteContext::new(&row);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Boolean(false));
}

// =========================================================================
// Test LoadTransactionId
// =========================================================================

#[test]
fn test_load_transaction_id() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![Op::LoadTransactionId, Op::Return]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row).with_run(&[], Some(12345), None);
    assert_eq!(vm.execute(&program, &ctx).unwrap(), Value::Integer(12345));
}

#[test]
fn test_load_transaction_id_none() {
    let mut vm = ExprVM::new();
    let program = Program::new(vec![Op::LoadTransactionId, Op::Return]);
    let row = Row::new();
    let ctx = ExecuteContext::new(&row);
    let result = vm.execute(&program, &ctx).unwrap();
    assert!(result.is_null());
}

// =========================================================================
// Subquery ops
// =========================================================================

/// A block index, the value asked about, and the quantifier if any
type Asked = (u16, Value, Option<(CompareOp, bool)>);

/// Answers every block with `answer`, or fails, recording what it was asked
struct Blocks {
    answer: Option<bool>,
    fail: bool,
    asked: std::cell::RefCell<Vec<Asked>>,
}

impl Blocks {
    fn answering(answer: Option<bool>) -> Self {
        Blocks {
            answer,
            fail: false,
            asked: Default::default(),
        }
    }

    fn failing() -> Self {
        Blocks {
            answer: None,
            fail: true,
            asked: Default::default(),
        }
    }

    fn result<T>(&self, value: T) -> Result<T> {
        if self.fail {
            Err(crate::core::Error::internal("block failed"))
        } else {
            Ok(value)
        }
    }
}

impl SubqueryExecutor for Blocks {
    fn execute_scalar(&self, _subquery_index: u16, _ctx: &ExecuteContext) -> Result<Value> {
        self.result(Value::Integer(7))
    }

    fn execute_exists(&self, _subquery_index: u16, _ctx: &ExecuteContext) -> Result<bool> {
        self.result(self.answer.unwrap_or(false))
    }

    fn execute_in(
        &self,
        subquery_index: u16,
        value: &Value,
        _ctx: &ExecuteContext,
    ) -> Result<Option<bool>> {
        self.asked
            .borrow_mut()
            .push((subquery_index, value.clone(), None));
        self.result(self.answer)
    }

    fn execute_quantified(
        &self,
        subquery_index: u16,
        value: &Value,
        op: CompareOp,
        all: bool,
        _ctx: &ExecuteContext,
    ) -> Result<Option<bool>> {
        self.asked
            .borrow_mut()
            .push((subquery_index, value.clone(), Some((op, all))));
        self.result(self.answer)
    }
}

fn run_with(program: &Program, row: &Row, blocks: &Blocks) -> Result<Value> {
    let ctx = ExecuteContext::new(row).with_subquery_executor(blocks);
    ExprVM::new().execute(program, &ctx)
}

/// A block whose value is the first column of the caller's second row
struct SecondRow;

impl SubqueryExecutor for SecondRow {
    fn execute_scalar(&self, _subquery_index: u16, ctx: &ExecuteContext) -> Result<Value> {
        Ok(ctx
            .row2
            .and_then(|row| row.get(0).cloned())
            .unwrap_or_else(Value::null_unknown))
    }

    fn execute_exists(&self, _subquery_index: u16, ctx: &ExecuteContext) -> Result<bool> {
        Ok(ctx.row2.is_some())
    }

    fn execute_in(
        &self,
        _subquery_index: u16,
        _value: &Value,
        _ctx: &ExecuteContext,
    ) -> Result<Option<bool>> {
        Ok(None)
    }

    fn execute_quantified(
        &self,
        _subquery_index: u16,
        _value: &Value,
        _op: CompareOp,
        _all: bool,
        _ctx: &ExecuteContext,
    ) -> Result<Option<bool>> {
        Ok(None)
    }
}

#[test]
fn test_a_block_called_over_a_pair_reads_both_rows() {
    let left = Row::from_values(vec![Value::Integer(1)]);
    let right = Row::from_values(vec![Value::Integer(2)]);
    let ctx = ExecuteContext::for_join(&left, &right).with_subquery_executor(&SecondRow);
    let scalar = Program::new(vec![Op::ExecScalarSubquery(0), Op::Return]);
    assert_eq!(
        ExprVM::new().execute(&scalar, &ctx).unwrap(),
        Value::Integer(2)
    );
    let exists = Program::new(vec![Op::ExecExists(0), Op::Return]);
    assert_eq!(
        ExprVM::new().execute(&exists, &ctx).unwrap(),
        Value::Boolean(true)
    );
}

#[test]
fn test_a_block_answer_reaches_the_stack_three_valued() {
    let row = Row::from_values(vec![Value::Integer(1)]);
    for (op, answer, expected) in [
        (Op::ExecInSubquery(3), Some(true), Value::Boolean(true)),
        (Op::ExecInSubquery(3), Some(false), Value::Boolean(false)),
        (Op::ExecInSubquery(3), None, Value::Null(DataType::Boolean)),
        (
            Op::ExecQuantified(3, CompareOp::Lt, true),
            None,
            Value::Null(DataType::Boolean),
        ),
        (
            Op::ExecQuantified(3, CompareOp::Lt, false),
            Some(true),
            Value::Boolean(true),
        ),
    ] {
        let program = Program::new(vec![Op::LoadColumn(0), op.clone(), Op::Return]);
        let blocks = Blocks::answering(answer);
        assert_eq!(
            run_with(&program, &row, &blocks).unwrap(),
            expected,
            "{op:?} answering {answer:?}"
        );
    }
    let program = Program::new(vec![
        Op::LoadColumn(0),
        Op::ExecInSubquery(3),
        Op::Not,
        Op::Return,
    ]);
    assert_eq!(
        run_with(&program, &row, &Blocks::answering(None)).unwrap(),
        Value::Null(DataType::Boolean),
        "NOT IN keeps UNKNOWN"
    );
}

#[test]
fn test_a_null_value_is_asked_of_the_block() {
    let row = Row::from_values(vec![Value::Null(DataType::Integer)]);
    let blocks = Blocks::answering(Some(false));
    let program = Program::new(vec![Op::LoadColumn(0), Op::ExecInSubquery(2), Op::Return]);
    assert_eq!(
        run_with(&program, &row, &blocks).unwrap(),
        Value::Boolean(false),
        "NULL IN (a block with no rows) is FALSE"
    );
    let blocks = Blocks::answering(Some(true));
    let program = Program::new(vec![
        Op::LoadColumn(0),
        Op::ExecQuantified(5, CompareOp::Gt, true),
        Op::Return,
    ]);
    assert_eq!(
        run_with(&program, &row, &blocks).unwrap(),
        Value::Boolean(true),
        "NULL > ALL (a block with no rows) is TRUE"
    );
    assert_eq!(
        blocks.asked.borrow().as_slice(),
        &[(
            5,
            Value::Null(DataType::Integer),
            Some((CompareOp::Gt, true))
        )],
        "the block is asked with the value, its operator and its quantifier"
    );
}

#[test]
fn test_a_block_error_is_the_statement_error() {
    let row = Row::from_values(vec![Value::Integer(1)]);
    for op in [
        Op::ExecScalarSubquery(0),
        Op::ExecExists(0),
        Op::ExecInSubquery(0),
        Op::ExecQuantified(0, CompareOp::Eq, false),
    ] {
        let program = Program::new(vec![Op::LoadColumn(0), op.clone(), Op::Return]);
        assert!(
            run_with(&program, &row, &Blocks::failing()).is_err(),
            "{op:?}: the block's error is not read as FALSE"
        );
        let ctx = ExecuteContext::new(&row);
        assert!(
            ExprVM::new().execute(&program, &ctx).is_err(),
            "{op:?}: a subquery without its prepared plan is an error"
        );
    }
}

/// `op` over `values`, run at the bottom of the stack and on top of
/// `under` NULLs; Err holds the error's text
fn over(op: &Op, values: &[Value], under: usize) -> std::result::Result<Value, String> {
    let mut ops = vec![Op::LoadNull(DataType::Null); under];
    ops.extend(values.iter().cloned().map(Op::LoadConst));
    ops.extend([op.clone(), Op::Return]);
    let row = Row::new();
    ExprVM::new()
        .execute(&Program::new_unoptimized(ops), &ExecuteContext::new(&row))
        .map_err(|e| e.to_string())
}

#[test]
fn a_binary_op_reads_a_missing_operand_as_null() {
    for op in [
        Op::Eq,
        Op::Ne,
        Op::Lt,
        Op::Le,
        Op::Gt,
        Op::Ge,
        Op::AndFinalize,
        Op::OrFinalize,
        Op::Add,
        Op::Sub,
        Op::Mul,
        Op::Div,
        Op::Mod,
        Op::Concat,
    ] {
        for right in [Value::Integer(1), Value::Boolean(false), Value::text("x")] {
            assert_eq!(
                over(&op, std::slice::from_ref(&right), 0),
                over(&op, &[NULL_VALUE, right.clone()], 0),
                "{op:?} with only {right:?}"
            );
        }
        assert_eq!(
            over(&op, &[], 0),
            over(&op, &[NULL_VALUE, NULL_VALUE], 0),
            "{op:?} with no operand"
        );
    }
    assert_eq!(
        over(&Op::AndFinalize, &[Value::Boolean(false)], 0),
        Ok(Value::Boolean(false))
    );
}

#[test]
fn a_binary_op_answers_alike_inline_and_past_the_inline_capacity() {
    for under in [0, STACK_INLINE_CAPACITY - 2, STACK_INLINE_CAPACITY - 1, 100] {
        let seven_two = [Value::Integer(7), Value::Integer(2)];
        assert_eq!(over(&Op::Sub, &seven_two, under), Ok(Value::Integer(5)));
        assert_eq!(over(&Op::Mod, &seven_two, under), Ok(Value::Integer(1)));
        assert_eq!(over(&Op::Lt, &seven_two, under), Ok(Value::Boolean(false)));
        let long = "x".repeat(40);
        assert_eq!(
            over(&Op::Concat, &[Value::text(&long), Value::text("y")], under),
            Ok(Value::text(format!("{long}y")))
        );
        assert!(over(
            &Op::Add,
            &[Value::Integer(i64::MAX), Value::Integer(1)],
            under
        )
        .is_err());
    }
}

#[test]
fn released_values_leave_nothing_of_the_run_behind() {
    let statements =
        crate::parser::parse_sql("SELECT * FROM t WHERE POSITION('x', c) > 0").unwrap();
    let crate::parser::ast::Statement::Select(select) = &statements[0] else {
        panic!("not a SELECT");
    };
    let columns = ["c".to_string()];
    let ctx = super::super::compiler::CompileContext::with_global_registry(&columns);
    let program = super::super::compiler::ExprCompiler::new(&ctx)
        .compile(select.where_clause.as_deref().unwrap())
        .unwrap();
    let row = Row::from_values(vec![Value::text("y".repeat(4096))]);
    let mut vm = ExprVM::new();
    vm.execute(&program, &ExecuteContext::new(&row)).unwrap();
    assert!(!vm.args_buffer.is_empty(), "a call keeps its arguments");
    vm.release_values();
    assert!(vm.args_buffer.is_empty());
}
