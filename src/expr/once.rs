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

//! Expressions evaluated once, over no row: compiled for that one evaluation
//! and kept nowhere, or held by the statement that compiled them

use super::compiler::{literal_value, parameter_slot, CompileContext, CompileError, ExprCompiler};
use super::program::Program;
use super::vm::{ExecuteContext, ExprVM};
use crate::core::{Error, Result, Row, Value};
use crate::functions::{global_registry, FunctionRegistry};
use crate::parser::ast::Expression;

fn compile_error(e: CompileError) -> Error {
    Error::internal(format!("Compile error: {}", e))
}

/// Compile `expr` over no columns, as a one-shot evaluation does, its
/// subqueries answered by a statement's blocks when `blocks`
pub(crate) fn compile_once(expr: &Expression, blocks: bool) -> Result<Program> {
    compile_once_in(expr, global_registry(), blocks)
}

/// A one-shot program a prepared statement holds, compiled by its first run
pub(crate) type HeldOnce = std::sync::OnceLock<Program>;

/// What `held` holds, else what `compile` makes, held once it compiles: a
/// compile that fails is tried again by the next run
pub(crate) fn held_or_compile<T>(
    held: &std::sync::OnceLock<T>,
    compile: impl FnOnce() -> Result<T>,
) -> Result<&T> {
    if let Some(held) = held.get() {
        return Ok(held);
    }
    let compiled = compile()?;
    Ok(held.get_or_init(|| compiled))
}

/// `expr`'s program in `held`, compiled as [`compile_once`] compiles it on
/// the first read
pub(crate) fn held_once<'h>(
    held: &'h HeldOnce,
    expr: &Expression,
    blocks: bool,
) -> Result<&'h Program> {
    held_or_compile(held, || compile_once(expr, blocks))
}

/// [`compile_once`] with the functions of `registry`
fn compile_once_in(
    expr: &Expression,
    registry: &FunctionRegistry,
    blocks: bool,
) -> Result<Program> {
    #[cfg(feature = "test-failpoints")]
    crate::expr::failpoints::one_shot_compiled();
    let empty: &[String] = &[];
    let compile = CompileContext::new(empty, registry);
    let compile = match blocks {
        true => compile.with_prepared_subqueries(),
        false => compile,
    };
    ExprCompiler::new(&compile)
        .compile(expr)
        .map_err(compile_error)
}

/// The value of `expr` over no row, with the functions of `registry` and a
/// run's `params` and transaction
pub(crate) fn evaluate_with(
    expr: &Expression,
    registry: &FunctionRegistry,
    params: &[Value],
    transaction_id: Option<u64>,
) -> Result<Value> {
    // A literal or a parameter is the value its program would load
    if let Some(value) = literal_value(expr) {
        #[cfg(feature = "test-failpoints")]
        crate::expr::failpoints::one_shot_literal_read();
        return Ok(value);
    }
    let row = Row::new();
    let exec = ExecuteContext::new(&row).with_run(params, transaction_id, None);
    if let Expression::Parameter(param) = expr {
        let index = parameter_slot(param).map_err(compile_error)?;
        return exec.param_ref(index as usize).cloned();
    }
    run(&compile_once_in(expr, registry, false)?, &exec)
}

/// A VM of its own, dropped with every value it read: a new VM allocates nothing
pub(crate) fn run(program: &Program, exec: &ExecuteContext) -> Result<Value> {
    ExprVM::new().execute(program, exec)
}
