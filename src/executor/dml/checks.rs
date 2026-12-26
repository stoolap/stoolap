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

use crate::common::{CompactArc, SmartString};
use crate::core::{Error, Result, Row, Schema, Value};
use crate::parser::parse_stored_expression;
use smallvec::SmallVec;

/// A CHECK constraint compiled once over the table's whole row: a column's,
/// or the table's own when `column` is None
#[derive(Clone, Debug)]
pub(crate) struct CompiledCheck {
    pub(crate) column: Option<SmartString>,
    pub(crate) table: SmartString,
    pub(crate) text: SmartString,
    /// The columns it reads, which a write into the row may change
    pub(crate) reads: SmallVec<[usize; 4]>,
    /// Whether its answer may change with no column changing (NOW, RANDOM)
    pub(crate) volatile: bool,
    pub(crate) program: crate::expr::program::SharedProgram,
}

/// Compile every CHECK constraint of `schema`, the columns' and the table's.
///
/// Parsing and compiling a constraint costs dozens of allocations. The COPY
/// path used to do it again for every row, which made a CHECK the dominant
/// cost of a bulk load. A constraint that fails to compile is an error rather
/// than a silently skipped check.
pub(crate) fn compile_check_programs(schema: &Schema) -> Result<Vec<CompiledCheck>> {
    if schema.table_checks.is_empty() && schema.columns.iter().all(|c| c.check_expr.is_none()) {
        return Ok(Vec::new());
    }
    let columns: Vec<String> = schema.columns.iter().map(|c| c.name.clone()).collect();
    let column_checks = schema.columns.iter().filter_map(|c| {
        c.check_expr
            .as_ref()
            .map(|text| (Some(c.name.as_str()), text))
    });
    let table_checks = schema.table_checks.iter().map(|text| (None, text));
    column_checks
        .chain(table_checks)
        .map(|(column, text)| compile_check(schema, &columns, column, text))
        .collect()
}

/// The CHECK constraints of `checks` a write of `columns` can change the
/// answer of: those reading one of them, and every volatile one
pub(crate) fn checks_reading(
    mut checks: Vec<CompiledCheck>,
    columns: impl Fn(usize) -> bool,
) -> Vec<CompiledCheck> {
    checks.retain(|check| check.volatile || check.reads.iter().any(|&c| columns(c)));
    checks
}

pub(crate) fn compile_check(
    schema: &Schema,
    columns: &[String],
    column: Option<&str>,
    text: &str,
) -> Result<CompiledCheck> {
    let owner = column.unwrap_or(&schema.table_name);
    let expr = parse_stored_expression(text, "CHECK", owner)?;
    let binding = crate::expr::compiler::CompileContext::with_global_registry(columns);
    let program = crate::expr::compiler::ExprCompiler::new(&binding)
        .compile(&expr)
        .map(CompactArc::new)
        .map_err(|e| {
            Error::internal(format!(
                "the CHECK on {owner} failed to compile: Compile error: {e}"
            ))
        })?;
    let mut reads = SmallVec::new();
    crate::parser::reads::visit_column_refs(&expr, &mut |reference| {
        let read = binding.reference(reference).and_then(|r| r.row_column());
        if let Some(i) = read.map(usize::from)
            && !reads.contains(&i)
        {
            reads.push(i);
        }
    });
    let registry = crate::functions::registry::global_registry();
    Ok(CompiledCheck {
        column: column.map(SmartString::from),
        table: SmartString::from(schema.table_name.as_str()),
        text: SmartString::from(text),
        reads,
        volatile: super::volatility::expression_volatility(&expr, registry)
            != crate::functions::Volatility::Fixed,
        program,
    })
}

/// Run `check` over the row it guards. A NULL result passes, per the standard
pub(crate) fn run_check(
    vm: &mut crate::expr::vm::ExprVM,
    check: &CompiledCheck,
    row: &Row,
) -> Result<()> {
    let result = vm.execute(&check.program, &crate::expr::vm::ExecuteContext::new(row))?;
    if crate::core::condition_truth(&result)? != Some(false) {
        return Ok(());
    }
    Err(match &check.column {
        Some(column) => Error::CheckConstraintViolation {
            column: column.to_string(),
            expression: check.text.to_string(),
        },
        None => Error::TableCheckViolation {
            table: check.table.to_string(),
            expression: check.text.to_string(),
        },
    })
}

/// `run_check` over a row still held as `values`, copying the columns the
/// check reads into `scratch`, a row of the table's width built on the
/// statement's first CHECK and reused row to row
pub(crate) fn run_check_on_values(
    vm: &mut crate::expr::vm::ExprVM,
    scratch: &mut Option<Row>,
    check: &CompiledCheck,
    values: &[Value],
) -> Result<()> {
    let scratch =
        scratch.get_or_insert_with(|| Row::from_values(vec![Value::null_unknown(); values.len()]));
    for &column in &check.reads {
        scratch.set(column, values[column].clone())?;
    }
    run_check(vm, check, scratch)
}
