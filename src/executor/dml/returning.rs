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

use crate::common::CompactArc;
use crate::core::{Result, Row, RowVec, ROWID_SLOT};
use crate::executor::context::ExecutionContext;
use crate::expr::compiler::CompileContext;
use crate::expr::program::{Program, SharedProgram};
use crate::parser::ast::Expression;
use crate::parser::{Identifier, Position, Token, TokenType};
use crate::storage::traits::result::ExecutorResult;
use crate::storage::traits::{Engine, QueryResult, Transaction};
use smallvec::SmallVec;
use std::cell::OnceCell;

use super::Executor;

/// A RETURNING's programs over the target's `columns`, a star expanded, a
/// rowid read from the column `rowid` gives of the target it names
pub(super) fn returning_programs(
    returning: &[Expression],
    columns: &[String],
    rowid: Option<(usize, &str)>,
) -> Vec<Result<SharedProgram>> {
    let registry = crate::functions::global_registry();
    let compile = |expr: &Expression| {
        let expr = super::utils::rowids_respelled(expr, &mut |_| {
            Ok(rowid.map(|(at, table)| super::utils::qualified_reference(table, &columns[at])))
        })?;
        super::aggregation::compile_over_slots(&expr, columns, registry, None, false, None)
    };
    let mut programs = Vec::with_capacity(returning.len());
    for expr in returning {
        match expr {
            Expression::Star(_) => {
                programs.extend(columns.iter().filter(|c| *c != ROWID_SLOT).map(|name| {
                    let token =
                        Token::new(TokenType::Identifier, name.clone(), Position::new(0, 0, 0));
                    compile(&Expression::Identifier(Identifier::new(
                        token,
                        name.clone(),
                    )))
                }))
            }
            _ => programs.push(compile(expr)),
        }
    }
    programs
}

impl Executor {
    /// A write to `table`, refused on a history table whatever rows it
    /// finds: its `returning` with each star written as the columns it
    /// shows, when the table hides one; None when it hides none. An error
    /// when [`returning_programs`] would read the written row's hidden column
    pub(super) fn write_admitted(
        &self,
        table: &str,
        returning: &[Expression],
    ) -> Result<Option<Vec<Expression>>> {
        if !self.engine.has_versioned_tables() {
            return Ok(None);
        }
        self.engine.refuse_history_change(table, "a write")?;
        if returning.is_empty() {
            return Ok(None);
        }
        let Ok(schema) = self.engine.get_table_schema(table) else {
            return Ok(None);
        };
        let Some((at, hidden)) = schema.versioning_column() else {
            return Ok(None);
        };
        let names = OnceCell::new();
        let mut read = false;
        for expr in returning {
            crate::parser::reads::visit_column_refs(expr, &mut |name| {
                let own = match name {
                    Expression::Identifier(id) => &id.value_lower,
                    Expression::QualifiedIdentifier(q) => &q.name.value_lower,
                    _ => return,
                };
                // The compiler lowers a name again, and no other name reads the
                // column: most statements then build no names
                if own.to_lowercase().ends_with(hidden.name_lower.as_str()) {
                    let names = names.get_or_init(|| {
                        CompileContext::with_global_registry(schema.column_names_owned())
                    });
                    let column = names.reference(name).and_then(|name| name.row_column());
                    read |= column.is_some_and(|column| usize::from(column) == at);
                }
            });
        }
        if read {
            hidden.refuse_hidden("RETURNING")?;
        }
        let column = |name: &str| {
            let token = Token::new(TokenType::Identifier, name, Position::default());
            Expression::Identifier(Identifier {
                quoted: true,
                ..Identifier::new(token, name)
            })
        };
        let mut shown = Vec::with_capacity(returning.len() + schema.columns.len());
        for expr in returning {
            match expr {
                Expression::Star(_) => {
                    shown.extend(schema.visible_columns().map(|(_, c)| column(&c.name)))
                }
                _ => shown.push(expr.clone()),
            }
        }
        Ok(Some(shown))
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish_returning(
        &self,
        returning: &[Expression],
        source_rows: Vec<Row>,
        column_names: &[String],
        ctx: &ExecutionContext,
        standalone_tx: Option<Box<dyn Transaction>>,
        prepared: Option<&super::prepared_select::DmlRunner<'_>>,
        held: Option<&[Result<SharedProgram>]>,
    ) -> Result<Box<dyn QueryResult>> {
        let result =
            self.build_returning_result(returning, source_rows, column_names, ctx, prepared, held)?;
        // A statement whose reads a truncate or drop overtook commits nothing
        ctx.view_held()?;
        // Nor one that outlasted its deadline
        ctx.check_deadline()?;
        if let Some(mut tx) = standalone_tx {
            tx.commit()?;
        }
        Ok(result)
    }

    /// Build a result from RETURNING clause expressions
    ///
    /// Evaluates the RETURNING expressions for each affected row and returns
    /// the results as a QueryResult; a `prepared` RETURNING runs its own
    /// programs, which read its blocks, else the plan's `held` ones run.
    pub(super) fn build_returning_result(
        &self,
        returning: &[Expression],
        source_rows: Vec<Row>,
        column_names: &[String],
        ctx: &ExecutionContext,
        prepared: Option<&super::prepared_select::DmlRunner<'_>>,
        held: Option<&[Result<SharedProgram>]>,
    ) -> Result<Box<dyn QueryResult>> {
        let result_columns = match prepared.and_then(|run| run.returning_names()) {
            Some(names) => CompactArc::clone(names),
            None => CompactArc::new(Self::returning_names(returning, column_names)),
        };

        // If no source rows, return empty result
        if source_rows.is_empty() {
            return Ok(Box::new(ExecutorResult::with_arc_columns(
                result_columns,
                RowVec::new(),
            )));
        }

        use crate::expr::vm::ExprVM;

        if let Some((run, programs)) = prepared.and_then(|run| Some((run, run.returning()?))) {
            let mut vm = ExprVM::new();
            let mut result_rows = RowVec::with_capacity(source_rows.len());
            let mut bound: smallvec::SmallVec<[_; 4]> =
                programs.iter().map(|program| run.bind(program)).collect();
            for (row_id, row) in source_rows.into_iter().enumerate() {
                #[cfg(feature = "test-failpoints")]
                crate::executor::failpoints::prepared_dml_site_ran(
                    crate::executor::failpoints::PreparedDmlSite::Returning,
                );
                let exec_ctx = run.context(&row);
                let mut row_values = Vec::with_capacity(programs.len());
                for program in &mut bound {
                    row_values.push(vm.execute(run.current(program), &exec_ctx)?);
                }
                result_rows.push((row_id as i64, Row::from_values(row_values)));
            }
            return Ok(Box::new(ExecutorResult::with_arc_columns(
                result_columns,
                result_rows,
            )));
        }

        let compiled;
        let programs = match held {
            Some(held) => held,
            None => {
                compiled = returning_programs(returning, column_names, None);
                &compiled[..]
            }
        };
        if let Some(Err(e)) = programs.iter().find(|program| program.is_err()) {
            return Err(e.clone());
        }
        // Bound to this run's parameters once, before the rows
        let programs: SmallVec<[_; 8]> = programs
            .iter()
            .flatten()
            .map(|program| Program::bound(CompactArc::clone(program), ctx.params()))
            .collect();

        // Create VM for execution (reused for all rows)
        let mut vm = ExprVM::new();

        // Evaluate RETURNING expressions for each row
        let mut result_rows = RowVec::with_capacity(source_rows.len());
        for (row_id, row) in source_rows.into_iter().enumerate() {
            // CRITICAL: Include params from context for parameterized queries
            let exec_ctx = super::aggregation::slot_context(&row, ctx);

            let mut row_values = Vec::with_capacity(programs.len());
            for program in &programs {
                // CRITICAL: Propagate errors instead of silently returning NULL
                let value = vm.execute(program, &exec_ctx)?;
                row_values.push(value);
            }
            result_rows.push((row_id as i64, Row::from_values(row_values)));
        }

        Ok(Box::new(ExecutorResult::with_arc_columns(
            result_columns,
            result_rows,
        )))
    }

    /// The names of the columns `returning` gives over the target's
    /// `columns`, a star expanded
    pub(crate) fn returning_names(returning: &[Expression], columns: &[String]) -> Vec<String> {
        let mut names = Vec::with_capacity(returning.len());
        for expr in returning {
            match expr {
                Expression::Star(_) => names.extend(columns.iter().cloned()),
                _ => names.push(super::utils::item_name(expr)),
            }
        }
        names
    }
}
