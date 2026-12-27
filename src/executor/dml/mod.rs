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

//! DML Statement Execution
//!
//! This module implements execution of Data Manipulation Language (DML) statements:
//! - INSERT
//! - UPDATE
//! - DELETE

mod checks;
mod conflict;
mod delete;
mod insert;
mod returning;
#[cfg(test)]
mod tests;
mod update;

use crate::common::SmartString;
use crate::core::{Error, Result, Row, Schema, Value};
use crate::parser::ast::{Expression, Parameter};
use crate::parser::expr_key;
use crate::storage::traits::Table;

use super::{
    aggregation, foreign_key, insert_reads_through_a_view, prepared_select, query, utils,
    volatility, Executor,
};
pub(crate) use checks::{
    checks_reading, compile_check, compile_check_programs, run_check, run_check_on_values,
    CompiledCheck,
};
pub(crate) use conflict::CompiledUpsert;
pub(crate) use insert::{build_default_slots, eval_default_slot, DefaultSlot, InsertPrograms};

pub(super) struct StatementRollback<'a> {
    engine: &'a crate::storage::mvcc::MVCCEngine,
    checkpoint: Option<(i64, i64)>,
}

impl<'a> StatementRollback<'a> {
    pub(super) fn new(
        engine: &'a crate::storage::mvcc::MVCCEngine,
        active: Option<&super::ActiveTransaction>,
    ) -> Self {
        Self {
            engine,
            checkpoint: active.map(|tx| {
                (
                    tx.transaction.id(),
                    crate::storage::mvcc::last_write_order(),
                )
            }),
        }
    }

    /// The statement's result once its new unique keys are judged as it
    /// leaves the rows; a statement that fails is undone when this drops
    pub(super) fn finish<T>(mut self, result: Result<T>) -> Result<T> {
        let result = match (result, self.checkpoint) {
            (Ok(value), Some((txn_id, _))) => {
                (self.engine.check_statement_keys(txn_id)).map(|()| value)
            }
            (result, _) => result,
        };
        if result.is_ok() {
            self.checkpoint = None;
        }
        result
    }
}

impl Drop for StatementRollback<'_> {
    fn drop(&mut self) {
        if let Some((txn_id, timestamp)) = self.checkpoint {
            self.engine.rollback_dml_after(txn_id, timestamp);
        }
    }
}

/// The parameter reading a value the executor adds from `slot`, one past the
/// slots of the statement's own values, so no parameter of the statement
/// reads it: a VALUES answer, a CTE's pushed LIMIT
pub(crate) fn answer_parameter(slot: usize) -> Expression {
    let spelled = SmartString::from(format!("${slot}"));
    Expression::Parameter(Parameter {
        token: crate::parser::token::Token::new(
            crate::parser::token::TokenType::Parameter,
            spelled.clone(),
            crate::parser::token::Position::default(),
        ),
        name: spelled,
        index: slot,
    })
}

/// The column a statement writes under the lowercase `name`, None for no
/// column; an error for rowid, the row's identity, and for a hidden column,
/// which no statement writes
pub(crate) fn written_column(schema: &Schema, name: &str) -> Result<Option<usize>> {
    match schema.column_index_map().get(name) {
        Some(&at) => schema.columns[at]
            .refuse_hidden("a write")
            .map(|()| Some(at)),
        None if crate::core::is_rowid_name(name) => Err(Error::invalid_argument(format!(
            "cannot write {name}: it is the row's identity"
        ))),
        None => Ok(None),
    }
}

/// What an UPDATE's SET `updates`, each to a column of its own, do to
/// `row`: whether they give a column a value different from its own, as a
/// changed foreign key value counts, and whether every one leaves the row
/// stored as it is, which is then claimed, not written
pub(crate) fn set_changes<'a>(
    row: &Row,
    updates: impl Iterator<Item = &'a (usize, Value)>,
) -> (bool, bool) {
    let (mut changed, mut same) = (false, true);
    for (at, value) in updates {
        let old = row.get(*at);
        changed |= old != Some(value);
        same &= old.is_some_and(|old| old.stored_identical(value));
        if changed && !same {
            break;
        }
    }
    (changed, same)
}

/// Moves each row of `moves`, (old row id, row), to the id its primary key
/// now holds: every old id is deleted first, then every row inserted, so a
/// key collides only with a row the statement leaves or with another new
/// key, whatever order the rows were set in; a NULL key is refused before
/// an insert could generate one
pub(crate) fn move_rows(table: &mut dyn Table, moves: Vec<(i64, Row)>) -> Result<()> {
    if moves.is_empty() {
        return Ok(());
    }
    let schema = table.schema();
    if let Some(pk) = schema.pk_column_index()
        && moves
            .iter()
            .any(|(_, row)| row.get(pk).is_none_or(Value::is_null))
    {
        return Err(Error::not_null_constraint(&schema.columns[pk].name));
    }
    let ids: Vec<i64> = moves.iter().map(|(id, _)| *id).collect();
    table.delete_by_row_ids(&ids)?;
    for (_, row) in moves {
        table.insert_discard(row)?;
    }
    Ok(())
}
