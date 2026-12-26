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

use crate::common::deadline::Deadline;
use crate::common::names::eq_names;
use crate::common::{CompactArc, I64Set, KeyMap};
use crate::core::{DataType, Error, Result, Row, Value, ROWID_SLOT};
use crate::executor::context::ExecutionContext;
use crate::executor::utils::qualified;
use crate::parser::ast::{Expression, Identifier, InsertStatement};
use crate::storage::expression::{ComparisonExpr, Expression as StorageExpr};
use crate::storage::traits::{ScanAccess, SetRow, Table};
use smallvec::SmallVec;
use std::sync::Arc;

use super::checks::{checks_reading, compile_check_programs, run_check, CompiledCheck};
use super::insert::InsertPlan;
use super::{move_rows, written_column, Executor};

/// Whether a table's indexes are still as the statement found them
type IndexesHeld<'a> = &'a dyn Fn(&dyn Table) -> bool;

/// Whether an autocommit upsert whose commit met, on a key its target
/// names, a key another transaction committed first runs once more over
/// it. Not once a function has been registered: what it did in the first
/// run, the rolled back rows aside, would be done again, so the first
/// error is returned, as a SELECT does under the same rule
pub(super) fn upsert_runs_again() -> bool {
    !crate::functions::global_registry().has_registered_functions()
}

/// Check whether a constraint violation matches the ON CONFLICT target columns.
/// Returns true if the conflict should be handled (DO UPDATE / DO NOTHING).
/// Returns false if the violation is on a different constraint, meaning the
/// error should be re-raised. A change to the table's definition since the
/// statement began may have replaced the index a violation names by its
/// name: that is the error.
///
/// When `conflict_target` is empty (MySQL ON DUPLICATE KEY UPDATE style),
/// all conflicts match. When specified (PostgreSQL ON CONFLICT (cols) style),
/// only violations on matching columns are handled.
pub(super) fn conflict_matches_target(
    conflict_target: &[Identifier],
    table: &dyn Table,
    indexes_held: IndexesHeld<'_>,
    error: &Error,
) -> Result<bool> {
    // Empty target = match all conflicts (MySQL semantics)
    if conflict_target.is_empty() {
        return Ok(true);
    }
    let schema = table.schema();
    let target = || conflict_target.iter().map(|id| id.value_lower.as_str());

    match error {
        Error::PrimaryKeyConstraint { .. } => {
            // The target names the primary key's columns, each of them
            let key = || {
                (schema.columns.iter())
                    .filter(|c| c.primary_key)
                    .map(|c| c.name_lower.as_str())
            };
            Ok(target().all(|t| key().any(|k| k == t)) && key().all(|k| target().any(|t| t == k)))
        }
        Error::UniqueConstraint { index, column, .. } => {
            let Some(found) = held_index(table, indexes_held, index, column)? else {
                return Ok(false);
            };
            let violated: SmallVec<[&str; 4]> = (found.column_ids().iter())
                .filter_map(|&at| schema.columns.get(at as usize))
                .map(|c| c.name.as_str())
                .collect();
            Ok(violated.iter().all(|v| target().any(|t| eq_names(v, t)))
                && target().all(|t| violated.iter().any(|v| eq_names(v, t))))
        }
        _ => Ok(false),
    }
}

/// The unique index named `index` in a violation, while it is still the one
/// that raised it: unique, on the columns `column` spells, by the index's
/// names or the table's. None for another index under that name; the error
/// once the schema changed since the statement began, which can replace it
/// by one spelled the same
#[cold]
#[inline(never)]
fn held_index(
    table: &dyn Table,
    indexes_held: IndexesHeld<'_>,
    index: &str,
    column: &str,
) -> Result<Option<Arc<dyn crate::storage::traits::Index>>> {
    let found = table.get_index(index);
    #[cfg(feature = "test-failpoints")]
    crate::test_failpoints::violated_index_taken();
    // Read after the index: the generation moves before the map shows a
    // change, so an index that took the name has moved it
    if !indexes_held(table) {
        return Err(Error::SchemaChanged {
            table: table.schema().table_name.to_string(),
        });
    }
    let Some(found) = found.filter(|found| found.is_unique()) else {
        return Ok(None);
    };
    let schema = table.schema();
    let by_schema: SmallVec<[&str; 4]> = (found.column_ids().iter())
        .filter_map(|&at| schema.columns.get(at as usize))
        .map(|c| c.name.as_str())
        .collect();
    let spelled = found.column_names().join(", ") == column || by_schema.join(", ") == column;
    Ok(spelled.then_some(found))
}

/// Compiled ON DUPLICATE KEY UPDATE clause, reused for every conflicting row
/// and kept in the statement's plan cache
pub(crate) struct CompiledUpsert {
    /// (column_index, column_type, vector_dimensions, compiled_program)
    compiled_updates: Vec<(usize, DataType, u16, super::expression::SharedProgram)>,
    /// DO UPDATE ... WHERE, read against the row met and the EXCLUDED row
    compiled_where: Option<super::expression::SharedProgram>,
    /// CHECK constraints of the updated columns
    compiled_checks: Vec<CompiledCheck>,
    /// Whether the programs read the row met with its row id past its columns
    widens: bool,
}

/// An ON CONFLICT DO UPDATE whose programs are prepared: `upsert` holds
/// them, over the row met joined with the excluded row, and `runner`
/// answers their subqueries
pub(super) struct ConflictRun<'r, 'a> {
    pub(super) runner: &'r super::prepared_select::DmlRunner<'a>,
    pub(super) upsert: Arc<CompiledUpsert>,
    /// The row met and the excluded row as one row, reused across conflicts
    pub(super) joined: std::cell::RefCell<Row>,
}

/// An ON CONFLICT DO UPDATE's SET values, each with the column it writes,
/// and its WHERE
type ConflictClauses = (Vec<(usize, Expression)>, Option<Expression>);

impl Executor {
    /// Build a `CompiledUpsert` from `schema` and `stmt` once per INSERT statement.
    /// This avoids re-compiling update expressions and re-parsing CHECK constraint SQL
    /// for every conflicting row in an upsert batch.
    pub(super) fn compile_upsert(
        schema: &crate::core::Schema,
        stmt: &InsertStatement,
    ) -> Result<CompiledUpsert> {
        use super::expression::{CompileContext, ExprCompiler, SharedProgram};
        use crate::functions::registry::global_registry;

        let (update_specs, update_where) = Self::conflict_sets(schema, stmt)?;
        let widens = Self::conflict_widens(schema, stmt);

        let column_names: Vec<String> = super::prepared_select::read_names(schema, widens).to_vec();

        // Build EXCLUDED column name list for the second row source.
        let excluded_columns: Vec<String> = (schema.column_names_owned().iter())
            .map(|c| qualified("excluded", c))
            .collect();

        // Compile each update expression with EXCLUDED as the second row source.
        let mut compiled_updates: Vec<(usize, DataType, u16, SharedProgram)> =
            Vec::with_capacity(update_specs.len());
        for (idx, expr) in &update_specs {
            let compile_ctx = CompileContext::new(&column_names, global_registry())
                .with_second_row(&excluded_columns);
            let compiler = ExprCompiler::new(&compile_ctx);
            match compiler.compile(expr) {
                Ok(program) => {
                    let column = &schema.columns[*idx];
                    compiled_updates.push((
                        *idx,
                        column.data_type,
                        column.vector_dimensions,
                        CompactArc::new(program),
                    ));
                }
                Err(e) => {
                    return Err(Error::internal(format!(
                        "failed to compile ON CONFLICT update expression: {}",
                        e
                    )));
                }
            }
        }

        // DO UPDATE ... WHERE is compiled the same way, with EXCLUDED as the
        // second row source
        let compiled_where = match &update_where {
            Some(expr) => {
                let compile_ctx = CompileContext::new(&column_names, global_registry())
                    .with_second_row(&excluded_columns);
                let program = ExprCompiler::new(&compile_ctx).compile(expr).map_err(|e| {
                    Error::internal(format!(
                        "failed to compile ON CONFLICT update condition: {}",
                        e
                    ))
                })?;
                Some(CompactArc::new(program))
            }
            None => None,
        };

        Self::upsert_of(schema, compiled_updates, compiled_where, widens)
    }

    /// Whether `stmt`'s ON CONFLICT SET values or WHERE read the row id of
    /// a row met in `schema`'s table, which has no primary key
    pub(in crate::executor) fn conflict_widens(
        schema: &crate::core::Schema,
        stmt: &InsertStatement,
    ) -> bool {
        let clauses = stmt.update_expressions.iter();
        schema.rowid_column().is_none()
            && (clauses.chain(stmt.update_where.as_deref())).any(super::utils::expr_names_rowid)
    }

    /// Each ON CONFLICT SET value of `stmt` with the column it writes, and
    /// its WHERE, a rowid of the row met spelled as the column it reads: the
    /// primary key, quoted, or the row id slot
    pub(in crate::executor) fn conflict_sets(
        schema: &crate::core::Schema,
        stmt: &InsertStatement,
    ) -> Result<ConflictClauses> {
        use crate::parser::{Position, Token, TokenType};
        let key = match schema.rowid_column() {
            Some(at) => schema.columns[at].name.as_str(),
            None => ROWID_SLOT,
        };
        let target = &stmt.table_name.value_lower;
        let spell = |expr: &Expression| {
            super::utils::rowids_respelled(expr, &mut |rowid| {
                let met = match rowid {
                    Expression::QualifiedIdentifier(q) => {
                        q.qualifier.value_lower == *target && q.qualifier.value_lower != "excluded"
                    }
                    _ => true,
                };
                Ok(met.then(|| {
                    let token = Token::new(TokenType::Identifier, key, Position::new(0, 0, 0));
                    Expression::Identifier(Identifier {
                        quoted: true,
                        ..Identifier::new(token, key.to_string())
                    })
                }))
            })
        };
        let mut sets = Vec::with_capacity(stmt.update_columns.len());
        for (column, value) in stmt.update_columns.iter().zip(&stmt.update_expressions) {
            if let Some(at) = written_column(schema, &column.value_lower)? {
                sets.push((at, spell(value)?));
            }
        }
        let where_ = stmt.update_where.as_deref().map(spell).transpose()?;
        Ok((sets, where_))
    }

    /// The upsert writing each program of `compiled_updates` into its column,
    /// of the type and vector width it gives, where `compiled_where` holds,
    /// with the CHECK constraints of those columns
    pub(in crate::executor) fn upsert_of(
        schema: &crate::core::Schema,
        compiled_updates: Vec<(usize, DataType, u16, super::expression::SharedProgram)>,
        compiled_where: Option<super::expression::SharedProgram>,
        widens: bool,
    ) -> Result<CompiledUpsert> {
        // The CHECK constraints reading an updated column, shared immutably:
        // the VM that runs them lives in the setter closure
        let compiled_checks = checks_reading(compile_check_programs(schema)?, |c| {
            compiled_updates.iter().any(|(idx, _, _, _)| *idx == c)
        });
        Ok(CompiledUpsert {
            compiled_updates,
            compiled_where,
            compiled_checks,
            widens,
        })
    }

    /// Apply ON DUPLICATE KEY UPDATE to an existing row.
    /// `insert_values` contains the attempted insert row — accessible via `EXCLUDED.column`
    /// in update expressions (PostgreSQL-style).
    /// `conflict_column` is the unique constraint column(s) that caused the conflict (comma-separated).
    /// Used to build WHERE clause when the table has no primary key.
    /// When `capture_row` is true, returns the post-update row for RETURNING clauses,
    /// its row id past its columns when `returns_id`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_on_duplicate_update(
        &self,
        table: &mut Box<dyn Table>,
        schema: &crate::core::Schema,
        row_id: i64,
        affected: Option<&mut I64Set>,
        conflict_key: Option<(&str, &str, IndexesHeld<'_>)>,
        insert_values: &[Value],
        stmt: &InsertStatement,
        insert_plan: &mut InsertPlan<'_>,
        ctx: &ExecutionContext,
        (capture_row, returns_id): (bool, bool),
        conflict: Option<&ConflictRun<'_, '_>>,
        (pending_parents, update_plans): (
            &mut super::foreign_key::PendingParents<'_>,
            &mut super::foreign_key::UpdatePlans,
        ),
    ) -> Result<(bool, Option<Row>)> {
        // ON CONFLICT DO UPDATE keeps the rows its statement inserted or
        // updated; ON DUPLICATE KEY UPDATE updates such a row again
        if affected.as_ref().is_some_and(|rows| rows.contains(row_id)) {
            return Err(Error::invalid_argument(
                "ON CONFLICT DO UPDATE cannot affect a row a second time in one statement",
            ));
        }
        // Build a WHERE clause to find the specific row
        // Use schema's cached pk_column_index for O(1) lookup
        let pk_col = schema
            .pk_column_index()
            .map(|idx| schema.columns[idx].name.as_str());

        let where_expr: Option<Box<dyn StorageExpr>> = if let Some(pk_name) = pk_col {
            // Table has PK — target by primary key value
            let mut expr =
                ComparisonExpr::new(pk_name, crate::core::Operator::Eq, Value::Integer(row_id));
            expr.prepare_for_schema(schema);
            Some(Box::new(expr))
        } else if let Some((_, conflict_cols, _)) = conflict_key {
            // No PK — target by the unique constraint columns that caused the conflict
            use crate::storage::expression::AndExpr;
            let col_names: Vec<&str> = conflict_cols.split(", ").collect();
            let col_map = schema.column_index_map();
            let mut comparisons: Vec<Box<dyn StorageExpr>> = Vec::with_capacity(col_names.len());
            for col_name in &col_names {
                let col_lower = col_name.to_lowercase();
                if let Some(&idx) = col_map.get(col_lower.as_str()) {
                    let value = insert_values
                        .get(idx)
                        .cloned()
                        .unwrap_or(Value::null_unknown());
                    let mut expr = ComparisonExpr::new(*col_name, crate::core::Operator::Eq, value);
                    expr.prepare_for_schema(schema);
                    comparisons.push(Box::new(expr));
                }
            }
            if comparisons.len() == 1 {
                Some(comparisons.pop().unwrap())
            } else if comparisons.len() > 1 {
                let mut and_expr = AndExpr::new(comparisons);
                and_expr.prepare_for_schema(schema);
                Some(Box::new(and_expr))
            } else {
                None
            }
        } else {
            None
        };

        use super::expression::{ExecuteContext, ExprVM};

        let effective = insert_plan.upsert(schema, stmt)?;

        // Build the EXCLUDED row from insert_values; prepared programs read it joined
        let excluded_row = match conflict {
            Some(_) => Row::new(),
            None => Row::from_values(insert_values.to_vec()),
        };

        // Create VM once and reuse for all rows
        let mut vm = ExprVM::new();

        // Extract params from execution context for use in the setter closure
        let params = ctx.params();
        let transaction_id = ctx.transaction_id();

        // Capture the post-update row for RETURNING clause
        let mut captured_row: Option<Row> = None;

        // The keys the setter changes are asked after the write: a row whose
        // foreign key moved, and each value a child references that it gave up
        let referencing =
            super::foreign_key::find_referencing_fks(&self.engine, &schema.table_name);
        let mut fks_by_ref_col: KeyMap<usize, Vec<(String, crate::core::ForeignKeyConstraint)>> =
            KeyMap::default();
        for (child, fk) in referencing.iter() {
            if let Some(idx) = schema.get_column_index(&fk.referenced_column) {
                fks_by_ref_col
                    .entry(idx)
                    .or_default()
                    .push((child.clone(), fk.clone()));
            }
        }
        let mut fk_rows: Vec<Row> = Vec::new();
        let mut ref_changes: Vec<(usize, Value, Value)> = Vec::new();
        // A row whose primary key the update changes moves to its new id (move_rows)
        let key_set = schema
            .pk_column_index()
            .filter(|pk| effective.compiled_updates.iter().any(|(at, ..)| at == pk));
        let mut moves: Vec<(i64, Row)> = Vec::new();

        // Prepared programs read the row met and the excluded row as one row
        let mut joined = conflict.map(|conflict| conflict.joined.borrow_mut());
        let conflict = conflict.map(|conflict| conflict.runner);

        // Whether the update met the row, whatever its WHERE said, and the
        // row it met that no longer holds the key the conflict was met on
        let (mut met, mut gave_up) = (false, None);
        let key_index = match conflict_key {
            Some((index, column, held)) => {
                Some(held_index(&**table, held, index, column)?.ok_or_else(|| {
                    Error::SchemaChanged {
                        table: schema.table_name.to_string(),
                    }
                })?)
            }
            None => None,
        };
        // Create a setter function that applies the ON DUPLICATE KEY UPDATE
        let mut setter = |id: i64, row: Row| -> Result<(Row, SetRow)> {
            met = true;
            if let Some(index) = &key_index
                && !(index.column_ids().iter())
                    .all(|&at| row.get(at as usize) == insert_values.get(at as usize))
            {
                gave_up = Some(id);
                return Ok((row, SetRow::Skipped));
            }
            let mut row = match effective.widens {
                true => super::prepared_select::widened(row, id),
                false => row,
            };
            if let Some(joined) = joined.as_mut() {
                #[cfg(feature = "test-failpoints")]
                crate::test_failpoints::prepared_dml_site_ran(
                    crate::test_failpoints::PreparedDmlSite::ConflictUpdate,
                );
                joined.clear();
                joined.extend_from_slice(row.as_slice());
                joined.extend_from_slice(insert_values);
            }
            // DO UPDATE ... WHERE leaves the row as it is where it does not hold
            if let Some(program) = &effective.compiled_where {
                let exec_ctx = match (conflict, joined.as_deref()) {
                    (Some(run), Some(joined)) => run.context(joined),
                    _ => ExecuteContext::for_join(&row, &excluded_row).with_run(
                        params,
                        transaction_id,
                        None,
                    ),
                };
                if !vm.execute_bool_checked(program, &exec_ctx)? {
                    if effective.widens {
                        row.pop();
                    }
                    return Ok((row, SetRow::Skipped));
                }
            }

            // Collect all updates first to avoid borrow conflicts
            let updates_to_apply: Vec<(usize, Value)> = {
                // Use for_join to make EXCLUDED columns available as row2
                let exec_ctx = match (conflict, joined.as_deref()) {
                    (Some(run), Some(joined)) => run.context(joined),
                    _ => ExecuteContext::for_join(&row, &excluded_row).with_run(
                        params,
                        transaction_id,
                        None,
                    ),
                };

                let mut updates = Vec::with_capacity(effective.compiled_updates.len());
                for (idx, col_type, vec_dims, program) in &effective.compiled_updates {
                    let coerced = vm
                        .execute(program, &exec_ctx)?
                        .try_into_coerce_to_type(*col_type)?;
                    if *col_type == DataType::Vector {
                        let name = schema.columns.get(*idx).map_or("?", |c| c.name.as_str());
                        coerced.check_vector_column(name, *vec_dims, true)?;
                    }
                    updates.push((*idx, coerced));
                }
                updates
            };

            // Apply the updates, then each CHECK an updated column reads over the row
            let changed = !updates_to_apply.is_empty();
            let original = key_set.map(|_| row.clone());
            let mut fk_moved = false;
            let mut stored_same = true;
            for (idx, new_value) in updates_to_apply {
                let old = row.get(idx);
                // A value stored as it is is also equal: nothing to record or set
                if stored_same && old.is_some_and(|old| old.stored_identical(&new_value)) {
                    continue;
                }
                stored_same = false;
                if let Some(old) = old.filter(|old| **old != new_value) {
                    if !old.is_null() && fks_by_ref_col.contains_key(&idx) {
                        ref_changes.push((idx, old.clone(), new_value.clone()));
                    }
                    fk_moved |= schema.foreign_keys.iter().any(|fk| fk.column_index == idx);
                }
                let _ = row.set(idx, new_value);
            }
            if changed {
                for check in &effective.compiled_checks {
                    run_check(&mut vm, check, &row)?;
                }
            }

            // The row written has the table's columns; one RETURNING reads has its id too
            if effective.widens {
                row.pop();
            }
            if fk_moved {
                fk_rows.push(row.clone());
            }
            if capture_row {
                captured_row = Some(match returns_id {
                    true => super::prepared_select::widened(row.clone(), id),
                    false => row.clone(),
                });
            }
            if let (Some(key), Some(mut original)) = (key_set, original)
                && row.get(key) != original.get(key)
            {
                if effective.widens {
                    original.pop();
                }
                moves.push((id, row));
                return Ok((original, SetRow::Changed));
            }

            // A row whose values all stay stored as they are is claimed, not written
            let set = match (changed, stored_same) {
                (false, _) => SetRow::Skipped,
                (true, true) => SetRow::Same,
                (true, false) => SetRow::Changed,
            };
            Ok((row, set))
        };

        // Prefer direct row_id lookup when we have a concrete conflicting row_id.
        // This avoids a second scan on non-PK upserts after conflict resolution.
        // row_id i64::MIN means "unknown" (sentinel from UniqueConstraint error).
        // A row DO UPDATE ... WHERE left alone is not an updated row
        let updated = if row_id != i64::MIN {
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::updating_by_row_ids();
            table.update_holding_by_row_ids(&[row_id], &mut setter, ctx.deadline_of_call())?
        } else {
            let plan = where_expr.as_deref().and_then(|e| table.index_plan(e));
            let access = plan.as_ref().map_or(ScanAccess::Seq, ScanAccess::Index);
            table.update_holding(
                access,
                where_expr.as_deref(),
                &mut setter,
                ctx.deadline_of_call(),
            )?
        };
        // The row met gave up the key: another transaction changed it since
        if let Some(id) = gave_up {
            return Err(table.unseen_row_conflict(id));
        }
        // The key belongs to a row the statement cannot see: another
        // transaction's, still open, or gone since; either way not updated here
        if row_id != i64::MIN && !met {
            return Err(table.unseen_row_conflict(row_id));
        }
        if let (Some(rows), true) = (affected, updated > 0) {
            rows.insert(row_id);
            let key = schema.pk_column_index();
            for (_, row) in &moves {
                if let Some(Value::Integer(moved)) = key.and_then(|at| row.get(at)) {
                    rows.insert(*moved);
                }
            }
        }
        move_rows(&mut **table, moves)?;

        let txn_id = table.txn_id();
        for row in &fk_rows {
            super::foreign_key::check_inserted_parents(
                &self.engine,
                txn_id,
                schema,
                row,
                pending_parents,
            )?;
        }
        let mut by_column: Vec<(usize, Vec<(Value, Value)>)> = Vec::new();
        for (idx, old, new) in ref_changes {
            let Some(fks) = fks_by_ref_col.get(&idx) else {
                continue;
            };
            if super::foreign_key::fk_tree_needs_precheck(&self.engine, fks) {
                super::foreign_key::pre_check_restrict_for_update(
                    &self.engine,
                    txn_id,
                    &schema.table_name,
                    &old,
                    fks,
                )?;
            }
            by_column.push((idx, vec![(old, new)]));
        }
        if !by_column.is_empty() {
            super::foreign_key::enforce_update_actions(
                &self.engine,
                txn_id,
                &schema.table_name,
                by_column,
                Some(pending_parents),
                update_plans,
                ctx.deadline_of_call(),
            )?;
        }

        Ok((updated > 0, captured_row))
    }

    /// Find a row by unique index value (supports single and composite unique constraints).
    /// Uses direct index lookup (O(1) hash) instead of full table scan.
    pub(super) fn find_row_by_unique_index(
        &self,
        table: &dyn Table,
        schema: &crate::core::Schema,
        index_name: &str,
        column_name: &str,
        row_values: &[Value],
    ) -> Result<Option<i64>> {
        // Try direct index lookup first (O(1) for hash/multi-column indexes)
        if let Some(index) = table.get_index(index_name) {
            // Build the value array in the index's column order
            let col_ids = index.column_ids();
            let mut lookup_values: Vec<Value> = Vec::with_capacity(col_ids.len());
            for &col_id in col_ids {
                let value = row_values
                    .get(col_id as usize)
                    .cloned()
                    .unwrap_or(Value::null_unknown());
                lookup_values.push(value);
            }

            let row_ids = index.get_row_ids_equal(&lookup_values);
            if let Some(&row_id) = row_ids.first() {
                return Ok(Some(row_id));
            }
            // Hot index didn't find it — fall through to scan-based lookup
            // which searches both hot buffer AND cold segments.
        }

        if let Some(row_id) =
            table.find_unique_conflict_row_id(index_name, column_name, row_values)?
        {
            return Ok(Some(row_id));
        }

        // Fallback: scan with filter expression (searches hot + cold via SegmentedTable)
        let col_names: Vec<&str> = column_name.split(", ").collect();

        let mut comparisons: Vec<Box<dyn StorageExpr>> = Vec::with_capacity(col_names.len());
        for col_name in &col_names {
            let col_lower = col_name.to_lowercase();
            let col_idx = match schema.column_index_map().get(&col_lower) {
                Some(&idx) => idx,
                None => return Ok(None),
            };
            let value = row_values
                .get(col_idx)
                .cloned()
                .unwrap_or(Value::null_unknown());

            let mut expr = ComparisonExpr::new(*col_name, crate::core::Operator::Eq, value);
            expr.prepare_for_schema(schema);
            comparisons.push(Box::new(expr));
        }

        let scan_expr: Box<dyn StorageExpr> = if comparisons.len() == 1 {
            comparisons.pop().unwrap()
        } else {
            use crate::storage::expression::AndExpr;
            let mut and_expr = AndExpr::new(comparisons);
            and_expr.prepare_for_schema(schema);
            Box::new(and_expr)
        };

        // Only project the PK column (if any) — we only need the row_id,
        // not the full row. This avoids materializing all columns.
        let pk_idx = schema.pk_column_index();
        let column_indices: Vec<usize> = if let Some(pk) = pk_idx {
            vec![pk]
        } else {
            vec![0]
        };
        let plan = table.index_plan(&*scan_expr);
        let access = plan.as_ref().map_or(ScanAccess::Seq, ScanAccess::Index);
        let mut scanner = table.scan_access(
            access,
            &column_indices,
            None,
            Some(&*scan_expr),
            Deadline::NONE,
        )?;

        let result = if scanner.next() {
            let row_id = scanner.current_row_id();
            if row_id >= 0 {
                Some(row_id)
            } else if pk_idx.is_some() {
                // PK column is at index 0 in our minimal projection
                let row = scanner.row();
                if let Some(Value::Integer(id)) = row.get(0) {
                    Some(*id)
                } else {
                    Some(row_id)
                }
            } else {
                Some(row_id)
            }
        } else {
            None
        };

        let scan_error = scanner.err().cloned();
        scanner.close()?;
        if let Some(error) = scan_error {
            return Err(error);
        }
        Ok(result)
    }
}
