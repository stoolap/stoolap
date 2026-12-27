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

use crate::common::deadline::DeadlineSite;
use crate::common::names::eq_names;
use crate::common::KeyMap;
use crate::core::{Error, Result, Row, Value};
use crate::executor::context::ExecutionContext;
use crate::executor::pushdown;
use crate::executor::query_cache::NestedPlan;
use crate::executor::result::ExecResult;
use crate::expr::stored_default::validate_coercion;
use crate::expr::subquery::has_subqueries;
use crate::parser::ast::{Expression, UpdateStatement};
use crate::parser::parse_stored_expression;
use crate::storage::expression::Expression as StorageExpr;
use crate::storage::traits::transaction::StatementTable;
use crate::storage::traits::{QueryResult, ScanAccess, SetRow};
use std::sync::Arc;

use super::checks::{checks_reading, compile_check_programs, run_check};
use super::{move_rows, set_changes, written_column, Executor, StatementRollback};

impl Executor {
    /// Execute an UPDATE statement
    /// The expression a column's DEFAULT stands for in an UPDATE: its
    /// default value, else its default expression, else NULL
    fn column_default_expression(schema: &crate::core::Schema, name: &str) -> Result<Expression> {
        let column = schema
            .columns
            .iter()
            .find(|c| eq_names(&c.name, name))
            .ok_or_else(|| Error::ColumnNotFound(name.to_string()))?;
        // The expression comes first: a value kept beside it was computed
        // once, when the column was added, and a RANDOM() default must be
        // drawn again for every row
        match (&column.default_expr, &column.default_value) {
            (None, Some(value)) => Ok(crate::expr::constant::value_to_expression(value)),
            (Some(text), _) => parse_stored_expression(text, "default", name),
            (None, None) => Ok(crate::expr::constant::value_to_expression(
                &Value::null_unknown(),
            )),
        }
    }

    pub(crate) fn execute_update(
        &self,
        stmt: &UpdateStatement,
        ctx: &ExecutionContext,
        plan: Option<&NestedPlan>,
    ) -> Result<Box<dyn QueryResult>> {
        let shown;
        let stmt = match self.returning_shown(&stmt.table_name.value_lower, &stmt.returning)? {
            Some(returning) => {
                shown = UpdateStatement {
                    returning,
                    ..stmt.clone()
                };
                &shown
            }
            None => stmt,
        };
        let compiled = plan.map(NestedPlan::slot);
        // A WITH clause is run first, so the subqueries can read it
        let ctx_with_ctes;
        let ctx = match &stmt.with {
            Some(with_clause) => {
                let plans = plan.map_or(&[][..], |plan| plan.dml_ctes(with_clause));
                let registry = self.materialize_ctes(with_clause, plans, ctx, None)?;
                ctx_with_ctes = ctx.with_cte_data(registry.data());
                &ctx_with_ctes
            }
            None => ctx,
        };
        // OPTIMIZATION: Use pre-computed lowercase name to avoid allocation per query
        let table_name = &stmt.table_name.value_lower;

        // Check if there's an active explicit transaction
        let mut active_tx = self.active_transaction.lock();
        let statement_rollback = StatementRollback::new(&self.engine, active_tx.as_ref());

        // Without a view the prepared subqueries read a snapshot taken before the write
        let snapshot_ctx;
        let ctx = if active_tx.is_none()
            && ctx.statement_view().is_none()
            && ctx.statement_snapshot().is_none()
            && (stmt.where_clause.as_deref().is_some_and(has_subqueries)
                || stmt.updates.values().any(has_subqueries)
                || stmt.returning.iter().any(has_subqueries))
            && self
                .dml_family(
                    stmt.where_clause.as_deref(),
                    stmt.updates
                        .values()
                        .filter(|e| !matches!(e, Expression::Default(_)))
                        .chain(
                            stmt.returning
                                .iter()
                                .any(has_subqueries)
                                .then(|| super::prepared_select::returning_values(&stmt.returning))
                                .into_iter()
                                .flatten(),
                        ),
                )
                .is_ok()
        {
            let snapshot = self.new_statement_snapshot(self.isolation_level(), None)?;
            snapshot_ctx = ctx.with_statement_snapshot(snapshot);
            &snapshot_ctx
        } else {
            ctx
        };

        let (mut table, should_auto_commit, standalone_tx) =
            if let Some(ref mut tx_state) = *active_tx {
                // Use the active transaction
                // NOTE: table_name is already lowercase (value_lower from AST)
                let table = tx_state.transaction.get_statement_table(table_name)?;

                // Store a reference to this table for commit/rollback
                if !tx_state.tables.contains_key(table_name.as_str()) {
                    tx_state.tables.insert(
                        table_name.to_string(),
                        tx_state.transaction.get_statement_table(table_name)?,
                    );
                }

                (table, false, None)
            } else {
                // No active transaction - create a standalone transaction with auto-commit
                let tx = self.begin_transaction()?;
                let table = tx.get_statement_table(table_name)?;
                (table, true, Some(tx))
            };

        // Drop the lock before doing work
        drop(active_tx);
        #[cfg(feature = "test-failpoints")]
        crate::executor::failpoints::dml_table_opened();

        // Check for RETURNING clause
        let has_returning = !stmt.returning.is_empty();

        // Pre-compute column names and indices to avoid schema borrow conflicts
        let schema = table.schema();

        // SET col = DEFAULT reads the column's default
        let defaulted_stmt;
        let stmt = if stmt
            .updates
            .values()
            .any(|e| matches!(e, Expression::Default(_)))
        {
            let mut updates = stmt.updates.clone();
            for (name, expr) in updates.iter_mut() {
                if matches!(expr, Expression::Default(_)) {
                    *expr = Self::column_default_expression(schema, name.as_str())?;
                }
            }
            defaulted_stmt = UpdateStatement {
                updates,
                ..stmt.clone()
            };
            &defaulted_stmt
        } else {
            stmt
        };

        // OPTIMIZATION: Use CompactArc<Vec<String>> to share column names without cloning
        let column_names = schema.column_names_arc();

        // Each SET column with its value, found once; a row's id is its
        // primary key's value, so a row whose key the statement changes is
        // moved to its new id once every row is set (move_rows)
        let mut sets: Vec<(usize, &Expression)> = Vec::with_capacity(stmt.updates.len());
        let mut key_set = None;
        for (col_name, expr) in stmt.updates.iter() {
            if let Some(at) = written_column(schema, &col_name.to_lowercase())? {
                key_set = key_set.or((schema.pk_column_index() == Some(at)).then_some(at));
                sets.push((at, expr));
            }
        }
        let sets_column = |at: usize| sets.iter().any(|(set, _)| *set == at);

        // The foreign keys of the columns set, for parent validation
        let fk_cols_in_update: Vec<(usize, crate::core::ForeignKeyConstraint)> = schema
            .foreign_keys
            .iter()
            .filter(|fk| sets_column(fk.column_index))
            .map(|fk| (fk.column_index, fk.clone()))
            .collect();
        let has_fk_updates = !fk_cols_in_update.is_empty();

        // Check if this table is referenced by child tables via columns being updated.
        // This handles CASCADE/RESTRICT/SET NULL for UNIQUE columns referenced by child FKs.
        let all_referencing_fks =
            super::foreign_key::find_referencing_fks(&self.engine, table_name);
        let referencing_fks_for_update: Arc<Vec<(String, crate::core::ForeignKeyConstraint)>> =
            if all_referencing_fks.is_empty() {
                all_referencing_fks
            } else {
                let col_map = schema.column_index_map();
                let relevant: Vec<_> = all_referencing_fks
                    .iter()
                    .filter(|(_, fk)| {
                        col_map
                            .get(fk.referenced_column.to_lowercase().as_str())
                            .is_some_and(|&idx| sets_column(idx))
                    })
                    .cloned()
                    .collect();
                Arc::new(relevant)
            };

        // FK schema of the handle the rows are read through (CompactArc ref-count bump)
        let fk_update_schema = if has_fk_updates {
            Some(table.schema_arc())
        } else {
            None
        };

        // A statement of the prepared family runs through one runner, whose
        // subqueries read the tables as the statement found them
        let returning_sites =
            (!stmt.returning.is_empty()).then_some(super::prepared_select::ReturningSites {
                table: table_name,
                schema,
                values: &stmt.returning,
            });
        // A plan holding a prepared statement fit for this run answers it
        let held = compiled.and_then(|slot| {
            self.held_prepared_dml(slot, schema, None, returning_sites.as_ref(), ctx)
        });
        let in_family = held.is_some()
            || self
                .dml_family(
                    stmt.where_clause.as_deref(),
                    stmt.updates
                        .values()
                        .chain(super::prepared_select::returning_values(&stmt.returning)),
                )
                .is_ok();
        let where_prepared = in_family && stmt.where_clause.is_some();
        let held_dml;
        let dml_run = if in_family {
            let (prepared, tables) = self.open_prepared_dml(
                compiled,
                held,
                schema,
                table_name,
                stmt.where_clause.as_deref(),
                &sets,
                &[] as &[Vec<Expression>],
                None,
                returning_sites.as_ref(),
                standalone_tx
                    .as_deref()
                    .filter(|_| ctx.statement_snapshot().is_none()),
                ctx,
            )?;
            held_dml = prepared;
            let run = super::prepared_select::DmlRunner::new(
                self,
                &held_dml,
                ctx,
                tables,
                table.row_count_hint(),
            )?;
            Some(run)
        } else {
            None
        };

        // Build WHERE expression for storage layer
        // Try to convert to storage expression, fall back to in-memory filtering if not possible
        let (where_expr, memory_where_clause): (Option<Box<dyn StorageExpr>>, Option<Expression>) =
            if where_prepared {
                // The runner reads the rows a prepared WHERE passes
                (None, None)
            } else if let Some(ref where_clause) = stmt.where_clause {
                // Try to push down predicate to storage layer
                let (storage_expr, needs_mem) =
                    pushdown::try_pushdown(where_clause, schema, Some(ctx));
                if needs_mem {
                    // Complex expression (like a + b > 100) - use in-memory filtering
                    (storage_expr, Some((**where_clause).clone()))
                } else {
                    (storage_expr, None)
                }
            } else {
                (None, None)
            };

        // The WHERE the prepared family does not ask, compiled once over the
        // target's row; a failure to compile is the error of a row reaching it
        let memory_where_program = memory_where_clause.as_ref().map(|expr| {
            super::aggregation::compile_over_slots(
                expr,
                &column_names,
                crate::functions::global_registry(),
                None,
                false,
                Some(ctx.params()),
            )
        });

        // Use RefCell to collect updated rows for RETURNING clause and FK validation
        use std::cell::RefCell;
        let returning_rows: RefCell<Vec<Row>> = RefCell::new(Vec::new());
        // (old row id, row) of each row whose primary key the statement changes
        let moves: RefCell<Vec<(i64, Row)>> = RefCell::new(Vec::new());
        // Collect new FK values and referenced-column old/new pairs from setter
        let fk_new_values: RefCell<Vec<Row>> = RefCell::new(Vec::new());
        // (referenced_col_idx, old_value, new_value) for FK cascade enforcement
        let ref_col_changes: RefCell<Vec<(usize, Value, Value)>> = RefCell::new(Vec::new());
        // The matched rows whose SET changed a value
        let changed_rows = std::cell::Cell::new(0i64);

        // Pre-compute referenced column indices for FK cascade enforcement.
        // Shared by both correlated and non-correlated update paths.
        let ref_col_indices_for_fk: Vec<usize> = if !referencing_fks_for_update.is_empty() {
            let col_map = schema.column_index_map();
            referencing_fks_for_update
                .iter()
                .filter_map(|(_, fk)| {
                    col_map
                        .get(fk.referenced_column.to_lowercase().as_str())
                        .copied()
                })
                .collect::<crate::common::KeySet<usize>>()
                .into_iter()
                .collect()
        } else {
            Vec::new()
        };

        // Pre-partition FKs by referenced column index for post-update dispatch.
        // This avoids re-borrowing schema after table.update().
        let fks_by_ref_col: KeyMap<usize, Vec<(String, crate::core::ForeignKeyConstraint)>> =
            if !referencing_fks_for_update.is_empty() {
                let col_map = schema.column_index_map();
                let mut map: KeyMap<usize, Vec<(String, crate::core::ForeignKeyConstraint)>> =
                    KeyMap::default();
                for (tbl, fk) in referencing_fks_for_update.iter() {
                    if let Some(&idx) = col_map.get(fk.referenced_column.to_lowercase().as_str()) {
                        map.entry(idx).or_default().push((tbl.clone(), fk.clone()));
                    }
                }
                map
            } else {
                KeyMap::default()
            };

        // Create a setter function that applies updates using pre-computed indices
        // If we need memory filtering, include the WHERE check in the setter
        let rows_affected = {
            // CRITICAL: Pre-compile update expressions ONCE before the loop
            // Compile directly from source expressions (no intermediate cloning!)
            use super::prepared_select::Candidates;
            use crate::expr::program::SharedProgram;
            use crate::expr::vm::{ExecuteContext, ExprVM};

            // Each SET column's program: the prepared statement's, else
            // compiled from the statement's expressions for this run
            let compiled_sets: Vec<(usize, SharedProgram)> = match &dml_run {
                Some(_) => Vec::new(),
                None => {
                    let registry = crate::functions::global_registry();
                    sets.iter()
                        .map(|&(idx, expr)| {
                            super::aggregation::compile_over_slots(
                                expr,
                                &column_names,
                                registry,
                                None,
                                false,
                                None,
                            )
                            .map(|program| (idx, program))
                        })
                        .collect::<Result<_>>()?
                }
            };
            let set_programs: &[(usize, SharedProgram)] = match &dml_run {
                Some(run) => run.sets(),
                None => &compiled_sets,
            };

            // The schema each SET column's type and name are read from, held
            // past the setter's mutable borrow of the table
            let set_schema = table.schema_arc();

            // The CHECK constraints reading an updated column, held by the plan
            let compiled_check_exprs = match &dml_run {
                Some(run) => run.update_checks(schema)?,
                None => Arc::new(checks_reading(compile_check_programs(schema)?, |c| {
                    set_programs.iter().any(|(idx, _)| *idx == c)
                })),
            };

            // Create VM once and reuse for all rows
            let mut vm = ExprVM::new();
            // Extract params before the closure so they can be captured
            let params = ctx.params();
            let transaction_id = ctx.transaction_id();
            let candidates = match dml_run.as_ref().filter(|_| where_prepared) {
                Some(run) => Some(run.candidates(&*table, ctx)?),
                None => None,
            };
            // Who asks each row its WHERE, chosen once for the statement
            enum RowWhere<'w, 'r> {
                Passed,
                Runner(&'w super::prepared_select::DmlRunner<'r>),
                Program(&'w SharedProgram),
                Failed(&'w Error),
            }
            let row_where = match (&dml_run, &candidates) {
                (Some(run), Some(Candidates::Keyed(_) | Candidates::Scan(_))) => {
                    RowWhere::Runner(run)
                }
                (_, Some(_)) => RowWhere::Passed,
                (_, None) => match &memory_where_program {
                    Some(Ok(program)) => RowWhere::Program(program),
                    Some(Err(error)) => RowWhere::Failed(error),
                    None => RowWhere::Passed,
                },
            };
            // The context each row's programs read, built once over no row
            let no_row = Row::new();
            let row_ctx = match &dml_run {
                Some(run) => run.context(&no_row),
                None => ExecuteContext::new(&no_row).with_run(params, transaction_id, None),
            };
            let widen = dml_run.as_ref().is_some_and(|run| run.widens());
            let mut set_row = |row_id: i64, row: Row| -> Result<(Row, SetRow)> {
                ctx.charge(DeadlineSite::Update, 1)?;
                let mut row = match widen {
                    true => super::prepared_select::widened(row, row_id),
                    false => row,
                };
                // Execute pre-compiled programs (no recompilation per row)
                let updates_to_apply: Vec<(usize, Value)> = {
                    let exec_ctx = ExecuteContext {
                        row: &row,
                        ..row_ctx
                    };

                    // In-memory WHERE filtering shares the row context
                    match row_where {
                        RowWhere::Passed => {}
                        RowWhere::Runner(run) => {
                            #[cfg(feature = "test-failpoints")]
                            crate::executor::failpoints::prepared_dml_site_ran(
                                crate::executor::failpoints::PreparedDmlSite::UpdateWhere,
                            );
                            if !run.matches(&mut vm, &exec_ctx)? {
                                return Ok((row, SetRow::Skipped));
                            }
                        }
                        RowWhere::Program(program) => {
                            if !vm.execute_bool_checked(program, &exec_ctx)? {
                                return Ok((row, SetRow::Skipped));
                            }
                        }
                        RowWhere::Failed(error) => return Err(error.clone()),
                    }

                    let mut updates = Vec::with_capacity(set_programs.len());
                    for (idx, program) in set_programs {
                        let column = &set_schema.columns[*idx];
                        // Propagate VM errors (overflow etc.): silently
                        // skipping a SET column would half-apply the row.
                        // Coercion validates like INSERT and the fast path
                        // (vector dims, no silent non-null-to-NULL).
                        #[cfg(feature = "test-failpoints")]
                        if dml_run.is_some() {
                            crate::executor::failpoints::prepared_dml_site_ran(
                                crate::executor::failpoints::PreparedDmlSite::UpdateSet,
                            );
                        }
                        let v = vm.execute(program, &exec_ctx)?;
                        let coerced = v.coerce_to_type(column.data_type);
                        validate_coercion(
                            &v,
                            &coerced,
                            &column.name,
                            column.data_type,
                            column.vector_dimensions,
                        )?;
                        updates.push((*idx, coerced));
                    }
                    updates
                };

                // Now apply all the computed values to the row
                let changed = !updates_to_apply.is_empty();

                // Capture old values of referenced columns before applying changes
                let ref_old_values: Vec<(usize, Value)> =
                    if changed && !ref_col_indices_for_fk.is_empty() {
                        ref_col_indices_for_fk
                            .iter()
                            .filter_map(|&ci| row.get(ci).map(|v| (ci, v.clone())))
                            .collect()
                    } else {
                        Vec::new()
                    };

                let original = key_set.map(|_| row.clone());
                let (values_changed, stored_same) = set_changes(&row, updates_to_apply.iter());
                let same = changed && stored_same;
                for (idx, new_value) in updates_to_apply {
                    let _ = row.set(idx, new_value);
                }
                if values_changed {
                    changed_rows.set(changed_rows.get() + 1);
                }

                // Each CHECK an updated column reads, over the row as it now is
                if changed {
                    for check in compiled_check_exprs.iter() {
                        run_check(&mut vm, check, &row)?;
                    }
                }

                // Collect FK values for post-update validation
                if changed && has_fk_updates {
                    fk_new_values.borrow_mut().push(row.clone());
                }

                // Track referenced column changes for FK cascade enforcement
                if !ref_old_values.is_empty() {
                    for (ci, old_val) in &ref_old_values {
                        if let Some(new_val) = row.get(*ci)
                            && old_val != new_val
                        {
                            ref_col_changes.borrow_mut().push((
                                *ci,
                                old_val.clone(),
                                new_val.clone(),
                            ));
                        }
                    }
                }

                // Collect row for RETURNING clause
                if changed && has_returning {
                    returning_rows.borrow_mut().push(row.clone());
                }

                // A row whose key changes is held as it was, claimed for the
                // statement, and moved once every row is set
                if let (Some(key), Some(original)) = (key_set, original)
                    && row.get(key) != original.get(key)
                {
                    let mut row = row;
                    if widen {
                        row.pop();
                    }
                    moves.borrow_mut().push((row_id, row));
                    return Ok((original, SetRow::Changed));
                }

                let set = match (changed, same) {
                    (false, _) => SetRow::Skipped,
                    (true, true) => SetRow::Same,
                    (true, false) => SetRow::Changed,
                };
                Ok((row, set))
            };
            // A widened row is written without its row id
            let mut setter = |row_id: i64, row: Row| -> Result<(Row, SetRow)> {
                let (mut row, set) = set_row(row_id, row)?;
                if widen {
                    row.pop();
                }
                Ok((row, set))
            };

            // OPTIMIZATION: Use SELECT executor to find matching row_ids, then batch update.
            // This reuses ALL SELECT optimizations: indexes, semi-joins, parallel execution, etc.

            if let Some(candidates) = candidates {
                match candidates {
                    Candidates::Pruned => 0,
                    Candidates::Keyed(mut row_ids) => {
                        row_ids.sort_unstable();
                        #[cfg(feature = "test-failpoints")]
                        crate::executor::failpoints::updating_by_row_ids();
                        table.update_holding_by_row_ids(
                            &row_ids,
                            &mut setter,
                            ctx.deadline_of_call(),
                        )?
                    }
                    Candidates::Scan(expr) | Candidates::Whole(expr) => {
                        // The access the plan decided, else the rule's answer now
                        let plan;
                        let access = match dml_run.as_ref().and_then(|run| run.access(&*table)) {
                            Some(access) => access,
                            None => {
                                plan = expr.as_deref().and_then(|e| table.index_plan(e));
                                plan.as_ref().map_or(ScanAccess::Seq, ScanAccess::Index)
                            }
                        };
                        #[cfg(feature = "test-failpoints")]
                        crate::executor::failpoints::scan_access_taken(&access);
                        table.update_holding(
                            access,
                            expr.as_deref(),
                            &mut setter,
                            ctx.deadline_of_call(),
                        )?
                    }
                }
            } else {
                // The storage layer reads the rows the WHERE names; the setter
                // asks each the part it does not take
                let plan = where_expr.as_deref().and_then(|e| table.index_plan(e));
                let access = plan.as_ref().map_or(ScanAccess::Seq, ScanAccess::Index);
                table.update_holding(
                    access,
                    where_expr.as_deref(),
                    &mut setter,
                    ctx.deadline_of_call(),
                )?
            }
        };
        move_rows(&mut *table, moves.into_inner())?;

        // Post-update FK validation: check new FK values reference existing parent rows
        if has_fk_updates {
            let fk_rows = fk_new_values.into_inner();
            if let Some(ref fk_schema) = fk_update_schema {
                for row in &fk_rows {
                    ctx.charge(DeadlineSite::ForeignKey, 1)?;
                    super::foreign_key::check_parent_exists(
                        &self.engine,
                        table.txn_id(),
                        fk_schema,
                        row,
                    )?;
                }
            }
        }

        // Post-update referenced-column change enforcement: each value the
        // statement changed is checked against RESTRICT, then CASCADE/SET NULL apply
        if !fks_by_ref_col.is_empty() {
            // Each column's changes cascade together, so a child row is
            // matched by the value the statement found, once
            let mut by_column: KeyMap<usize, Vec<(Value, Value)>> = KeyMap::default();
            let restricted: Vec<usize> = fks_by_ref_col
                .iter()
                .filter(|(_, fks)| super::foreign_key::fk_tree_needs_precheck(&self.engine, fks))
                .map(|(&col_idx, _)| col_idx)
                .collect();
            for (col_idx, old_val, new_val) in ref_col_changes.into_inner() {
                if let Some(fks) = fks_by_ref_col.get(&col_idx) {
                    if restricted.contains(&col_idx) {
                        ctx.charge(DeadlineSite::ForeignKey, 1)?;
                        super::foreign_key::pre_check_restrict_for_update(
                            &self.engine,
                            table.txn_id(),
                            table_name,
                            &old_val,
                            fks,
                        )?;
                    }
                    by_column
                        .entry(col_idx)
                        .or_default()
                        .push((old_val, new_val));
                }
            }
            if !by_column.is_empty() {
                super::foreign_key::enforce_update_actions(
                    &self.engine,
                    table.txn_id(),
                    table_name,
                    by_column.into_iter().collect(),
                    None,
                    &mut Default::default(),
                    ctx.deadline_of_call(),
                )?;
            }
        }

        // Invalidate semantic cache for this table BEFORE commit
        // CRITICAL: Must invalidate before commit to prevent stale data window
        if rows_affected > 0 {
            self.semantic_cache.invalidate_table(table_name);
        }

        if has_returning {
            return statement_rollback.finish(self.finish_returning(
                &stmt.returning,
                returning_rows.into_inner(),
                &column_names,
                ctx,
                standalone_tx,
                dml_run.as_ref(),
                None,
            ));
        }

        // A statement whose reads a truncate or drop overtook commits nothing
        ctx.view_held()?;
        // Nor one that outlasted its deadline
        ctx.check_deadline()?;
        // Commit if this is a standalone (auto-commit) transaction
        if should_auto_commit {
            // Commit the transaction - it will commit all tables via commit_all_tables()
            if let Some(mut tx) = standalone_tx {
                tx.commit()?;
            }
        }

        statement_rollback.finish(Ok(Box::new(ExecResult::with_rows_changed(
            rows_affected as i64,
            changed_rows.get(),
        ))))
    }
}
