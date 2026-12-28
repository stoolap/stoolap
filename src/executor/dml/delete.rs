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
use crate::common::{I64Set, KeyMap, SmartString};
use crate::core::{Error, Result, Row, Value};
use crate::executor::context::ExecutionContext;
use crate::executor::pushdown;
use crate::executor::query_cache::NestedPlan;
use crate::executor::result::ExecResult;
use crate::expr::subquery::has_subqueries;
use crate::parser::ast::{DeleteStatement, Expression, TruncateStatement};
use crate::parser::text::qualified;
use crate::storage::expression::Expression as StorageExpr;
use crate::storage::mvcc::engine::hold_commits_for_statement;
use crate::storage::traits::transaction::StatementTable;
use crate::storage::traits::{Engine, QueryResult, ScanAccess, VersionMark};

use super::{Executor, StatementRollback};

impl Executor {
    /// Execute a DELETE statement
    pub(crate) fn execute_delete(
        &self,
        stmt: &DeleteStatement,
        ctx: &ExecutionContext,
        plan: Option<&NestedPlan>,
    ) -> Result<Box<dyn QueryResult>> {
        let shown;
        let stmt = match self.write_admitted(&stmt.table_name.value_lower, &stmt.returning)? {
            Some(returning) => {
                shown = DeleteStatement {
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
        // Use alias if provided, otherwise use table name
        let effective_name = stmt
            .alias
            .as_ref()
            .map(|a| a.value_lower.as_str())
            .unwrap_or(table_name.as_str());

        // Check if there's an active explicit transaction
        let mut active_tx = self.active_transaction.lock();
        let statement_rollback = StatementRollback::new(&self.engine, active_tx.as_ref());

        // A statement of the prepared family runs through one runner, whose
        // subqueries read the tables as the statement found them
        let where_has_subqueries = stmt.where_clause.as_deref().is_some_and(has_subqueries);
        let returning_has_subqueries = stmt.returning.iter().any(has_subqueries);
        let family = || {
            let returning_values = super::prepared_select::returning_values(&stmt.returning);
            self.dml_family(stmt.where_clause.as_deref(), returning_values)
                .is_ok()
        };
        // A statement with subqueries is asked its family before its table
        // opens, for the snapshot they read; any other once it is open
        let family_now = (where_has_subqueries || returning_has_subqueries).then(family);
        // Without a view the prepared subqueries read a snapshot taken before the write
        let snapshot_ctx;
        let ctx = if family_now == Some(true)
            && active_tx.is_none()
            && ctx.statement_view().is_none()
            && ctx.statement_snapshot().is_none()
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
        let mut returning_rows: Vec<Row> = Vec::new();

        // Build WHERE expression - try to convert to storage expression
        // If that fails (complex expression like a + b > 100), fall back to in-memory filtering
        let schema = table.schema();

        let returning_sites =
            (!stmt.returning.is_empty()).then_some(super::prepared_select::ReturningSites {
                table: table_name,
                schema,
                values: &stmt.returning,
            });
        // A plan holding a prepared statement fit for this run answers it
        let held = match family_now {
            Some(_) => None,
            None => compiled.and_then(|slot| {
                self.held_prepared_dml(slot, schema, None, returning_sites.as_ref(), ctx)
            }),
        };
        let in_family = family_now.unwrap_or_else(|| held.is_some() || family());
        let where_prepared = in_family && stmt.where_clause.is_some();
        let held_dml;
        let dml_run = if in_family {
            let (prepared, tables) = self.open_prepared_dml(
                compiled,
                held,
                schema,
                &SmartString::from(effective_name),
                stmt.where_clause.as_deref().filter(|_| where_prepared),
                &[],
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

        let (where_expr, needs_memory_filter, memory_where_clause): (
            Option<Box<dyn StorageExpr>>,
            bool,
            Option<Expression>,
        ) = if let Some(ref where_clause) = stmt.where_clause {
            if where_prepared {
                // A scan that takes the whole WHERE deletes as it reads; else
                // the runner reads the rows a prepared WHERE passes
                match dml_run.as_ref().filter(|_| !has_returning) {
                    Some(run) => match run.whole_scan(&*table, ctx)? {
                        Some(expr) => (expr, false, None),
                        None => (None, true, None),
                    },
                    None => (None, true, None),
                }
            } else {
                // Try to push down predicate to storage layer
                let (storage_expr, needs_mem) =
                    pushdown::try_pushdown(where_clause, schema, Some(ctx));
                if needs_mem {
                    // Complex expression (like a + b > 100) - use in-memory filtering
                    (storage_expr, true, Some((**where_clause).clone()))
                } else {
                    (storage_expr, false, None)
                }
            }
        } else {
            (None, false, None)
        };

        // Check if this table is referenced by child tables (for FK enforcement)
        let referencing_fks = super::foreign_key::find_referencing_fks(&self.engine, table_name);

        // Schema of the handle the rows are read through (CompactArc ref-count
        // bump), held past the table's mutable borrows for RETURNING
        let schema_arc = table.schema_arc();
        let column_names_owned = schema_arc.column_names_owned();
        let column_count = schema.columns.len();
        // Use schema's cached pk_column_index for O(1) lookup
        let pk_col_idx = schema.pk_column_index();

        let has_referencing_fks = !referencing_fks.is_empty();

        // Delete rows
        let rows_affected = if needs_memory_filter || has_returning || has_referencing_fks {
            // Complex WHERE expression, RETURNING, or FK enforcement - need to scan rows first
            // Scan all rows, filter with evaluator, collect for RETURNING, delete matching ones by primary key

            // The WHERE the prepared family does not ask, compiled once over
            // the columns prefixed with the alias or table name, so it reads
            // alias.column; a failure to compile is the error of a row reaching it
            use crate::expr::vm::{ExecuteContext, ExprVM};
            let mut delete_vm = ExprVM::new();
            let params = ctx.params();
            let memory_where_program = memory_where_clause.as_ref().map(|expr| {
                let column_names_with_prefix: Vec<String> = column_names_owned
                    .iter()
                    .map(|c| qualified(effective_name, c))
                    .collect();
                super::aggregation::compile_over_slots(
                    expr,
                    &column_names_with_prefix,
                    crate::functions::global_registry(),
                    None,
                    false,
                    Some(params),
                )
            });
            let transaction_id = ctx.transaction_id();

            // The commits complete and the volumes held before a row is found:
            // a version they made or hold is the one found
            let mut found = crate::storage::traits::FoundVersions::new(
                self.engine.registry_ref().commit_cut(),
                table.sealed_volume_ids(),
            );
            // The ids of the rows to delete: an integer primary key is the row id
            let mut row_ids: Vec<i64> = Vec::new();
            // A RETURNING reads each row found, the row id past its columns when it reads that
            let returns_widened = has_returning && dml_run.as_ref().is_some_and(|r| r.widens());
            let mut found_rows: Vec<(i64, Row)> = Vec::new();
            // Each key's values, read as the rows are found from the column
            // it names: a key need not name the primary key
            let fk_columns: Vec<Option<usize>> = referencing_fks
                .iter()
                .map(|(_, fk)| {
                    let referenced = fk.referenced_column.to_lowercase();
                    schema_arc
                        .columns
                        .iter()
                        .position(|c| c.name_lower == referenced)
                })
                .collect();
            let mut fk_values: Vec<Vec<Value>> = vec![Vec::new(); fk_columns.len()];
            // Each row's place in `fk_values`, to find whether it changed
            let mut fk_places: KeyMap<i64, usize> = KeyMap::default();
            let mut collect = |row_id: i64, row: &Row| {
                if has_referencing_fks {
                    fk_places.insert(row_id, fk_places.len());
                }
                for (values, column) in fk_values.iter_mut().zip(&fk_columns) {
                    if let Some(value) = column.and_then(|c| row.get(c)) {
                        values.push(value.clone());
                    }
                }
                if has_returning {
                    let row = match returns_widened {
                        true => super::prepared_select::widened(row.clone(), row_id),
                        false => row.clone(),
                    };
                    found_rows.push((row_id, row));
                }
                row_ids.push(row_id);
            };
            // A prepared WHERE's rows are read as a prepared SELECT reads them
            if let Some(run) = dml_run.as_ref().filter(|_| where_prepared) {
                run.passing_rows(&*table, ctx, &mut |row_id, row| {
                    #[cfg(feature = "test-failpoints")]
                    crate::executor::failpoints::prepared_dml_site_ran(
                        crate::executor::failpoints::PreparedDmlSite::DeleteWhere,
                    );
                    collect(row_id, &row);
                })?;
            }

            // Scan all rows and collect IDs of rows to delete
            let column_indices: Vec<usize> = (0..column_count).collect();
            let mut scanner = if where_prepared {
                None
            } else {
                let plan = where_expr.as_deref().and_then(|e| table.index_plan(e));
                let access = plan.as_ref().map_or(ScanAccess::Seq, ScanAccess::Index);
                Some(table.scan_access(
                    access,
                    &column_indices,
                    None,
                    where_expr.as_deref(),
                    ctx.deadline_of_call(),
                )?)
            };

            while let Some(scanner) = scanner.as_mut() {
                if !scanner.next() {
                    break;
                }
                ctx.charge(DeadlineSite::Delete, 1)?;
                let row = scanner.row();

                // Check memory filter if needed
                let matches = match &memory_where_program {
                    Some(program) => {
                        let program = program.as_ref().map_err(Clone::clone)?;
                        let exec_ctx =
                            ExecuteContext::new(row).with_run(params, transaction_id, None);
                        delete_vm.execute_bool_checked(program, &exec_ctx)?
                    }
                    None => true, // Storage layer already filtered
                };

                if matches {
                    collect(scanner.current_row_id(), row);
                }
            }
            if let Some(error) = scanner.as_ref().and_then(|scanner| scanner.err()) {
                return Err(error.clone());
            }
            // Drop scanner to release borrow
            drop(scanner);

            // The values a key names that a change of the row can move, kept to
            // find whether it moved: a primary key value never does
            let watched: Vec<(usize, usize)> = fk_columns
                .iter()
                .enumerate()
                .filter_map(|(key, column)| {
                    column.filter(|&c| Some(c) != pk_col_idx).map(|c| (key, c))
                })
                .collect();
            let scanned_values: Vec<Vec<Value>> = watched
                .iter()
                .map(|&(key, _)| fk_values[key].clone())
                .collect();

            // The keys' actions are worked out from the rows as found, and
            // a refusal comes before any row goes
            let delete_plan = if has_referencing_fks {
                Some(super::foreign_key::plan_delete_actions(
                    &self.engine,
                    table.txn_id(),
                    table_name,
                    &row_ids,
                    referencing_fks.clone(),
                    fk_values,
                    ctx.deadline_of_call(),
                )?)
            } else {
                None
            };

            // A row changed since it was found is asked its WHERE as it is now,
            // the row id past its columns when the statement's programs read it
            let no_row = Row::new();
            let run_ctx = dml_run
                .as_ref()
                .filter(|_| where_prepared)
                .map(|run| run.context(&no_row));
            let judge_widens = dml_run.as_ref().is_some_and(|r| r.widens());
            let whole_storage = where_expr.as_deref().filter(|_| !needs_memory_filter);
            let mut returned: KeyMap<i64, Row> = KeyMap::default();
            // `writer`: the transaction whose version the row now reads, when known
            let mut judge = |row_id: i64, row: &Row, writer: Option<i64>| -> Result<bool> {
                let widened;
                let row = match judge_widens {
                    true => {
                        widened = super::prepared_select::widened(row.clone(), row_id);
                        &widened
                    }
                    false => row,
                };
                let passes = match (&dml_run, &run_ctx, &memory_where_program) {
                    (Some(run), Some(base), _) => {
                        let exec_ctx = ExecuteContext { row, ..*base };
                        run.matches(&mut delete_vm, &exec_ctx)?
                    }
                    (_, _, Some(program)) => {
                        let program = program.as_ref().map_err(Clone::clone)?;
                        let exec_ctx =
                            ExecuteContext::new(row).with_run(params, transaction_id, None);
                        delete_vm.execute_bool_checked(program, &exec_ctx)?
                    }
                    _ => match whole_storage {
                        Some(expr) => {
                            crate::storage::expression::passes(expr, expr.can_fail(), row)?
                        }
                        None => true,
                    },
                };
                // The keys' actions were planned from the row as found
                if has_referencing_fks {
                    let place = fk_places.get(&row_id).copied();
                    let moved = watched
                        .iter()
                        .zip(&scanned_values)
                        .any(|(&(_, c), values)| place.and_then(|p| values.get(p)) != row.get(c));
                    if !passes || moved {
                        return Err(Error::write_conflict(
                            table_name.as_str(),
                            Some(row_id),
                            writer,
                            format!("row {row_id} of table '{table_name}' changed while the delete read it"),
                        ));
                    }
                }
                if passes && has_returning {
                    returned.insert(row_id, row.clone());
                }
                Ok(passes)
            };

            let mut delete_count = 0;
            if !row_ids.is_empty() {
                // The rows go in one call, read once from the volumes they sit in
                #[cfg(any(test, feature = "test-failpoints"))]
                crate::executor::failpoints::delete_rows_scanned();
                // A row changed since it was found holds the whole delete back,
                // so the WHERE never reads a row this statement deleted: it is
                // judged outside the storage call, its version marked, and
                // every row is named again
                let mut changed = Vec::new();
                // Rounds the changed rows may take before the delete gives up
                const CHANGED_ROUNDS: usize = 3;
                let mut rounds = 0;
                loop {
                    let deadline = ctx.deadline_of_call();
                    delete_count =
                        table.delete_found(&mut row_ids, &found, &mut changed, deadline)?;
                    if changed.is_empty() {
                        break;
                    }
                    rounds += 1;
                    if rounds > CHANGED_ROUNDS {
                        return Err(Error::write_conflict(
                            table_name.as_str(),
                            None,
                            None,
                            format!("the rows of table '{table_name}' kept changing while the delete read them"),
                        ));
                    }
                    let mut refused: Option<I64Set> = None;
                    for (row_id, row, mark) in changed.drain(..) {
                        let writer = match mark {
                            VersionMark::Hot(txn_id) => Some(txn_id),
                            VersionMark::Sealed(_) => None,
                        };
                        match judge(row_id, &row, writer)? {
                            true => {
                                found.judged.insert(row_id, mark);
                            }
                            false => {
                                refused.get_or_insert_with(I64Set::new).insert(row_id);
                            }
                        }
                    }
                    if let Some(refused) = refused {
                        row_ids.retain(|id| !refused.contains(*id));
                    }
                    if row_ids.is_empty() {
                        break;
                    }
                }
                // In the order the rows were found, as deleted; a row gone or
                // no longer passing since then was not deleted and is not returned
                let mut deleted = row_ids.iter().peekable();
                for (row_id, row) in found_rows {
                    if deleted.next_if_eq(&&row_id).is_some() {
                        returning_rows.push(returned.remove(&row_id).unwrap_or(row));
                    }
                }
            }
            if let Some(plan) = delete_plan {
                plan.write(&self.engine, table.txn_id())?;
            }
            delete_count
        } else {
            // A WHERE the storage layer takes whole: it reads the rows the
            // WHERE names. The access the plan decided, else the rule's answer now
            let decided = dml_run
                .as_ref()
                .filter(|_| where_prepared)
                .and_then(|run| run.access(&*table));
            let plan;
            let access = match decided {
                Some(access) => access,
                None => {
                    plan = where_expr.as_deref().and_then(|e| table.index_plan(e));
                    plan.as_ref().map_or(ScanAccess::Seq, ScanAccess::Index)
                }
            };
            #[cfg(feature = "test-failpoints")]
            crate::executor::failpoints::scan_access_taken(&access);
            table.delete(access, where_expr.as_deref(), ctx.deadline_of_call())?
        };

        // Invalidate semantic cache for this table BEFORE commit
        // CRITICAL: Must invalidate before commit to prevent stale data window
        if rows_affected > 0 {
            self.semantic_cache.invalidate_table(table_name);
        }

        if has_returning {
            return statement_rollback.finish(self.finish_returning(
                &stmt.returning,
                returning_rows,
                column_names_owned,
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

        statement_rollback.finish(Ok(Box::new(ExecResult::with_rows_affected(
            rows_affected as i64,
        ))))
    }

    /// Execute a TRUNCATE statement
    /// TRUNCATE is equivalent to DELETE without WHERE clause, but more efficient.
    ///
    /// **Non-rollbackable**: Like MySQL and Oracle, TRUNCATE physically destroys
    /// versions, arena, and indexes immediately, so it is refused inside an
    /// explicit transaction, whose ROLLBACK could not undo it.
    /// Use `DELETE FROM table` if transactional rollback is needed.
    ///
    /// Fails with `TableHasActiveTransactions` if another transaction holds
    /// uncommitted UPDATE/DELETE claims on the table
    pub(crate) fn execute_truncate(
        &self,
        stmt: &TruncateStatement,
        _ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        if self.active_transaction.is_open() {
            return Err(Error::InvalidArgument(
                "TRUNCATE cannot be used inside an explicit transaction".to_string(),
            ));
        }

        // OPTIMIZATION: Use pre-computed lowercase name to avoid allocation per query
        let table_name = &stmt.table_name.value_lower;

        // The id counter's reset and its log record land on one side of a
        // checkpoint's catalog copies, which carry the counter
        let _ddl = self.engine.ddl_statement_guard()?;

        let mut tx = self.begin_transaction()?;
        let mut table = tx.get_statement_table(table_name)?;

        // A commit lands before the rows go or after the record, never
        // between them, where its rows would live on and the log lose them
        let store = self.engine.get_version_store(table_name)?;
        let commits = hold_commits_for_statement(&store, table_name, "TRUNCATE TABLE")?;

        // FK enforcement: block truncate if child tables reference this table,
        // by the newest commits: the one waited for may have written the rows.
        // Every key is held before the read, as a DELETE holds its rows' keys:
        // a child check then fails, or its transaction refuses the truncate,
        // or has committed and the read finds its row. Held after the wait,
        // since the commit waited for may hold keys too
        if !super::foreign_key::find_referencing_fks(&self.engine, table_name).is_empty() {
            self.engine
                .hold_every_key(table.txn_id(), table_name, &store)?;
        }
        super::foreign_key::check_no_referencing_rows(
            &self.engine,
            table_name,
            Some(table.txn_id()),
        )?;
        #[cfg(feature = "test-failpoints")]
        crate::executor::failpoints::truncate_checked();

        // Truncate all rows (fast path: drops storage directly)
        // WAL is recorded AFTER success to prevent phantom records on failure.
        // If a crash occurs between truncate and WAL write, recovery restores
        // the pre-truncate state from the snapshot — the user simply retries.
        // A view taken before the rows go, or while they go, is overtaken
        let _destruction = self.engine.registry_ref().begin_destruction();
        let rows_affected = table.truncate()?;

        // Record TRUNCATE to WAL for persistence (only after successful truncate)
        self.engine.record_truncate_table(table_name)?;
        drop(commits);

        // Invalidate semantic cache for this table BEFORE commit
        // CRITICAL: Must invalidate before commit to prevent stale data window
        // (TRUNCATE always invalidates, regardless of rows_affected, for safety)
        self.semantic_cache.invalidate_table(table_name);

        // Commit the transaction - it will commit all tables via commit_all_tables()
        tx.commit()?;

        Ok(Box::new(ExecResult::with_rows_affected(
            rows_affected as i64,
        )))
    }
}
