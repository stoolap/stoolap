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
use crate::core::integer::integer_neg;
use crate::core::{DataType, Error, Result, Row, Schema, Value};
use crate::executor::context::ExecutionContext;
use crate::executor::query_cache::{
    CompiledConflictInsert, CompiledExecution, CompiledInsert, NestedPlan, PlanValidity,
};
use crate::executor::result::ExecResult;
use crate::expr::program::SharedProgram;
use crate::expr::stored_default::{unconvertible_default, validate_coercion};
use crate::expr::subquery::has_subqueries;
use crate::expr::vm::{ExecuteContext, ExprVM};
use crate::parser::ast::{Expression, InsertStatement};
use crate::storage::mvcc::version_store::LayoutToken;
use crate::storage::traits::result::ExecutorResult;
use crate::storage::traits::transaction::StatementTable;
use crate::storage::traits::{Engine, QueryResult, Table};
use parking_lot::RwLock;
use smallvec::SmallVec;
use std::sync::Arc;

use super::checks::{compile_check_programs, run_check_on_values, CompiledCheck};
use super::conflict::{conflict_matches_target, upsert_runs_again, CompiledUpsert, ConflictRun};
use super::returning::returning_programs;
use super::{answer_parameter, written_column, Executor, StatementRollback};

/// Try to extract a literal value directly from an expression without VM compilation.
/// Returns Some(value) for simple literals, None for complex expressions that need VM.
#[inline]
fn try_extract_literal(expr: &Expression) -> Option<Value> {
    match expr {
        Expression::IntegerLiteral(lit) => Some(Value::Integer(lit.value)),
        Expression::FloatLiteral(lit) => Some(Value::Float(lit.value)),
        Expression::StringLiteral(lit) => Some(crate::expr::constant::string_literal_value(lit)),
        Expression::BooleanLiteral(lit) => Some(Value::Boolean(lit.value)),
        Expression::NullLiteral(_) => Some(Value::null_unknown()),
        // Negative numbers: -5, -3.14
        // An overflow is left to the VM, which reports it
        Expression::Prefix(prefix) if prefix.operator == "-" => match prefix.right.as_ref() {
            Expression::IntegerLiteral(lit) => integer_neg(lit.value).ok().map(Value::Integer),
            Expression::FloatLiteral(lit) => Some(Value::Float(-lit.value)),
            _ => None,
        },
        _ => None, // Complex expression - needs VM
    }
}

/// Literal extraction plus direct parameter resolution: a bound $n is
/// already a Value in the context, and routing it through the program
/// cache costs an AST hash plus a global mutex per parameter per row.
#[inline]
fn try_extract_simple_value(expr: &Expression, ctx: &ExecutionContext) -> Option<Value> {
    if let Some(v) = try_extract_literal(expr) {
        return Some(v);
    }
    if let Expression::Parameter(param) = expr
        && param.index > 0
    {
        return ctx.params().get(param.index - 1).cloned();
    }
    None
}

/// Evaluate one default slot for a row: run the per-row program when the
/// default is non-literal, else clone the constant template value. A value
/// the column's type cannot read is an error, never a NULL
pub(crate) fn eval_default_slot(
    vm: &mut ExprVM,
    exec_ctx: &ExecuteContext,
    program: &DefaultSlot,
    template_val: &Value,
) -> Result<Value> {
    Ok(match program {
        Some((Ok(program), target, column)) => {
            super::utils::default_read(vm.execute(program, exec_ctx)?, *target, column)?
        }
        Some((Err(e), ..)) => return Err(e.clone()),
        None => template_val.clone(),
    })
}

/// A non-literal default's program, or the error it failed to compile
/// with, raised only when a row takes the default; with the column's type
/// and name
pub(crate) type DefaultSlot = Option<(Result<SharedProgram>, DataType, String)>;

use crate::parser::parse_stored_expression;

/// Per-statement default machinery: constant defaults land in the value
/// template; non-literal defaults compile ONCE and execute PER ROW, so
/// DEFAULT (RANDOM()) differs per row. A default that fails to parse or
/// compile is the error of a row that takes it, as in evaluate_default_expr.
pub(crate) fn build_default_slots(schema: &crate::core::Schema) -> (Vec<Value>, Vec<DefaultSlot>) {
    let registry = crate::functions::global_registry();
    let n = schema.columns.len();
    let mut values = Vec::with_capacity(n);
    let mut programs: Vec<DefaultSlot> = vec![None; n];
    for (i, c) in schema.columns.iter().enumerate() {
        let Some(expr_str) = c.default_expr.as_ref() else {
            values.push(Value::null(c.data_type));
            continue;
        };
        let target = c.data_type;
        values.push(Value::null_unknown());
        let expr = match parse_stored_expression(expr_str, "default", &c.name) {
            Ok(expr) => expr,
            Err(e) => {
                programs[i] = Some((Err(e), target, c.name.clone()));
                continue;
            }
        };
        // A literal outside the column's range runs as a program, whose error
        // a row that takes it raises. One the column's type cannot read is
        // that row's error too, never a NULL
        if let Some(literal) = try_extract_literal(&expr) {
            match literal.try_coerce_to_type(target) {
                Ok(read) if !literal.is_null() && read.is_null() => {
                    let error = unconvertible_default(&literal, target, &c.name);
                    programs[i] = Some((Err(error), target, c.name.clone()));
                    continue;
                }
                Ok(read) => {
                    values[i] = read;
                    continue;
                }
                Err(_) => {}
            }
        }
        let program =
            super::aggregation::compile_over_slots(&expr, &[], registry, None, false, None);
        programs[i] = Some((program, target, c.name.clone()));
    }
    (values, programs)
}

/// The defaults and VALUES programs of one INSERT, compiled once per plan
#[derive(Debug)]
pub(crate) struct InsertPrograms {
    pub(crate) default_values: Vec<Value>,
    pub(crate) default_programs: Vec<DefaultSlot>,
    /// The VALUES positions (row, value) a program computes, in order, each
    /// with its program's index; equal expressions share one program
    values: Vec<((usize, usize), usize)>,
    programs: Vec<Result<SharedProgram>>,
    /// The RETURNING's programs, when it holds no subquery
    returning: Option<Vec<Result<SharedProgram>>>,
}

impl InsertPrograms {
    /// A literal, a parameter and DEFAULT resolve without a program, and a
    /// subquery's answer is read before the rows
    pub(crate) fn of(schema: &Schema, stmt: &InsertStatement) -> Self {
        let (default_values, default_programs) = build_default_slots(schema);
        let mut values = Vec::new();
        let mut programs = Vec::new();
        let mut seen = KeyMap::default();
        for (row, value_row) in stmt.values.iter().enumerate() {
            for (at, expr) in value_row.iter().enumerate() {
                if matches!(expr, Expression::Default(_) | Expression::Parameter(_))
                    || try_extract_literal(expr).is_some()
                    || has_subqueries(expr)
                {
                    continue;
                }
                let index = *seen
                    .entry(super::expr_key::ExprKey::of(expr))
                    .or_insert_with(|| {
                        programs.push(compile_value(expr));
                        programs.len() - 1
                    });
                values.push(((row, at), index));
            }
        }
        let returning = (!stmt.returning.is_empty() && !stmt.returning.iter().any(has_subqueries))
            .then(|| {
                let widened = returns_slot(&stmt.returning, schema);
                let columns = super::prepared_select::read_names(schema, widened);
                let rowid = schema.rowid_column();
                let at = rowid.or(widened.then_some(schema.columns.len()));
                returning_programs(
                    &stmt.returning,
                    &columns,
                    at.map(|at| (at, schema.table_name.as_str())),
                )
            });
        Self {
            default_values,
            default_programs,
            values,
            programs,
            returning,
        }
    }

    pub(crate) fn returning(&self) -> Option<&[Result<SharedProgram>]> {
        self.returning.as_deref()
    }

    /// The value at `at` of a VALUES row that neither a literal, a parameter
    /// nor an answer gives
    fn value(
        &self,
        vm: &mut ExprVM,
        exec: &ExecuteContext,
        at: (usize, usize),
        expr: &Expression,
    ) -> Result<Value> {
        match self.values.binary_search_by_key(&at, |(at, _)| *at) {
            Ok(found) => match &self.programs[self.values[found].1] {
                Ok(program) => vm.execute(program, exec),
                Err(e) => Err(e.clone()),
            },
            Err(_) => vm.execute(&*compile_value(expr)?, exec),
        }
    }
}

/// A VALUES expression's program: it reads no column
fn compile_value(expr: &Expression) -> Result<SharedProgram> {
    super::aggregation::compile_over_slots(
        expr,
        &[],
        crate::functions::global_registry(),
        None,
        false,
        None,
    )
}

/// The answers of an INSERT's VALUES subqueries, each at its row and position
type ValueAnswers = SmallVec<[((usize, usize), Value); 4]>;

/// The CHECK programs of a table without CHECK constraints, shared
static NO_CHECKS: std::sync::LazyLock<Arc<Vec<CompiledCheck>>> =
    std::sync::LazyLock::new(|| Arc::new(Vec::new()));

/// One INSERT's CHECK programs and ON DUPLICATE KEY UPDATE clause: taken from
/// the plan cache when compiled against this table layout, else compiled
/// before the first write and cached
pub(super) struct InsertPlan<'a> {
    checks: Arc<Vec<CompiledCheck>>,
    programs: Arc<InsertPrograms>,
    upsert: Option<Arc<CompiledUpsert>>,
    cache: Option<&'a RwLock<CompiledExecution>>,
    table_name: &'a str,
    /// When what this compiled holds; None for what the cache held already
    validity: Option<PlanValidity>,
    token: LayoutToken,
}

impl<'a> InsertPlan<'a> {
    /// `epoch` read before the table was opened
    fn new(
        cache: Option<&'a RwLock<CompiledExecution>>,
        table_name: &'a str,
        (executor, epoch): (&Executor, u64),
        token: LayoutToken,
        schema: &Schema,
        stmt: &InsertStatement,
        prepared: Option<Arc<CompiledUpsert>>,
    ) -> Result<Self> {
        let cached = cache.and_then(|cache| match &*cache.read() {
            CompiledExecution::ConflictInsert(plan)
                if plan.validity.holds(&*executor.engine, epoch)
                    && plan.token == token
                    && *plan.table_name == *table_name =>
            {
                Some((
                    Arc::clone(&plan.checks),
                    Arc::clone(&plan.programs),
                    plan.upsert.clone(),
                ))
            }
            _ => None,
        });
        let hit = cached.is_some();
        let (checks, programs, upsert) = match cached {
            Some(parts) => parts,
            None => {
                let checks = compile_check_programs(schema)?;
                let checks = if checks.is_empty() {
                    Arc::clone(&NO_CHECKS)
                } else {
                    Arc::new(checks)
                };
                // Compiled before the first write, so an invalid clause
                // fails the statement even when no row conflicts
                let upsert = match prepared {
                    Some(prepared) => Some(prepared),
                    None if stmt.on_duplicate => {
                        Some(Arc::new(Executor::compile_upsert(schema, stmt)?))
                    }
                    None => None,
                };
                (checks, Arc::new(InsertPrograms::of(schema, stmt)), upsert)
            }
        };
        let plan = Self {
            checks,
            programs,
            upsert,
            cache,
            table_name,
            validity: (!hit && cache.is_some()).then(|| executor.insert_validity(stmt, epoch)),
            token,
        };
        if !hit {
            plan.store();
        }
        Ok(plan)
    }

    pub(super) fn upsert(
        &mut self,
        schema: &Schema,
        stmt: &InsertStatement,
    ) -> Result<Arc<CompiledUpsert>> {
        if let Some(upsert) = &self.upsert {
            return Ok(Arc::clone(upsert));
        }
        let upsert = Arc::new(Executor::compile_upsert(schema, stmt)?);
        self.upsert = Some(Arc::clone(&upsert));
        self.store();
        Ok(upsert)
    }

    fn store(&self) {
        let Some(validity) = &self.validity else {
            return;
        };
        if let Some(mut slot) = self.cache.map(|cache| cache.write()) {
            *slot = CompiledExecution::ConflictInsert(CompiledConflictInsert {
                checks: Arc::clone(&self.checks),
                programs: Arc::clone(&self.programs),
                upsert: self.upsert.clone(),
                table_name: SmartString::new(self.table_name),
                validity: validity.clone(),
                token: self.token,
            });
        }
    }
}

/// Whether an INSERT's RETURNING reads the row ids of a table without a
/// primary key, which its rows returned then carry past their columns
fn returns_slot(returning: &[Expression], schema: &Schema) -> bool {
    schema.rowid_column().is_none() && returning.iter().any(super::utils::expr_names_rowid)
}

/// `row` inserted into `table` as a RETURNING reads it: with its row id
/// past its columns when `widened`
fn inserted(table: &mut dyn Table, row: Row, widened: bool) -> Result<Row> {
    inserted_with_id(table, row, widened).map(|(_, row)| row)
}

/// The row id an insert gave `row`, with the row as [`inserted`] gives it
fn inserted_with_id(table: &mut dyn Table, row: Row, widened: bool) -> Result<(i64, Row)> {
    match widened {
        true => table
            .insert_with_id(row)
            .map(|(id, row)| (id, super::prepared_select::widened(row, id))),
        false => table.insert_with_id(row),
    }
}

impl Executor {
    /// Whether the INSERT's VALUES, ON CONFLICT DO UPDATE or RETURNING hold
    /// a subquery of the prepared family
    #[inline(never)]
    fn insert_reads_prepared(
        &self,
        stmt: &InsertStatement,
        ctx: &ExecutionContext,
        plan_cache: Option<&RwLock<CompiledExecution>>,
    ) -> bool {
        let values = || {
            stmt.values
                .iter()
                .flatten()
                .filter(|e| !matches!(e, Expression::Default(_)))
        };
        let conflict = || {
            stmt.update_expressions
                .iter()
                .chain(stmt.update_where.as_deref())
        };
        let returning = || {
            stmt.returning
                .iter()
                .any(has_subqueries)
                .then(|| super::prepared_select::returning_values(&stmt.returning))
                .into_iter()
                .flatten()
        };
        (values().any(has_subqueries)
            || conflict().any(has_subqueries)
            || returning().next().is_some())
            && (self.holds_prepared_dml(plan_cache, ctx)
                || self
                    .dml_family(None, values().chain(conflict()).chain(returning()))
                    .is_ok())
    }

    /// The answer of each VALUES subquery with its row and position, all
    /// read before the statement writes a row
    fn insert_value_answers(run: &super::prepared_select::DmlRunner) -> Result<ValueAnswers> {
        let mut answers = ValueAnswers::new();
        if !run.values().iter().flatten().any(Option::is_some) {
            return Ok(answers);
        }
        let mut vm = ExprVM::new();
        let no_row = Row::new();
        let exec = run.context(&no_row);
        for (row, programs) in run.values().iter().enumerate() {
            for (at, program) in programs.iter().enumerate() {
                if let Some(program) = program {
                    #[cfg(feature = "test-failpoints")]
                    crate::executor::failpoints::prepared_dml_site_ran(
                        crate::executor::failpoints::PreparedDmlSite::InsertValues,
                    );
                    answers.push(((row, at), vm.execute(program, &exec)?));
                }
            }
        }
        Ok(answers)
    }

    /// Execute an INSERT statement
    pub(crate) fn execute_insert(
        &self,
        stmt: &InsertStatement,
        ctx: &ExecutionContext,
        plan: Option<&NestedPlan>,
    ) -> Result<Box<dyn QueryResult>> {
        let shown;
        let stmt = match self.returning_shown(&stmt.table_name.value_lower, &stmt.returning)? {
            Some(returning) => {
                shown = InsertStatement {
                    returning,
                    ..stmt.clone()
                };
                &shown
            }
            None => stmt,
        };
        // A commit-time rerun starts from the context the statement was given
        let retry_of = (stmt, ctx, plan);
        let plan_cache = plan.map(NestedPlan::slot);
        // OPTIMIZATION: Use pre-computed lowercase name to avoid allocation per query
        let table_name = &stmt.table_name.value_lower;
        let reads_through_view = super::insert_reads_through_a_view(stmt);
        let reads_prepared =
            reads_through_view && self.insert_reads_prepared(stmt, ctx, plan_cache);

        // Check if there's an active explicit transaction
        let mut active_tx = self.active_transaction.lock();

        // INSERT is dispatched before the dispatcher puts the transaction
        // id in the context, so the expressions are given it here
        let active_txn_id = (*active_tx).as_ref().map(|t| t.transaction.id());
        let ctx_with_txn;
        let ctx = match active_txn_id {
            Some(txn_id) => {
                ctx_with_txn = ctx.with_transaction_id(txn_id as u64);
                &ctx_with_txn
            }
            None => ctx,
        };
        // Its query and subqueries read through one view; the target keeps the newest
        let ctx_with_view;
        let ctx = match self.statement_view(reads_through_view, ctx, active_txn_id) {
            Some(view) => {
                ctx_with_view = ctx.with_statement_view(view);
                &ctx_with_view
            }
            None => ctx,
        };
        // Without a view the prepared subqueries read a snapshot taken before the write
        let snapshot_ctx;
        let ctx = if reads_prepared
            && active_txn_id.is_none()
            && ctx.statement_view().is_none()
            && ctx.statement_snapshot().is_none()
        {
            let snapshot = self.new_statement_snapshot(self.isolation_level(), None)?;
            snapshot_ctx = ctx.with_statement_snapshot(snapshot);
            &snapshot_ctx
        } else {
            ctx
        };

        let statement_rollback = StatementRollback::new(&self.engine, active_tx.as_ref());

        // Read before the table: a change since leaves a plan made now behind
        let plan_epoch = self.engine.schema_epoch();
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
        // An upsert judges each row's keys against the rows before it, its
        // own earlier rows included; ON CONFLICT DO UPDATE refuses a row it
        // inserted or updated
        let mut affected =
            (stmt.on_duplicate && !stmt.conflict_target.is_empty()).then(I64Set::default);
        if stmt.on_duplicate || stmt.do_nothing {
            self.engine.track_keys(table.txn_id());
        }
        // A violation names its index; the index is the one the name finds
        // only while the table's indexes stay as the statement found them
        let indexes_at = (stmt.on_duplicate || stmt.do_nothing).then(|| table.unique_generation());
        let indexes_held = |table: &dyn Table| Some(table.unique_generation()) == indexes_at;

        // Prepared subqueries are read before the first write, through this
        // statement's transaction
        let prepared;
        let mut runner = None;
        let conflict_run;
        let written_ctx;
        let written;
        let (stmt, ctx, plan_cache, conflict, returned) = if reads_prepared {
            let target = table.schema_arc();
            let conflict_reads = stmt.on_duplicate
                && stmt
                    .update_expressions
                    .iter()
                    .chain(stmt.update_where.as_deref())
                    .any(has_subqueries);
            let sites = conflict_reads.then(|| super::prepared_select::ConflictSites {
                table: table_name,
                schema: &target,
                stmt,
            });
            let returning = stmt.returning.iter().any(has_subqueries).then(|| {
                super::prepared_select::ReturningSites {
                    table: table_name,
                    schema: &target,
                    values: &stmt.returning,
                }
            });
            // A VALUES row has no target row: its scope is a table without columns
            let (plan, tables) = self.open_prepared_dml(
                plan_cache,
                None,
                &super::prepared_select::NO_COLUMNS,
                table_name,
                None,
                &[],
                &stmt.values,
                sites.as_ref(),
                returning.as_ref(),
                standalone_tx
                    .as_deref()
                    .filter(|_| ctx.statement_snapshot().is_none()),
                ctx,
            )?;
            prepared = plan;
            let run = &*runner.insert(super::prepared_select::DmlRunner::new(
                self, &prepared, ctx, tables, 0,
            )?);
            // The statement is copied only for the VALUES answers it takes
            let mut answered_ctx = std::borrow::Cow::Borrowed(ctx);
            let mut answered = std::borrow::Cow::Borrowed(stmt);
            let answers = Self::insert_value_answers(run)?;
            if !answers.is_empty() {
                let (answered_ctx, answered) = (answered_ctx.to_mut(), answered.to_mut());
                for ((row, at), answer) in answers {
                    answered_ctx.add_param(answer);
                    answered.values[row][at] = answer_parameter(answered_ctx.params().len());
                }
            }
            written_ctx = answered_ctx;
            written = answered;
            let returned = run.returning().map(|_| run);
            match run.conflict_upsert() {
                Some(upsert) => {
                    conflict_run = ConflictRun {
                        runner: run,
                        upsert: Arc::clone(upsert),
                        joined: std::cell::RefCell::new(Row::with_capacity(
                            2 * target.columns.len(),
                        )),
                    };
                    (
                        &*written,
                        &*written_ctx,
                        None,
                        Some(&conflict_run),
                        returned,
                    )
                }
                None if returned.is_none() => {
                    // Every value is read: the blocks' tables close before a row is written
                    drop(runner.take());
                    (&*written, &*written_ctx, None, None, None)
                }
                None => (&*written, &*written_ctx, None, None, returned),
            }
        } else {
            (stmt, ctx, plan_cache, None, None)
        };

        // Acquire per-table upsert mutex for ON CONFLICT DO UPDATE only.
        // Serializes check+insert+commit to prevent TOCTOU races where two
        // concurrent upserts both detect the same conflict and try to UPDATE
        // the same row (second would hit an unhandled WriteConflict).
        // DO NOTHING needs no lock: it never writes to the conflicting row,
        // and commit-time unique violations are handled by returning 0 rows.
        // Plain INSERTs proceed lock-free (UniqueConstraint error is correct).
        let _upsert_guard = if stmt.on_duplicate {
            table.acquire_upsert_lock()
        } else {
            None
        };

        // Pre-compute schema information to avoid repeated borrows during insert
        let schema_column_count: usize;
        let column_indices: Vec<usize>;
        // Pre-compute column types for type coercion
        let column_types: Vec<crate::core::DataType>;
        // Pre-compute vector dimensions for vector columns (0 for non-vector)
        let column_vector_dims: Vec<u16>;
        // Pre-compute column names for error messages
        let column_names: Vec<String>;
        let programs: Arc<InsertPrograms>;
        let mut insert_plan: InsertPlan<'_>;
        let check_programs: Arc<Vec<CompiledCheck>>;
        let mut check_vm = ExprVM::new();
        {
            let schema = table.schema();
            schema_column_count = schema.columns.len();

            // Only a conflict-handling INSERT keeps its plan here
            insert_plan = InsertPlan::new(
                plan_cache.filter(|_| stmt.on_duplicate || stmt.do_nothing),
                table_name,
                (self, plan_epoch),
                table.layout_token(),
                schema,
                stmt,
                conflict.map(|conflict| Arc::clone(&conflict.upsert)),
            )?;
            check_programs = Arc::clone(&insert_plan.checks);
            programs = Arc::clone(&insert_plan.programs);

            // OPTIMIZATION: When no columns specified, insert into all visible columns in order
            // Skip all column name lookups - just use sequential indices
            if stmt.columns.is_empty() {
                let visible = || schema.visible_columns();
                column_indices = visible().map(|(at, _)| at).collect();
                column_types = visible().map(|(_, c)| c.data_type).collect();
                column_vector_dims = visible().map(|(_, c)| c.vector_dimensions).collect();
                column_names = visible().map(|(_, c)| c.name.clone()).collect();
            } else {
                // Validate columns exist and pre-compute their indices
                // OPTIMIZATION: Use cached column_index_map for O(1) lookups instead of O(n) linear scan
                column_indices = stmt
                    .columns
                    .iter()
                    .map(|id| {
                        // Use pre-computed lowercase value from AST
                        written_column(schema, id.value_lower.as_str())?
                            .ok_or_else(|| Error::ColumnNotFound(id.value.to_string()))
                    })
                    .collect::<Result<Vec<_>>>()?;
                // Get column types for the specified columns
                column_types = column_indices
                    .iter()
                    .map(|&idx| schema.columns[idx].data_type)
                    .collect();
                column_vector_dims = column_indices
                    .iter()
                    .map(|&idx| schema.columns[idx].vector_dimensions)
                    .collect();
                // Get column names for error messages
                column_names = column_indices
                    .iter()
                    .map(|&idx| schema.columns[idx].name.clone())
                    .collect();
            }
        }
        let (default_values, default_programs) =
            (&programs.default_values, &programs.default_programs);
        // Columns the INSERT names; only the rest run their defaults. Inline,
        // so a statement allocates nothing for it
        let mut provided: smallvec::SmallVec<[bool; 32]> =
            smallvec::smallvec![false; schema_column_count];
        for &idx in &column_indices {
            provided[idx] = true;
        }

        // Pre-compute FK info for parent validation (CompactArc ref-count bump, not deep clone)
        let fk_schema = if !table.schema().foreign_keys.is_empty() {
            Some(table.schema_arc())
        } else {
            None
        };
        // Keys into this table whose parent is a later row of the statement
        let mut pending_parents = super::foreign_key::PendingParents::new(table_name);
        // The ON UPDATE keys the upsert's conflicts reach, found once
        let mut update_plans = super::foreign_key::UpdatePlans::default();

        // Create VM for constant expression evaluation (reused for all INSERT values)
        let mut vm = ExprVM::new();
        let mut check_row = None;
        let params = ctx.params();
        let empty_row = Row::new();

        // OPTIMIZATION: Pre-build ExecuteContext once (reused for all expressions)
        let base_exec_ctx =
            ExecuteContext::new(&empty_row).with_run(params, ctx.transaction_id(), None);

        let mut rows_affected = 0i64;

        // RETURNING clause support - collect inserted rows if RETURNING is specified
        let has_returning = !stmt.returning.is_empty();
        let widened = has_returning && returns_slot(&stmt.returning, table.schema());
        let mut returning_rows: Vec<Row> = Vec::new();
        // OPTIMIZATION: Only get column names Arc when RETURNING is used (avoids 7ms clone)
        let schema_column_names_arc = if has_returning {
            Some(table.schema().column_names_arc())
        } else {
            None
        };

        // Check if this is INSERT ... SELECT
        if let Some(ref select_stmt) = stmt.select {
            // Get schema for conflict handling (needed for duplicate row lookup and target matching)
            let select_schema = if stmt.on_duplicate || stmt.do_nothing {
                Some(table.schema_arc())
            } else {
                None
            };

            // For explicit transactions, materialize the SELECT BEFORE any inserts
            // to ensure statement atomicity: a late runtime error (e.g., invalid REGEXP)
            // won't leave partial inserts pending for commit. Auto-commit transactions
            // stream rows directly since the standalone transaction rolls back on drop.
            // Run as a parsed tree, the SELECT holds the plan its structure
            // keys, as a SELECT run alone does
            let tree_plan = match plan {
                Some(_) => None,
                None => self.query_cache.statement_plan(select_stmt),
            };
            let source = plan.and_then(NestedPlan::source).or(tree_plan.as_deref());
            // Streamed rows stop at the first row that fails to insert
            let whole = super::query::CacheReadAhead::for_consumer(!should_auto_commit);
            let mut select_result =
                self.execute_select_with_plan(select_stmt, ctx, None, source, whole)?;
            if !should_auto_commit {
                // Explicit tx: fully materialize before writes for atomicity.
                // A late runtime error (e.g., invalid REGEXP) will fail here
                // before any inserts, preventing partial writes in the transaction.
                let columns = select_result.columns().to_vec();
                let rows = Self::materialize_result(select_result, ctx.deadline_of_call())?;
                select_result = Box::new(ExecutorResult::new(columns, rows));
            }

            // Process each row from the SELECT result (streaming or materialized)
            while select_result.next() {
                ctx.charge(DeadlineSite::Insert, 1)?;
                let select_row = select_result.row();
                if select_row.len() != column_indices.len() {
                    return Err(Error::InvalidArgument(format!(
                        "INSERT has {} columns but SELECT returns {} columns",
                        column_indices.len(),
                        select_row.len()
                    )));
                }

                // Build row values - initialize with DEFAULT values for missing columns
                // This matches the behavior of regular INSERT
                let mut row_values = Vec::with_capacity(schema_column_count);
                for i in 0..schema_column_count {
                    // A named column is filled below; a default it would
                    // replace must not run, so it cannot fail the row
                    row_values.push(if provided[i] {
                        Value::null_unknown()
                    } else {
                        eval_default_slot(
                            &mut vm,
                            &base_exec_ctx,
                            &default_programs[i],
                            &default_values[i],
                        )?
                    });
                }

                // Fill in values from SELECT using pre-computed indices with type coercion
                for (i, value) in select_row.iter().enumerate() {
                    // Coerce value to target column type
                    let coerced = value.coerce_to_type(column_types[i]);
                    // Validate coercion didn't silently fail
                    validate_coercion(
                        value,
                        &coerced,
                        &column_names[i],
                        column_types[i],
                        column_vector_dims[i],
                    )?;
                    row_values[column_indices[i]] = coerced;
                }

                // Validate CHECK constraints (must happen before insert)
                for check in check_programs.iter() {
                    run_check_on_values(&mut check_vm, &mut check_row, check, &row_values)?;
                }

                // Save row_values for ON DUPLICATE KEY UPDATE before moving into Row
                let saved_row_values = if stmt.on_duplicate {
                    Some(row_values.clone())
                } else {
                    None
                };
                let row = Row::from_values(row_values);

                // FK parent validation (zero-cost if no FKs)
                if let Some(ref fks) = fk_schema {
                    super::foreign_key::check_inserted_parents(
                        &self.engine,
                        table.txn_id(),
                        fks,
                        &row,
                        &mut pending_parents,
                    )?;
                }

                if stmt.do_nothing {
                    // ON CONFLICT DO NOTHING — silently skip duplicates
                    let insert_result: Result<Option<Row>> = if has_returning {
                        inserted(&mut *table, row, widened).map(Some)
                    } else {
                        table.insert_discard(row).map(|_| None)
                    };
                    match insert_result {
                        Ok(opt_row) => {
                            if let Some(inserted) = opt_row {
                                returning_rows.push(inserted);
                            }
                            rows_affected += 1;
                        }
                        Err(e @ Error::PrimaryKeyConstraint { .. })
                        | Err(e @ Error::UniqueConstraint { .. }) => {
                            if !conflict_matches_target(
                                &stmt.conflict_target,
                                &*table,
                                &indexes_held,
                                &e,
                            )? {
                                return Err(e);
                            }
                            // DO NOTHING: conflict skipped, no RETURNING row
                        }
                        Err(e) => return Err(e),
                    }
                } else if stmt.on_duplicate {
                    let row_values = saved_row_values.as_ref().unwrap();
                    let schema_ref = select_schema.as_ref().unwrap();
                    // ON CONFLICT DO UPDATE / ON DUPLICATE KEY UPDATE
                    let insert_result: Result<(i64, Option<Row>)> = if has_returning {
                        inserted_with_id(&mut *table, row, widened).map(|(id, row)| (id, Some(row)))
                    } else {
                        table.insert_discard(row).map(|id| (id, None))
                    };
                    match insert_result {
                        Ok((row_id, opt_row)) => {
                            if let Some(affected) = affected.as_mut() {
                                affected.insert(row_id);
                            }
                            if let Some(inserted) = opt_row {
                                returning_rows.push(inserted);
                            }
                            rows_affected += 1;
                        }
                        Err(ref e @ Error::PrimaryKeyConstraint { row_id }) => {
                            if !conflict_matches_target(
                                &stmt.conflict_target,
                                &*table,
                                &indexes_held,
                                e,
                            )? {
                                return Err(Error::PrimaryKeyConstraint { row_id });
                            }
                            match self.apply_on_duplicate_update(
                                &mut table,
                                schema_ref,
                                row_id,
                                affected.as_mut(),
                                None,
                                row_values,
                                stmt,
                                &mut insert_plan,
                                ctx,
                                (has_returning, widened),
                                conflict,
                                (&mut pending_parents, &mut update_plans),
                            ) {
                                Ok((updated, returned)) => {
                                    if let Some(updated_row) = returned {
                                        returning_rows.push(updated_row);
                                    }
                                    if updated {
                                        rows_affected += 1;
                                    }
                                }
                                Err(e) => return Err(e),
                            }
                        }
                        Err(mut e @ Error::UniqueConstraint { .. }) => {
                            if !conflict_matches_target(
                                &stmt.conflict_target,
                                &*table,
                                &indexes_held,
                                &e,
                            )? {
                                return Err(e);
                            }
                            let Error::UniqueConstraint {
                                index,
                                column,
                                row_id: conflict_rid,
                                ..
                            } = &e
                            else {
                                return Err(e);
                            };
                            let conflict_rid = *conflict_rid;
                            // Use row_id from the error if available (cold segment check
                            // already found it). Only fall back to re-search if row_id is
                            // i64::MIN (hot index path sets it when unknown).
                            let found_row_id = if conflict_rid != i64::MIN {
                                Ok(Some(conflict_rid))
                            } else {
                                self.find_row_by_unique_index(
                                    &*table, schema_ref, index, column, row_values,
                                )
                            };
                            match found_row_id {
                                Ok(Some(row_id)) => {
                                    match self.apply_on_duplicate_update(
                                        &mut table,
                                        schema_ref,
                                        row_id,
                                        affected.as_mut(),
                                        Some((&**index, &**column, &indexes_held)),
                                        row_values,
                                        stmt,
                                        &mut insert_plan,
                                        ctx,
                                        (has_returning, widened),
                                        conflict,
                                        (&mut pending_parents, &mut update_plans),
                                    ) {
                                        Ok((updated, returned)) => {
                                            if let Some(updated_row) = returned {
                                                returning_rows.push(updated_row);
                                            }
                                            if updated {
                                                rows_affected += 1;
                                            }
                                        }
                                        Err(e) => return Err(e),
                                    }
                                }
                                Ok(None) => {
                                    if let Error::UniqueConstraint { row_id, .. } = &mut e {
                                        *row_id = i64::MIN;
                                    }
                                    return Err(e);
                                }
                                Err(e) => return Err(e),
                            }
                        }
                        Err(e) => return Err(e),
                    }
                } else if has_returning {
                    // Use insert() which returns row (for RETURNING clause)
                    let inserted_row = inserted(&mut *table, row, widened)?;
                    returning_rows.push(inserted_row);
                    rows_affected += 1;
                } else {
                    // Use insert_discard() to avoid clone overhead
                    table.insert_discard(row)?;
                    rows_affected += 1;
                }
            }
            // For streaming (auto-commit) path, check for runtime filter errors
            if let Some(err) = select_result.last_error() {
                return Err(err);
            }
            pending_parents.check(&self.engine, table.txn_id())?;

            // Invalidate semantic cache for this table BEFORE commit
            // CRITICAL: Must invalidate before commit to prevent stale data window
            // where concurrent queries could see new data in storage but get old cached results
            if rows_affected > 0 {
                self.semantic_cache.invalidate_table(table_name);
            }

            let returning_result = if let Some(column_names) = &schema_column_names_arc {
                Some(self.build_returning_result(
                    &stmt.returning,
                    returning_rows,
                    column_names,
                    ctx,
                    returned,
                    programs.returning(),
                )?)
            } else {
                None
            };

            // A statement whose reads a truncate or drop overtook commits nothing
            ctx.view_held()?;
            // Nor one that outlasted its deadline
            ctx.check_deadline()?;
            // Commit if this is a standalone (auto-commit) transaction
            if should_auto_commit && let Some(mut tx) = standalone_tx {
                #[cfg(feature = "test-failpoints")]
                if stmt.on_duplicate || stmt.do_nothing {
                    crate::executor::failpoints::insert_autocommitting();
                }
                match tx.commit() {
                    Ok(()) => {}
                    Err(e)
                        if stmt.on_duplicate
                            && ctx.query_depth == 0
                            && e.is_pk_or_unique_violation() =>
                    {
                        if !conflict_matches_target(
                            &stmt.conflict_target,
                            &*table,
                            &indexes_held,
                            &e,
                        )? || !upsert_runs_again()
                        {
                            return Err(e);
                        }
                        // A concurrent INSERT committed a key the target names
                        // first, and the commit took back every row: the
                        // statement runs once more, over that key
                        drop(returning_result);
                        drop(_upsert_guard);
                        let (stmt, ctx, plan) = retry_of;
                        let rerun = ctx.with_incremented_query_depth();
                        return self.execute_insert(stmt, &rerun, plan);
                    }
                    Err(e) => return Err(e),
                }
            }

            if let Some(result) = returning_result {
                return statement_rollback.finish(Ok(result));
            }

            return statement_rollback
                .finish(Ok(Box::new(ExecResult::with_rows_affected(rows_affected))));
        }

        // Process each row of values - use fast path for normal INSERT, slow path for conflict handling
        if stmt.do_nothing || stmt.on_duplicate {
            // ON DUPLICATE KEY UPDATE requires schema (CompactArc ref-count bump, not deep clone)
            let schema = table.schema_arc();

            for (row_at, value_row) in stmt.values.iter().enumerate() {
                ctx.charge(DeadlineSite::Insert, 1)?;
                if value_row.len() != column_indices.len() {
                    return Err(Error::InvalidArgument(format!(
                        "INSERT has {} columns but {} values",
                        column_indices.len(),
                        value_row.len()
                    )));
                }

                // Build row values - need Vec for error handling paths
                let mut row_values = Vec::with_capacity(schema_column_count);
                for i in 0..schema_column_count {
                    // A named column is filled below; a default it would
                    // replace must not run, so it cannot fail the row
                    row_values.push(if provided[i] {
                        Value::null_unknown()
                    } else {
                        eval_default_slot(
                            &mut vm,
                            &base_exec_ctx,
                            &default_programs[i],
                            &default_values[i],
                        )?
                    });
                }
                // Fill in provided values using pre-computed indices with type coercion
                for (i, expr) in value_row.iter().enumerate() {
                    // DEFAULT keyword: the column's default, run now
                    if matches!(expr, Expression::Default(_)) {
                        let idx = column_indices[i];
                        row_values[idx] = eval_default_slot(
                            &mut vm,
                            &base_exec_ctx,
                            &default_programs[idx],
                            &default_values[idx],
                        )?;
                        continue;
                    }
                    // OPTIMIZATION: Try to extract literal value directly without VM compilation
                    // This avoids ~1-2μs per expression for simple literals (INTEGER, TEXT, etc.)
                    let value = match try_extract_simple_value(expr, ctx) {
                        Some(value) => value,
                        None => programs.value(&mut vm, &base_exec_ctx, (row_at, i), expr)?,
                    };
                    // Coerce to target type
                    let coerced = value.coerce_to_type(column_types[i]);
                    // Validate coercion didn't silently fail
                    validate_coercion(
                        &value,
                        &coerced,
                        &column_names[i],
                        column_types[i],
                        column_vector_dims[i],
                    )?;
                    row_values[column_indices[i]] = coerced;
                }

                // Validate CHECK constraints (must happen before insert)
                for check in check_programs.iter() {
                    run_check_on_values(&mut check_vm, &mut check_row, check, &row_values)?;
                }

                // Create row from values (ON DUPLICATE KEY needs values for error handling)
                let row = Row::from_values(row_values.clone());

                // FK parent validation (zero-cost if no FKs)
                if let Some(ref fks) = fk_schema {
                    super::foreign_key::check_inserted_parents(
                        &self.engine,
                        table.txn_id(),
                        fks,
                        &row,
                        &mut pending_parents,
                    )?;
                }

                if stmt.do_nothing {
                    // ON CONFLICT DO NOTHING — silently skip duplicates
                    let insert_result: Result<Option<Row>> = if has_returning {
                        inserted(&mut *table, row, widened).map(Some)
                    } else {
                        table.insert_discard(row).map(|_| None)
                    };
                    match insert_result {
                        Ok(opt_row) => {
                            if let Some(inserted) = opt_row {
                                returning_rows.push(inserted);
                            }
                            rows_affected += 1;
                        }
                        Err(e @ Error::PrimaryKeyConstraint { .. })
                        | Err(e @ Error::UniqueConstraint { .. }) => {
                            if !conflict_matches_target(
                                &stmt.conflict_target,
                                &*table,
                                &indexes_held,
                                &e,
                            )? {
                                return Err(e);
                            }
                            // DO NOTHING: conflict skipped, no RETURNING row
                        }
                        Err(e) => return Err(e),
                    }
                } else {
                    // ON CONFLICT DO UPDATE / ON DUPLICATE KEY UPDATE
                    let insert_result: Result<(i64, Option<Row>)> = if has_returning {
                        inserted_with_id(&mut *table, row, widened).map(|(id, row)| (id, Some(row)))
                    } else {
                        table.insert_discard(row).map(|id| (id, None))
                    };
                    match insert_result {
                        Ok((row_id, opt_row)) => {
                            if let Some(affected) = affected.as_mut() {
                                affected.insert(row_id);
                            }
                            if let Some(inserted) = opt_row {
                                returning_rows.push(inserted);
                            }
                            rows_affected += 1;
                        }
                        Err(ref e @ Error::PrimaryKeyConstraint { row_id }) => {
                            if !conflict_matches_target(
                                &stmt.conflict_target,
                                &*table,
                                &indexes_held,
                                e,
                            )? {
                                return Err(Error::PrimaryKeyConstraint { row_id });
                            }
                            match self.apply_on_duplicate_update(
                                &mut table,
                                &schema,
                                row_id,
                                affected.as_mut(),
                                None,
                                &row_values,
                                stmt,
                                &mut insert_plan,
                                ctx,
                                (has_returning, widened),
                                conflict,
                                (&mut pending_parents, &mut update_plans),
                            ) {
                                Ok((updated, returned)) => {
                                    if let Some(updated_row) = returned {
                                        returning_rows.push(updated_row);
                                    }
                                    if updated {
                                        rows_affected += 1;
                                    }
                                }
                                Err(e) => return Err(e),
                            }
                        }
                        Err(mut e @ Error::UniqueConstraint { .. }) => {
                            if !conflict_matches_target(
                                &stmt.conflict_target,
                                &*table,
                                &indexes_held,
                                &e,
                            )? {
                                return Err(e);
                            }
                            let Error::UniqueConstraint {
                                index,
                                column,
                                row_id: conflict_rid,
                                ..
                            } = &e
                            else {
                                return Err(e);
                            };
                            let conflict_rid = *conflict_rid;
                            let found_row_id = if conflict_rid != i64::MIN {
                                Ok(Some(conflict_rid))
                            } else {
                                self.find_row_by_unique_index(
                                    &*table,
                                    &schema,
                                    index,
                                    column,
                                    &row_values,
                                )
                            };
                            match found_row_id {
                                Ok(Some(row_id)) => {
                                    match self.apply_on_duplicate_update(
                                        &mut table,
                                        &schema,
                                        row_id,
                                        affected.as_mut(),
                                        Some((&**index, &**column, &indexes_held)),
                                        &row_values,
                                        stmt,
                                        &mut insert_plan,
                                        ctx,
                                        (has_returning, widened),
                                        conflict,
                                        (&mut pending_parents, &mut update_plans),
                                    ) {
                                        Ok((updated, returned)) => {
                                            if let Some(updated_row) = returned {
                                                returning_rows.push(updated_row);
                                            }
                                            if updated {
                                                rows_affected += 1;
                                            }
                                        }
                                        Err(e) => return Err(e),
                                    }
                                }
                                Ok(None) => {
                                    if let Error::UniqueConstraint { row_id, .. } = &mut e {
                                        *row_id = i64::MIN;
                                    }
                                    return Err(e);
                                }
                                Err(e) => return Err(e),
                            }
                        }
                        Err(e) => return Err(e),
                    }
                }
            }
        } else {
            // Fast path: normal INSERT without clones
            for (row_at, value_row) in stmt.values.iter().enumerate() {
                ctx.charge(DeadlineSite::Insert, 1)?;
                if value_row.len() != column_indices.len() {
                    return Err(Error::InvalidArgument(format!(
                        "INSERT has {} columns but {} values",
                        column_indices.len(),
                        value_row.len()
                    )));
                }

                // Build row values - initialize with DEFAULT values for missing columns
                let mut row_values = Vec::with_capacity(schema_column_count);
                for i in 0..schema_column_count {
                    // A named column is filled below; a default it would
                    // replace must not run, so it cannot fail the row
                    row_values.push(if provided[i] {
                        Value::null_unknown()
                    } else {
                        eval_default_slot(
                            &mut vm,
                            &base_exec_ctx,
                            &default_programs[i],
                            &default_values[i],
                        )?
                    });
                }

                // Fill in provided values using pre-computed indices with type coercion
                for (i, expr) in value_row.iter().enumerate() {
                    // DEFAULT keyword: the column's default, run now
                    if matches!(expr, Expression::Default(_)) {
                        let idx = column_indices[i];
                        row_values[idx] = eval_default_slot(
                            &mut vm,
                            &base_exec_ctx,
                            &default_programs[idx],
                            &default_values[idx],
                        )?;
                        continue;
                    }
                    // OPTIMIZATION: Try to extract literal value directly without VM compilation
                    // This avoids ~1-2μs per expression for simple literals (INTEGER, TEXT, etc.)
                    let value = match try_extract_simple_value(expr, ctx) {
                        Some(value) => value,
                        None => programs.value(&mut vm, &base_exec_ctx, (row_at, i), expr)?,
                    };
                    // Coerce to target type
                    let coerced = value.coerce_to_type(column_types[i]);
                    // Validate coercion didn't silently fail
                    validate_coercion(
                        &value,
                        &coerced,
                        &column_names[i],
                        column_types[i],
                        column_vector_dims[i],
                    )?;
                    row_values[column_indices[i]] = coerced;
                }

                // Validate CHECK constraints (only iterates columns that have CHECK constraints)
                for check in check_programs.iter() {
                    run_check_on_values(&mut check_vm, &mut check_row, check, &row_values)?;
                }

                // Insert row
                let row = Row::from_values(row_values);

                // FK parent validation (zero-cost if no FKs)
                if let Some(ref fks) = fk_schema {
                    super::foreign_key::check_inserted_parents(
                        &self.engine,
                        table.txn_id(),
                        fks,
                        &row,
                        &mut pending_parents,
                    )?;
                }

                if has_returning {
                    // Use insert() which returns row (for RETURNING clause)
                    let inserted_row = inserted(&mut *table, row, widened)?;
                    returning_rows.push(inserted_row);
                } else {
                    // Use insert_discard() to avoid clone overhead
                    table.insert_discard(row)?;
                }
                rows_affected += 1;
            }
        }
        pending_parents.check(&self.engine, table.txn_id())?;

        // Invalidate semantic cache for this table BEFORE commit
        // CRITICAL: Must invalidate before commit to prevent stale data window
        if rows_affected > 0 {
            self.semantic_cache.invalidate_table(table_name);
        }

        let returning_result = if let Some(column_names) = &schema_column_names_arc {
            Some(self.build_returning_result(
                &stmt.returning,
                returning_rows,
                column_names,
                ctx,
                returned,
                programs.returning(),
            )?)
        } else {
            None
        };

        // A statement whose reads a truncate or drop overtook commits nothing
        ctx.view_held()?;
        // Nor one that outlasted its deadline
        ctx.check_deadline()?;
        // Commit if this is a standalone (auto-commit) transaction
        if should_auto_commit && let Some(mut tx) = standalone_tx {
            #[cfg(feature = "test-failpoints")]
            if stmt.on_duplicate || stmt.do_nothing {
                crate::executor::failpoints::insert_autocommitting();
            }
            match tx.commit() {
                Ok(()) => {}
                Err(e)
                    if stmt.on_duplicate
                        && ctx.query_depth == 0
                        && e.is_pk_or_unique_violation() =>
                {
                    if !conflict_matches_target(&stmt.conflict_target, &*table, &indexes_held, &e)?
                        || !upsert_runs_again()
                    {
                        return Err(e);
                    }
                    // As above: the statement runs once more over the key
                    drop(returning_result);
                    drop(_upsert_guard);
                    let (stmt, ctx, plan) = retry_of;
                    let rerun = ctx.with_incremented_query_depth();
                    return self.execute_insert(stmt, &rerun, plan);
                }
                Err(e) => return Err(e),
            }
        }

        if let Some(result) = returning_result {
            return statement_rollback.finish(Ok(result));
        }

        statement_rollback.finish(Ok(Box::new(ExecResult::with_rows_affected(rows_affected))))
    }

    /// Execute an INSERT statement with compiled cache support
    /// This variant uses the query cache to avoid recomputing schema-derived metadata
    /// on every INSERT execution, significantly reducing allocations for prepared statements.
    pub(crate) fn execute_insert_with_compiled_cache(
        &self,
        stmt: &InsertStatement,
        ctx: &ExecutionContext,
        plan: &NestedPlan,
    ) -> Result<Box<dyn QueryResult>> {
        // Conflict handling requires special handling - fall back to non-cached path
        if stmt.on_duplicate || stmt.do_nothing {
            return self.execute_insert(stmt, ctx, Some(plan));
        }
        let shown;
        let stmt = match self.returning_shown(&stmt.table_name.value_lower, &stmt.returning)? {
            Some(returning) => {
                shown = InsertStatement {
                    returning,
                    ..stmt.clone()
                };
                &shown
            }
            None => stmt,
        };
        let compiled_cache = plan.slot();

        // OPTIMIZATION: Use pre-computed lowercase name to avoid allocation per query
        let table_name = &stmt.table_name.value_lower;

        // The plan is read before the transaction begins, which a snapshot
        // for prepared subqueries must precede
        let current_epoch = self.engine.schema_epoch();
        let cached_insert = match &*compiled_cache.read() {
            CompiledExecution::Insert(cached)
                if cached.validity.holds(&*self.engine, current_epoch)
                    && *cached.table_name == *table_name =>
            {
                Some(cached.copied())
            }
            _ => None,
        };
        let (reads_through_view, reads_prepared) = match &cached_insert {
            Some(cached) => (cached.reads_through_view, cached.reads_prepared),
            None => {
                let reads_through_view = super::insert_reads_through_a_view(stmt);
                let reads_prepared =
                    reads_through_view && self.insert_reads_prepared(stmt, ctx, None);
                (reads_through_view, reads_prepared)
            }
        };

        // Check if there's an active explicit transaction
        let mut active_tx = self.active_transaction.lock();
        let statement_rollback = StatementRollback::new(&self.engine, active_tx.as_ref());
        let active_txn_id = (*active_tx).as_ref().map(|t| t.transaction.id());

        // INSERT is dispatched before the dispatcher puts the transaction
        // id in the context, so the expressions are given it here
        let ctx_with_txn;
        let ctx = match active_txn_id {
            Some(txn_id) => {
                ctx_with_txn = ctx.with_transaction_id(txn_id as u64);
                &ctx_with_txn
            }
            None => ctx,
        };
        // Its query and subqueries read through one view, taken before them;
        // the target keeps the newest
        let ctx_with_view;
        let ctx = match self.statement_view(reads_through_view, ctx, active_txn_id) {
            Some(view) => {
                ctx_with_view = ctx.with_statement_view(view);
                &ctx_with_view
            }
            None => ctx,
        };
        // Without a view the prepared subqueries read a snapshot taken before the write
        let snapshot_ctx;
        let ctx = if reads_prepared
            && active_txn_id.is_none()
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

        // Use cached metadata or compile fresh; a rename since the plan was
        // read keeps the token but not the epoch
        let token = table.layout_token();
        let opened_epoch = self.engine.schema_epoch();
        let (
            column_indices,
            column_types,
            column_vector_dims,
            column_names,
            programs,
            compiled_checks,
        ) = match cached_insert
            .filter(|cached| cached.token == token && cached.validity.epoch() == opened_epoch)
        {
            Some(cached) => {
                // Use cached values (Arc clone is cheap)
                (
                    cached.column_indices,
                    cached.column_types,
                    cached.column_vector_dims,
                    cached.column_names,
                    cached.programs,
                    cached.compiled_checks,
                )
            }
            _ => {
                // Compile and cache
                let schema = table.schema();

                // Pre-compile CHECK constraints once per plan. A constraint that
                // does not parse is skipped; one that fails to compile fails the
                // INSERT instead of silently disabling the constraint (e.g. a
                // stale check_expr after RENAME COLUMN).
                let compiled_checks = compile_check_programs(schema)?;

                // Constant defaults land in the template; non-literal defaults
                // and VALUES expressions compile once and execute per row
                let programs = Arc::new(InsertPrograms::of(schema, stmt));

                let (column_indices, column_types, column_vector_dims, column_names) =
                    if stmt.columns.is_empty() {
                        // No columns specified - insert into all visible columns in order
                        let visible = || schema.visible_columns();
                        let indices: Vec<usize> = visible().map(|(at, _)| at).collect();
                        let types: Vec<DataType> = visible().map(|(_, c)| c.data_type).collect();
                        let dims: Vec<u16> = visible().map(|(_, c)| c.vector_dimensions).collect();
                        let names: Vec<SmartString> =
                            visible().map(|(_, c)| SmartString::new(&c.name)).collect();
                        (indices, types, dims, names)
                    } else {
                        // Validate columns exist and pre-compute their indices
                        let indices: Vec<usize> = stmt
                            .columns
                            .iter()
                            .map(|id| {
                                written_column(schema, id.value_lower.as_str())?
                                    .ok_or_else(|| Error::ColumnNotFound(id.value.to_string()))
                            })
                            .collect::<Result<Vec<_>>>()?;
                        let types: Vec<DataType> = indices
                            .iter()
                            .map(|&idx| schema.columns[idx].data_type)
                            .collect();
                        let dims: Vec<u16> = indices
                            .iter()
                            .map(|&idx| schema.columns[idx].vector_dimensions)
                            .collect();
                        let names: Vec<SmartString> = indices
                            .iter()
                            .map(|&idx| SmartString::new(&schema.columns[idx].name))
                            .collect();
                        (indices, types, dims, names)
                    };

                // Store in cache for next execution
                let compiled = CompiledInsert {
                    table_name: SmartString::new(table_name),
                    column_indices: Arc::new(column_indices.clone()),
                    column_types: Arc::new(column_types.clone()),
                    column_vector_dims: Arc::new(column_vector_dims.clone()),
                    column_names: Arc::new(column_names.clone()),
                    programs: Arc::clone(&programs),
                    compiled_checks: Arc::new(compiled_checks.clone()),
                    validity: self.insert_validity(stmt, current_epoch),
                    token,
                    reads_through_view,
                    reads_prepared,
                    prepared: None,
                };

                // Update the cache
                *compiled_cache.write() = CompiledExecution::Insert(compiled);

                (
                    Arc::new(column_indices),
                    Arc::new(column_types),
                    Arc::new(column_vector_dims),
                    Arc::new(column_names),
                    programs,
                    Arc::new(compiled_checks),
                )
            }
        };
        let (default_row_template, default_programs) =
            (&programs.default_values, &programs.default_programs);

        // Prepared subqueries are read before the first write, through this
        // statement's transaction
        let prepared;
        let mut runner = None;
        let mut answers = ValueAnswers::new();
        if reads_prepared {
            let target = table.schema_arc();
            let returning = stmt.returning.iter().any(has_subqueries).then(|| {
                super::prepared_select::ReturningSites {
                    table: table_name,
                    schema: &target,
                    values: &stmt.returning,
                }
            });
            // A VALUES row has no target row: its scope is a table without columns
            let (plan, tables) = self.open_prepared_dml(
                Some(compiled_cache),
                None,
                &super::prepared_select::NO_COLUMNS,
                table_name,
                None,
                &[],
                &stmt.values,
                None,
                returning.as_ref(),
                standalone_tx
                    .as_deref()
                    .filter(|_| ctx.statement_snapshot().is_none()),
                ctx,
            )?;
            prepared = plan;
            let run = &*runner.insert(super::prepared_select::DmlRunner::new(
                self, &prepared, ctx, tables, 0,
            )?);
            answers = Self::insert_value_answers(run)?;
            if run.returning().is_none() {
                // Every value is read: the blocks' tables close before a row is written
                drop(runner.take());
            }
        }

        // Pre-compute FK info for parent validation (CompactArc ref-count bump, not deep clone)
        let fk_schema = if !table.schema().foreign_keys.is_empty() {
            Some(table.schema_arc())
        } else {
            None
        };
        // Keys into this table whose parent is a later row of the statement
        let mut pending_parents = super::foreign_key::PendingParents::new(table_name);

        // Create VM for constant expression evaluation (reused for all INSERT values)
        let mut vm = ExprVM::new();
        let mut check_row = None;
        let params = ctx.params();
        let empty_row = Row::new();

        // OPTIMIZATION: Pre-build ExecuteContext once (reused for all expressions)
        let base_exec_ctx =
            ExecuteContext::new(&empty_row).with_run(params, ctx.transaction_id(), None);

        let mut rows_affected = 0i64;

        // RETURNING clause support - collect inserted rows if RETURNING is specified
        let has_returning = !stmt.returning.is_empty();
        let widened = has_returning && returns_slot(&stmt.returning, table.schema());
        let mut returning_rows: Vec<Row> = Vec::new();
        let schema_column_names_arc = if has_returning {
            Some(table.schema().column_names_arc())
        } else {
            None
        };

        // Build lookup from schema column index to value position
        // This allows building row_values directly without cloning entire template
        let col_to_value_pos: Vec<Option<usize>> = {
            let mut lookup = vec![None; default_row_template.len()];
            for (value_pos, &col_idx) in column_indices.iter().enumerate() {
                lookup[col_idx] = Some(value_pos);
            }
            lookup
        };
        let num_columns = default_row_template.len();

        // Check if this is INSERT ... SELECT
        if let Some(ref select_stmt) = stmt.select {
            // Streamed rows stop at the first row that fails to insert
            let whole = super::query::CacheReadAhead::for_consumer(!should_auto_commit);
            let mut select_result =
                self.execute_select_with_plan(select_stmt, ctx, None, plan.source(), whole)?;
            if !should_auto_commit {
                // Explicit tx: fully materialize before writes for atomicity
                let columns = select_result.columns().to_vec();
                let rows = Self::materialize_result(select_result, ctx.deadline_of_call())?;
                select_result = Box::new(ExecutorResult::new(columns, rows));
            }

            // Process each row from the SELECT result
            while select_result.next() {
                ctx.charge(DeadlineSite::Insert, 1)?;
                let select_row = select_result.row();
                if select_row.len() != column_indices.len() {
                    return Err(Error::InvalidArgument(format!(
                        "INSERT has {} columns but SELECT returns {} columns",
                        column_indices.len(),
                        select_row.len()
                    )));
                }

                // OPTIMIZATION: Build row_values directly without cloning entire template
                // Only clone defaults for columns NOT in the insert list
                let mut row_values = Vec::with_capacity(num_columns);
                for (col_idx, default_val) in default_row_template.iter().enumerate() {
                    if let Some(value_pos) = col_to_value_pos[col_idx] {
                        // Column in insert list - use value from SELECT row
                        let value = &select_row[value_pos];
                        let coerced = value.coerce_to_type(column_types[value_pos]);
                        validate_coercion(
                            value,
                            &coerced,
                            &column_names[value_pos],
                            column_types[value_pos],
                            column_vector_dims[value_pos],
                        )?;
                        row_values.push(coerced);
                    } else {
                        // Column not in insert list - use default
                        row_values.push(eval_default_slot(
                            &mut vm,
                            &base_exec_ctx,
                            &default_programs[col_idx],
                            default_val,
                        )?);
                    }
                }

                // Validate CHECK constraints via the pre-compiled programs
                // (NULL passes per the SQL standard)
                for check in compiled_checks.iter() {
                    run_check_on_values(&mut vm, &mut check_row, check, &row_values)?;
                }

                // Insert row
                let row = Row::from_values(row_values);

                // FK parent validation (zero-cost if no FKs)
                if let Some(ref fks) = fk_schema {
                    super::foreign_key::check_inserted_parents(
                        &self.engine,
                        table.txn_id(),
                        fks,
                        &row,
                        &mut pending_parents,
                    )?;
                }

                if has_returning {
                    let inserted_row = inserted(&mut *table, row, widened)?;
                    returning_rows.push(inserted_row);
                } else {
                    table.insert_discard(row)?;
                }
                rows_affected += 1;
            }
            if let Some(err) = select_result.last_error() {
                return Err(err);
            }
        } else {
            // Regular INSERT with VALUES
            for (row, value_list) in stmt.values.iter().enumerate() {
                ctx.charge(DeadlineSite::Insert, 1)?;
                if value_list.len() != column_indices.len() {
                    return Err(Error::InvalidArgument(format!(
                        "INSERT has {} columns but {} values provided",
                        column_indices.len(),
                        value_list.len()
                    )));
                }

                // OPTIMIZATION: Build row_values directly without cloning entire template
                // Only clone defaults for columns NOT in the insert list
                let mut row_values = Vec::with_capacity(num_columns);
                for (col_idx, default_val) in default_row_template.iter().enumerate() {
                    if let Some(value_pos) = col_to_value_pos[col_idx] {
                        // Column in insert list - evaluate expression
                        let expr = &value_list[value_pos];
                        if matches!(expr, Expression::Default(_)) {
                            // DEFAULT keyword - same per-row slot machinery
                            row_values.push(eval_default_slot(
                                &mut vm,
                                &base_exec_ctx,
                                &default_programs[col_idx],
                                default_val,
                            )?);
                        } else {
                            // OPTIMIZATION: literals and bound parameters
                            // resolve directly (avoids VM compilation)
                            let value = match try_extract_simple_value(expr, ctx) {
                                Some(simple) => simple,
                                _ => {
                                    if let Ok(at) = answers
                                        .binary_search_by_key(&(row, value_pos), |(at, _)| *at)
                                    {
                                        std::mem::replace(&mut answers[at].1, Value::null_unknown())
                                    } else {
                                        programs.value(
                                            &mut vm,
                                            &base_exec_ctx,
                                            (row, value_pos),
                                            expr,
                                        )?
                                    }
                                }
                            };

                            let target_type = column_types[value_pos];
                            let coerced = value.coerce_to_type(target_type);
                            validate_coercion(
                                &value,
                                &coerced,
                                &column_names[value_pos],
                                target_type,
                                column_vector_dims[value_pos],
                            )?;
                            row_values.push(coerced);
                        }
                    } else {
                        // Column not in insert list - use default
                        row_values.push(eval_default_slot(
                            &mut vm,
                            &base_exec_ctx,
                            &default_programs[col_idx],
                            default_val,
                        )?);
                    }
                }

                // Validate CHECK constraints via the pre-compiled programs
                for check in compiled_checks.iter() {
                    run_check_on_values(&mut vm, &mut check_row, check, &row_values)?;
                }

                // Insert row
                let row = Row::from_values(row_values);

                // FK parent validation (zero-cost if no FKs)
                if let Some(ref fks) = fk_schema {
                    super::foreign_key::check_inserted_parents(
                        &self.engine,
                        table.txn_id(),
                        fks,
                        &row,
                        &mut pending_parents,
                    )?;
                }

                if has_returning {
                    let inserted_row = inserted(&mut *table, row, widened)?;
                    returning_rows.push(inserted_row);
                } else {
                    table.insert_discard(row)?;
                }
                rows_affected += 1;
            }
        }
        pending_parents.check(&self.engine, table.txn_id())?;

        // CRITICAL: Must invalidate before commit to prevent stale data window
        if rows_affected > 0 {
            self.semantic_cache.invalidate_table(table_name);
        }

        if let Some(column_names) = &schema_column_names_arc {
            return statement_rollback.finish(self.finish_returning(
                &stmt.returning,
                returning_rows,
                column_names,
                ctx,
                standalone_tx,
                runner.as_ref(),
                programs.returning(),
            ));
        }

        // A statement whose reads a truncate or drop overtook commits nothing
        ctx.view_held()?;
        // Nor one that outlasted its deadline
        ctx.check_deadline()?;
        // Commit if this is a standalone (auto-commit) transaction
        if should_auto_commit && let Some(mut tx) = standalone_tx {
            tx.commit()?;
        }

        statement_rollback.finish(Ok(Box::new(ExecResult::with_rows_affected(rows_affected))))
    }
}
