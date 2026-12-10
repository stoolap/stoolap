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

//! Runs a statement the planner planned: its access, then its steps

use parking_lot::RwLock;
use std::sync::{Arc, OnceLock, Weak};

use smallvec::SmallVec;

use crate::common::deadline::Deadline;
use crate::core::{Error, KeyRows, Result, Row, RowVec, Value};
use crate::parser::ast::{Expression, SelectStatement};
use crate::planner::{steps_over, KeyRead, PlanText, Step};
use crate::storage::expression::ConstBoolExpr;
use crate::storage::mvcc::registry::StatementView;
use crate::storage::mvcc::table::normalize_row_to_schema;
use crate::storage::mvcc::version_store::{LayoutToken, VersionStore};
use crate::storage::traits::transaction::{StatementTable, TableUse};
use crate::storage::traits::{Engine, QueryResult};

use super::context::ExecutionContext;
use super::expression::{ExecuteContext, ExprVM, Program};
use super::prepared_select::{
    first_branch_of, prepared_branch, KeyReadBy, KeyReadPath, PreparedSelect,
};
use super::query_cache::{check_compiled_token, or_normal_path, CompiledExecution};
use super::query_classification::{get_classification, QueryClassification};
use super::result::ExecutorResult;
use super::row_count::static_row_counts;
use super::utils::where_without_aggregates;
use super::Executor;

/// The most rows a non-unique index key read takes; past them the work per
/// row outweighs the statement setup the read saves
const INDEX_GET_ROWS: usize = 256;

impl Executor {
    /// `run` over the plan `compiled` holds for `stmt` when it reads a key,
    /// planned now in `ctx` when it holds none yet; None for a statement
    /// whose plan reads no key, or that is not planned and `ctx` is not
    /// given for. `classification` is the plan's slot for the statement's
    /// classification, which planning fills
    pub(crate) fn with_planned<R>(
        &self,
        stmt: &SelectStatement,
        compiled: &RwLock<CompiledExecution>,
        classification: Option<&OnceLock<Arc<QueryClassification>>>,
        ctx: Option<&ExecutionContext>,
        run: impl FnOnce(&PreparedSelect) -> R,
    ) -> Option<R> {
        let epoch = self.engine.schema_epoch();
        let held = match &*compiled.read() {
            // A context of other CTEs than it was planned in may hide its
            // table, or show one: the statement is planned again for it
            CompiledExecution::PreparedSelect(p)
                if p.validity.holds(&*self.engine, epoch)
                    && ctx.is_none_or(|ctx| p.cte_scope.holds(ctx)) =>
            {
                // The runner reads a statement prepared for the tables as they are
                if !p.answers_first() {
                    return None;
                }
                Some(Arc::clone(p))
            }
            CompiledExecution::NotOptimizable(validity) if validity.holds(&*self.engine, epoch) => {
                return None
            }
            // One prepared for tables since changed is planned again
            CompiledExecution::Unknown
            | CompiledExecution::NotOptimizable(_)
            | CompiledExecution::PreparedSelect(_) => None,
            _ => return None,
        };
        // The run releases the slot: what it calls may plan the statement again
        if let Some(p) = held {
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::compiled_epoch_checked();
            return Some(run(&p));
        }
        let planned = self
            .plan_into(stmt, compiled, classification, (ctx?, false), epoch)
            .ok()??;
        // The run that plans reads through its view; a count or bound the
        // table keeps answers the runs after it
        planned.key_read()?;
        Some(run(&planned))
    }

    /// Plan a stored-table SELECT for the runner after rowid spelling.
    pub(crate) fn plan_for_select_run(
        &self,
        stmt: &SelectStatement,
        slot: &RwLock<CompiledExecution>,
        classification: Option<&OnceLock<Arc<QueryClassification>>>,
        ctx: &ExecutionContext,
    ) -> Result<bool> {
        let Some(Expression::TableSource(source)) = stmt.table_expr.as_deref() else {
            return Ok(false);
        };
        let epoch = self.engine.schema_epoch();
        match &*slot.read() {
            CompiledExecution::NotOptimizable(validity) if validity.holds(&*self.engine, epoch) => {
                return Ok(false)
            }
            CompiledExecution::Unknown
            | CompiledExecution::NotOptimizable(_)
            | CompiledExecution::PreparedSelect(_) => {}
            _ => return Ok(false),
        }
        let Some(plan) = self.plan_into(stmt, slot, classification, (ctx, true), epoch)? else {
            return Ok(false);
        };
        if !plan
            .validity
            .holds(&*self.engine, self.engine.schema_epoch())
        {
            return Err(Error::SchemaChanged {
                table: source.name.value_lower.to_string(),
            });
        }
        Ok(true)
    }

    /// The plan of `stmt`, kept in `compiled`; a name no table or view has,
    /// and any error preparing it, such as a column its table does not
    /// have, is the statement's error
    fn plan_into(
        &self,
        stmt: &SelectStatement,
        compiled: &RwLock<CompiledExecution>,
        classification: Option<&OnceLock<Arc<QueryClassification>>>,
        (ctx, spelled): (&ExecutionContext, bool),
        epoch: u64,
    ) -> Result<Option<Arc<PreparedSelect>>> {
        let shape = match classification {
            Some(slot) => Arc::clone(slot.get_or_init(|| get_classification(stmt))),
            None => get_classification(stmt),
        };
        // A rowid is spelled by the statement's own run, which plans that
        if shape.names_rowid && !spelled {
            return Ok(None);
        }
        // A statement that aggregates its rows; one whose row the table
        // keeps whole is answered from there before its run
        let aggregating = PreparedSelect::aggregates(stmt);
        let aggregates = PreparedSelect::runs_aggregate(stmt, &shape);
        let quiet = match aggregates {
            true => self.aggregate_plan(stmt, ctx),
            false => None,
        };
        // Windows run over the groups or the rows of a set operation's first
        // branch as over any statement's
        if aggregating && !aggregates
            || shape.has_window_functions && !aggregates && shape.grouped_has_subqueries
            || shape.has_cte
            || shape.output_has_subqueries
            || shape.where_has_subqueries
            || shape.has_joins
        {
            return Ok(None);
        }
        let Some(Expression::TableSource(ts)) = stmt.table_expr.as_deref() else {
            return Ok(None);
        };
        let table = &ts.name.value_lower;
        if ts.as_of.is_some() || ctx.get_cte_by_lower(table).is_some() {
            return Ok(None);
        }
        // DISTINCT, DISTINCT ON and set operations as the runner's family
        // takes them; over a window step they finish the window's rows, and
        // a DISTINCT finishes an aggregate's
        if !shape.has_window_functions
            && (shape.has_distinct && !aggregates
                || shape.has_distinct_on
                || shape.has_set_operations)
            && self.planned_family(stmt, &shape).is_err()
        {
            return Ok(None);
        }
        let store = match self.engine.get_version_store(table) {
            Ok(store) => store,
            Err(Error::TableNotFound(_)) if self.engine.get_view_lowercase(table)?.is_none() => {
                return Err(Error::TableOrViewNotFound(table.to_string()));
            }
            Err(_) => return Ok(None),
        };
        let (schema, token) = store.schema_and_token();
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::compile_schema_read();
        let scope = ts.alias.as_ref().map_or(table, |alias| &alias.value_lower);
        let param_count = ctx.params().len();
        // A statement whose values are not all given, as EXPLAIN shows one,
        // is not planned; what else prepare refuses is the statement's error
        if stmt.param_count > param_count {
            return Ok(None);
        }
        where_without_aggregates(stmt.where_clause.as_deref())?;
        let (branch, keyed_branch) = prepared_branch(stmt);
        let mut prepared = PreparedSelect::prepare(
            self,
            ctx,
            &branch,
            (&schema, true),
            scope,
            param_count,
            (epoch, true),
            keyed_branch,
        )?;
        // A LIMIT or OFFSET read per run leaves the statement to a scan, and
        // so do a DISTINCT, which the key read does not take, a set
        // operation, whose rows are its branches' too, and an aggregate,
        // whose row its calls compute
        let counts = static_row_counts(stmt).filter(|_| {
            stmt.set_operations.is_empty()
                && !stmt.distinct
                && !shape.has_window_functions
                && !aggregates
        });
        if let Some(counts) = counts {
            prepared.read_by_key(
                (table.clone(), &store),
                (schema, token),
                (counts.offset, counts.limit),
                !stmt.order_by.is_empty() || !stmt.distinct_on.is_empty(),
            );
        }
        prepared.quiet = quiet;
        let prepared = Arc::new(prepared);
        let mut slot = compiled.write();
        if matches!(
            &*slot,
            CompiledExecution::Unknown
                | CompiledExecution::NotOptimizable(_)
                | CompiledExecution::PreparedSelect(_)
        ) {
            *slot = CompiledExecution::PreparedSelect(Arc::clone(&prepared));
        }
        Ok(Some(prepared))
    }

    /// The plan the planner makes of `stmt` in `ctx`, as EXPLAIN shows it;
    /// None for a statement it does not plan
    pub(crate) fn explain_plan(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
    ) -> Option<Vec<String>> {
        self.explain_planned(stmt, ctx, true)
            .or_else(|| self.explain_over_source(stmt, ctx))
    }

    /// The plan the planner makes of `stmt` over its table in `ctx`, as
    /// EXPLAIN shows it, its key read when the run is `keyed`; None for a
    /// statement it does not plan so
    pub(crate) fn explain_planned(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        keyed: bool,
    ) -> Option<Vec<String>> {
        let slot = RwLock::new(CompiledExecution::Unknown);
        self.with_planned(stmt, &slot, None, Some(ctx), |_| ());
        if let CompiledExecution::PreparedSelect(prepared) = &*slot.read() {
            let Some(Expression::TableSource(source)) = stmt.table_expr.as_deref() else {
                return None;
            };
            let table = &source.name.value_lower;
            let first = prepared.explain(
                &first_branch_of(stmt),
                (table, crate::functions::global_registry()),
                Vec::new(),
                keyed,
            )?;
            return Some(self.explain_set_operations(stmt, first, ctx));
        }
        None
    }

    /// `stmt`'s plan over `first`, its first branch's: each set operation
    /// over the rows before it and its right branch as EXPLAIN shows that
    /// statement, under the whole statement's ORDER BY and LIMIT
    pub(super) fn explain_set_operations(
        &self,
        stmt: &SelectStatement,
        first: Vec<String>,
        ctx: &ExecutionContext,
    ) -> Vec<String> {
        if stmt.set_operations.is_empty() {
            return first;
        }
        let branch_ctx = ctx.with_incremented_query_depth();
        let mut lines = first;
        for op in &stmt.set_operations {
            let right = self.explain_lines(&op.right, &branch_ctx);
            lines = std::iter::once(op.operation.to_string())
                .chain(
                    lines
                        .into_iter()
                        .chain(right)
                        .map(|line| format!("  {line}")),
                )
                .collect();
        }
        let steps = Self::finishing_steps(stmt, &[]);
        steps_over(&steps, &Self::finishing_text(stmt, ""), lines)
    }

    /// The steps the statement's own clauses take over its executor's rows,
    /// outermost first: its LIMIT, its DISTINCT ON, its ORDER BY, cut by the
    /// LIMIT or whole, then `inner`
    pub(super) fn finishing_steps(stmt: &SelectStatement, inner: &[Step]) -> SmallVec<[Step; 4]> {
        let mut steps = SmallVec::new();
        if stmt.limit.is_some() || stmt.offset.is_some() {
            steps.push(Step::Limit);
        }
        // A DISTINCT ON keeps a row per key of every sorted row, and only
        // then the LIMIT's
        let distinct_on = !stmt.distinct_on.is_empty();
        if distinct_on {
            steps.push(Step::DistinctOn);
        }
        match (
            stmt.order_by.is_empty(),
            stmt.limit.is_some() && !distinct_on,
        ) {
            (true, _) => {}
            (false, true) => steps.push(Step::TopN),
            (false, false) => steps.push(Step::Sort),
        }
        steps.extend_from_slice(inner);
        steps
    }

    /// What EXPLAIN names [`Self::finishing_steps`] by, over `table`
    pub(super) fn finishing_text<'a>(stmt: &SelectStatement, table: &'a str) -> PlanText<'a> {
        let keys: Vec<String> = stmt.order_by.iter().map(|o| o.to_string()).collect();
        PlanText {
            table,
            limit: stmt.limit.as_deref().map(Expression::to_string),
            offset: stmt
                .offset
                .as_deref()
                .filter(|o| !matches!(o, Expression::IntegerLiteral(lit) if lit.value == 0))
                .map(Expression::to_string),
            keys: Some(keys.join(", ")),
            distinct_on: (!stmt.distinct_on.is_empty()).then(|| {
                let keys: Vec<String> = stmt.distinct_on.iter().map(|k| k.to_string()).collect();
                keys.join(", ")
            }),
            having: stmt.having.as_deref().map(Expression::to_string),
            windows: None,
            aggregate: None,
            names: &[],
            pushed: None,
            filtered: None,
            ordered: None,
            empty_unless: None,
            body: Vec::new(),
            keyed: true,
        }
    }

    /// `stmt` run by the plan `compiled` holds, planned now in `ctx` when it
    /// holds none; None for the regular path to answer
    pub(crate) fn run_select_plan(
        &self,
        stmt: &SelectStatement,
        compiled: &RwLock<CompiledExecution>,
        classification: Option<&OnceLock<Arc<QueryClassification>>>,
        ctx: Option<&ExecutionContext>,
        params: &[Value],
        in_txn: bool,
    ) -> Option<Result<Box<dyn QueryResult>>> {
        // A name the plan does not find is the error of the statement's own
        // run, planned again after it takes its view
        self.with_planned(stmt, compiled, classification, ctx, |planned| {
            // A snapshot the caller gave that may have written, or reads at its
            // own point without a view the key reads take, is the plan's to read
            if ctx
                .and_then(ExecutionContext::statement_snapshot)
                .is_some_and(|snapshot| {
                    !snapshot.writes_nothing()
                        || (snapshot.view().is_none() && !snapshot.reads_latest())
                })
            {
                return None;
            }
            // The table's count or bound sees no open transaction's writes
            // and no statement's view: those read the plan's rows
            if let Some(quiet) = &planned.quiet {
                let ctx = ctx.filter(|ctx| !in_txn && ctx.statement_view().is_none())?;
                return self.run_quiet_aggregate(quiet, ctx);
            }
            if let Some(Err(e)) = ctx.map(ExecutionContext::check_deadline) {
                return Some(Err(e));
            }
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::pk_lookup_resolved();
            // A constant term that is false keeps every row out unread
            if planned.has_constant_where() {
                let held;
                let terms_ctx = match ctx {
                    Some(ctx) => ctx,
                    None => {
                        held = ExecutionContext::with_params(params.into());
                        &held
                    }
                };
                if planned.keeps_no_row(stmt, terms_ctx, crate::functions::global_registry()) {
                    let (plan, _) = planned.key_read()?;
                    let empty = ExecutorResult::with_arc_columns(plan.names.clone(), RowVec::new());
                    return Some(Ok(Box::new(empty) as Box<dyn QueryResult>));
                }
            }
            let view = ctx.and_then(ExecutionContext::statement_view);
            // CURRENT_TRANSACTION_ID() reads the open transaction's id
            let transaction = match ctx.and_then(ExecutionContext::transaction_id) {
                Some(id) => Some(id),
                None if in_txn => self.active_txn_id().map(|id| id as u64),
                None => None,
            };
            let read = self.run_planned(planned, params, (in_txn, transaction), view, ctx);
            // A residual term that outlasted the deadline fails the read
            if let (Some(Ok(_)), Some(Err(e))) = (&read, ctx.map(ExecutionContext::check_deadline))
            {
                return Some(Err(e));
            }
            read
        })
        .flatten()
    }

    /// The rows of `planned`'s key read for `params`, in the open
    /// transaction `in_txn` says and with the transaction id its programs
    /// read; None when this execution's key names no row, or a unique read
    /// declines, which the plan's other read answers
    pub(crate) fn run_planned(
        &self,
        planned: &PreparedSelect,
        params: &[Value],
        (in_txn, transaction): (bool, Option<u64>),
        view: Option<&StatementView>,
        ctx: Option<&ExecutionContext>,
    ) -> Option<Result<Box<dyn QueryResult>>> {
        // Read through the statement, and `read_planned` inlined: a key read
        // borrowed as an argument has its fields loaded ahead of every row
        let (plan, by) = planned.key_read()?;
        let rows = match by {
            KeyReadBy::Pk => {
                let key = plan.key.integer(params)?;
                let needed = plan.needed.as_deref();
                self.fetch_pk_row(
                    &plan.table,
                    key,
                    plan.token,
                    (in_txn, ctx),
                    view,
                    &plan.store,
                    needed,
                )
            }
            KeyReadBy::Unique => self
                .fetch_unique_row(plan, params, in_txn, view)
                .transpose()?,
            KeyReadBy::Index => self
                .fetch_index_rows(plan, params, (in_txn, ctx), view)
                .transpose()?,
        };
        match by {
            KeyReadBy::Pk => KeyReadPath::PkGet.taken(),
            KeyReadBy::Unique => KeyReadPath::UniqueGet.taken(),
            KeyReadBy::Index => KeyReadPath::IndexGet.taken(),
        }
        or_normal_path(rows.and_then(|rows| self.read_planned(plan, rows, params, transaction)))
    }

    /// The row `plan`'s unique index holds for its key's value, read as the
    /// latest committed state; None outside an autocommit read committed
    /// statement without a view, or when the index or the read declines
    #[inline(never)]
    fn fetch_unique_row(
        &self,
        plan: &KeyRead,
        params: &[Value],
        in_txn: bool,
        view: Option<&StatementView>,
    ) -> Result<Option<KeyRows>> {
        if in_txn
            || view.is_some()
            || self.isolation_level() != crate::core::IsolationLevel::ReadCommitted
        {
            return Ok(None);
        }
        let Some(value) = plan.key.value(params).filter(|value| !value.is_null()) else {
            return Ok(None);
        };
        let Some(store) = plan.store.upgrade().filter(|store| !store.is_closed()) else {
            return Ok(None);
        };
        let rows = self.engine.fetch_latest_unique_in(
            &plan.table,
            &store,
            (plan.key.column(), &value),
            plan.token,
            plan.needed.as_deref(),
        )?;
        #[cfg(feature = "test-failpoints")]
        if rows.is_some() {
            crate::test_failpoints::note_read("exec.unique_get");
        }
        Ok(rows)
    }

    /// The rows a non-unique index of `plan` holds for its key's value, the
    /// index of the fewest ids among its key and the keys it may read
    /// instead, read as the latest committed state; None outside an
    /// autocommit read committed statement without a view, or when the index
    /// or the read declines. A sealed row is read under `ctx`'s deadline
    #[inline(never)]
    fn fetch_index_rows(
        &self,
        plan: &KeyRead,
        params: &[Value],
        (in_txn, ctx): (bool, Option<&ExecutionContext>),
        view: Option<&StatementView>,
    ) -> Result<Option<KeyRows>> {
        if in_txn
            || view.is_some()
            || self.isolation_level() != crate::core::IsolationLevel::ReadCommitted
        {
            return Ok(None);
        }
        let Some(value) = plan.key.value(params).filter(|value| !value.is_null()) else {
            return Ok(None);
        };
        let Some(store) = plan.store.upgrade().filter(|store| !store.is_closed()) else {
            return Ok(None);
        };
        // Taken only by a sealed read, so the hot one passes no deadline
        let sealed_read = || {
            let deadline = ctx.map_or(Deadline::NONE, ExecutionContext::deadline_of_call);
            (plan.needed.as_deref(), deadline)
        };
        let rows = match plan.instead.is_empty() {
            true => self.engine.fetch_latest_equal_in::<false>(
                &plan.table,
                &store,
                (plan.key.column(), &value),
                (0, &|_| None),
                INDEX_GET_ROWS,
                plan.token,
                &sealed_read,
            )?,
            false => self.fetch_rows_by_fewest(plan, params, &store, &value)?,
        };
        #[cfg(feature = "test-failpoints")]
        if rows.is_some() {
            crate::test_failpoints::note_read("exec.index_get");
        }
        Ok(rows.map(KeyRows::Many))
    }

    /// `fetch_index_rows`'s read of a key read with other keys to take its
    /// rows by, `value` its own key's; each other key's value is bound only
    /// when the read asks for it, one that binds NULL left out
    #[inline(never)]
    fn fetch_rows_by_fewest(
        &self,
        plan: &KeyRead,
        params: &[Value],
        store: &Arc<VersionStore>,
        value: &Value,
    ) -> Result<Option<RowVec>> {
        let key_at = |at: usize| {
            let key = plan.instead.get(at)?;
            Some((key.column(), key.value(params).filter(|v| !v.is_null())?))
        };
        self.engine.fetch_latest_equal_in::<true>(
            &plan.table,
            store,
            (plan.key.column(), value),
            (plan.instead.len(), &key_at),
            INDEX_GET_ROWS,
            plan.token,
            &|| (None, Deadline::NONE),
        )
    }

    #[inline(always)]
    fn read_planned(
        &self,
        plan: &KeyRead,
        rows: KeyRows,
        params: &[Value],
        transaction: Option<u64>,
    ) -> Result<Box<dyn QueryResult>> {
        let mut vm: Option<ExprVM> = None;
        let count = match &rows {
            KeyRows::One(..) => 1,
            KeyRows::Many(rows) => rows.len(),
        };
        let mut out = RowVec::with_capacity(count);
        let mut passed = 0;
        // The parameters a program reads as another value are read once a
        // run of several rows; one row reads them once all the same
        let bound_filter = plan
            .filter
            .as_ref()
            .filter(|filter| count > 1 && filter.binds_params())
            .map(|filter| Program::bound(filter.clone(), params));
        let bound_projection =
            (count > 1 && plan.projection_binds).then(|| plan.projection.bound(params));
        let filter = bound_filter.as_ref().or(plan.filter.as_ref());
        let projection = bound_projection.as_ref().unwrap_or(&plan.projection);
        for (id, row) in rows {
            // A full LIMIT asks no further row's filter
            if plan.limit.is_some_and(|limit| out.len() >= limit) {
                break;
            }
            let row = normalize_row_to_schema(row, &plan.schema);
            if let Some(filter) = filter {
                let exec = ExecuteContext::new(&row).with_run(params, transaction, None);
                let vm = vm.get_or_insert_with(ExprVM::new);
                if !vm.execute_bool_checked(filter, &exec)? {
                    continue;
                }
            }
            passed += 1;
            if passed <= plan.offset {
                continue;
            }
            if plan.whole_row {
                out.push((id, row));
                continue;
            }
            if let Some(columns) = projection.column_indices() {
                let values = columns
                    .iter()
                    .map(|&i| row.get(i).cloned().unwrap_or_else(Value::null_unknown));
                out.push((id, Row::from_values(values.collect())));
                continue;
            }
            let exec = ExecuteContext::new(&row).with_run(params, transaction, None);
            let mut projected = Row::with_capacity(projection.width());
            let vm = vm.get_or_insert_with(ExprVM::new);
            projection.project_into(vm, &exec, &mut projected)?;
            out.push((id, projected));
        }
        Ok(Box::new(ExecutorResult::with_arc_columns(
            plan.names.clone(),
            out,
        )))
    }

    /// The row with id `pk_value`: committed state outside a transaction, else
    /// what the active transaction sees, `ctx`'s deadline charged, through a
    /// handle for this statement; SchemaChanged unless it holds layout `token`.
    /// A view the statement took, `taken`, holds the read to it; `held` is the
    /// table's store as a plan keeps it, read while open. A sealed row read in
    /// committed state decodes only the columns `needed` marks
    #[allow(clippy::too_many_arguments)]
    fn fetch_pk_row(
        &self,
        table_name: &str,
        pk_value: i64,
        token: LayoutToken,
        (in_txn, ctx): (bool, Option<&ExecutionContext>),
        taken: Option<&StatementView>,
        held: &Weak<VersionStore>,
        needed: Option<&[bool]>,
    ) -> Result<KeyRows> {
        let read_committed = |level| level == crate::core::IsolationLevel::ReadCommitted;
        if !in_txn {
            if taken.is_none() {
                // Under read committed a committed, live head is this row's
                // latest committed state whatever else publishes to the table
                let latest = if read_committed(self.isolation_level()) {
                    match held.upgrade() {
                        Some(store) if !store.is_closed() => self
                            .engine
                            .fetch_latest_row_in(table_name, &store, pk_value, token, needed)?,
                        _ => self
                            .engine
                            .fetch_latest_row(table_name, pk_value, token, needed)?,
                    }
                } else {
                    self.engine
                        .fetch_rows_by_ids_settled(table_name, &[pk_value], token, needed)?
                        .map(KeyRows::Many)
                };
                if let Some(rows) = latest {
                    return Ok(rows);
                }
            }
            // A commit is publishing to the table: read the commits complete
            // now through a view, or at a snapshot's own point
            let view = taken.cloned().or_else(|| self.autocommit_view());
            let deadline = ctx.map_or(Deadline::NONE, ExecutionContext::deadline_of_call);
            if let Some(view) = view.as_ref()
                && let Some(rows) =
                    self.engine
                        .fetch_hot_rows_at(table_name, &[pk_value], token, view, deadline)?
            {
                view.held()?;
                return Ok(KeyRows::Many(rows));
            }
            let tx = self.begin_transaction()?;
            let table = tx.get_read_table_at(table_name, view.as_ref(), TableUse::Read)?;
            check_compiled_token(&*table, token)?;
            let all = ConstBoolExpr::true_expr();
            let rows = table.fetch_rows_by_ids(&[pk_value], &all, deadline)?;
            view.as_ref().map_or(Ok(()), StatementView::held)?;
            return Ok(KeyRows::Many(rows));
        }
        let (table, view) = {
            let active = self.active_transaction.lock();
            // A missing transaction or table is the normal path's to report
            let found = active.as_ref().and_then(|tx| {
                let level = self
                    .engine
                    .registry()
                    .get_isolation_level(tx.transaction.id());
                let view = match taken {
                    Some(view) => Some(view.clone()),
                    None => read_committed(level).then(|| self.capture_view()),
                };
                // The lookup is a SELECT: it writes no table
                tx.transaction
                    .get_read_table_at(table_name, view.as_ref(), TableUse::Read)
                    .ok()
                    .map(|table| (table, view))
            });
            found.ok_or_else(|| Error::SchemaChanged {
                table: table_name.to_string(),
            })?
        };
        check_compiled_token(&*table, token)?;
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::note_read("exec.pk_lookup_in_transaction");
        let all = ConstBoolExpr::true_expr();
        let deadline = ctx.map_or(Deadline::NONE, ExecutionContext::deadline_of_call);
        let rows = table.fetch_rows_by_ids(&[pk_value], &all, deadline)?;
        view.as_ref().map_or(Ok(()), StatementView::held)?;
        Ok(KeyRows::Many(rows))
    }

    /// A float key qualifies only when it converts to i64 without loss:
    /// truncating 5.5 to 5 would serve row 5 where correct execution
    /// matches nothing. None falls back to the standard path.
    ///
    /// The range check must happen BEFORE the cast: 2^63 saturates to
    /// i64::MAX, and i64::MAX rounds back to 2^63 as f64, so a naive
    /// round-trip equality check passes at the boundary.
    #[inline]
    pub(crate) fn lossless_float_key(f: f64) -> Option<i64> {
        const I64_MIN_F: f64 = -9_223_372_036_854_775_808.0; // -2^63, exact
        const I64_MAX_PLUS_1_F: f64 = 9_223_372_036_854_775_808.0; // 2^63, not representable as i64
        if !(I64_MIN_F..I64_MAX_PLUS_1_F).contains(&f) {
            return None; // Also rejects NaN and infinities
        }
        let v = f as i64;
        (v as f64 == f).then_some(v)
    }
}

#[cfg(test)]
mod tests {
    use super::Executor;

    #[test]
    fn a_cte_naming_the_table_hides_it_from_a_kept_plan() {
        use crate::core::{Row, RowVec, Value};
        use crate::executor::context::ExecutionContext;
        use crate::storage::mvcc::engine::MVCCEngine;
        use std::sync::Arc;
        let engine = MVCCEngine::in_memory();
        engine.open_engine().unwrap();
        let executor = Executor::new(Arc::new(engine));
        let run = |sql: &str, ctx: &ExecutionContext| {
            let statement = crate::parser::parse_sql(sql).unwrap().remove(0);
            executor.execute_statement(&statement, ctx).unwrap()
        };
        let plain = ExecutionContext::new();
        run("CREATE TABLE t (id INTEGER PRIMARY KEY)", &plain);
        run("INSERT INTO t VALUES (1)", &plain);
        let statement = crate::parser::parse_sql("SELECT id + 0 FROM t WHERE id = 1")
            .unwrap()
            .remove(0);
        let count = |ctx: &ExecutionContext| {
            let mut rows = executor.execute_statement(&statement, ctx).unwrap();
            let mut count = 0;
            while rows.next() {
                count += 1;
            }
            count
        };
        assert_eq!(count(&plain), 1, "the table's row");
        let mut ctes = crate::executor::cte::CteRegistry::new();
        let mut rows = RowVec::new();
        rows.push((0, Row::from_values(vec![Value::Integer(2)])));
        ctes.store("t", vec!["id".to_string()], rows);
        let shadowed = ExecutionContext::new().with_cte_data(ctes.data());
        assert_eq!(count(&shadowed), 0, "the plan read the table the CTE hides");
    }

    #[test]
    fn lossless_float_key_boundaries() {
        // Exact conversions pass
        assert_eq!(Executor::lossless_float_key(5.0), Some(5));
        assert_eq!(Executor::lossless_float_key(-5.0), Some(-5));
        assert_eq!(Executor::lossless_float_key(0.0), Some(0));
        // i64::MIN is exactly representable as f64
        assert_eq!(
            Executor::lossless_float_key(-9_223_372_036_854_775_808.0),
            Some(i64::MIN)
        );
        // Fractional values reject
        assert_eq!(Executor::lossless_float_key(5.5), None);
        assert_eq!(Executor::lossless_float_key(-0.5), None);
        // 2^63 saturates to i64::MAX under `as i64` and i64::MAX rounds
        // back to 2^63, so a naive round-trip check passes; the range
        // check must reject it
        assert_eq!(
            Executor::lossless_float_key(9_223_372_036_854_775_808.0),
            None
        );
        assert_eq!(Executor::lossless_float_key(1e19), None);
        assert_eq!(Executor::lossless_float_key(-1e19), None);
        // Non-finite rejects
        assert_eq!(Executor::lossless_float_key(f64::NAN), None);
        assert_eq!(Executor::lossless_float_key(f64::INFINITY), None);
        assert_eq!(Executor::lossless_float_key(f64::NEG_INFINITY), None);
    }
}
