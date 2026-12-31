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

use super::*;
use crate::executor::as_of::{AsOfAnswer, AsOfPath};
use crate::functions::aggregate::GroupedAggregates;
use crate::storage::scan_path::ProofPath;

/// What a name in a FROM reads
pub(super) enum Named<'c> {
    Cte(&'c super::cte::CteData),
    View(Arc<ViewDefinition>),
    Table,
}

impl Executor {
    /// What `name` reads in `ctx`: a CTE the context holds before a view,
    /// and a view before a table
    pub(super) fn named<'c>(&self, ctx: &'c ExecutionContext, name: &str) -> Result<Named<'c>> {
        if let Some(cte) = ctx.get_cte_by_lower(name) {
            return Ok(Named::Cte(cte));
        }
        Ok(match self.engine.get_view_lowercase(name)? {
            Some(view) => Named::View(view),
            None => Named::Table,
        })
    }

    /// Whether `stmt` reads one source that is not a table: a CTE, its own
    /// or one `ctx` holds, a view, a derived table, a VALUES list, a table
    /// function, or no FROM
    pub(crate) fn reads_source(&self, stmt: &SelectStatement, ctx: &ExecutionContext) -> bool {
        match stmt.table_expr.as_deref() {
            Some(Expression::TableSource(ts)) => {
                let name = &ts.name.value_lower;
                let own = stmt
                    .with
                    .as_ref()
                    .is_some_and(|with| with.ctes.iter().any(|cte| cte.name.value_lower == *name));
                own || ts.as_of.is_some()
                    || !matches!(self.named(ctx, name), Ok(Named::Table) | Err(_))
            }
            Some(Expression::JoinSource(_)) => false,
            _ => true,
        }
    }

    /// What EXPLAIN names `stmt`'s FROM by when it reads no table, or no
    /// FROM; None for a table or a join
    pub(super) fn source_line(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
    ) -> Result<Option<String>> {
        let named = |kind: &str, alias: &Option<Identifier>| match alias {
            Some(alias) => format!("{kind} {}", alias.value_lower),
            None => kind.to_string(),
        };
        Ok(Some(match stmt.table_expr.as_deref() {
            Some(Expression::TableSource(ts)) => match self.named(ctx, &ts.name.value_lower)? {
                Named::Cte(_) => format!("Cte {}", ts.name.value_lower),
                Named::View(_) => format!("View {}", ts.name.value_lower),
                Named::Table if ts.as_of.is_some() => format!("AsOf {}", ts.name.value_lower),
                Named::Table => return Ok(None),
            },
            Some(Expression::SubquerySource(derived)) => named("Derived", &derived.alias),
            Some(Expression::ValuesSource(values)) => named("Values", &values.alias),
            Some(Expression::FunctionTableSource(function)) => {
                format!("Function {}", function.function.value_lower)
            }
            None => "OneRow".to_string(),
            Some(_) => return Ok(None),
        }))
    }

    /// The plan of `stmt`, which the runner reads over one source, a table
    /// when it asks blocks, or after its WITH, as EXPLAIN shows it, then its
    /// blocks; None for a statement the plan cannot show
    pub(crate) fn explain_over_source(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
    ) -> Option<Vec<String>> {
        let shape = get_classification(stmt);
        let blocks = shape.where_has_subqueries || shape.output_has_subqueries;
        let family = match blocks {
            true => self.prepared_family(stmt, &shape),
            false => self.planned_family(stmt, &shape),
        };
        if family.is_err() || matches!(stmt.table_expr.as_deref(), Some(Expression::JoinSource(_)))
        {
            return None;
        }
        let Some(with) = stmt.with.as_ref() else {
            return self.explain_source(stmt, ctx, &[], blocks);
        };
        if let Some(inlined) = self.try_inline_ctes(stmt, with) {
            return Some(self.explain_lines(&inlined, ctx));
        }
        // Each CTE named before the statement runs, its rows left empty,
        // beside the CTEs of the WITH clauses around it as the run holds them
        let mut registry = super::cte::CteRegistry::within(ctx);
        let mut bodies = Vec::with_capacity(with.ctes.len());
        for cte in &with.ctes {
            if cte.is_recursive {
                return None;
            }
            let ctes = ctx.with_cte_data(registry.data());
            let mut names = self.statement_names(&cte.query, &ctes).ok()?;
            if !cte.column_names.is_empty() {
                if cte.column_names.len() != names.len() {
                    return None;
                }
                names = cte
                    .column_names
                    .iter()
                    .map(|c| c.value.to_string())
                    .collect();
            }
            let body = self.explain_lines(&cte.query, &ctes);
            bodies.push((cte.name.value_lower.clone(), body));
            registry.store(&cte.name.value, names, RowVec::new());
        }
        self.explain_source(stmt, &ctx.with_cte_data(registry.data()), &bodies, blocks)
    }

    /// The plan of `stmt` over its one source, the CTEs of its WITH planned
    /// as `bodies`, prepared as its run prepares it, then, when it asks
    /// `blocks`, those blocks and the CTEs its source line does not show
    fn explain_source(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        bodies: &[(SmartString, Vec<String>)],
        blocks: bool,
    ) -> Option<Vec<String>> {
        let source = match stmt.table_expr.as_deref() {
            Some(Expression::TableSource(ts)) => Some(&ts.name.value_lower),
            _ => None,
        };
        let asked = |prepared: &PreparedSelect, mut lines: Vec<String>| {
            if blocks {
                lines.push("Prepared: yes".to_string());
                let mut listed = Vec::new();
                prepared.blocks.explain("  ", ("", 0), &mut listed);
                if !listed.is_empty() {
                    lines.push("Subqueries:".to_string());
                    lines.extend(listed);
                }
                let mut ctes = bodies
                    .iter()
                    .filter(|(cte, _)| Some(cte) != source)
                    .peekable();
                if ctes.peek().is_some() {
                    lines.push("Ctes:".to_string());
                }
                for (cte, body) in ctes {
                    lines.push(format!("  {cte}"));
                    lines.extend(body.iter().map(|line| format!("    {line}")));
                }
            }
            lines
        };
        // A table read is the planner's own unless a block asks for it
        if let Some(Expression::TableSource(ts)) = stmt.table_expr.as_deref() {
            let name = &ts.name.value_lower;
            if ts.as_of.is_none() && matches!(self.named(ctx, name).ok()?, Named::Table) {
                if !blocks {
                    return None;
                }
                let scope = ts.alias.as_ref().map_or(name, |alias| &alias.value_lower);
                let schema = self.engine.get_table_schema(name).ok()?;
                let columns = schema.column_names_arc();
                let held = || (std::borrow::Cow::Borrowed(&*schema), true);
                let prepared = self
                    .prepared_for(None, stmt, &columns, held, scope, ctx, (false, false))
                    .ok()?;
                let first = prepared.explain(
                    &first_branch_of(stmt),
                    (name, global_registry()),
                    Vec::new(),
                    true,
                )?;
                return Some(asked(
                    &prepared,
                    self.explain_set_operations(stmt, first, ctx),
                ));
            }
        }
        if stmt.distinct || !stmt.distinct_on.is_empty() || !stmt.set_operations.is_empty() {
            return None;
        }
        let inner_ctx = ctx.with_incremented_query_depth();
        let scope = |alias: &Option<Identifier>| {
            alias
                .as_ref()
                .map(|a| a.value_lower.clone())
                .unwrap_or_default()
        };
        let (columns, scope, body) = match stmt.table_expr.as_deref() {
            Some(Expression::TableSource(ts)) => {
                let name = &ts.name.value_lower;
                let scope = ts.alias.as_ref().map_or(name, |a| &a.value_lower).clone();
                match self.named(ctx, name).ok()? {
                    Named::Cte((columns, _)) => {
                        let body = bodies.iter().find(|(cte, _)| cte == name);
                        let body = body.map(|(_, body)| body.clone()).unwrap_or_default();
                        (columns.to_vec(), scope, body)
                    }
                    Named::View(view) => {
                        let names = view_names(self, &view, &inner_ctx, false).ok()?;
                        let plan = self.parse_view_statement(&view.query).ok()?;
                        let Statement::Select(select) = plan.statement.as_ref() else {
                            return None;
                        };
                        let body =
                            self.explain_lines(select, &inner_ctx.with_incremented_view_depth());
                        (names, scope, body)
                    }
                    Named::Table if ts.as_of.is_some() => {
                        let schema = self.engine.get_table_schema(name).ok()?;
                        (schema.column_names_owned().to_vec(), scope, Vec::new())
                    }
                    Named::Table => return None,
                }
            }
            Some(Expression::SubquerySource(derived)) => {
                let names = self.statement_names(&derived.subquery, &inner_ctx).ok()?;
                let body = self.explain_lines(&derived.subquery, &inner_ctx);
                (names, scope(&derived.alias), body)
            }
            Some(Expression::ValuesSource(values)) => (
                Self::values_columns(values),
                scope(&values.alias),
                Vec::new(),
            ),
            Some(Expression::FunctionTableSource(function)) => {
                let name = function.alias.as_ref().unwrap_or(&function.function);
                let columns = Self::tvf_columns(function).ok()?;
                (columns, name.value_lower.clone(), Vec::new())
            }
            None => (Vec::new(), SmartString::new(""), Vec::new()),
            Some(_) => return None,
        };
        let schema = || {
            (
                std::borrow::Cow::Owned(untyped_schema(&scope, &columns)),
                false,
            )
        };
        let prepared = self
            .prepared_for(None, stmt, &columns, schema, &scope, ctx, (false, false))
            .ok()?;
        let lines = prepared.explain(stmt, (&scope, global_registry()), body, false)?;
        Some(asked(&prepared, lines))
    }

    /// The plan of `stmt`, run by a statement over it, as EXPLAIN shows it:
    /// the runner's for a statement over a source, else the general path's,
    /// which runs every other one
    pub(in crate::executor) fn explain_lines(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
    ) -> Vec<String> {
        // A body over a table runs as the planner plans it into its slot,
        // reading no key itself, and one asking blocks as the runner reads it
        let planned = match self.reads_source(stmt, ctx) {
            true => self.explain_over_source(stmt, ctx),
            false => self.explain_planned(stmt, ctx, false).or_else(|| {
                let shape = get_classification(stmt);
                (shape.where_has_subqueries || shape.output_has_subqueries)
                    .then(|| self.explain_over_source(stmt, ctx))
                    .flatten()
            }),
        };
        planned.unwrap_or_else(|| self.general_explain(stmt, ctx))
    }

    /// The general path's EXPLAIN of `stmt`
    fn general_explain(&self, stmt: &SelectStatement, ctx: &ExecutionContext) -> Vec<String> {
        let mut lines = Vec::new();
        self.explain_statement(&Statement::Select(stmt.clone()), &mut lines, 0, ctx);
        lines
    }

    /// The names `stmt`'s rows have, read from the catalog and `ctx`
    /// without running it
    pub(super) fn statement_names(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
    ) -> Result<Vec<String>> {
        self.statement_names_under(stmt, ctx, Vec::new())
    }

    /// [`Self::statement_names`] with the CTEs `ctes` around it in scope
    pub(super) fn statement_names_under(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        ctes: Vec<(SmartString, Vec<String>)>,
    ) -> Result<Vec<String>> {
        Ok(self.statement_walked(stmt, ctx, ctes)?.0)
    }

    /// [`Self::statement_names_under`] with the scope its own FROM gives
    pub(super) fn statement_walked(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        ctes: Vec<(SmartString, Vec<String>)>,
    ) -> Result<(Vec<String>, ScopeTable)> {
        let (_, names, own) = StatementWalk {
            executor: self,
            ctx,
            on: &mut |_| Ok(None),
            runs: false,
            visible: Vec::new(),
            ctes,
        }
        .statement(stmt, &[], 0, Check::Off)?;
        Ok((names, own))
    }

    /// The tables `select` reads, unknown when one of them is a view or it
    /// reads anything else
    pub(super) fn read_tables(&self, select: &SelectStatement) -> Option<Vec<SmartString>> {
        subquery_cache_tables(select)
            .filter(|tables| {
                tables
                    .iter()
                    .all(|table| matches!(self.engine.get_view_lowercase(table), Ok(None)))
            })
            .map(|tables| {
                tables
                    .iter()
                    .map(|table| SmartString::from(&**table))
                    .collect()
            })
    }

    /// The columns and rows of `run`'s statement as `ctx` reads them
    fn statement_rows(
        &self,
        run: &StatementRun,
        ctx: &ExecutionContext,
    ) -> Result<(Vec<String>, RowVec)> {
        // Read whole below
        let result = self.execute_source_statement(
            &run.statement,
            ctx,
            Some(&run.classification),
            Some(&run.compiled),
            super::query::CacheReadAhead::Whole,
        )?;
        let columns = result.columns().to_vec();
        Ok((
            columns,
            Self::materialize_result(result, ctx.deadline_of_call())?,
        ))
    }

    /// Whether a source read when a call first needs it is the one the plan
    /// named its columns for; a view's query may have changed since
    pub(super) fn source_holds(&self, source: &BlockSource) -> Result<bool> {
        Ok(match source {
            BlockSource::View(name, query) => self
                .engine
                .get_view_lowercase(name)?
                .is_some_and(|view| view.query == *query),
            _ => true,
        })
    }

    /// A block source's rows for this run, as `ctx` reads them; None when
    /// they no longer have the columns `schema` was prepared with
    pub(super) fn source_rows(
        &self,
        source: &BlockSource,
        schema: &Schema,
        ctx: &ExecutionContext,
    ) -> Result<Option<SourceRows>> {
        let fits = |columns: &[String]| source_fits(columns, schema);
        let (columns, rows) = match source {
            BlockSource::Cte(name) => {
                let (columns, rows) = ctx
                    .get_cte_by_lower(name)
                    .ok_or_else(|| Error::TableOrViewNotFound(name.to_string()))?;
                return Ok(fits(columns).then(|| CompactArc::clone(rows)));
            }
            BlockSource::View(name, ..) => {
                let Some(view) = self.engine.get_view_lowercase(name)? else {
                    return Ok(None);
                };
                let result = self.execute_view_body(&view, ctx)?;
                let columns = result.columns().to_vec();
                (
                    columns,
                    Self::materialize_result(result, ctx.deadline_of_call())?,
                )
            }
            BlockSource::Derived(run, ..) => self.statement_rows(run, ctx)?,
            BlockSource::AsOf(source) => {
                let asks = SourceAsks {
                    scope: &source.scope,
                    where_: source.where_.as_ref(),
                    reads: (source.needed.as_deref())
                        .map_or(ColumnsRead::Every, ColumnsRead::Marked),
                    aggregate: false,
                };
                let (columns, answer) = self.as_of_rows(&source.table, &source.as_of, asks, ctx)?;
                match answer {
                    AsOfAnswer::Rows(rows, _) => (columns, rows),
                    AsOfAnswer::Groups(_) => return Err(Error::internal("a block asked for rows")),
                }
            }
            BlockSource::Values(values, programs) => {
                let programs = programs.as_ref().map_err(Clone::clone)?;
                let empty = Row::new();
                let exec = super::aggregation::slot_context(&empty, ctx);
                let mut vm = ExprVM::new();
                let mut rows = RowVec::with_capacity(programs.len());
                for (id, row) in (0i64..).zip(programs) {
                    let values = row.iter().map(|program| vm.execute(program, &exec));
                    rows.push((id, Row::from_values(values.collect::<Result<_>>()?)));
                }
                (Self::values_columns(values), rows)
            }
            BlockSource::Function(function, range) => {
                let (mut rows, columns) =
                    self.tvf_rows(function, None, range.as_deref(), None, ctx)?;
                let rows = result_rows(&mut *rows).collect::<Result<RowVec>>()?;
                (columns, rows)
            }
        };
        Ok(fits(&columns).then(|| CompactArc::new(rows.into_vec())))
    }

    /// `name` as this statement reads it: through `through`, the statement's
    /// own transaction, else the explicit transaction, else the statement's
    /// snapshot, each at the statement's view
    pub(crate) fn prepared_table(
        &self,
        name: &str,
        ctx: &ExecutionContext,
        through: Option<&dyn Transaction>,
    ) -> Result<Box<dyn Table>> {
        use crate::storage::traits::transaction::StatementTable;
        let table = match through {
            Some(tx) => tx.get_read_table_at(name, ctx.statement_view(), ctx.table_use()),
            None => {
                let active = self.active_transaction.lock();
                match active.as_ref() {
                    Some(tx) => tx.transaction.get_read_table_at(
                        name,
                        ctx.statement_view(),
                        ctx.table_use(),
                    ),
                    None => {
                        drop(active);
                        ctx.statement_snapshot()
                            .ok_or_else(|| {
                                Error::internal("a prepared statement reads without a snapshot")
                            })?
                            .statement_table_at(name, ctx.statement_view())
                    }
                }
            }
        };
        let table = table.map_err(|e| match e {
            Error::TableNotFound(_) => Error::TableOrViewNotFound(name.to_string()),
            other => other,
        })?;
        #[cfg(feature = "test-failpoints")]
        crate::executor::failpoints::select_table_opened();
        Ok(table)
    }

    /// The plan's prepared statement, prepared now over the source `schema`
    /// gives, with whether it is a stored table's, when the plan holds none
    /// for this schema, these `columns` and
    /// this parameter count; a view only its run names runs when it `runs`
    #[allow(clippy::too_many_arguments)]
    fn prepared_for<'s>(
        &self,
        compiled: Option<&RwLock<CompiledExecution>>,
        stmt: &SelectStatement,
        columns: &[String],
        schema: impl FnOnce() -> (std::borrow::Cow<'s, Schema>, bool),
        scope_name: &SmartString,
        ctx: &ExecutionContext,
        (fresh, runs): (bool, bool),
    ) -> Result<Arc<PreparedSelect>> {
        let epoch = self.engine.schema_epoch();
        let fits = |p: &PreparedSelect| {
            p.validity.holds(&*self.engine, epoch)
                && p.cte_scope.holds(ctx)
                && p.blocks.param_count == ctx.params().len()
                && (std::ptr::eq(p.columns.as_slice(), columns) || p.columns.as_slice() == columns)
        };
        if let Some(slot) = compiled.filter(|_| !fresh) {
            {
                let guard = slot.read();
                let held = match &*guard {
                    CompiledExecution::PreparedSelect(p) => Some(p),
                    _ => None,
                };
                if let Some(p) = held.filter(|p| fits(p)) {
                    return Ok(Arc::clone(p));
                }
            }
        }
        let (branch, keyed_branch) = prepared_branch(stmt);
        let stmt = &*branch;
        let (schema, stored) = schema();
        let prepared = Arc::new(PreparedSelect::prepare(
            self,
            ctx,
            stmt,
            (&schema, stored),
            scope_name,
            ctx.params().len(),
            (epoch, runs),
            keyed_branch,
        )?);
        #[cfg(feature = "test-failpoints")]
        crate::executor::failpoints::prepared_select_built();
        if let Some(slot) = compiled {
            {
                let mut guard = slot.write();
                // A key read's plan is the planner's to replace
                let open = match &*guard {
                    CompiledExecution::Unknown | CompiledExecution::NotOptimizable(_) => true,
                    CompiledExecution::PreparedSelect(p) => p.key_read().is_none(),
                    _ => false,
                };
                if open {
                    *guard = CompiledExecution::PreparedSelect(Arc::clone(&prepared));
                }
            }
        }
        Ok(prepared)
    }

    /// Whether the plan holds a statement prepared for the current schema,
    /// which puts the statement in the family without classifying it again
    pub(crate) fn holds_prepared_select(
        &self,
        compiled: Option<&RwLock<CompiledExecution>>,
        ctx: &ExecutionContext,
    ) -> bool {
        compiled.map(|slot| slot.read()).is_some_and(|guard| {
            let CompiledExecution::PreparedSelect(p) = &*guard else {
                return false;
            };
            p.validity.holds(&*self.engine, self.engine.schema_epoch())
                && p.cte_scope.holds(ctx)
                && p.blocks.param_count == ctx.params().len()
        })
    }

    /// Whether the plan holds a DML statement prepared for the current
    /// schema, which puts it in the family without walking it again
    pub(crate) fn holds_prepared_dml(
        &self,
        compiled: Option<&RwLock<CompiledExecution>>,
        ctx: &ExecutionContext,
    ) -> bool {
        compiled
            .map(|slot| slot.read())
            .is_some_and(|guard| match &*guard {
                CompiledExecution::PreparedDml(p) => {
                    p.validity.holds(&*self.engine, self.engine.schema_epoch())
                        && p.cte_scope.holds(ctx)
                        && p.blocks.param_count == ctx.params().len()
                }
                _ => false,
            })
    }

    /// Whether an UPDATE's or DELETE's WHERE and SET values run prepared:
    /// every form in them is the family's
    pub(crate) fn dml_family<'e>(
        &self,
        where_clause: Option<&'e Expression>,
        sets: impl IntoIterator<Item = &'e Expression>,
    ) -> std::result::Result<(), OutOfFamily> {
        let family = Family {
            executor: self,
            blocks: RefCell::new(SmallVec::new()),
        };
        for expr in where_clause.into_iter().chain(sets) {
            family.expression(expr, 1, Site::Subqueries, &mut false)?;
        }
        family.catalog()
    }

    /// The read a run of the family decides for an UPDATE or DELETE of
    /// `table`, scoped `scope_name`, under its own `with`, whose WHERE is
    /// `where_clause` and whose SET and RETURNING values are `others`, with
    /// the table's name: no choice when each run decides it over its sets;
    /// None outside the family. Neither a CTE nor a view runs for it
    pub(crate) fn prepared_dml_read<'e>(
        &self,
        ctx: &ExecutionContext,
        (table, scope_name, with): (&str, &str, Option<&WithClause>),
        where_clause: &'e Expression,
        others: impl IntoIterator<Item = &'e Expression>,
    ) -> Option<(String, Option<ScanChoice>)> {
        self.dml_family(Some(where_clause), others).ok()?;
        let store = self.engine.get_version_store(table).ok()?;
        let schema = store.schema();
        let with_ctes;
        let ctx = match with {
            Some(with) => {
                let named = self.named_ctes(with, None).ok()?;
                with_ctes = ctx.with_cte_data(Arc::clone(named.cte_data()?));
                &with_ctes
            }
            None => ctx,
        };
        let prepared = PreparedDml::prepare(
            self,
            ctx,
            &schema,
            &SmartString::from(scope_name),
            Some(where_clause),
            &[],
            &[] as &[Vec<Expression>],
            None,
            None,
            (ctx.params().len(), self.engine.schema_epoch(), false),
        )
        .ok()?;
        Some((schema.table_name.clone(), prepared.scan))
    }

    /// The prepared UPDATE, DELETE or INSERT `slot` holds when it fits this
    /// run: the schema and columns it was prepared for, its CTEs and its
    /// parameter count. Holding one is what makes the statement one of the
    /// prepared family
    pub(crate) fn held_prepared_dml(
        &self,
        slot: &RwLock<CompiledExecution>,
        schema: &Schema,
        conflict: Option<&ConflictSites<'_>>,
        returning: Option<&ReturningSites<'_>>,
        ctx: &ExecutionContext,
    ) -> Option<Arc<PreparedDml>> {
        let same = |held: &CompactArc<Vec<String>>, now: &Schema| {
            let now = now.column_names_arc();
            CompactArc::ptr_eq(held, &now) || *held == now
        };
        let fits = |p: &PreparedDml| {
            p.validity.holds(&*self.engine, self.engine.schema_epoch())
                && p.cte_scope.holds(ctx)
                && p.blocks.param_count == ctx.params().len()
                && same(&p.columns, schema)
                && match (&p.conflict, conflict) {
                    (Some(held), Some(now)) => same(&held.columns, now.schema),
                    (None, None) => true,
                    _ => false,
                }
                && match (&p.returning, returning) {
                    (Some(held), Some(now)) => same(&held.columns, now.schema),
                    (None, None) => true,
                    _ => false,
                }
        };
        let guard = slot.read();
        match &*guard {
            CompiledExecution::PreparedDml(p) if fits(p) => Some(Arc::clone(p)),
            CompiledExecution::Insert(insert) => {
                insert.prepared.as_ref().filter(|p| fits(p)).cloned()
            }
            _ => None,
        }
    }

    /// The plan's prepared UPDATE, DELETE or INSERT over a target of
    /// `schema`, named `scope_name`, with its blocks' tables open, through
    /// the statement's own transaction `through` when given; prepared now
    /// when the plan holds none for this schema, these columns and this
    /// parameter count; a compiled INSERT keeps it beside its own parts.
    /// `held` is what [`Self::held_prepared_dml`] found for this run already
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_prepared_dml(
        &self,
        compiled: Option<&RwLock<CompiledExecution>>,
        mut held: Option<Arc<PreparedDml>>,
        schema: &Schema,
        scope_name: &SmartString,
        where_clause: Option<&Expression>,
        sets: &[(usize, &Expression)],
        values: &[impl AsRef<[Expression]>],
        conflict: Option<&ConflictSites<'_>>,
        returning: Option<&ReturningSites<'_>>,
        through: Option<&dyn Transaction>,
        ctx: &ExecutionContext,
    ) -> Result<(Arc<PreparedDml>, DmlTables)> {
        let epoch = self.engine.schema_epoch();
        // The blocks open before the statement's first write and read the
        // transaction's rows as they stood then; a read inside a block keeps its cut
        let cut = match ctx.table_use() {
            TableUse::ReadAsFound(cut) => cut,
            _ => crate::storage::mvcc::last_write_order(),
        };
        // A column change between taking the plan and opening a block's
        // table prepares again, against the table as it now is
        let mut fresh = false;
        loop {
            let held = match fresh {
                true => None,
                false => held.take().or_else(|| {
                    compiled.and_then(|slot| {
                        self.held_prepared_dml(slot, schema, conflict, returning, ctx)
                    })
                }),
            };
            let prepared = match held {
                Some(prepared) => prepared,
                None => {
                    let prepared = Arc::new(PreparedDml::prepare(
                        self,
                        ctx,
                        schema,
                        scope_name,
                        where_clause,
                        sets,
                        values,
                        conflict,
                        returning,
                        (ctx.params().len(), epoch, true),
                    )?);
                    #[cfg(feature = "test-failpoints")]
                    crate::executor::failpoints::prepared_dml_was_built();
                    if let Some(mut guard) = compiled.map(|slot| slot.write()) {
                        match &mut *guard {
                            CompiledExecution::Insert(insert) => {
                                insert.prepared = Some(Arc::clone(&prepared));
                            }
                            CompiledExecution::Unknown
                            | CompiledExecution::NotOptimizable(_)
                            | CompiledExecution::PreparedDml(_) => {
                                *guard = CompiledExecution::PreparedDml(Arc::clone(&prepared));
                            }
                            _ => {}
                        }
                    }
                    prepared
                }
            };
            // Without a block the statement reads no table beside its target
            if prepared.blocks.subqueries.is_empty() {
                let tables = DmlTables {
                    tables: BlockTables::default(),
                    inner_ctx: None,
                };
                return Ok((prepared, tables));
            }
            let inner_ctx = ctx
                .with_incremented_query_depth()
                .with_table_use(TableUse::ReadAsFound(cut));
            if let Some(tables) =
                PreparedRunner::open_tables(self, &prepared.blocks, &inner_ctx, through)?
            {
                let inner_ctx = Some(inner_ctx);
                return Ok((prepared, DmlTables { tables, inner_ctx }));
            }
            if fresh {
                return Err(Error::internal(
                    "a table's columns changed while the statement prepared",
                ));
            }
            fresh = true;
        }
    }

    /// What `stmt` reads its rows from, and the name its scope bears: None
    /// for a base table, left closed; else a CTE's rows, a VALUES list, a
    /// view's or a derived table's rows as its query streams them, a derived
    /// table under its own plan in `plan`, a table function's rows read once,
    /// or without FROM the one row without columns.
    /// A table function generates at most `first` rows when the caller
    /// needs no more; a derived table reads its answer ahead for the
    /// semantic cache only when the caller reads `whole` the rows
    pub(super) fn read_source<'s>(
        &self,
        stmt: &'s SelectStatement,
        plan: Option<&NestedPlan>,
        ctx: &'s ExecutionContext,
        inner_ctx: &ExecutionContext,
        (first, whole): (Option<usize>, bool),
    ) -> Result<OpenedSource<'s>> {
        let named = |alias: &'s Option<Identifier>| alias.as_ref().map(|alias| &alias.value_lower);
        let mut pruned = None;
        let (source, scope_name) = match stmt.table_expr.as_deref() {
            Some(Expression::TableSource(ts)) => {
                let name = &ts.name.value_lower;
                let scope = ts.alias.as_ref().map_or(name, |alias| &alias.value_lower);
                let source = match (self.named(ctx, name)?, &ts.as_of) {
                    (Named::Cte(_) | Named::View(_), Some(_)) => {
                        return Err(Self::as_of_not_a_table(name))
                    }
                    (Named::Cte(cte), None) => Some(StatementSource::Cte(cte)),
                    (Named::View(view), None) => {
                        let result = self.execute_view_body(&view, inner_ctx)?;
                        Some(StatementSource::Stream(result.columns().to_vec(), result))
                    }
                    (Named::Table, Some(as_of)) => {
                        let asks = SourceAsks {
                            scope,
                            where_: stmt.where_clause.as_deref(),
                            reads: ColumnsRead::Of(stmt),
                            aggregate: whole && ctx.query_depth == 0,
                        };
                        let (columns, answer) = self.as_of_rows(name, as_of, asks, ctx)?;
                        Some(match answer {
                            AsOfAnswer::Rows(rows, answers_order) => {
                                StatementSource::Rows(columns, rows, answers_order)
                            }
                            AsOfAnswer::Groups(groups) => {
                                StatementSource::AsOfGroups(columns, groups)
                            }
                        })
                    }
                    (Named::Table, None) => None,
                };
                (source, Some(scope))
            }
            Some(Expression::SubquerySource(ss)) => {
                let plan = plan.and_then(|plan| plan.from(stmt));
                let registry = global_registry();
                if whole && PreparedSelect::constant_where(stmt, registry) {
                    pruned = stmt
                        .where_clause
                        .as_deref()
                        .map(|w| true_for_no_row(w, ctx, registry));
                }
                let result =
                    self.execute_derived(ss, inner_ctx, plan, whole && pruned != Some(true))?;
                let columns = result.columns().to_vec();
                (
                    Some(StatementSource::Stream(columns, result)),
                    named(&ss.alias),
                )
            }
            Some(Expression::ValuesSource(values)) => (
                Some(StatementSource::Values(
                    Self::values_columns(values),
                    values,
                )),
                named(&values.alias),
            ),
            Some(Expression::FunctionTableSource(function)) => {
                let scope = function
                    .alias
                    .as_ref()
                    .map_or(&function.function.value_lower, |alias| &alias.value_lower);
                if source_values(stmt.table_expr.as_deref()).is_some() {
                    let columns = Self::tvf_columns(function)?;
                    (
                        Some(StatementSource::Function(columns, function)),
                        Some(scope),
                    )
                } else {
                    let (rows, columns) =
                        self.tvf_rows(function, None, stmt.where_clause.as_deref(), first, ctx)?;
                    (Some(StatementSource::Stream(columns, rows)), Some(scope))
                }
            }
            None => {
                let mut row = RowVec::with_capacity(1);
                row.push((0, Row::new()));
                (Some(StatementSource::Rows(Vec::new(), row, false)), None)
            }
            _ => return Err(Error::internal("a prepared statement without one table")),
        };
        Ok(OpenedSource {
            source,
            scope_name,
            pruned,
        })
    }

    /// The output rows a DISTINCT keeps of `scan`, each projected as it
    /// passes `bound` and held only when its values are new, `wanted` of
    /// them at most: the scan's rows are read in place, as the general
    /// path's stream reads them
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn distinct_scan(
        &self,
        mut scan: Box<dyn Scanner>,
        mut bound: Option<Bound>,
        runner: &PreparedRunner<'_>,
        projection: &PreparedProjection,
        mut distinct: DistinctRows,
        wanted: Option<usize>,
        ctx: &ExecutionContext,
    ) -> Result<RowVec> {
        super::result::DistinctPath::Scan.taken();
        let (mut vm, mut filter_vm) = (ExprVM::new(), ExprVM::new());
        let (mut values, mut kept) = (Vec::new(), RowVec::new());
        let mut outputs = projection.unbound();
        while scan.next() {
            ctx.charge(DeadlineSite::Scan, 1)?;
            let row = scan.row();
            if let Some(bound) = &mut bound
                && !runner.bound_matches(&mut filter_vm, bound, row)?
            {
                continue;
            }
            // A row that is its own output is copied only when new
            let out = if projection.whole_row {
                if !distinct.is_new(row) {
                    continue;
                }
                row.clone()
            } else {
                let out = projection.project_into::<false>(
                    &mut vm,
                    row,
                    runner,
                    &[],
                    &mut outputs,
                    values,
                    0,
                )?;
                if !distinct.is_new(&out) {
                    values = out.into_values();
                    values.clear();
                    continue;
                }
                values = Vec::new();
                out
            };
            kept.push((kept.len() as i64, out));
            if wanted.is_some_and(|wanted| kept.len() >= wanted) {
                break;
            }
        }
        if let Some(err) = scan.err() {
            return Err(err.clone());
        }
        ctx.check_deadline()?;
        Ok(kept)
    }

    /// The first of `rows` that pass a flowing read's WHERE `bound`, judged
    /// in the call while it asks `runner` a set: up to the row that has the
    /// last set read, and what follows them. Of a `distinct` read, the rows
    /// whose output is new, which is their `columns` or all of the row, as
    /// many as `wanted` at most. An error of a row's own comes after the rows
    /// before it; one that ends the statement or has it run again is
    /// returned here
    fn flowing_front(
        rows: &mut dyn QueryResult,
        (runner, bound): (&PreparedRunner<'_>, &mut Bound),
        columns: Option<&[usize]>,
        mut distinct: Option<&mut DistinctRows>,
        wanted: Option<usize>,
    ) -> Result<(RowVec, After)> {
        let mut vm = ExprVM::new();
        let mut front = RowVec::new();
        while bound.asks_the_run() {
            if !rows.next() {
                return match rows.last_error() {
                    Some(error) => Err(error),
                    None => Ok((front, After::Nothing)),
                };
            }
            let row = rows.row();
            match runner.matches(&mut vm, &bound.program, row) {
                Ok(passes) => {
                    let new = passes
                        && match (&mut distinct, columns) {
                            (None, _) => true,
                            (Some(seen), None) => seen.is_new(row),
                            (Some(seen), Some(columns)) => {
                                seen.are_new(columns.iter().map(|&column| &row[column]))
                            }
                        };
                    if new {
                        front.push((0, rows.take_row()));
                    }
                }
                Err(error) if matches!(error, Error::QueryCancelled) || error.is_retryable() => {
                    return Err(error)
                }
                Err(error) => return Ok((front, After::Error(error))),
            }
            if wanted.is_some_and(|wanted| front.len() >= wanted) {
                return Ok((front, After::Nothing));
            }
            runner.rebound(bound);
        }
        Ok((front, After::Rest))
    }

    /// The `rows` of a flowing read that pass its WHERE `bound`: those
    /// [`Self::flowing_front`] judged in the call when it asks `runner` a
    /// set, then the rest as they are read; and how many come from the call,
    /// which `distinct` has told apart. The rows of a statement `late` names
    /// are all judged as they are read, each set read when one needs it
    #[inline(never)]
    fn flowing_filter(
        mut rows: Box<dyn QueryResult>,
        (runner, mut bound): (&PreparedRunner<'_>, Bound),
        projection: &PreparedProjection,
        distinct: Option<&mut DistinctRows>,
        wanted: Option<usize>,
        (ctx, late): (&ExecutionContext, Option<&Arc<PreparedSelect>>),
    ) -> Result<(Box<dyn QueryResult>, usize)> {
        let late = late
            .filter(|_| bound.asks_the_run())
            .and_then(|prepared| LateSets::of(runner, prepared, &bound.program, ctx));
        let front = match bound.asks_the_run() && late.is_none() {
            true => {
                let run = (runner, &mut bound);
                // The output of a statement that asks a set flows only as
                // columns of the row or as the whole of it
                let columns = projection.columns.as_deref();
                let columns = columns.filter(|_| !projection.whole_row);
                let front = Self::flowing_front(&mut *rows, run, columns, distinct, wanted)?;
                Some(front)
            }
            false => None,
        };
        let known = front.as_ref().map_or(0, |(front, _)| front.len());
        let filtered = |rows: Box<dyn QueryResult>| {
            let mut filter = RowFilter::from_program(bound.program).with_context(ctx);
            // The values the run computed once sit past the statement's own
            if runner.base.len() > ctx.params().len() {
                filter = filter.with_params(CompactArc::new(runner.base.clone()));
            }
            FilteredResult::from_filter(rows, filter)
        };
        let names = |rows: &dyn QueryResult| {
            let shared = rows.columns_arc();
            shared.unwrap_or_else(|| CompactArc::new(rows.columns().to_vec()))
        };
        let rows: Box<dyn QueryResult> = match front {
            None => match late {
                Some(late) => Box::new(filtered(rows).asking(late)),
                None => Box::new(filtered(rows)),
            },
            Some((front, After::Rest)) => Box::new(filtered(rows).after(front, None)),
            Some((front, After::Nothing)) => {
                Box::new(ExecutorResult::with_arc_columns(names(&*rows), front))
            }
            Some((front, After::Error(error))) => {
                let none = ExecutorResult::with_arc_columns(names(&*rows), RowVec::new());
                Box::new(filtered(Box::new(none)).after(front, Some(error)))
            }
        };
        Ok((rows, known))
    }

    /// The rows of the grouped statement `held` over its `table`, the run
    /// `run` answering its blocks: its groups, as many as `bound` when it is
    /// a set operation's branch, and their windows as a prepared statement's,
    /// or its windows over the rows the WHERE passes
    pub(crate) fn grouped_table(
        &self,
        (held, bound): (&PreparedGrouped, BranchBound),
        run: &PreparedRunner<'_>,
        table: &dyn Table,
        ctx: &ExecutionContext,
    ) -> Result<WindowOutput> {
        let prepared = held
            .rows_read()
            .ok_or_else(|| Error::internal("a grouped statement without its table's read"))?;
        let stmt = &*bounded_branch(&held.stmt, bound);
        if !held.windows_alone() {
            return self.prepared_aggregate(stmt, ctx, (run, prepared), table);
        }
        let names = read_names(table.schema(), prepared.where_.widen);
        let plan = held.window.as_ref().filter(|_| bound.is_none());
        match self.window_table_rows(stmt, ctx, (run, prepared), table, (&names, plan))? {
            WindowRows::Answer(result) => Ok((result, None)),
            WindowRows::Rows(rows, sorted, grouped) => {
                let order = (sorted, grouped);
                self.grouped_windows((held, bound), run, (&rows, &names), order, ctx)
            }
        }
    }

    /// The windows the grouped statement `held` computes over `rows` of
    /// `columns` without grouping them, read in the order `order` says, the
    /// run `run` answering its blocks: by the plan it holds, else one made now
    /// over the branch `bound` gives a set operation's first branch
    fn grouped_windows(
        &self,
        (held, bound): (&PreparedGrouped, BranchBound),
        run: &PreparedRunner<'_>,
        rows: (&[(i64, Row)], &[String]),
        order: (Option<WindowPreSortedState>, Option<WindowPreGroupedState>),
        ctx: &ExecutionContext,
    ) -> Result<WindowOutput> {
        match (&held.window, bound) {
            (Some(plan), None) => self.window_by_plan(plan, ctx, rows, order, Some(run)),
            _ => {
                let stmt = &*bounded_branch(&held.stmt, bound);
                let run = (Some(run as &dyn SubqueryExecutor), Some(&held.windows));
                self.window_over(stmt, ctx, rows, order, run)
            }
        }
    }

    /// The rows of the grouped statement `held` over the rows of the source
    /// `grouped` read, the run `run` answering its blocks: its groups, as
    /// many as `bound` when it is a set operation's branch, and their windows
    /// as a prepared statement's, or its windows over every row the WHERE
    /// passes; with the source's columns. None over a table
    pub(crate) fn grouped_over_source(
        &self,
        (held, bound): (&PreparedGrouped, BranchBound),
        run: &PreparedRunner<'_>,
        grouped: GroupedRun<'_>,
        ctx: &ExecutionContext,
    ) -> Result<Option<(WindowOutput, CompactArc<Vec<String>>)>> {
        let Some((source, _)) = grouped.source else {
            return Ok(None);
        };
        let mut prepared = held
            .rows_read()
            .ok_or_else(|| Error::internal("a grouped statement without its source's read"))?;
        prepared.pruned = grouped.pruned;
        if source.columns().is_none() {
            return Err(Error::internal(
                "a grouped statement read its table as rows",
            ));
        }
        let stmt = &*bounded_branch(&held.stmt, bound);
        // A table function reads its rows once the blocks answer its arguments
        let source = match (source, held.source_values.as_deref()) {
            (StatementSource::Function(names, function), Some([arguments])) => {
                let where_clause = stmt.where_clause.as_deref();
                let rows = run.function_rows(function, arguments, where_clause, None, ctx)?;
                StatementSource::Stream(names, rows)
            }
            (StatementSource::Function(..), _) => {
                return Err(Error::internal(
                    "a table function read before its blocks answered its arguments",
                ))
            }
            (source, _) => source,
        };
        if held.windows_alone() {
            let (names, rows) = self.window_source_rows(stmt, ctx, (run, prepared), source)?;
            let held_run = (held, bound);
            let output = self.grouped_windows(held_run, run, (&rows, &names), (None, None), ctx)?;
            return Ok(Some((output, names)));
        }
        let columns = CompactArc::new(source.columns().unwrap_or_default().to_vec());
        let output = self.source_aggregate(stmt, ctx, (run, prepared), source, &columns)?;
        Ok(Some((output, columns)))
    }

    /// The rows of the grouped statement `held` over a join's rows of
    /// `columns`, which its WHERE has passed, held or read as they come in
    /// `input`, the run `run` answering its blocks: its groups, as many as
    /// `bound` when it is a set operation's branch, and their windows, or its
    /// windows over the rows, which holds them
    pub(in crate::executor) fn grouped_rows(
        &self,
        (held, bound): (&PreparedGrouped, BranchBound),
        run: &PreparedRunner<'_>,
        input: FeedInput<'_, impl RowSource>,
        columns: &[String],
        ctx: &ExecutionContext,
    ) -> Result<WindowOutput> {
        if held.windows_alone() {
            let order = (None, None);
            return match input {
                FeedInput::Rows(rows) => {
                    self.grouped_windows((held, bound), run, (rows, columns), order, ctx)
                }
                FeedInput::Each(source, _) => {
                    let rows = source.held()?;
                    self.grouped_windows((held, bound), run, (&rows, columns), order, ctx)
                }
            };
        }
        let stmt = &*bounded_branch(&held.stmt, bound);
        let aggregations = &*self.prepared_calls(held.calls.as_ref(), (ctx, run))?;
        let windows = held.classification.has_window_functions;
        let calls = (
            aggregations,
            Some(run as &dyn SubqueryExecutor),
            Some(&held.feed),
            held.calls.as_ref(),
        );
        let windows = (windows, Some(&held.windows));
        self.grouped_answer(windows, stmt, calls, ctx, input, columns)
    }

    /// The columns of `source` and every row of it the read passes, held for
    /// the window step: without a WHERE, the rows a source holds or streams
    /// as they are
    fn window_source_rows(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        (runner, prepared): (&PreparedRunner<'_>, RowsRead<'_>),
        source: StatementSource<'_>,
    ) -> Result<(CompactArc<Vec<String>>, RowVec)> {
        match source {
            StatementSource::Rows(columns, rows, _) if prepared.where_.conjuncts == 0 => {
                Ok((CompactArc::new(columns), rows))
            }
            StatementSource::Stream(columns, mut result) if prepared.where_.conjuncts == 0 => {
                let rows = result_rows(&mut *result).collect::<Result<RowVec>>()?;
                Ok((CompactArc::new(columns), rows))
            }
            source => {
                let names = CompactArc::new(source.columns().unwrap_or_default().to_vec());
                let mut rows = RowVec::new();
                if !prepared.keeps_no_row(stmt, ctx, global_registry()) {
                    let keep = |id: i64, _: u64, row: Row| {
                        rows.push((id, row));
                        true
                    };
                    let take = (None, Take::Collected);
                    match self.source_read((runner, prepared), stmt, source, ctx, take, keep)? {
                        SourceRead::Passing(Passing::Pruned | Passing::Read) => {}
                        SourceRead::Passing(Passing::Answers(answers)) => rows = answers,
                        SourceRead::Passing(Passing::Scan(scan)) => {
                            rows = runner.drain(scan, None)?
                        }
                        SourceRead::Passing(Passing::Filtered(scan, bound)) => {
                            rows = runner.drain(scan, Some(bound))?
                        }
                        SourceRead::Stream(result, bound) => {
                            rows = runner.drain(Box::new(SourceScanner::new(result)), bound)?
                        }
                    }
                }
                Ok((names, rows))
            }
        }
    }

    /// The rows of `stmt`, which aggregates the rows of `table`: its one row
    /// or its groups from where the plan's rule says, else from every row
    /// the WHERE passes fed to the calls; its windows over them
    fn prepared_aggregate(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        (runner, prepared): (&PreparedRunner<'_>, RowsRead<'_>),
        table: &dyn Table,
    ) -> Result<WindowOutput> {
        let aggregations = &*self.prepared_calls(prepared.calls, (ctx, runner))?;
        let windows = (prepared.windowed, prepared.windows);
        let blocks = prepared.blocks.then_some(runner as &dyn SubqueryExecutor);
        let widen = prepared.where_.widen;
        // A WHERE value that failed in this run is the rows' to raise, as
        // the scan does, which no table read pushes down
        let table_reads = !widen && runner.slot_failures().is_empty();
        if QueryClassification::groups(stmt) || windows.0 {
            let columns = read_names(table.schema(), widen);
            if let Some(read) = prepared
                .read
                .and_then(Read::grouped)
                .filter(|_| table_reads)
            {
                let run = (ctx, blocks, prepared.calls, &prepared.where_.held);
                if let Some(result) =
                    self.grouped_aggregate(table, stmt, aggregations, read, run, &columns)?
                {
                    return Ok((result, None));
                }
            }
            let calls = (aggregations, blocks, prepared.feed, prepared.calls);
            return self.table_input(stmt, ctx, (runner, prepared), table, |input| {
                self.grouped_answer(windows, stmt, calls, ctx, input, &columns)
            });
        }
        let source = prepared
            .read
            .and_then(Read::aggregated)
            .filter(|_| table_reads);
        let source = source.unwrap_or(GlobalSource::Scan);
        let pushed = match source {
            GlobalSource::StorageFiltered => {
                Self::pushed_where(stmt, table.schema(), ctx, Some(&prepared.where_.held))
            }
            _ => None,
        };
        let scan = || {
            let columns = read_names(table.schema(), widen);
            let places = prepared.calls.map(|calls| calls.places(&columns));
            let read = (&columns[..], places.as_deref().map(|places| &places.map));
            self.table_input(stmt, ctx, (runner, prepared), table, |input| {
                self.global_row(aggregations, read, ctx, (blocks, prepared.feed), input)
                    .map(Some)
            })
        };
        let source = (source, pushed.as_deref());
        let calls = (aggregations, source);
        let held = (blocks, prepared.calls);
        let result = self.global_answer(table, stmt, calls, ctx, held, scan)?;
        let result = result
            .ok_or_else(|| Error::internal("an aggregate whose rows were read without a row"))?;
        Ok((result, None))
    }

    /// The rows of `table`, of `names`, the window functions of `stmt`
    /// compute over: through the plan's index read, every row without a
    /// WHERE, else every row the WHERE passes; or the index read's answer
    fn window_table_rows(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        (runner, prepared): (&PreparedRunner<'_>, RowsRead<'_>),
        table: &dyn Table,
        (names, plan): (&[String], Option<&super::window::WindowPlan<'_>>),
    ) -> Result<WindowRows> {
        let keeps_none = prepared.keeps_no_row(stmt, ctx, global_registry());
        let widen = prepared.where_.widen;
        let indexed = match prepared.read.and_then(Read::window) {
            Some(read) if !keeps_none && !widen => {
                let read_columns = (names, prepared.where_.needed.as_deref());
                self.read_window_rows(
                    read,
                    (stmt, plan, prepared.windows),
                    ctx,
                    table,
                    read_columns,
                )?
            }
            _ => None,
        };
        if let Some(rows) = indexed {
            return Ok(rows);
        }
        // Without a WHERE the table hands over every row at once, unless
        // its scan leaves the columns the statement does not read out
        let narrowed = prepared.where_.needed.is_some() && table.narrows_scans();
        if prepared.where_.conjuncts == 0 && !widen && !narrowed {
            let rows = table.collect_access_rows(ScanAccess::Seq, None, ctx.deadline_of_call())?;
            return Ok(WindowRows::Rows(rows, None, None));
        }
        let mut rows = RowVec::new();
        if !keeps_none {
            let keep = |id: i64, _: u64, row: Row| {
                rows.push((id, row));
                true
            };
            let read = (prepared.where_, prepared.scan());
            let take = (Take::Collected, false);
            match runner.passing_rows(read, None, table, ctx, None, take, keep)? {
                Passing::Pruned | Passing::Read => {}
                Passing::Answers(answers) => rows = answers,
                Passing::Scan(scan) => rows = runner.drain(scan, None)?,
                Passing::Filtered(scan, bound) => rows = runner.drain(scan, Some(bound))?,
            }
        }
        Ok(WindowRows::Rows(rows, None, None))
    }

    /// `stmt`'s groups of `aggregations` from the rows of `input`, of
    /// `columns`: ended as every aggregate path ends them, or the window
    /// functions over them when `windows`, their programs those `held`
    /// keeps; its `blocks` answer its subqueries
    fn grouped_answer(
        &self,
        (windows, held): (bool, Option<&HeldWindow>),
        stmt: &SelectStatement,
        (aggregations, blocks, feed, prepared): HeldCalls<'_>,
        ctx: &ExecutionContext,
        input: FeedInput<'_, impl RowSource>,
        columns: &[String],
    ) -> Result<WindowOutput> {
        let path = AggregatePath::HashGroups;
        let run = (blocks, feed);
        if windows {
            let run = (blocks, feed, held);
            return self.windows_over_groups(path, stmt, aggregations, ctx, input, columns, run);
        }
        let stmts = (stmt, stmt);
        let places = prepared.map(|calls| calls.places(columns));
        let names = HeldNames {
            calls: prepared,
            map: places.as_deref().map(|places| &places.map),
        };
        let calls = (aggregations, names);
        let result = self.aggregate_input(path, stmts, calls, ctx, input, columns, run)?;
        Ok((result, None))
    }

    /// The rows of `stmt`, which aggregates the rows `source` gives, not a
    /// table's, of `columns`: every row the WHERE passes fed to the calls, a
    /// view's or a derived table's as its stream hands them over; its
    /// windows over them
    fn source_aggregate(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        (runner, prepared): (&PreparedRunner<'_>, RowsRead<'_>),
        source: StatementSource<'_>,
        columns: &[String],
    ) -> Result<WindowOutput> {
        let aggregations = &*self.prepared_calls(prepared.calls, (ctx, runner))?;
        let windows = (prepared.windowed, prepared.windows);
        let calls = (
            aggregations,
            prepared.blocks.then_some(runner as &dyn SubqueryExecutor),
            prepared.feed,
            prepared.calls,
        );
        // Without a WHERE the rows a source holds are fed as they are, and a
        // stream's as it hands them over, however many: held to split them
        // over the thread pool, every row would be held
        let unfiltered = stmt.where_clause.is_none();
        let aggregate = |input| self.grouped_answer(windows, stmt, calls, ctx, input, columns);
        let source = match source {
            StatementSource::AsOfGroups(.., groups) => {
                AsOfPath::Grouped.taken();
                ProofPath::note(groups.read_marks());
                let names = (
                    prepared.calls.and_then(|calls| calls.alone.as_ref()),
                    prepared.calls,
                );
                let result = self.finish_global(
                    AggregatePath::StorageFiltered,
                    stmt,
                    aggregations,
                    columns,
                    ctx,
                    calls.1,
                    names,
                    groups.into_rows()?,
                )?;
                return Ok((result, None));
            }
            StatementSource::Rows(_, rows, _) if unfiltered => {
                return aggregate(FeedInput::<StreamedRows<'_>>::Rows(&rows))
            }
            StatementSource::Cte((_, rows)) if unfiltered => {
                return aggregate(FeedInput::<StreamedRows<'_>>::Rows(rows))
            }
            StatementSource::Stream(_, result) if unfiltered => {
                let rows = StreamedRows { result, ctx };
                return aggregate(FeedInput::Each(rows, 0));
            }
            source => source,
        };
        let (hold, hint) = match &source {
            StatementSource::Stream(..) => (false, 0),
            StatementSource::Rows(_, rows, _) => (true, rows.len()),
            StatementSource::Values(_, values) => (true, values.rows.len()),
            StatementSource::Cte((_, rows)) => (true, rows.len()),
            StatementSource::Table(_)
            | StatementSource::Function(..)
            | StatementSource::AsOfGroups(..) => (true, 0),
        };
        let run = (runner, prepared);
        let read = |take, keep: &mut dyn FnMut(i64, u64, Row) -> bool| {
            Ok(
                match self.source_read(run, stmt, source, ctx, (None, take), keep)? {
                    SourceRead::Passing(passing) => passing,
                    SourceRead::Stream(result, None) => {
                        Passing::Scan(Box::new(SourceScanner::new(result)))
                    }
                    SourceRead::Stream(result, Some(bound)) => {
                        Passing::Filtered(Box::new(SourceScanner::new(result)), bound)
                    }
                },
            )
        };
        self.passed_input(stmt, ctx, run, (hold, hint), read, |input| {
            self.grouped_answer(windows, stmt, calls, ctx, input, columns)
        })
    }

    /// The `held` calls of a statement, as they are when no later argument
    /// is read, else with each read for this run of `ctx`
    fn prepared_calls<'p>(
        &self,
        held: Option<&'p PreparedCalls>,
        (ctx, run): (&ExecutionContext, &PreparedRunner<'_>),
    ) -> Result<std::borrow::Cow<'p, [SqlAggregateFunction]>> {
        let held = held.ok_or_else(|| Error::internal("an aggregate without its calls"))?;
        if held.calls.iter().all(|call| call.extra_exprs.is_none()) {
            return Ok(std::borrow::Cow::Borrowed(&held.calls));
        }
        let mut calls = held.calls.clone();
        for (call, arguments) in calls.iter_mut().zip(held.arguments.iter()) {
            if let Some(extra) = call.extra_exprs.take() {
                let blocks = Some(run as &dyn SubqueryExecutor);
                let read = aggregate_extra_args(&extra, Some(ctx), blocks, Some(arguments))?;
                (call.extra_args, call.extra_error) = read;
            }
        }
        Ok(std::borrow::Cow::Owned(calls))
    }

    /// [`Self::passed_input`] over the rows of `table`, which it holds when
    /// it shares them
    fn table_input<T>(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        (runner, prepared): (&PreparedRunner<'_>, RowsRead<'_>),
        table: &dyn Table,
        feed: impl FnOnce(FeedInput<'_, PassedRows<'_, '_>>) -> Result<T>,
    ) -> Result<T> {
        // Rows the table shares cost nothing to hold and are read at once;
        // rows decoded from volumes stream, unless the feed splits them over
        // the thread pool. A DISTINCT's groups take its rows one at a time,
        // holding only the distinct ones, as DISTINCT does
        let hold = !table.narrows_scans() && !prepared.distinct_grouped;
        let hint = match prepared.distinct_grouped {
            true => 0,
            false => table.row_count_hint(),
        };
        let read = |take, keep: &mut dyn FnMut(i64, u64, Row) -> bool| {
            let read = (prepared.where_, prepared.scan());
            runner.passing_rows(read, None, table, ctx, None, (take, false), keep)
        };
        let run = (runner, prepared);
        self.passed_input(stmt, ctx, run, (hold, hint), read, feed)
    }

    /// `feed` over the rows `read` gives, as `take` asks and handing each it
    /// keeps to its `keep`, the rows of `prepared`'s WHERE for `stmt`: held
    /// at once when `hold`, else handed over as the read decodes them, about
    /// `hint` of them
    fn passed_input<T>(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        (runner, prepared): (&PreparedRunner<'_>, RowsRead<'_>),
        (hold, hint): (bool, usize),
        read: impl FnOnce(Take, &mut dyn FnMut(i64, u64, Row) -> bool) -> Result<Passing>,
        feed: impl FnOnce(FeedInput<'_, PassedRows<'_, '_>>) -> Result<T>,
    ) -> Result<T> {
        let take = if hold { Take::Collected } else { Take::Stream };
        // Made on the first row: the scan's own answers need none
        let mut kept: Option<RowVec> = None;
        let passing = match prepared.keeps_no_row(stmt, ctx, global_registry()) {
            true => Passing::Pruned,
            false => {
                let mut keep = |id: i64, _: u64, row: Row| {
                    kept.get_or_insert_with(RowVec::new).push((id, row));
                    true
                };
                read(take, &mut keep)?
            }
        };
        let held: RowVec;
        let input = match passing {
            Passing::Pruned => FeedInput::Rows(&[]),
            Passing::Read => FeedInput::Rows(kept.as_deref().map_or(&[], Vec::as_slice)),
            Passing::Answers(rows) => {
                held = rows;
                FeedInput::Rows(&held)
            }
            Passing::Scan(scan) if hold => {
                held = PassedRows::new(scan, None, runner, ctx).held()?;
                FeedInput::Rows(&held)
            }
            Passing::Filtered(scan, bound) if hold => {
                held = runner.drain(scan, Some(bound))?;
                FeedInput::Rows(&held)
            }
            Passing::Scan(scan) => FeedInput::Each(PassedRows::new(scan, None, runner, ctx), hint),
            Passing::Filtered(scan, bound) => {
                FeedInput::Each(PassedRows::new(scan, Some(bound), runner, ctx), hint)
            }
        };
        feed(input)
    }

    /// The rows of `source` that `prepared`'s WHERE passes for `stmt`, read
    /// as `take` asks, up to `target`, each kept handed to `keep`; a view's
    /// or a derived table's stream when `take` streams and the WHERE binds
    /// to the run
    #[allow(clippy::too_many_arguments)]
    fn source_read(
        &self,
        (runner, prepared): (&PreparedRunner<'_>, RowsRead<'_>),
        stmt: &SelectStatement,
        source: StatementSource<'_>,
        ctx: &ExecutionContext,
        (target, take): (Option<usize>, Take),
        mut keep: impl FnMut(i64, u64, Row) -> bool,
    ) -> Result<SourceRead> {
        let passing = match source {
            StatementSource::Table(table) => runner.passing_rows(
                (prepared.where_, prepared.scan()),
                None,
                &*table,
                ctx,
                target,
                (take, runner.first_rows),
                &mut keep,
            ),
            StatementSource::Rows(_, rows, _) => runner.rows_passing(
                prepared.where_,
                rows.into_iter().map(Ok),
                ctx,
                target,
                &mut keep,
            ),
            StatementSource::Stream(_, mut result) => {
                let filtered = stmt.where_clause.is_some();
                match runner.source_scan(prepared.where_, filtered, take) {
                    Some(bound) if take == Take::Stream => {
                        return Ok(SourceRead::Stream(result, bound))
                    }
                    Some(None) => Ok(Passing::Scan(Box::new(SourceScanner::new(result)))),
                    Some(Some(bound)) => Ok(Passing::Filtered(
                        Box::new(SourceScanner::new(result)),
                        bound,
                    )),
                    None => runner.rows_passing(
                        prepared.where_,
                        result_rows(&mut *result),
                        ctx,
                        target,
                        &mut keep,
                    ),
                }
            }
            StatementSource::Values(..) => {
                let programs = prepared
                    .source_values
                    .ok_or_else(|| Error::internal("a VALUES source read without its programs"))?;
                runner.rows_passing(
                    prepared.where_,
                    (0i64..)
                        .zip(programs)
                        .map(|(id, row)| runner.source_row(row).map(|row| (id, row))),
                    ctx,
                    target,
                    &mut keep,
                )
            }
            StatementSource::Cte((_, rows)) => runner.rows_passing(
                prepared.where_,
                rows.iter().map(|(id, row)| Ok((*id, row))),
                ctx,
                target,
                &mut keep,
            ),
            StatementSource::Function(..) => Err(Error::internal(
                "a table function read before its blocks answered its arguments",
            )),
            StatementSource::AsOfGroups(..) => Err(Error::internal("a row read over AS OF groups")),
        };
        passing.map(SourceRead::Passing)
    }

    /// Run an in-family statement: scan its table narrowed by the
    /// conjuncts without a subquery, keep the rows the WHERE program
    /// passes, and project them. With no ORDER BY the scan stops once
    /// `limit` rows past `offset` passed, and both are applied here
    pub(crate) fn execute_prepared_select(
        &self,
        (stmt, classification): (&SelectStatement, &QueryClassification),
        ctx: &ExecutionContext,
        plan: Option<&NestedPlan>,
        limit: Option<usize>,
        (offset, read_whole, first_rows): (usize, bool, bool),
    ) -> Result<PreparedOutput> {
        let inner_ctx = ctx.with_incremented_query_depth();
        // Without a WHERE or an ORDER BY the first rows are the answer,
        // unless the statement aggregates them or computes windows over them,
        // which reads every row of its source as it runs
        let whole = classification.has_aggregation
            || classification.has_window_functions
            || stmt
                .distinct_on
                .iter()
                .any(QueryClassification::expression_has_window_function);
        let first = limit
            .filter(|_| stmt.where_clause.is_none() && stmt.order_by.is_empty())
            .filter(|_| !whole)
            .map(|limit| limit.saturating_add(offset));
        let read = (first, whole);
        let OpenedSource {
            source,
            scope_name,
            pruned,
        } = self.read_source(stmt, plan, ctx, &inner_ctx, read)?;
        let compiled = plan.map(NestedPlan::slot);
        let source = match (source, stmt.table_expr.as_deref()) {
            (Some(source), _) => source,
            (None, Some(Expression::TableSource(ts))) => {
                StatementSource::Table(self.prepared_table(&ts.name.value_lower, ctx, None)?)
            }
            (None, _) => return Err(Error::internal("a prepared statement without one table")),
        };
        let unnamed = SmartString::new("");
        let scope_name = scope_name.unwrap_or(&unnamed);
        let table_columns;
        let columns: &[String] = match &source {
            StatementSource::Table(table) => {
                table_columns = table.schema().column_names_arc();
                &table_columns
            }
            StatementSource::Rows(columns, ..)
            | StatementSource::AsOfGroups(columns, _)
            | StatementSource::Stream(columns, _)
            | StatementSource::Values(columns, _)
            | StatementSource::Function(columns, _) => columns,
            StatementSource::Cte((columns, _)) => columns,
        };
        let schema = || match &source {
            StatementSource::Table(table) => (std::borrow::Cow::Borrowed(table.schema()), true),
            StatementSource::Rows(..)
            | StatementSource::AsOfGroups(..)
            | StatementSource::Stream(..)
            | StatementSource::Values(..)
            | StatementSource::Function(..)
            | StatementSource::Cte(_) => (
                std::borrow::Cow::Owned(untyped_schema(scope_name, columns)),
                false,
            ),
        };
        // A column change between taking the plan and opening a subquery's
        // table prepares again, against the table as it now is
        let mut fresh = false;
        let (prepared, tables) = loop {
            let prepared = self.prepared_for(
                compiled,
                stmt,
                columns,
                schema,
                scope_name,
                ctx,
                (fresh, true),
            )?;
            #[cfg(feature = "test-failpoints")]
            crate::executor::failpoints::prepared_plan_taken();
            if let Some(tables) =
                PreparedRunner::open_tables(self, &prepared.blocks, &inner_ctx, None)?
            {
                break (prepared, tables);
            }
            if fresh {
                return Err(Error::internal(
                    "a table's columns changed while the statement prepared",
                ));
            }
            fresh = true;
        };

        let statement_limit = limit
            .filter(|_| stmt.order_by.is_empty())
            .map(|limit| i64::try_from(limit).unwrap_or(i64::MAX));
        // A subquery's probe is chosen by the statement's row count
        let source = match source {
            StatementSource::Stream(columns, mut result)
                if !prepared.blocks.subqueries.is_empty() =>
            {
                let rows = result_rows(&mut *result).collect::<Result<_>>()?;
                StatementSource::Rows(columns, rows, false)
            }
            source => source,
        };
        let statement_rows = match &source {
            StatementSource::Table(table) => table.row_count_hint(),
            StatementSource::Rows(_, rows, _) => rows.len(),
            StatementSource::Stream(_, result) => result.estimated_count().unwrap_or(0),
            StatementSource::Values(_, values) => values.rows.len(),
            StatementSource::Cte((_, rows)) => rows.len(),
            StatementSource::Function(..) | StatementSource::AsOfGroups(..) => 0,
        };
        let mut runner = PreparedRunner::new(
            self,
            &prepared.blocks,
            &prepared.holes,
            ctx,
            std::borrow::Cow::Owned(inner_ctx),
            tables,
            Some(statement_rows),
            statement_limit,
        );
        runner.first_rows = first_rows;
        if !prepared.blocks.run_slots.is_empty() {
            runner.fill_run_slots()?;
        }
        runner.read_ahead(&prepared.ahead, &prepared.holes)?;
        // A table function reads its rows once the blocks answer its arguments
        let source = match (source, prepared.source_values.as_deref()) {
            (StatementSource::Function(columns, function), Some([arguments])) => {
                let where_clause = stmt.where_clause.as_deref();
                let rows = runner.function_rows(function, arguments, where_clause, first, ctx)?;
                StatementSource::Stream(columns, rows)
            }
            (source, _) => source,
        };
        // The window step computes the SELECT list over every row the read
        // passes, unless the statement aggregates them; the finishing steps
        // follow it
        let mut rows_read = prepared.rows_read();
        rows_read.pruned = pruned;
        if prepared.windowed && !prepared.aggregated {
            let computed = prepared.computed.as_ref().unwrap_or(stmt);
            let bound = (!stmt.set_operations.is_empty()).then_some(limit);
            let computed = &*bounded_branch(computed, bound);
            // A set operation's branch reads its bound, not the plan's
            let window = prepared.window.as_ref().filter(|_| bound.is_none());
            let (names, rows, order) = match source {
                StatementSource::Table(table) => {
                    let names = read_names(table.schema(), prepared.where_.widen);
                    let run = (&runner, rows_read);
                    let plan = window;
                    match self.window_table_rows(computed, ctx, run, &*table, (&names, plan))? {
                        WindowRows::Answer(result) => {
                            let output_columns = CompactArc::new(result.columns().to_vec());
                            let visible = self.count_select_columns(stmt);
                            return Ok((result, output_columns, false, visible, None, false));
                        }
                        WindowRows::Rows(rows, sorted, grouped) => (names, rows, (sorted, grouped)),
                    }
                }
                source => {
                    let run = (&runner, rows_read);
                    let (names, rows) = self.window_source_rows(computed, ctx, run, source)?;
                    (names, rows, (None, None))
                }
            };
            // The window step lays out a set operation's branch for its
            // DISTINCT ON, as the general path's does, carrying no key
            let keyed;
            let computed = match stmt.set_operations.is_empty() || stmt.distinct_on.is_empty() {
                true => computed,
                false => {
                    keyed = SelectStatement {
                        distinct_on: stmt.distinct_on.clone(),
                        set_operations: stmt.set_operations.clone(),
                        ..computed.clone()
                    };
                    &keyed
                }
            };
            // The visible width trims a DISTINCT ON key's hidden item after
            let (result, layout) = match window {
                Some(plan) => self.window_by_plan(plan, ctx, (&rows, &names), order, None)?,
                None => {
                    let run = (None, Some(&prepared.windows));
                    self.window_over(computed, ctx, (&rows, &names), order, run)?
                }
            };
            let output_columns = CompactArc::new(result.columns().to_vec());
            let visible = self.count_select_columns(stmt);
            let layout = layout.map(CompactArc::new);
            return Ok((result, output_columns, false, visible, layout, false));
        }
        // The calls over every row the read passes, unless the table answers
        // them; the finishing steps follow
        if prepared.aggregated {
            let names = match &source {
                StatementSource::Table(table) => read_names(table.schema(), prepared.where_.widen),
                other => CompactArc::new(other.columns().unwrap_or_default().to_vec()),
            };
            let run = (&runner, rows_read);
            let computed = prepared.computed.as_ref().unwrap_or(stmt);
            let bound = (!stmt.set_operations.is_empty()).then_some(limit);
            let computed = &*bounded_branch(computed, bound);
            let (result, windows_layout) = match source {
                StatementSource::Table(table) => {
                    self.prepared_aggregate(computed, ctx, run, &*table)?
                }
                source => self.source_aggregate(computed, ctx, run, source, &names)?,
            };
            let output_columns = CompactArc::new(result.columns().to_vec());
            let visible = self.count_select_columns(stmt);
            // The windows lay out their own rows, as the general path's do
            let layout = match prepared.windowed {
                true => windows_layout,
                false => {
                    Self::shared_result_layout(stmt, &names, Some(scope_name), &output_columns)
                }
            };
            let layout = layout.map(CompactArc::new);
            let distinct = prepared.distinct_grouped;
            if distinct {
                super::result::DistinctPath::Grouped.taken();
            }
            return Ok((result, output_columns, false, visible, layout, distinct));
        }
        let output_columns = CompactArc::clone(&prepared.output_columns);
        // Every value of a VALUES list is evaluated, as the general path does
        let target = limit
            .filter(|_| stmt.order_by.is_empty())
            .filter(|_| !matches!(source, StatementSource::Values(..)))
            .map(|limit| limit.saturating_add(offset));
        // Made on the first row: the scan's own answers need none. A table's
        // row keeps its row id, which breaks a tie between its sort keys;
        // another source's row, its place
        let stored = matches!(source, StatementSource::Table(_));
        let mut kept: Option<RowVec> = None;
        let mut keep = |id: i64, scanned: u64, row: Row| {
            let rows = kept.get_or_insert_with(|| RowVec::with_capacity(64));
            rows.push((if stored { id } else { scanned as i64 }, row));
            target.is_none_or(|target| rows.len() < target)
        };
        // A WHERE that keeps no row reads no row
        let keeps_none = rows_read.keeps_no_row(stmt, ctx, global_registry());
        // A DISTINCT of one column answers with the values the table keeps
        let column = stmt
            .distinct
            .then(|| prepared.plan.as_ref())
            .flatten()
            .and_then(|plan| plan.read.distinct_values());
        let values = match (&source, column) {
            (StatementSource::Table(table), Some(column)) => {
                Self::distinct_column_values(&**table, column, ctx.deadline_of_call())?
            }
            _ => None,
        };
        if let Some(values) = values {
            let rows = (0i64..)
                .zip(values)
                .map(|(id, value)| (id, Row::from_values(vec![value])))
                .collect();
            let result = ExecutorResult::with_arc_columns(CompactArc::clone(&output_columns), rows);
            return Ok((
                Box::new(result),
                output_columns,
                false,
                prepared.visible,
                prepared.layout.clone(),
                true,
            ));
        }
        // An ORDER BY of one column under a LIMIT reads the rows it keeps in
        // order, as the plan chose
        let planned_order = prepared.plan.as_ref().and_then(|plan| plan.read.ordered());
        // An ORDER BY of a vector distance reads the nearest rows, which the
        // statement's sort then orders
        let planned_nearest = prepared
            .plan
            .as_ref()
            .and_then(|plan| Some((plan.read.nearest()?, plan.read.scan())));
        let nearest = match (&source, limit, planned_nearest) {
            _ if keeps_none => None,
            (StatementSource::Table(table), Some(limit), Some((read, chosen))) => runner
                .nearest_rows(
                    (&prepared.where_, chosen),
                    read,
                    &**table,
                    ctx,
                    limit.saturating_add(offset),
                )?,
            _ => None,
        };
        let ordered = match (&source, limit, planned_order) {
            _ if keeps_none => None,
            (StatementSource::Table(table), Some(limit), Some(OrderedRead::IndexKeys)) => {
                runner.keys_ordered_rows(&prepared.where_, &**table, ctx, stmt, limit, offset)?
            }
            (StatementSource::Table(table), Some(limit), Some(read)) => {
                match Self::ordered_read_column(stmt) {
                    Some(key) => runner.ordered_rows(
                        &prepared.where_,
                        read,
                        &**table,
                        ctx,
                        key,
                        limit,
                        offset,
                    )?,
                    None => None,
                }
            }
            _ => None,
        };
        // An index-ordered read hands its rows back without their row ids
        let ordered = ordered.map(|rows| widened_rows(rows, prepared.where_.widen));
        let read_in_order = ordered.is_some();
        if read_in_order {
            #[cfg(feature = "test-failpoints")]
            crate::executor::failpoints::prepared_ordered_read();
        }
        // A DISTINCT whose output asks no block keeps the first row of each
        // value as the scan passes it; one that does is told its rows first.
        // A set operation's DISTINCT is its first branch's, and a first
        // branch whose set operation removes duplicates is one too
        let dedups_branch = stmt.set_operations.first().is_some_and(|op| {
            matches!(
                op.operation,
                SetOperationType::Union | SetOperationType::Intersect | SetOperationType::Except
            )
        });
        // A DISTINCT ON keeps its first row per key once the rows are sorted
        let distinct = ((stmt.distinct || dedups_branch)
            && stmt.distinct_on.is_empty()
            && !stmt
                .columns
                .iter()
                .chain(stmt.order_by.iter().map(|ob| &ob.expression))
                .any(mentions_subquery))
        .then(|| DistinctRows::new(prepared.visible));
        // Rows nothing sorts, counts or merges, whose output is the row or
        // columns of it, reach the caller as the scan reads them, which keeps
        // the call's deadline; a run whose failed slot only the runner raises
        // is collected
        let projection = &prepared.projection;
        // A DISTINCT over such an output flows too, each row checked as it
        // passes. An OFFSET without a LIMIT skips the rows the WHERE passes
        // before any item is computed for them, so a later row's error comes
        // when that row is read, and one among the skipped rows at the first
        // next. Only a statement its caller reads whole does so, and none
        // with an item drawing a new value per call, which the WHERE of a
        // later row would otherwise draw before it
        let flowing = runner.failed_slots.is_none()
            && (distinct.is_some()
                || stmt.order_by.is_empty()
                    && limit.is_none()
                    && (offset == 0
                        || read_whole
                            && !runner.needs_member_set(&prepared.where_.whole.program)
                            && !stmt.columns.iter().any(|c| volatile(c, global_registry()))));
        // Computed items that ask no block flow through the shared projection
        let items = (flowing && !projection.whole_row && projection.columns.is_none())
            .then(|| prepared.output_items())
            .flatten();
        let flows =
            flowing && (projection.whole_row || projection.columns.is_some() || items.is_some());
        let distinct_flows = flows && distinct.is_some();
        // With an ORDER BY a SELECT item is computed for the rows LIMIT and
        // OFFSET keep, once the sort chose them by the columns the general
        // sort reads
        let order = (!read_in_order
            && !stmt.order_by.is_empty()
            && (limit.is_some() || projection.defers() && offset > 0))
            .then(|| prepared.order_keys.clone())
            .flatten();
        // Keys that are source columns choose the rows before any is projected
        let source_column =
            |column: Option<usize>| column.and_then(|c| projection.source_column(c));
        let source_order = limit
            .and(order.as_ref())
            .filter(|order| {
                order
                    .iter()
                    .all(|&(column, ..)| source_column(column).is_some())
            })
            .map(|order| {
                order
                    .iter()
                    .map(|&(column, ascending, nulls_first)| {
                        (source_column(column), ascending, nulls_first)
                    })
                    .collect::<Vec<_>>()
            });
        // A sort cut by a LIMIT over rows asking no block takes the scan's
        // rows as they come, copying only the ones it keeps
        let sorts =
            order.is_some() && limit.is_some() && distinct.is_none() && !prepared.asks_blocks();
        // A whole sort reads every row the WHERE passes at once
        let sorts_all = !sorts
            && !read_in_order
            && !stmt.order_by.is_empty()
            && distinct.is_none()
            && !prepared.asks_blocks();
        let take = match (sorts || sorts_all, distinct.is_some() || flows) {
            (true, _) => Take::Collected,
            (false, true) => Take::Stream,
            (false, false) => Take::Kept,
        };
        // The rows a DISTINCT keeps of a read that ends once it has them: a
        // LIMIT's without an ORDER BY; a set operation's LIMIT counts its own
        // rows, not the branch's
        let wanted = || {
            let first = stmt.order_by.is_empty() && stmt.set_operations.is_empty();
            super::row_count::rows_needed(stmt, ctx).filter(|_| first)
        };
        let streamed = |flow: Flow, bound: Option<Bound>| -> Result<PreparedOutput> {
            // A flowing read: the general path's scan, filter and projection,
            // and its DISTINCT over them
            let Some(distinct) = distinct.filter(|_| !distinct_flows) else {
                let mut rows: Box<dyn QueryResult> = match flow {
                    Flow::Scan(scan) => {
                        let names = match projection.whole_row {
                            true => &output_columns,
                            false => &prepared.columns,
                        };
                        Box::new(
                            ScannerResult::new(scan, CompactArc::clone(names))
                                .with_deadline(ctx.deadline_of_call()),
                        )
                    }
                    // A source's rows keep the call's deadline as the scan's do
                    Flow::Source(rows) if ctx.deadline().is_some() => {
                        let names = match projection.whole_row {
                            true => CompactArc::clone(&output_columns),
                            false => CompactArc::new(rows.columns().to_vec()),
                        };
                        Box::new(
                            ScannerResult::new(Box::new(SourceScanner::new(rows)), names)
                                .with_deadline(ctx.deadline_of_call()),
                        )
                    }
                    Flow::Source(rows)
                        if projection.whole_row && rows.columns() != output_columns.as_slice() =>
                    {
                        Box::new(AliasedResult::renamed(rows, output_columns.to_vec()))
                    }
                    Flow::Source(rows) => rows,
                };
                let mut seen = distinct_flows.then(|| DistinctRows::new(prepared.visible));
                let mut known = 0;
                if let Some(bound) = bound {
                    let (run, seen) = ((&runner, bound), seen.as_mut());
                    let wanted = seen.as_ref().and_then(|_| wanted());
                    // Rows the call itself sorts, merges, skips or counts
                    // need their sets before it returns
                    let flows_past_the_call = read_whole
                        && stmt.order_by.is_empty()
                        && stmt.limit.is_none()
                        && stmt.offset.is_none()
                        && stmt.distinct_on.is_empty()
                        && stmt.set_operations.is_empty();
                    let ctx = (ctx, flows_past_the_call.then_some(&prepared));
                    (rows, known) = Self::flowing_filter(rows, run, projection, seen, wanted, ctx)?;
                }
                if offset > 0 {
                    rows = Box::new(LimitedResult::with_offset(rows, offset));
                }
                if let Some(columns) = projection
                    .columns
                    .as_ref()
                    .filter(|_| !projection.whole_row)
                {
                    rows = Box::new(ProjectionResult::new(
                        rows,
                        Projection::columns(columns.iter().copied()),
                        output_columns.to_vec(),
                    ));
                } else if let Some(items) = items {
                    rows = Box::new(
                        ProjectionResult::new(rows, Projection::of(items), output_columns.to_vec())
                            .with_context(ctx),
                    );
                }
                if let Some(seen) = seen {
                    rows = Box::new(DistinctResult::resumed(rows, seen, known));
                }
                return Ok((
                    rows,
                    CompactArc::clone(&output_columns),
                    offset > 0,
                    prepared.visible,
                    prepared.layout.clone(),
                    distinct_flows,
                ));
            };
            let scan = match flow {
                Flow::Scan(scan) => scan,
                Flow::Source(rows) => Box::new(SourceScanner::new(rows)),
            };
            let projection = &prepared.projection;
            let wanted = wanted();
            let rows =
                self.distinct_scan(scan, bound, &runner, projection, distinct, wanted, ctx)?;
            let result = ExecutorResult::with_arc_columns(CompactArc::clone(&output_columns), rows);
            Ok((
                Box::new(result),
                CompactArc::clone(&output_columns),
                false,
                prepared.visible,
                prepared.layout.clone(),
                true,
            ))
        };
        let mut as_of_ordered = false;
        let read = match (ordered.or(nearest), source) {
            _ if keeps_none => Passing::Pruned,
            (Some(rows), _) => Passing::Answers(rows),
            (None, StatementSource::Rows(_, rows, answers_order))
                if target.is_none()
                    && stmt.where_clause.is_none()
                    && (stmt.order_by.is_empty()
                        || answers_order && limit.is_none() && offset == 0)
                    && !stmt.distinct
                    && stmt.distinct_on.is_empty()
                    && stmt.set_operations.is_empty()
                    && !prepared.asks_blocks()
                    && matches!(stmt.table_expr.as_deref(), Some(Expression::TableSource(ts)) if ts.as_of.is_some()) =>
            {
                if !rows.is_empty() {
                    ctx.charge(DeadlineSite::Scan, rows.len())?;
                }
                ctx.check_deadline()?;
                if answers_order {
                    as_of_ordered = true;
                    AsOfPath::OrderedRows.taken();
                } else {
                    AsOfPath::OwnedRows.taken();
                }
                Passing::Answers(rows)
            }
            (None, source) => {
                let run = (&runner, prepared.rows_read());
                match self.source_read(run, stmt, source, ctx, (target, take), &mut keep)? {
                    SourceRead::Passing(passing) => passing,
                    SourceRead::Stream(result, bound) => {
                        return streamed(Flow::Source(result), bound)
                    }
                }
            }
        };
        let mut scanned = None;
        let mut rows = match read {
            Passing::Pruned => {
                let result = ExecutorResult::with_arc_columns(
                    CompactArc::clone(&output_columns),
                    RowVec::new(),
                );
                return Ok((
                    Box::new(result),
                    output_columns,
                    true,
                    prepared.visible,
                    prepared.layout.clone(),
                    false,
                ));
            }
            Passing::Answers(answers) => answers,
            Passing::Read => kept.unwrap_or_else(|| RowVec::with_capacity(64)),
            Passing::Scan(scan) if sorts_all => runner.drain(scan, None)?,
            Passing::Filtered(scan, bound) if sorts_all || sorts => {
                runner.drain(scan, Some(bound))?
            }
            Passing::Filtered(scan, bound) => return streamed(Flow::Scan(scan), Some(bound)),
            Passing::Scan(scan) if !sorts => return streamed(Flow::Scan(scan), None),
            Passing::Scan(scan) => {
                scanned = Some(SortInput::Scan(scan));
                RowVec::new()
            }
        };
        // Without an ORDER BY the rows LIMIT and OFFSET keep are the ones the
        // output is computed for, whether or not the read stopped early
        let mut limit_applied = stmt.order_by.is_empty() && (limit.is_some() || offset > 0);
        if limit_applied {
            let keep = limit.unwrap_or(usize::MAX);
            rows = rows.into_iter().skip(offset).take(keep).collect();
        }
        limit_applied |= read_in_order || as_of_ordered;
        if let (Some(source_order), Some(limit)) = (source_order, limit) {
            super::result::OrderLimitPath::PreparedTopRows.taken();
            let input = scanned.take().unwrap_or(SortInput::Rows(&rows));
            let top = top_rows(&runner, input, source_order, limit, offset)?;
            rows = top;
            limit_applied = true;
        }
        #[cfg(feature = "test-failpoints")]
        crate::executor::failpoints::prepared_projection_ran();
        // The output's blocks are asked of these rows, not of the table's
        runner.ask_rows(Some(rows.len()));
        let rows = match order.filter(|_| !limit_applied) {
            Some(order) => {
                super::result::OrderLimitPath::PreparedProjectFirst.taken();
                limit_applied = true;
                let input = scanned.take().unwrap_or(SortInput::Rows(&rows));
                projection.project_first(input, &runner, order, limit, offset)?
            }
            None => {
                // The general sort keeps ties in the order the rows come: a
                // table's come by row id, which its read may not give, a
                // row its transaction or a later version moved among them
                let sorted_after = stored && !limit_applied && !stmt.order_by.is_empty();
                if sorted_after && !rows.is_sorted_by_key(|(id, _)| *id) {
                    rows.sort_unstable_by_key(|(id, _)| *id);
                }
                projection.project(rows, &runner)?
            }
        };
        debug_assert!(scanned.is_none(), "a scan for the sort was not read");
        let result = ExecutorResult::with_arc_columns(CompactArc::clone(&output_columns), rows);
        Ok((
            Box::new(result),
            output_columns,
            limit_applied,
            prepared.visible,
            prepared.layout.clone(),
            false,
        ))
    }
}

/// The rows a flowing read hands on as they come: a table's scan, or a
/// source's own stream
enum Flow {
    Scan(Box<dyn Scanner>),
    Source(Box<dyn QueryResult>),
}

/// What follows the rows of a flowing read the call judged
enum After {
    /// The rest of the read, whose WHERE answers without the run
    Rest,
    /// Nothing: the read ended, or its DISTINCT has the rows it wants
    Nothing,
    /// The error the next row raises
    Error(Error),
}

/// The rows a sort reads: collected, or a scan that took the whole WHERE
pub(super) enum SortInput<'a> {
    Rows(&'a RowVec),
    Scan(Box<dyn Scanner>),
}

/// The rows past `offset`, at most `limit`, in `order` over their own
/// columns: the general sort's top-N, so ties keep the rows it keeps. A row
/// is copied only when the sort keeps it
pub(super) fn top_rows(
    runner: &PreparedRunner<'_>,
    mut rows: SortInput<'_>,
    order: Vec<(Option<usize>, bool, Option<bool>)>,
    limit: usize,
    offset: usize,
) -> Result<RowVec> {
    let mut top = super::result::TopN::new(
        move |a: &Row, b: &Row| Executor::compare_rows_with_indices(a, b, &order),
        limit,
        offset,
    );
    runner.each_row(&mut rows, &mut |id, row| {
        if top.admits_at(row, id) {
            top.push_at(row.clone(), id);
        }
        Ok(())
    })?;
    let rows = top.into_rows();
    runner.ctx.check_deadline()?;
    Ok((0i64..).zip(rows).collect())
}

/// The rows of `result` as it reads them, then its error, if it failed
pub(super) fn result_rows(
    result: &mut dyn QueryResult,
) -> impl Iterator<Item = Result<(i64, Row)>> + '_ {
    let mut read = 0i64..;
    let mut done = false;
    std::iter::from_fn(move || {
        if done {
            return None;
        }
        if result.next() {
            return read.next().map(|id| Ok((id, result.take_row())));
        }
        done = true;
        result.last_error().map(Err)
    })
}

/// A row a source hands the runner: its own, or one it lends, copied only
/// when the WHERE keeps it
pub(super) trait SourceRow {
    fn row(&self) -> &Row;
    fn into_row(self) -> Row;
}

impl SourceRow for Row {
    fn row(&self) -> &Row {
        self
    }
    fn into_row(self) -> Row {
        self
    }
}

impl SourceRow for &Row {
    fn row(&self) -> &Row {
        self
    }
    fn into_row(self) -> Row {
        self.clone()
    }
}

pub(super) struct OpenedSource<'s> {
    pub(super) source: Option<StatementSource<'s>>,
    pub(super) scope_name: Option<&'s SmartString>,
    /// The WHERE's pruning decision, if needed before opening the source.
    pub(super) pruned: Option<bool>,
}

/// What a prepared statement reads its rows from
pub(super) enum StatementSource<'s> {
    Table(Box<dyn Table>),
    /// Columns and rows read once: a stream's whose statement's subqueries
    /// ask how many rows it reads. The flag says they answer the ORDER BY.
    Rows(Vec<String>, RowVec, bool),
    AsOfGroups(Vec<String>, Box<GroupedAggregates>),
    /// A view's, a derived table's or a table function's columns and rows,
    /// read as the WHERE reads them
    Stream(Vec<String>, Box<dyn QueryResult>),
    /// A VALUES list's columns and rows, each evaluated as the WHERE reads it
    Values(Vec<String>, &'s ValuesTableSource),
    /// A CTE's columns and rows, materialized by the statement's WITH
    Cte(&'s super::cte::CteData),
    /// A table function's columns, whose arguments hold subqueries: its rows
    /// are read once the run's blocks can answer them
    Function(Vec<String>, &'s FunctionTableSource),
}

impl StatementSource<'_> {
    /// The columns of the rows it reads; None for a table, whose schema has them
    pub(super) fn columns(&self) -> Option<&[String]> {
        match self {
            StatementSource::Table(_) => None,
            StatementSource::Rows(columns, ..)
            | StatementSource::AsOfGroups(columns, _)
            | StatementSource::Stream(columns, _)
            | StatementSource::Values(columns, _)
            | StatementSource::Function(columns, _) => Some(columns),
            StatementSource::Cte((columns, _)) => Some(columns),
        }
    }
}

/// The blocks a grouped `key` asks, outside one another, into `blocks`, and
/// each value of the group it reads outside them, a column, an aggregate
/// call or a GROUPING() call, whole, into `values`; the left of an ANY or
/// ALL is outside its block
pub(super) fn outside_blocks(
    key: &Expression,
    blocks: &mut SmallVec<[u16; 2]>,
    values: &mut Vec<Expression>,
) {
    let found = std::cell::RefCell::new((SmallVec::<[u16; 2]>::new(), Vec::new(), Vec::new()));
    let skip = |e: &Expression| {
        let (asked, calls, lefts) = &mut *found.borrow_mut();
        let block = match e {
            Expression::ScalarSubquery(sq) => sq.subquery.prepared,
            Expression::Exists(exists) => exists.subquery.prepared,
            Expression::AllAny(all_any) => {
                lefts.push((*all_any.left).clone());
                all_any.subquery.prepared
            }
            Expression::FunctionCall(call)
                if is_aggregate_function(&call.function)
                    || call.function.eq_ignore_ascii_case("GROUPING") =>
            {
                calls.push(e.clone());
                return true;
            }
            _ => return false,
        };
        asked.extend(block);
        true
    };
    visit_column_refs_outside(key, &skip, &mut |column| values.push(column.clone()));
    let (asked, calls, lefts) = found.into_inner();
    blocks.extend(asked);
    values.extend(calls);
    for left in &lefts {
        outside_blocks(left, blocks, values);
    }
}

/// A grouped ORDER BY `key` with each SELECT alias outside its subqueries,
/// a bare name `keys` binds past its first `width` columns, read as a block
/// of its own, `(SELECT z)`, so it reads its item as an alias inside one
/// does; an aggregate's arguments read input rows, which take the items of
/// `select` as written, unless a column of `names` has the alias's name
/// The value `written` a late key's block reads, over the row the run
/// returns: each name read from the column `place` gives it
pub(super) fn over_late_row(
    written: &Expression,
    place: &dyn Fn(&Expression) -> Option<usize>,
) -> Result<Expression> {
    match written {
        Expression::Identifier(_) | Expression::QualifiedIdentifier(_) => {
            let at = place(written)
                .ok_or_else(|| Error::internal("a late key's read without its column"))?;
            let name = written.to_string();
            Ok(Expression::Column(ColumnRef {
                index: at as u32,
                name: ident(&name, &name),
            }))
        }
        other => rebuild(other, &mut |child| over_late_row(child, place)),
    }
}

/// `stmt` with each window function outside the subqueries of an ORDER BY
/// key holding a subquery as a hidden item, and each such key, by its place,
/// reading those items by name once the windows ran; None when there is none
#[allow(clippy::type_complexity)]
pub(super) fn with_key_windows(
    stmt: &SelectStatement,
    registry: &FunctionRegistry,
) -> Result<Option<(SelectStatement, Vec<Option<Expression>>)>> {
    if !stmt.set_operations.is_empty() {
        return Ok(None);
    }
    let mut columns: Option<Vec<Expression>> = None;
    let mut keys = Vec::new();
    let mut drawn = 0;
    for (at, ob) in stmt.order_by.iter().enumerate() {
        if !mentions_subquery(&ob.expression) || !ob.expression.holds_window() {
            continue;
        }
        let columns = columns.get_or_insert_with(|| stmt.columns.clone());
        keys.resize_with(at, || None);
        keys.push(Some(window_items(
            &ob.expression,
            (&stmt.window_defs, registry),
            columns,
            &mut drawn,
        )?));
    }
    Ok(columns.map(|columns| {
        let stmt = SelectStatement {
            columns,
            ..stmt.clone()
        };
        (stmt, keys)
    }))
}

/// `key` with each window function outside its subqueries read by the name
/// of a hidden item of `columns`, as SELECT items written alike: one by its
/// identity, unless the window draws new values, which gets one at each place
fn window_items(
    key: &Expression,
    (defs, registry): (&[WindowDefinition], &FunctionRegistry),
    columns: &mut Vec<Expression>,
    drawn: &mut usize,
) -> Result<Expression> {
    match key {
        Expression::ScalarSubquery(_) | Expression::Exists(_) => Ok(key.clone()),
        Expression::Window(window) => {
            let identity = ExprKey::of(key).hidden_column_name();
            // The window a name refers to draws values as its OVER would
            let draws = volatile(key, registry)
                || window
                    .resolved(defs)
                    .is_some_and(|(partition_by, order_by, frame)| {
                        partition_by
                            .iter()
                            .chain(order_by.iter().map(|ob| &ob.expression))
                            .chain(frame.into_iter().flat_map(WindowFrame::offsets))
                            .any(|expr| volatile(expr, registry))
                    });
            let name = match draws {
                true => {
                    *drawn += 1;
                    format!("{identity}#{drawn}")
                }
                false => identity,
            };
            let token = Token::new(TokenType::Identifier, &name, Position::default());
            if !columns
                .iter()
                .any(|c| matches!(c, Expression::Aliased(a) if a.alias.value == name))
            {
                columns.push(Expression::Aliased(AliasedExpression {
                    token: token.clone(),
                    expression: Box::new(key.clone()),
                    alias: Identifier::new(token.clone(), &name),
                }));
            }
            Ok(Expression::Identifier(Identifier::new(token, &name)))
        }
        other => rebuild(other, &mut |child| {
            window_items(child, (defs, registry), columns, drawn)
        }),
    }
}

pub(super) fn alias_blocks(
    key: &Expression,
    keys: &Chain<'_>,
    width: usize,
    select: &[Expression],
    names: &[String],
) -> Result<Expression> {
    match key {
        Expression::ScalarSubquery(_) | Expression::Exists(_) => Ok(key.clone()),
        Expression::FunctionCall(call) if is_aggregate_function(&call.function) => {
            Ok(with_aliases(key, select, names).into_owned())
        }
        Expression::Identifier(_) => match keys.resolve(key) {
            Ok(Some((_, column))) if column >= width => {
                let token = Token::new(TokenType::Keyword, "SELECT", Position::default());
                Ok(Expression::ScalarSubquery(ScalarSubquery {
                    token: token.clone(),
                    subquery: Box::new(SelectStatement {
                        param_count: 0,
                        token,
                        distinct: false,
                        distinct_on: Vec::new(),
                        columns: vec![key.clone()],
                        with: None,
                        table_expr: None,
                        where_clause: None,
                        group_by: GroupByClause::default(),
                        having: None,
                        window_defs: Vec::new(),
                        order_by: Vec::new(),
                        limit: None,
                        offset: None,
                        set_operations: Vec::new(),
                        prepared: None,
                    }),
                }))
            }
            _ => Ok(key.clone()),
        },
        other => rebuild(other, &mut |child| {
            alias_blocks(child, keys, width, select, names)
        }),
    }
}

/// `expr` with each bare name `keys` binds past its first `width` columns,
/// a SELECT alias, replaced by `item` of its position: the item read on its
/// own, so no expression around it meets a group key; None when it names
/// no alias
pub(super) fn open_items(
    expr: &Expression,
    keys: &Chain<'_>,
    width: usize,
    item: &mut dyn FnMut(usize) -> Result<Expression>,
) -> Result<Option<Expression>> {
    fn open(
        expr: &Expression,
        keys: &Chain<'_>,
        width: usize,
        item: &mut dyn FnMut(usize) -> Result<Expression>,
        found: &mut bool,
    ) -> Result<Expression> {
        let Expression::Identifier(_) = expr else {
            return rebuild(expr, &mut |child| open(child, keys, width, item, found));
        };
        match keys.resolve(expr) {
            Ok(Some((_, column))) if column >= width => {
                *found = true;
                item(column - width)
            }
            _ => Ok(expr.clone()),
        }
    }
    let mut found = false;
    let opened = open(expr, keys, width, item, &mut found)?;
    Ok(found.then_some(opened))
}

/// `expr`, read over a group's row: each group item or aggregate `slots`
/// holds read from its slot, and each other column it names, resolved in
/// the `chain`, bound to the group item `item_of` reads it from
pub(super) fn over_items(
    expr: &Expression,
    chain: &Chain<'_>,
    item_of: &dyn Fn(usize, &Expression) -> Option<usize>,
    slots: Option<&KeyMap<ExprKey, usize>>,
) -> Result<Expression> {
    if let Some(&slot) = slots.and_then(|slots| slots.get(&ExprKey::of(expr))) {
        let name = expr.to_string();
        return Ok(Expression::Column(ColumnRef {
            index: slot as u32,
            name: ident(&name, &name),
        }));
    }
    match expr {
        Expression::Identifier(_) | Expression::QualifiedIdentifier(_) => {
            match chain.resolve(expr)? {
                None => Ok(expr.clone()),
                Some((depth, column)) => {
                    let item = item_of(column, expr)
                        .ok_or_else(|| ungrouped_column(&reference_name(expr)))?;
                    let name = chain.scopes[depth].lower[column].as_str();
                    Ok(Expression::Column(ColumnRef {
                        index: item as u32,
                        name: ident(name, name),
                    }))
                }
            }
        }
        other => rebuild(other, &mut |child| over_items(child, chain, item_of, slots)),
    }
}

/// A column reference as the error naming it spells it
pub(super) fn reference_name(reference: &Expression) -> String {
    match reference {
        Expression::Identifier(id) => id.value.to_string(),
        other => other.to_string(),
    }
}

/// The column of the first scope of `chain` each GROUP BY item of `stmt`
/// holds, its key read through the item an alias or a position names
pub(super) fn held_columns(stmt: &SelectStatement, chain: &Chain<'_>) -> Vec<Option<usize>> {
    grouping_items(stmt)
        .into_iter()
        .map(|key| {
            let read = grouped_item(stmt, key).map_or(key, |at| unaliased(&stmt.columns[at]));
            match chain.resolve(read) {
                Ok(Some((0, column))) => Some(column),
                _ => None,
            }
        })
        .collect()
}
