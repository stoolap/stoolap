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

/// The WHERE and SET of an UPDATE or DELETE, or the VALUES of an INSERT,
/// whose subqueries run prepared, compiled against its target's columns over
/// one set of blocks
#[derive(Debug)]
pub struct PreparedDml {
    pub(crate) validity: PlanValidity,
    /// The CTEs its context bound
    pub(super) cte_scope: CteScope,
    /// The target's columns at preparation
    pub(super) columns: CompactArc<Vec<String>>,
    /// Whether each row read carries its row id past its columns
    widen: bool,
    pub(super) blocks: PreparedBlocks,
    holes: HoleSet,
    where_: Option<PreparedWhere>,
    /// The access the WHERE's scan reads by, decided at preparation, for a
    /// WHERE whose scan no run adds conjuncts to
    pub(super) scan: Option<ScanChoice>,
    /// Each SET value with the column it writes
    sets: Vec<(usize, SharedProgram)>,
    /// Each VALUES row's programs, None for a value without a subquery
    values: Vec<Vec<Option<SharedProgram>>>,
    /// An INSERT's ON CONFLICT DO UPDATE, None without a subquery there
    pub(super) conflict: Option<PreparedConflict>,
    /// The RETURNING, None without a subquery there
    pub(super) returning: Option<PreparedReturning>,
    /// An UPDATE's CHECK constraints reading a column it sets, compiled by
    /// the first run that compiles them all
    checks: std::sync::OnceLock<Arc<Vec<super::dml::CompiledCheck>>>,
}

/// A statement's RETURNING values over the row it returns, one program for
/// each column of its result
#[derive(Debug)]
pub(super) struct PreparedReturning {
    /// The target's columns the row returned is laid out for
    pub(super) columns: CompactArc<Vec<String>>,
    /// The names of the result's columns, shared by every execution
    names: CompactArc<Vec<String>>,
    programs: Vec<SharedProgram>,
}

/// An INSERT's ON CONFLICT SET values and DO UPDATE WHERE, over the row
/// met joined with the excluded row
pub(super) struct PreparedConflict {
    /// The target's columns the joined row is laid out for
    pub(super) columns: CompactArc<Vec<String>>,
    upsert: Arc<super::dml::CompiledUpsert>,
}

impl std::fmt::Debug for PreparedConflict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedConflict")
            .field("columns", &self.columns)
            .finish_non_exhaustive()
    }
}

/// The ON CONFLICT DO UPDATE of `stmt`, an INSERT into `table` of `schema`
pub(crate) struct ConflictSites<'e> {
    pub(crate) table: &'e SmartString,
    pub(crate) schema: &'e Schema,
    pub(crate) stmt: &'e InsertStatement,
}

/// The RETURNING `values` of a statement writing `table` of `schema`
pub(crate) struct ReturningSites<'e> {
    pub(crate) table: &'e str,
    pub(crate) schema: &'e Schema,
    pub(crate) values: &'e [Expression],
}

/// The values of a RETURNING the family walks: each without its alias, a
/// `*` left out
pub(crate) fn returning_values(returning: &[Expression]) -> impl Iterator<Item = &Expression> {
    returning
        .iter()
        .map(unaliased)
        .filter(|value| !matches!(value, Expression::Star(_)))
}

impl Executor {
    /// RETURNING outside the prepared family cannot run subqueries.
    pub(in crate::executor) fn check_flat_returning(
        schema: &Schema,
        name: &str,
        returning: &[Expression],
    ) -> Result<()> {
        let scope = ScopeTable::of(SmartString::from(name), schema).for_returning();
        let chain = Chain { scopes: &[&scope] };
        for expr in returning_values(returning) {
            let mut checked = Ok(());
            crate::parser::reads::visit_column_refs(expr, &mut |read| {
                if checked.is_ok()
                    && let Ok(Some((depth, index))) = chain.bind_name(read)
                {
                    checked = chain.check_read(depth, index);
                }
            });
            checked?;
        }
        Ok(())
    }
}

impl PreparedDml {
    /// Prepare the WHERE, `sets`, `values`, `conflict` and `returning` of a
    /// statement over its target `schema`, named `scope_name`, for executions with
    /// `param_count` parameters; a view only its run names runs when `runs`
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare(
        executor: &Executor,
        ctx: &ExecutionContext,
        schema: &Schema,
        scope_name: &SmartString,
        where_clause: Option<&Expression>,
        sets: &[(usize, &Expression)],
        values: &[impl AsRef<[Expression]>],
        conflict: Option<&ConflictSites<'_>>,
        returning: Option<&ReturningSites<'_>>,
        (param_count, epoch, runs): (usize, u64, bool),
    ) -> Result<Self> {
        let targets = [schema.table_name.as_str()]
            .into_iter()
            .chain(conflict.map(|sites| sites.table.as_str()))
            .chain(returning.map(|sites| sites.table))
            .collect::<SmallVec<[&str; 3]>>();
        let conflict_exprs = conflict.into_iter().flat_map(|sites| {
            sites
                .stmt
                .update_expressions
                .iter()
                .chain(sites.stmt.update_where.as_deref())
        });
        let exprs = where_clause
            .into_iter()
            .chain(sets.iter().map(|(_, value)| *value))
            .chain(values.iter().flat_map(|row| row.as_ref()))
            .chain(conflict_exprs)
            .chain(returning.into_iter().flat_map(|sites| sites.values));
        let validity = executor.parts_validity(epoch, &targets, exprs);
        // An UPDATE's or DELETE's rows carry their row ids when it reads them;
        // an INSERT's have none yet
        let slot = values.is_empty()
            && conflict.is_none()
            && where_clause
                .into_iter()
                .chain(sets.iter().map(|(_, value)| *value))
                .chain(returning.into_iter().flat_map(|sites| sites.values))
                .any(expr_names_rowid);
        let scope = ScopeTable::of_table(scope_name.clone(), schema, slot)?;
        let scopes = [&scope];
        let chain = Chain { scopes: &scopes };
        let mut builder = Builder {
            executor,
            ctx,
            next_slot: param_count,
            subqueries: Vec::new(),
            max_param: 0,
            keeps_holes: false,
            where_slots: Vec::new(),
            projected_from: None,
            projected_reads: SmallVec::new(),
            ctes: Vec::new(),
            runs,
            trying: false,
        };
        let mut work = Rewritten::default();
        // A value that reads no row is computed once per run, as a run slot
        let mut run_slots = Vec::new();
        let where_parts = where_clause
            .map(|w| builder.statement_where(&chain, schema, w, &mut work, &mut run_slots))
            .transpose()?;
        let mut rewritten = Vec::with_capacity(sets.len());
        for (column, value) in sets {
            let mut value_work = Rewritten::default();
            let rewritten_value = builder.rewrite(&chain, None, value, &mut value_work)?;
            let value = if !value_work.reads_row
                && !is_leaf(value)
                && !volatile(value, global_registry())
            {
                let slot = builder.slot();
                run_slots.push((slot, rewritten_value));
                slot_parameter(slot)
            } else {
                rewritten_value
            };
            rewritten.push((*column, value));
        }
        let sets = rewritten;
        let mut rewritten_values = Vec::with_capacity(values.len());
        for row in values {
            let row = row.as_ref();
            let mut programs = Vec::with_capacity(row.len());
            for value in row {
                if matches!(value, Expression::Default(_)) {
                    programs.push(None);
                    continue;
                }
                let mut value_work = Rewritten::default();
                // Rewritten for its parameters too, so a slot never takes one not given
                let rewritten_value = builder.rewrite(&chain, None, value, &mut value_work)?;
                if !mentions_subquery(value) {
                    programs.push(None);
                    continue;
                }
                programs.push(Some(
                    if !value_work.reads_row
                        && !is_leaf(value)
                        && !volatile(value, global_registry())
                    {
                        let slot = builder.slot();
                        run_slots.push((slot, rewritten_value));
                        slot_parameter(slot)
                    } else {
                        rewritten_value
                    },
                ));
            }
            rewritten_values.push(programs);
        }
        // ON CONFLICT reads the row met and the excluded row, joined
        let joined = conflict
            .map(|sites| {
                let excluded = SmartString::from("excluded");
                // `excluded` names the excluded row, also when the target bears
                // that name; the target then has a name no qualifier can spell
                let target = if *sites.table == excluded {
                    SmartString::from(format!("{RESOLVED}{excluded}"))
                } else {
                    sites.table.clone()
                };
                // A bare name reads the row met; the excluded row only by its name
                let widens = Executor::conflict_widens(sites.schema, sites.stmt);
                let mut joined = ScopeTable::beside(
                    ScopeTable::of_table(target, sites.schema, widens)?,
                    ScopeTable::of(excluded, sites.schema),
                )
                .by_position();
                joined.bare = sites.schema.columns.len() + usize::from(widens);
                Ok::<_, Error>(joined)
            })
            .transpose()?;
        let mut conflict_parts = None;
        if let (Some(sites), Some(joined)) = (conflict, &joined) {
            let scopes = [joined];
            let chain = Chain { scopes: &scopes };
            let mut per_value = |builder: &mut Builder<'_>, value: &Expression| {
                let mut value_work = Rewritten::default();
                let rewritten_value = builder.rewrite(&chain, None, value, &mut value_work)?;
                if !value_work.reads_row && !is_leaf(value) && !volatile(value, global_registry()) {
                    let slot = builder.slot();
                    run_slots.push((slot, rewritten_value));
                    return Ok(slot_parameter(slot));
                }
                Ok::<_, Error>(rewritten_value)
            };
            let (site_sets, site_where) = Executor::conflict_sets(sites.schema, sites.stmt)?;
            let mut sets = Vec::with_capacity(site_sets.len());
            for (column, value) in &site_sets {
                sets.push((*column, per_value(&mut builder, value)?));
            }
            let where_ = site_where
                .as_ref()
                .map(|clause| per_value(&mut builder, clause))
                .transpose()?;
            conflict_parts = Some((sets, where_));
        }
        // RETURNING reads the row returned, `*` each of its columns
        let returning_scope = returning
            .map(|sites| {
                // The row returned has its id, an inserted one's included
                let slot = sites.values.iter().any(expr_names_rowid);
                ScopeTable::of_table(scope_name.clone(), sites.schema, slot)
                    .map(ScopeTable::for_returning)
            })
            .transpose()?;
        let mut returning_parts = None;
        if let (Some(sites), Some(returning_scope)) = (returning, &returning_scope) {
            let scopes = [returning_scope];
            let chain = Chain { scopes: &scopes };
            let mut values = Vec::with_capacity(sites.values.len());
            for value in sites.values.iter().map(unaliased) {
                if matches!(value, Expression::Star(_)) {
                    values.extend(
                        returning_scope
                            .shown(0..sites.schema.columns.len())
                            .map(|i| chain.column(0, i)),
                    );
                    continue;
                }
                let mut value_work = Rewritten::default();
                let rewritten_value = builder.rewrite(&chain, None, value, &mut value_work)?;
                if !value_work.reads_row && !is_leaf(value) && !volatile(value, global_registry()) {
                    let slot = builder.slot();
                    run_slots.push((slot, rewritten_value));
                    values.push(slot_parameter(slot));
                    continue;
                }
                values.push(rewritten_value);
            }
            returning_parts = Some(values);
        }
        let mut read_as = KeyMap::default();
        if let Some(parts) = &where_parts {
            parts.read_as(schema, &mut read_as);
        }
        let own = CompileContext::bound(global_registry())
            .with_prepared_subqueries()
            .with_read_as(&read_as);
        let where_program = where_parts
            .as_ref()
            .map(|parts| parts.programs(|expr| compile_with(&own, expr)))
            .transpose()?;
        let sets = sets
            .iter()
            .map(|(column, value)| compile_with(&own, value).map(|p| (*column, p)))
            .collect::<Result<Vec<_>>>()?;
        let values = rewritten_values
            .iter()
            .map(|row| {
                row.iter()
                    .map(|value| value.as_ref().map(|v| compile_with(&own, v)).transpose())
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        let prepared_conflict = match (conflict, &joined, conflict_parts) {
            (Some(sites), Some(_), Some((sets, where_))) => {
                let over_joined =
                    CompileContext::bound(global_registry()).with_prepared_subqueries();
                let updates = sets
                    .iter()
                    .map(|(index, value)| {
                        let column = &sites.schema.columns[*index];
                        compile_with(&over_joined, value)
                            .map(|p| (*index, column.data_type, column.vector_dimensions, p))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let where_ = where_
                    .as_ref()
                    .map(|clause| compile_with(&over_joined, clause))
                    .transpose()?;
                Some(PreparedConflict {
                    columns: sites.schema.column_names_arc(),
                    upsert: Arc::new(Executor::upsert_of(
                        sites.schema,
                        updates,
                        where_,
                        Executor::conflict_widens(sites.schema, sites.stmt),
                    )?),
                })
            }
            _ => None,
        };
        let prepared_returning = match (returning, &returning_scope, returning_parts) {
            (Some(sites), Some(_), Some(values)) => {
                let over_returned =
                    CompileContext::bound(global_registry()).with_prepared_subqueries();
                let columns = sites.schema.column_names_arc();
                Some(PreparedReturning {
                    names: CompactArc::new(Executor::returning_names(sites.values, &columns)),
                    columns,
                    programs: values
                        .iter()
                        .map(|value| compile_with(&over_returned, value))
                        .collect::<Result<Vec<_>>>()?,
                })
            }
            _ => None,
        };
        let run_slots = run_slots
            .iter()
            .map(|(slot, value)| compile_with(&own, value).map(|p| (*slot, p)))
            .collect::<Result<Vec<_>>>()?;
        // Every slot is read for a row the statement writes: its error is raised there
        for (slot, _) in &run_slots {
            if !builder.where_slots.contains(slot) {
                builder.where_slots.push(*slot);
            }
        }
        let (blocks, holes) = builder.finish(param_count, run_slots)?;
        let where_ = where_parts
            .zip(where_program)
            .map(|(parts, program)| parts.prepare(program, &blocks, schema, scope.widens()));
        // The access the WHERE's scan reads by, decided once by the rule, as
        // a prepared SELECT's is, a block's answer read as a run slot: a run
        // that adds a set's or a narrowing's conjuncts decides over them
        let scan = where_
            .as_ref()
            .filter(|where_| where_.sets.is_empty() && where_.narrowing.is_none())
            .and_then(|where_| {
                let store = executor.engine.get_version_store(&schema.table_name).ok()?;
                Some(scan_choice(&store, schema, where_.pushdown.as_ref(), false))
            });
        Ok(Self {
            validity,
            cte_scope: ctx.cte_scope(),
            columns: schema.column_names_arc(),
            widen: scope.widens(),
            blocks,
            holes,
            where_,
            scan,
            sets,
            values,
            conflict: prepared_conflict,
            returning: prepared_returning,
            checks: std::sync::OnceLock::new(),
        })
    }
}

/// The tables a prepared UPDATE's or DELETE's blocks read, opened before
/// the statement writes, and the context they read under
pub(crate) struct DmlTables {
    pub(super) tables: BlockTables,
    /// The context the blocks read under, None without a block
    pub(super) inner_ctx: Option<ExecutionContext>,
}

/// The rows an UPDATE may write, each asked its WHERE as it is written
/// unless the scan took it whole
pub(crate) enum Candidates {
    /// The scan proves that no row passes
    Pruned,
    /// The rows a set test's keys name, by row id
    Keyed(Vec<i64>),
    /// A scan narrowed by the conjuncts without a subquery
    Scan(Option<Box<dyn StorageExpr>>),
    /// A scan that takes the whole WHERE: its rows pass it
    Whole(Option<Box<dyn StorageExpr>>),
}

/// One execution of a prepared UPDATE or DELETE over its target's rows
pub(crate) struct DmlRunner<'a> {
    runner: PreparedRunner<'a>,
    prepared: &'a PreparedDml,
}

impl<'a> DmlRunner<'a> {
    /// A run of `prepared` for a target of about `rows` rows, its run slots
    /// computed before the statement reads a row
    pub(crate) fn new(
        executor: &'a Executor,
        prepared: &'a PreparedDml,
        ctx: &'a ExecutionContext,
        tables: DmlTables,
        rows: usize,
    ) -> Result<Self> {
        let mut runner = PreparedRunner::new(
            executor,
            &prepared.blocks,
            &prepared.holes,
            ctx,
            tables
                .inner_ctx
                .map_or(std::borrow::Cow::Borrowed(ctx), std::borrow::Cow::Owned),
            tables.tables,
            Some(rows),
            None,
        );
        runner.fill_run_slots()?;
        Ok(Self { runner, prepared })
    }

    /// `program` bound to all the run knows now, see [`PreparedRunner::bind`]
    pub(crate) fn bind(&self, program: &SharedProgram) -> Bound {
        self.runner.bind(program)
    }

    /// `bound`'s program, bound again when a block was read since
    pub(crate) fn current<'b>(&self, bound: &'b mut Bound) -> &'b SharedProgram {
        self.runner.current(bound)
    }

    /// Whether the statement's programs read a row with its row id past its
    /// columns
    pub(crate) fn widens(&self) -> bool {
        self.prepared.widen
    }

    /// What the statement's programs read for `row`: its parameters, its
    /// run slots and its blocks
    pub(crate) fn context<'r>(&'r self, row: &'r Row) -> ExecuteContext<'r> {
        self.runner
            .exec_over(row, &self.runner.base)
            .with_subquery_executor(&self.runner)
    }

    /// Whether the row of `exec` passes the WHERE; every row passes a
    /// statement without one
    pub(crate) fn matches(&self, vm: &mut ExprVM, exec: &ExecuteContext) -> Result<bool> {
        match &self.prepared.where_ {
            Some(where_) => self.runner.passes(vm, &where_.whole, exec),
            None => Ok(true),
        }
    }

    /// The rows of `table` the WHERE may pass, read as a prepared SELECT
    /// reads them but not yet asked the WHERE
    pub(crate) fn candidates(
        &self,
        table: &dyn Table,
        ctx: &ExecutionContext,
    ) -> Result<Candidates> {
        let Some(where_) = &self.prepared.where_ else {
            return Ok(Candidates::Whole(None));
        };
        let Some(scan) = self.runner.where_scan(where_, None, None, table, ctx)? else {
            return Ok(Candidates::Pruned);
        };
        if let Some((rows, _)) = self.runner.narrowed_rows(where_.narrowing, table, None)? {
            return Ok(Candidates::Keyed(
                rows.into_iter().map(|(id, _)| id).collect(),
            ));
        }
        // The scan takes the narrowing's own set once it declined
        let scan = match where_.narrowing_set {
            Some(slot) => self
                .runner
                .where_scan(where_, None, Some(slot), table, ctx)?,
            None => Some(scan),
        };
        Ok(match scan {
            Some((storage_expr, true, ..)) => Candidates::Whole(storage_expr),
            Some((storage_expr, ..)) => Candidates::Scan(storage_expr),
            None => Candidates::Pruned,
        })
    }

    /// The access the WHERE's scan reads `target` by, decided at preparation;
    /// None when it was decided over another store than the one `target`
    /// reads, or not decided, which leaves it to the run
    pub(crate) fn access(&self, target: &dyn Table) -> Option<ScanAccess<'a>> {
        self.prepared.scan.as_ref()?.access(target, false)
    }

    /// The scan of `table` that takes the whole WHERE, found without reading
    /// a row: None when a narrowing reads the rows or the scan takes part
    pub(crate) fn whole_scan(
        &self,
        table: &dyn Table,
        ctx: &ExecutionContext,
    ) -> Result<Option<Option<Box<dyn StorageExpr>>>> {
        let Some(where_) = &self.prepared.where_ else {
            return Ok(Some(None));
        };
        if where_.narrowing.is_some() {
            return Ok(None);
        }
        Ok(
            match self.runner.where_scan(where_, None, None, table, ctx)? {
                Some((storage_expr, true, ..)) => Some(storage_expr),
                _ => None,
            },
        )
    }

    /// Hand `keep` the row id and row of each row of `table` the WHERE
    /// passes, read as a prepared SELECT reads its rows: through its
    /// narrowing, or a scan the conjuncts without a subquery narrow
    pub(crate) fn passing_rows(
        &self,
        table: &dyn Table,
        ctx: &ExecutionContext,
        mut keep: impl FnMut(i64, Row),
    ) -> Result<()> {
        let Some(where_) = &self.prepared.where_ else {
            return Err(Error::internal("a prepared statement without WHERE"));
        };
        let mut each = |id: i64, _: u64, row: Row| {
            keep(id, row);
            true
        };
        match self.runner.passing_rows(
            (where_, self.prepared.scan.as_ref()),
            None,
            table,
            ctx,
            None,
            (Take::Kept, false),
            &mut each,
        )? {
            Passing::Pruned | Passing::Read => Ok(()),
            Passing::Answers(_) | Passing::Scan(_) | Passing::Filtered(..) => Err(Error::internal(
                "a statement without a LIMIT read the scan's answers",
            )),
        }
    }

    /// Each SET value's program with the column it writes
    pub(crate) fn sets(&self) -> &'a [(usize, SharedProgram)] {
        &self.prepared.sets
    }

    /// The CHECK constraints of `schema` reading a column the SET writes,
    /// compiled by the first run that compiles them all, held for the next
    pub(crate) fn update_checks(
        &self,
        schema: &Schema,
    ) -> Result<Arc<Vec<super::dml::CompiledCheck>>> {
        if let Some(checks) = self.prepared.checks.get() {
            return Ok(Arc::clone(checks));
        }
        let sets = &self.prepared.sets;
        let checks = super::dml::checks_reading(super::dml::compile_check_programs(schema)?, |c| {
            sets.iter().any(|(at, _)| *at == c)
        });
        Ok(Arc::clone(
            self.prepared.checks.get_or_init(|| Arc::new(checks)),
        ))
    }

    /// The programs of each VALUES row, None for a value without a subquery
    pub(crate) fn values(&self) -> &'a [Vec<Option<SharedProgram>>] {
        &self.prepared.values
    }

    /// The ON CONFLICT DO UPDATE, its programs over the row met joined with
    /// the excluded row; None without a prepared one
    pub(crate) fn conflict_upsert(&self) -> Option<&'a Arc<super::dml::CompiledUpsert>> {
        self.prepared
            .conflict
            .as_ref()
            .map(|conflict| &conflict.upsert)
    }

    /// The RETURNING's programs over the row returned, one for each column
    /// of its result; None without a prepared one
    pub(crate) fn returning(&self) -> Option<&'a [SharedProgram]> {
        self.prepared
            .returning
            .as_ref()
            .map(|returning| returning.programs.as_slice())
    }

    /// The names of the RETURNING's result columns; None without a
    /// prepared RETURNING
    pub(crate) fn returning_names(&self) -> Option<&'a CompactArc<Vec<String>>> {
        self.prepared
            .returning
            .as_ref()
            .map(|returning| &returning.names)
    }
}
