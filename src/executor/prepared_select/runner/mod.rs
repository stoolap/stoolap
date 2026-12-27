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

mod blocks;
mod late;

pub(crate) use late::LateSets;

/// One execution of a prepared statement. Each subquery has its own
/// parameter buffer: the statement's parameters, then every slot, its
/// parent's values copied in before its own holes are filled
pub(crate) struct PreparedRunner<'a> {
    executor: &'a Executor,
    pub(super) prepared: &'a PreparedBlocks,
    /// The holes of the statement's own blocks
    holes: &'a HoleSet,
    /// The statement's own context, whose view and parameters a kept answer is of
    statement: &'a ExecutionContext,
    /// The rows the statement asks its blocks for, by its hint; a join
    /// knows them only once a site has them
    statement_rows: Cell<Option<usize>>,
    /// The rows the statement stops at, when no ORDER BY reads them all
    statement_limit: Option<i64>,
    /// The statement's parameters, then its run slots; the other slots NULL
    pub(super) base: ParamVec,
    /// The WHERE's run slots whose value failed, NULL in `base`; boxed, as
    /// a run seldom has one
    pub(super) failed_slots: Option<Box<FailedSlots>>,
    /// The first error of a named window's run slots, which the window
    /// raises once it runs over a row
    window_failure: Option<Box<Error>>,
    transaction_id: Option<u64>,
    /// The context the subqueries read their tables under; a statement
    /// without one lends its own
    pub(super) ctx: std::borrow::Cow<'a, ExecutionContext>,
    /// Each subquery's table, opened before the run reads a row
    tables: BlockInputs,
    /// [`BlockTables::schema_epoch`]
    schema_epoch: u64,
    /// Each subquery's state for this run, by its id
    blocks: Vec<BlockState>,
    /// The WHERE's programs bound to the run, each once a row asks it, by
    /// [`WhereRest`]; boxed, as a larger runner costs a point query its move
    where_bound: OnceCell<Box<[OnceCell<RefCell<Bound>>; 4]>>,
    /// The statement is a side a join with a limit may stop reading early,
    /// so a scan it streams may read an index's rows as they are asked for
    pub(super) first_rows: bool,
}

/// A statement program bound to its run's parameters and run slots and to
/// the uncorrelated blocks read when it was bound
pub(crate) struct Bound {
    source: SharedProgram,
    pub(super) program: SharedProgram,
    /// The uncorrelated block ops not read when it was bound
    pub(super) pending: SmallVec<[Op; 2]>,
}

impl Bound {
    /// Whether the program still asks the run a block: one that does not
    /// answers a row without it
    #[inline]
    pub(super) fn asks_the_run(&self) -> bool {
        self.program.has_subqueries()
    }
}

/// What one run keeps for one subquery
struct BlockState {
    buffer: RefCell<ParamVec>,
    vm: RefCell<ExprVM>,
    /// Its pushed comparisons, given each call's values in place
    bound: RefCell<Option<BoundPushdown>>,
    /// The index plan the access rule picks for `bound`, whose shape the
    /// calls keep: decided on the first call that scans by it
    access: std::cell::OnceCell<Option<crate::storage::mvcc::index_plan::IndexPlan>>,
    /// An uncorrelated block's value, once computed
    value: RefCell<Option<Value>>,
    /// How many times its buffer was filled in this run
    fills: std::cell::Cell<u64>,
    /// A block reading only its ancestors' values: its answer, by the parent's fill
    answered: RefCell<Option<(u64, BlockAnswer)>>,
    /// A keyed EXISTS or IN block's choice, once made
    keyed_choice: std::cell::Cell<Option<bool>>,
    /// The candidates its probes may still read, when its WHERE asks more
    /// than its keys: this run's, or every run's over unchanged tables
    probe_left: RefCell<Option<Arc<AtomicUsize>>>,
    /// The call's candidates were counted into `count_ids`, for its probe
    /// to read them and no others
    counted: std::cell::Cell<bool>,
    keyed_set: RefCell<Option<CompactArc<ExistsKeys>>>,
    /// A value block's members: an uncorrelated block's, or a keyed IN
    /// block's grouped by key, set once per run
    members: std::cell::OnceCell<BlockAnswer>,
    /// The error a read of an uncorrelated block's value, of the members or
    /// of the keyed set raised in this run, which every row that needs them
    /// raises without reading again
    read_error: RefCell<Option<Error>>,
    /// The slots whose value raised an error for this call, its parent's
    /// included: an EXISTS or value block raises one only on a candidate
    failed: RefCell<FailedSlots>,
    /// A keyed grouped block's slot rows by key, once read
    grouped: RefCell<Option<GroupedKeys>>,
    /// The VM a grouped block's calls read their inputs with
    feed_vm: RefCell<Option<ExprVM>>,
    /// The row a primary key equality read by key, kept for the next call
    point_rows: RefCell<RowVec>,
    /// The row ids an index count reads, kept for the next call
    count_ids: RefCell<Option<Box<CountIds>>>,
    /// A cut block's LIMIT and OFFSET, read on its first call
    counts: std::cell::OnceCell<(Option<usize>, usize)>,
}

/// The row ids of one index probe and the scratch it reads them with
type CountIds = (Vec<i64>, ProbeScratch);

/// The most row ids an index count keeps room for between calls
pub(super) const COUNT_IDS_KEPT: usize = 4096;

impl<'a> PreparedRunner<'a> {
    /// Every subquery's table as `inner_ctx` reads it, through `through`
    /// when given, or None when one no longer holds the columns its
    /// programs were prepared for
    pub(super) fn open_tables(
        executor: &Executor,
        prepared: &PreparedBlocks,
        inner_ctx: &ExecutionContext,
        through: Option<&dyn Transaction>,
    ) -> Result<Option<BlockTables>> {
        Self::open_tables_of(executor, prepared, inner_ctx, through, |_| true)
    }

    /// [`Self::open_tables`] for the subqueries `reads` names by their ids;
    /// the run asks no other
    fn open_tables_of(
        executor: &Executor,
        prepared: &PreparedBlocks,
        inner_ctx: &ExecutionContext,
        through: Option<&dyn Transaction>,
        reads: impl Fn(usize) -> bool,
    ) -> Result<Option<BlockTables>> {
        let schema_epoch = executor.engine.schema_epoch();
        let mut tables = BlockInputs::with_capacity(prepared.subqueries.len());
        for (index, sq) in prepared.subqueries.iter().enumerate() {
            if !reads(index) {
                tables.push(None);
                continue;
            }
            if let Some(source) = &sq.source {
                if matches!(source, BlockSource::Function(..))
                    && sq.order.as_ref().is_some_and(|order| {
                        order.limit.is_some()
                            || order.offset.is_some()
                            || matches!(sq.answer, Answer::Exists(_))
                    })
                {
                    tables.push(Some(BlockInput::Function(Box::default())));
                    continue;
                }
                let input = match source.lazy() {
                    true => match executor.source_holds(source)? {
                        true => BlockInput::Lazy(std::cell::OnceCell::new()),
                        false => return Ok(None),
                    },
                    false => match executor.source_rows(source, &sq.schema, inner_ctx)? {
                        Some(rows) => BlockInput::Rows(rows),
                        None => return Ok(None),
                    },
                };
                tables.push(Some(input));
                continue;
            }
            // A block run as a statement of its own opens its table itself
            let (Some(name), false) = (&sq.table, sq.runs_alone()) else {
                tables.push(None);
                continue;
            };
            let table = executor.prepared_table(name, inner_ctx, through)?;
            if table.schema().columns != sq.schema.columns {
                return Ok(None);
            }
            tables.push(Some(BlockInput::Table(table)));
        }
        Ok(Some(BlockTables {
            inputs: tables,
            schema_epoch,
        }))
    }

    /// Sets the rows a join's site asks its blocks for, before its first ask
    pub(crate) fn ask_rows(&self, rows: Option<usize>) {
        self.statement_rows.set(rows);
    }

    /// The rows block `index` reads, through `expr` when its scan takes one:
    /// its table's, its source's, which no pushdown reaches, or the one row
    /// without columns of a block without FROM
    fn scan(&self, index: usize, expr: Option<&dyn StorageExpr>) -> Result<Box<dyn Scanner>> {
        let scan = self.block_scan(index, expr)?;
        Ok(self.widened_block(index, scan))
    }

    /// `scan` of block `index`, its rows widened when the block reads them so
    fn widened_block(&self, index: usize, scan: Box<dyn Scanner>) -> Box<dyn Scanner> {
        let table = matches!(self.tables[index], Some(BlockInput::Table(_)));
        match table && self.prepared.subqueries[index].widen {
            true => Box::new(Widened {
                scan,
                row: Row::new(),
            }),
            false => scan,
        }
    }

    /// [`Self::scan`] before widening
    fn block_scan(&self, index: usize, expr: Option<&dyn StorageExpr>) -> Result<Box<dyn Scanner>> {
        match &self.tables[index] {
            // A probe within budget reads the candidates it was charged with
            Some(BlockInput::Table(table)) if self.blocks[index].counted.replace(false) => {
                let held = self.blocks[index].count_ids.borrow();
                let ids = held.as_ref().map_or(&[][..], |held| held.0.as_slice());
                let deadline = self.ctx.deadline_of_call();
                let rows = match expr {
                    Some(expr) => table.fetch_rows_by_ids(ids, expr, deadline)?,
                    None => table.fetch_rows_by_ids(ids, &ConstBoolExpr::true_expr(), deadline)?,
                };
                Ok(Box::new(PointRows { rows, at: None }))
            }
            Some(BlockInput::Table(table)) => {
                let access = match expr {
                    Some(expr) => self.blocks[index]
                        .access
                        .get_or_init(|| table.index_plan(expr))
                        .as_ref()
                        .map_or(ScanAccess::Seq, ScanAccess::Index),
                    None => ScanAccess::Seq,
                };
                let columns = &self.prepared.subqueries[index].column_indices;
                table.scan_access(access, columns, None, expr, self.ctx.deadline_of_call())
            }
            Some(BlockInput::Rows(rows)) => Ok(Box::new(PointRows {
                rows: CompactArc::clone(rows),
                at: None,
            })),
            Some(BlockInput::Lazy(read)) => Ok(Box::new(PointRows {
                rows: CompactArc::clone(self.lazy_rows(index, read)?),
                at: None,
            })),
            Some(BlockInput::Function(args)) => self.block_function_scan(index, args, None),
            None => Ok(Box::new(OneRow {
                row: Row::new(),
                read: false,
            })),
        }
    }

    /// A cut table function opens a stream for this call over its kept arguments
    fn block_function_scan(
        &self,
        index: usize,
        input: &FunctionInput,
        first: Option<usize>,
    ) -> Result<Box<dyn Scanner>> {
        let sq = &self.prepared.subqueries[index];
        let Some(BlockSource::Function(function, ..)) = &sq.source else {
            return Err(Error::internal("a function scan has no table function"));
        };
        let filter = sq.order.as_ref().and_then(|o| o.function_filter.as_deref());
        let registry = global_registry();
        let params = self.blocks[index].buffer.borrow();
        let failed = self.blocks[index].failed.borrow();
        let empty = Row::new();
        let exec = self.exec_over(&empty, &params).with_failed(&failed);
        let mut vm = ExprVM::new();
        let mut value = |expr: &Expression| match expr {
            Expression::Parameter(param) if param.index > 0 => {
                exec.param_ref(param.index - 1).ok().cloned()
            }
            expr => extract_literal_value(expr).or_else(|| {
                let program = compile_with(&CompileContext::bound(registry), expr).ok()?;
                vm.execute(&program, &exec).ok()
            }),
        };
        if filter.is_some_and(|filter| {
            super::query::any_constant_term(filter, registry, &mut |expr| {
                matches!(value(expr), Some(Value::Boolean(false) | Value::Null(_)))
            })
        }) {
            // The function's columns are checked as on a call that reads it
            if !source_fits(&Executor::tvf_columns(function)?, &sq.schema) {
                return Err(Error::SchemaChanged {
                    table: function.function.value.to_string(),
                });
            }
            return Ok(Box::new(PointRows {
                rows: RowVec::new(),
                at: None,
            }));
        }
        let range = filter.and_then(|filter| {
            Executor::tvf_range_hint(
                filter,
                |expr| bound_column(expr) == Some(0),
                |expr| statement_constant(expr, registry).then(|| value(expr))?,
            )
        });
        let read_arguments = || {
            input
                .arguments
                .get_or_init(|| Executor::tvf_arguments(function, &self.ctx))
                .clone()
        };
        // The function and this call's arguments narrowed to its range, and
        // whether the range moved them
        let mut narrowed = None;
        if let Some(range) = range {
            let tvf = Executor::tvf_of(function)?;
            let mut arguments = read_arguments()?;
            Executor::narrow_tvf_arguments(&*tvf, &mut arguments, Some(range));
            let written = input
                .arguments
                .get()
                .and_then(|written| written.as_ref().ok());
            // Stored identity, not SQL equality: 1.0 and 1 are equal in SQL,
            // yet a function may give them different rows
            let narrows = !written.is_some_and(|written| {
                written.len() == arguments.len()
                    && written
                        .iter()
                        .zip(&arguments)
                        .all(|(written, narrowed)| written.stored_identical(narrowed))
            });
            narrowed = Some((tvf, arguments, narrows));
        }
        // Calls whose range leaves the arguments as written read one stream:
        // each row is made once, by the first call that reaches it. One whose
        // constant term keeps no row returned above
        let shares = !narrowed.as_ref().is_some_and(|(.., narrows)| *narrows) && !sq.uncorrelated();
        if shares
            && let Some((count, made)) = input.made.get()
            && *count == first
        {
            super::result::OrderLimitPath::PreparedFunctionCut.taken();
            // A stream that ended without an error has made all its rows
            let ended = made.lock();
            if ended.rest.is_none() && ended.error.is_none() {
                let rows = Arc::clone(&ended.rows);
                return Ok(Box::new(PointRows { rows, at: None }));
            }
            drop(ended);
            return Ok(Box::new(MadeScanner::new(made)));
        }
        let (tvf, arguments) = match narrowed {
            Some((tvf, arguments, _)) => (tvf, arguments),
            None => (Executor::tvf_of(function)?, read_arguments()?),
        };
        let (rows, columns) =
            Executor::generate_tvf(function, &*tvf, &arguments, &self.ctx, first)?;
        if !source_fits(&columns, &sq.schema) {
            return Err(Error::SchemaChanged {
                table: function.function.value.to_string(),
            });
        }
        super::result::OrderLimitPath::PreparedFunctionCut.taken();
        if shares && input.made.get().is_none() {
            let made = Arc::new(parking_lot::Mutex::new(MadeRows {
                rows: Arc::new(Vec::new()),
                rest: Some(rows),
                error: None,
            }));
            let _ = input.made.set((first, Arc::clone(&made)));
            return Ok(Box::new(MadeScanner::new(&made)));
        }
        Ok(Box::new(rows))
    }

    /// The rows of block `index`'s source, read on the first call that needs them
    fn lazy_rows<'c>(
        &self,
        index: usize,
        read: &'c std::cell::OnceCell<SourceRows>,
    ) -> Result<&'c SourceRows> {
        if read.get().is_none() {
            let sq = &self.prepared.subqueries[index];
            let source = sq
                .source
                .as_ref()
                .ok_or_else(|| Error::internal("a block read lazily without a source"))?;
            let rows = self
                .executor
                .source_rows(source, &sq.schema, &self.ctx)?
                .ok_or_else(|| Error::internal("a block source's columns changed in its run"))?;
            let _ = read.set(rows);
        }
        read.get()
            .ok_or_else(|| Error::internal("a block source left unread"))
    }

    /// [`Self::scan`] through the block's own bound pushdown `expr`: a
    /// primary key equality bound to an integer reads that key's row, the
    /// whole pushdown its filter, so it passes the rows the scan would
    fn point_or_scan(
        &self,
        index: usize,
        expr: Option<&dyn StorageExpr>,
    ) -> Result<Box<dyn Scanner>> {
        let sq = &self.prepared.subqueries[index];
        let table = self.tables[index].as_ref().and_then(BlockInput::table);
        if let (Some(point), Some(expr), Some(table)) = (sq.point, expr, table) {
            let params = self.blocks[index].buffer.borrow();
            if let Some(Value::Integer(key)) = sq.pushdown[point].value(&params) {
                let rows = table.fetch_rows_by_ids(&[key], expr, Deadline::NONE)?;
                KeyReadPath::BlockPointRows.taken();
                return Ok(self.widened_block(index, Box::new(PointRows { rows, at: None })));
            }
        }
        self.scan(index, expr)
    }

    /// The first `keep` rows of block `index` in the order of its one key,
    /// from the table's top-k read under the call's bound pushdown, which is
    /// its whole WHERE; None when the key is no column, the call's candidates
    /// were counted already, a primary key equality names its one row, the
    /// transaction wrote to the table, no index walks the rows in that order,
    /// or the table cannot read them in that order
    fn top_rows(&self, index: usize, order: &BlockOrder, keep: usize) -> Result<Option<RowVec>> {
        let (Some(column), [(_, ascending, nulls)]) = (order.column, order.keys.as_slice()) else {
            return Ok(None);
        };
        let sq = &self.prepared.subqueries[index];
        if keep == usize::MAX || self.blocks[index].counted.get() || sq.point.is_some() {
            return Ok(None);
        }
        let table = self.tables[index].as_ref().and_then(BlockInput::table);
        let bound = self.blocks[index].bound.borrow();
        let (Some(table), Some(expr), Some(read)) = (
            table,
            bound.as_ref().map(BoundPushdown::expr),
            sq.schema.columns.get(column),
        ) else {
            return Ok(None);
        };
        // A transaction's own rows are in no index the read walks
        if table.has_local_changes() {
            return Ok(None);
        }
        // No index walks a FLOAT key in order
        if read.data_type == DataType::Float {
            return Ok(None);
        }
        // Without a walk, an index on the WHERE's equality picks the rows
        // the conditions pass, where the volumes' top-k read would take every
        // row group the key's bounds admit
        let Some(walk) = table.top_k_walk(expr, &read.name) else {
            return Ok(None);
        };
        let rows = table.scan_top_k(
            Some(&walk),
            true,
            Some(expr),
            &read.name,
            *ascending,
            crate::core::value::nulls_first(*ascending, *nulls),
            keep,
            0,
            None,
            self.ctx.deadline_of_call(),
        )?;
        // A read whose last charge read no clock is checked once more
        self.ctx.check_deadline()?;
        if rows.is_some() {
            super::result::OrderLimitPath::PreparedBlockTopK.taken();
        }
        Ok(rows)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        executor: &'a Executor,
        prepared: &'a PreparedBlocks,
        holes: &'a HoleSet,
        ctx: &'a ExecutionContext,
        inner_ctx: std::borrow::Cow<'a, ExecutionContext>,
        tables: BlockTables,
        statement_rows: Option<usize>,
        statement_limit: Option<i64>,
    ) -> Self {
        let mut base: ParamVec = ctx.params().iter().cloned().collect();
        base.resize(prepared.slot_count, Value::null_unknown());
        let count = prepared.subqueries.len();
        Self {
            executor,
            prepared,
            holes,
            statement: ctx,
            statement_rows: Cell::new(statement_rows),
            statement_limit,
            blocks: (0..count)
                .map(|_| BlockState {
                    buffer: RefCell::new(base.clone()),
                    vm: RefCell::new(ExprVM::new()),
                    bound: RefCell::new(None),
                    access: std::cell::OnceCell::new(),
                    value: RefCell::new(None),
                    fills: std::cell::Cell::new(0),
                    answered: RefCell::new(None),
                    keyed_choice: std::cell::Cell::new(None),
                    probe_left: RefCell::new(None),
                    counted: std::cell::Cell::new(false),
                    keyed_set: RefCell::new(None),
                    members: std::cell::OnceCell::new(),
                    read_error: RefCell::new(None),
                    failed: RefCell::new(SmallVec::new()),
                    grouped: RefCell::new(None),
                    feed_vm: RefCell::new(None),
                    point_rows: RefCell::new(RowVec::new()),
                    count_ids: RefCell::new(None),
                    counts: std::cell::OnceCell::new(),
                })
                .collect(),
            base,
            failed_slots: None,
            window_failure: None,
            transaction_id: ctx.transaction_id(),
            ctx: inner_ctx,
            tables: tables.inputs,
            schema_epoch: tables.schema_epoch,
            where_bound: OnceCell::new(),
            first_rows: false,
        }
    }

    /// Read the members of each uncorrelated block of `ids` now, which keeps
    /// them for every row that asks later
    pub(super) fn read_ahead(&self, ids: &[u16], holes: &HoleSet) -> Result<()> {
        let empty = Row::new();
        let caller = self.exec_over(&empty, &self.base);
        for &id in ids {
            let width = self.prepared.subqueries[usize::from(id)].member_width();
            let nulls: SmallVec<[Value; 2]> = smallvec::smallvec![Value::null_unknown(); width];
            self.members_answer(usize::from(id), &nulls, &caller, holes)?;
        }
        Ok(())
    }

    /// The statement's run slots, each computed once over no row before the
    /// rows. A WHERE slot's error is kept for a row that reads the slot; any
    /// other's is the statement's
    pub(super) fn fill_run_slots(&mut self) -> Result<()> {
        if self.prepared.run_slots.is_empty() {
            return Ok(());
        }
        let mut computed: SmallVec<[(usize, Result<Value>); 4]> = SmallVec::new();
        {
            let empty = Row::new();
            let mut vm = ExprVM::new();
            let exec = self
                .exec_over(&empty, &self.base)
                .with_subquery_executor(self);
            for (slot, program) in &self.prepared.run_slots {
                let value = vm.execute(program, &exec);
                let raised = value.is_err()
                    && !self.prepared.where_slots.contains(slot)
                    && !self.prepared.window_slots.contains(slot);
                computed.push((*slot, value));
                if raised {
                    break;
                }
            }
        }
        for (slot, value) in computed {
            match value {
                Ok(value) => self.base[slot] = value,
                Err(e) if self.prepared.where_slots.contains(&slot) => {
                    let e = deferred(e)?;
                    self.failed_slots.get_or_insert_default().push((slot, e));
                }
                Err(e) if self.prepared.window_slots.contains(&slot) => {
                    let e = deferred(e)?;
                    self.window_failure.get_or_insert_with(|| Box::new(e));
                }
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    /// A VALUES row or a table function's arguments, `programs` computed over
    /// no row once the run slots are filled, reading the blocks
    pub(super) fn source_row(&self, programs: &[SharedProgram]) -> Result<Row> {
        let empty = Row::new();
        let mut vm = ExprVM::new();
        let exec = self
            .exec_over(&empty, &self.base)
            .with_subquery_executor(self);
        let values = programs
            .iter()
            .map(|program| vm.execute(program, &exec))
            .collect::<Result<Vec<_>>>()?;
        Ok(Row::from_values(values))
    }

    /// The rows of `function`, whose arguments are `programs`, made as they
    /// are read, as the statement's WHERE and `first` let its read cut them
    pub(super) fn function_rows(
        &self,
        function: &FunctionTableSource,
        programs: &[SharedProgram],
        where_clause: Option<&Expression>,
        first: Option<usize>,
        ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        // Computed only where the WHERE lets the function give a row
        let arguments = || self.source_row(programs).map(Row::into_values);
        let (rows, _) =
            self.executor
                .tvf_rows(function, Some(&arguments), where_clause, first, ctx)?;
        Ok(rows)
    }

    /// The WHERE's run slots whose value failed in this run
    pub(super) fn slot_failures(&self) -> &[(usize, Error)] {
        self.failed_slots.as_deref().map_or(&[], SmallVec::as_slice)
    }

    /// A context of this run over `row`, reading `params`: the statement's
    /// or a block's, its slots numbered as the statement's
    pub(super) fn exec_over<'s>(&'s self, row: &'s Row, params: &'s [Value]) -> ExecuteContext<'s> {
        ExecuteContext::new(row)
            .with_run(params, self.transaction_id, None)
            .with_failed(self.slot_failures())
    }

    /// Whether `row` passes `condition`, a program over the statement's row
    /// The rows of `scan` that `bound` passes, each row read charged against
    /// the deadline; as many rows as the parallel filter takes are judged on
    /// the thread pool, as the general path judges them
    pub(super) fn drain(&self, mut scan: Box<dyn Scanner>, bound: Option<Bound>) -> Result<RowVec> {
        let mut rows = RowVec::with_capacity(scan.estimated_count().unwrap_or(64));
        while scan.next() {
            self.ctx.charge(DeadlineSite::Scan, 1)?;
            rows.push((scan.current_row_id(), scan.take_row()));
        }
        if let Some(err) = scan.err() {
            return Err(err.clone());
        }
        if let Some(mut bound) = bound {
            self.judge(&mut rows, &mut bound, None)?;
        }
        Ok(rows)
    }

    /// Keeps the rows of `rows` that `bound` passes, in order, or moves them
    /// onto `onto`, leaving `rows` an empty buffer; as many rows as the
    /// parallel filter takes are judged on the thread pool, as the general
    /// path judges them. Rows are judged here, in order, until the sets
    /// `bound` asks are read, each by the row that first needs it
    pub(super) fn judge(
        &self,
        rows: &mut RowVec,
        bound: &mut Bound,
        onto: Option<&mut RowVec>,
    ) -> Result<()> {
        let mut vm = ExprVM::new();
        // Of the rows judged, those that passed are moved to the front
        let (mut judged, mut passed) = (0, 0);
        while judged < rows.len() && bound.asks_the_run() {
            if self.matches(&mut vm, &bound.program, &rows[judged].1)? {
                rows.swap(passed, judged);
                passed += 1;
            }
            judged += 1;
            self.rebound(bound);
        }
        // A filter on the pool reads no failed slot, so a run with one judges here
        #[cfg(feature = "parallel")]
        if self.failed_slots.is_none()
            && super::parallel::ParallelConfig::default()
                .should_parallel_filter(rows.len() - judged)
        {
            let mut filter = RowFilter::from_program(bound.program.clone()).with_context(&self.ctx);
            // The values the run computed once sit past the statement's own
            if self.base.len() > self.ctx.params().len() {
                filter = filter.with_params(CompactArc::new(self.base.clone()));
            }
            crate::storage::scan_path::ScanPath::ParallelFilter.taken();
            let front = (judged, passed);
            if let Some(out) = onto {
                return super::parallel::filter_onto(rows, front, &filter, out);
            }
            let mut kept = Vec::new();
            super::parallel::filter_onto(rows, front, &filter, &mut kept)?;
            std::mem::replace(rows, RowVec::from_vec(kept)).into_vec();
            return Ok(());
        }
        let mut failed = None;
        let mut place = 0;
        // No row is judged after the first error
        rows.retain(|(_, row)| {
            place += 1;
            if place <= judged {
                return place <= passed;
            }
            failed.is_none()
                && match self.matches(&mut vm, &bound.program, row) {
                    Ok(keep) => keep,
                    Err(e) => {
                        failed = Some(e);
                        false
                    }
                }
        });
        if let Some(e) = failed {
            return Err(e);
        }
        if let Some(out) = onto {
            out.append(rows);
        }
        Ok(())
    }

    /// Hand `each` every row of `rows`, a scan's each charged against the
    /// deadline
    pub(super) fn each_row(
        &self,
        rows: &mut SortInput<'_>,
        each: &mut dyn FnMut(i64, &Row) -> Result<()>,
    ) -> Result<()> {
        let scan = match rows {
            SortInput::Rows(rows) => {
                return rows.iter().try_for_each(|(id, row)| {
                    self.ctx.charge(DeadlineSite::Sort, 1)?;
                    each(*id, row)
                })
            }
            SortInput::Scan(scan) => scan,
        };
        while scan.next() {
            self.ctx.charge(DeadlineSite::Scan, 1)?;
            each(scan.current_row_id(), scan.row())?;
        }
        match scan.err() {
            Some(err) => Err(err.clone()),
            None => Ok(()),
        }
    }

    pub(super) fn matches(
        &self,
        vm: &mut ExprVM,
        condition: &SharedProgram,
        row: &Row,
    ) -> Result<bool> {
        let exec = self.exec_over(row, &self.base).with_subquery_executor(self);
        vm.execute_bool_checked(condition, &exec)
    }

    /// Whether `row` passes `bound`'s program, bound again first when a set
    /// it asks was read since
    #[inline]
    pub(super) fn bound_matches(
        &self,
        vm: &mut ExprVM,
        bound: &mut Bound,
        row: &Row,
    ) -> Result<bool> {
        self.matches(vm, self.current(bound), row)
    }

    /// Whether `row` passes `program`, see [`Self::passes`]. Out of line: a
    /// scan loop that builds the context costs a point query its codegen
    #[inline(never)]
    fn row_passes(&self, vm: &mut ExprVM, program: &WhereProgram, row: &Row) -> Result<bool> {
        let exec = self.exec_over(row, &self.base).with_subquery_executor(self);
        self.passes(vm, program, &exec)
    }

    /// Whether the row of `exec` passes `program`, one of a WHERE's, bound
    /// to what the run knows once a row asks it, unless binding cannot
    /// shrink it
    pub(super) fn passes(
        &self,
        vm: &mut ExprVM,
        program: &WhereProgram,
        exec: &ExecuteContext,
    ) -> Result<bool> {
        if !program.binds {
            return vm.execute_bool_checked(&program.program, exec);
        }
        let cell = &self.where_bound.get_or_init(Box::default)[program.rest as usize];
        let bound = cell.get_or_init(|| RefCell::new(self.bind(&program.program)));
        match bound.try_borrow_mut() {
            Ok(mut bound) if CompactArc::ptr_eq(&bound.source, &program.program) => {
                vm.execute_bool_checked(self.current(&mut bound), exec)
            }
            _ => vm.execute_bool_checked(&program.program, exec),
        }
    }

    /// The subquery's pushed comparisons for this call, None when there
    /// are none or one value is not one the scan can compare by
    fn bind_pushdown(&self, index: usize, params: &[Value]) -> bool {
        let sq = &self.prepared.subqueries[index];
        if sq.pushdown.is_empty() {
            return false;
        }
        let values: Option<Vec<Value>> = sq.pushdown.iter().map(|c| c.value(params)).collect();
        match values {
            Some(values) => {
                BoundPushdown::bind(
                    &sq.pushdown,
                    &mut self.blocks[index].bound.borrow_mut(),
                    values,
                );
                true
            }
            None => false,
        }
    }

    /// The scan `where_`'s conjuncts without a subquery and the `extra`
    /// ones narrow, and its set conjuncts once their members are read, the
    /// `narrowed` one too when given, with whether it takes the whole
    /// WHERE; None when it proves no row passes
    pub(super) fn where_scan(
        &self,
        where_: &PreparedWhere,
        extra: Option<&Expression>,
        narrowed: Option<SetSlot>,
        table: &dyn Table,
        ctx: &ExecutionContext,
    ) -> Result<Option<WhereScan>> {
        let both;
        let pushdown = match (&where_.pushdown, extra) {
            (Some(own), Some(extra)) => {
                both = conjunction(vec![own.clone(), extra.clone()]);
                both.as_ref()
            }
            (own, extra) => own.as_ref().or(extra),
        };
        let prepared = match (&where_.push, extra) {
            (Some(push), None) => push.storage(&self.base),
            _ => None,
        };
        #[cfg(feature = "test-failpoints")]
        if prepared.is_none() && pushdown.is_some() {
            crate::executor::failpoints::where_pushdown_converted();
        }
        let (mut storage_expr, residual) = match (prepared, pushdown) {
            // A failed slot holds NULL, which no scan may compare with
            _ if self.failed_slots.is_some() => (None, true),
            (Some(expr), _) => (Some(expr), false),
            (None, Some(pushdown)) if self.prepared.run_slots.is_empty() => {
                match where_.converted.as_ref().filter(|_| extra.is_none()) {
                    Some(converted) => {
                        let (expr, residual) = converted.get_or_init(|| {
                            pushdown::try_pushdown(pushdown, table.schema(), Some(ctx))
                        });
                        (expr.as_ref().map(|expr| expr.clone_box()), *residual)
                    }
                    None => pushdown::try_pushdown(pushdown, table.schema(), Some(ctx)),
                }
            }
            (None, Some(pushdown)) => {
                let mut run_ctx = ctx.clone();
                run_ctx.set_params(self.base.clone());
                pushdown::try_pushdown(pushdown, table.schema(), Some(&run_ctx))
            }
            (None, None) => (None, true),
        };
        // The conjuncts the scan takes whole, of the WHERE's
        let static_whole = where_.pushdown.is_none() || (storage_expr.is_some() && !residual);
        let extra_whole = extra.is_none() || (storage_expr.is_some() && !residual);
        let mut taken = if where_.pushdown.is_some() && static_whole {
            where_.pushed
        } else {
            0
        };
        if !where_.sets.is_empty() || narrowed.is_some() {
            let slots = where_.sets.iter().chain(narrowed.as_ref());
            match self.with_sets(slots, storage_expr.take(), &mut taken, table, ctx)? {
                Some(expr) => storage_expr = expr,
                None => return Ok(None),
            }
        }
        if let Some(expr) = &storage_expr
            && self
                .executor
                .get_query_planner()
                .can_prune_entire_scan(table, expr.as_ref())
        {
            return Ok(None);
        }
        // The scan took the whole WHERE: its rows need no second look
        let scanned_whole = static_whole && taken == where_.conjuncts;
        // The scan took the pushed conjuncts: its rows need the others only
        let rest = match where_.pushdown.is_some() && static_whole {
            true => WhereRest::Scanned,
            false => WhereRest::Whole,
        };
        Ok(Some((storage_expr, scanned_whole, extra_whole, rest)))
    }

    /// `storage_expr` with the filters the set conjuncts of `slots` make
    /// for this run, each one the scan takes counted in `taken`; None when
    /// one keeps no row
    fn with_sets<'s>(
        &self,
        slots: impl Iterator<Item = &'s SetSlot>,
        storage_expr: Option<Box<dyn StorageExpr>>,
        taken: &mut usize,
        table: &dyn Table,
        ctx: &ExecutionContext,
    ) -> Result<Option<Option<Box<dyn StorageExpr>>>> {
        let mut filters: SmallVec<[Box<dyn StorageExpr>; 2]> = storage_expr.into_iter().collect();
        for slot in slots {
            let scan = self.set_scan(slot, table, ctx)?;
            #[cfg(feature = "test-failpoints")]
            if !matches!(scan, SetScan::Program) {
                crate::executor::failpoints::prepared_strategy_ran(
                    crate::executor::failpoints::PreparedStrategy::ScanTakesMembers,
                );
            }
            match scan {
                SetScan::Filter(filter) => {
                    filters.push(filter);
                    *taken += 1;
                }
                SetScan::Every => *taken += 1,
                SetScan::None => return Ok(None),
                SetScan::Program => {}
            }
        }
        Ok(Some(match filters.len() {
            0 | 1 => filters.pop(),
            _ => Some(Box::new(AndExpr::new(filters.into_vec()))),
        }))
    }

    /// What `slot`'s members make of its conjunct for this run, read now,
    /// before the scan: by the three-valued rule, an UNKNOWN keeps no row
    fn set_scan(
        &self,
        slot: &SetSlot,
        table: &dyn Table,
        ctx: &ExecutionContext,
    ) -> Result<SetScan> {
        let index = slot.id as usize;
        // An error reading the members, or one a member raised, belongs to
        // the row that needs the answer: the program asks the block then
        let empty = Row::new();
        let read = self.read_member_set(index, &ExecuteContext::new(&empty), self.holes);
        if read.is_err() {
            return Ok(SetScan::Program);
        }
        let Some(BlockAnswer::Members(set)) = self.blocks[index].members.get() else {
            return Ok(SetScan::Program);
        };
        if set.failed.is_some() {
            return Ok(SetScan::Program);
        }
        let schema = table.schema();
        let column = || schema.columns[slot.column].name_lower.clone();
        let scan = pushdown::PushdownContext::new(schema, Some(ctx));
        let filter = |filter: Option<Box<dyn StorageExpr>>| match filter {
            Some(filter) => SetScan::Filter(filter),
            None => SetScan::Program,
        };
        let float_column = schema.columns[slot.column].data_type == DataType::Float;
        let list = |values: &mut dyn Iterator<Item = Value>, negated: bool| {
            match pushdown::in_list_filter(column(), values, negated, &scan) {
                Some(list) if list.tests_cheaply(float_column) => SetScan::Filter(Box::new(list)),
                _ => SetScan::Program,
            }
        };
        Ok(match &set.set {
            // A key's set is a correlated block's, which no scan takes, and
            // a row's is tested against no column
            MemberSet::In(_) | MemberSet::Rows(_) => SetScan::Program,
            MemberSet::SharedIn(set_of) => {
                let members = set_of.members();
                let mut values = members.iter().filter(|v| !v.is_null()).cloned();
                match (slot.negated, set_of.has_null()) {
                    // Over no member NOT IN holds for every value, NULL too
                    (true, _) if members.is_empty() => SetScan::Every,
                    (true, true) => SetScan::None,
                    (false, _) if members.iter().all(Value::is_null) => SetScan::None,
                    (negated, _) => list(&mut values, negated),
                }
            }
            MemberSet::Quantified(quantified) => {
                let (op, all, values, has_null) = quantified.parts();
                match (op, all) {
                    // Over no member ALL holds for every value and ANY for none
                    _ if values.is_empty() && !has_null => match all {
                        true => SetScan::Every,
                        false => SetScan::None,
                    },
                    _ if values.is_empty() || (all && has_null) => SetScan::None,
                    (CompareOp::Eq, false) => list(&mut values.iter().cloned(), false),
                    (CompareOp::Ne, true) => list(&mut values.iter().cloned(), true),
                    _ => filter(pushdown::quantified_filter(
                        SmartString::new(&schema.columns[slot.column].name_lower),
                        op,
                        all,
                        values,
                        &scan,
                    )),
                }
            }
        })
    }

    /// The rows of `table` an ORDER BY of `column` keeps past `offset`, at
    /// most `limit`, read in order by `read`, the table's top-k scan when
    /// the walk declines. None when the scan does not take the whole WHERE
    /// or the table cannot read them in order
    #[allow(clippy::too_many_arguments)]
    pub(super) fn ordered_rows(
        &self,
        where_: &PreparedWhere,
        read: OrderedRead,
        table: &dyn Table,
        ctx: &ExecutionContext,
        (column, ascending, nulls_first): (&str, bool, Option<bool>),
        limit: usize,
        offset: usize,
    ) -> Result<Option<RowVec>> {
        let Some((storage_expr, scanned_whole, ..)) =
            self.where_scan(where_, None, None, table, ctx)?
        else {
            return Ok(Some(RowVec::new()));
        };
        if !scanned_whole {
            return Ok(None);
        }
        let walked = match read {
            OrderedRead::Index => {
                let nulls_first = crate::core::value::nulls_first(ascending, nulls_first);
                table.collect_rows_ordered_by_index(
                    column,
                    ascending,
                    nulls_first,
                    limit,
                    offset,
                    None,
                    ctx.deadline_of_call(),
                )?
            }
            OrderedRead::Keyset => match keyset_start(table.schema(), storage_expr.as_deref()) {
                Some(Some(start)) => {
                    let deadline = ctx.deadline_of_call();
                    let rows =
                        table.collect_rows_pk_keyset(None, Some(start), true, limit, deadline)?;
                    // A read whose last charge read no clock is checked once more
                    ctx.check_deadline()?;
                    rows
                }
                Some(None) => Some(RowVec::new()),
                None => None,
            },
            OrderedRead::TopK | OrderedRead::IndexKeys => None,
        };
        if walked.is_some() {
            match read {
                OrderedRead::Index => super::result::OrderLimitPath::PreparedIndexOrdered.taken(),
                _ => super::result::OrderLimitPath::PreparedKeyset.taken(),
            }
            return Ok(walked);
        }
        // A transaction's own rows and a FLOAT key are in no index the read walks
        let float = (table.schema().columns.iter())
            .any(|c| c.data_type == DataType::Float && eq_names(&c.name, column));
        let walk = storage_expr
            .as_deref()
            .filter(|_| !float && !table.has_local_changes())
            .and_then(|expr| table.top_k_walk(expr, column));
        let rows = table.scan_top_k(
            walk.as_ref(),
            false,
            storage_expr.as_deref(),
            column,
            ascending,
            crate::core::value::nulls_first(ascending, nulls_first),
            limit,
            offset,
            where_.needed.as_deref(),
            ctx.deadline_of_call(),
        )?;
        // A read whose last charge read no clock is checked once more
        ctx.check_deadline()?;
        if rows.is_some() {
            super::result::OrderLimitPath::PreparedTopK.taken();
        }
        Ok(rows)
    }

    /// The rows of `table` an ORDER BY of several columns in one direction
    /// keeps past `offset`, at most `limit`, read by walking the index they
    /// lead. None when the table declines the walk, which leaves them to the
    /// statement's sort
    pub(super) fn keys_ordered_rows(
        &self,
        where_: &PreparedWhere,
        table: &dyn Table,
        ctx: &ExecutionContext,
        stmt: &SelectStatement,
        limit: usize,
        offset: usize,
    ) -> Result<Option<RowVec>> {
        let Some((keys, ascending)) = Executor::ordered_read_keys(stmt) else {
            return Ok(None);
        };
        let Some((storage_expr, scanned_whole, ..)) =
            self.where_scan(where_, None, None, table, ctx)?
        else {
            return Ok(Some(RowVec::new()));
        };
        if !scanned_whole || storage_expr.is_some() {
            return Ok(None);
        }
        let keys: SmallVec<[(&str, bool); 4]> = keys
            .iter()
            .map(|&(column, nulls)| (column, crate::core::value::nulls_first(ascending, nulls)))
            .collect();
        let rows = table.collect_rows_ordered_by_index_keys(
            &keys,
            ascending,
            (limit, offset),
            ctx.deadline_of_call(),
        )?;
        ctx.check_deadline()?;
        if rows.is_some() {
            super::result::OrderLimitPath::PreparedIndexKeys.taken();
        }
        Ok(rows)
    }

    /// The `k` rows of `table` nearest the query vector of the distance
    /// `read` names, in no order the output keeps: the statement's sort
    /// orders them. None when the query value is no vector, or the HNSW
    /// index cannot answer in this run: the graph is not the view the
    /// statement reads, or it gave fewer rows the WHERE passes than `k`
    pub(super) fn nearest_rows(
        &self,
        (where_, chosen): (&PreparedWhere, Option<&ScanChoice>),
        read: &NearestRead,
        table: &dyn Table,
        ctx: &ExecutionContext,
        k: usize,
    ) -> Result<Option<RowVec>> {
        // A parameter is read from the run's buffer, which also holds the run
        // slots: an uncorrelated block's value is one, filled before the rows
        let given = match &read.query {
            Expression::Parameter(param) => parameter_slot(param)
                .ok()
                .and_then(|at| self.base.get(at as usize).cloned()),
            query => super::expression::evaluate_once(query, Some(ctx)).ok(),
        };
        let query = match given {
            Some(Value::Text(text)) => match crate::core::value::parse_vector_str(&text) {
                Some(floats) => Value::vector(floats),
                None => return Ok(None),
            },
            Some(value) => value,
            None => return Ok(None),
        };
        let Value::Extension(data) = &query else {
            return Ok(None);
        };
        if data.first() != Some(&(DataType::Vector as u8)) {
            return Ok(None);
        }
        let Some((column, _)) = table.schema().find_column(&read.column) else {
            return Ok(None);
        };
        let mut vm = ExprVM::new();
        let nearest = match read.hnsw {
            true => {
                let Some(index) = table.get_index_on_column(&read.column).filter(|index| {
                    index.index_type() == crate::core::IndexType::Hnsw
                        && index.hnsw_distance_metric() == Some(read.hnsw_metric())
                }) else {
                    return Ok(None);
                };
                // The graph is the committed table now: an older snapshot, a
                // commit publishing or the transaction's own rows make it
                // the wrong view, and the scan answers
                let Some(epoch) = table.index_view_epoch() else {
                    return Ok(None);
                };
                // A WHERE leaves some of the nearest out: more are asked for
                let asked = match where_.conjuncts {
                    0 => k,
                    _ => k.saturating_mul(4),
                };
                let ef_search = asked
                    .saturating_mul(2)
                    .max(index.default_ef_search().unwrap_or(64));
                let Some(found) = index.search_nearest(&query, asked, ef_search) else {
                    return Ok(None);
                };
                // The graph holds no NULL vector: fewer answers than asked
                // for leave the rest of the order to the rows
                if found.len() < k {
                    return Ok(None);
                }
                let ids: Vec<i64> = found.iter().map(|&(id, _)| id).collect();
                let fetched = table.collect_rows_by_ids(&ids)?;
                let mut rows = crate::common::I64Map::with_capacity(fetched.len());
                for (id, row) in fetched {
                    rows.insert(id, row);
                }
                // A commit between the search and the fetch may have moved a
                // vector: the order and the rows would disagree
                if table.index_view_epoch() != Some(epoch) {
                    return Ok(None);
                }
                let mut nearest = RowVec::with_capacity(k);
                for (id, _) in found {
                    if nearest.len() == k {
                        break;
                    }
                    let Some(row) = rows.remove(id) else {
                        continue;
                    };
                    let row = match where_.widen {
                        true => widened(row, id),
                        false => row,
                    };
                    let exec = self
                        .exec_over(&row, &self.base)
                        .with_subquery_executor(self);
                    if self.passes(&mut vm, &where_.whole, &exec)? {
                        nearest.push((id, row));
                    }
                }
                if nearest.len() < k {
                    return Ok(None);
                }
                #[cfg(feature = "test-failpoints")]
                crate::executor::failpoints::nearest_index_answered();
                nearest
            }
            false => {
                let mut passing = RowVec::new();
                let keep = |id: i64, _: u64, row: Row| {
                    passing.push((id, row));
                    true
                };
                let rows = match self.passing_rows(
                    (where_, chosen),
                    None,
                    table,
                    ctx,
                    None,
                    (Take::Collected, false),
                    keep,
                )? {
                    Passing::Pruned | Passing::Read => passing,
                    Passing::Answers(answers) => answers,
                    Passing::Scan(scan) => self.drain(scan, None)?,
                    Passing::Filtered(scan, bound) => self.drain(scan, Some(bound))?,
                };
                let config = super::parallel::ParallelConfig::default();
                super::parallel::parallel_topn_vector_search(
                    rows,
                    column,
                    &data[1..],
                    k,
                    read.metric,
                    &config,
                )
                .into_iter()
                .map(|(id, row, _)| (id, row))
                .collect()
            }
        };
        // A read that checks for no deadline is the statement's all the same
        ctx.check_deadline()?;
        super::result::OrderLimitPath::VectorSearch.taken();
        Ok(Some(nearest))
    }

    /// Hand `keep` each row of `table` that passes `where_`, with its row
    /// id and the count of rows read so far, until `keep` says stop: the
    /// rows its narrowing names, or a scan the conjuncts without a subquery
    /// narrow. With a `target` and a scan that takes the whole WHERE, the
    /// scan's own answers up to it instead. The scan takes the `extra`
    /// conditions too, which `keep` still judges; as `take` asks, a scan
    /// that takes them and the WHERE whole is handed back instead. The scan
    /// reads as the plan's `chosen` scan, or as the table chooses; one
    /// handed back to a reader that may stop early, `first_rows`, may read
    /// an index's rows as they are asked for
    #[allow(clippy::too_many_arguments)]
    pub(super) fn passing_rows(
        &self,
        (where_, chosen): (&PreparedWhere, Option<&ScanChoice>),
        extra: Option<&Expression>,
        table: &dyn Table,
        ctx: &ExecutionContext,
        target: Option<usize>,
        (take, first_rows): (Take, bool),
        mut keep: impl FnMut(i64, u64, Row) -> bool,
    ) -> Result<Passing> {
        let stream = take != Take::Kept;
        let Some((mut storage_expr, mut scanned_whole, mut extra_whole, mut rest)) =
            self.where_scan(where_, extra, None, table, ctx)?
        else {
            return Ok(Passing::Pruned);
        };
        if target == Some(0) {
            return Ok(Passing::Read);
        }
        let mut vm = ExprVM::new();
        let mut scanned = 0u64;
        // The rows the statement reads: the ones its narrowing names, which
        // the conjuncts the scan would take still judge; the scan's answers
        // up to the LIMIT when it takes the whole WHERE, which are the rows;
        // or the scan, which takes the narrowing's own set when it declined
        let (mut listed, mut scanner, judged, passed) =
            match self.narrowed_rows(where_.narrowing, table, target)? {
                Some((candidates, settled)) => {
                    // A named row needs no second look at the narrowing,
                    // nor at the pushed conjuncts the scan's filter took
                    rest = match (settled, rest) {
                        (true, WhereRest::Scanned) => WhereRest::NarrowedScanned,
                        (true, _) => WhereRest::Narrowed,
                        (false, _) => WhereRest::Whole,
                    };
                    let whole = where_.narrowing.is_some_and(|n| n.whole);
                    (Some(candidates.into_iter()), None, true, settled && whole)
                }
                None => 'read: {
                    if let Some(slot) = where_.narrowing_set {
                        let Some(scan) = self.where_scan(where_, extra, Some(slot), table, ctx)?
                        else {
                            return Ok(Passing::Pruned);
                        };
                        (storage_expr, scanned_whole, extra_whole, rest) = scan;
                    }
                    let filter = storage_expr.as_deref();
                    // The row ids the WHERE names are read by those ids; a
                    // failed slot's error is the rows' to raise, which a scan reads
                    let ids = where_
                        .ids
                        .as_deref()
                        .filter(|_| self.failed_slots.is_none());
                    if let Some(ids) = ids.and_then(|keys| self.slot_ids(keys)) {
                        let deadline = ctx.deadline_of_call();
                        let rows = match filter {
                            Some(filter) => table.fetch_rows_by_ids(&ids, filter, deadline)?,
                            None => table.fetch_rows_by_ids(
                                &ids,
                                &ConstBoolExpr::true_expr(),
                                deadline,
                            )?,
                        };
                        KeyReadPath::RowIds.taken();
                        #[cfg(feature = "test-failpoints")]
                        crate::executor::failpoints::scan_access_taken(&ScanAccess::Index(
                            &crate::storage::mvcc::index_plan::IndexPlan::Key,
                        ));
                        break 'read (Some(rows.into_iter()), None, true, false);
                    }
                    // An index reads the values a failed slot does not have
                    let scan = chosen.filter(|_| self.failed_slots.is_none());
                    // A planned scan reads an IN list's members by keys
                    // where the table can, an index or not
                    if scan.is_some() {
                        let enough = target.filter(|_| scanned_whole);
                        let deadline = ctx.deadline_of_call();
                        let read = member_rows(table, filter, target.is_some(), enough, deadline)?;
                        if let Some(rows) = read {
                            break 'read (Some(rows.into_iter()), None, true, scanned_whole);
                        }
                    }
                    // A read the plan did not choose, or chose over another
                    // table's store, is chosen here by the same rule; a
                    // widened row is read below, where its id is in hand
                    let limited = target.filter(|_| scanned_whole && !where_.widen);
                    let decided;
                    let access = match scan.and_then(|scan| scan.access(table, limited.is_some())) {
                        Some(access) => access,
                        None => {
                            decided = filter.and_then(|filter| match limited {
                                Some(_) => table.limited_index_plan(filter),
                                None => table.index_plan(filter),
                            });
                            decided.as_ref().map_or(ScanAccess::Seq, ScanAccess::Index)
                        }
                    };
                    #[cfg(feature = "test-failpoints")]
                    crate::executor::failpoints::scan_access_taken(&access);
                    match limited {
                        Some(target) => {
                            let answers = table.collect_access_rows_with_limit_unordered(
                                access,
                                filter,
                                target,
                                0,
                                ctx.deadline_of_call(),
                            )?;
                            // A read whose last charge read no clock is checked once more
                            ctx.check_deadline()?;
                            return Ok(Passing::Answers(answers));
                        }
                        None => {
                            let needed = where_
                                .needed
                                .as_deref()
                                .filter(|_| extra.is_none() && table.narrows_scans());
                            if take == Take::Collected
                                && scanned_whole
                                && extra_whole
                                && needed.is_none()
                                && !where_.widen
                            {
                                let deadline = ctx.deadline_of_call();
                                let rows = table.collect_access_rows(access, filter, deadline)?;
                                // A read whose last charge read no clock is checked once more
                                ctx.check_deadline()?;
                                return Ok(Passing::Answers(rows));
                            }
                            let all: Vec<usize> = (0..table.schema().columns.len()).collect();
                            let deadline = ctx.deadline_of_call();
                            let stream = stream && !where_.widen;
                            let scan = match first_rows && stream {
                                true => table
                                    .scan_access_streamed(access, &all, needed, filter, deadline)?,
                                false => {
                                    table.scan_access(access, &all, needed, filter, deadline)?
                                }
                            };
                            if stream && scanned_whole && extra_whole {
                                return Ok(Passing::Scan(scan));
                            }
                            if stream && extra_whole {
                                let program = &where_.rest(rest).program;
                                let bound = match take {
                                    Take::Join => Some(self.bind(program)),
                                    _ => self.bound_as_read(program),
                                };
                                if let Some(bound) = bound {
                                    return Ok(Passing::Filtered(scan, bound));
                                }
                            }
                            (None, Some(scan), false, scanned_whole)
                        }
                    }
                }
            };
        let chosen = where_.rest(rest);
        loop {
            let (id, row) = match (&mut listed, &mut scanner) {
                (Some(listed), _) => match listed.next() {
                    Some(entry) => entry,
                    None => break,
                },
                (None, Some(scanner)) => match scanner.next() {
                    true => (scanner.current_row_id(), scanner.take_row()),
                    false => break,
                },
                (None, None) => break,
            };
            let row = match where_.widen {
                true => widened(row, id),
                false => row,
            };
            scanned += 1;
            ctx.charge(DeadlineSite::Scan, 1)?;
            // One that fails to evaluate leaves the answer to the WHERE
            let taken = match storage_expr
                .as_ref()
                .filter(|_| judged)
                .map(|e| e.evaluate(&row))
            {
                Some(Ok(false)) => continue,
                Some(Err(_)) => false,
                Some(Ok(true)) | None => true,
            };
            let asked = if taken { chosen } else { &where_.whole };
            if ((passed && taken) || self.row_passes(&mut vm, asked, &row)?)
                && !keep(id, scanned, row)
            {
                break;
            }
        }
        if let Some(err) = scanner.as_ref().and_then(|scanner| scanner.err()) {
            return Err(err.clone());
        }
        // A read that checks for no deadline is the statement's all the same
        ctx.check_deadline()?;
        Ok(Passing::Read)
    }

    /// The row ids `keys` name in this run, ascending and once each, a NULL
    /// naming none; None when one is no integer, which a scan then judges
    fn slot_ids(&self, keys: &[PreparedValue]) -> Option<Vec<i64>> {
        let mut ids = Vec::with_capacity(keys.len());
        for key in keys {
            let value = match key {
                PreparedValue::Const(value) => value.clone(),
                PreparedValue::Slot(slot) => self.base.get(*slot)?.clone(),
            };
            match coerce_constant(Some(DataType::Integer), value)? {
                Value::Integer(id) => ids.push(id),
                value if value.is_null() => {}
                _ => return None,
            }
        }
        ids.sort_unstable();
        ids.dedup();
        Some(ids)
    }

    /// Whether a source's stream is read as a table's scan, for a caller
    /// that takes its rows as they come: with the WHERE bound to what the
    /// run knows when `filtered`; None when each row is handed to a `keep`
    pub(super) fn source_scan(
        &self,
        where_: &PreparedWhere,
        filtered: bool,
        take: Take,
    ) -> Option<Option<Bound>> {
        let plain =
            where_.sets.is_empty() && where_.narrowing_set.is_none() && self.failed_slots.is_none();
        if take == Take::Kept || !plain {
            return None;
        }
        match filtered {
            true => self.bound_as_read(&where_.whole.program).map(Some),
            false => Some(None),
        }
    }

    /// Hand `keep` each of `rows` that passes `where_`, with the count of
    /// rows read so far, until `keep` says stop; a borrowed row is copied
    /// only when it passes. The set conjuncts test the members read before
    /// the first row, as a table's scan does. Inlined into a caller as large
    /// as `execute_prepared_select`, its loop costs more per row
    #[inline(never)]
    pub(super) fn rows_passing<R: SourceRow>(
        &self,
        where_: &PreparedWhere,
        rows: impl IntoIterator<Item = Result<(i64, R)>>,
        ctx: &ExecutionContext,
        target: Option<usize>,
        mut keep: impl FnMut(i64, u64, Row) -> bool,
    ) -> Result<Passing> {
        if target == Some(0) {
            return Ok(Passing::Read);
        }
        let mut vm = ExprVM::new();
        let mut program = None;
        for (scanned, read) in (1u64..).zip(rows) {
            ctx.charge(DeadlineSite::Scan, 1)?;
            let (id, row) = read?;
            // Rows read in no table are narrowed by no key: the narrowing's
            // set is a set conjunct like the others
            let bound = program.get_or_insert_with(|| {
                let slots: SmallVec<[SetSlot; 2]> = where_
                    .sets
                    .iter()
                    .copied()
                    .chain(where_.narrowing_set)
                    .collect();
                self.with_bound_sets(&where_.whole.program, &slots)
            });
            if self.matches(&mut vm, self.current(bound), row.row())?
                && !keep(id, scanned, row.into_row())
            {
                break;
            }
        }
        ctx.check_deadline()?;
        Ok(Passing::Read)
    }

    /// The statement's rows its narrowing EXISTS may pass, read by the keys
    /// of the block's keyed set when the run takes it, and whether each
    /// passes the narrowing's conjunct without asking it: no key holds an
    /// error; None to scan
    pub(super) fn narrowed_rows(
        &self,
        narrowing: Option<Narrowing>,
        table: &dyn Table,
        target: Option<usize>,
    ) -> Result<Option<(RowVec, bool)>> {
        let Some(Narrowing {
            id,
            column,
            whole,
            negated,
            members,
        }) = narrowing
        else {
            return Ok(None);
        };
        let index = id as usize;
        let sq = &self.prepared.subqueries[index];
        if members {
            let rows = self.rows_by_members(table, index, column, whole, negated, target)?;
            #[cfg(feature = "test-failpoints")]
            if rows.is_some() {
                crate::executor::failpoints::prepared_rows_narrowed_by_keys(negated);
            }
            return Ok(rows);
        }
        let Answer::Exists(existence) = &sq.answer else {
            return Ok(None);
        };
        let Some(plan) = existence.keyed.as_ref().filter(|plan| !plan.checked) else {
            return Ok(None);
        };
        if !self.keyed_run_choice(index, plan) {
            return Ok(None);
        }
        // Over no row: the holes besides the keys read none
        {
            self.filled(index);
            let mut vm = self.blocks[index].vm.borrow_mut();
            let mut params = self.blocks[index].buffer.borrow_mut();
            let mut failed = self.blocks[index].failed.borrow_mut();
            failed.clear();
            let empty = Row::new();
            let exec = self.exec_over(&empty, &self.base);
            for (slot, hole) in self.holes_of(index, self.holes) {
                if !plan.keys.iter().any(|(_, key, _)| key == slot) {
                    match hole.value(&mut vm, &empty, &exec) {
                        Ok(value) => params[*slot] = value,
                        Err(e) => {
                            params[*slot] = Value::null_unknown();
                            failed.push((*slot, deferred(e)?));
                        }
                    }
                }
            }
        }
        // An error building the set belongs to the row that needs it
        let Ok(set) = self.keyed_set(index, existence, plan) else {
            return Ok(None);
        };
        let passed = whole && !set.failed;
        // Only rows that pass without the WHERE may stop at the LIMIT
        let enough = target.filter(|_| passed);
        let column = &table.schema().columns[column].name_lower;
        let deadline = self.ctx.deadline_of_call();
        let rows = if negated {
            // A key holding an error is not left out: its rows raise it
            let passing = set
                .outcomes
                .iter()
                .filter(|(_, outcome)| matches!(outcome, ExistsOutcome::Passed))
                .filter_map(|(key, _)| key.first());
            let left_out = &set.left_out;
            Executor::rows_without_members(table, column, left_out, passing, enough, deadline)?
        } else {
            let members = set.outcomes.keys().filter_map(|key| key.first());
            Executor::rows_of_members(table, column, members, target.is_some(), enough, deadline)?
        };
        #[cfg(feature = "test-failpoints")]
        if rows.is_some() {
            crate::executor::failpoints::prepared_rows_narrowed_by_keys(negated);
        }
        Ok(rows.map(|rows| (rows, !set.failed)))
    }

    /// What fills the block's slots: the calling site's holes for one of
    /// the statement's own blocks, the block's for a nested one
    fn holes_of<'s>(&'s self, index: usize, site: &'s HoleSet) -> &'s [(usize, Hole)] {
        let sq = &self.prepared.subqueries[index];
        match sq.parent {
            None => site.holes.get(index).map_or(&[], Vec::as_slice),
            Some(_) => &sq.holes,
        }
    }

    /// Count a new fill of block `index`'s buffer
    fn filled(&self, index: usize) {
        let fills = &self.blocks[index].fills;
        fills.set(fills.get() + 1);
    }

    /// The parent's fill a correlated block reading no row of its parent
    /// answers for: one answer holds until the parent is filled again
    fn parent_call(&self, sq: &PreparedSubquery) -> Option<u64> {
        let parent = sq.parent.filter(|_| sq.runs == BlockRuns::PerParentRow)?;
        Some(self.blocks[parent as usize].fills.get())
    }

    /// Block `index`'s answer kept for the parent's fill `call`
    fn answered(&self, index: usize, call: Option<u64>) -> Option<BlockAnswer> {
        let call = call?;
        match self.blocks[index].answered.borrow().as_ref() {
            Some((at, answer)) if *at == call => Some(answer.clone()),
            _ => None,
        }
    }

    /// Keep `answer` as block `index`'s for the parent's fill `call`
    fn answer_call(&self, index: usize, call: Option<u64>, answer: impl FnOnce() -> BlockAnswer) {
        if let Some(call) = call {
            *self.blocks[index].answered.borrow_mut() = Some((call, answer()));
        }
    }

    /// The subquery's parameter buffer for a call from `caller` at `site`:
    /// its parent's values, then its own holes over the caller's row or pair
    fn fill(
        &self,
        index: usize,
        vm: &mut ExprVM,
        caller: &ExecuteContext,
        site: &HoleSet,
    ) -> Result<()> {
        let sq = &self.prepared.subqueries[index];
        self.filled(index);
        let mut params = self.blocks[index].buffer.borrow_mut();
        let mut failed = self.blocks[index].failed.borrow_mut();
        failed.clear();
        if let Some(parent) = sq.parent {
            params.clone_from(&self.blocks[parent as usize].buffer.borrow());
            failed.extend(self.blocks[parent as usize].failed.borrow().iter().cloned());
        }
        // LIMIT 0 without an OFFSET answers no row and computes nothing of
        // the WHERE, as a statement's does
        if let Some(order) = &sq.order
            && self.counts(index, order, vm, &params)? == (Some(0), 0)
        {
            return Ok(());
        }
        let mut hole_ctx = self.exec_over(caller.row, &self.base);
        hole_ctx.row2 = caller.row2;
        for (slot, hole) in self.holes_of(index, site) {
            match hole.value(vm, caller.row, &hole_ctx) {
                Ok(value) => params[*slot] = value,
                Err(e) => {
                    params[*slot] = Value::null_unknown();
                    failed.push((*slot, deferred(e)?));
                }
            }
        }
        // A failed slot its nested blocks read is theirs to raise; a block
        // that aggregates, cuts its rows by a LIMIT or OFFSET or runs as a
        // statement raises its own
        if sq.grouping.is_none()
            && sq.order.is_none()
            && !matches!(sq.answer, Answer::Value(..) | Answer::Statement(..))
        {
            return Ok(());
        }
        match failed.iter().find(|(slot, _)| sq.reads.contains(slot)) {
            Some((_, e)) => Err(e.clone()),
            None => Ok(()),
        }
    }

    /// Whether a candidate passes what the correlation equalities leave of
    /// the WHERE. With a slot failed, each conjunct is asked in turn as the
    /// conjunction asks it, and one that reads the slot raises its error
    fn passes_rest(
        &self,
        sq: &PreparedSubquery,
        vm: &mut ExprVM,
        exec: &ExecuteContext,
        failed: &[(usize, Error)],
    ) -> Result<bool> {
        if failed.is_empty() {
            return match &sq.filter {
                Some(filter) => vm.execute_bool_checked(filter, exec),
                None => Ok(true),
            };
        }
        // The conjunction's own steps: only a FALSE skips what follows it,
        // and each operand meets the ones before as the VM's AND meets
        // them, read as a condition before the next step runs
        let mut acc = Value::Boolean(true);
        for (program, slots) in &sq.rest {
            if matches!(acc, Value::Boolean(false)) {
                break;
            }
            if let Some((_, e)) = failed.iter().find(|(slot, _)| slots.contains(slot)) {
                return Err(e.clone());
            }
            acc = ExprVM::and(&acc, &vm.execute(program, exec)?)?;
        }
        ExprVM::passes(&acc)
    }

    /// Whether an EXISTS block's candidate passes for the buffer filled:
    /// TRUE at the first that does; else the first error a candidate
    /// raised; else FALSE
    fn probe(&self, index: usize) -> Result<bool> {
        self.ctx.charge(DeadlineSite::Block, 1)?;
        #[cfg(feature = "test-failpoints")]
        crate::executor::failpoints::prepared_exists_probed();
        let sq = &self.prepared.subqueries[index];
        if let Some(order) = &sq.order {
            return Ok(!self
                .cut_rows(index, order, None, CutReader::Exists)?
                .is_empty());
        }
        let mut vm = self.blocks[index].vm.borrow_mut();
        let params = self.blocks[index].buffer.borrow();
        let slots_failed = self.blocks[index].failed.borrow();
        // A failed slot holds NULL, which the scan must not compare with
        let pushed = slots_failed.is_empty() && self.bind_pushdown(index, &params);
        let mut scanner = if pushed {
            let bound = self.blocks[index].bound.borrow();
            self.point_or_scan(index, bound.as_ref().map(BoundPushdown::expr))?
        } else {
            self.scan(index, None)?
        };
        let decided = pushed && sq.pushed_whole;
        let mut failed = None;
        while scanner.next() {
            self.ctx.charge(DeadlineSite::Block, 1)?;
            if !decided {
                let exec = self
                    .exec_over(scanner.row(), &params)
                    .with_subquery_executor(self);
                if let Some(candidates) = &sq.candidates
                    && !vm.execute_bool_checked(candidates, &exec)?
                {
                    continue;
                }
                match self.passes_rest(sq, &mut vm, &exec, &slots_failed) {
                    Ok(true) => {}
                    Ok(false) => continue,
                    Err(e) => {
                        failed.get_or_insert(deferred(e)?);
                        continue;
                    }
                }
            }
            return Ok(true);
        }
        if let Some(err) = scanner.err() {
            return Err(err.clone());
        }
        failed.map_or(Ok(false), Err)
    }

    /// Whether this run answers the block by its keyed set: decided on its
    /// first call, by the rule the general path's index nested loop uses,
    /// and taken from the call whose key a probe could not read within budget
    fn takes_keyed_set(&self, index: usize, plan: &KeyedPlan) -> bool {
        let keyed = self.keyed_run_choice(index, plan);
        if keyed || self.probe_within_budget(index, plan) {
            return keyed;
        }
        self.blocks[index].keyed_choice.set(Some(true));
        true
    }

    /// The run's choice so far, made on its first ask with the probes'
    /// budget, without asking it of any call
    fn keyed_run_choice(&self, index: usize, plan: &KeyedPlan) -> bool {
        let block = &self.blocks[index];
        if let Some(keyed) = block.keyed_choice.get() {
            return keyed;
        }
        #[cfg(feature = "test-failpoints")]
        let forced = crate::executor::failpoints::forced_exists_strategy();
        #[cfg(not(feature = "test-failpoints"))]
        let forced: Option<bool> = None;
        let mut keyed = match forced {
            Some(keyed) => keyed,
            None => !self.probe_cheaper(index, plan),
        };
        let table = self.tables[index].as_ref().and_then(BlockInput::table);
        if let Some(table) = table.filter(|_| !keyed && forced.is_none() && plan.asks_more()) {
            let budget = self.probe_budget(index, table);
            keyed = budget.is_none();
            *block.probe_left.borrow_mut() = budget;
        }
        block.keyed_choice.set(Some(keyed));
        keyed
    }

    /// The candidates a probing run of a WHERE asking more than its keys may
    /// read: what is left of the budget every run shares over tables
    /// unchanged since it was opened, so repeated probes cost at most the set
    /// they would keep; None when a run before kept that set, now taken
    fn probe_budget(&self, index: usize, table: &dyn Table) -> Option<Arc<AtomicUsize>> {
        let fresh = || Arc::new(AtomicUsize::new(block_plan::probe_budget(table)));
        let sq = &self.prepared.subqueries[index];
        let kept = match &sq.answer {
            Answer::Exists(kept) | Answer::Members(kept, _) if sq.grouping.is_none() => kept,
            // A grouped block's keyed groups are read for one run only
            _ => return Some(fresh()),
        };
        let (origin, key, stamp) = self.kept_origin(kept);
        let Some(stamp) = stamp else {
            return Some(fresh());
        };
        match get_cached_block_answer(&origin, key, &stamp) {
            Some(BlockAnswer::Keyed(set)) => {
                #[cfg(feature = "test-failpoints")]
                crate::executor::failpoints::prepared_strategy_ran(
                    crate::executor::failpoints::PreparedStrategy::KeyedSet,
                );
                *self.blocks[index].keyed_set.borrow_mut() = Some(set);
                None
            }
            Some(members @ BlockAnswer::KeyedMembers(_)) => {
                #[cfg(feature = "test-failpoints")]
                crate::executor::failpoints::prepared_strategy_ran(
                    crate::executor::failpoints::PreparedStrategy::KeyedMembers,
                );
                let _ = self.blocks[index].members.set(members);
                None
            }
            Some(BlockAnswer::ProbeBudget(left)) => Some(left),
            _ => {
                let left = fresh();
                cache_block_answer(
                    &origin,
                    key,
                    stamp,
                    BlockAnswer::ProbeBudget(Arc::clone(&left)),
                );
                Some(left)
            }
        }
    }

    /// Whether the call the buffer holds probes within the run's budget,
    /// charged with its lookup and its key's candidates counted before any is
    /// copied, which its probe then reads; a key past it, or one the table
    /// cannot count, leaves the run to the set
    fn probe_within_budget(&self, index: usize, plan: &KeyedPlan) -> bool {
        let block = &self.blocks[index];
        let budget = block.probe_left.borrow();
        let Some(budget) = budget.as_ref() else {
            return true;
        };
        let left = budget.load(Ordering::Relaxed);
        block.counted.set(false);
        // Every call pays its lookup, an empty one too
        let Some(left) = left.checked_sub(block_plan::PROBE_CALL_CANDIDATES) else {
            return false;
        };
        let Some(table) = self.tables[index].as_ref().and_then(BlockInput::table) else {
            return false;
        };
        let (own, slot, _) = plan.keys[0];
        let params = block.buffer.borrow();
        let key = &params[slot];
        let column = &self.prepared.subqueries[index].schema.columns[own];
        // The candidates are the probe's whole read, so an index lookup
        // that could miss an equal row of another kind counts none
        if crosses_inner_key(KeySide::of_kinds(kind::of_type(column.data_type)), key) {
            return false;
        }
        let mut held = block.count_ids.borrow_mut();
        let (ids, scratch) = &mut **held.get_or_insert_with(Box::default);
        // A key that held many rows does not keep their room for every call
        if ids.capacity() > COUNT_IDS_KEPT {
            *ids = Vec::new();
        }
        ids.clear();
        match table.equality_candidates(&column.name, key, left, ids, scratch) {
            Ok(Some(CappedEqual::Copied)) => {
                budget.store(left - ids.len(), Ordering::Relaxed);
                block.counted.set(true);
                true
            }
            _ => false,
        }
    }

    /// Whether the keyed set answers the call the buffer holds: each key
    /// value of a checked plan NULL or of its own column's type
    fn keys_fit(&self, index: usize, plan: &KeyedPlan) -> bool {
        if !plan.checked {
            return true;
        }
        let columns = &self.prepared.subqueries[index].schema.columns;
        let params = self.blocks[index].buffer.borrow();
        plan.keys.iter().all(|(own, slot, _)| {
            let value = &params[*slot];
            value.is_null() || value.data_type() == columns[*own].data_type
        })
    }

    /// The general path's rule for its index nested loop, with the parent
    /// block's rows as the outer rows; only the statement's LIMIT counts
    fn probe_cheaper(&self, index: usize, plan: &KeyedPlan) -> bool {
        let sq = &self.prepared.subqueries[index];
        let parent_rows = match sq.parent {
            // A parent without FROM reads one row
            Some(parent) => Some(
                self.tables[parent as usize]
                    .as_ref()
                    .map_or(1, BlockInput::row_count),
            ),
            None => self.statement_rows.get(),
        };
        // A keyed plan reads a typed column, so its block has a table
        let Some(table) = self.tables[index].as_ref().and_then(BlockInput::table) else {
            return true;
        };
        block_plan::probe_cheaper(
            table,
            &sq.schema.columns[plan.keys[0].0].name,
            self.statement_limit.filter(|_| sq.parent.is_none()),
            parent_rows,
            plan.asks_more(),
        )
    }

    /// The keyed set's answer for the buffer filled: FALSE for a NULL key
    fn keyed_lookup(&self, index: usize, existence: &Kept, plan: &KeyedPlan) -> Result<bool> {
        if self.blocks[index].keyed_set.borrow().is_none() {
            #[cfg(feature = "test-failpoints")]
            crate::executor::failpoints::prepared_strategy_ran(
                crate::executor::failpoints::PreparedStrategy::KeyedSet,
            );
            self.keyed_set(index, existence, plan)?;
        }
        #[cfg(feature = "test-failpoints")]
        crate::executor::failpoints::prepared_exists_looked_up();
        let sets = self.blocks[index].keyed_set.borrow();
        let set = sets
            .as_ref()
            .ok_or_else(|| Error::internal("a keyed set not built"))?;
        let params = self.blocks[index].buffer.borrow();
        let outcome = match plan.keys.as_slice() {
            [(_, slot, _)] => {
                let key = &params[*slot];
                if key.is_null() {
                    return Ok(false);
                }
                set.outcomes.get(std::slice::from_ref(key))
            }
            keys => {
                let mut key: SmallVec<[Value; 4]> = SmallVec::with_capacity(keys.len());
                for (_, slot, _) in keys {
                    if params[*slot].is_null() {
                        return Ok(false);
                    }
                    key.push(params[*slot].clone());
                }
                set.outcomes.get(key.as_slice())
            }
        };
        match outcome {
            Some(ExistsOutcome::Passed) => Ok(true),
            Some(ExistsOutcome::Failed(e)) => Err((**e).clone()),
            None => Ok(false),
        }
    }

    /// The block's keyed set, built on first need or taken from a run
    /// before whose stamp still holds
    fn keyed_set(
        &self,
        index: usize,
        existence: &Kept,
        plan: &KeyedPlan,
    ) -> Result<CompactArc<ExistsKeys>> {
        if let Some(set) = self.blocks[index].keyed_set.borrow().as_ref() {
            return Ok(CompactArc::clone(set));
        }
        let answer = self.read_once(index, || {
            self.kept(existence, || {
                self.build_keyed_set(index, plan)
                    .map(|set| BlockAnswer::Keyed(CompactArc::new(set)))
            })
        })?;
        let BlockAnswer::Keyed(set) = answer else {
            return Err(Error::internal("a value kept for a keyed set"));
        };
        *self.blocks[index].keyed_set.borrow_mut() = Some(CompactArc::clone(&set));
        Ok(set)
    }

    /// Every candidate of the block grouped by its key: whether one passed
    /// what the keys leave of the WHERE, or else the first error one raised.
    /// A row with a NULL key is no key's candidate
    fn build_keyed_set(&self, index: usize, plan: &KeyedPlan) -> Result<ExistsKeys> {
        #[cfg(feature = "test-failpoints")]
        {
            crate::executor::failpoints::prepared_exists_set_built();
            crate::executor::failpoints::inner_table_read_whole();
        }
        let sq = &self.prepared.subqueries[index];
        let mut vm = self.blocks[index].vm.borrow_mut();
        let params = self.blocks[index].buffer.borrow();
        let slots_failed = self.blocks[index].failed.borrow();
        let values: Option<Vec<Value>> = plan.pushdown.iter().map(|c| c.value(&params)).collect();
        let mut bound = None;
        if let Some(values) =
            values.filter(|_| !plan.pushdown.is_empty() && slots_failed.is_empty())
        {
            BoundPushdown::bind(&plan.pushdown, &mut bound, values);
        }
        let mut scanner = self.scan(index, bound.as_ref().map(BoundPushdown::expr))?;
        let decided = sq.filter.is_none() || (bound.is_some() && plan.pushed_whole);
        let mut set = ExistsKeys::default();
        'rows: while scanner.next() {
            self.ctx.charge(DeadlineSite::Block, 1)?;
            let row = scanner.row();
            let mut key: SmallVec<[Value; 1]> = SmallVec::with_capacity(plan.keys.len());
            for (column, _, _) in &plan.keys {
                match row.get(*column) {
                    Some(value) if !value.is_null() => key.push(value.clone()),
                    _ => continue 'rows,
                }
            }
            if matches!(
                set.outcomes.get(key.as_slice()),
                Some(ExistsOutcome::Passed)
            ) {
                continue;
            }
            let outcome = if decided {
                ExistsOutcome::Passed
            } else {
                let exec = self.exec_over(row, &params).with_subquery_executor(self);
                match self.passes_rest(sq, &mut vm, &exec, &slots_failed) {
                    Ok(true) => ExistsOutcome::Passed,
                    Ok(false) => continue,
                    Err(e) => ExistsOutcome::Failed(Box::new(deferred(e)?)),
                }
            };
            match set.outcomes.entry(key) {
                std::collections::hash_map::Entry::Occupied(mut kept) => {
                    if matches!(outcome, ExistsOutcome::Passed) {
                        kept.insert(outcome);
                    }
                }
                std::collections::hash_map::Entry::Vacant(free) => {
                    free.insert(outcome);
                }
            }
        }
        if let Some(err) = scanner.err() {
            return Err(err.clone());
        }
        set.failed = set
            .outcomes
            .values()
            .any(|outcome| matches!(outcome, ExistsOutcome::Failed(_)));
        Ok(set)
    }

    /// The block's answer for this run: kept from a run before when its
    /// stamp still holds, else computed and kept under the stamp taken
    /// before the read, where the run may keep one
    fn kept(
        &self,
        existence: &Kept,
        compute: impl FnOnce() -> Result<BlockAnswer>,
    ) -> Result<BlockAnswer> {
        let (origin, key, stamp) = self.kept_origin(existence);
        if let Some(answer) = Self::kept_before((&origin, key, stamp.as_ref())) {
            return Ok(answer);
        }
        let answer = compute()?;
        if let Some(stamp) = stamp {
            cache_block_answer(&origin, key, stamp, answer.clone());
        }
        Ok(answer)
    }

    /// The answer a run before kept under `origin` and a stamp that still
    /// holds; a probes' budget is none: the set read past it replaces it
    fn kept_before(
        (origin, key, stamp): (&BlockOrigin<'_>, u64, Option<&SubqueryStamp>),
    ) -> Option<BlockAnswer> {
        get_cached_block_answer(origin, key, stamp?)
            .filter(|answer| !matches!(answer, BlockAnswer::ProbeBudget(_)))
    }

    /// [`Self::kept`] for value block `index`. A call that reads one row by
    /// a parameter's key computes its answer and keeps none: a key that
    /// changes from run to run misses, and the read costs less than keeping.
    /// A call the key read does not take, as one whose key is no integer, keeps
    fn kept_value(
        &self,
        index: usize,
        sq: &PreparedSubquery,
        existence: &Kept,
        compute: impl FnOnce() -> Result<BlockAnswer>,
    ) -> Result<BlockAnswer> {
        let by_parameter = existence
            .params
            .as_deref()
            .is_none_or(|read| !read.is_empty());
        // The statement's parameters stand in the buffer before its first fill
        let by_key = by_parameter
            && sq.grouping.is_none()
            && sq.order.is_none()
            && (self.point_key(index, sq, &self.blocks[index].buffer.borrow())).is_some();
        match by_key {
            true => compute(),
            false => self.kept(existence, compute),
        }
    }

    /// What the block's answer is kept under across runs, with the stamp
    /// taken now, None where the run keeps none or a DDL came since it
    /// opened its tables: it reads the columns they had then
    fn kept_origin<'k>(
        &'k self,
        existence: &'k Kept,
    ) -> (BlockOrigin<'k>, u64, Option<SubqueryStamp>) {
        let statement = self.statement;
        let keeps = !existence.reads_source
            && Executor::reads_cacheable_rows(statement)
            && !Executor::expression_varies_by_statement(&existence.identity, statement);
        let stamp = if keeps {
            self.executor
                .subquery_cache_stamp(&existence.tables, statement.statement_view())
                .filter(|stamp| stamp.schema == self.schema_epoch)
        } else {
            None
        };
        let origin = BlockOrigin {
            block_key: existence.identity_key,
            scopes: &existence.scopes,
            params: statement.params(),
            read: existence.params.as_deref(),
        };
        let key = origin.key();
        (origin, key, stamp)
    }
}

impl SubqueryExecutor for PreparedRunner<'_> {
    fn rows_asking(&self, rows: usize) {
        self.ask_rows(Some(rows));
    }

    fn execute_scalar(&self, subquery_index: u16, caller: &ExecuteContext) -> Result<Value> {
        self.scalar_at(subquery_index, caller, self.holes)
    }

    fn execute_exists(&self, subquery_index: u16, caller: &ExecuteContext) -> Result<bool> {
        self.exists_answer(subquery_index as usize, caller, self.holes)
    }

    fn execute_in(
        &self,
        subquery_index: u16,
        value: &Value,
        caller: &ExecuteContext,
    ) -> Result<Option<bool>> {
        let tested = std::slice::from_ref(value);
        self.members_answer(subquery_index as usize, tested, caller, self.holes)
    }

    fn execute_quantified(
        &self,
        subquery_index: u16,
        value: &Value,
        _op: CompareOp,
        _all: bool,
        caller: &ExecuteContext,
    ) -> Result<Option<bool>> {
        let tested = std::slice::from_ref(value);
        self.members_answer(subquery_index as usize, tested, caller, self.holes)
    }

    fn execute_row_members(
        &self,
        subquery_index: u16,
        row: &[Value],
        caller: &ExecuteContext,
    ) -> Result<Option<bool>> {
        self.row_members_answer(subquery_index as usize, row, caller, self.holes)
    }

    fn kept_members(&self, subquery_index: u16) -> Option<&KeptMembers> {
        match self.blocks.get(subquery_index as usize)?.members.get()? {
            BlockAnswer::Members(set) => Some(&set.members),
            _ => None,
        }
    }

    fn reads_parent(&self, subquery_index: u16) -> bool {
        self.prepared
            .subqueries
            .get(subquery_index as usize)
            .is_none_or(|sq| !sq.uncorrelated() || sq.parent.is_some())
    }

    fn params(&self) -> Option<&[Value]> {
        Some(&self.base)
    }

    fn failed_slots(&self) -> &[(usize, Error)] {
        self.slot_failures()
    }

    fn window_failure(&self) -> Option<&Error> {
        self.window_failure.as_deref()
    }

    fn bind_members(&self, program: &SharedProgram) -> Option<SharedProgram> {
        self.bound_program(program)
    }
}

/// A run's blocks as one site of a join statement calls them: the run's
/// state, and the holes compiled for the layout of the row the site reads
pub(crate) struct SiteRunner<'r> {
    runner: &'r PreparedRunner<'r>,
    holes: &'r HoleSet,
}

impl<'r> SiteRunner<'r> {
    pub(crate) fn new(runner: &'r PreparedRunner<'r>, holes: &'r HoleSet) -> Self {
        Self { runner, holes }
    }
}

impl SubqueryExecutor for SiteRunner<'_> {
    fn rows_asking(&self, rows: usize) {
        self.runner.ask_rows(Some(rows));
    }

    fn execute_scalar(&self, subquery_index: u16, caller: &ExecuteContext) -> Result<Value> {
        self.runner.scalar_at(subquery_index, caller, self.holes)
    }

    fn execute_exists(&self, subquery_index: u16, caller: &ExecuteContext) -> Result<bool> {
        self.runner
            .exists_answer(subquery_index as usize, caller, self.holes)
    }

    fn execute_in(
        &self,
        subquery_index: u16,
        value: &Value,
        caller: &ExecuteContext,
    ) -> Result<Option<bool>> {
        let tested = std::slice::from_ref(value);
        self.runner
            .members_answer(subquery_index as usize, tested, caller, self.holes)
    }

    fn execute_quantified(
        &self,
        subquery_index: u16,
        value: &Value,
        _op: CompareOp,
        _all: bool,
        caller: &ExecuteContext,
    ) -> Result<Option<bool>> {
        let tested = std::slice::from_ref(value);
        self.runner
            .members_answer(subquery_index as usize, tested, caller, self.holes)
    }

    fn execute_row_members(
        &self,
        subquery_index: u16,
        row: &[Value],
        caller: &ExecuteContext,
    ) -> Result<Option<bool>> {
        self.runner
            .row_members_answer(subquery_index as usize, row, caller, self.holes)
    }

    fn kept_members(&self, subquery_index: u16) -> Option<&KeptMembers> {
        self.runner.kept_members(subquery_index)
    }

    fn reads_parent(&self, subquery_index: u16) -> bool {
        self.runner.reads_parent(subquery_index)
    }

    fn params(&self) -> Option<&[Value]> {
        Some(&self.runner.base)
    }

    fn failed_slots(&self) -> &[(usize, Error)] {
        self.runner.slot_failures()
    }

    fn window_failure(&self) -> Option<&Error> {
        self.runner.window_failure.as_deref()
    }
}
