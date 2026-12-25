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

/// ORDER BY keys as output columns, each with its direction and NULLS order
type OrderKeys = Vec<(Option<usize>, bool, Option<bool>)>;

/// One statement shape compiled against its tables' columns
#[derive(Debug)]
pub struct PreparedSelect {
    pub(crate) validity: PlanValidity,
    /// The CTEs its context bound
    pub(crate) cte_scope: CteScope,
    /// The columns of the statement's table or derived table at preparation
    pub(super) columns: CompactArc<Vec<String>>,
    pub(super) blocks: PreparedBlocks,
    pub(super) holes: HoleSet,
    pub(super) where_: PreparedWhere,
    pub(super) projection: PreparedProjection,
    /// The uncorrelated member blocks the output reads, read before any row
    pub(super) ahead: Vec<u16>,
    pub(super) output_columns: CompactArc<Vec<String>>,
    /// The output columns the statement shows; the sort's keys follow them
    pub(super) visible: usize,
    /// Where each output column comes from, for an ORDER BY to bind by
    pub(super) layout: Option<CompactArc<OutputLayout>>,
    /// Each ORDER BY key as the output column it sorts by, with its
    /// direction and NULLS order; None when a key is no output column
    pub(super) order_keys: Option<OrderKeys>,
    /// The planner's decision for a statement that asks no block and takes
    /// no set; None leaves the table to choose how it reads
    pub(super) plan: Option<Plan>,
    /// The WHERE holds no subquery and a term that is a statement constant,
    /// which a run reads to tell whether it keeps no row
    constant_where: bool,
    /// The statement has window functions: its rows are read whole and the
    /// window step computes its SELECT list over them
    pub(super) windowed: bool,
    /// The statement aggregates its rows into one: they are read whole and
    /// fed to its calls, unless the table answers them
    pub(super) aggregated: bool,
    /// The statement is a DISTINCT its run groups: the groups are its
    /// distinct rows
    pub(super) distinct_grouped: bool,
    /// Those calls, parsed once, each later argument not written as its
    /// value read by each run
    calls: Option<PreparedCalls>,
    /// The programs feeding its calls, compiled by the first run
    feed: HeldFeed,
    /// The programs of its windows, which every plan of them holds
    pub(super) windows: HeldWindow,
    /// The statement the window step or the aggregation computes: the one
    /// prepared, a set operation's first branch, with each DISTINCT ON key
    /// its list does not compute riding along as a hidden item
    pub(super) computed: Option<SelectStatement>,
    /// The count or bound the table keeps that answers the statement before
    /// its run, through no transaction's writes and no statement's view
    pub(crate) quiet: Option<super::planned_aggregate::PlannedAggregate>,
    /// The window step's plan, made once when no run changes it; None makes
    /// it on each run
    pub(super) window: Option<super::window::WindowPlan<'static>>,
    /// Its VALUES rows or table function arguments compiled over the blocks
    /// when a value holds a subquery; None evaluates them as written
    pub(super) source_values: Option<SourcePrograms>,
}

/// A VALUES list's rows, or a table function's arguments as one row, each
/// value a program over no row that reads the statement's blocks
pub(super) type SourcePrograms = Box<[Box<[SharedProgram]>]>;

/// A statement's aggregate calls, with a held program for each later
/// argument a call keeps as written, one list for each call
#[derive(Debug)]
pub(crate) struct PreparedCalls {
    pub(super) calls: Vec<SqlAggregateFunction>,
    pub(super) arguments: Box<[Box<[HeldOnce]>]>,
    /// The output names of a statement without GROUP BY whose SELECT list
    /// is nothing but its calls, see [`Executor::calls_alone`]
    pub(crate) alone: Option<CompactArc<Vec<String>>>,
    /// The places found in each list of columns a run read the calls over
    places: Shelf<Vec<String>, ColumnPlaces>,
    /// The SELECT list's projection over each source's columns and slot names
    projections: Shelf<(Vec<String>, Vec<String>), PostProjection>,
}

/// Where a run finds names in the columns it reads: each column by name,
/// the column each call reads alone, and each call's expression compiled
/// for the table to compute
#[derive(Debug)]
pub(crate) struct ColumnPlaces {
    pub(crate) map: StringMap<usize>,
    pub(crate) calls: Vec<Option<usize>>,
    pub(crate) arguments: Vec<Option<super::planned_aggregate::CompiledArgument>>,
}

impl PreparedCalls {
    /// The places of `columns`, found once for the runs that read them
    pub(crate) fn places(&self, columns: &[String]) -> Arc<ColumnPlaces> {
        let wanted = |held: &Vec<String>| held.as_slice() == columns;
        if let Some(held) = self.places.find(wanted) {
            return held;
        }
        let places = Arc::new(ColumnPlaces {
            map: build_column_index_map(columns),
            calls: Executor::call_columns(&self.calls, columns),
            arguments: Executor::call_arguments(&self.calls, columns),
        });
        self.places
            .hold(wanted, || columns.to_vec(), || Arc::clone(&places));
        places
    }

    /// The projection over slot rows named `slots` from rows of `columns`,
    /// which `build` makes once for the runs that read them
    pub(crate) fn projection(
        &self,
        columns: &[String],
        slots: &[String],
        build: impl FnOnce() -> Result<PostProjection>,
    ) -> Result<Arc<PostProjection>> {
        let wanted = |(held, named): &(Vec<String>, Vec<String>)| held == columns && named == slots;
        if let Some(held) = self.projections.find(wanted) {
            return Ok(held);
        }
        let projection = Arc::new(build()?);
        let key = || (columns.to_vec(), slots.to_vec());
        self.projections
            .hold(wanted, key, || Arc::clone(&projection));
        Ok(projection)
    }
}

/// A run's aggregate calls, the blocks answering them, their held feed and
/// what the statement holds for them
pub(super) type HeldCalls<'a> = (
    &'a [SqlAggregateFunction],
    Option<&'a dyn SubqueryExecutor>,
    Option<&'a HeldFeed>,
    Option<&'a PreparedCalls>,
);

/// What a run of a statement that aggregates its rows or computes windows
/// over them reads them by, as the statement prepared it
#[derive(Clone, Copy)]
pub(crate) struct RowsRead<'p> {
    pub(super) where_: &'p PreparedWhere,
    pub(super) read: Option<&'p Read>,
    /// The calls, None when the statement does not aggregate
    pub(super) calls: Option<&'p PreparedCalls>,
    /// The programs feeding the calls
    pub(super) feed: Option<&'p HeldFeed>,
    /// The programs of the statement's windows
    pub(super) windows: Option<&'p HeldWindow>,
    /// The windows run over the groups
    pub(super) windowed: bool,
    pub(super) constant_where: bool,
    pub(super) pruned: Option<bool>,
    pub(super) source_values: Option<&'p [Box<[SharedProgram]>]>,
    /// The output asks the statement's blocks, which the run answers
    pub(super) blocks: bool,
    /// A DISTINCT run as a grouping, whose rows stream into the groups as
    /// a DISTINCT keeps only the rows it has not seen
    pub(super) distinct_grouped: bool,
}

impl RowsRead<'_> {
    /// Whether a run of `stmt` in `ctx` keeps no row: a constant AND term
    /// of its WHERE is false or NULL with the functions of `registry`, which
    /// no read reaches a row before
    pub(super) fn keeps_no_row(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        registry: &FunctionRegistry,
    ) -> bool {
        self.pruned.unwrap_or_else(|| {
            // Every value of a VALUES list is evaluated, as the general path does
            self.constant_where
                && !matches!(
                    stmt.table_expr.as_deref(),
                    Some(Expression::ValuesSource(_))
                )
                && stmt
                    .where_clause
                    .as_deref()
                    .is_some_and(|w| true_for_no_row(w, ctx, registry))
        })
    }

    /// The scan the plan chose
    pub(super) fn scan(&self) -> Option<&ScanChoice> {
        self.read.and_then(Read::scan)
    }
}

impl PreparedSelect {
    /// The plan of a statement the planner reads by a scan of `table` or
    /// over a source whose statement's plan is `body`, as EXPLAIN shows it,
    /// its constant terms by the functions of `registry`, its key read shown
    /// when the run is `keyed`; None for a statement it does not plan so
    pub(crate) fn explain(
        &self,
        stmt: &SelectStatement,
        (table, registry): (&str, &FunctionRegistry),
        body: Vec<String>,
        keyed: bool,
    ) -> Option<Vec<String>> {
        let plan = self.plan.as_ref().filter(|plan| {
            plan.read.scan().is_some()
                || matches!(
                    plan.read,
                    Read::Source(_)
                        | Read::PkGet(_)
                        | Read::UniqueGet(_)
                        | Read::IndexGet(_)
                        | Read::Scan(None)
                )
        })?;
        // A source's rows are each judged by the whole WHERE
        let pushed = match plan.read {
            Read::Source(_) => stmt.where_clause.as_deref(),
            _ => self.where_.pushdown.as_ref(),
        };
        let keys = (!stmt.order_by.is_empty()).then(|| {
            let keys: Vec<String> = stmt.order_by.iter().map(|o| o.to_string()).collect();
            keys.join(", ")
        });
        let distinct_on = (!stmt.distinct_on.is_empty()).then(|| {
            let keys: Vec<String> = stmt.distinct_on.iter().map(|k| k.to_string()).collect();
            keys.join(", ")
        });
        let empty_unless = stmt
            .where_clause
            .as_deref()
            .filter(|_| self.constant_where)
            .map(|where_clause| {
                let mut terms = Vec::new();
                any_constant_term(where_clause, registry, &mut |term| {
                    terms.push(term.to_string());
                    false
                });
                terms.join(" AND ")
            });
        let offset = stmt
            .offset
            .as_deref()
            .filter(|offset| !matches!(offset, Expression::IntegerLiteral(lit) if lit.value == 0))
            .map(Expression::to_string);
        let windows = self.windowed.then(|| {
            let mut windows = Vec::new();
            for expr in stmt
                .columns
                .iter()
                .chain(stmt.order_by.iter().map(|ob| &ob.expression))
            {
                Executor::collect_all_windows_in_expression(expr, &mut windows);
            }
            let windows: Vec<String> = windows.iter().map(|w| w.to_string()).collect();
            windows.join(", ")
        });
        Some(
            plan.explain(PlanText {
                table,
                limit: stmt.limit.as_deref().map(Expression::to_string),
                offset,
                keys,
                distinct_on,
                having: stmt.having.as_deref().map(Expression::to_string),
                windows,
                aggregate: self.aggregated.then(|| {
                    // An item a window computes shows on the Window step
                    let items: Vec<String> = stmt
                        .columns
                        .iter()
                        .filter(|c| !QueryClassification::expression_has_window_function(c))
                        .map(item_name)
                        .collect();
                    // A DISTINCT run as a grouping shows the keys it groups by
                    let computed = self.computed.as_ref().unwrap_or(stmt);
                    let group = computed.group_by.to_string();
                    match group.is_empty() {
                        true => items.join(", "),
                        false => format!("{} by {group}", items.join(", ")),
                    }
                }),
                names: &self.output_columns[..self.visible],
                pushed,
                filtered: stmt.where_clause.as_deref(),
                ordered: Executor::ordered_read_column(stmt)
                    .map(|(column, ascending, _)| (column.into(), ascending))
                    .or_else(|| {
                        let (keys, ascending) = Executor::ordered_read_keys(stmt)?;
                        let columns: Vec<&str> = keys.iter().map(|&(c, _)| c).collect();
                        Some((columns.join(", ").into(), ascending))
                    }),
                empty_unless,
                body,
                keyed,
            }),
        )
    }

    /// Reads the statement's rows by its primary key equality, else a unique
    /// index's, else, unless `ordered`, a non-unique index's of the column
    /// alone; skipping `offset` rows and keeping `limit`, for a statement
    /// that asks no block, takes no set and computes no sort or DISTINCT ON
    /// key; a run whose key names no row reads as the plan did
    pub(crate) fn read_by_key(
        &mut self,
        (table, store): (SmartString, &Arc<VersionStore>),
        (schema, token): (CompactArc<Schema>, LayoutToken),
        (offset, limit): (usize, Option<usize>),
        ordered: bool,
    ) {
        // A key read hands its row back without its row id
        if self.where_.narrowing.is_some() || !self.where_.sets.is_empty() || self.where_.widen {
            return;
        }
        #[cfg(feature = "test-failpoints")]
        if crate::test_failpoints::key_reads_off() {
            return;
        }
        let Some(items) = self.output_items() else {
            return;
        };
        // An index read is asked the whole WHERE, its own equality too
        let mut instead = Vec::new();
        let (key, filter, by) = match self.where_.point.clone() {
            Some((key, filter)) => (key, filter, KeyReadBy::Pk),
            None if self.asks_blocks() => return,
            None => {
                let equalities = &self.where_.equalities;
                let unique = equalities
                    .iter()
                    .find(|key| store.has_unique_index_on(key.index))
                    .map(|key| (key, KeyReadBy::Unique));
                let readable = |key: &&PreparedComparison| {
                    store.index_on(key.index).is_some_and(|index| {
                        matches!(
                            index.index_type(),
                            crate::core::IndexType::BTree
                                | crate::core::IndexType::Hash
                                | crate::core::IndexType::Bitmap
                        )
                    })
                };
                let indexed = || {
                    let mut keys = equalities.iter().filter(readable).filter(|_| !ordered);
                    let first = keys.next()?;
                    // Each run reads the key whose index holds the fewest ids
                    instead = keys.cloned().collect();
                    Some((first, KeyReadBy::Index))
                };
                match unique.or_else(indexed) {
                    Some((key, by)) => (key.clone(), Some(self.where_.whole.program.clone()), by),
                    None => return,
                }
            }
        };
        let projection = Projection::of(items);
        let mut steps = SmallVec::new();
        if limit.is_some() || offset > 0 {
            steps.push(Step::Limit);
        }
        steps.push(Step::Project);
        if filter.is_some() {
            steps.push(Step::Filter);
        }
        let otherwise = Box::new(self.plan.take().map_or(Read::Scan(None), |plan| plan.read));
        let projection_binds = projection.binds_params();
        let read = KeyRead {
            key,
            instead,
            otherwise,
            filter,
            whole_row: projection.is_columns_in_order(schema.columns.len()),
            projection,
            projection_binds,
            needed: self.where_.needed.clone(),
            names: CompactArc::clone(&self.output_columns),
            offset,
            limit,
            table,
            schema,
            token,
            store: Arc::downgrade(store),
        };
        self.plan = Some(Plan {
            steps,
            read: match by {
                KeyReadBy::Pk => Read::PkGet(read),
                KeyReadBy::Unique => Read::UniqueGet(read),
                KeyReadBy::Index => Read::IndexGet(read),
            },
        });
    }

    /// [`RowsRead::keeps_no_row`] for a run of this statement
    pub(crate) fn keeps_no_row(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        registry: &FunctionRegistry,
    ) -> bool {
        self.rows_read().keeps_no_row(stmt, ctx, registry)
    }

    /// What a run reads the statement's rows by
    pub(super) fn rows_read(&self) -> RowsRead<'_> {
        RowsRead {
            where_: &self.where_,
            read: self.plan.as_ref().map(|plan| &plan.read),
            calls: self.calls.as_ref(),
            feed: Some(&self.feed),
            windows: Some(&self.windows),
            windowed: self.windowed,
            constant_where: self.constant_where,
            pruned: None,
            source_values: self.source_values.as_deref(),
            blocks: false,
            distinct_grouped: self.distinct_grouped,
        }
    }

    /// Whether the WHERE holds a constant AND term, which a run asks first
    pub(crate) fn has_constant_where(&self) -> bool {
        self.constant_where
    }

    /// Whether `stmt`'s WHERE holds no subquery and a term that is a
    /// statement constant, with the functions of `registry`
    pub(super) fn constant_where(stmt: &SelectStatement, registry: &FunctionRegistry) -> bool {
        stmt.where_clause
            .as_deref()
            .is_some_and(|w| !Executor::has_subqueries(w) && has_constant_term(w, registry))
    }

    /// The calls of `written`, a later argument not written as a value kept
    /// as written for each run to read through its held program
    pub(super) fn held_calls(
        executor: &Executor,
        written: &SelectStatement,
    ) -> Result<PreparedCalls> {
        let calls = executor.parse_held_aggregations(written)?;
        let arguments = calls
            .iter()
            .map(|call| {
                let written = call.extra_exprs.as_deref().map_or(0, <[Expression]>::len);
                (0..written).map(|_| HeldOnce::new()).collect()
            })
            .collect();
        let alone = (written.group_by.columns.is_empty())
            .then(|| Executor::calls_alone(written, &calls))
            .flatten()
            .map(CompactArc::new);
        Ok(PreparedCalls {
            calls,
            arguments,
            alone,
            places: Shelf::new(),
            projections: Shelf::new(),
        })
    }

    /// `read` under the index read the window rule chooses for `written`'s
    /// window functions over every row, or the source the aggregate rule
    /// picks for its calls, over the indexes of `store`; `blocks` when its
    /// windows ask the statement's blocks
    pub(super) fn rows_read_plan(
        executor: &Executor,
        written: &SelectStatement,
        (windowed, aggregated, blocks): (bool, bool, bool),
        ctx: &ExecutionContext,
        schema: &Schema,
        store: &VersionStore,
        read: Read,
    ) -> Result<Read> {
        // Window functions over every row read them through an index
        // as the window rule chooses
        let window = (windowed && !aggregated && written.where_clause.is_none())
            .then(|| {
                Executor::window_read(
                    written,
                    schema,
                    |column| store.get_index_by_column(column).is_some(),
                    blocks,
                )
            })
            .flatten();
        let read = match window {
            Some(window) => Read::Window {
                read: window,
                otherwise: Box::new(read),
            },
            None => read,
        };
        if !aggregated {
            return Ok(read);
        }
        // The aggregate's row from where the one rule says, else from the
        // rows the read passes
        let indexed =
            |column: &str| super::planned_aggregate::bounds(store.get_index_by_column(column));
        let classification = get_classification(written);
        let rule = executor.aggregate_read_plan(
            written,
            &classification,
            (ctx, false),
            schema,
            indexed,
        )?;
        Ok(match rule {
            Some(AggregatePlan {
                aggregations,
                read: AggregateRead::Global { source, .. },
                ..
            }) => Read::Aggregated {
                source,
                column: aggregations
                    .first()
                    .map(|agg| SmartString::from(bare_name(&agg.column_lower))),
                otherwise: Box::new(read),
            },
            Some(AggregatePlan {
                read:
                    AggregateRead::Grouped {
                        source,
                        groups,
                        walks,
                    },
                ..
            }) => Read::Grouped {
                source,
                groups: groups
                    .into_iter()
                    .map(|(name, key)| (SmartString::from(name), key))
                    .collect(),
                walks,
                otherwise: Box::new(read),
            },
            None => read,
        })
    }

    /// The key read the plan chose, and what reads it
    pub(crate) fn key_read(&self) -> Option<(&KeyRead, KeyReadBy)> {
        match self.plan.as_ref().map(|plan| &plan.read) {
            Some(Read::PkGet(read)) => Some((read, KeyReadBy::Pk)),
            Some(Read::UniqueGet(read)) => Some((read, KeyReadBy::Unique)),
            Some(Read::IndexGet(read)) => Some((read, KeyReadBy::Index)),
            _ => None,
        }
    }

    /// Whether a run may answer before it opens the statement's snapshot:
    /// by its key read, or from the count or bound the table keeps
    pub(crate) fn answers_first(&self) -> bool {
        self.key_read().is_some() || self.quiet.is_some()
    }

    /// Whether a run asks a block: a subquery, a run slot or a read ahead
    pub(super) fn asks_blocks(&self) -> bool {
        !self.blocks.subqueries.is_empty()
            || !self.blocks.run_slots.is_empty()
            || !self.ahead.is_empty()
    }

    /// The output as items of the shared projection, for a statement that
    /// asks no block and computes no sort or DISTINCT ON key
    pub(super) fn output_items(&self) -> Option<Vec<Item>> {
        if self.asks_blocks() {
            return None;
        }
        let items = self
            .projection
            .outputs
            .iter()
            .map(|output| match output {
                Output::Column(index) => Some(Item::Column(*index)),
                Output::Program(computed) => Some(computed.item.clone()),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()?;
        (items.len() == self.visible).then_some(items)
    }
}

impl PreparedSelect {
    /// Prepare `stmt` over its table, named `scope_name` and holding
    /// `columns`, for executions with `param_count` positional parameters;
    /// `keyed_branch` when it is a set operation's first branch whose rows
    /// the whole one's DISTINCT ON reads by the layout. A `stored` table's
    /// rows have row ids. A view only its run names runs when the caller
    /// `runs`
    #[allow(clippy::too_many_arguments)]
    pub(in crate::executor) fn prepare(
        executor: &Executor,
        ctx: &ExecutionContext,
        stmt: &SelectStatement,
        (schema, stored): (&Schema, bool),
        scope_name: &SmartString,
        param_count: usize,
        (epoch, runs): (u64, bool),
        keyed_branch: bool,
    ) -> Result<Self> {
        let registry = global_registry();
        let grouping = distinct_as_grouping(stmt, schema);
        let stmt = grouping.as_ref().unwrap_or(stmt);
        let scope = match stored {
            true => ScopeTable::of_table(scope_name.clone(), schema, names_rowid(stmt))?,
            false => ScopeTable::of(scope_name.clone(), schema),
        };
        // A statement with window functions reads its rows as a SELECT * of
        // them would, and its window step computes the SELECT list over them
        let windowed = Self::computes_windows(stmt);
        // A statement that aggregates its rows reads them as the windowed
        // one does, its calls computed over them and its windows over the
        // groups
        let aggregated = Self::aggregates(stmt);
        // A DISTINCT ON key the list does not compute rides along as a
        // hidden item, computed over the rows or the groups
        let computed_stmt = (windowed || aggregated).then(|| {
            Executor::with_distinct_on_items(stmt, &get_classification(stmt))
                .unwrap_or_else(|| stmt.clone())
        });
        let computed = computed_stmt.as_ref().unwrap_or(stmt);
        let rows_stmt;
        let written = stmt;
        let stmt = match windowed || aggregated {
            true => {
                rows_stmt = Self::rows_of(stmt);
                &rows_stmt
            }
            false => stmt,
        };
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
        let mut run_slots = Vec::new();
        let parts = match stmt.where_clause.as_deref() {
            Some(where_clause) => {
                // A WHERE reads the aliases the statement writes, not the
                // rows' own list an aggregating or windowed one reads by
                let where_clause = with_aliases(where_clause, &written.columns, &scope.columns);
                builder.statement_where(&chain, schema, &where_clause, &mut work, &mut run_slots)?
            }
            None => WhereParts::every_row(),
        };
        // The SELECT items and ORDER BY keys holding subqueries, rewritten for
        // the blocks; an uncorrelated value they read is a run slot, read once
        // before the statement reads a row
        let first_output_block = builder.subqueries.len();
        let mut output = |expr: &Expression| -> Result<Option<Expression>> {
            if !mentions_subquery(expr) {
                return Ok(None);
            }
            let rewritten = builder.rewrite(&chain, None, expr, &mut Rewritten::default())?;
            builder.slotted(&rewritten, &mut run_slots).map(Some)
        };
        let select = stmt
            .columns
            .iter()
            .map(|column| output(unaliased(column)))
            .collect::<Result<Vec<_>>>()?;
        // A key that is a SELECT item holding subqueries reads that item,
        // so its blocks and run slots are the item's
        let repeats = |key: &Expression| {
            mentions_subquery(key)
                && stmt
                    .columns
                    .iter()
                    .any(|c| ExprKey::of(unaliased(c)) == ExprKey::of(key))
        };
        let width = scope.columns.len();
        let shown = star_width(&scope, width);
        let items = projected_aliases(stmt, &scope.columns, |_| shown);
        // Only a key holding a subquery reads the projected row's aliases
        let keyed = stmt
            .order_by
            .iter()
            .map(|ob| &ob.expression)
            .chain(&stmt.distinct_on)
            .any(mentions_subquery);
        let key_scope = keyed.then(|| scope.with_items(&items));
        let key_scopes = [key_scope.as_ref().unwrap_or(&scope)];
        let key_chain = Chain {
            scopes: &key_scopes,
        };
        let mut keys = |exprs: &mut dyn Iterator<Item = &Expression>| {
            let mut rewritten = Vec::new();
            let mut reads = Vec::new();
            for key in exprs {
                let (key, read) = match repeats(key) {
                    true => (None, SmallVec::new()),
                    false => builder.key(&key_chain, width, key, &mut run_slots)?,
                };
                rewritten.push(key);
                reads.push(read);
            }
            Ok::<_, Error>((rewritten, reads))
        };
        let (order_by, order_reads) = keys(&mut stmt.order_by.iter().map(|ob| &ob.expression))?;
        let (distinct_on, distinct_reads) = keys(&mut stmt.distinct_on.iter())?;
        let output_blocks = first_output_block..builder.subqueries.len();
        let source = builder.prepare_source_values(stmt, |b, chain, value| {
            b.rewrite(chain, None, value, &mut Rewritten::default())
        })?;
        let mut read_as = KeyMap::default();
        parts.read_as(schema, &mut read_as);
        let own = CompileContext::bound(registry)
            .with_prepared_subqueries()
            .with_read_as(&read_as);
        let compile = |expr: &Expression| compile_with(&own, expr);
        let source_values = source
            .map(|rows| source_programs(&rows, compile))
            .transpose()?;
        let where_programs = parts.programs(compile)?;
        let run_slots = run_slots
            .iter()
            .map(|(slot, value)| compile(value).map(|p| (*slot, p)))
            .collect::<Result<Vec<_>>>()?;
        let (projection, extra_names, extra_sources) = PreparedProjection::prepare(
            executor,
            stmt,
            &chain,
            &select,
            KeyReads {
                rewritten: [&order_by, &distinct_on],
                items: &items,
                keys: [&order_reads, &distinct_reads],
            },
        )?;
        for column in stmt
            .columns
            .iter()
            .chain(stmt.order_by.iter().map(|ob| &ob.expression))
            .chain(&stmt.distinct_on)
        {
            builder.note_params(unaliased(column));
        }
        let (blocks, holes) = builder.finish(param_count, run_slots)?;
        let ahead = output_blocks
            .filter(|&id| {
                let sq = &blocks.subqueries[id];
                sq.parent.is_none() && sq.member_set_test().is_some()
            })
            .map(|id| u16::try_from(id).map_err(|_| Error::internal("too many subqueries")))
            .collect::<Result<Vec<_>>>()?;
        // The SELECT items holding subqueries as rewritten, their
        // uncorrelated values run slots
        let written_items = &select;
        // Over one table `t.*` is `*`, the projection's expansion; the
        // names' prefix rule for a joined `t.*` would drop columns
        let select: std::borrow::Cow<[Expression]> = if stmt
            .columns
            .iter()
            .any(|c| matches!(c, Expression::QualifiedStar(_)))
        {
            stmt.columns
                .iter()
                .map(|c| match c {
                    Expression::QualifiedStar(star) => Expression::Star(StarExpression {
                        token: star.token.clone(),
                    }),
                    other => other.clone(),
                })
                .collect()
        } else {
            std::borrow::Cow::Borrowed(&stmt.columns)
        };
        let mut output_columns =
            executor.get_output_column_names(&select, &scope.columns, Some(scope_name));
        let visible = output_columns.len();
        output_columns.extend(extra_names);
        // The layout an ORDER BY or DISTINCT ON binds its names by, built
        // with the plan
        let layout = (keyed_branch || !stmt.order_by.is_empty() || !stmt.distinct_on.is_empty())
            .then(|| {
                let mut layout = Executor::select_layout(&select, &scope.columns, Some(scope_name));
                layout.sources.extend(extra_sources);
                CompactArc::new(layout)
            });
        // Each ORDER BY key as the output column it sorts by, when every key is one
        let order_keys = (!stmt.order_by.is_empty())
            .then(|| {
                let (mapped, _) =
                    executor.order_by_columns(stmt, &output_columns, layout.as_deref(), false);
                mapped
                    .into_iter()
                    .zip(&stmt.order_by)
                    .map(|(column, ob)| column.map(|c| (Some(c), ob.ascending, ob.nulls_first)))
                    .collect::<Option<Vec<_>>>()
            })
            .flatten();
        // A DISTINCT ON keeps a row per key of every sorted row, and only then
        // the LIMIT's
        let sort = match stmt.limit.is_some() && order_keys.is_some() && stmt.distinct_on.is_empty()
        {
            true => Step::TopN,
            false => Step::Sort,
        };
        let mut where_ = parts.prepare(where_programs, &blocks, schema, scope.widens());
        let mut steps = SmallVec::new();
        if stmt.limit.is_some() || stmt.offset.is_some() {
            steps.push(Step::Limit);
        }
        // DISTINCT ON keeps a row per key of the sorted rows; DISTINCT is
        // taken before the sort
        if !stmt.distinct_on.is_empty() {
            steps.push(Step::DistinctOn);
        }
        let distinct = stmt.distinct && stmt.distinct_on.is_empty();
        let mut plan = None;
        if let Some(source) = executor.source_line(stmt, ctx)? {
            // The source's line shows the WHERE its rows pass whole
            if aggregated {
                steps = Self::aggregate_steps(written, false);
            } else if windowed {
                steps = Self::window_steps(written, false);
            } else {
                if !stmt.order_by.is_empty() {
                    steps.push(sort);
                }
                if distinct {
                    steps.push(Step::Distinct);
                }
                steps.push(Step::Project);
            }
            let read = Read::Source(source);
            plan = Some(Plan { steps, read });
        } else if let Ok(store) = executor.engine.get_version_store(&schema.table_name) {
            // A set's members and a narrowing's rows are known to a run, which
            // picks its read over them; a block's answer is a run slot, a
            // value the rule takes as a parameter's
            let sets = !where_.sets.is_empty() || where_.narrowing.is_some();
            if sets {
                if !stmt.order_by.is_empty() {
                    steps.push(sort);
                }
                if distinct {
                    steps.push(Step::Distinct);
                }
                steps.push(Step::Project);
                let filtered = where_.conjuncts > where_.pushed;
                if filtered {
                    steps.push(Step::Filter);
                }
                if windowed && !aggregated {
                    steps = Self::window_steps(written, filtered);
                }
                if aggregated {
                    steps = Self::aggregate_steps(written, filtered);
                }
                plan = Some(Plan {
                    steps,
                    read: Read::Scan(None),
                });
            } else {
                // A LIMIT stops the read of rows no step after it reorders or counts
                let stops = stmt.limit.is_some()
                    && stmt.order_by.is_empty()
                    && !stmt.distinct
                    && !aggregated
                    && !windowed;
                let scan = Some(scan_choice(&store, schema, where_.pushdown.as_ref(), stops));
                // A block reads columns of the row that the WHERE's own
                // names do not show
                if blocks.subqueries.is_empty() {
                    // An aggregate's or a window's calls read only the
                    // columns the statement as written names
                    let reads = if aggregated || windowed {
                        written
                    } else {
                        stmt
                    };
                    where_.needed = needed_columns(
                        reads,
                        reads.where_clause.as_deref(),
                        schema.columns.iter().map(|c| c.name_lower.as_str()),
                    );
                }
                // A DISTINCT reads every row before its LIMIT counts them
                let ordered = Executor::ordered_read_column(stmt)
                    .filter(|(column, ..)| {
                        stmt.limit.is_some() && !stmt.distinct && schema.has_column(column)
                    })
                    .and_then(|(column, ascending, _)| {
                        ordered_read(
                            &store,
                            schema,
                            (column, ascending),
                            where_.pushdown.as_ref(),
                            where_.pushed == where_.conjuncts,
                            stmt.offset.is_some(),
                        )
                    })
                    .or_else(|| {
                        let (keys, _) = Executor::ordered_read_keys(stmt)?;
                        let columns: SmallVec<[&str; 4]> = keys.iter().map(|&(c, _)| c).collect();
                        let present = columns.iter().all(|column| schema.has_column(column));
                        (stmt.limit.is_some() && !stmt.distinct && present)
                            .then(|| {
                                keys_ordered_read(
                                    &store,
                                    &columns,
                                    where_.pushdown.as_ref(),
                                    where_.pushed == where_.conjuncts,
                                )
                            })
                            .flatten()
                    });
                // An ORDER BY of a vector distance under a LIMIT reads the
                // nearest rows first; the key is the item the ORDER BY binds
                let bound = order_keys.as_deref().and_then(|keys| {
                    let (column, ..) = keys.first()?;
                    let item = layout.as_deref()?.sources.get((*column)?)?.item;
                    Some(item)
                });
                let nearest = bound
                    .filter(|_| ordered.is_none() && stmt.limit.is_some() && !stmt.distinct)
                    .and_then(|item| {
                        let call = Executor::vector_distance_order(stmt, item)?;
                        // A query vector an uncorrelated block gives is a run
                        // slot by now, a parameter the run binds: the key as
                        // rewritten names it. The column stays as written
                        let written = match item {
                            Some(item) => written_items.get(item),
                            None => order_by.first(),
                        };
                        let slot = written
                            .and_then(Option::as_ref)
                            .and_then(Executor::vector_distance_call)
                            .and_then(|written| match written.arguments.get(1) {
                                Some(slot @ Expression::Parameter(_)) => Some(slot.clone()),
                                _ => None,
                            });
                        Some(match slot {
                            Some(slot) => {
                                let mut call = call.into_owned();
                                call.arguments[1] = slot;
                                std::borrow::Cow::Owned(call)
                            }
                            None => call,
                        })
                    })
                    .and_then(|call| nearest_read(&store, schema, &call));
                if ordered.is_none() && !stmt.order_by.is_empty() {
                    steps.push(sort);
                }
                if distinct {
                    steps.push(Step::Distinct);
                }
                steps.push(Step::Project);
                if where_.conjuncts > where_.pushed {
                    steps.push(Step::Filter);
                }
                let read = match (ordered, nearest) {
                    (Some(read), _) => Read::Ordered {
                        read,
                        otherwise: scan,
                        sort,
                    },
                    (None, Some(read)) => Read::Nearest {
                        read,
                        otherwise: scan,
                    },
                    (None, None) => Read::Scan(scan),
                };
                let classification = get_classification(stmt);
                let read = match distinct_values_column(stmt, &classification, schema) {
                    Some(column) => Read::DistinctValues {
                        column,
                        otherwise: Box::new(read),
                    },
                    None => read,
                };
                if windowed && !aggregated {
                    steps = Self::window_steps(written, where_.conjuncts > where_.pushed);
                }
                if aggregated {
                    steps = Self::aggregate_steps(written, where_.conjuncts > where_.pushed);
                }
                let kind = (windowed, aggregated, false);
                let read =
                    Self::rows_read_plan(executor, computed, kind, ctx, schema, &store, read)?;
                plan = Some(Plan { steps, read });
            }
        }
        let calls = match aggregated {
            true => Some(Self::held_calls(executor, computed)?),
            false => None,
        };
        let windows = HeldWindow::default();
        let window = (windowed && !aggregated)
            .then(|| {
                executor
                    .prepared_window_plan(computed, &scope.columns, ctx, &windows)
                    .ok()
                    .flatten()
            })
            .flatten();
        Ok(Self {
            validity: executor.select_validity(written, epoch),
            cte_scope: ctx.cte_scope(),
            columns: match scope.widens() {
                true => schema.column_names_arc(),
                false => scope.columns.clone(),
            },
            blocks,
            holes,
            where_,
            projection,
            ahead,
            output_columns: CompactArc::new(output_columns),
            visible,
            layout,
            order_keys,
            plan,
            constant_where: Self::constant_where(stmt, global_registry()),
            windowed,
            aggregated,
            distinct_grouped: grouping.is_some(),
            calls,
            feed: HeldFeed::new(),
            windows,
            computed: computed_stmt,
            quiet: None,
            window,
            source_values,
        })
    }

    /// Whether `stmt` computes window functions over the rows it reads, in
    /// its SELECT list, ORDER BY or DISTINCT ON keys
    fn computes_windows(stmt: &SelectStatement) -> bool {
        stmt.columns
            .iter()
            .chain(stmt.order_by.iter().map(|ob| &ob.expression))
            .chain(&stmt.distinct_on)
            .any(QueryClassification::expression_has_window_function)
    }

    /// Whether `stmt` aggregates its rows, as its classification says: one
    /// that groups is known without its lookup
    pub(crate) fn aggregates(stmt: &SelectStatement) -> bool {
        QueryClassification::groups(stmt) || get_classification(stmt).has_aggregation
    }

    /// Whether the runner aggregates `stmt`: it aggregates its rows and
    /// holds no subquery outside its WHERE, which the grouped family's
    /// blocks answer; its windows run over its groups, its WHERE's
    /// subqueries as its blocks
    pub(crate) fn runs_aggregate(stmt: &SelectStatement, shape: &QueryClassification) -> bool {
        !shape.grouped_has_subqueries && !shape.output_has_subqueries && Self::aggregates(stmt)
    }

    /// The steps of `stmt`, which aggregates its rows, over its read,
    /// outermost first: the finishing steps over its windows, over the
    /// groups its HAVING keeps, over the conjuncts the read did not take
    /// when `filter`
    fn aggregate_steps(stmt: &SelectStatement, filter: bool) -> SmallVec<[Step; 4]> {
        let mut inner = SmallVec::<[Step; 4]>::new();
        if stmt.distinct && stmt.distinct_on.is_empty() {
            inner.push(Step::Distinct);
        }
        if get_classification(stmt).has_window_functions {
            inner.push(Step::Window);
        }
        if stmt.having.is_some() {
            inner.push(Step::Having);
        }
        inner.push(Step::Aggregate);
        if filter {
            inner.push(Step::Filter);
        }
        Executor::finishing_steps(stmt, &inner)
    }

    /// The statement a windowed or aggregating `stmt` reads its rows by:
    /// every column of its table where its WHERE holds
    fn rows_of(stmt: &SelectStatement) -> SelectStatement {
        SelectStatement {
            distinct: false,
            distinct_on: Vec::new(),
            columns: vec![Expression::Star(StarExpression {
                token: Token::new(TokenType::Operator, "*", Position::default()),
            })],
            group_by: GroupByClause::default(),
            having: None,
            window_defs: Vec::new(),
            order_by: Vec::new(),
            limit: None,
            offset: None,
            set_operations: Vec::new(),
            ..stmt.clone()
        }
    }

    /// The steps of a windowed `stmt` over its read, outermost first: the
    /// finishing steps over the window step, over the conjuncts the read
    /// did not take when `filter`
    fn window_steps(stmt: &SelectStatement, filter: bool) -> SmallVec<[Step; 4]> {
        let mut steps = SmallVec::new();
        if stmt.limit.is_some() || stmt.offset.is_some() {
            steps.push(Step::Limit);
        }
        if !stmt.distinct_on.is_empty() {
            steps.push(Step::DistinctOn);
        }
        if !stmt.order_by.is_empty() {
            steps.push(match stmt.limit.is_some() && stmt.distinct_on.is_empty() {
                true => Step::TopN,
                false => Step::Sort,
            });
        }
        if stmt.distinct && stmt.distinct_on.is_empty() {
            steps.push(Step::Distinct);
        }
        steps.push(Step::Window);
        if filter {
            steps.push(Step::Filter);
        }
        steps
    }
}
