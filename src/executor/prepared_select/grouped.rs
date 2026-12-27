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

/// A grouped or windowed statement whose clauses hold subqueries, prepared
/// once as blocks of its rows: the statement the grouped and window paths
/// run, with those clauses rewritten and each value read once a run slot
#[derive(Debug)]
pub struct PreparedGrouped {
    validity: PlanValidity,
    /// The CTEs its context bound
    cte_scope: CteScope,
    /// The table's schema the clauses were prepared over, or the columns of
    /// the rows of another source
    schema: CompactArc<Schema>,
    source: GroupedSource,
    pub(super) blocks: PreparedBlocks,
    /// Each block's holes: an input block's read from the row it is asked
    /// of, any other's from the GROUP BY items of its group's row
    holes: HoleSet,
    /// The uncorrelated member blocks past its WHERE, read before any row;
    /// the WHERE's are read by the first row that reaches them
    ahead: Vec<u16>,
    /// The WHERE the table's rows pass before they group, or another
    /// source's rows when it holds subqueries
    where_: Option<PreparedWhere>,
    /// The table's read the window or aggregate rule chose
    read: Option<Read>,
    /// The aggregate calls, None when it does not aggregate
    pub(super) calls: Option<PreparedCalls>,
    /// The programs feeding its calls, compiled by the first run
    pub(super) feed: HeldFeed,
    /// The programs of its windows, which every plan of them holds
    pub(super) windows: HeldWindow,
    /// The WHERE holds no subquery and a term that is a statement constant
    constant_where: bool,
    /// The plan of the windows it computes without grouping, made once when
    /// no run changes it; None makes it on each run
    pub(super) window: Option<super::window::WindowPlan<'static>>,
    /// Its VALUES rows or table function arguments compiled over the blocks
    /// when a value holds a subquery; None evaluates them as written
    pub(super) source_values: Option<SourcePrograms>,
    /// The keys computed over the rows the run returns, when a key reads an
    /// alias of an item that computing again would not give
    late: Option<Box<LateKeys>>,
    /// For a statement whose stars were written out, the item each written
    /// item comes from
    star_items: Option<Box<[usize]>>,
    pub(crate) stmt: SelectStatement,
    pub(crate) classification: Arc<QueryClassification>,
}

/// Keys a grouped statement computes over each row its run returns, each
/// written into its column there, and their blocks' holes over that row
#[derive(Debug)]
pub(crate) struct LateKeys {
    keys: Vec<(usize, SharedProgram)>,
    holes: HoleSet,
}

impl LateKeys {
    /// Write each key into its column of every row of `rows`, the run's,
    /// its blocks asked through `run` and read over that row
    pub(crate) fn fill(
        &self,
        run: &PreparedRunner<'_>,
        rows: &mut RowVec,
        ctx: &ExecutionContext,
    ) -> Result<()> {
        let site = SiteRunner::new(run, &self.holes);
        let mut vm = ExprVM::new();
        for (_, row) in rows.iter_mut() {
            ctx.charge(DeadlineSite::LateKeys, 1)?;
            for (at, program) in &self.keys {
                let exec = run.exec_over(row, &run.base).with_subquery_executor(&site);
                let value = vm.execute(program, &exec)?;
                row.set(*at, value)?;
            }
        }
        Ok(())
    }
}

/// What a grouped statement's rows come from, which says what its blocks run
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GroupedSource {
    /// A table, whose scan answers a WHERE without subqueries
    Table,
    /// Another source's rows, whose WHERE the blocks run whole
    Rows,
    /// A join's rows, which its WHERE has already passed
    Joined,
}

/// One execution of a grouped statement of the family: its plan, and the
/// rows of a source that is not a base table with the name its scope bears
pub(crate) struct GroupedRun<'s> {
    pub(crate) held: Arc<PreparedGrouped>,
    pub(super) source: Option<(StatementSource<'s>, SmartString)>,
    pub(super) pruned: Option<bool>,
}

impl GroupedRun<'_> {
    /// The name the rows' scope bears, None over a base table
    pub(crate) fn scope_name(&self) -> Option<&str> {
        self.source.as_ref().map(|(_, name)| name.as_str())
    }
}

impl PreparedGrouped {
    /// Prepare `stmt` over the `scope` of its `source`'s rows, whose columns
    /// `schema` holds
    #[allow(clippy::too_many_arguments)]
    fn prepare(
        executor: &Executor,
        ctx: &ExecutionContext,
        stmt: &SelectStatement,
        scope: ScopeTable,
        schema: CompactArc<Schema>,
        source: GroupedSource,
        param_count: usize,
        epoch: u64,
    ) -> Result<Self> {
        let validity = executor.select_validity(stmt, epoch);
        // A DISTINCT ON key rides along as the hidden item it runs with
        let keyed = Executor::with_distinct_on_items(stmt, &get_classification(stmt));
        let stmt = keyed.as_ref().unwrap_or(stmt);
        // A window function in an ORDER BY key holding a subquery runs as a
        // hidden item, an unrepeatable alias the key reads after the windows
        let key_windows = with_key_windows(stmt, global_registry())?;
        let (stmt, window_keys) = match &key_windows {
            Some((stmt, keys)) => (stmt, keys.as_slice()),
            None => (stmt, &[][..]),
        };
        // A DISTINCT ON key rides as an item named by its identity, here or
        // where a caller keyed the statement, and reads as an ORDER BY key does
        let key_names: SmallVec<[String; 1]> = stmt
            .distinct_on
            .iter()
            .map(|key| ExprKey::of(key).hidden_column_name())
            .collect();
        let key_item = |column: &Expression| matches!(column, Expression::Aliased(a) if key_names.iter().any(|n| a.alias.value == *n));
        let scopes = [&scope];
        let chain = Chain { scopes: &scopes };
        let mut builder = Builder {
            executor,
            ctx,
            next_slot: param_count,
            subqueries: Vec::new(),
            max_param: 0,
            keeps_holes: true,
            where_slots: Vec::new(),
            projected_from: None,
            projected_reads: SmallVec::new(),
            ctes: Vec::new(),
            runs: true,
            trying: false,
        };
        let mut run_slots = Vec::new();
        fn rewrite(
            builder: &mut Builder<'_>,
            chain: &Chain<'_>,
            run_slots: &mut Vec<(usize, Expression)>,
            expr: &Expression,
        ) -> Result<Expression> {
            let rewritten = builder.rewrite_blocks(chain, expr)?;
            builder.slotted(&rewritten, run_slots)
        }
        // What each input row reads comes first: its blocks' holes read the row
        let mut work = Rewritten::default();
        let where_parts = match stmt.where_clause.as_deref() {
            Some(where_clause) if source != GroupedSource::Joined => {
                let where_clause = with_aliases(where_clause, &stmt.columns, &scope.columns);
                Some(builder.statement_where(
                    &chain,
                    &schema,
                    &where_clause,
                    &mut work,
                    &mut run_slots,
                )?)
            }
            None if source != GroupedSource::Joined => Some(WhereParts::every_row()),
            _ => None,
        };
        // The WHERE's blocks come first; a row that reaches one reads it
        let where_blocks = builder.subqueries.len();
        let opened_having = match stmt.having.as_deref() {
            Some(having) if mentions_subquery(having) => {
                Some(grouped_having(executor, stmt, having)?)
            }
            _ => None,
        };
        // Whether each block is asked of an input row, the WHERE's so far
        let mut input = vec![true; builder.subqueries.len()];
        fn input_rewrite(
            builder: &mut Builder<'_>,
            chain: &Chain<'_>,
            run_slots: &mut Vec<(usize, Expression)>,
            input: &mut Vec<bool>,
            expr: &Expression,
        ) -> Result<Expression> {
            input.resize(builder.subqueries.len(), false);
            let rewritten = rewrite(builder, chain, run_slots, expr)?;
            input.resize(builder.subqueries.len(), true);
            Ok(rewritten)
        }
        // The keys are refused as every grouping path refuses them; a SELECT
        // item holding a subquery that one names by alias or position groups
        let group_items = executor.parse_group_by(stmt, &[])?;
        let mut keys = vec![false; stmt.columns.len()];
        for key in grouping_items(stmt) {
            if let Some(at) = grouped_item(stmt, key) {
                let item = unaliased(&stmt.columns[at]);
                keys[at] |= mentions_subquery(item) && !expression_contains_aggregate(item);
            }
        }
        // A grouped SELECT item or GROUP BY expression holding a subquery is
        // rewritten where it is written; a SELECT item or HAVING written as
        // one reads the first of that identity
        let mut items = KeyMap::default();
        let mut grouped = vec![None; stmt.columns.len()];
        for ((column, &key), slot) in stmt.columns.iter().zip(&keys).zip(&mut grouped) {
            if key {
                let item = unaliased(column);
                let rewritten =
                    input_rewrite(&mut builder, &chain, &mut run_slots, &mut input, item)?;
                items
                    .entry(ExprKey::of(item))
                    .or_insert_with(|| rewritten.clone());
                *slot = Some(rewritten);
            }
        }
        let mut group_item = |item: &Expression| -> Result<Expression> {
            if !mentions_subquery(item) {
                return Ok(item.clone());
            }
            let rewritten = input_rewrite(&mut builder, &chain, &mut run_slots, &mut input, item)?;
            Ok(items
                .entry(ExprKey::of(item))
                .or_insert_with(|| rewritten.clone())
                .clone())
        };
        let group_by = match &stmt.group_by.modifier {
            GroupByModifier::GroupingSets(sets) => GroupByClause::grouping_sets(
                sets.iter()
                    .map(|set| set.iter().map(&mut group_item).collect())
                    .collect::<Result<_>>()?,
            ),
            modifier => GroupByClause {
                columns: stmt
                    .group_by
                    .columns
                    .iter()
                    .map(&mut group_item)
                    .collect::<Result<_>>()?,
                modifier: modifier.clone(),
            },
        };
        // An item the GROUP BY names is read for each input row, as rewritten
        // above, and so is every item of rows that do not group; any other
        // for each group
        let groups = grouped_block(stmt);
        // `window`: the run slots the window reads first are a named
        // window's, which raise their error once it runs over a row; an
        // aggregate's input slots are read as the rows group
        let mut window_slots = Vec::new();
        // An ORDER BY key reads the SELECT aliases after the row's columns,
        // each as its item computed again over the group's row
        let width = scope.columns.len();
        // How many columns of the projected row an item fills: a `t.*` the
        // columns of t, a `*` the row's
        let filled = |item: &Expression| match item {
            Expression::QualifiedStar(q) => scope
                .tables
                .iter()
                .find(|(name, _)| {
                    (name.as_ref())
                        .is_some_and(|n| crate::common::names::eq_folded(&q.qualifier, n))
                })
                .map_or(0, |(_, start)| scope.shown(scope.table(*start).1).count()),
            Expression::Star(_) => star_width(&scope, width),
            _ => 1,
        };
        let aliases = projected_aliases(stmt, &scope.lower, filled);
        // The SELECT item at a position of the projected row
        let item_at = |position: usize| {
            let mut at = 0;
            for column in &stmt.columns {
                let wide = matches!(column, Expression::Star(_) | Expression::QualifiedStar(_));
                let next = at + filled(column);
                if position < next {
                    return (!wide).then(|| unaliased(column));
                }
                at = next;
            }
            None
        };
        // An alias of an item holding a subquery, a volatile one or a window
        // needs the value the row returns, which computing it again over the
        // group's row would not give: a key reading one reads that row
        let registry = global_registry();
        // Over rows that do not group, the row a key is asked of is the one
        // the run returns, so every alias reads its value there
        let unrepeatable = |position: usize| {
            !groups
                || item_at(position).is_some_and(|item| {
                    mentions_subquery(item)
                        || volatile(item, registry)
                        || QueryClassification::expression_has_window_function(item)
                })
        };
        let keyed = stmt
            .order_by
            .iter()
            .map(|ob| &ob.expression)
            .chain(stmt.columns.iter().filter(|c| key_item(c)).map(unaliased))
            .any(mentions_subquery);
        let key_scope = keyed.then(|| scope.with_items(&aliases));
        let key_scopes = [key_scope.as_ref().unwrap_or(&scope)];
        let key_chain = Chain {
            scopes: &key_scopes,
        };
        // A block asked of an input row reads no alias: the row holds no item
        let mut output = |over_group: &Chain<'_>,
                          expr: &Expression,
                          key: Option<&Expression>,
                          window: bool|
         -> Result<Expression> {
            if let Some(rewritten) = key {
                return Ok(rewritten.clone());
            }
            let (first, rewritten) = if !groups {
                let first = run_slots.len();
                let rewritten =
                    input_rewrite(&mut builder, over_group, &mut run_slots, &mut input, expr)?;
                (first, rewritten)
            } else {
                let read = read_inputs(expr, &items, &mut |call| {
                    input_rewrite(&mut builder, &chain, &mut run_slots, &mut input, call)
                })?;
                let first = run_slots.len();
                (
                    first,
                    rewrite(&mut builder, over_group, &mut run_slots, &read)?,
                )
            };
            if window {
                window_slots.extend(run_slots[first..].iter().map(|(slot, _)| *slot));
            }
            Ok(rewritten)
        };
        // The place in the run's row of the next column after `columns`
        let placed = |columns: &[Expression]| -> usize { columns.iter().map(filled).sum() };
        // Each key holding a subquery, by its column and its place in the run's
        // row, which a key reading an unrepeatable alias is computed at later
        let mut keyed_columns: SmallVec<[(usize, usize); 2]> = SmallVec::new();
        // An item holding a subquery keeps the name it is written under
        let mut columns = Vec::with_capacity(stmt.columns.len());
        for (column, key) in stmt.columns.iter().zip(&grouped) {
            let key = key.as_ref();
            columns.push(match column {
                column if !mentions_subquery(unaliased(column)) => column.clone(),
                Expression::Aliased(aliased) if key_item(column) => {
                    let read = alias_blocks(
                        &aliased.expression,
                        &key_chain,
                        width,
                        &stmt.columns,
                        &scope.lower,
                    )?;
                    keyed_columns.push((columns.len(), placed(&columns)));
                    Expression::Aliased(AliasedExpression {
                        token: aliased.token.clone(),
                        expression: Box::new(output(&key_chain, &read, key, false)?),
                        alias: aliased.alias.clone(),
                    })
                }
                Expression::Aliased(aliased) => Expression::Aliased(AliasedExpression {
                    token: aliased.token.clone(),
                    expression: Box::new(output(&chain, &aliased.expression, key, false)?),
                    alias: aliased.alias.clone(),
                }),
                column => {
                    let name = item_name(column);
                    Expression::Aliased(AliasedExpression {
                        token: Token::new(TokenType::Identifier, &name, Position::default()),
                        expression: Box::new(output(&chain, column, key, false)?),
                        alias: Identifier::new(
                            Token::new(TokenType::Identifier, &name, Position::default()),
                            &name,
                        ),
                    })
                }
            });
        }
        let having = match (&opened_having, stmt.having.as_deref()) {
            (Some(opened), _) => Some(Box::new(output(&chain, opened, None, false)?)),
            (None, other) => other.map(|having| Box::new(having.clone())),
        };
        // An ORDER BY key holding a subquery is computed for each group into a
        // column named by its identity, which the sort reads as the key
        let mut order_by = stmt.order_by.clone();
        for (at, ob) in order_by
            .iter_mut()
            .enumerate()
            .filter(|_| stmt.set_operations.is_empty())
        {
            if !mentions_subquery(&ob.expression) {
                continue;
            }
            // Its window functions read by the items carrying them
            let computed = window_keys
                .get(at)
                .and_then(Option::as_ref)
                .unwrap_or(&ob.expression);
            let name = ExprKey::of(&ob.expression).hidden_column_name();
            let token = Token::new(TokenType::Identifier, &name, Position::default());
            let column = Identifier::new(token.clone(), &name);
            if !columns
                .iter()
                .any(|c| matches!(c, Expression::Aliased(a) if a.alias.value == column.value))
            {
                let key = alias_blocks(computed, &key_chain, width, &stmt.columns, &scope.lower)?;
                keyed_columns.push((columns.len(), placed(&columns)));
                columns.push(Expression::Aliased(AliasedExpression {
                    token,
                    expression: Box::new(output(&key_chain, &key, None, false)?),
                    alias: column.clone(),
                }));
            }
            ob.expression = Expression::Identifier(column);
        }
        // A named window's keys and frame offsets an OVER reads are rewritten
        // as an OVER's own; the parts none reads are left out
        let mut window_defs = Executor::used_window_defs(stmt);
        for def in &mut window_defs {
            let keys = def
                .partition_by
                .iter_mut()
                .chain(def.order_by.iter_mut().map(|ob| &mut ob.expression))
                .chain(def.frame.iter_mut().flat_map(WindowFrame::offsets_mut));
            for expr in keys.filter(|expr| mentions_subquery(expr)) {
                *expr = output(&chain, expr, None, true)?;
            }
        }
        let blocks_read = builder.subqueries.len();
        let source_rows = builder.prepare_source_values(stmt, Builder::rewrite_blocks)?;
        let values = CompileContext::bound(global_registry()).with_prepared_subqueries();
        let source_values = source_rows
            .map(|rows| source_programs(&rows, |expr| compile_with(&values, expr)))
            .transpose()?;
        let run_slots = run_slots
            .iter()
            .map(|(slot, value)| compile_with(&values, value).map(|p| (*slot, p)))
            .collect::<Result<Vec<_>>>()?;
        let mut read_as = KeyMap::default();
        if let Some(parts) = &where_parts {
            parts.read_as(&schema, &mut read_as);
        }
        let own = CompileContext::bound(global_registry())
            .with_prepared_subqueries()
            .with_read_as(&read_as);
        let where_program = where_parts
            .as_ref()
            .map(|parts| parts.programs(|expr| compile_with(&own, expr)))
            .transpose()?;
        let (mut blocks, mut row_holes) = builder.finish(param_count, run_slots)?;
        blocks.window_slots = window_slots;
        // The statement the grouped run reads names its columns again
        let where_clause = where_parts
            .as_ref()
            .filter(|_| stmt.where_clause.is_some())
            .map(|parts| spelled_columns(&parts.clause, &scope))
            .transpose()?;
        let where_ = where_parts
            .zip(where_program)
            .map(|(parts, program)| parts.prepare(program, &blocks, &schema, scope.widens()));
        let mut run_stmt = SelectStatement {
            columns,
            having,
            group_by,
            where_clause: where_clause
                .map(Box::new)
                .or_else(|| stmt.where_clause.clone()),
            order_by,
            window_defs,
            ..stmt.clone()
        };
        // A set operation's DISTINCT ON key holding a subquery reads the whole
        // one's rows, after it: the run carries no column for it
        if !run_stmt.set_operations.is_empty() {
            run_stmt.distinct_on.retain(|key| !mentions_subquery(key));
        }
        // A key one of whose blocks, nested ones too, reads an alias of an
        // unrepeatable item is computed over the row the run returns, at its
        // place there, which the run's own projection holds as NULL
        // The place in the run's row of the alias a name reads, if it reads one
        let alias_at = |name: &Expression| match key_chain.resolve(name) {
            Ok(Some((0, column))) if column >= width => Some(column - width),
            _ => None,
        };
        let reads_alias = |written: &Expression, which: &dyn Fn(usize) -> bool| {
            let mut found = false;
            visit_column_refs_outside(written, &|_| false, &mut |name| {
                found |= alias_at(name).is_some_and(which);
            });
            found
        };
        let reads_unrepeatable = |id: usize| {
            blocks.subqueries[id]
                .hole_written
                .iter()
                .any(|(_, written)| reads_alias(written, &unrepeatable))
        };
        let mut late_blocks = Vec::new();
        let mut late: Vec<(usize, Expression)> = Vec::new();
        let any_late =
            !keyed_columns.is_empty() && (0..blocks.subqueries.len()).any(&reads_unrepeatable);
        for &(index, at) in keyed_columns.iter().filter(|_| any_late) {
            let Some(Expression::Aliased(column)) = run_stmt.columns.get_mut(index) else {
                continue;
            };
            let (mut found, mut values) = (SmallVec::new(), Vec::new());
            outside_blocks(&column.expression, &mut found, &mut values);
            let mut asked = vec![false; blocks.subqueries.len()];
            for id in found {
                asked[usize::from(id)] = true;
            }
            for id in 0..asked.len() {
                let parent = blocks.subqueries[id].parent;
                asked[id] |= parent.is_some_and(|parent| asked[usize::from(parent)]);
            }
            if !(0..asked.len()).any(|id| asked[id] && reads_unrepeatable(id)) {
                continue;
            }
            late_blocks.resize(asked.len(), false);
            for (late, asked) in late_blocks.iter_mut().zip(asked) {
                *late |= asked;
            }
            let held = Expression::NullLiteral(NullLiteral {
                token: column.token.clone(),
            });
            late.push((at, std::mem::replace(&mut *column.expression, held)));
        }
        // Each value of the group a late key or its blocks read that is no
        // SELECT item, which the run's row then holds in a column of its own;
        // added before any hole counts its aggregates
        let mut group_reads: KeyMap<ExprKey, u16> = KeyMap::default();
        if !late.is_empty() {
            let mut read = |expr: &Expression| -> Result<()> {
                let key = ExprKey::of(expr);
                if group_reads.contains_key(&key) {
                    return Ok(());
                }
                let at = u16::try_from(placed(&run_stmt.columns))
                    .map_err(|_| Error::internal("too many columns in a grouped row"))?;
                let name = key.hidden_column_name();
                let token = Token::new(TokenType::Identifier, &name, Position::default());
                run_stmt
                    .columns
                    .push(Expression::Aliased(AliasedExpression {
                        token: token.clone(),
                        expression: Box::new(expr.clone()),
                        alias: Identifier::new(token, &name),
                    }));
                group_reads.insert(key, at);
                Ok(())
            };
            for (sq, _) in blocks
                .subqueries
                .iter()
                .zip(&late_blocks)
                .filter(|(_, late)| **late)
            {
                for (_, written) in &sq.hole_written {
                    if alias_at(written).is_some() {
                        continue;
                    }
                    // A value reading an alias is computed over the row: each
                    // other name it reads has a column of its own
                    if !reads_alias(written, &|_| true) {
                        read(written)?;
                        continue;
                    }
                    let mut names = Vec::new();
                    visit_column_refs_outside(written, &|_| false, &mut |name| {
                        if alias_at(name).is_none() {
                            names.push(name.clone());
                        }
                    });
                    names.iter().try_for_each(&mut read)?;
                }
            }
            for (_, key) in &late {
                let (mut asked, mut values) = (SmallVec::new(), Vec::new());
                outside_blocks(key, &mut asked, &mut values);
                for expr in &values {
                    read(expr)?;
                }
            }
        }
        // The grouped run's row holds the aggregates after the group items,
        // in the order it parses them from the statement it runs; found once
        // a hole reads an alias
        let mut slots = None;
        // A group's row holds its GROUP BY items first, each holding the
        // column its key binds to when it is one. A hole reads an item holding
        // the column it binds to: between several, the one the grouped output
        // reads for what the block wrote, by that output's own keys and item
        // names, which it binds by text until it reads bound columns
        let held = held_columns(stmt, &chain);
        let names = read_names(&schema, scope.widens());
        let item_names = executor.resolve_group_by_column_names_new(
            &group_items,
            &names,
            &build_column_index_map(&names),
        );
        let item_keys = aggregate_slot_keys(&group_items, &[], &stmt.columns);
        let item_ctx = CompileContext::new(&item_names, global_registry());
        let item_of = |column: usize, reference: &Expression| -> Option<usize> {
            group_item_read(reference, column, &held, &item_keys, &item_ctx)
        };
        let slots_ctx = CompileContext::bound(global_registry());
        let mut holes = Vec::with_capacity(blocks.subqueries.len());
        let mut late_holes = Vec::new();
        for (id, sq) in blocks.subqueries.iter().enumerate() {
            // Over rows that do not group a late key's blocks are asked of a row too
            let late_input = !groups && late_blocks.get(id) == Some(&true);
            if input.get(id) == Some(&true) && !late_input {
                holes.push(std::mem::take(&mut row_holes.holes[id]));
                continue;
            }
            // A late key's block reads the run's row: an item, or a value of the
            // group held in a column of its own
            if late_blocks.get(id) == Some(&true) {
                let read = |written: &Expression| {
                    alias_at(written).or_else(|| {
                        group_reads
                            .get(&ExprKey::of(written))
                            .map(|&at| usize::from(at))
                    })
                };
                let late_read = sq
                    .hole_written
                    .iter()
                    .map(|(slot, written)| match read(written) {
                        Some(at) => Ok((*slot, Hole::Column(at))),
                        None => {
                            let over_row = over_late_row(written, &read)?;
                            Ok((*slot, Hole::Program(compile_with(&slots_ctx, &over_row)?)))
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                holes.push(Vec::new());
                late_holes.resize_with(id, Vec::new);
                late_holes.push(late_read);
                continue;
            }
            let mut grouped = Vec::with_capacity(sq.hole_written.len());
            for (slot, written) in &sq.hole_written {
                // Each alias's item over the group's row, its group items and
                // aggregates read from their slots
                let mut item = |position: usize| -> Result<Expression> {
                    if unrepeatable(position) {
                        return Err(Error::internal("an alias of an unrepeatable item"));
                    }
                    let item = item_at(position)
                        .ok_or_else(|| Error::internal("an alias without its item"))?;
                    if slots.is_none() {
                        let (aggregations, _) = executor.parse_aggregations(&run_stmt, None)?;
                        slots = Some(aggregate_slot_keys(
                            &group_items,
                            &aggregations,
                            &run_stmt.columns,
                        ));
                    }
                    over_items(item, &chain, &item_of, slots.as_ref())
                };
                let opened = open_items(written, &key_chain, width, &mut item)?;
                let read = match (opened, chain.resolve(written)) {
                    (Some(opened), _) => Hole::Program(compile_with(
                        &slots_ctx,
                        &over_items(&opened, &chain, &item_of, None)?,
                    )?),
                    (None, Ok(Some((_, column)))) => match item_of(column, written) {
                        Some(item) => Hole::Column(item),
                        None => return Err(ungrouped_column(&reference_name(written))),
                    },
                    _ => Hole::Program(compile_with(
                        &slots_ctx,
                        &over_items(written, &chain, &item_of, None)?,
                    )?),
                };
                grouped.push((*slot, read));
            }
            holes.push(grouped);
        }
        // A late key reads the run's row, each value of the group it reads in
        // its column
        let late = match late.is_empty() {
            true => None,
            false => {
                let over_row = CompileContext::new(&[], global_registry())
                    .with_prepared_subqueries()
                    .with_expression_aliases(group_reads);
                let keys = late
                    .iter()
                    .map(|(at, key)| compile_with(&over_row, key).map(|program| (*at, program)))
                    .collect::<Result<Vec<_>>>()?;
                late_holes.resize_with(blocks.subqueries.len(), Vec::new);
                let holes = HoleSet { holes: late_holes };
                Some(Box::new(LateKeys { keys, holes }))
            }
        };
        let ahead = (where_blocks..blocks_read)
            .filter(|&id| {
                let sq = &blocks.subqueries[id];
                sq.parent.is_none() && sq.member_set_test().is_some()
            })
            .map(|id| u16::try_from(id).map_err(|_| Error::internal("too many subqueries")))
            .collect::<Result<Vec<_>>>()?;
        let stmt = first_branch(run_stmt);
        let classification = super::query_classification::get_classification(&stmt);
        let (windowed, aggregated) = (
            classification.has_window_functions,
            classification.has_aggregation,
        );
        let read = match source {
            GroupedSource::Table => match executor.engine.get_version_store(&schema.table_name) {
                Ok(store) => Some(PreparedSelect::rows_read_plan(
                    executor,
                    &stmt,
                    (windowed, aggregated, true),
                    ctx,
                    &schema,
                    &store,
                    Read::Scan(None),
                )?),
                Err(_) => None,
            },
            GroupedSource::Rows | GroupedSource::Joined => None,
        };
        let calls = match aggregated {
            true => Some(PreparedSelect::held_calls(executor, &stmt)?),
            false => None,
        };
        let constant_where = PreparedSelect::constant_where(&stmt, global_registry());
        let windows = HeldWindow::default();
        let window = (windowed && !aggregated)
            .then(|| {
                executor
                    .prepared_window_plan(
                        &stmt,
                        &read_names(&schema, scope.widens()),
                        ctx,
                        &windows,
                    )
                    .ok()
                    .flatten()
            })
            .flatten();
        Ok(Self {
            validity,
            cte_scope: ctx.cte_scope(),
            schema,
            source,
            blocks,
            holes: HoleSet { holes },
            ahead,
            where_,
            read,
            calls,
            feed: HeldFeed::of(scope.row_aliases, true),
            windows,
            constant_where,
            window,
            source_values,
            late,
            star_items: None,
            classification,
            stmt,
        })
    }

    /// The keys computed over the rows the run returns, when there are any
    pub(crate) fn late_keys(&self) -> Option<&LateKeys> {
        self.late.as_deref()
    }

    /// The item each item of the statement it runs comes from, when its
    /// stars were written out
    pub(crate) fn star_items(&self) -> Option<&[usize]> {
        self.star_items.as_deref()
    }

    /// Whether the statement reads run slots, which its parameters then
    /// carry beside the blocks'
    pub(crate) fn reads_run_slots(&self) -> bool {
        !self.blocks.run_slots.is_empty()
    }

    /// The names its table's rows are read under, the row id slot included
    pub(crate) fn read_names(&self, schema: &Schema) -> CompactArc<Vec<String>> {
        read_names(schema, self.where_.as_ref().is_some_and(|w| w.widen))
    }

    /// Whether the statement computes windows over its rows without
    /// grouping them; else it groups them, and computes its windows over
    /// the groups
    pub(super) fn windows_alone(&self) -> bool {
        self.classification.has_window_functions && !self.classification.has_aggregation
    }

    /// What a run reads its source's rows by, its output asking the blocks;
    /// None over a join's rows, which its WHERE has passed
    pub(super) fn rows_read(&self) -> Option<RowsRead<'_>> {
        Some(RowsRead {
            where_: self
                .where_
                .as_ref()
                .filter(|_| self.source != GroupedSource::Joined)?,
            read: self.read.as_ref(),
            calls: self.calls.as_ref(),
            feed: Some(&self.feed),
            windows: Some(&self.windows),
            windowed: self.classification.has_window_functions,
            constant_where: self.constant_where,
            pruned: None,
            source_values: self.source_values.as_deref(),
            blocks: true,
            distinct_grouped: false,
        })
    }

    /// SchemaChanged when `schema`, which the table's rows were read with,
    /// does not hold the columns the clauses were prepared over
    pub(crate) fn table_fits(&self, schema: &CompactArc<Schema>) -> Result<()> {
        if CompactArc::ptr_eq(&self.schema, schema) || self.schema.columns == schema.columns {
            return Ok(());
        }
        Err(Error::SchemaChanged {
            table: schema.table_name.clone(),
        })
    }
}

impl Executor {
    /// The plan's prepared grouped statement, with the rows of its source
    /// read now when that is not a base table; prepared now when the plan
    /// holds none for this schema, parameter count and source columns. None
    /// when the statement's blocks read a column outside its groups
    pub(crate) fn prepared_grouped<'s>(
        &self,
        plan: Option<&NestedPlan>,
        stmt: &'s SelectStatement,
        ctx: &'s ExecutionContext,
    ) -> Result<Option<GroupedRun<'s>>> {
        let epoch = self.engine.schema_epoch();
        let compiled = plan.map(NestedPlan::slot);
        let held = compiled
            .map(|slot| slot.read())
            .and_then(|guard| match &*guard {
                CompiledExecution::PreparedGrouped(p)
                    if p.validity.holds(&*self.engine, epoch)
                        && p.cte_scope.holds(ctx)
                        && p.blocks.param_count == ctx.params().len() =>
                {
                    Some(Arc::clone(p))
                }
                _ => None,
            });
        // A table held a plan that still holds, so no view took its name since
        let base_table = match stmt.table_expr.as_deref() {
            Some(Expression::TableSource(ts))
                if ts.as_of.is_none() && !ctx.has_cte_by_lower(&ts.name.value_lower) =>
            {
                Some(ts)
            }
            _ => None,
        };
        if let Some(held) = held
            .as_ref()
            .filter(|p| p.source == GroupedSource::Table && base_table.is_some())
        {
            return Ok(Some(GroupedRun {
                held: Arc::clone(held),
                source: None,
                pruned: None,
            }));
        }
        let inner_ctx = ctx.with_incremented_query_depth();
        // A grouped statement reads every row as it runs
        let read = (None, true);
        let OpenedSource {
            source,
            scope_name,
            pruned,
        } = self.read_source(stmt, plan, ctx, &inner_ctx, read)?;
        let scope_name = scope_name.cloned().unwrap_or_default();
        let columns = source.as_ref().and_then(StatementSource::columns);
        if let Some(held) = held.filter(|p| {
            p.source == GroupedSource::Rows
                && columns.is_some_and(|columns| *p.schema.column_names_arc() == columns)
        }) {
            return Ok(Some(GroupedRun {
                held,
                source: source.map(|source| (source, scope_name)),
                pruned,
            }));
        }
        let (schema, kind) = match (columns, base_table) {
            (Some(columns), _) => (
                CompactArc::new(untyped_schema(&scope_name, columns)),
                GroupedSource::Rows,
            ),
            (None, Some(ts)) => (
                self.prepared_table(&ts.name.value_lower, ctx, None)?
                    .schema_arc(),
                GroupedSource::Table,
            ),
            (None, None) => return Err(Error::internal("a grouped statement without one table")),
        };
        let scope = match kind {
            GroupedSource::Table => {
                ScopeTable::of_table(scope_name.clone(), &schema, names_rowid(stmt))?
            }
            _ => ScopeTable::of(scope_name.clone(), &schema),
        };
        let prepared = Arc::new(PreparedGrouped::prepare(
            self,
            ctx,
            stmt,
            scope,
            schema,
            kind,
            ctx.params().len(),
            epoch,
        )?);
        if let Some(mut guard) = compiled.map(|slot| slot.write())
            && matches!(
                &*guard,
                CompiledExecution::Unknown
                    | CompiledExecution::NotOptimizable(_)
                    | CompiledExecution::PreparedGrouped(_)
            )
        {
            *guard = CompiledExecution::PreparedGrouped(Arc::clone(&prepared));
        }
        Ok(Some(GroupedRun {
            held: prepared,
            source: source.map(|source| (source, scope_name)),
            pruned,
        }))
    }

    /// A grouped join statement prepared over the joined `columns` its join
    /// path laid out: over the scope its `blocks` hold, else from its
    /// `leaves` and `sides`, as `of_join_columns` takes them; None when they
    /// do not line up
    pub(crate) fn prepare_grouped_join(
        &self,
        stmt: &SelectStatement,
        (columns, aliases): (&[String], &RowAliases),
        (leaves, sides): (&[JoinLeaf], (usize, usize)),
        blocks: Option<&JoinBlocks>,
        ctx: &ExecutionContext,
    ) -> Result<Option<PreparedGrouped>> {
        let classification = get_classification(stmt);
        let scope = match blocks {
            Some(blocks) => Some(blocks.scope_with(blocks.merged_aliases(stmt, &classification))),
            None => ScopeTable::of_join_columns(columns, leaves, sides).map(|mut scope| {
                scope.row_aliases = aliases.clone();
                scope
            }),
        };
        let Some(scope) = scope else {
            return Ok(None);
        };
        // The windows lay out the rows by the stars written out, as a
        // statement that does not group shows them
        let stars = match blocks {
            Some(blocks) if !classification.has_aggregation && !classification.has_group_by => {
                blocks.written_stars(stmt, columns)?
            }
            _ => None,
        };
        let prepared = PreparedGrouped::prepare(
            self,
            ctx,
            stars.as_ref().map_or(stmt, |(written, _)| written),
            scope,
            CompactArc::new(untyped_schema("", columns)),
            GroupedSource::Joined,
            ctx.params().len(),
            self.engine.schema_epoch(),
        )?;
        Ok(Some(PreparedGrouped {
            star_items: stars.map(|(_, items)| items),
            ..prepared
        }))
    }

    /// Whether the plan holds a grouped statement prepared for the current
    /// schema, which puts the statement in the family without walking it
    pub(crate) fn holds_prepared_grouped(
        &self,
        compiled: Option<&RwLock<CompiledExecution>>,
        ctx: &ExecutionContext,
    ) -> bool {
        compiled
            .map(|slot| slot.read())
            .is_some_and(|guard| match &*guard {
                CompiledExecution::PreparedGrouped(p) => {
                    p.validity.holds(&*self.engine, self.engine.schema_epoch())
                        && p.cte_scope.holds(ctx)
                        && p.blocks.param_count == ctx.params().len()
                }
                CompiledExecution::PreparedJoin(p) => {
                    p.validity.holds(&*self.engine, self.engine.schema_epoch())
                        && p.cte_scope.holds(ctx)
                        && p.holds_grouped()
                }
                _ => false,
            })
    }

    /// One execution's run of a grouped statement's blocks, each value read
    /// once and each set the output tests read before any row; None when a
    /// table they read no longer has the columns they were prepared for
    pub(crate) fn grouped_runner<'a>(
        &'a self,
        held: &'a PreparedGrouped,
        ctx: &'a ExecutionContext,
    ) -> Result<Option<PreparedRunner<'a>>> {
        let inner_ctx = ctx.with_incremented_query_depth();
        let Some(tables) = PreparedRunner::open_tables(self, &held.blocks, &inner_ctx, None)?
        else {
            return Ok(None);
        };
        let mut runner = PreparedRunner::new(
            self,
            &held.blocks,
            &held.holes,
            ctx,
            std::borrow::Cow::Owned(inner_ctx),
            tables,
            None,
            None,
        );
        runner.fill_run_slots()?;
        runner.read_ahead(&held.ahead, &held.holes)?;
        Ok(Some(runner))
    }
}
