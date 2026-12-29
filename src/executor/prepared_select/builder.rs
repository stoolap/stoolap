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

/// A SELECT list's items, each `*` spelled out as its columns
pub(super) struct SelectItems<'a> {
    pub(super) exprs: Vec<Expression>,
    /// The column each item of a `*` is, by position: names may repeat
    pub(super) stars: Vec<Option<usize>>,
    /// Each item as the blocks rewrote it, when it holds subqueries
    pub(super) rewritten: Vec<Option<&'a Expression>>,
}

/// What preparing one statement builds up
pub(super) struct Builder<'e> {
    pub(super) executor: &'e Executor,
    /// The statement's context, which a block's CTE and view are read in
    pub(super) ctx: &'e ExecutionContext,
    /// The next free parameter slot
    pub(super) next_slot: usize,
    /// Indexed by subquery id; None while that subquery is being prepared
    pub(super) subqueries: Vec<Option<PreparedSubquery>>,
    /// The highest parameter the statement reads, one-based
    pub(super) max_param: usize,
    /// The statement's own blocks keep their holes as written, for a row
    /// laid out apart from its table's
    pub(super) keeps_holes: bool,
    /// The run slots of values a WHERE tests a column against, or of a
    /// source's values, whose error a run raises only where a row reads it
    pub(super) where_slots: Vec<usize>,
    /// The width of the statement's row, past which a column its keys read
    /// is the projected row's, which a key reads as its second row
    pub(super) projected_from: Option<usize>,
    /// The projected row's columns the key being rewritten reads
    pub(super) projected_reads: SmallVec<[usize; 2]>,
    /// The CTEs of the statement block being bound and of those around it,
    /// with their columns, which a block's FROM reads ahead of the context
    pub(super) ctes: Vec<(SmartString, Vec<String>)>,
    /// Whether a view whose query only its run can name may run here; an
    /// EXPLAIN runs nothing
    pub(super) runs: bool,
    /// Whether the blocks prepared now are only tried, and dropped again
    pub(super) trying: bool,
}

/// A value a block reads from a scope beyond its parent: its slot, the
/// expression a scope further out computes into it, that scope's depth,
/// and the expression as the block wrote it
type Delegated = (usize, Expression, usize, Expression);

/// What rewriting one block's expressions collects
#[derive(Default)]
pub(super) struct Rewritten {
    holes: Vec<(usize, Expression)>,
    /// Each hole as the block wrote it, which a grouped statement binds to
    /// its group items as its output binds a name
    written: Vec<(usize, Expression)>,
    delegated: Vec<Delegated>,
    /// Whether a hole reads the parent's row
    reads_parent: bool,
    /// Whether anything read is a column of the block's own row
    pub(super) reads_row: bool,
    /// Whether what a run computes draws a new value each time
    draws: bool,
    /// The slot of each enclosing column read, by scope depth and column,
    /// and by its spelling when the holes are kept as written
    outer: KeyMap<(usize, usize, Option<ExprKey>), usize>,
    /// Each block prepared directly in the block's expressions: its id, and
    /// the first id past those of the blocks in it
    blocks: SmallVec<[(u16, u16); 1]>,
}

impl Builder<'_> {
    /// The blocks prepared for a statement taking `param_count` positional
    /// parameters, with its run slots compiled, and the holes of its own
    /// blocks over the statement's row
    pub(super) fn finish(
        self,
        param_count: usize,
        run_slots: Vec<(usize, SharedProgram)>,
    ) -> Result<(PreparedBlocks, HoleSet)> {
        // Slots are numbered after the values given, so a value not given would read one
        if self.max_param > param_count {
            return Err(Error::internal(format!(
                "Query requires {} parameters but only {} provided",
                self.max_param, param_count
            )));
        }
        let mut subqueries = self
            .subqueries
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| Error::internal("a prepared subquery left unfinished"))?;
        // A block's tables include those of every block nested in it
        for nested in 0..subqueries.len() {
            let mut ancestor = subqueries[nested].parent;
            let reads_source = subqueries[nested].source.is_some()
                || matches!(subqueries[nested].answer, Answer::Statement(..));
            while let Some(at) = ancestor {
                let table = subqueries[nested].table.clone();
                if table.is_none() && !reads_source {
                    break;
                }
                let (Answer::Value(_, kept)
                | Answer::Exists(kept)
                | Answer::Members(kept, _)
                | Answer::Statement(kept, _)) = &mut subqueries[at as usize].answer;
                kept.reads_source |= reads_source;
                if let Some(table) = table.filter(|table| !kept.tables.contains(table)) {
                    kept.tables.push(table);
                }
                ancestor = subqueries[at as usize].parent;
            }
        }
        // A block's answer depends on the parameters it and the blocks in it
        // read; any other slot it reads leaves it every parameter
        let mut params: Vec<Option<SmallVec<[usize; 2]>>> = subqueries
            .iter()
            .map(|sq| {
                sq.reads
                    .iter()
                    .all(|slot| *slot < param_count)
                    .then(|| sq.reads.clone())
            })
            .collect();
        for nested in 0..subqueries.len() {
            let mut ancestor = subqueries[nested].parent;
            while let Some(at) = ancestor {
                let at = at as usize;
                params[at] = match (params[at].take(), &params[nested]) {
                    (Some(mut read), Some(more)) => {
                        for slot in more {
                            if !read.contains(slot) {
                                read.push(*slot);
                            }
                        }
                        Some(read)
                    }
                    _ => None,
                };
                ancestor = subqueries[at].parent;
            }
        }
        for (sq, read) in subqueries.iter_mut().zip(params) {
            let (Answer::Value(_, kept)
            | Answer::Exists(kept)
            | Answer::Members(kept, _)
            | Answer::Statement(kept, _)) = &mut sq.answer;
            kept.params = read.map(|mut read| {
                read.sort_unstable();
                Arc::from(read.as_slice())
            });
        }
        let holes = HoleSet {
            holes: subqueries
                .iter_mut()
                .map(|sq| match sq.parent {
                    None => std::mem::take(&mut sq.holes),
                    Some(_) => Vec::new(),
                })
                .collect(),
        };
        #[cfg(feature = "test-failpoints")]
        crate::executor::failpoints::prepared_slots(self.next_slot);
        #[cfg(feature = "test-failpoints")]
        crate::executor::failpoints::prepared_blocks(subqueries.len());
        let blocks = PreparedBlocks {
            param_count,
            slot_count: self.next_slot,
            run_slots,
            where_slots: self.where_slots,
            window_slots: Vec::new(),
            subqueries,
        };
        Ok((blocks, holes))
    }

    pub(super) fn slot(&mut self) -> usize {
        let slot = self.next_slot;
        self.next_slot += 1;
        slot
    }

    fn note_param(&mut self, expr: &Expression) {
        if let Expression::Parameter(p) = expr {
            self.max_param = self.max_param.max(p.index);
        }
    }

    /// The slot that carries column `index` of the enclosing scope at
    /// `depth` of `chain` into the block, `expr` as the block wrote it
    fn outer_slot(
        &mut self,
        chain: &Chain<'_>,
        depth: usize,
        index: usize,
        expr: &Expression,
        work: &mut Rewritten,
    ) -> Expression {
        let spelled = self.keeps_holes.then(|| ExprKey::of(expr));
        if let Some(&slot) = work.outer.get(&(depth, index, spelled)) {
            return slot_parameter(slot);
        }
        let slot = self.slot();
        work.outer.insert((depth, index, spelled), slot);
        let value = chain.column(depth, index);
        if depth == 1 {
            work.reads_parent = true;
            work.holes.push((slot, value));
            work.written.push((slot, expr.clone()));
        } else {
            work.delegated.push((slot, value, depth, expr.clone()));
        }
        slot_parameter(slot)
    }

    /// What fills a block's slots from the row of `outer[0]` it runs for,
    /// the holes as a join statement's sites lay them out, and as written
    #[allow(clippy::type_complexity)]
    fn compiled_holes(
        &mut self,
        outer: &[&ScopeTable],
        parent: Option<u16>,
        work: &Rewritten,
    ) -> Result<(
        Vec<(usize, Hole)>,
        Vec<(usize, Expression)>,
        Vec<(usize, Expression)>,
    )> {
        // A statement's own block reads a key's projected row as its second
        let projected = self.projected_from.filter(|_| parent.is_none());
        let holes = if work.holes.is_empty() {
            Vec::new()
        } else {
            let registry = global_registry();
            let aliases = &outer[0].row_aliases;
            let parent = match projected {
                Some(from) => CompileContext::bound_pair(registry, from as u32),
                None => CompileContext::bound(registry),
            }
            .with_row_aliases(Some(aliases));
            let mut holes = Vec::with_capacity(work.holes.len());
            for (slot, hole) in &work.holes {
                if let Some(from) = projected {
                    projected_columns(hole, from, &mut self.projected_reads);
                }
                let index = match hole {
                    Expression::Column(c) => Some(c.index as usize),
                    _ => None,
                };
                holes.push(match (index, projected) {
                    (Some(index), Some(from)) if index >= from => {
                        (*slot, Hole::Column2(index - from))
                    }
                    (Some(index), _) => (*slot, Hole::Column(aliases.physical(index))),
                    (None, _) => (*slot, Hole::Program(compile_with(&parent, hole)?)),
                });
            }
            holes
        };
        let hole_exprs = if parent.is_none() && outer[0].tables.len() > 1 {
            work.holes.clone()
        } else {
            Vec::new()
        };
        let hole_written = match parent {
            None if self.keeps_holes => work.written.clone(),
            _ => Vec::new(),
        };
        Ok((holes, hole_exprs, hole_written))
    }

    /// Each slot the statement `stmt` a block runs reads, in it or in a
    /// statement nested in it, zero-based
    fn statement_slots(&self, stmt: &SelectStatement) -> Result<SmallVec<[usize; 4]>> {
        let mut read = SmallVec::new();
        StatementWalk {
            executor: self.executor,
            ctx: self.ctx,
            on: &mut |reach| match reach {
                Reach::Param(Expression::Parameter(p)) if p.index > 0 => {
                    read.push(p.index - 1);
                    Ok(None)
                }
                Reach::Outer(expr, ..) => Ok(Some(expr.clone())),
                Reach::Param(_) | Reach::OuterStar(..) | Reach::DistinctAlias(..) => Ok(None),
            },
            runs: false,
            visible: Vec::new(),
            ctes: self.ctes.clone(),
        }
        .statement(stmt, &[], 0, Check::Off)?;
        Ok(read)
    }

    /// Whether the derived table `stmt` of a block, which sees the scopes
    /// `outer`, binds a name in one of them, and the names its rows have
    fn reads_enclosing(
        &mut self,
        stmt: &SelectStatement,
        outer: &[&ScopeTable],
    ) -> Result<(bool, Vec<String>)> {
        let (mut reads, mut max_param) = (false, 0);
        let (_, names, _) = StatementWalk {
            executor: self.executor,
            ctx: self.ctx,
            on: &mut |reach| match reach {
                Reach::Outer(expr, ..) => {
                    reads = true;
                    Ok(Some(expr.clone()))
                }
                // Its run as written would not find the star's table
                Reach::OuterStar(..) => {
                    reads = true;
                    Ok(None)
                }
                Reach::Param(Expression::Parameter(p)) => {
                    max_param = max_param.max(p.index);
                    Ok(None)
                }
                Reach::Param(_) | Reach::DistinctAlias(..) => Ok(None),
            },
            runs: self.runs,
            visible: Vec::new(),
            ctes: self.ctes.clone(),
        }
        .statement(stmt, outer, 0, Check::Off)?;
        self.max_param = self.max_param.max(max_param);
        Ok((reads, names))
    }

    /// Bind the ORDER BY the EXISTS block `sq` runs without, as a block binds
    /// a key that chooses no row, over the scope `own` its FROM gives it
    fn bind_dropped_order(
        &mut self,
        sq: &SelectStatement,
        own: &ScopeTable,
        outer: &[&ScopeTable],
        id: u16,
        work: &Rewritten,
    ) -> Result<()> {
        let mut scopes = Vec::with_capacity(outer.len() + 1);
        scopes.push(own);
        scopes.extend_from_slice(outer);
        let chain = Chain { scopes: &scopes };
        // A grouped block's keys read its groups
        if grouped_block(sq) && !sq.order_by.is_empty() {
            let keys: SmallVec<[std::borrow::Cow<'_, Expression>; 2]> = sq
                .order_by
                .iter()
                .map(|ob| bound_key(&ob.expression, sq, &own.columns))
                .collect();
            let keys = keys.iter().map(|key| &**key);
            return self.bind_grouping(&chain, id, sq, keys, true, work);
        }
        let registry = global_registry();
        let compile = CompileContext::bound(registry).with_prepared_subqueries();
        let mut reads = AliasReads::new(&sq.columns, &own.columns);
        for ob in &sq.order_by {
            let mut selects = |block: &SelectStatement| self.block_selects(block, &scopes);
            let key = reads.checked(&ob.expression, &mut selects)?;
            let key = self.trial_rewrite(&chain, id, &key, &work.outer)?;
            compile_with(&compile, &key)?;
        }
        Ok(())
    }

    /// The error of a subquery in a SELECT item of the grouped EXISTS block
    /// `sq`, which its run drops, reading a column of `own` outside its
    /// groups, as running the item would raise; one in an aggregate call or
    /// in a GROUP BY item reads the rows before they group. A name no scope
    /// has fails at any depth, as in an item of a block not grouped
    fn check_dropped_items(
        &self,
        sq: &SelectStatement,
        own: &ScopeTable,
        outer: &[&ScopeTable],
    ) -> Result<()> {
        if !grouped_block(sq) || !sq.columns.iter().map(unaliased).any(mentions_subquery) {
            return Ok(());
        }
        let registry = global_registry();
        let group_keys: SmallVec<[ExprKey; 2]> = grouping_items(sq)
            .into_iter()
            .map(|key| {
                ExprKey::of(grouped_item(sq, key).map_or(key, |at| unaliased(&sq.columns[at])))
            })
            .collect();
        let mut scopes = Vec::with_capacity(outer.len() + 1);
        scopes.push(own);
        scopes.extend_from_slice(outer);
        let held = held_columns(sq, &Chain { scopes: &scopes });
        // Whether the block walked reads the groups, not the rows
        let grouped = Cell::new(true);
        let mut on = |reach: Reach<'_>| match reach {
            Reach::Outer(expr, 1, index) if grouped.get() && !held.contains(&Some(index)) => {
                Err(ungrouped_column(&reference_name(expr)))
            }
            Reach::Outer(expr, ..) => Ok(Some(expr.clone())),
            Reach::Param(_) | Reach::OuterStar(..) | Reach::DistinctAlias(..) => Ok(None),
        };
        let mut walk = StatementWalk {
            executor: self.executor,
            ctx: self.ctx,
            on: &mut on,
            runs: self.runs,
            visible: Vec::new(),
            ctes: self.ctes.clone(),
        };
        // Each block of `expr` with whether it is an EXISTS and reads the
        // groups
        fn blocks(
            expr: &Expression,
            registry: &FunctionRegistry,
            group_keys: &[ExprKey],
            grouped: bool,
            found: &mut impl FnMut(&SelectStatement, bool, bool) -> Result<()>,
        ) -> Result<()> {
            match expr {
                Expression::FunctionCall(call)
                    if grouped && registry.is_aggregate(&call.function) =>
                {
                    blocks(expr, registry, group_keys, false, found)
                }
                _ if grouped && group_keys.contains(&ExprKey::of(expr)) => {
                    blocks(expr, registry, group_keys, false, found)
                }
                Expression::ScalarSubquery(block) => found(&block.subquery, false, grouped),
                Expression::Exists(block) => found(&block.subquery, true, grouped),
                Expression::AllAny(block) => {
                    blocks(&block.left, registry, group_keys, grouped, found)?;
                    found(&block.subquery, false, grouped)
                }
                other => for_each_child(other, &mut |child| {
                    blocks(child, registry, group_keys, grouped, found)
                }),
            }
        }
        for item in &sq.columns {
            blocks(
                unaliased(item),
                registry,
                &group_keys,
                true,
                &mut |block, exists, reads| {
                    grouped.set(reads);
                    walk.statement_of(block, &scopes, 0, Check::Names, exists)
                        .map(drop)
                },
            )?;
        }
        Ok(())
    }

    /// The values the block `sq`, nested in a clause over `scopes`, selects:
    /// a star counts its source's columns
    fn block_selects(&self, sq: &SelectStatement, scopes: &[&ScopeTable]) -> Result<usize> {
        let star = |c: &Expression| matches!(c, Expression::Star(_) | Expression::QualifiedStar(_));
        if !sq.columns.iter().any(star) {
            return Ok(sq.columns.len());
        }
        let mut on = |reach: Reach<'_>| match reach {
            Reach::Outer(expr, ..) => Ok(Some(expr.clone())),
            _ => Ok(None),
        };
        let mut walk = StatementWalk {
            executor: self.executor,
            ctx: self.ctx,
            on: &mut on,
            runs: self.runs,
            visible: Vec::new(),
            ctes: self.ctes.clone(),
        };
        let (_, names, _) = walk.statement(sq, scopes, 0, Check::Off)?;
        Ok(names.len())
    }

    /// Bind the block `sq` (a join, or one table as a statement) as a block
    /// over one table is bound when prepared, computing nothing: its clauses
    /// over `own` by position, grouping and keys as `grouping` checks them; a
    /// one-table EXISTS's items only where read, its ORDER BY unless `dropped`.
    /// A window, a bare name two tables have or a grouped subquery binds later
    fn bind_join_block(
        &mut self,
        sq: &SelectStatement,
        own: &ScopeTable,
        outer: &[&ScopeTable],
        id: u16,
        work: &Rewritten,
        (exists, dropped): (bool, bool),
    ) -> Result<()> {
        let clauses = sq
            .columns
            .iter()
            .chain(sq.where_clause.as_deref())
            .chain(&sq.group_by.columns)
            .chain(sq.having.as_deref())
            .chain(sq.order_by.iter().map(|ob| &ob.expression))
            .chain(&sq.distinct_on);
        if clauses
            .into_iter()
            .any(|e| names_any(e, &|name| own.shared(name)))
        {
            return Ok(());
        }
        let scope = own.by_position();
        let mut scopes = Vec::with_capacity(outer.len() + 1);
        scopes.push(&scope);
        scopes.extend_from_slice(outer);
        let chain = Chain { scopes: &scopes };
        let registry = global_registry();
        let compile = CompileContext::bound(registry).with_prepared_subqueries();
        let windowed = windowed_block(sq);
        let grouped = grouped_block(sq) && !windowed;
        let items: Vec<&Expression> = sq
            .columns
            .iter()
            .filter(|c| !matches!(c, Expression::Star(_) | Expression::QualifiedStar(_)))
            .map(unaliased)
            .collect();
        let single = own.tables.len() < 2;
        let named_scopes: Vec<&ScopeTable> =
            std::iter::once(own).chain(outer.iter().copied()).collect();
        if !single && !grouped {
            let mut reads = AliasReads::new(&sq.columns, &scope.lower);
            // A windowed block's keys and items bind when it runs
            let (keys, items) = match windowed {
                true => (None, &[][..]),
                false => {
                    let order = sq.order_by.iter().map(|ob| &ob.expression);
                    (Some(order.chain(&sq.distinct_on)), &items[..])
                }
            };
            let where_clause = sq.where_clause.as_deref().map(|w| (w, None));
            let keys = keys.into_iter().flatten().map(|k| (k, key_item(k, sq)));
            for (expr, item) in where_clause.into_iter().chain(keys) {
                let mut selects =
                    |block: &SelectStatement| self.block_selects(block, &named_scopes);
                let expr = match item {
                    Some(item) => std::borrow::Cow::Owned(reads.bound.read(item, &mut selects)?),
                    None => reads.checked(expr, &mut selects)?,
                };
                let expr = self.trial_rewrite(&chain, id, &expr, &work.outer)?;
                compile_with(&compile, &expr)?;
            }
            // Read last, so none is recorded
            for &item in items {
                let mut selects =
                    |block: &SelectStatement| self.block_selects(block, &named_scopes);
                let expr = match reads.bound.contains(item) {
                    true => std::borrow::Cow::Owned(null_blocks(item, &mut selects)?),
                    false => std::borrow::Cow::Borrowed(item),
                };
                let expr = self.trial_rewrite(&chain, id, &expr, &work.outer)?;
                compile_with(&compile, &expr)?;
            }
            return Ok(());
        }
        // Over one table a key or WHERE reads a subquery item's blocks as NULLs, bound once below
        let mut selects = |block: &SelectStatement| self.block_selects(block, &named_scopes);
        // Only what bound_key reads: the items, and whether the source is one table
        let nulled = match single && items.iter().any(|item| mentions_subquery(item)) {
            true => Some(SelectStatement {
                columns: (sq.columns.iter())
                    .map(|item| null_blocks(item, &mut selects))
                    .collect::<Result<_>>()?,
                table_expr: (sq.table_expr.as_deref())
                    .filter(|from| matches!(from, Expression::TableSource(_)))
                    .map(|from| Box::new(from.clone())),
                ..null_block(&sq.token, 0)
            }),
            false => None,
        };
        let keyed = nulled.as_ref().unwrap_or(sq);
        let named =
            |expr: &Expression| with_aliases(expr, &keyed.columns, &scope.lower).into_owned();
        let mut bound: Vec<Expression> =
            sq.where_clause.as_deref().map(named).into_iter().collect();
        // A grouped block's keys read its groups; one-table EXISTS ORDER BY, no positions
        let order_key = |key: &Expression| match exists && single {
            true => named(key),
            false => bound_key(key, keyed, &scope.lower).into_owned(),
        };
        let order_by = match exists && single && dropped {
            true => &[][..],
            false => &sq.order_by[..],
        };
        let keys: Vec<Expression> = match windowed {
            true => Vec::new(),
            false => order_by
                .iter()
                .map(|ob| order_key(&ob.expression))
                .chain(
                    sq.distinct_on
                        .iter()
                        .map(|key| bound_key(key, keyed, &scope.lower).into_owned()),
                )
                .collect(),
        };
        if !grouped {
            bound.extend(keys.iter().cloned());
        }
        if !grouped && !windowed && !(exists && single) {
            bound.extend(items.iter().map(|item| (*item).clone()));
        } else if !grouped && !windowed && nulled.is_some() {
            // Those of an EXISTS its WHERE or DISTINCT ON reads
            let read_alias = |c: &Expression| match c {
                Expression::Aliased(a) => sq
                    .where_clause
                    .as_deref()
                    .filter(|w| names_any(w, &|name| name == a.alias.value_lower.as_str()))
                    .map(|_| a.alias.value_lower.clone()),
                _ => None,
            };
            let read: SmallVec<[SmartString; 2]> =
                sq.columns.iter().filter_map(read_alias).collect();
            for at in distinct_items(sq, &scope.lower, &read) {
                let item = unaliased(&sq.columns[at]);
                if mentions_subquery(item) {
                    bound.push(read_whole(item, &mut selects)?);
                }
            }
        }
        for expr in &bound {
            let expr = self.trial_rewrite(&chain, id, expr, &work.outer)?;
            compile_with(&compile, &expr)?;
        }
        // Its grouping compiles no subquery: a key holding one binds when it runs
        if grouped && !grouped_with_subquery(sq) {
            let listed = match exists {
                true => &[][..],
                false => &items[..],
            };
            let keys = keys.iter().filter(|key| !mentions_subquery(key));
            self.bind_grouping(
                &chain,
                id,
                sq,
                listed.iter().copied().chain(keys),
                exists,
                work,
            )?;
        }
        Ok(())
    }

    /// Bind the grouped block `sq`'s `values`, its items or keys, over its
    /// groups as `grouping` reads them, computing nothing
    fn bind_grouping<'e>(
        &mut self,
        chain: &Chain<'_>,
        id: u16,
        sq: &SelectStatement,
        values: impl Iterator<Item = &'e Expression>,
        exists: bool,
        work: &Rewritten,
    ) -> Result<()> {
        let values = values
            .map(|value| self.trial_rewrite(chain, id, value, &work.outer))
            .collect::<Result<Vec<_>>>()?;
        let (next_slot, blocks) = (self.next_slot, self.subqueries.len());
        let mut trial = Rewritten {
            outer: work.outer.clone(),
            ..Rewritten::default()
        };
        let grouping = self.grouping(chain, id, sq, &values, exists, &mut trial);
        self.next_slot = next_slot;
        self.subqueries.truncate(blocks);
        grouping.map(|_| ())
    }

    /// The block `sq`, whose FROM is a join or a derived table reading an
    /// enclosing scope, or which computes a window function, run as one
    /// statement: each name it binds beyond itself reads a slot its parent
    /// fills, as any block's does, and one that binds none answers once per run
    fn statement_block(
        &mut self,
        sq: &SelectStatement,
        outer: &[&ScopeTable],
        parent: Option<u16>,
        form: Form<'_>,
        volatile_key: bool,
    ) -> Result<(u16, Vec<Delegated>, bool)> {
        let id = u16::try_from(self.subqueries.len())
            .map_err(|_| Error::internal("too many prepared subqueries"))?;
        self.subqueries.push(None);
        #[cfg(feature = "test-failpoints")]
        crate::executor::failpoints::block_bound();
        let unnamed = ScopeTable::unnamed();
        let mut scopes = Vec::with_capacity(outer.len() + 1);
        scopes.push(&unnamed);
        scopes.extend_from_slice(outer);
        let chain = Chain { scopes: &scopes };
        let mut work = Rewritten::default();
        let (executor, ctx) = (self.executor, self.ctx);
        let exists = matches!(form, Form::Exists(_));
        let dropped = exists && exists_drops_order(sq);
        let rewrites_items = exists_rewrites_items(sq, dropped);
        let mut max_param = 0;
        // The parameters it reads key its kept answer; one not positional
        // leaves it every parameter
        let mut params = SmallVec::<[usize; 2]>::new();
        let mut nested_aliases = SmallVec::<[SmartString; 2]>::new();
        let mut named_aliases = SmallVec::<[SmartString; 2]>::new();
        let (around, runs) = (self.ctes.clone(), self.runs);
        let mut walk = StatementWalk {
            executor,
            ctx,
            on: &mut |reach| match reach {
                Reach::Outer(expr, depth, index) => {
                    Ok(Some(self.outer_slot(&chain, depth, index, expr, &mut work)))
                }
                Reach::Param(Expression::Parameter(p)) if p.index > 0 => {
                    max_param = max_param.max(p.index);
                    if !params.contains(&(p.index - 1)) {
                        params.push(p.index - 1);
                    }
                    Ok(None)
                }
                Reach::Param(_) => {
                    params.push(usize::MAX);
                    Ok(None)
                }
                Reach::OuterStar(..) => Ok(None),
                Reach::DistinctAlias(alias, computed) => {
                    let to = match computed {
                        true => &mut nested_aliases,
                        false => &mut named_aliases,
                    };
                    if !to.contains(alias) {
                        to.push(alias.clone());
                    }
                    Ok(None)
                }
            },
            runs,
            visible: Vec::new(),
            ctes: around,
        };
        // Its own CTEs stay in scope for the join's binding below
        let unused_items = rewrites_items && !grouped_block(sq);
        let read = (Check::All, unused_items, exists, rewrites_items);
        let walked = walk.statement_in_scope(sq, outer, 0, read);
        let ctes = std::mem::take(&mut walk.ctes);
        let (statement, _, own) = walked?;
        let width = form.width().unwrap_or(0);
        if form.width().is_some() {
            block_width(output_width(sq, &own)?, width)?;
        }
        self.max_param = self.max_param.max(max_param);
        let joined = own.tables.len() > 1;
        // A run skipped for a zero LIMIT raises the error binding now keeps
        let skips = volatile_key
            && !self.trying
            && sq.limit.is_some()
            && super::row_count::static_row_counts(sq)
                .is_none_or(|counts| (counts.limit, counts.offset) == (Some(0), 0));
        let mut unbound = None;
        if joined || skips {
            let around = std::mem::replace(&mut self.ctes, ctes);
            let bound = self.bind_join_block(sq, &own, outer, id, &work, (exists, dropped));
            self.ctes = around;
            match joined {
                true => bound?,
                false => unbound = bound.err(),
            }
        }
        let statement = match dropped {
            // A join's run names its columns, so it binds what it reads
            true if !rewrites_items => SelectStatement {
                order_by: Vec::new(),
                ..statement
            },
            true => {
                self.bind_dropped_order(sq, &own, outer, id, &work)?;
                self.check_dropped_items(sq, &own, outer)?;
                let scopes: Vec<&ScopeTable> =
                    std::iter::once(&own).chain(outer.iter().copied()).collect();
                let mut selects = |block: &SelectStatement| self.block_selects(block, &scopes);
                existence(
                    executor,
                    statement,
                    &own.lower,
                    (&nested_aliases, &named_aliases),
                    &mut selects,
                )?
            }
            false => statement,
        };
        // A value only what its run drops reads is no slot of the block's,
        // so that alone does not run it again for each row
        if dropped {
            let read = self.statement_slots(&statement)?;
            work.outer.retain(|_, slot| read.contains(slot));
            work.holes.retain(|(slot, _)| read.contains(slot));
            work.written.retain(|(slot, _)| read.contains(slot));
            work.delegated.retain(|(slot, ..)| read.contains(slot));
            work.reads_parent = !work.holes.is_empty();
        }
        let (identity, signature, _) = block_identity(sq, form);
        // One that binds nothing beyond itself keeps its answer across
        // statements while the tables it reads, all known, stay as they were
        let uncorrelated = !work.reads_parent && work.delegated.is_empty();
        let kept_tables = executor.read_tables(&statement).filter(|_| uncorrelated);
        let kept = Kept {
            identity_key: ExprKey::exact(&identity),
            identity: Arc::new(identity),
            scopes: scope_signature(signature, outer),
            reads_source: kept_tables.is_none(),
            tables: kept_tables.unwrap_or_default(),
            params: None,
            keyed: None,
        };
        let form = match form {
            Form::Scalar => StatementForm::Value,
            Form::Exists(_) => StatementForm::Exists,
            Form::Members { read_as, test, .. } => StatementForm::Members(read_as, test),
        };
        let draws = statement_draws_per_call(&statement, global_registry());
        let block = StatementBlock {
            run: StatementRun {
                statement,
                classification: std::sync::OnceLock::new(),
                compiled: NestedPlan::default(),
            },
            form,
            volatile_key,
            unbound,
            windowed: windowed_block(sq),
            width,
        };
        let (holes, hole_exprs, hole_written) = self.compiled_holes(outer, parent, &work)?;
        self.subqueries[id as usize] = Some(PreparedSubquery {
            draws,
            table: None,
            source: None,
            column_indices: Vec::new(),
            widen: false,
            schema: CompactArc::new(Schema::new("", Vec::new())),
            pushdown: Vec::new(),
            pushed_whole: true,
            point: None,
            candidates: None,
            filter: None,
            rest: Vec::new(),
            reads: work.outer.values().copied().chain(params).collect(),
            answer: Answer::Statement(kept, Box::new(block)),
            grouping: None,
            order: None,
            parent,
            // Its run keeps no answer for its parent's row
            runs: match uncorrelated {
                true => BlockRuns::Once,
                false => BlockRuns::PerCall,
            },
            holes,
            hole_exprs,
            hole_written,
        });
        Ok((id, work.delegated, work.reads_parent))
    }

    /// `expr` of the statement as written, with each subquery in it prepared
    /// as a block of the statement's row; what stands outside them, which
    /// the grouped path reads by name, stays as written
    pub(super) fn rewrite_blocks(
        &mut self,
        chain: &Chain<'_>,
        expr: &Expression,
    ) -> Result<Expression> {
        let mut work = Rewritten::default();
        match expr {
            // A part prepared already, as an input of a grouped statement
            Expression::ScalarSubquery(ScalarSubquery { subquery, .. })
            | Expression::Exists(ExistsExpression { subquery, .. })
            | Expression::AllAny(AllAnyExpression { subquery, .. })
                if subquery.prepared.is_some() =>
            {
                Ok(expr.clone())
            }
            Expression::In(in_expr)
                if matches!(&*in_expr.right, Expression::ScalarSubquery(nested)
                    if nested.subquery.prepared.is_some()) =>
            {
                Ok(expr.clone())
            }
            Expression::Infix(infix) => match row_subquery(infix) {
                Some((row, nested, comparison)) if nested.subquery.prepared.is_none() => {
                    let form = Form::Members {
                        block: &nested.subquery,
                        read_as: None,
                        test: MemberTest::One(comparison),
                        width: width(row),
                    };
                    let row = self.rewrite_blocks(chain, row)?;
                    let mark = self.nested(chain, None, &nested.subquery, form, &mut work)?;
                    Ok(row_against(infix, row, nested, mark))
                }
                Some(_) => Ok(expr.clone()),
                None => rebuild(expr, &mut |child| self.rewrite_blocks(chain, child)),
            },
            Expression::ScalarSubquery(_) | Expression::Exists(_) => {
                self.rewrite(chain, None, expr, &mut work)
            }
            Expression::In(in_expr) => {
                let Expression::ScalarSubquery(nested) = &*in_expr.right else {
                    return rebuild(expr, &mut |child| self.rewrite_blocks(chain, child));
                };
                let form = Form::Members {
                    block: &nested.subquery,
                    read_as: chain.column_type(&in_expr.left)?,
                    test: MemberTest::In,
                    width: width(&in_expr.left),
                };
                let left = self.rewrite_blocks(chain, &in_expr.left)?;
                let mark = self.nested(chain, None, &nested.subquery, form, &mut work)?;
                Ok(Expression::In(InExpression {
                    token: in_expr.token.clone(),
                    left: Box::new(left),
                    right: Box::new(Expression::ScalarSubquery(ScalarSubquery {
                        token: nested.token.clone(),
                        subquery: mark,
                    })),
                    not: in_expr.not,
                }))
            }
            Expression::AllAny(all_any) => {
                let op = QuantifiedMembers::operator(&all_any.operator).ok_or_else(|| {
                    Error::internal("ANY or ALL with an operator outside the family")
                })?;
                let all = matches!(all_any.all_any_type, AllAnyType::All);
                let form = Form::Members {
                    block: &all_any.subquery,
                    read_as: chain.column_type(&all_any.left)?,
                    test: MemberTest::Quantified(op, all),
                    width: width(&all_any.left),
                };
                let left = self.rewrite_blocks(chain, &all_any.left)?;
                let mark = self.nested(chain, None, &all_any.subquery, form, &mut work)?;
                Ok(Expression::AllAny(AllAnyExpression {
                    token: all_any.token.clone(),
                    left: Box::new(left),
                    operator: all_any.operator.clone(),
                    all_any_type: all_any.all_any_type,
                    subquery: mark,
                }))
            }
            other => rebuild(other, &mut |child| self.rewrite_blocks(chain, child)),
        }
    }

    /// An ORDER BY or DISTINCT ON `key` holding subqueries over `chain`, past
    /// whose statement's first `width` columns lies the projected row: as
    /// `slotted` gives it, and the projected columns it and its blocks read
    pub(super) fn key(
        &mut self,
        chain: &Chain<'_>,
        width: usize,
        key: &Expression,
        run_slots: &mut Vec<(usize, Expression)>,
    ) -> Result<(Option<Expression>, SmallVec<[usize; 2]>)> {
        if !mentions_subquery(key) {
            return Ok((None, SmallVec::new()));
        }
        self.projected_from = Some(width);
        self.projected_reads.clear();
        let rewritten = self.rewrite(chain, None, key, &mut Rewritten::default());
        self.projected_from = None;
        let rewritten = rewritten?;
        let mut reads = std::mem::take(&mut self.projected_reads);
        projected_columns(&rewritten, width, &mut reads);
        Ok((Some(self.slotted(&rewritten, run_slots)?), reads))
    }

    /// `stmt`'s VALUES rows, or its table function arguments when a value
    /// holds a subquery, each rewritten by `rewrite` over no row, as a FROM
    /// sees none of its statement's; a block among them runs only where the
    /// values are read
    pub(super) fn prepare_source_values(
        &mut self,
        stmt: &SelectStatement,
        rewrite: fn(&mut Self, &Chain<'_>, &Expression) -> Result<Expression>,
    ) -> Result<Option<Vec<Vec<Expression>>>> {
        let rows = match stmt.table_expr.as_deref() {
            Some(Expression::ValuesSource(values)) => values.rows.as_slice(),
            other => match source_values(other) {
                Some(rows) => rows,
                None => return Ok(None),
            },
        };
        let no_row = ScopeTable::unnamed();
        let scopes = [&no_row];
        let chain = Chain { scopes: &scopes };
        let mut prepared = Vec::with_capacity(rows.len());
        for row in rows {
            let mut values = Vec::with_capacity(row.len());
            for value in row {
                self.note_params(value);
                values.push(rewrite(self, &chain, value)?);
            }
            prepared.push(values);
        }
        Ok(Some(prepared))
    }

    /// `expr`, rewritten for the statement's row, with each uncorrelated
    /// block it reads for a value or an existence test a run slot
    pub(super) fn slotted(
        &mut self,
        expr: &Expression,
        run_slots: &mut Vec<(usize, Expression)>,
    ) -> Result<Expression> {
        let block = match expr {
            Expression::ScalarSubquery(sq) => sq.subquery.prepared,
            Expression::Exists(exists) => exists.subquery.prepared,
            _ => None,
        };
        // A window's block runs when a row asks it, as over one source
        let once = block
            .and_then(|id| self.subqueries.get(usize::from(id))?.as_ref())
            .is_some_and(|sq| {
                sq.uncorrelated()
                    && sq.parent.is_none()
                    && match &sq.answer {
                        Answer::Value(..) | Answer::Exists(_) => true,
                        Answer::Statement(_, block) => {
                            !matches!(block.form, StatementForm::Members(..)) && !block.windowed
                        }
                        Answer::Members(..) => false,
                    }
            });
        match (block, once) {
            (Some(_), true) => {
                let slot = self.slot();
                run_slots.push((slot, expr.clone()));
                Ok(written_slot(slot, expr))
            }
            (Some(_), false) => Ok(expr.clone()),
            (None, _) => rebuild(expr, &mut |child| self.slotted(child, run_slots)),
        }
    }

    /// [`Self::rewrite`] of `expr` for a look at its bound form only: its
    /// enclosing reads take the slots `outer` holds, and a new one is given
    /// back, so the statement's buffer does not grow for it. A block it
    /// prepares is checked and dropped again, so no run sets it up
    fn trial_rewrite(
        &mut self,
        chain: &Chain<'_>,
        id: u16,
        expr: &Expression,
        outer: &KeyMap<(usize, usize, Option<ExprKey>), usize>,
    ) -> Result<Expression> {
        let (next_slot, blocks) = (self.next_slot, self.subqueries.len());
        let mut trial = Rewritten {
            outer: outer.clone(),
            ..Rewritten::default()
        };
        let trying = std::mem::replace(&mut self.trying, true);
        let rewritten = self.rewrite(chain, Some(id), expr, &mut trial);
        self.trying = trying;
        self.next_slot = next_slot;
        self.subqueries.truncate(blocks);
        rewritten
    }

    /// `expr` of the block whose chain is `chain` (id `id`, None for the
    /// statement), with own columns spelled for its programs, enclosing
    /// reads turned into slots and nested blocks prepared
    pub(super) fn rewrite(
        &mut self,
        chain: &Chain<'_>,
        id: Option<u16>,
        expr: &Expression,
        work: &mut Rewritten,
    ) -> Result<Expression> {
        self.note_param(expr);
        match expr {
            Expression::Identifier(_) | Expression::QualifiedIdentifier(_) => {
                match chain.resolve(expr)? {
                    None => Ok(expr.clone()),
                    Some((0, index)) => {
                        work.reads_row = true;
                        Ok(chain.column(0, index))
                    }
                    Some((depth, index)) => Ok(self.outer_slot(chain, depth, index, expr, work)),
                }
            }
            Expression::ScalarSubquery(nested) => {
                let mark = self.nested(chain, id, &nested.subquery, Form::Scalar, work)?;
                Ok(Expression::ScalarSubquery(ScalarSubquery {
                    token: nested.token.clone(),
                    subquery: mark,
                }))
            }
            Expression::Exists(nested) => {
                let mark = self.nested(chain, id, &nested.subquery, Form::Exists(nested), work)?;
                Ok(Expression::Exists(ExistsExpression {
                    token: nested.token.clone(),
                    subquery: mark,
                }))
            }
            Expression::In(in_expr) => {
                let Expression::ScalarSubquery(nested) = &*in_expr.right else {
                    return rebuild(expr, &mut |child| self.rewrite(chain, id, child, work));
                };
                let form = Form::Members {
                    block: &nested.subquery,
                    read_as: chain.column_type(&in_expr.left)?,
                    test: MemberTest::In,
                    width: width(&in_expr.left),
                };
                let left = self.rewrite(chain, id, &in_expr.left, work)?;
                let mark = self.nested(chain, id, &nested.subquery, form, work)?;
                Ok(Expression::In(InExpression {
                    token: in_expr.token.clone(),
                    left: Box::new(left),
                    right: Box::new(Expression::ScalarSubquery(ScalarSubquery {
                        token: nested.token.clone(),
                        subquery: mark,
                    })),
                    not: in_expr.not,
                }))
            }
            Expression::AllAny(all_any) => {
                let op = QuantifiedMembers::operator(&all_any.operator).ok_or_else(|| {
                    Error::internal("ANY or ALL with an operator outside the family")
                })?;
                let all = matches!(all_any.all_any_type, AllAnyType::All);
                let form = Form::Members {
                    block: &all_any.subquery,
                    read_as: chain.column_type(&all_any.left)?,
                    test: MemberTest::Quantified(op, all),
                    width: width(&all_any.left),
                };
                let left = self.rewrite(chain, id, &all_any.left, work)?;
                let mark = self.nested(chain, id, &all_any.subquery, form, work)?;
                Ok(Expression::AllAny(AllAnyExpression {
                    token: all_any.token.clone(),
                    left: Box::new(left),
                    operator: all_any.operator.clone(),
                    all_any_type: all_any.all_any_type,
                    subquery: mark,
                }))
            }
            Expression::Infix(infix) => match row_subquery(infix) {
                Some((row, nested, comparison)) => {
                    let form = Form::Members {
                        block: &nested.subquery,
                        read_as: None,
                        test: MemberTest::One(comparison),
                        width: width(row),
                    };
                    let row = self.rewrite(chain, id, row, work)?;
                    let mark = self.nested(chain, id, &nested.subquery, form, work)?;
                    Ok(row_against(infix, row, nested, mark))
                }
                None => rebuild(expr, &mut |child| self.rewrite(chain, id, child, work)),
            },
            other => rebuild(other, &mut |child| self.rewrite(chain, id, child, work)),
        }
    }

    /// The block `work` holds that was prepared from the same place of the
    /// statement as `sq` and is asked as `form` asks: an item its SELECT alias
    /// is read as in several places. One that may draw a value, itself or in
    /// a block or source it reads, is none, as each read draws its own
    fn prepared_copy(&self, sq: &SelectStatement, form: Form<'_>, work: &Rewritten) -> Option<u16> {
        let registry = global_registry();
        // A view's query is not looked into; a CTE's rows are drawn once
        let view = |name: &str| {
            !self.ctes.iter().any(|(cte, _)| cte == name)
                && !matches!(
                    self.executor.named(self.ctx, name),
                    Ok(Named::Cte(_) | Named::Table)
                )
        };
        let fixed_source = |source: &BlockSource| match source {
            BlockSource::Cte(_) => true,
            BlockSource::View(..) => false,
            BlockSource::Derived(run) => !statement_may_draw(&run.statement, registry, &view),
            BlockSource::Values(values, _) => {
                !(values.rows.iter().flatten()).any(|v| expression_draws_per_call(v, registry))
            }
            BlockSource::AsOf(source) => !expression_draws_per_call(&source.as_of.value, registry),
            BlockSource::Function(function, _) => {
                registry.table_volatility(&function.function.value) != Volatility::PerCall
                    && !(function.arguments.iter()).any(|a| expression_draws_per_call(a, registry))
            }
        };
        let fixed = |block: &PreparedSubquery| {
            !block.draws
                && block.source.as_ref().is_none_or(fixed_source)
                && match &block.answer {
                    Answer::Statement(_, block) => {
                        !statement_may_draw(&block.run.statement, registry, &view)
                    }
                    _ => true,
                }
        };
        work.blocks.iter().find_map(|&(id, end)| {
            let blocks = &self.subqueries[usize::from(id)..usize::from(end)];
            let block = blocks.first()?.as_ref()?;
            // Tokens hold their places, so only a copy is equal
            (block.asked_as(form) && block.written()? == sq)
                .then(|| blocks.iter().flatten().all(fixed))
                .and_then(|fixed| fixed.then_some(id))
        })
    }

    /// Prepare the block `sq` nested in the block whose chain is `chain`,
    /// passing on what it reads beyond that block; a copy of one prepared for
    /// that block already is that one. Returns the mark the program compiles
    /// by its id: a mark, not a copy of the block
    fn nested(
        &mut self,
        chain: &Chain<'_>,
        id: Option<u16>,
        sq: &SelectStatement,
        form: Form<'_>,
        work: &mut Rewritten,
    ) -> Result<Box<SelectStatement>> {
        let nested_id = match id.and_then(|_| self.prepared_copy(sq, form, work)) {
            // What it reads beyond the block is in `work` already
            Some(prepared) => prepared,
            None => {
                let (nested_id, delegated, reads_this_row) =
                    self.subquery(sq, chain.scopes, id, form)?;
                work.reads_row |= reads_this_row;
                // A block run once per run gives every call the values it drew
                work.draws |= self.subqueries[usize::from(nested_id)]
                    .as_ref()
                    .is_some_and(|nested| nested.draws && nested.runs != BlockRuns::Once);
                for (slot, value, depth, written) in delegated {
                    if depth == 2 {
                        work.reads_parent = true;
                        work.holes.push((slot, value));
                        work.written.push((slot, written));
                    } else {
                        work.delegated.push((slot, value, depth - 1, written));
                    }
                }
                if let Ok(end) = u16::try_from(self.subqueries.len()) {
                    work.blocks.push((nested_id, end));
                }
                nested_id
            }
        };
        let mark = Box::new(SelectStatement {
            param_count: 0,
            token: sq.token.clone(),
            distinct: false,
            distinct_on: Vec::new(),
            columns: Vec::new(),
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
            prepared: Some(nested_id),
        });
        Ok(mark)
    }

    /// A top-level conjunct of a subquery block's WHERE: the value an own
    /// column is compared with becomes one slot when it reads at most one
    /// enclosing scope, so the scan can take the comparison
    fn rewrite_conjunct(
        &mut self,
        chain: &Chain<'_>,
        id: u16,
        conjunct: &Expression,
        work: &mut Rewritten,
    ) -> Result<Expression> {
        if let Expression::Infix(infix) = conjunct
            && is_comparison(infix.op_type)
        {
            let left = chain.reads(&infix.left)?;
            let right = chain.reads(&infix.right)?;
            let hoist = |value: &Expression, reads: Reads| {
                reads & 1 == 0
                    && reads.count_ones() <= 1
                    && !is_leaf(value)
                    && !volatile(value, global_registry())
            };
            let sides = [(&infix.left, left), (&infix.right, right)];
            if let Some(index) = sides.iter().position(|(value, reads)| hoist(value, *reads)) {
                let (value, reads) = sides[index];
                let other = sides[1 - index].0;
                if matches!(chain.resolve(other)?, Some((0, _))) {
                    self.note_params(value);
                    let slot = self.slot();
                    let depth = reads.trailing_zeros() as usize;
                    let value_in_scope = chain.in_scope(value)?;
                    if reads == 0 || depth == 1 {
                        work.reads_parent |= reads != 0;
                        work.holes.push((slot, value_in_scope));
                        work.written.push((slot, (**value).clone()));
                    } else {
                        work.delegated
                            .push((slot, value_in_scope, depth, (**value).clone()));
                    }
                    let mut out = infix.clone();
                    let other = self.rewrite(chain, Some(id), other, work)?;
                    let (left, right) = if index == 0 {
                        (slot_parameter(slot), other)
                    } else {
                        (other, slot_parameter(slot))
                    };
                    *out.left = left;
                    *out.right = right;
                    return Ok(Expression::Infix(out));
                }
            }
        }
        self.rewrite(chain, Some(id), conjunct, work)
    }

    /// Record every parameter `expr` reads
    pub(super) fn note_params(&mut self, expr: &Expression) {
        self.note_param(expr);
        let _ = for_each_child(expr, &mut |child| {
            self.note_params(child);
            Ok(())
        });
    }

    /// The CTE or view a block's FROM names, a CTE before a view as the
    /// general path reads them, with its columns; None for a table. A view
    /// is read when a call first needs it
    fn named_source(&self, name: &str) -> Result<Option<NamedSource>> {
        if let Some((_, columns)) = self.ctes.iter().rev().find(|(cte, _)| cte == name) {
            return Ok(Some((BlockSource::Cte(name.into()), columns.clone())));
        }
        let view = match self.executor.named(self.ctx, name)? {
            Named::Cte((columns, _)) => {
                return Ok(Some((BlockSource::Cte(name.into()), columns.to_vec())))
            }
            Named::View(view) => view,
            Named::Table => return Ok(None),
        };
        let named = view_names(self.executor, &view, self.ctx, self.runs)?;
        let source = BlockSource::View(name.into(), view.query.clone());
        Ok(Some((source, named)))
    }

    /// How `entry` is read under the scopes `outer`, the range of a table
    /// function and the rows of a table read AS OF narrowed by `where_clause`
    pub(super) fn entry_read(
        &mut self,
        entry: &Expression,
        where_clause: Option<&Expression>,
        outer: &[&ScopeTable],
    ) -> Result<FromEntry> {
        let executor = self.executor;
        Ok(match entry {
            // Values naming a column read an enclosing scope, and a subquery
            // in one runs as the statement's block
            Expression::ValuesSource(values)
                if values
                    .rows
                    .iter()
                    .flatten()
                    .any(|v| mentions_column(v) || mentions_subquery(v)) =>
            {
                FromEntry::Statement
            }
            Expression::FunctionTableSource(function)
                if function
                    .arguments
                    .iter()
                    .any(|a| mentions_column(a) || mentions_subquery(a)) =>
            {
                FromEntry::Statement
            }
            Expression::TableSource(ts) => {
                let name = ts.alias.as_ref().unwrap_or(&ts.name).value_lower.clone();
                match (self.named_source(&ts.name.value_lower)?, &ts.as_of) {
                    (Some(_), Some(_)) => {
                        return Err(Executor::as_of_not_a_table(&ts.name.value_lower))
                    }
                    (Some((source, columns)), None) => {
                        FromEntry::Source(Some(name), source, columns)
                    }
                    (None, as_of) => {
                        let schema = executor
                            .engine
                            .get_table_schema(&ts.name.value_lower)
                            .map_err(|e| match e {
                                Error::TableNotFound(_) => {
                                    Error::TableOrViewNotFound(ts.name.value.to_string())
                                }
                                other => other,
                            })?;
                        match as_of {
                            // A table read AS OF is a source read once per run
                            Some(as_of) => FromEntry::Source(
                                Some(name.clone()),
                                BlockSource::AsOf(Box::new(AsOfSource {
                                    table: ts.name.value_lower.clone(),
                                    as_of: as_of.clone(),
                                    scope: name,
                                    hidden: schema.versioning_index(),
                                    where_: where_clause.cloned(),
                                    needed: None,
                                })),
                                schema.column_names_owned().to_vec(),
                            ),
                            None => FromEntry::Table(ts.name.value_lower.clone(), name, schema),
                        }
                    }
                }
            }
            Expression::ValuesSource(values) => {
                values
                    .rows
                    .iter()
                    .flatten()
                    .for_each(|v| self.note_params(v));
                let own = CompileContext::bound(global_registry());
                let rows = source_programs(&values.rows, |v| compile_with(&own, v));
                FromEntry::Source(
                    values.alias.as_ref().map(|a| a.value_lower.clone()),
                    BlockSource::Values(values.clone(), rows),
                    Executor::values_columns(values),
                )
            }
            Expression::FunctionTableSource(function) => {
                let name = &function
                    .alias
                    .as_ref()
                    .unwrap_or(&function.function)
                    .value_lower;
                let range = function_range(where_clause, name);
                FromEntry::Source(
                    Some(name.clone()),
                    BlockSource::Function(function.clone(), range),
                    Executor::tvf_columns(function)?,
                )
            }
            // A derived table that reads an enclosing scope runs as a
            // statement; one that reads none, once per run, when first needed
            Expression::SubquerySource(derived) => {
                let (reads, columns) = self.reads_enclosing(&derived.subquery, outer)?;
                if reads {
                    return Ok(FromEntry::Statement);
                }
                let run = StatementRun {
                    statement: (*derived.subquery).clone(),
                    classification: std::sync::OnceLock::new(),
                    compiled: NestedPlan::default(),
                };
                let name = derived.alias.as_ref().map(|a| a.value_lower.clone());
                FromEntry::Source(name, BlockSource::Derived(Box::new(run)), columns)
            }
            _ => return Err(Error::internal("a prepared subquery without one table")),
        })
    }

    /// Prepare `sq`, run once per row of the scope `outer[0]`, as `form`
    /// says. Returns its id, the values it reads from scopes beyond its
    /// parent, and whether it reads its parent's row
    fn subquery(
        &mut self,
        sq: &SelectStatement,
        outer: &[&ScopeTable],
        parent: Option<u16>,
        form: Form<'_>,
    ) -> Result<(u16, Vec<Delegated>, bool)> {
        where_without_aggregates(sq.where_clause.as_deref())?;
        self.executor
            .check_distinct_rowid_order(sq, self.ctx, &self.ctes)?;
        // A value block, and a row compared with the block's one row, count
        // its rows
        let counts_rows = matches!(
            form,
            Form::Scalar
                | Form::Members {
                    test: MemberTest::One(_),
                    ..
                }
        );
        let exists = matches!(form, Form::Exists(_));
        let registry = global_registry();
        if clause_block(sq, counts_rows) || statement_order(sq, registry) {
            return self.statement_block(sq, outer, parent, form, false);
        }
        // EXISTS, value and grouped blocks pick candidates by their correlation equalities
        let picks = grouped_block(sq) || !matches!(form, Form::Scalar);
        // A source's columns have no type, as a statement's own source's
        let over_source = |name: Option<SmartString>, source: BlockSource, columns: Vec<String>| {
            let mut schema = untyped_schema(name.as_deref().unwrap_or_default(), &columns);
            if let BlockSource::AsOf(as_of) = &source
                && let Some(at) = as_of.hidden
            {
                schema.columns[at].hidden = true;
            }
            let schema = CompactArc::new(schema);
            let scope = ScopeTable::of(name, &schema);
            (None, Some(source), schema, scope)
        };
        let (table, source, schema, scope) = match sq.table_expr.as_deref() {
            // A join runs with the block as one statement: for each call when
            // it reads an enclosing scope, else once per run
            Some(Expression::JoinSource(_)) => {
                return self.statement_block(sq, outer, parent, form, false);
            }
            // A block without FROM reads one row without columns, under no name
            None => (
                None,
                None,
                CompactArc::new(Schema::new("", Vec::new())),
                ScopeTable::unnamed(),
            ),
            Some(entry) => match self.entry_read(entry, sq.where_clause.as_deref(), outer)? {
                FromEntry::Statement => {
                    return self.statement_block(sq, outer, parent, form, false);
                }
                FromEntry::Table(table, name, schema) => {
                    let scope = ScopeTable::of_table(name, &schema, names_rowid(sq))?;
                    (Some(table), None, schema, scope)
                }
                FromEntry::Source(name, mut source, columns) => {
                    if let BlockSource::AsOf(source) = &mut source {
                        let lower: Vec<_> = columns.iter().map(|c| c.to_lowercase()).collect();
                        source.needed = needed_columns(
                            sq,
                            sq.where_clause.as_deref(),
                            lower.iter().map(String::as_str),
                        );
                    }
                    over_source(name, source, columns)
                }
            },
        };
        if volatile_alias_keys(sq, registry, Some(&scope.lower), exists) {
            return self.statement_block(sq, outer, parent, form, true);
        }
        // A star stands for its source's columns, which then count
        let starred = match form.width() {
            Some(width) => {
                let starred = star_items(&sq.columns, &scope)?.map(|columns| SelectStatement {
                    columns,
                    ..sq.clone()
                });
                block_width(starred.as_ref().unwrap_or(sq).columns.len(), width)?;
                starred
            }
            None => None,
        };
        let written = sq;
        let sq = starred.as_ref().unwrap_or(sq);
        let id = u16::try_from(self.subqueries.len())
            .map_err(|_| Error::internal("too many prepared subqueries"))?;
        self.subqueries.push(None);
        #[cfg(feature = "test-failpoints")]
        crate::executor::failpoints::block_bound();

        let mut scopes: Vec<&ScopeTable> = Vec::with_capacity(outer.len() + 1);
        scopes.push(&scope);
        scopes.extend_from_slice(outer);
        let chain = Chain { scopes: &scopes };
        let mut work = Rewritten::default();
        let mut exists_width = None;
        // The SELECT values a member is read from: one, or a row's
        let values = match form {
            // An EXISTS computes no value, but its names resolve: a grouped
            // block's are checked where it groups
            Form::Exists(_) => {
                if !grouped_block(sq) {
                    let items = Level {
                        scopes: scopes.clone(),
                        inside: scopes.len(),
                        aliases: Vec::new(),
                        check: Check::Names,
                        distinct_key: false,
                    };
                    let mut walk = StatementWalk {
                        executor: self.executor,
                        ctx: self.ctx,
                        on: &mut |reach| {
                            if let Reach::Param(Expression::Parameter(param)) = reach {
                                self.max_param = self.max_param.max(param.index);
                            }
                            Ok(None)
                        },
                        runs: false,
                        visible: Vec::new(),
                        ctes: self.ctes.clone(),
                    };
                    let mut width = 0;
                    for item in &sq.columns {
                        width += match item {
                            Expression::QualifiedStar(star) => {
                                qualified_star_in(star, &scopes)?.count()
                            }
                            Expression::Star(_) => star_width(&scope, scope.columns.len()),
                            _ => {
                                walk.expr(unaliased(item), &items)?;
                                1
                            }
                        };
                    }
                    exists_width = Some(width);
                }
                Vec::new()
            }
            Form::Scalar | Form::Members { .. } => sq
                .columns
                .iter()
                .map(|column| self.rewrite(&chain, Some(id), unaliased(column), &mut work))
                .collect::<Result<Vec<_>>>()?,
        };
        let projection = values.first().filter(|_| values.len() == 1);
        let mut reads = AliasReads::new(&sq.columns, &scope.columns);
        if !exists || (sq.order_by.is_empty() && sq.distinct_on.is_empty()) {
            // Its SELECT list bound them, or no key reads the record
            reads.bound = BoundItems::All;
        }
        let where_clause = sq.where_clause.as_deref().map(|w| reads.computed(w));
        let mut pushdown = Vec::new();
        let mut pushed_whole = true;
        // The correlation equalities apart from the rest
        let mut keys = Vec::new();
        let mut key_parts = Vec::new();
        let mut rest = Vec::new();
        if let Some(where_clause) = &where_clause {
            let mut parts = Vec::new();
            conjuncts(where_clause, &mut parts);
            for part in parts {
                let key = if picks {
                    correlation_key(&chain, part)?
                } else {
                    None
                };
                let part = self.rewrite_conjunct(&chain, id, part, &mut work)?;
                // A source's rows are asked the WHERE program: no scan takes it
                let comparison = match source {
                    Some(_) => None,
                    None => PreparedComparison::from_conjunct(&part, &schema),
                };
                match comparison {
                    Some(comparison) => pushdown.push(comparison),
                    None => pushed_whole = false,
                }
                match key.and_then(|key| Some((key, slot_compared(&part)?))) {
                    Some((key, slot)) => {
                        keys.push((key, slot));
                        key_parts.push(part);
                    }
                    None => rest.push(part),
                }
            }
        }
        let candidates = conjunction(key_parts);
        let filter = conjunction(rest);
        // A LIMIT or OFFSET chooses the rows the block answers from, by its
        // ORDER BY, whose keys read the block's row and enclosing values as
        // its WHERE does; an EXISTS needs the count alone
        let cut =
            sq.limit.is_some() || sq.offset.is_some() || (!sq.distinct_on.is_empty() && !exists);
        let chooses = cut && !exists;
        let item = projection.and(sq.columns.first());
        let (mut order_keys, mut bound_only) = (Vec::new(), Vec::new());
        // For each of a row's values, the key that sorts by it, whose value
        // the member reads
        let mut row_keys = vec![None; if values.len() > 1 { values.len() } else { 0 }];
        let mut repeats = Vec::new();
        match exists_width {
            Some(width) => check_block_position_width(sq, width)?,
            None => check_block_positions(sq, star_width(&scope, scope.columns.len()))?,
        }
        for ob in &sq.order_by {
            // A key naming one of a row's values, by its alias, its position or
            // as written, sorts by that value as a single item's does
            if !row_keys.is_empty() && chooses {
                let named = match &ob.expression {
                    Expression::Identifier(name) if order_by_names_an_alias(&ob.expression, sq) => {
                        sq.columns.iter().position(|column| {
                            matches!(column, Expression::Aliased(a)
                                if a.alias.value_lower == name.value_lower)
                        })
                    }
                    Expression::IntegerLiteral(position) => usize::try_from(position.value - 1)
                        .ok()
                        .filter(|&at| at < values.len()),
                    key if !mentions_subquery(key) => self
                        .trial_rewrite(&chain, id, key, &work.outer)
                        .ok()
                        .and_then(|key| {
                            values
                                .iter()
                                .position(|value| ExprKey::exact(value) == ExprKey::exact(&key))
                        }),
                    _ => None,
                };
                if let Some(at) = named {
                    // A value named again sorts by the value its first key computed
                    let key = match row_keys[at] {
                        Some(first) => {
                            repeats.push((order_keys.len(), first));
                            None
                        }
                        None => {
                            row_keys[at] = Some(order_keys.len());
                            Some(values[at].clone())
                        }
                    };
                    order_keys.push((key, ob.ascending, ob.nulls_first));
                    continue;
                }
            }
            // A bare alias, or the position of the one item, sorts by its value
            let alias = item.is_some()
                && (order_by_names_an_alias(&ob.expression, sq)
                    || matches!(ob.expression, Expression::IntegerLiteral(_)));
            match (alias, chooses) {
                (true, true) => order_keys.push((None, ob.ascending, ob.nulls_first)),
                (false, true) => {
                    let key = with_aliases(&ob.expression, &sq.columns, &scope.columns);
                    // So does the item as written over the columns it binds,
                    // matched before an alias in it is read as its item
                    let same = !mentions_subquery(&ob.expression)
                        && projection.as_ref().is_some_and(|item| {
                            self.trial_rewrite(&chain, id, &ob.expression, &work.outer)
                                .is_ok_and(|key| ExprKey::exact(item) == ExprKey::exact(&key))
                        });
                    let key = match same {
                        true => None,
                        false => Some(self.rewrite(&chain, Some(id), &key, &mut work)?),
                    };
                    order_keys.push((key, ob.ascending, ob.nulls_first));
                }
                // A key that chooses no row is still bound, as any ORDER BY is
                (false, false) => {
                    let mut selects = |block: &SelectStatement| self.block_selects(block, &scopes);
                    let key = reads.checked(&ob.expression, &mut selects)?;
                    bound_only.push(self.trial_rewrite(&chain, id, &key, &work.outer)?);
                }
                (true, false) => {}
            }
        }
        let mut distinct_keys = Vec::new();
        for key in &sq.distinct_on {
            // A bare alias reads its item, as an ORDER BY key does
            let item = match key {
                Expression::Identifier(id) if order_by_names_an_alias(key, sq) => {
                    sq.columns.iter().find_map(|item| match item {
                        Expression::Aliased(a) if a.alias.value_lower == id.value_lower => {
                            Some(&*a.expression)
                        }
                        _ => None,
                    })
                }
                _ => None,
            };
            if cut {
                let key = match item {
                    Some(item) => std::borrow::Cow::Borrowed(item),
                    None => with_aliases(key, &sq.columns, &scope.columns),
                };
                distinct_keys.push(self.rewrite(&chain, Some(id), &key, &mut work)?);
            } else {
                let mut selects = |block: &SelectStatement| self.block_selects(block, &scopes);
                let key = match item {
                    Some(item) => std::borrow::Cow::Owned(reads.bound.read(item, &mut selects)?),
                    None => reads.checked(key, &mut selects)?,
                };
                bound_only.push(self.trial_rewrite(&chain, id, &key, &work.outer)?);
            }
        }
        for count in sq.limit.iter().chain(&sq.offset) {
            self.note_params(count);
        }
        let grouped = if grouped_block(sq) {
            let exists = matches!(form, Form::Exists(_));
            Some(self.grouping(&chain, id, sq, &values, exists, &mut work)?)
        } else {
            None
        };

        let mut read_as = KeyMap::default();
        for expr in candidates.iter().chain(&filter) {
            compare_as_scan(expr, &schema, &mut read_as);
        }
        let own = CompileContext::bound(registry)
            .with_prepared_subqueries()
            .with_read_as(&read_as);
        let compile = |expr: &Option<Expression>| match expr {
            Some(expr) => compile_with(&own, expr).map(Some),
            None => Ok(None),
        };
        // The first SELECT value's program, and a row's others
        let projection_programs = || -> Result<(SharedProgram, Vec<SharedProgram>)> {
            let mut programs = match grouped.as_ref().filter(|g| !g.projection.is_empty()) {
                Some(grouped) => grouped.projection.clone(),
                None => values
                    .iter()
                    .map(|value| compile_with(&own, value))
                    .collect::<Result<Vec<_>>>()?,
            };
            if programs.is_empty() {
                return Err(Error::internal(
                    "a prepared subquery without a SELECT expression",
                ));
            }
            let first = programs.remove(0);
            Ok((first, programs))
        };
        let (identity, signature, keyed_test) = block_identity(written, form);
        let mut others = SmallVec::new();
        for expr in values.iter().chain(&filter) {
            slots_read(expr, &mut others);
        }
        if let Some(grouped) = &grouped {
            others.extend(grouped.reads.iter().copied());
        }
        // A keyed set holds every row of a key, which a LIMIT or OFFSET cuts
        let keyed = (keyed_test
            && grouped.is_none()
            && !cut
            && self.keyed(&chain, &keys, &work, sq, &others))
        .then(|| keyed_plan(&chain, &keys, filter.as_ref(), &schema));
        let kept = Kept {
            identity_key: ExprKey::exact(&identity),
            identity: Arc::new(identity),
            scopes: scope_signature(signature, outer),
            tables: table.iter().cloned().collect(),
            reads_source: source.is_some(),
            params: None,
            keyed,
        };
        let answer = match form {
            Form::Scalar => Answer::Value(projection_programs()?.0, kept),
            Form::Members { read_as, test, .. } => {
                let (projection, rest) = projection_programs()?;
                Answer::Members(
                    kept,
                    Members {
                        projection,
                        rest,
                        read_as,
                        test,
                    },
                )
            }
            Form::Exists(_) => Answer::Exists(kept),
        };
        let mut reads = SmallVec::new();
        let counts = sq.limit.iter().chain(&sq.offset).map(|count| &**count);
        for expr in values
            .iter()
            .chain(&candidates)
            .chain(&filter)
            .chain(order_keys.iter().filter_map(|(key, ..)| key.as_ref()))
            .chain(&distinct_keys)
            .chain(counts)
        {
            slots_read(expr, &mut reads);
            work.draws |= volatile(expr, registry);
        }
        // A source's rows, or a table function's arguments, are read once per
        // run, so a draw in one is no call's. A cut function's filter may narrow
        // its arguments, and then each call makes its own rows
        if let Some(BlockSource::Function(function, ..)) = &source {
            work.draws |= cut
                && (candidates.is_some() || filter.is_some())
                && registry.table_volatility(&function.function.value) == Volatility::PerCall;
        }
        let grouping = match grouped {
            Some(Grouped {
                mut grouping,
                reads: grouping_reads,
                counts_rows,
                ..
            }) => {
                for slot in grouping_reads {
                    if !reads.contains(&slot) {
                        reads.push(slot);
                    }
                }
                let one_equality = matches!(
                    (pushdown.as_slice(), pushed_whole),
                    ([equality], true) if equality.operator == Operator::Eq
                );
                if counts_rows && one_equality && table.is_some() && source.is_none() {
                    grouping.read = CallRead::CountByIndex;
                }
                // A key's groups are read once per run, an extra argument per call
                if grouping.extra.is_empty() && self.keyed(&chain, &keys, &work, sq, &others) {
                    grouping.keyed = Some(keyed_plan(&chain, &keys, filter.as_ref(), &schema));
                }
                Some(Box::new(grouping))
            }
            None => None,
        };
        let function_filter = (cut && matches!(source, Some(BlockSource::Function(..))))
            .then(|| conjunction(candidates.iter().chain(&filter).cloned().collect()))
            .flatten()
            .map(Box::new);
        let candidates = compile(&candidates)?;
        for key in &bound_only {
            compile_with(&own, key)?;
        }
        let order = match cut {
            true => {
                let count = |count: &Option<Box<Expression>>| {
                    count.as_deref().map(|c| compile_with(&own, c)).transpose()
                };
                Some(Box::new(BlockOrder {
                    function_filter,
                    item: match row_keys.is_empty() {
                        true => order_keys.iter().position(|(key, ..)| key.is_none()),
                        false => None,
                    },
                    values: row_keys,
                    repeats,
                    keys: order_keys
                        .iter()
                        .map(|(key, ascending, nulls)| {
                            let key = key.as_ref().map(|key| compile_with(&own, key));
                            key.transpose().map(|p| (p, *ascending, *nulls))
                        })
                        .collect::<Result<Vec<_>>>()?,
                    distinct: distinct_keys
                        .iter()
                        .map(|key| compile_with(&own, key))
                        .collect::<Result<Vec<_>>>()?,
                    limit: count(&sq.limit)?,
                    offset: count(&sq.offset)?,
                    column: match (order_keys.as_slice(), &distinct_keys[..]) {
                        ([(key, ..)], []) if table.is_some() && source.is_none() => {
                            key.as_ref().or(projection).and_then(bound_column)
                        }
                        _ => None,
                    },
                }))
            }
            false => None,
        };
        let mut rest = Vec::new();
        if let (true, Some(filter)) = (picks, &filter) {
            let mut parts = Vec::new();
            conjuncts(filter, &mut parts);
            for part in parts {
                let mut slots = SmallVec::new();
                slots_read(part, &mut slots);
                rest.push((compile_with(&own, part)?, slots));
            }
        }
        let filter = compile(&filter)?;
        let (holes, hole_exprs, hole_written) = self.compiled_holes(outer, parent, &work)?;
        let correlated = work.reads_parent || !work.delegated.is_empty();
        let mut grouping = grouping;
        let runs = match (correlated, parent) {
            (false, _) => BlockRuns::Once,
            (true, Some(_)) if holes.is_empty() && !work.draws => BlockRuns::PerParentRow,
            (true, _) => BlockRuns::PerCall,
        };
        if let Some(grouping) = grouping.as_mut() {
            // Without FROM it groups its one row here, as its correlated form does
            if table.is_some()
                && !correlated
                && !sq.where_clause.as_deref().is_some_and(mentions_subquery)
            {
                grouping.statement = Some(Box::new(StatementRun {
                    statement: match &starred {
                        Some(starred) => named_star_columns(starred, &scope),
                        None => written.clone(),
                    },
                    classification: std::sync::OnceLock::new(),
                    compiled: NestedPlan::default(),
                }));
            }
        }
        self.subqueries[id as usize] = Some(PreparedSubquery {
            draws: work.draws,
            table,
            source,
            // Every column its rows hold, a hidden one too: its names may read it
            column_indices: (0..scope.columns.len() - usize::from(scope.widens())).collect(),
            widen: scope.widens(),
            schema: CompactArc::clone(&schema),
            point: schema.pk_column_index().and_then(|pk| {
                pushdown
                    .iter()
                    .position(|c| c.operator == Operator::Eq && c.index == pk)
            }),
            pushdown,
            pushed_whole,
            candidates,
            filter,
            rest,
            reads,
            answer,
            grouping,
            order,
            parent,
            runs,
            holes,
            hole_exprs,
            hole_written,
        });
        Ok((id, work.delegated, work.reads_parent))
    }

    /// The grouping of the block `sq` whose chain is `chain`: its GROUP BY
    /// items, HAVING and calls rewritten as its other expressions are, and
    /// its SELECT expression `projection` compiled over the slot rows. A
    /// column of the block read outside a call and no item is an error,
    /// as on the general path; `exists` checks the list an EXISTS never reads
    fn grouping(
        &mut self,
        chain: &Chain<'_>,
        id: u16,
        sq: &SelectStatement,
        projection: &[Expression],
        exists: bool,
        work: &mut Rewritten,
    ) -> Result<Grouped> {
        let executor = self.executor;
        let registry = global_registry();
        let scope = chain.scopes[0];
        let bound = group_by_expressions(executor, sq, &scope.columns)?;
        let mut items = Vec::with_capacity(bound.len());
        for (expr, written) in bound.into_iter().zip(grouping_items(sq)) {
            // It binds where the resolver took another alias or a scope holds it
            let binds = &expr != written || matches!(chain.resolve(written), Ok(Some(_)));
            if aggregate_alias_key(Some(written), &sq.columns, binds) {
                return Err(aggregate_group_key());
            }
            items.push(self.rewrite(chain, Some(id), &expr, work)?);
        }
        let having = match sq.having.as_deref() {
            Some(having) => {
                let having = grouped_having(executor, sq, having)?;
                Some(self.rewrite(chain, Some(id), &having, work)?)
            }
            None => None,
        };

        let item_keys: KeySet<ExprKey> = items.iter().map(ExprKey::of).collect();
        let mut unread = Rewritten {
            outer: work.outer.clone(),
            blocks: work.blocks.clone(),
            ..Rewritten::default()
        };
        let mut listed = Vec::new();
        if exists {
            for column in &sq.columns {
                if !matches!(column, Expression::Star(_) | Expression::QualifiedStar(_)) {
                    listed.push(self.rewrite(chain, Some(id), unaliased(column), &mut unread)?);
                }
            }
        }
        for expr in projection.iter().chain(&having).chain(&listed) {
            if let Some(at) = ungrouped(expr, &item_keys) {
                let name = match scope.tables.len() > 1 || scope.columns[at].starts_with(RESOLVED) {
                    true => scope.spelled(at),
                    false => scope.columns[at].clone(),
                };
                return Err(ungrouped_column(&name));
            }
        }

        let calls_of = SelectStatement {
            param_count: 0,
            token: sq.token.clone(),
            distinct: false,
            distinct_on: Vec::new(),
            columns: projection.to_vec(),
            with: None,
            table_expr: None,
            where_clause: None,
            group_by: GroupByClause::default(),
            having: having.clone().map(Box::new),
            window_defs: Vec::new(),
            order_by: Vec::new(),
            limit: None,
            offset: None,
            set_operations: Vec::new(),
            prepared: None,
        };
        let mut aggregations = executor.parse_block_aggregations(&calls_of)?;
        // A call whose argument is one bound column reads that column
        let columns = aggregations
            .iter_mut()
            .map(|agg| match agg.expression.take() {
                Some(Expression::Column(c)) => Ok(Some(c.index as usize)),
                expression if expression.is_some() || agg.column == "*" => {
                    agg.expression = expression;
                    Ok(None)
                }
                _ => Err(Error::internal("an aggregate's column outside its block")),
            })
            .collect::<Result<Vec<_>>>()?;
        let calls = aggregations
            .iter()
            .map(|agg| agg.template(registry))
            .collect::<Result<Vec<_>>>()?;
        let own = CompileContext::bound(registry);
        let inputs = CallInputs::compile_with(&aggregations, |expr| compile_with(&own, expr))?;
        let extra = aggregations
            .iter()
            .enumerate()
            .filter_map(|(at, agg)| Some((at, agg.extra_exprs.as_deref()?)))
            .map(|(at, args)| {
                let programs = args.iter().map(|arg| compile_with(&own, arg));
                Ok((at, programs.collect::<Result<Vec<_>>>()?))
            })
            .collect::<Result<Vec<_>>>()?;

        let slot = |i: usize| {
            u16::try_from(i).map_err(|_| Error::internal("too many grouped values in a block"))
        };
        let mut slots = KeyMap::default();
        for (i, item) in items.iter().enumerate() {
            slots.entry(ExprKey::of(item)).or_insert(slot(i)?);
        }
        for (i, agg) in aggregations.iter().enumerate() {
            slots.entry(agg.key).or_insert(slot(items.len() + i)?);
        }
        // A group's values are read by identity alone: no column is in reach
        let mut over_slots = CompileContext::new(&[], registry).with_expression_aliases(slots);
        if super::aggregation::has_group_by(sq) {
            over_slots = over_slots.over_groups();
        }
        let projection = projection
            .iter()
            .map(|expr| compile_with(&over_slots, expr))
            .collect::<Result<Vec<_>>>()?;
        let having_program = having
            .as_ref()
            .map(|expr| compile_with(&over_slots, expr))
            .transpose()?;

        let mut reads = SmallVec::new();
        for expr in items.iter().chain(&having) {
            slots_read(expr, &mut reads);
            work.draws |= volatile(expr, registry);
        }
        let items = items
            .iter()
            .map(|item| {
                Ok(match bound_column(item) {
                    Some(column) => Hole::Column(column),
                    None => Hole::Program(compile_with(&own, item)?),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        // Every call a bare COUNT(*): a FILTER or DISTINCT reads its rows
        let counts_rows = items.is_empty()
            && !calls.is_empty()
            && aggregations
                .iter()
                .all(|agg| agg.answered_with(Modifiers::NONE))
            && calls
                .iter()
                .all(|call| matches!(call.instance(), CompiledAggregate::CountStar { .. }));
        Ok(Grouped {
            grouping: Grouping {
                aggregations,
                calls,
                inputs,
                columns,
                items,
                having: having_program,
                extra,
                keyed: None,
                statement: None,
                read: CallRead::Rows,
            },
            projection,
            reads,
            counts_rows,
        })
    }

    /// Whether an EXISTS block whose correlation equalities are `keys`
    /// answers by a keyed set as its probe does: it reads its parent through
    /// them alone, holds nothing volatile, and each key's two columns are of
    /// one type whose equality is its hash's. No expression but the keys
    /// reads a key's slot: `others` holds the slots the rest reads
    fn keyed(
        &self,
        chain: &Chain<'_>,
        keys: &[((usize, usize, usize), usize)],
        work: &Rewritten,
        block: &SelectStatement,
        others: &[usize],
    ) -> bool {
        let key_slot = |slot: usize| keys.iter().any(|(_, key)| *key == slot);
        !keys.is_empty()
            && keys.iter().all(|(_, slot)| !others.contains(slot))
            // A row id slot is no column a keyed set reads its keys from
            && keys.iter().all(|((own, ..), _)| !chain.scopes[0].is_slot(*own))
            && work.delegated.is_empty()
            && keys.iter().all(|((own, depth, index), _)| {
                let own = chain.scopes[0].types[*own];
                let parent = chain.scopes[1].types[*index];
                *depth == 1
                    && (own == parent || parent == DataType::Null)
                    && matches!(
                        own,
                        DataType::Integer
                            | DataType::Text
                            | DataType::Boolean
                            | DataType::Timestamp
                    )
            })
            && work
                .holes
                .iter()
                .all(|(slot, hole)| key_slot(*slot) || !reads_row_column(hole))
            && !statement_draws_per_call(block, global_registry())
    }
}

/// What preparing a block's grouping gives: the grouping, its SELECT
/// expression over the slot rows, and the slots its items and HAVING read
pub(super) struct Grouped {
    grouping: Grouping,
    /// Each SELECT value over a slot row
    projection: Vec<SharedProgram>,
    reads: SmallVec<[usize; 2]>,
    /// One group whose every call counts rows, which an index can answer
    counts_rows: bool,
}

/// The block's own column that `expr` reads outside every aggregate call
/// and every GROUP BY item, keyed by `items`
fn ungrouped(expr: &Expression, items: &KeySet<ExprKey>) -> Option<usize> {
    if items.contains(&ExprKey::of(expr)) {
        return None;
    }
    match expr {
        Expression::FunctionCall(call) if is_aggregate_function(&call.function) => None,
        Expression::Column(c) => Some(c.index as usize),
        other => {
            let mut found = None;
            let _ = for_each_child(other, &mut |child| {
                if found.is_none() {
                    found = ungrouped(child, items);
                }
                Ok(())
            });
            found
        }
    }
}

/// The keyed plan of a block whose correlation equalities are `keys`, the
/// rest of its WHERE being `filter`, its parent scope the chain's second
fn keyed_plan(
    chain: &Chain<'_>,
    keys: &[((usize, usize, usize), usize)],
    filter: Option<&Expression>,
    schema: &Schema,
) -> KeyedPlan {
    let mut pushdown = Vec::new();
    let mut pushed_whole = true;
    let mut parts = Vec::new();
    if let Some(filter) = filter {
        conjuncts(filter, &mut parts);
    }
    for part in &parts {
        match PreparedComparison::from_conjunct(part, schema) {
            Some(comparison) => pushdown.push(comparison),
            None => pushed_whole = false,
        }
    }
    KeyedPlan {
        keys: keys
            .iter()
            .map(|((own, _, parent), slot)| (*own, *slot, *parent))
            .collect(),
        pushdown,
        pushed_whole,
        checked: keys
            .iter()
            .any(|((_, _, parent), _)| chain.scopes[1].types[*parent] == DataType::Null),
    }
}

/// `own column = enclosing column` as the own column, the enclosing
/// scope's depth and that scope's column, when `conjunct` is one
fn correlation_key(
    chain: &Chain<'_>,
    conjunct: &Expression,
) -> Result<Option<(usize, usize, usize)>> {
    let Expression::Infix(infix) = conjunct else {
        return Ok(None);
    };
    if infix.op_type != InfixOperator::Equal {
        return Ok(None);
    }
    Ok(
        match (chain.resolve(&infix.left)?, chain.resolve(&infix.right)?) {
            (Some((0, own)), Some((depth, index))) | (Some((depth, index)), Some((0, own)))
                if depth > 0 =>
            {
                Some((own, depth, index))
            }
            _ => None,
        },
    )
}

impl Builder<'_> {
    /// The WHERE of the statement whose row is `chain`'s first scope, over
    /// `schema`: each conjunct rewritten, the ones a scan takes, and the
    /// EXISTS and IN tests whose keys may name its rows
    pub(super) fn statement_where(
        &mut self,
        chain: &Chain<'_>,
        schema: &Schema,
        where_clause: &Expression,
        work: &mut Rewritten,
        run_slots: &mut Vec<(usize, Expression)>,
    ) -> Result<WhereParts> {
        let mut parts = Vec::new();
        conjuncts(where_clause, &mut parts);
        let mut rewritten: Vec<(Expression, bool)> = Vec::with_capacity(parts.len());
        let mut set_tests = Vec::new();
        let mut left_out = Vec::new();
        for (at, part) in parts.into_iter().enumerate() {
            let part = self.statement_conjunct(chain, part, false, work, run_slots)?;
            let scanned = !mentions_subquery(&part)
                && !needs_folding(&part)
                && scans_whole(&part, schema)
                && match filter_takes(&part, schema, left_out.is_empty()) {
                    Some(taken) => {
                        if !taken {
                            left_out.push(at);
                        }
                        taken
                    }
                    // The filter's AND orders this one after those it left out
                    None => {
                        for i in left_out.drain(..) {
                            rewritten[i].1 = true;
                        }
                        true
                    }
                };
            let set_test = match &part {
                Expression::Exists(mark) => Some((&mark.subquery, false, None)),
                Expression::Prefix(prefix) if prefix.op_type == PrefixOperator::Not => {
                    match prefix.right.as_ref() {
                        Expression::Exists(mark) => Some((&mark.subquery, true, None)),
                        _ => None,
                    }
                }
                Expression::In(in_expr) => match (&*in_expr.right, bound_column(&in_expr.left)) {
                    (Expression::ScalarSubquery(mark), Some(column)) => {
                        Some((&mark.subquery, in_expr.not, Some(column)))
                    }
                    _ => None,
                },
                Expression::AllAny(all_any) => bound_column(&all_any.left)
                    .map(|column| (&all_any.subquery, false, Some(column))),
                _ => None,
            };
            if let Some((mark, negated, column)) = set_test {
                set_tests.extend(mark.prepared.map(|id| (id, negated, column, at)));
            }
            rewritten.push((part, scanned));
        }
        let conjuncts = rewritten.len();
        let pushed_count = rewritten.iter().filter(|&&(_, pushed)| pushed).count();
        // The conjuncts the `kept` test keeps; TRUE for none
        let rest = |kept: &dyn Fn(usize, bool) -> bool| {
            let parts = rewritten
                .iter()
                .enumerate()
                .filter(|&(i, &(_, pushed))| kept(i, pushed))
                .map(|(_, (part, _))| part.clone())
                .collect();
            conjunction(parts).unwrap_or_else(true_literal)
        };
        let scanned = match pushed_count {
            0 => None,
            n if n == conjuncts => None,
            _ => Some(rest(&|_, pushed| !pushed)),
        };
        let narrowed = set_tests
            .iter()
            .map(|&(.., at)| {
                let scanned = (pushed_count > 0).then(|| rest(&|i, pushed| i != at && !pushed));
                (rest(&|i, _| i != at), scanned)
            })
            .collect();
        // The first primary key equality, else every equality; a primary key
        // read leaves the others unread
        let pk = match schema.primary_key_indices() {
            [pk] => Some(*pk),
            _ => None,
        };
        let mut point = None;
        let mut equalities = Vec::new();
        for (at, (part, _)) in rewritten.iter().enumerate() {
            let Some(key) = PreparedComparison::from_conjunct(part, schema)
                .filter(|key| key.operator == Operator::Eq)
            else {
                continue;
            };
            if pk.is_some_and(|pk| key.equates(pk)) {
                point = Some((key, (conjuncts > 1).then(|| rest(&|i, _| i != at))));
                equalities = Vec::new();
                break;
            }
            equalities.push(key);
        }
        // A table without a primary key reads its rows by the ids its slot names
        let ids = schema
            .rowid_column()
            .is_none()
            .then(|| {
                let slot = schema.columns.len();
                rewritten.iter().find_map(|(part, _)| slot_keys(part, slot))
            })
            .flatten();
        // A WHERE pushed whole is its own pushdown: the clause stands for it
        let pushed = (pushed_count < conjuncts).then(|| {
            rewritten
                .iter()
                .filter(|&&(_, pushed)| pushed)
                .map(|(part, _)| part.clone())
                .collect()
        });
        let clause = conjunction(rewritten.into_iter().map(|(part, _)| part).collect())
            .ok_or_else(|| Error::internal("a prepared statement without WHERE"))?;
        Ok(WhereParts {
            clause,
            pushed,
            scanned,
            narrowed,
            set_tests,
            point,
            equalities,
            ids,
            conjuncts,
        })
    }

    /// Whether `conjunct`, a condition on the one table of `chain` over
    /// `schema`, binds to what a run reads before the table's first row: its
    /// blocks uncorrelated, read once for their values or sets. Tried as the
    /// WHERE prepares it, and given back
    pub(super) fn binds_before_rows(
        &mut self,
        chain: &Chain<'_>,
        schema: &Schema,
        conjunct: &Expression,
    ) -> Result<bool> {
        let (next_slot, blocks) = (self.next_slot, self.subqueries.len());
        let parts = self.statement_where(
            chain,
            schema,
            conjunct,
            &mut Rewritten::default(),
            &mut Vec::new(),
        );
        let binds = parts.map(|parts| !asks_per_row(&parts.clause, &self.subqueries));
        self.next_slot = next_slot;
        self.where_slots.retain(|slot| *slot < next_slot);
        self.subqueries.truncate(blocks);
        binds
    }

    /// A top-level conjunct of the statement's WHERE, or with `nested` a
    /// test under one. The value a column is compared with becomes a run
    /// slot when it reads no row, so the scan can take the comparison; at
    /// the top it may read uncorrelated subqueries
    fn statement_conjunct(
        &mut self,
        chain: &Chain<'_>,
        conjunct: &Expression,
        nested: bool,
        work: &mut Rewritten,
        run_slots: &mut Vec<(usize, Expression)>,
    ) -> Result<Expression> {
        let is_column = |expr: &Expression| -> Result<bool> {
            Ok(matches!(chain.resolve(expr)?, Some((0, _))))
        };
        let infix = match conjunct {
            // The tests under an OR, and the conjunctions under it, take
            // their values as a top-level test does
            Expression::Infix(infix)
                if matches!(infix.op_type, InfixOperator::And | InfixOperator::Or) =>
            {
                let left = self.statement_conjunct(chain, &infix.left, true, work, run_slots)?;
                let right = self.statement_conjunct(chain, &infix.right, true, work, run_slots)?;
                return Ok(Expression::Infix(InfixExpression {
                    token: infix.token.clone(),
                    left: Box::new(left),
                    operator: infix.operator.clone(),
                    op_type: infix.op_type,
                    right: Box::new(right),
                }));
            }
            Expression::Infix(infix) if is_comparison(infix.op_type) => infix,
            // A list's members and a range's bounds are values as a
            // comparison's is
            Expression::In(list) if !list.not && is_column(&list.left)? => {
                let members = match list.right.as_ref() {
                    Expression::List(l) => &l.elements,
                    Expression::ExpressionList(l) => &l.expressions,
                    _ => return self.rewrite(chain, None, conjunct, work),
                };
                let mut values = Vec::with_capacity(members.len());
                for member in members {
                    values.push(self.conjunct_value(chain, member, nested, work, run_slots)?);
                }
                let right = match list.right.as_ref() {
                    Expression::List(l) => Expression::List(Box::new(ListExpression {
                        token: l.token.clone(),
                        elements: values,
                    })),
                    _ => Expression::ExpressionList(Box::new(ExpressionList {
                        token: list.token.clone(),
                        expressions: values,
                    })),
                };
                return Ok(Expression::In(InExpression {
                    token: list.token.clone(),
                    left: Box::new(self.rewrite(chain, None, &list.left, work)?),
                    right: Box::new(right),
                    not: false,
                }));
            }
            Expression::Between(between) if is_column(&between.expr)? => {
                return Ok(Expression::Between(BetweenExpression {
                    token: between.token.clone(),
                    expr: Box::new(self.rewrite(chain, None, &between.expr, work)?),
                    lower: Box::new(self.conjunct_value(
                        chain,
                        &between.lower,
                        nested,
                        work,
                        run_slots,
                    )?),
                    upper: Box::new(self.conjunct_value(
                        chain,
                        &between.upper,
                        nested,
                        work,
                        run_slots,
                    )?),
                    not: between.not,
                }));
            }
            _ => return self.rewrite(chain, None, conjunct, work),
        };
        let column_left = is_column(&infix.left)?;
        let column_right = is_column(&infix.right)?;
        let value = match (column_left, column_right) {
            (true, false) => &infix.right,
            (false, true) => &infix.left,
            _ => return self.rewrite(chain, None, conjunct, work),
        };
        let value = self.conjunct_value(chain, value, nested, work, run_slots)?;
        let column = if column_left {
            &infix.left
        } else {
            &infix.right
        };
        let column = self.rewrite(chain, None, column, work)?;
        let (left, right) = if column_left {
            (column, value)
        } else {
            (value, column)
        };
        Ok(Expression::Infix(InfixExpression {
            token: infix.token.clone(),
            left: Box::new(left),
            operator: infix.operator.clone(),
            op_type: infix.op_type,
            right: Box::new(right),
        }))
    }

    /// A value a conjunct tests its column against, rewritten: one that
    /// reads no row, is more than a literal and is not volatile is a run
    /// slot, computed once per run so the scan can take it, its error raised
    /// where a row reads it. A `nested` value's block stays in the row's
    /// program, run only for a row that needs it
    fn conjunct_value(
        &mut self,
        chain: &Chain<'_>,
        value: &Expression,
        nested: bool,
        work: &mut Rewritten,
        run_slots: &mut Vec<(usize, Expression)>,
    ) -> Result<Expression> {
        let mut value_work = Rewritten::default();
        let rewritten = self.rewrite(chain, None, value, &mut value_work)?;
        if !value_work.reads_row
            && !is_leaf(value)
            && !volatile(value, global_registry())
            && !(nested && mentions_subquery(value))
        {
            let slot = self.slot();
            self.where_slots.push(slot);
            run_slots.push((slot, rewritten));
            return Ok(written_slot(slot, value));
        }
        work.reads_row |= value_work.reads_row;
        Ok(rewritten)
    }
}
