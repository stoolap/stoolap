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

/// One output column: read from the row, or computed by a program
#[derive(Debug)]
pub(super) enum Output {
    Column(usize),
    Program(Computed),
    /// A SELECT item holding subqueries, which the blocks answer
    Block(Computed),
    /// An ORDER BY or DISTINCT ON key, NULL where it fails, as on the general path
    Key(Computed),
    /// A key that reads SELECT aliases from the projected row, as its second
    /// row, and the positions of the items it reads
    AliasKey(Computed, SmallVec<[usize; 2]>),
    /// A key that is the SELECT item at this position, read from it
    Copy(usize),
}

/// A computed output's program, the item it reads as before a run binds
/// it, and its place among the outputs a run binds, when a run binds it
#[derive(Debug)]
pub(super) struct Computed {
    program: SharedProgram,
    pub(super) item: Item,
    slot: Option<usize>,
}

impl Computed {
    fn new(program: SharedProgram) -> Self {
        let item = Item::of(CompactArc::clone(&program));
        Self {
            program,
            item,
            slot: None,
        }
    }

    /// Whether a run binds `program`: binding its parameters may change it,
    /// or it asks a block
    fn binds(program: &SharedProgram) -> bool {
        program.binds_params()
            || program.ops().iter().any(|op| {
                matches!(
                    op,
                    Op::ExecScalarSubquery(_)
                        | Op::ExecExists(_)
                        | Op::ExecInSubquery(_)
                        | Op::ExecQuantified(..)
                )
            })
    }
}

/// The SELECT list, then the columns and expressions ORDER BY appends for the sort
#[derive(Debug)]
pub(crate) struct PreparedProjection {
    pub(super) outputs: Vec<Output>,
    /// The outputs are the row's columns in order: each row is its own projection
    pub(super) whole_row: bool,
    /// The row's columns the outputs are, when every output is one
    pub(super) columns: Option<Vec<usize>>,
    /// How many outputs' programs load a parameter or ask a block, which a
    /// run may bind them to
    slots: usize,
    /// Whether a key reads SELECT aliases from the projected row
    alias_keys: bool,
    /// The shared projection of every output, built by the first run when
    /// no output binds to a run
    held: std::sync::OnceLock<Option<Projection>>,
}

impl PreparedProjection {
    /// The SELECT list over `chain`'s one table and what ORDER BY and
    /// DISTINCT ON append, with the names and the sources of the appended
    /// columns. `select` and `keys` hold each SELECT item and key holding
    /// subqueries as the blocks rewrote it, which compiles in its place
    pub(super) fn prepare(
        executor: &Executor,
        stmt: &SelectStatement,
        chain: &Chain<'_>,
        select: &[Option<Expression>],
        keys: KeyReads<'_>,
    ) -> Result<(Self, Vec<String>, Vec<ColumnSource>)> {
        let scope = chain.scopes[0];
        let columns: &[String] = &scope.columns;
        let mut select_exprs = Vec::with_capacity(stmt.columns.len());
        // The column each item of a `*` is, by position: names may repeat
        let mut star_columns: Vec<Option<usize>> = Vec::with_capacity(stmt.columns.len());
        // Each item's rewritten form, by its position in `select_exprs`
        let mut item_rewritten: Vec<Option<&Expression>> = Vec::with_capacity(stmt.columns.len());
        // A `*` item is read by position, under its column's name, by which
        // an ORDER BY key finds it selected
        let star_item = |i: usize| Expression::Identifier(ident(&columns[i], &scope.lower[i]));
        let shown = scope.shown(0..columns.len());
        for (column, rewritten) in stmt.columns.iter().zip(select) {
            match column {
                Expression::Star(_) => {
                    select_exprs.extend(shown.iter().copied().map(star_item));
                    star_columns.extend(shown.iter().copied().map(Some));
                    item_rewritten.extend(shown.iter().map(|_| None));
                }
                Expression::QualifiedStar(star) => {
                    if scope.tables[0].0.as_deref() != Some(star.qualifier.to_lowercase().as_str())
                    {
                        return Err(Error::invalid_argument(unknown_qualifier(&star.qualifier)));
                    }
                    select_exprs.extend(shown.iter().copied().map(star_item));
                    star_columns.extend(shown.iter().copied().map(Some));
                    item_rewritten.extend(shown.iter().map(|_| None));
                }
                other => {
                    check_names(chain, unaliased(other), &[])?;
                    select_exprs.push(other.clone());
                    star_columns.push(None);
                    item_rewritten.push(rewritten.as_ref());
                }
            }
        }
        check_key_names(stmt, chain, columns)?;
        let items = SelectItems {
            exprs: select_exprs,
            stars: star_columns,
            rewritten: item_rewritten,
        };
        let sort = (&stmt.order_by[..], &stmt.distinct_on[..]);
        Self::build(executor, stmt, chain, items, sort, columns, keys)
    }

    /// The SELECT list over a join's rows of `all_columns`, as clauses name
    /// them and as read, a star showing the columns at `shown`, and, unless
    /// the join sorted them already, what ORDER BY and DISTINCT ON append;
    /// an item or key holding subqueries compiles as `blocks` rewrote it
    pub(crate) fn prepare_joined(
        executor: &Executor,
        stmt: &SelectStatement,
        (all_columns, read): (&[String], &[String]),
        shown: &[usize],
        sorted: bool,
        blocks: &JoinBlocks,
    ) -> Result<(Self, Vec<String>, Vec<ColumnSource>)> {
        let scopes = [&blocks.scope];
        let chain = Chain { scopes: &scopes };
        check_key_names(stmt, &chain, all_columns)?;
        let mut items = SelectItems {
            exprs: Vec::with_capacity(stmt.columns.len()),
            stars: Vec::with_capacity(stmt.columns.len()),
            rewritten: Vec::with_capacity(stmt.columns.len()),
        };
        let star = |items: &mut SelectItems<'_>, i: usize| {
            let spelled = all_columns[i].as_str();
            items
                .exprs
                .push(Expression::Identifier(ident(spelled, spelled)));
            items.stars.push(Some(i));
            items.rewritten.push(None);
        };
        for (item, rewritten) in stmt.columns.iter().zip(&blocks.select) {
            match item {
                Expression::Star(_) => shown.iter().for_each(|&i| star(&mut items, i)),
                Expression::QualifiedStar(q) => {
                    for_each_qualified_star_column(read, &q.qualifier, None, |i, _| {
                        star(&mut items, i)
                    })
                }
                other => {
                    check_names(&chain, unaliased(other), &[])?;
                    items.exprs.push(other.clone());
                    items.stars.push(None);
                    items.rewritten.push(rewritten.as_ref());
                }
            }
        }
        let (keys, rewritten, key_reads): (_, [&[Option<Expression>]; 2], [&[_]; 2]) = match sorted
        {
            true => ((&[][..], &[][..]), [&[], &[]], [&[], &[]]),
            false => (
                (&stmt.order_by[..], &stmt.distinct_on[..]),
                [&blocks.order_by, &blocks.distinct_on],
                [&blocks.key_reads[0], &blocks.key_reads[1]],
            ),
        };
        let reads = KeyReads {
            rewritten,
            items: &blocks.items,
            keys: key_reads,
        };
        Self::build(executor, stmt, &chain, items, keys, all_columns, reads)
    }

    /// `items` and the columns `order_by` and `distinct_on` append over the
    /// rows of `columns`, each bound in `chain`, or compiled as the blocks
    /// rewrote it
    fn build(
        executor: &Executor,
        stmt: &SelectStatement,
        chain: &Chain<'_>,
        items: SelectItems<'_>,
        (order_by, distinct_on): (&[OrderByExpression], &[Expression]),
        columns: &[String],
        reads: KeyReads<'_>,
    ) -> Result<(Self, Vec<String>, Vec<ColumnSource>)> {
        let SelectItems {
            exprs: select_exprs,
            stars: star_columns,
            rewritten: item_rewritten,
        } = items;
        let sort_keys = || order_by.iter().map(|ob| &ob.expression).chain(distinct_on);
        // A key holding a subquery is computed into a column named after it
        let plan = executor.order_by_projection(
            &select_exprs,
            order_by,
            distinct_on,
            stmt.table_expr.as_deref(),
            columns,
            true,
        );
        let registry = global_registry();
        let bound = CompileContext::bound(registry).with_prepared_subqueries();
        // An expression bound here, or as the blocks rewrote it
        let compile = |expr: &Expression, rewritten: Option<&Expression>| match rewritten {
            Some(rewritten) => compile_with(&bound, rewritten),
            None => compile_with(&bound, &bind_own(chain, unaliased(expr), &|_| false)?),
        };
        let mut outputs = Vec::with_capacity(select_exprs.len() + plan.extra_names.len());
        for (((expr, index), star), rewritten) in select_exprs
            .iter()
            .zip(&plan.select_column_indices)
            .zip(&star_columns)
            .zip(&item_rewritten)
        {
            outputs.push(match (star.or(*index), rewritten) {
                (Some(index), _) => Output::Column(index),
                (None, Some(_)) => Output::Block(Computed::new(compile(expr, *rewritten)?)),
                (None, None) => Output::Program(Computed::new(compile(expr, None)?)),
            });
        }
        outputs.extend(plan.extra_order_indices.iter().map(|&i| Output::Column(i)));
        // Each key as the blocks rewrote it and the projected columns it
        // reads, found by the node it is
        let rewritten_key = |expr: &Expression| {
            let order_at = order_by
                .iter()
                .position(|ob| std::ptr::eq(&ob.expression, expr));
            let distinct_at = distinct_on.iter().position(|k| std::ptr::eq(k, expr));
            let read = |side: usize, at: usize| reads.keys[side].get(at).filter(|r| !r.is_empty());
            match (order_at, distinct_at) {
                (Some(at), _) => (reads.rewritten[0][at].as_ref(), read(0, at)),
                (None, Some(at)) => (reads.rewritten[1][at].as_ref(), read(1, at)),
                (None, None) => (None, None),
            }
        };
        // A key reading the projected row runs over it, as its second row
        let projected =
            CompileContext::bound_pair(registry, columns.len() as u32).with_prepared_subqueries();
        for expr in plan
            .computed_order_by
            .iter()
            .chain(&plan.computed_distinct_on)
        {
            let (rewritten, read) = rewritten_key(expr);
            if let (Some(rewritten), Some(read)) = (rewritten, read) {
                outputs.push(Output::AliasKey(
                    Computed::new(compile_with(&projected, rewritten)?),
                    read.clone(),
                ));
                continue;
            }
            // A key holding subqueries that is a SELECT item reads its value,
            // so the subqueries run once per row
            let key = ExprKey::of(expr);
            let item = mentions_subquery(expr)
                .then(|| {
                    select_exprs
                        .iter()
                        .zip(&item_rewritten)
                        .position(|(e, r)| r.is_some() && ExprKey::of(unaliased(e)) == key)
                })
                .flatten();
            outputs.push(match item {
                Some(position) => Output::Copy(position),
                None => Output::Key(Computed::new(compile(expr, rewritten)?)),
            });
        }
        // A key reading a SELECT alias reads the value the projection gave
        // it, in a column named after the key's identity, as the sort finds it
        let mut extra_names = plan.extra_names;
        let mut extra_sources = plan.extra_sources;
        // Each alias reference is bound to its position by node, not by name,
        // so no column name can meet it; a repeated alias is its last use,
        // as the general path's evaluator over the output columns reads it
        let mut positions: KeyMap<&str, u16> = KeyMap::default();
        for (i, name) in reads.items.iter().enumerate() {
            if let Some(name) = name {
                let i =
                    u16::try_from(i).map_err(|_| Error::internal("too many SELECT expressions"))?;
                positions.insert(name.as_str(), i);
            }
        }
        // A key holding a subquery reads them as its blocks were rewritten
        let keys: Vec<&Expression> = sort_keys()
            .filter(|key| {
                !is_leaf(key)
                    && !mentions_subquery(key)
                    && names_any(key, &|name| positions.contains_key(name))
            })
            .collect();
        // Each key's columns bound, its aliases left for their positions
        let is_alias = |id: &Identifier| positions.contains_key(id.value_lower.as_str());
        let bound_keys = keys
            .iter()
            .map(|key| bind_own(chain, key, &is_alias))
            .collect::<Result<Vec<_>>>()?;
        let mut bindings = KeyMap::default();
        for key in &bound_keys {
            bind_aliases(key, &positions, &mut bindings);
        }
        let alias_ctx = CompileContext::bound(registry).with_row2_bindings(&bindings);
        for (key, bound_key) in keys.into_iter().zip(&bound_keys) {
            let name = ExprKey::of(key).hidden_column_name();
            if extra_names.contains(&name) {
                continue;
            }
            let items = positions
                .iter()
                .filter(|(alias, _)| names_any(key, &|name| name == **alias))
                .map(|(_, position)| usize::from(*position))
                .collect();
            outputs.push(Output::AliasKey(
                Computed::new(compile_with(&alias_ctx, bound_key)?),
                items,
            ));
            extra_names.push(name);
            extra_sources.push(ColumnSource {
                item: None,
                input: None,
            });
        }
        let whole_row = outputs.len() == columns.len()
            && outputs
                .iter()
                .enumerate()
                .all(|(i, output)| matches!(output, Output::Column(c) if *c == i));
        let column_outputs = outputs
            .iter()
            .map(|output| match output {
                Output::Column(c) => Some(*c),
                _ => None,
            })
            .collect();
        let mut slots = 0;
        for output in &mut outputs {
            if let Output::Program(computed)
            | Output::Key(computed)
            | Output::Block(computed)
            | Output::AliasKey(computed, _) = output
                && Computed::binds(&computed.program)
            {
                computed.slot = Some(slots);
                slots += 1;
            }
        }
        let alias_keys = outputs.iter().any(|o| matches!(o, Output::AliasKey(..)));
        Ok((
            Self {
                outputs,
                whole_row,
                columns: column_outputs,
                slots,
                alias_keys,
                held: std::sync::OnceLock::new(),
            },
            extra_names,
            extra_sources,
        ))
    }

    /// Each row's output, its subqueries answered by the run's blocks
    pub(crate) fn project(&self, mut rows: RowVec, run: &PreparedRunner<'_>) -> Result<RowVec> {
        if self.whole_row {
            for (row_id, (id, _)) in rows.iter_mut().enumerate() {
                *id = row_id as i64;
            }
            return Ok(rows);
        }
        // Columns only: each row keeps them in its own storage, as the
        // general path's projection takes them
        if let Some(columns) = &self.columns {
            for (row_id, (id, row)) in rows.iter_mut().enumerate() {
                *row = std::mem::take(row).take_columns(columns);
                *id = row_id as i64;
            }
            return Ok(rows);
        }
        if rows.is_empty() {
            return Ok(rows);
        }
        let mut vm = ExprVM::new();
        let mut bound = self.unbound();
        // With no output bound to a run, every run projects alike
        let built;
        let shared = match self.slots {
            0 => self
                .held
                .get_or_init(|| self.shared(run, &mut bound, None))
                .as_ref(),
            _ => {
                built = self.shared(run, &mut bound, None);
                built.as_ref()
            }
        };
        // Each row's output takes its place
        if let Some(shared) = shared {
            for (row_id, (id, row)) in rows.iter_mut().enumerate() {
                let mut out = Row::with_capacity(shared.width());
                let exec = run.exec_over(row, &run.base);
                shared.project_into(&mut vm, &exec, &mut out)?;
                *row = out;
                *id = row_id as i64;
            }
            return Ok(rows);
        }
        for (row_id, (id, row)) in rows.iter_mut().enumerate() {
            *row = self.project_row::<false>(&mut vm, row, run, &[], &mut bound)?;
            *id = row_id as i64;
        }
        Ok(rows)
    }

    /// The outputs as the shared projection's items, bound to `run`, when
    /// each reads only its row and the run asks no block; an output `read`
    /// does not hold is NULL
    fn shared(
        &self,
        run: &PreparedRunner<'_>,
        bound: &mut OutputsBound,
        read: Option<&[usize]>,
    ) -> Option<Projection> {
        if self.alias_keys
            || !run.prepared.subqueries.is_empty()
            || !run.prepared.run_slots.is_empty()
        {
            return None;
        }
        let mut items = Vec::with_capacity(self.outputs.len());
        for (position, output) in self.outputs.iter().enumerate() {
            items.push(match output {
                Output::Column(index) => Item::Column(*index),
                Output::Program(_) if read.is_some_and(|read| !read.contains(&position)) => {
                    Item::Constant(Value::null_unknown())
                }
                Output::Program(computed) | Output::Key(computed) => {
                    Self::output_item(run, bound, computed).clone()
                }
                _ => return None,
            });
        }
        Some(Projection::of(items))
    }

    /// Whether a SELECT item is computed, which the sort can leave for later
    pub(super) fn defers(&self) -> bool {
        self.outputs
            .iter()
            .any(|o| matches!(o, Output::Program(_) | Output::Block(_)))
    }

    /// The source row's column the output at `position` holds as it is
    pub(super) fn source_column(&self, position: usize) -> Option<usize> {
        match self.outputs.get(position)? {
            Output::Column(column) => Some(*column),
            Output::Copy(item) => match self.outputs.get(*item)? {
                Output::Column(column) => Some(*column),
                _ => None,
            },
            _ => None,
        }
    }

    /// The output of the rows `order` keeps past `offset`, at most `limit`:
    /// the keys and the SELECT items they read are computed for every row,
    /// any other computed item only for a row kept, so it and its blocks
    /// are asked of the rows returned
    pub(super) fn project_first(
        &self,
        mut rows: SortInput<'_>,
        run: &PreparedRunner<'_>,
        order: Vec<(Option<usize>, bool, Option<bool>)>,
        limit: Option<usize>,
        offset: usize,
    ) -> Result<RowVec> {
        // The items the sort reads, directly, through a copying key or
        // through a key reading their aliases
        let mut read: SmallVec<[usize; 4]> = order.iter().filter_map(|(c, ..)| *c).collect();
        for output in &self.outputs {
            match output {
                Output::Copy(position) => read.push(*position),
                Output::AliasKey(_, items) => read.extend_from_slice(items),
                _ => {}
            }
        }
        let width = self.outputs.len();
        let mut vm = ExprVM::new();
        let mut top = super::result::TopN::new(
            move |a: &Row, b: &Row| Executor::compare_rows_with_indices(a, b, &order),
            limit.unwrap_or(usize::MAX),
            offset,
        );
        // A scanned row is kept only while the sort keeps its output
        let mut scanned: KeyMap<i64, Row> = KeyMap::default();
        // The storage of a row the sort does not keep holds the next row's keys
        let mut spare: Vec<Value> = Vec::new();
        let mut bound = self.unbound();
        // An item the sort does not read is left NULL
        let shared = self.shared(run, &mut bound, Some(&read));
        // Every output computed first: the sorted rows are the output, no
        // source is looked up again, and no row carries its place
        let whole = shared.is_some()
            && !self.outputs.iter().enumerate().any(|(position, output)| {
                matches!(output, Output::Program(_)) && !read.contains(&position)
            });
        let mut i = 0i64;
        let copies = !whole && matches!(rows, SortInput::Scan(..));
        run.each_row(&mut rows, &mut |id, row| {
            let values = match spare.capacity() {
                0 => Vec::with_capacity(width + 1),
                _ => {
                    spare.clear();
                    std::mem::take(&mut spare)
                }
            };
            // The row's place among the sources follows the outputs
            let out = match &shared {
                Some(shared) => {
                    let mut out = Row::from_values(values);
                    let exec = run.exec_over(row, &run.base);
                    shared.project_into(&mut vm, &exec, &mut out)?;
                    if !whole {
                        out.values_mut().push(Value::Integer(i));
                    }
                    out
                }
                None => {
                    self.project_into::<true>(&mut vm, row, run, &read, &mut bound, values, i)?
                }
            };
            i += 1;
            if !top.admits_at(&out, id) {
                spare = out.into_values();
                return Ok(());
            }
            if copies {
                scanned.insert(i - 1, row.clone());
            }
            if let Some(dropped) = top.push_at(out, id) {
                if let Some(Value::Integer(place)) = dropped.get(width) {
                    scanned.remove(place);
                }
                spare = dropped.into_values();
            }
            Ok(())
        })?;
        let sorted = top.into_rows();
        run.ctx.check_deadline()?;
        if whole {
            return Ok((0i64..).zip(sorted).collect());
        }
        let mut kept = RowVec::new();
        for mut out in sorted {
            let Some(Value::Integer(i)) = out.get(width).cloned() else {
                return Err(Error::internal("a sorted row lost its source"));
            };
            let row = match &rows {
                SortInput::Rows(rows) => rows.get(i as usize).map(|(_, row)| row),
                SortInput::Scan(..) => scanned.get(&i),
            };
            let Some(row) = row else {
                return Err(Error::internal("a sorted row lost its source"));
            };
            let exec = run.exec_over(row, &run.base).with_subquery_executor(run);
            for (position, output) in self.outputs.iter().enumerate() {
                if let Output::Program(computed) | Output::Block(computed) = output
                    && !read.contains(&position)
                {
                    let item = Self::output_item(run, &mut bound, computed);
                    out.set(position, item.value(&mut vm, &exec)?)?;
                }
            }
            out.truncate(width);
            kept.push((kept.len() as i64, out));
        }
        Ok(kept)
    }

    /// One row's output. In the `FIRST` phase of a sort, a computed SELECT
    /// item that `read` does not hold is left NULL, and one more column
    /// follows for the row's place
    #[inline]
    fn project_row<const FIRST: bool>(
        &self,
        vm: &mut ExprVM,
        row: &Row,
        run: &PreparedRunner<'_>,
        read: &[usize],
        bound: &mut OutputsBound,
    ) -> Result<Row> {
        let values = Vec::with_capacity(self.outputs.len() + usize::from(FIRST));
        self.project_into::<FIRST>(vm, row, run, read, bound, values, 0)
    }

    /// [`Self::project_row`] built in `values`, an empty buffer whose room
    /// a caller may keep across rows; in the `FIRST` phase `place` is the
    /// row's place
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project_into<const FIRST: bool>(
        &self,
        vm: &mut ExprVM,
        row: &Row,
        run: &PreparedRunner<'_>,
        read: &[usize],
        bound: &mut OutputsBound,
        mut values: Vec<Value>,
        place: i64,
    ) -> Result<Row> {
        let exec = run.exec_over(row, &run.base).with_subquery_executor(run);
        for (position, output) in self.outputs.iter().enumerate() {
            let value = match output {
                Output::Column(i) => row.get(*i).cloned().unwrap_or_else(Value::null_unknown),
                Output::Program(_) | Output::Block(_) if FIRST && !read.contains(&position) => {
                    Value::null_unknown()
                }
                Output::Program(computed) | Output::Key(computed) | Output::Block(computed) => {
                    Self::output_item(run, bound, computed).value(vm, &exec)?
                }
                Output::AliasKey(..) => Value::null_unknown(),
                Output::Copy(item) => values
                    .get(*item)
                    .cloned()
                    .unwrap_or_else(Value::null_unknown),
            };
            values.push(value);
        }
        if FIRST {
            values.push(Value::Integer(place));
        }
        let mut out = Row::from_values(values);
        if !self.alias_keys {
            return Ok(out);
        }
        for (position, output) in self.outputs.iter().enumerate() {
            if let Output::AliasKey(computed, _) = output {
                let mut exec = run.exec_over(row, &run.base).with_subquery_executor(run);
                exec.row2 = Some(&out);
                let key = vm.execute(Self::bound_program(run, bound, computed), &exec)?;
                out.set(position, key)?;
            }
        }
        Ok(out)
    }

    /// No output bound yet, for one run: a slot for each output a run binds
    pub(super) fn unbound(&self) -> OutputsBound {
        (0..self.slots).map(|_| None).collect()
    }

    /// The item of `computed`, bound to `run` when a run binds it
    #[inline]
    fn output_item<'b>(
        run: &PreparedRunner<'_>,
        bound: &'b mut OutputsBound,
        computed: &'b Computed,
    ) -> &'b Item {
        match computed.slot.and_then(|slot| bound.get_mut(slot)) {
            Some(slot) => &BoundOutput::current(slot, run, &computed.program).item,
            None => &computed.item,
        }
    }

    /// The program of `computed`, bound to `run` when a run binds it
    #[inline]
    fn bound_program<'b>(
        run: &PreparedRunner<'_>,
        bound: &'b mut OutputsBound,
        computed: &'b Computed,
    ) -> &'b SharedProgram {
        match computed.slot.and_then(|slot| bound.get_mut(slot)) {
            Some(slot) => {
                &BoundOutput::current(slot, run, &computed.program)
                    .bound
                    .program
            }
            None => &computed.program,
        }
    }
}

/// An output's program bound to one run, and the item the bound program reads
pub(super) struct BoundOutput {
    bound: Bound,
    item: Item,
}

impl BoundOutput {
    /// `slot`'s output bound to `run`, bound first from `program` when no row
    /// computed it yet and again when a block it asks was read since
    #[inline]
    fn current<'s>(
        slot: &'s mut Option<Self>,
        run: &PreparedRunner<'_>,
        program: &SharedProgram,
    ) -> &'s Self {
        // A binding that waits for no block stays as it is for the run
        if !slot.as_ref().is_some_and(|o| o.bound.pending.is_empty()) {
            Self::refresh(slot, run, program);
        }
        slot.get_or_insert_with(|| Self::bind(run, program))
    }

    /// [`Self::current`] binding `slot`'s output for the first time or again
    #[inline(never)]
    fn refresh(slot: &mut Option<Self>, run: &PreparedRunner<'_>, program: &SharedProgram) {
        let output = slot.get_or_insert_with(|| Self::bind(run, program));
        if run.rebound(&mut output.bound) {
            output.item = Item::of(CompactArc::clone(&output.bound.program));
        }
    }

    /// `program` bound to all `run` knows now, and the item it reads
    fn bind(run: &PreparedRunner<'_>, program: &SharedProgram) -> Self {
        let bound = run.bind(program);
        let item = Item::of(CompactArc::clone(&bound.program));
        Self { bound, item }
    }
}

/// Each output's program bound to one run, once a row computes it
type OutputsBound = SmallVec<[Option<BoundOutput>; 4]>;
