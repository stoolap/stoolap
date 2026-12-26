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

/// The subqueries of a join statement's ON and of the WHERE it asks of its
/// joined rows, prepared once over the joined scope as one set of blocks.
/// The clauses keep their shape, each column spelled by its position
#[derive(Debug)]
pub(crate) struct JoinBlocks {
    pub(super) blocks: PreparedBlocks,
    /// The holes of sites over the joined row, and over a (left, right) pair
    joined: HoleSet,
    pair: HoleSet,
    pub(crate) on: Option<Expression>,
    pub(crate) cross: Option<Expression>,
    /// The WHERE's conditions on the left side alone, and on the right,
    /// over the joined row
    pub(crate) sides: [Option<Expression>; 2],
    /// The same conditions as written, which the sides' reads are given,
    /// when a subquery that reads the other side moved one to the joined row
    pub(crate) written: Option<[Option<Expression>; 2]>,
    /// How each side is read, with the same conditions as its read asks them
    side_reads: [SideReading; 2],
    /// How each side read as rows is read when the blocks ask all of its
    /// conditions; None for a side that reads those without a block itself
    side_sources: [Option<SideSource>; 2],
    /// The scan each table side's conditions plan, when they hold no subquery
    side_scans: [Option<ScanChoice>; 2],
    /// The columns of each side the clauses were prepared over
    side_columns: [Vec<SchemaColumn>; 2],
    /// The schema each side was found to hold those columns with; held, any
    /// change to the table's schema replaces it, so the same one skips the check
    fitted: [std::sync::OnceLock<CompactArc<Schema>>; 2],
    /// Whether a side runs as a statement of its own: a join, which runs
    /// its ON's subqueries as its own blocks, or a derived table read as rows
    pub(crate) nested: [bool; 2],
    /// The conditions on a side asked of the joined row with the WHERE's
    /// others there: one on a side read as rows that asks a block of each
    /// row, or one whose subquery reads the other side
    pub(crate) moved: Option<Expression>,
    /// Each SELECT item, ORDER BY key and DISTINCT ON key holding a
    /// subquery, over the joined row
    pub(crate) select: Vec<Option<Expression>>,
    pub(crate) order_by: Vec<Option<Expression>>,
    pub(crate) distinct_on: Vec<Option<Expression>>,
    /// The projected row's aliases, and the columns of it each key reads
    pub(super) items: Vec<Option<SmartString>>,
    pub(super) key_reads: [Vec<SmallVec<[usize; 2]>>; 2],
    /// The uncorrelated member blocks those read, read before the join
    /// reads a row; a value block they read is a run slot
    ahead: Vec<u16>,
    /// The scope's names for the left side's columns, then the right side's
    pub(crate) left: Vec<String>,
    pub(crate) right: Vec<String>,
    pub(crate) all: CompactArc<Vec<String>>,
    /// The joined scope, which the output's names bind in
    pub(super) scope: ScopeTable,
}

impl JoinBlocks {
    /// SchemaChanged when `schema`, which side `side` was read with, does not
    /// hold the columns the clauses were prepared over
    pub(crate) fn side_fits(&self, side: usize, schema: &CompactArc<Schema>) -> Result<()> {
        if self.fitted[side]
            .get()
            .is_some_and(|fitted| CompactArc::ptr_eq(fitted, schema))
        {
            return Ok(());
        }
        if schema.columns == self.side_columns[side] {
            let _ = self.fitted[side].set(CompactArc::clone(schema));
            return Ok(());
        }
        Err(Error::SchemaChanged {
            table: schema.table_name.clone(),
        })
    }

    /// Whether the statement's rows are asked through a site: a block runs
    /// there, or a value the run computes once, a run slot, is read there
    pub(crate) fn asks_sites(&self) -> bool {
        !self.blocks.subqueries.is_empty() || !self.blocks.run_slots.is_empty()
    }

    /// Whether the statement holds a condition on side `side` alone
    pub(crate) fn side_asks(&self, side: usize) -> bool {
        self.side_where(side).is_some()
    }

    /// The conditions on side `side` alone as its read asks them
    fn side_where(&self, side: usize) -> Option<&PreparedWhere> {
        match &self.side_reads[side] {
            SideReading::Table(where_) => Some(where_),
            SideReading::Rows(where_) => where_.as_ref(),
        }
    }

    /// Whether each side is read whole as rows, not scanned as a table
    pub(crate) fn rows_sides(&self) -> [bool; 2] {
        self.side_reads
            .each_ref()
            .map(|read| matches!(read, SideReading::Rows(_)))
    }

    /// The conditions side `side`'s scan reads when it is a table
    pub(crate) fn table_where(&self, side: usize) -> Option<&PreparedWhere> {
        match &self.side_reads[side] {
            SideReading::Table(where_) => Some(where_),
            SideReading::Rows(_) => None,
        }
    }

    /// Whether side `side` is read from the source the blocks prepared
    pub(crate) fn side_sourced(&self, side: usize) -> bool {
        self.side_sources[side].is_some()
    }

    /// The pairs a joined side merges, each its left and right column in the
    /// joined row and the one its merged column reads, which its run keeps
    /// apart; the join's own pairs straddle the sides
    pub(crate) fn side_merges(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        let left_width = self.left.len();
        self.scope
            .merged
            .iter()
            .copied()
            .filter(move |&(left, right, _)| (left < left_width) == (right < left_width))
    }

    /// An error when a SELECT item, grouping, HAVING, sort key or named
    /// window of `stmt` names `table.column` and two columns of that table
    /// carry the name, or names a bare name two columns carry that no merge
    /// makes one, other than an alias where `executor` binds one
    pub(crate) fn check_output_names(
        &self,
        executor: &Executor,
        stmt: &SelectStatement,
    ) -> Result<()> {
        fn names(chain: &Chain<'_>, expr: &Expression) -> Result<()> {
            match expr {
                // A table or column the joined row lacks is an enclosing one
                Expression::Identifier(_) | Expression::QualifiedIdentifier(_) => {
                    match chain.resolve(expr) {
                        Err(err) if err.to_string().contains("is ambiguous") => Err(err),
                        _ => Ok(()),
                    }
                }
                other => for_each_child(other, &mut |child| names(chain, child)),
            }
        }
        let scopes = [&self.scope];
        let chain = Chain { scopes: &scopes };
        // An ORDER BY, DISTINCT ON or GROUP BY key that is a bare alias reads
        // it; a name inside a key and a window read the row's columns
        let alias = |key: &Expression| match key {
            Expression::Identifier(id) => stmt.columns.iter().any(
                |c| matches!(c, Expression::Aliased(a) if a.alias.value_lower == id.value_lower),
            ),
            _ => false,
        };
        let keys = stmt
            .group_by
            .columns
            .iter()
            .chain(stmt.order_by.iter().map(|ob| &ob.expression))
            .chain(&stmt.distinct_on)
            .filter(|key| !alias(key));
        // HAVING as it binds the aliases of the groups' items
        let having = stmt
            .having
            .as_deref()
            .map(|having| grouped_having(executor, stmt, having))
            .transpose()?;
        // A named window only as its windows read it
        let windows = Executor::used_window_defs(stmt);

        stmt.columns
            .iter()
            .map(unaliased)
            .chain(keys)
            .chain(having.as_ref())
            .chain(windows.iter().flat_map(WindowDefinition::expressions))
            .try_for_each(|expr| names(&chain, expr))
    }

    /// The column a joined side's merged column read through column `at`
    /// is, through every merge of that side over it, none of the join's
    /// own; `at` outside the side's merges
    pub(crate) fn side_merged_at(&self, mut at: usize) -> usize {
        for (left, right, read) in self.side_merges() {
            if at == left || at == right {
                at = read;
            }
        }
        at
    }

    /// Whether a joined side merges a pair of its own, by USING or NATURAL
    pub(crate) fn sides_merge(&self) -> bool {
        self.side_merges().next().is_some()
    }

    /// `expr` with each name bound to its column of the joined row by the
    /// joined scope, a merged pair's bare name to the column its merge reads.
    /// A bare name the scope does not answer that `alias` takes stays, for
    /// the compiler to fold or refuse; any other such name is an error
    pub(crate) fn bind_joined(
        &self,
        expr: &Expression,
        alias: &dyn Fn(&Identifier) -> bool,
    ) -> Result<Expression> {
        let scopes = [&self.scope];
        let chain = Chain { scopes: &scopes };
        bind_own(&chain, expr, &|id| alias(id) && chain.bare(id).is_err())
    }

    /// Every pair the joined row merges, the join's own and its sides',
    /// each its left and right column in the joined row and the one its
    /// merged column reads
    pub(crate) fn merges(&self) -> &[(usize, usize, usize)] {
        &self.scope.merged
    }

    /// The columns `stmt`, as `classification` says, reads once more after
    /// the joined row when it aggregates: the table's column each of the
    /// join's own merged columns reads, when `stmt` names both it and the
    /// merged one. The two are apart to a GROUP BY, so each has a place of
    /// its own; a statement naming one alone reads it from the one place both
    /// have. None where a `*` shows each pair once
    pub(crate) fn merged_copies(
        &self,
        stmt: &SelectStatement,
        classification: &QueryClassification,
    ) -> SmallVec<[usize; 1]> {
        let star = |item: &Expression| matches!(item, Expression::Star(_));
        if !classification.has_aggregation || stmt.columns.iter().any(star) {
            return SmallVec::new();
        }
        let named = |takes: &dyn Fn(&Expression) -> bool| {
            (stmt.columns.iter())
                .chain(&stmt.distinct_on)
                .chain(&stmt.group_by.columns)
                .chain(stmt.having.as_deref())
                .chain(stmt.order_by.iter().map(|ob| &ob.expression))
                .chain(stmt.window_defs.iter().flat_map(|w| w.expressions()))
                .any(|expr| expr_names(expr, &takes))
        };
        self.copied_merges()
            .map(|at| self.scope.merged[at].2)
            .filter(|&read| {
                let column = &*self.scope.lower[read];
                let table = self.scope.table(read).0.map_or("", |table| table.as_str());
                named(
                    &|name| matches!(name, Expression::Identifier(id) if id.value_lower == column),
                ) && named(&|name| match name {
                    Expression::QualifiedIdentifier(q) => {
                        q.name.value_lower == column && q.qualifier.value_lower == table
                    }
                    Expression::QualifiedStar(star) => eq_names(&star.qualifier, table),
                    _ => false,
                })
            })
            .collect()
    }

    /// Where in [`Self::merges`] the join's own pairs stand whose merged
    /// column reads a table's column
    fn copied_merges(&self) -> impl Iterator<Item = usize> + '_ {
        let left_width = self.left.len();
        (self.scope.merged.iter().enumerate())
            .filter(move |&(_, &(left, right, read))| {
                (left < left_width) != (right < left_width) && self.scope.table(read).0.is_some()
            })
            .map(|(at, _)| at)
    }

    /// [`Self::merges`] over joined rows that hold `copies` after their own
    /// columns, each merged column with a copy read there
    pub(crate) fn merges_with(&self, copies: &[usize]) -> SmallVec<[(usize, usize, usize); 1]> {
        let mut merges = self.scope.merged.clone();
        for at in self.copied_merges() {
            if let Some(copy) = copies.iter().position(|&read| read == merges[at].2) {
                merges[at].2 = self.scope.lower.len() + copy;
            }
        }
        merges
    }

    /// The scope of the joined rows that hold `copies` after their own
    /// columns, read by position
    pub(super) fn scope_with(&self, copies: &[usize]) -> ScopeTable {
        match copies.is_empty() {
            true => self.scope.by_position(),
            false => (self.scope)
                .with_copies(copies, self.merges_with(copies))
                .by_position(),
        }
    }

    /// The columns of the joined row a `*` the blocks project shows
    pub(crate) fn star_columns(&self) -> Vec<usize> {
        star_columns(&self.scope, self.all.len())
    }

    /// `stmt` with each star written as the joined row's columns the join's
    /// output shows for it, each read by its position: a `*` those of
    /// `star_columns` under their `named` names, a `t.*` the columns of t
    /// under their own; with the item of `stmt` each item comes from. None
    /// when no item is a star
    pub(super) fn written_stars(
        &self,
        stmt: &SelectStatement,
        named: &[String],
    ) -> Result<Option<(SelectStatement, Box<[usize]>)>> {
        let star =
            |item: &Expression| matches!(item, Expression::Star(_) | Expression::QualifiedStar(_));
        if !stmt.columns.iter().any(star) {
            return Ok(None);
        }
        let column = |index: usize, name: &str, lower: &str| {
            Expression::Column(ColumnRef {
                index: index as u32,
                name: ident(name, lower),
            })
        };
        let mut columns = Vec::with_capacity(stmt.columns.len() + named.len());
        let mut items = Vec::with_capacity(stmt.columns.len() + named.len());
        for (at, item) in stmt.columns.iter().enumerate() {
            match item {
                Expression::Star(_) => columns.extend(self.star_columns().into_iter().map(|i| {
                    let name = &named[i];
                    column(i, name, &name.to_lowercase())
                })),
                Expression::QualifiedStar(star) => {
                    let [left, right] = &self.side_columns;
                    columns.extend(qualified_star_columns(star, &self.scope)?.map(|i| {
                        let side = left.get(i).unwrap_or_else(|| &right[i - left.len()]);
                        column(i, &side.name, &self.scope.lower[i])
                    }))
                }
                item => columns.push(item.clone()),
            }
            items.resize(columns.len(), at);
        }
        let written = SelectStatement {
            columns,
            ..stmt.clone()
        };
        Ok(Some((written, items.into_boxed_slice())))
    }

    /// SchemaChanged when `columns`, the names side `side`, `name`, was read
    /// as rows with, are not the ones the clauses were prepared over
    pub(crate) fn rows_fit(&self, side: usize, name: &str, columns: &[String]) -> Result<()> {
        let prepared = &self.side_columns[side];
        // A joined side's rows hold its tables' columns in turn, each named
        // by its table and its own name
        let fits = |c: &SchemaColumn, n: &String| match self.nested[side] {
            true => eq_names(bare_name(n), &c.name),
            false => c.name == *n,
        };
        if prepared.len() == columns.len() && prepared.iter().zip(columns).all(|(c, n)| fits(c, n))
        {
            return Ok(());
        }
        Err(Error::SchemaChanged {
            table: name.to_string(),
        })
    }

    /// `join`'s `on`, `inner_on` when it is an INNER join's, `cross`, the
    /// conditions on one side, `side_filters`, and the SELECT items, ORDER BY
    /// keys and DISTINCT ON keys holding a subquery, `output`, over the
    /// joined row of `sides`, each a name, its columns' schema and whether it
    /// is read as rows; None when the join's `width` columns do not line up.
    /// `items` gives the projected row's aliases, a `*` showing so many
    /// columns; a table side's scan reads only the columns `needed` marks
    #[allow(clippy::too_many_arguments)]
    fn prepare(
        executor: &Executor,
        ctx: &ExecutionContext,
        (join, on, inner_on): (&JoinTableSource, Option<&Expression>, bool),
        cross: Option<&Expression>,
        side_filters: [Option<&Expression>; 2],
        output: [&[Option<&Expression>]; 3],
        items: impl FnOnce(usize) -> Vec<Option<SmartString>>,
        sides: &JoinSides,
        (width, needed): (usize, Option<Vec<bool>>),
        param_count: usize,
    ) -> Result<Option<Self>> {
        let rows_sides = [sides[0].rows, sides[1].rows];
        let Some([left_scope, right_scope]) = side_scopes(join, sides)? else {
            return Ok(None);
        };
        let left_width = left_scope.columns.len();
        let sides_width = left_width + right_scope.columns.len();
        let inner_merges = left_scope.merged.len() + right_scope.merged.len();
        let scope = ScopeTable::joined(join, left_scope, right_scope).by_position();
        if scope.columns.len() != width {
            return Ok(None);
        }
        merged_once(&scope, &scope.merged[inner_merges..])?;
        let items = items(star_width(&scope, width));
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
            runs: true,
            trying: false,
        };
        // A side read as rows from a source the blocks read, as a block's
        // FROM, or streamed; one they cannot read keeps its own conditions
        let mut side_sources: [Option<SideSource>; 2] = [None, None];
        for (i, entry) in [&*join.left, &*join.right].into_iter().enumerate() {
            let [(_, schema, _)] = sides[i].leaves.as_slice() else {
                continue;
            };
            if !rows_sides[i] || matches!(entry, Expression::JoinSource(_)) {
                continue;
            }
            side_sources[i] = match builder.entry_read(entry, side_filters[i], &[])? {
                FromEntry::Source(_, BlockSource::View(..) | BlockSource::Derived(..), _) => {
                    Some(SideSource::Stream)
                }
                FromEntry::Source(_, source, _) => {
                    Some(SideSource::Rows(source, CompactArc::clone(schema)))
                }
                FromEntry::Table(..) | FromEntry::Statement => None,
            };
        }
        // A side read as rows keeps the conditions its read asks: those
        // without a block, which its source's read or else the general read
        // takes, and those whose blocks bind before its first row; one that
        // asks a block of each row is asked of the joined row
        let mut kept: [Option<Expression>; 2] = [None, None];
        let mut written: [Option<Expression>; 2] = [None, None];
        let mut crossed = false;
        let mut moved = Vec::new();
        for (i, filter) in side_filters.into_iter().enumerate() {
            let Some(filter) = filter else {
                continue;
            };
            let (own, crossing) =
                crossing_parts(executor, ctx, i, filter, &scope, left_width, true)?;
            crossed |= !crossing.is_empty();
            moved.extend(crossing);
            let Some(filter) = own else {
                continue;
            };
            let filter = &*written[i].insert(filter);
            // A joined side runs all of its conditions as a join of its own
            let Some(schema) = sides[i].schema().filter(|_| rows_sides[i]) else {
                kept[i] = Some(filter.clone());
                continue;
            };
            let side = leaf_scope(&sides[i].leaves[0])?;
            let side_scopes = [&side];
            let side_chain = Chain {
                scopes: &side_scopes,
            };
            let (mut parts, mut binds) = (Vec::new(), Vec::new());
            conjuncts(filter, &mut parts);
            for part in parts {
                if !mentions_subquery(part) {
                    if side_sources[i].is_some() {
                        binds.push(part.clone());
                    }
                    continue;
                }
                match builder.binds_before_rows(&side_chain, schema, part)? {
                    true => binds.push(part.clone()),
                    false => moved.push(part.clone()),
                }
            }
            kept[i] = conjunction(binds);
        }
        let side_filters = [kept[0].as_ref(), kept[1].as_ref()];
        // An INNER join's ON asks them of each pair, as its WHERE would, so a
        // join that stops at its LIMIT still does; another join's WHERE does
        let moved = conjunction(moved);
        let with_moved = |clause: Option<&Expression>, moved: &Expression| {
            conjunction(clause.cloned().into_iter().chain([moved.clone()]).collect())
        };
        let (on, cross) = match moved.as_ref() {
            Some(moved) if inner_on => (with_moved(on, moved), cross.cloned()),
            Some(moved) => (on.cloned(), with_moved(cross, moved)),
            None => (on.cloned(), cross.cloned()),
        };
        let mut rewrite = |clause: Option<&Expression>| {
            clause
                .map(|clause| builder.rewrite(&chain, None, clause, &mut Rewritten::default()))
                .transpose()
        };
        let on = rewrite(on.as_ref())?;
        let cross = rewrite(cross.as_ref())?;
        // An uncorrelated value the output reads is a run slot, read once
        // before the join reads a row
        let mut run_slots = Vec::new();
        let first_output_block = builder.subqueries.len();
        let select = output[0]
            .iter()
            .map(|expr| {
                expr.map(|expr| {
                    let rewritten =
                        builder.rewrite(&chain, None, expr, &mut Rewritten::default())?;
                    builder.slotted(&rewritten, &mut run_slots)
                })
                .transpose()
            })
            .collect::<Result<Vec<_>>>()?;
        // A key reads the SELECT aliases from the projected row, after the
        // joined row's columns
        let keyed = output[1].iter().chain(output[2]).any(Option::is_some);
        let key_scope = keyed.then(|| scope.with_items(&items));
        let key_scopes = [key_scope.as_ref().unwrap_or(&scope)];
        let key_chain = Chain {
            scopes: &key_scopes,
        };
        let mut keys = |exprs: &[Option<&Expression>]| {
            let mut rewritten = Vec::with_capacity(exprs.len());
            let mut reads = Vec::with_capacity(exprs.len());
            for expr in exprs {
                let (key, read) = match expr {
                    Some(expr) => builder.key(&key_chain, width, expr, &mut run_slots)?,
                    None => (None, SmallVec::new()),
                };
                rewritten.push(key);
                reads.push(read);
            }
            Ok::<_, Error>((rewritten, reads))
        };
        let (order_by, order_reads) = keys(output[1])?;
        let (distinct_on, distinct_reads) = keys(output[2])?;
        let output_blocks = first_output_block..builder.subqueries.len();
        // Each side's conditions as its own scan reads them, a value a column
        // is compared with a run slot; the joined row reads the same blocks
        let registry = global_registry();
        let mut side_parts = [None, None];
        // A table side without conditions is read by its scan all the same
        let none = Expression::BooleanLiteral(BooleanLiteral {
            token: Token::new(TokenType::Keyword, "TRUE", Position::default()),
            value: true,
        });
        for (i, filter) in side_filters.into_iter().enumerate() {
            let Some(schema) = sides[i].schema() else {
                continue;
            };
            let (filter, implicit) = match filter {
                Some(filter) => (filter, false),
                None if !rows_sides[i] => (&none, true),
                None => continue,
            };
            let side = leaf_scope(&sides[i].leaves[0])?;
            let side_scopes = [&side];
            let side_chain = Chain {
                scopes: &side_scopes,
            };
            let parts = builder.statement_where(
                &side_chain,
                schema,
                filter,
                &mut Rewritten::default(),
                &mut run_slots,
            )?;
            let mut read_as = KeyMap::default();
            parts.read_as(schema, &mut read_as);
            let own = CompileContext::bound(registry)
                .with_prepared_subqueries()
                .with_read_as(&read_as);
            let program = parts.programs(|expr| compile_with(&own, expr))?;
            let offset = if i == 0 { 0 } else { left_width };
            let joined_clause = match implicit {
                true => None,
                false => Some(in_joined(&parts.clause, offset)?),
            };
            side_parts[i] = Some((parts, program, joined_clause));
        }
        let values = CompileContext::bound(registry).with_prepared_subqueries();
        let run_slots = run_slots
            .iter()
            .map(|(slot, value)| compile_with(&values, value).map(|p| (*slot, p)))
            .collect::<Result<Vec<_>>>()?;
        let (blocks, joined) = builder.finish(param_count, run_slots)?;
        let ahead = output_blocks
            .filter(|&id| {
                let sq = &blocks.subqueries[id];
                sq.parent.is_none() && sq.member_set_test().is_some()
            })
            .map(|id| u16::try_from(id).map_err(|_| Error::internal("too many subqueries")))
            .collect::<Result<Vec<_>>>()?;
        let mut side_filters = [None, None];
        let mut side_wheres = [None, None];
        let mut side_scans = [None, None];
        let side_columns = sides.each_ref().map(|side| {
            let columns = side
                .leaves
                .iter()
                .flat_map(|(_, schema, _)| &schema.columns);
            columns.cloned().collect()
        });
        for (i, part) in side_parts.into_iter().enumerate() {
            if let (Some((parts, program, joined_clause)), Some(schema)) = (part, sides[i].schema())
            {
                let blockless = !mentions_subquery(&parts.clause);
                let mut where_ = parts.prepare(program, &blocks, schema, false);
                // A side without conditions has no conjunct for its scan to take
                if joined_clause.is_none() {
                    where_.pushdown = None;
                    where_.push = None;
                    where_.pushed = 0;
                    where_.conjuncts = 0;
                }
                if !rows_sides[i] {
                    let at = if i == 0 { 0 } else { left_width };
                    where_.needed = (needed.as_ref())
                        .and_then(|mask| mask.get(at..at + schema.columns.len()))
                        .map(<[bool]>::to_vec);
                }
                // As a statement over the table plans its scan
                if blockless
                    && let Ok(store) = executor.engine.get_version_store(&schema.table_name)
                {
                    side_scans[i] =
                        Some(scan_choice(&store, schema, where_.pushdown.as_ref(), false));
                }
                side_wheres[i] = Some(where_);
                side_filters[i] = joined_clause;
            }
        }
        // A table side is read by the scan its conditions plan
        let [left_where, right_where] = side_wheres;
        let reading = |rows: bool, where_: Option<PreparedWhere>| match rows {
            true => Some(SideReading::Rows(where_)),
            false => where_.map(SideReading::Table),
        };
        let (Some(left_read), Some(right_read)) = (
            reading(rows_sides[0], left_where),
            reading(rows_sides[1], right_where),
        ) else {
            return Ok(None);
        };
        let left = scope.columns[..left_width].to_vec();
        let right = scope.columns[left_width..sides_width].to_vec();
        let pair_ctx = CompileContext::bound_pair(registry, left_width as u32);
        let position = |hole: &Expression| match hole {
            Expression::Column(c) => Some(match (c.index as usize).checked_sub(left_width) {
                Some(i) => Hole::Column2(i),
                None => Hole::Column(c.index as usize),
            }),
            _ => None,
        };
        let pair = HoleSet {
            holes: blocks
                .subqueries
                .iter()
                .map(|sq| {
                    sq.hole_exprs
                        .iter()
                        .map(|(slot, hole)| match position(hole) {
                            Some(hole) => Ok((*slot, hole)),
                            None => {
                                compile_with(&pair_ctx, hole).map(|p| (*slot, Hole::Program(p)))
                            }
                        })
                        .collect::<Result<Vec<_>>>()
                })
                .collect::<Result<Vec<_>>>()?,
        };
        Ok(Some(Self {
            blocks,
            joined,
            pair,
            on,
            cross,
            sides: side_filters,
            written: crossed.then_some(written),
            side_reads: [left_read, right_read],
            side_sources,
            side_scans,
            side_columns,
            fitted: Default::default(),
            nested: sides
                .each_ref()
                .map(|side| side.leaves.len() > 1 || side.rows),
            moved,
            select,
            order_by,
            distinct_on,
            items,
            key_reads: [order_reads, distinct_reads],
            ahead,
            left,
            right,
            all: CompactArc::clone(&scope.columns),
            scope,
        }))
    }

    /// `clause`, one of the rewritten clauses or a part of one, compiled
    /// over the joined row, or over the (left, right) pair when `pair`
    pub(crate) fn compile(
        &self,
        clause: &Expression,
        pair: bool,
        registry: &FunctionRegistry,
    ) -> Result<SharedProgram> {
        let ctx = match pair {
            true => CompileContext::bound_pair(registry, self.left.len() as u32),
            false => CompileContext::bound(registry),
        };
        compile_with(&ctx.with_prepared_subqueries(), clause)
    }

    /// The holes of sites over the joined row, or over the pair when `pair`
    pub(crate) fn holes(&self, pair: bool) -> &HoleSet {
        match pair {
            true => &self.pair,
            false => &self.joined,
        }
    }
}

impl Executor {
    /// Whether a join's WHERE asked of its joined rows holds subqueries
    /// only of the family's forms, or why not
    pub(crate) fn join_where_family(
        &self,
        clause: &Expression,
    ) -> std::result::Result<(), OutOfFamily> {
        let family = Family {
            executor: self,
            blocks: RefCell::new(SmallVec::new()),
        };
        let mut found = false;
        family.expression(clause, 1, Site::Subqueries, &mut found)?;
        family.catalog()
    }

    /// The columns a join side that is not a base table gives, a CTE's, a
    /// view's, a derived table's, a VALUES list's or a table function's,
    /// named as a FROM names them without reading the side, and untyped; a
    /// view only its run names runs when the caller `runs`
    pub(crate) fn join_side_schema(
        &self,
        side: &Expression,
        ctx: &ExecutionContext,
        runs: bool,
    ) -> Result<CompactArc<Schema>> {
        let mut on = |reach: Reach<'_>| match reach {
            Reach::Outer(..) => Err(Error::internal("a join side naming an enclosing column")),
            Reach::Param(_) | Reach::OuterStar(..) | Reach::DistinctAlias(..) => Ok(None),
        };
        let mut walk = StatementWalk {
            executor: self,
            ctx,
            on: &mut on,
            runs,
            visible: Vec::new(),
            ctes: Vec::new(),
        };
        let (_, scope) = walk.from(Some(side), &[], 0, (Check::Off, true))?;
        let name = scope.tables.first().and_then(|(name, _)| name.as_deref());
        Ok(CompactArc::new(untyped_schema(
            name.unwrap_or_default(),
            &scope.columns,
        )))
    }

    /// A context holding each CTE of `with` under the columns a FROM names
    /// it with, and no rows: a recursive one named by its first branch; a
    /// view only its run names runs under the call that `runs` it
    pub(crate) fn named_ctes(
        &self,
        with: &WithClause,
        runs: Option<&ExecutionContext>,
    ) -> Result<ExecutionContext> {
        let mut registry = super::cte::CteRegistry::new();
        let mut on = |_: Reach<'_>| Ok(None);
        let mut call = ExecutionContext::new();
        call.set_deadline(runs.and_then(ExecutionContext::deadline));
        for cte in &with.ctes {
            let ctx = call.with_cte_data(registry.data());
            let columns = match cte.column_names.is_empty() {
                false => cte
                    .column_names
                    .iter()
                    .map(|c| c.value.to_string())
                    .collect(),
                true => {
                    let anchor;
                    let query = match cte.is_recursive {
                        true => {
                            anchor = SelectStatement {
                                set_operations: Vec::new(),
                                ..(*cte.query).clone()
                            };
                            &anchor
                        }
                        false => &*cte.query,
                    };
                    let mut walk = StatementWalk {
                        executor: self,
                        ctx: &ctx,
                        on: &mut on,
                        runs: runs.is_some(),
                        visible: Vec::new(),
                        ctes: Vec::new(),
                    };
                    walk.statement(query, &[], 0, Check::Off)?.1
                }
            };
            registry.store(&cte.name.value, columns, RowVec::new());
        }
        Ok(call.with_cte_data(registry.data()))
    }

    /// A join statement's `on`, `cross` and `output`, over the joined rows of
    /// `sides` laid out as `width` columns, of which it reads those `needed`
    /// marks, with their subqueries prepared as blocks
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_join_blocks(
        &self,
        on: (&JoinTableSource, Option<&Expression>, bool),
        cross: Option<&Expression>,
        side_filters: [Option<&Expression>; 2],
        output: [&[Option<&Expression>]; 3],
        items: impl FnOnce(usize) -> Vec<Option<SmartString>>,
        sides: &JoinSides,
        (width, needed): (usize, Option<Vec<bool>>),
        ctx: &ExecutionContext,
    ) -> Result<Option<JoinBlocks>> {
        JoinBlocks::prepare(
            self,
            ctx,
            on,
            cross,
            side_filters,
            output,
            items,
            sides,
            (width, needed),
            ctx.params().len(),
        )
    }

    /// One execution's run of a join statement's blocks, its rows unknown
    /// until a site has them; None when a table they read no longer has
    /// the columns they were prepared for
    pub(crate) fn join_runner<'a>(
        &'a self,
        held: &'a JoinBlocks,
        ctx: &'a ExecutionContext,
    ) -> Result<Option<PreparedRunner<'a>>> {
        let (blocks, holes) = (&held.blocks, &held.joined);
        let inner_ctx = ctx.with_incremented_query_depth();
        let Some(tables) = PreparedRunner::open_tables(self, blocks, &inner_ctx, None)? else {
            return Ok(None);
        };
        let mut runner = PreparedRunner::new(
            self,
            blocks,
            holes,
            ctx,
            std::borrow::Cow::Owned(inner_ctx),
            tables,
            None,
            None,
        );
        runner.fill_run_slots()?;
        runner.read_ahead(&held.ahead, holes)?;
        Ok(Some(runner))
    }

    /// The filter that answers, for the rows of `table`, the conditions
    /// `held` puts on side `side` alone, when the scan takes them whole and
    /// no narrowing reads the rows by keys: Some(None) when no row needs
    /// one; None when a row needs the program
    pub(crate) fn join_side_filter(
        &self,
        held: &JoinBlocks,
        run: &PreparedRunner<'_>,
        side: usize,
        table: &dyn Table,
        ctx: &ExecutionContext,
    ) -> Result<Option<Option<Box<dyn StorageExpr>>>> {
        // A narrowing reads rows by keys the fetch has already chosen; its
        // set, when it has one, is a filter like the others
        let Some(where_) = held
            .side_where(side)
            .filter(|_| held.sides[side].is_some())
            .filter(|w| w.narrowing.is_none() || w.narrowing_set.is_some())
        else {
            return Ok(None);
        };
        Ok(
            match run.where_scan(where_, None, where_.narrowing_set, table, ctx)? {
                None => Some(Some(Box::new(ConstBoolExpr::new(false)))),
                Some((filter, true, ..)) => Some(filter),
                Some(_) => None,
            },
        )
    }

    /// The rows of table `name`, side `side` of the join `held` prepared,
    /// that its conditions on that side pass and the `extra` ones too, read
    /// as `run` reads a prepared statement's rows: from the `offset`-th up
    /// to `limit` of them, with the table's layout. A side read whole is
    /// answered by the semantic cache as a `SELECT *` by its WHERE is, and
    /// kept there when the cache misses and the join reads every row of it,
    /// `read_whole`
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn join_side_rows(
        &self,
        held: &JoinBlocks,
        run: &PreparedRunner<'_>,
        (side, where_): (usize, &PreparedWhere),
        (name, alias): (&str, &str),
        (ctx, conditions, read_whole, first_rows): (
            &ExecutionContext,
            Option<&Expression>,
            bool,
            bool,
        ),
        extra: Option<&Expression>,
        limit: Option<usize>,
        offset: usize,
    ) -> Result<(Box<dyn crate::storage::traits::QueryResult>, LayoutToken)> {
        let whole = extra.is_none() && limit.is_none() && offset == 0;
        let scan_ctx = (ctx, first_rows);
        let mut semantic = None;
        let cached = conditions.is_some_and(|conditions| {
            Self::semantic_source(ctx, name, None, whole && run.failed_slots.is_none(), || {
                semantic = where_.semantic_where(conditions, alias, ctx.literal_params());
                semantic.is_some()
            })
        });
        let Some((predicate, has_parameters)) = semantic.filter(|_| cached) else {
            return self.join_side_scan(
                held,
                run,
                (side, where_),
                (name, alias),
                scan_ctx,
                extra,
                limit,
                offset,
            );
        };
        let table = self.join_side_table(held, side, name, ctx)?;
        // A row that leaves an unread column out, or carries its row id, is
        // no row of a `SELECT *`; the stamp is taken before the rows are read
        let whole_rows = !where_.widen && (where_.needed.is_none() || !table.narrows_scans());
        let stamp = whole_rows
            .then(|| self.semantic_write_stamp(name, ctx))
            .flatten();
        let Some(stamp) = stamp else {
            return self.join_side_scan(
                held,
                run,
                (side, where_),
                (name, alias),
                scan_ctx,
                extra,
                limit,
                offset,
            );
        };
        let columns = table.schema().column_names_arc();
        let params = has_parameters.then(|| ctx.params());
        let shown = || CompactArc::clone(&columns);
        // Filtered at once where a miss below reads ahead
        let deadline = (ctx.deadline_of_call(), read_whole);
        if let Some((result, _)) = self.semantic_cache_answer(
            name,
            (table.schema(), alias),
            predicate,
            params,
            stamp,
            deadline,
            shown,
        )? {
            return Ok((result, table.layout_token()));
        }
        let (result, token) = self.join_side_scan(
            held,
            run,
            (side, where_),
            (name, alias),
            scan_ctx,
            extra,
            limit,
            offset,
        )?;
        // A side the join may stop reading is not read ahead. A first seal
        // after the check above may have let the scan leave unread columns
        // out; volumes go away only with a commit the stamp predates, so a
        // table still without them gave whole rows
        if !read_whole || (where_.needed.is_some() && table.narrows_scans()) {
            return Ok((result, token));
        }
        let limit = self.semantic_cache.max_rows();
        match Self::semantic_read_ahead(result, limit, ctx.deadline_of_call())? {
            // A longer side is not kept, and comes as it is read
            ReadAhead::Over(result) => Ok((result, token)),
            ReadAhead::Fits(rows) => {
                self.semantic_write(name, &columns, rows.rows(), predicate, params, stamp);
                let rows = ExecutorResult::with_arc_columns(columns, rows);
                Ok((Box::new(rows.with_deadline(ctx.deadline_of_call())), token))
            }
        }
    }

    /// Table `name` of side `side` of the join `held`, refused as changed
    /// when it is gone or no longer has the columns the side was prepared for
    fn join_side_table(
        &self,
        held: &JoinBlocks,
        side: usize,
        name: &str,
        ctx: &ExecutionContext,
    ) -> Result<Box<dyn crate::storage::traits::Table>> {
        let table = self
            .prepared_table(name, ctx, None)
            .map_err(|err| match err {
                Error::TableNotFound(_) | Error::TableOrViewNotFound(_) => Error::SchemaChanged {
                    table: name.to_string(),
                },
                err => err,
            })?;
        held.side_fits(side, &table.schema_arc())?;
        Ok(table)
    }

    /// The rows of [`Self::join_side_rows`] read by the scan the side's
    /// conditions `where_` plan
    #[allow(clippy::too_many_arguments)]
    fn join_side_scan(
        &self,
        held: &JoinBlocks,
        run: &PreparedRunner<'_>,
        (side, where_): (usize, &PreparedWhere),
        (name, alias): (&str, &str),
        (ctx, first_rows): (&ExecutionContext, bool),
        extra: Option<&Expression>,
        limit: Option<usize>,
        offset: usize,
    ) -> Result<(Box<dyn crate::storage::traits::QueryResult>, LayoutToken)> {
        #[cfg(feature = "test-failpoints")]
        crate::executor::failpoints::join_side_opening();
        // A table the side was prepared for and is gone changed under it
        let table = self.join_side_table(held, side, name, ctx)?;
        let token = table.layout_token();
        let columns = table.schema().column_names_arc();
        let extra = extra.map(|extra| strip_table_qualifier(extra, alias));
        let filter = extra
            .as_ref()
            .map(
                |extra| match pushdown::try_pushdown(extra, table.schema(), Some(ctx)) {
                    (Some(expr), false) => Ok(SideFilter::Storage(expr)),
                    // A condition the join adds to this read, compiled for it
                    _ => compile_over_slots(extra, &columns, global_registry(), None, false, None)
                        .map(|p| SideFilter::Row(RowFilter::from_program(p).with_context(ctx))),
                },
            )
            .transpose()?;
        let mut kept = SideKeep::new(filter.as_ref(), offset, limit);
        if limit != Some(0) {
            let mut keep = |id: i64, _: u64, row: Row| kept.keep(id, row);
            let stream = match limit.is_none() && offset == 0 && run.failed_slots.is_none() {
                true => Take::Stream,
                false => Take::Kept,
            };
            // The scan's own answers stop at the rows wanted, which the extra
            // conditions would thin after the count
            let target = limit
                .filter(|_| extra.is_none())
                .map(|limit| limit.saturating_add(offset));
            // With extra conditions, the scan the same rule plans for both
            let with_extra;
            let chosen = match (&held.side_scans[side], extra.as_ref()) {
                (Some(_), Some(extra)) => {
                    let both =
                        conjunction(where_.pushdown.iter().chain([extra]).cloned().collect());
                    with_extra = self
                        .engine
                        .get_version_store(name)
                        .ok()
                        .map(|store| scan_choice(&store, table.schema(), both.as_ref(), false));
                    with_extra.as_ref()
                }
                (chosen, _) => chosen.as_ref(),
            };
            match run.passing_rows(
                (where_, chosen),
                extra.as_ref(),
                &*table,
                ctx,
                target,
                (stream, first_rows),
                &mut keep,
            )? {
                Passing::Pruned | Passing::Read => {}
                Passing::Scan(scan) => {
                    return Ok((Box::new(ScannerResult::new(scan, columns)), token));
                }
                Passing::Filtered(scan, bound) => {
                    #[cfg(feature = "test-failpoints")]
                    crate::executor::failpoints::bound_side_read();
                    let rows = Box::new(ScannerResult::new(scan, columns));
                    let mut filter = RowFilter::from_program(bound).with_context(ctx);
                    // The values the run computed once sit past the statement's own
                    if run.base.len() > ctx.params().len() {
                        filter = filter.with_params(CompactArc::new(run.base.clone()));
                    }
                    let filtered = FilteredResult::from_filter(rows, filter);
                    return Ok((Box::new(filtered), token));
                }
                Passing::Answers(answers) => {
                    kept.rows.extend(answers.into_iter().skip(offset));
                }
            }
        }
        Ok((
            Box::new(ExecutorResult::with_arc_columns(columns, kept.rows()?)),
            token,
        ))
    }

    /// Side `side` of the join `held` prepared, read from its source as a
    /// block's FROM is and cut to the rows its conditions pass, a table
    /// function's from the `offset`-th up to `limit` rows, as the general
    /// read takes them; with whether those were applied. None for a side
    /// the general path reads
    pub(crate) fn join_sourced_side_rows(
        &self,
        held: &JoinBlocks,
        run: &PreparedRunner<'_>,
        side: usize,
        (name, ctx): (&str, &ExecutionContext),
        (limit, offset): (Option<usize>, usize),
    ) -> Result<Option<(Box<dyn crate::storage::traits::QueryResult>, bool)>> {
        let read = self.join_side_source_rows(held, side, (name, ctx), (limit, offset), None)?;
        let Some((rows, columns, bounded)) = read else {
            return Ok(None);
        };
        let Some(where_) = held.side_where(side) else {
            let rows = match rows {
                Ok(rows) => RowVec::from_vec(rows),
                Err(shared) => RowVec::from_vec((*shared).clone()),
            };
            let result = ExecutorResult::with_arc_columns(columns, rows);
            return Ok(Some((Box::new(result), bounded)));
        };
        let mut kept = RowVec::new();
        let keep = |id: i64, _: u64, row: Row| {
            kept.push((id, row));
            true
        };
        match rows {
            Ok(rows) => run.rows_passing(where_, rows.into_iter().map(Ok), ctx, None, keep)?,
            Err(shared) => {
                let rows = shared.iter().map(|(id, row)| Ok((*id, row)));
                run.rows_passing(where_, rows, ctx, None, keep)?
            }
        };
        let result = ExecutorResult::with_arc_columns(columns, kept);
        Ok(Some((Box::new(result), bounded)))
    }

    /// Side `side` of the join `held` prepared, read from its source before
    /// any of its conditions, a table function's from the `offset`-th up to
    /// `limit` rows; with its columns and whether those were applied. Rows
    /// read for this run move on as they are; a CTE's are shared. A table
    /// function reads no arguments or rows when `pruned` is a false predicate.
    #[allow(clippy::type_complexity)]
    pub(crate) fn join_side_source_rows(
        &self,
        held: &JoinBlocks,
        side: usize,
        (name, ctx): (&str, &ExecutionContext),
        (limit, offset): (Option<usize>, usize),
        pruned: Option<&Expression>,
    ) -> Result<
        Option<(
            std::result::Result<Vec<(i64, Row)>, SourceRows>,
            CompactArc<Vec<String>>,
            bool,
        )>,
    > {
        let Some(SideSource::Rows(source, schema)) = &held.side_sources[side] else {
            return Ok(None);
        };
        let rows = match (source, limit) {
            (BlockSource::Function(function, range), Some(limit)) => {
                let first = Some(limit.saturating_add(offset));
                let filter = pruned.or(range.as_deref());
                let (mut rows, columns) = self.tvf_rows(function, None, filter, first, ctx)?;
                if !source_fits(&columns, schema) {
                    return Err(Error::SchemaChanged {
                        table: name.to_string(),
                    });
                }
                let mut rows = result_rows(&mut *rows).collect::<Result<Vec<_>>>()?;
                rows.drain(..offset.min(rows.len()));
                Ok(rows)
            }
            _ => {
                let rows = self.source_rows(source, schema, ctx)?;
                let rows = rows.ok_or_else(|| Error::SchemaChanged {
                    table: name.to_string(),
                })?;
                CompactArc::try_unwrap(rows)
            }
        };
        let bounded = limit.is_some() && matches!(source, BlockSource::Function(..));
        Ok(Some((rows, schema.column_names_arc(), bounded)))
    }

    /// `result`, side `expr` as the general path read it with its conditions
    /// without a block, side `side` of the join `held` prepared, cut to the
    /// rows its conditions with a block pass
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn join_source_side_rows(
        &self,
        held: &JoinBlocks,
        run: &PreparedRunner<'_>,
        side: usize,
        (expr, result): (&Expression, Box<dyn crate::storage::traits::QueryResult>),
        ctx: &ExecutionContext,
    ) -> Result<Box<dyn crate::storage::traits::QueryResult>> {
        #[cfg(feature = "test-failpoints")]
        crate::executor::failpoints::join_side_opening();
        let alias = get_table_alias_from_expr(expr).unwrap_or_default();
        let columns = CompactArc::new(result.columns().to_vec());
        held.rows_fit(side, &alias, &columns)?;
        // A side with no condition of its own passes on as the join reads it
        let Some(where_) = held.side_where(side) else {
            return Ok(result);
        };
        // Its conditions bind before its first row, so they pass its rows
        // as they come, as a table side's scan does
        if let Some(bound) = run.bound_reading(&where_.whole.program) {
            let mut own = RowFilter::from_program(bound).with_context(ctx);
            // The values the run computed once sit past the statement's own
            if run.base.len() > ctx.params().len() {
                own = own.with_params(CompactArc::new(run.base.clone()));
            }
            return Ok(Box::new(FilteredResult::from_filter(result, own)));
        }
        // A set whose read failed leaves its error with the row that needs it
        let mut result = result;
        let mut id = 0i64;
        let source = std::iter::from_fn(|| {
            result.next().then(|| {
                id += 1;
                (id - 1, result.take_row())
            })
        });
        let mut rows = RowVec::new();
        let keep = |id: i64, _: u64, row: Row| {
            rows.push((id, row));
            true
        };
        run.rows_passing(where_, source.into_iter().map(Ok), ctx, None, keep)?;
        if let Some(err) = result.last_error() {
            return Err(err);
        }
        Ok(Box::new(ExecutorResult::with_arc_columns(columns, rows)))
    }
}

/// The rows a join side's read keeps: those its `filter` passes, from the
/// `offset`-th up to `limit` of them; an error the filter raises stops it
/// A side read's extra conditions: as the storage evaluates them when it
/// takes them whole, else compiled over the side's columns
enum SideFilter {
    Storage(Box<dyn StorageExpr>),
    Row(RowFilter),
}

impl SideFilter {
    fn matches(&self, row: &Row) -> Result<bool> {
        match self {
            SideFilter::Storage(expr) => expr.evaluate(row),
            SideFilter::Row(filter) => filter.matches_checked(row),
        }
    }
}

struct SideKeep<'f> {
    filter: Option<&'f SideFilter>,
    offset: usize,
    limit: Option<usize>,
    skipped: usize,
    failed: Option<Error>,
    rows: RowVec,
}

impl<'f> SideKeep<'f> {
    fn new(filter: Option<&'f SideFilter>, offset: usize, limit: Option<usize>) -> Self {
        Self {
            filter,
            offset,
            limit,
            skipped: 0,
            failed: None,
            rows: RowVec::new(),
        }
    }

    /// Whether the read goes on past `row`
    fn keep(&mut self, id: i64, row: Row) -> bool {
        match self.filter.map(|filter| filter.matches(&row)) {
            Some(Ok(false)) => return true,
            Some(Err(err)) => {
                self.failed = Some(err);
                return false;
            }
            Some(Ok(true)) | None => {}
        }
        if self.skipped < self.offset {
            self.skipped += 1;
            return true;
        }
        self.rows.push((id, row));
        self.limit.is_none_or(|limit| self.rows.len() < limit)
    }

    /// The rows kept, or the error that stopped the read
    fn rows(self) -> Result<RowVec> {
        match self.failed {
            Some(err) => Err(err),
            None => Ok(self.rows),
        }
    }
}

/// The conditions `filter` of side `side` (0 the left, 1 the right) of the
/// joined row `scope`, the left side its first `left_width` columns: the
/// parts the side keeps, and those whose subquery reads the other side,
/// which the joined row asks. A view a subquery names runs only when `runs`
fn crossing_parts(
    executor: &Executor,
    ctx: &ExecutionContext,
    side: usize,
    filter: &Expression,
    scope: &ScopeTable,
    left_width: usize,
    runs: bool,
) -> Result<(Option<Expression>, Vec<Expression>)> {
    let mut parts = Vec::new();
    conjuncts(filter, &mut parts);
    let (mut kept, mut moved) = (Vec::new(), Vec::new());
    let other = 2 >> side;
    for part in parts {
        match mentions_subquery(part)
            && sides_read_within(executor, ctx, part, scope, left_width, runs)? & other != 0
        {
            true => moved.push(part.clone()),
            false => kept.push(part.clone()),
        }
    }
    Ok((conjunction(kept), moved))
}

/// [`crossing_parts`] of a join's WHERE split by `split` over the joined row
/// of `join`'s `sides`, as EXPLAIN shows it: no view runs. The moved parts
/// join the third part, the joined row's. None when the sides' columns are
/// not known or a name does not bind
pub(crate) fn explain_crossing_parts(
    executor: &Executor,
    ctx: &ExecutionContext,
    join: &JoinTableSource,
    sides: &JoinSides,
    split: &[Option<Expression>; 3],
) -> Option<[Option<Expression>; 3]> {
    let [left, right] = side_scopes(join, sides).ok()??;
    let left_width = left.columns.len();
    let scope = ScopeTable::joined(join, left, right).by_position();
    let mut own = [None, None];
    let mut moved = Vec::new();
    for (i, filter) in split[..2].iter().enumerate() {
        let Some(filter) = filter else {
            continue;
        };
        let (kept, crossing) =
            crossing_parts(executor, ctx, i, filter, &scope, left_width, false).ok()?;
        own[i] = kept;
        moved.extend(crossing);
    }
    let [l, r] = own;
    let joined = conjunction(split[2].iter().cloned().chain(moved).collect());
    Some([l, r, joined])
}

/// The sides of the joined row `scope`, the left one its first `left_width`
/// columns, that a subquery of `expr` reads: bit 0 the left, bit 1 the right.
/// A view a subquery names runs only when `runs`
fn sides_read_within(
    executor: &Executor,
    ctx: &ExecutionContext,
    expr: &Expression,
    scope: &ScopeTable,
    left_width: usize,
    runs: bool,
) -> Result<u8> {
    let mut read = 0;
    let mut on = |reach: Reach<'_>| match reach {
        Reach::Outer(expr, depth, index) => {
            if depth == 1 {
                read |= if index < left_width { 1 } else { 2 };
            }
            Ok(Some(expr.clone()))
        }
        Reach::OuterStar(1, columns) => {
            if columns.start < left_width {
                read |= 1;
            }
            if columns.end > left_width {
                read |= 2;
            }
            Ok(None)
        }
        Reach::Param(_) | Reach::OuterStar(..) | Reach::DistinctAlias(..) => Ok(None),
    };
    let mut walk = StatementWalk {
        executor,
        ctx,
        on: &mut on,
        runs,
        visible: Vec::new(),
        ctes: Vec::new(),
    };
    walk.subqueries_of(expr, &[scope])?;
    Ok(read)
}
