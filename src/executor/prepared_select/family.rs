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

/// The classifier's walk over one statement
pub(super) struct Family<'a> {
    pub(super) executor: &'a Executor,
    /// Every block's FROM that names a table, a view or a CTE
    pub(super) blocks: RefCell<SmallVec<[&'a SimpleTableSource; 4]>>,
}

impl<'a> Family<'a> {
    /// One name
    fn one_table(
        table_expr: Option<&'a Expression>,
    ) -> std::result::Result<&'a SimpleTableSource, OutOfFamily> {
        let Some(Expression::TableSource(ts)) = table_expr else {
            return Err("FROM is not one table");
        };
        Ok(ts)
    }

    /// The statement's FROM: one table, view or CTE, a derived table, a
    /// VALUES list or a table function, whose subqueries are blocks of the
    /// statement; the statement of a view, a CTE or a derived table runs as
    /// any statement does; or none, which reads one row without columns
    fn statement_from(
        &self,
        table_expr: Option<&'a Expression>,
        found: &mut bool,
    ) -> std::result::Result<(), OutOfFamily> {
        match source_values(table_expr) {
            Some(values) => values
                .iter()
                .flatten()
                .try_for_each(|value| self.expression(value, 1, Site::Subqueries, found)),
            None => match table_expr {
                None
                | Some(
                    Expression::SubquerySource(_)
                    | Expression::ValuesSource(_)
                    | Expression::FunctionTableSource(_),
                ) => Ok(()),
                other => Self::one_table(other).map(drop),
            },
        }
    }

    /// A block's FROM: one table, view or CTE, a VALUES list or a table
    /// function, read once per run, or for each call when its values read an
    /// enclosing scope or hold a subquery, which the block's statement runs
    /// as its own; or none, which reads one row without columns
    fn block_from(
        &self,
        table_expr: Option<&'a Expression>,
    ) -> std::result::Result<(), OutOfFamily> {
        if let Some(values) = source_values(table_expr) {
            let mut nested = Vec::new();
            values
                .iter()
                .flatten()
                .for_each(|value| nested_statements(value, &mut nested));
            return nested.into_iter().try_for_each(|s| self.derived(s));
        }
        match table_expr {
            None | Some(Expression::ValuesSource(_) | Expression::FunctionTableSource(_)) => Ok(()),
            Some(Expression::SubquerySource(derived)) => self.derived(&derived.subquery),
            Some(Expression::JoinSource(join)) => self.join_from(join),
            some => {
                self.blocks.borrow_mut().push(Self::one_table(some)?);
                Ok(())
            }
        }
    }

    /// A join in the FROM of a block or of a derived table in one, which
    /// the block runs as a statement of its own: each side a source a
    /// derived table reads, each subquery in it a derived table of its own
    fn join_from(&self, join: &'a JoinTableSource) -> std::result::Result<(), OutOfFamily> {
        let mut nested = Vec::new();
        for side in [&*join.left, &*join.right] {
            match side {
                Expression::JoinSource(join) => self.join_from(join)?,
                Expression::SubquerySource(derived) => self.derived(&derived.subquery)?,
                Expression::ValuesSource(values) => values
                    .rows
                    .iter()
                    .flatten()
                    .for_each(|e| nested_statements(e, &mut nested)),
                Expression::FunctionTableSource(function) => function
                    .arguments
                    .iter()
                    .for_each(|e| nested_statements(e, &mut nested)),
                side => match Self::one_table(Some(side)) {
                    Ok(ts) => self.blocks.borrow_mut().push(ts),
                    Err(_) => return Err("a join side the family does not read"),
                },
            }
        }
        if let Some(on) = join.condition.as_deref() {
            nested_statements(on, &mut nested);
        }
        nested.into_iter().try_for_each(|s| self.derived(s))
    }

    /// A derived table in a block's FROM, which runs as a statement of its
    /// own: every FROM in it, its subqueries' and its own CTEs' too, one
    /// source whose names the walk binds over, and no LIMIT or OFFSET naming
    /// a column
    fn derived(&self, stmt: &'a SelectStatement) -> std::result::Result<(), OutOfFamily> {
        for cte in stmt.with.iter().flat_map(|with| &with.ctes) {
            self.derived(&cte.query)?;
        }
        let mut nested = Vec::new();
        match stmt.table_expr.as_deref() {
            None => {}
            Some(Expression::ValuesSource(values)) => {
                values
                    .rows
                    .iter()
                    .flatten()
                    .for_each(|e| nested_statements(e, &mut nested));
            }
            Some(Expression::FunctionTableSource(function)) => {
                function
                    .arguments
                    .iter()
                    .for_each(|e| nested_statements(e, &mut nested));
            }
            Some(Expression::SubquerySource(derived)) => self.derived(&derived.subquery)?,
            Some(Expression::JoinSource(join)) => self.join_from(join)?,
            some => match Self::one_table(some) {
                Ok(ts) => self.blocks.borrow_mut().push(ts),
                Err(_) => return Err("a derived table over a source the family does not read"),
            },
        }
        for branch in &stmt.set_operations {
            self.derived(&branch.right)?;
        }
        let grouping_sets = match &stmt.group_by.modifier {
            GroupByModifier::GroupingSets(sets) => sets.as_slice(),
            _ => &[],
        };
        let windows = stmt
            .window_defs
            .iter()
            .flat_map(WindowDefinition::expressions);
        stmt.columns
            .iter()
            .chain(&stmt.distinct_on)
            .chain(stmt.where_clause.as_deref())
            .chain(&stmt.group_by.columns)
            .chain(grouping_sets.iter().flatten())
            .chain(stmt.having.as_deref())
            .chain(stmt.order_by.iter().map(|o| &o.expression))
            .chain(windows)
            .for_each(|e| nested_statements(e, &mut nested));
        nested.into_iter().try_for_each(|s| self.derived(s))
    }

    /// A block's FROM names a table, a view or a CTE: one of the statement's
    /// own WITH is read inlined as a derived table or from the context that
    /// holds it once run
    pub(super) fn catalog(&self) -> std::result::Result<(), OutOfFamily> {
        let view = |name: &str| {
            self.executor
                .engine
                .get_view_lowercase(name)
                .map(|view| view.is_some())
                .map_err(|_| "the catalog could not be read")
        };
        for ts in self.blocks.borrow().iter() {
            view(ts.name.value_lower.as_str())?;
        }
        Ok(())
    }

    /// `expr` holds only the family's expression forms; `site` says what
    /// may appear where it stands, `found` records a subquery that did
    pub(super) fn expression(
        &self,
        expr: &'a Expression,
        scopes: usize,
        site: Site,
        found: &mut bool,
    ) -> std::result::Result<(), OutOfFamily> {
        let subqueries = matches!(
            site,
            Site::Subqueries | Site::GroupedOutput | Site::Rows | Site::GroupedList
        );
        let mut walk = |e: &'a Expression| self.expression(e, scopes, site, found);
        match expr {
            Expression::Identifier(_)
            | Expression::QualifiedIdentifier(_)
            | Expression::IntegerLiteral(_)
            | Expression::FloatLiteral(_)
            | Expression::StringLiteral(_)
            | Expression::BooleanLiteral(_)
            | Expression::NullLiteral(_)
            | Expression::IntervalLiteral(_)
            | Expression::Parameter(_) => Ok(()),
            Expression::Infix(infix) => {
                if infix.op_type == InfixOperator::Other {
                    return Err("an operator outside the family");
                }
                if let Some((row, sq, _)) = row_subquery(infix) {
                    if !subqueries {
                        return Err("a subquery outside WHERE and the subquery blocks");
                    }
                    self.expression(row, scopes, site, found)?;
                    *found = true;
                    return self.block(&sq.subquery, scopes + 1, true);
                }
                walk(&infix.left)?;
                walk(&infix.right)
            }
            Expression::Prefix(prefix) => {
                if prefix.op_type == PrefixOperator::Other {
                    return Err("a prefix operator outside the family");
                }
                walk(&prefix.right)
            }
            Expression::Between(between) => {
                walk(&between.expr)?;
                walk(&between.lower)?;
                walk(&between.upper)
            }
            Expression::In(in_expr) => {
                let list = match &*in_expr.right {
                    Expression::List(list) => &list.elements,
                    Expression::ExpressionList(list) => &list.expressions,
                    Expression::ScalarSubquery(sq) => {
                        if !subqueries {
                            return Err("a subquery outside WHERE and the subquery blocks");
                        }
                        self.expression(&in_expr.left, scopes, site, found)?;
                        *found = true;
                        return self.block(&sq.subquery, scopes + 1, false);
                    }
                    _ => return Err("IN over something other than a list"),
                };
                walk(&in_expr.left)?;
                list.iter().try_for_each(walk)
            }
            Expression::Like(like) => {
                walk(&like.left)?;
                walk(&like.pattern)?;
                like.escape.as_deref().map_or(Ok(()), walk)
            }
            Expression::Case(case) => {
                if let Some(value) = case.value.as_deref() {
                    walk(value)?;
                }
                for when in &case.when_clauses {
                    walk(&when.condition)?;
                    walk(&when.then_result)?;
                }
                case.else_value.as_deref().map_or(Ok(()), walk)
            }
            Expression::Cast(cast) => walk(&cast.expr),
            Expression::List(list) => list.elements.iter().try_for_each(walk),
            Expression::ExpressionList(list) => list.expressions.iter().try_for_each(walk),
            // A modifier on a call to no aggregate was refused before the walk
            Expression::FunctionCall(call) => {
                if is_aggregate_function(&call.function) {
                    // One where the rows are not grouped is the compiler's error
                    return match site {
                        Site::Grouped | Site::GroupedOutput | Site::GroupedList => {
                            self.aggregate_call(call, scopes, site, found)
                        }
                        _ => Ok(()),
                    };
                }
                call.arguments.iter().try_for_each(walk)
            }
            Expression::ScalarSubquery(sq) => {
                if !subqueries {
                    return Err("a subquery outside WHERE and the subquery blocks");
                }
                *found = true;
                self.block(&sq.subquery, scopes + 1, true)
            }
            Expression::Exists(exists) => {
                if !subqueries {
                    return Err("a subquery outside WHERE and the subquery blocks");
                }
                *found = true;
                self.existence_block(&exists.subquery, scopes + 1)
            }
            Expression::AllAny(all_any) => {
                if !subqueries {
                    return Err("a subquery outside WHERE and the subquery blocks");
                }
                if QuantifiedMembers::operator(&all_any.operator).is_none() {
                    return Err("an operator outside the family");
                }
                self.expression(&all_any.left, scopes, site, found)?;
                *found = true;
                self.block(&all_any.subquery, scopes + 1, false)
            }
            Expression::Window(window) => {
                let inner = match site {
                    Site::Rows => Site::Subqueries,
                    Site::GroupedList => Site::GroupedOutput,
                    _ => return Err("a window function outside the SELECT list"),
                };
                let call = &window.function;
                let read = (call.arguments.iter())
                    .filter(|arg| !matches!(arg, Expression::Star(_)))
                    .chain(call.filter.as_deref())
                    .chain(call.order_by.iter().map(|o| &o.expression));
                for expr in read {
                    self.expression(expr, scopes, inner, found)?;
                }
                let over = (
                    &window.partition_by[..],
                    &window.order_by[..],
                    &window.frame,
                );
                self.window(over, scopes, inner, found)
            }
            _ => Err("an expression form outside the family"),
        }
    }

    /// A window's PARTITION BY and ORDER BY keys, read at `inner`, and its
    /// frame offsets, read once for the call
    fn window(
        &self,
        (partition_by, order_by, frame): (
            &'a [Expression],
            &'a [OrderByExpression],
            &'a Option<WindowFrame>,
        ),
        scopes: usize,
        inner: Site,
        found: &mut bool,
    ) -> std::result::Result<(), OutOfFamily> {
        for expr in partition_by
            .iter()
            .chain(order_by.iter().map(|o| &o.expression))
        {
            self.expression(expr, scopes, inner, found)?;
        }
        for offset in frame.iter().flat_map(WindowFrame::offsets) {
            self.expression(offset, scopes, Site::Subqueries, found)?;
        }
        Ok(())
    }

    /// One subquery block whose chain holds `scopes` scopes; the values it
    /// selects are counted where it is prepared, its stars expanded
    fn block(
        &self,
        sq: &'a SelectStatement,
        scopes: usize,
        counts_rows: bool,
    ) -> std::result::Result<(), OutOfFamily> {
        if scopes > MAX_SCOPES {
            return Err("more than 32 scopes in a chain");
        }
        let registry = global_registry();
        if statement_form_block(sq, counts_rows, false, registry) {
            return self.derived(sq);
        }
        let columns = || {
            sq.columns
                .iter()
                .filter(|c| !matches!(c, Expression::Star(_) | Expression::QualifiedStar(_)))
                .map(unaliased)
        };
        self.order(sq, scopes, false)?;
        self.block_from(sq.table_expr.as_deref())?;
        let mut found = false;
        for column in columns() {
            self.expression(column, scopes, list_site(sq), &mut found)?;
        }
        self.grouping(sq, scopes)?;
        match sq.where_clause.as_deref() {
            Some(where_clause) => {
                self.expression(where_clause, scopes, Site::Subqueries, &mut found)
            }
            None => Ok(()),
        }
    }

    /// A block's DISTINCT ON and ORDER BY keys, values over its row and the
    /// enclosing ones, an ORDER BY position naming an item: no subquery in a
    /// key that chooses no row; one only a statement reads (`statement_order`)
    /// runs as a statement block instead
    fn order(
        &self,
        sq: &'a SelectStatement,
        scopes: usize,
        exists: bool,
    ) -> std::result::Result<(), OutOfFamily> {
        // Keys that choose no row are bound but never computed
        let chooses =
            !exists && (sq.limit.is_some() || sq.offset.is_some() || !sq.distinct_on.is_empty());
        if !chooses
            && sq
                .order_by
                .iter()
                .any(|ob| mentions_subquery(&ob.expression))
        {
            return Err("a subquery block's ORDER BY key holding a subquery without LIMIT");
        }
        let mut found = false;
        let keys = sq
            .order_by
            .iter()
            .map(|ob| &ob.expression)
            .chain(&sq.distinct_on);
        for key in keys {
            self.expression(key, scopes, Site::Values, &mut found)?;
        }
        Ok(())
    }

    /// A grouped block's GROUP BY items read values; its HAVING aggregates
    fn grouping(
        &self,
        sq: &'a SelectStatement,
        scopes: usize,
    ) -> std::result::Result<(), OutOfFamily> {
        let mut found = false;
        for item in &sq.group_by.columns {
            self.expression(item, scopes, Site::Values, &mut found)?;
        }
        match sq.having.as_deref() {
            Some(having) => self.expression(having, scopes, Site::Grouped, &mut found),
            None => Ok(()),
        }
    }

    /// An aggregate call at `site`, and an argument after the first is a
    /// literal: what a block's call reads per row holds values, and what
    /// the statement's own call reads may hold subqueries too
    fn aggregate_call(
        &self,
        call: &'a FunctionCall,
        scopes: usize,
        site: Site,
        found: &mut bool,
    ) -> std::result::Result<(), OutOfFamily> {
        let inputs = match site {
            Site::GroupedOutput | Site::GroupedList => Site::Subqueries,
            _ => Site::Values,
        };
        let mut values = |e: &'a Expression| self.expression(e, scopes, inputs, found);
        let mut arguments = call.arguments.iter();
        match arguments.next() {
            None | Some(Expression::Star(_)) => {}
            Some(first) => values(first)?,
        }
        // An argument after the first is one value: the statement's own call
        // reads a subquery there once, a block's call its slots per call
        arguments.try_for_each(&mut values)?;
        if let Some(filter) = call.filter.as_deref() {
            values(filter)?;
        }
        call.order_by.iter().try_for_each(|o| values(&o.expression))
    }

    /// The block of an EXISTS: its SELECT list is never evaluated, but its
    /// WHERE may read an alias of it, and an aggregate in it decides the
    /// row count, so the list holds the family's forms too
    fn existence_block(
        &self,
        sq: &'a SelectStatement,
        scopes: usize,
    ) -> std::result::Result<(), OutOfFamily> {
        if scopes > MAX_SCOPES {
            return Err("more than 32 scopes in a chain");
        }
        let registry = global_registry();
        if statement_form_block(sq, false, true, registry) {
            return self.derived(sq);
        }
        self.order(sq, scopes, true)?;
        self.block_from(sq.table_expr.as_deref())?;
        let star = |c: &Expression| matches!(c, Expression::Star(_) | Expression::QualifiedStar(_));
        let mut found = false;
        for column in &sq.columns {
            if !star(column) {
                self.expression(unaliased(column), scopes, list_site(sq), &mut found)?;
            }
        }
        self.grouping(sq, scopes)?;
        match sq.where_clause.as_deref() {
            Some(where_clause) => {
                self.expression(where_clause, scopes, Site::Subqueries, &mut found)
            }
            None => Ok(()),
        }
    }
}

/// Whether `sq` orders by position over a star a NATURAL or USING join
/// merges, whose width only its run knows
fn orders_by_merged_star_position(sq: &SelectStatement) -> bool {
    sq.table_expr.as_deref().is_some_and(merges_columns)
        && sq
            .columns
            .iter()
            .any(|c| matches!(c, Expression::Star(_) | Expression::QualifiedStar(_)))
        && crate::parser::scope::order_position_outside(sq, Some(0)).is_some()
}

/// Whether `from` holds a NATURAL or USING join, whose run merges columns
fn merges_columns(from: &Expression) -> bool {
    match from {
        Expression::JoinSource(join) => {
            join.join_type.to_uppercase().contains("NATURAL")
                || !join.using_columns.is_empty()
                || merges_columns(&join.left)
                || merges_columns(&join.right)
        }
        _ => false,
    }
}

/// What an expression of the family may hold where it stands
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Site {
    /// Subqueries: a WHERE, or the SELECT list of a block that does not group
    Subqueries,
    /// Neither subqueries nor aggregates
    Values,
    /// Aggregate calls: a grouped block's SELECT list and HAVING
    Grouped,
    /// A grouped statement's own SELECT list and HAVING: aggregate calls,
    /// and subqueries outside them
    GroupedOutput,
    /// The SELECT list of a statement that does not group: subqueries and
    /// window functions
    Rows,
    /// A grouped statement's own SELECT list: what `GroupedOutput` holds,
    /// and window functions
    GroupedList,
}

/// Whether a block aggregates its rows: it groups, has HAVING, or its
/// SELECT list calls an aggregate
pub(super) fn grouped_block(sq: &SelectStatement) -> bool {
    !sq.group_by.columns.is_empty()
        || matches!(sq.group_by.modifier, GroupByModifier::GroupingSets(_))
        || sq.having.is_some()
        || sq.columns.iter().any(expression_contains_aggregate)
}

/// A block whose SELECT list or ORDER BY computes a window function, which
/// runs as one statement for each call
pub(super) fn windowed_block(sq: &SelectStatement) -> bool {
    sq.columns
        .iter()
        .chain(sq.order_by.iter().map(|ob| &ob.expression))
        .any(QueryClassification::expression_has_window_function)
}

/// A block that runs as one statement: one `clause_block` names, or one
/// whose ORDER BY, DISTINCT ON, LIMIT or OFFSET only a statement reads
fn statement_form_block(
    sq: &SelectStatement,
    counts_rows: bool,
    exists: bool,
    registry: &FunctionRegistry,
) -> bool {
    clause_block(sq, counts_rows)
        || statement_order(sq, registry)
        || volatile_alias_keys(sq, registry, None, exists)
}

/// A block a statement runs for its clauses: one `clause_form` names, or
/// one `grouped_with_subquery` names
pub(super) fn clause_block(sq: &SelectStatement, counts_rows: bool) -> bool {
    clause_form(sq, counts_rows) || grouped_with_subquery(sq)
}

/// A block whose rows its clauses choose: a windowed one, or one holding its
/// own WITH, a set operation, ROLLUP, CUBE, grouping sets, a WINDOW clause
/// or a DISTINCT that changes its answer, which it does only where something
/// counts its rows: a value block (`counts_rows`), a LIMIT or an OFFSET
fn clause_form(sq: &SelectStatement, counts_rows: bool) -> bool {
    let counted = counts_rows || sq.limit.is_some() || sq.offset.is_some();
    windowed_block(sq)
        || sq.with.is_some()
        || !sq.set_operations.is_empty()
        || (sq.distinct && sq.distinct_on.is_empty() && counted)
        || !matches!(sq.group_by.modifier, GroupByModifier::None)
        || !sq.window_defs.is_empty()
}

/// Whether the statement path drops an EXISTS block's ORDER BY
pub(super) fn exists_drops_order(sq: &SelectStatement) -> bool {
    let star_position = sq
        .columns
        .iter()
        .any(|c| matches!(c, Expression::Star(_) | Expression::QualifiedStar(_)))
        && sq
            .distinct_on
            .iter()
            .any(|key| matches!(key, Expression::IntegerLiteral(_)));
    !clause_form(sq, false)
        && !star_position
        && !orders_by_merged_star_position(sq)
        && !(grouped_block(sq)
            && !sq.order_by.is_empty()
            && (grouped_with_subquery(sq)
                || sq
                    .order_by
                    .iter()
                    .any(|ob| mentions_subquery(&ob.expression))))
}

/// Whether the EXISTS statement rewrites its SELECT list
pub(super) fn exists_rewrites_items(sq: &SelectStatement, drops_order: bool) -> bool {
    drops_order && !matches!(sq.table_expr.as_deref(), Some(Expression::JoinSource(_)))
}

/// A grouped block whose SELECT list, HAVING or GROUP BY holds a subquery,
/// which a block's aggregation does not run
pub(super) fn grouped_with_subquery(sq: &SelectStatement) -> bool {
    grouped_block(sq)
        && sq
            .columns
            .iter()
            .map(unaliased)
            .chain(sq.having.as_deref())
            .chain(&sq.group_by.columns)
            .any(mentions_subquery)
}

/// A block's DISTINCT ON, ORDER BY, LIMIT or OFFSET only a statement reads:
/// any of them on a grouped block, a count that is not statement constant, a
/// DISTINCT ON position, or an ORDER BY or DISTINCT ON key holding a subquery
pub(super) fn statement_order(sq: &SelectStatement, registry: &FunctionRegistry) -> bool {
    if sq.order_by.is_empty()
        && sq.distinct_on.is_empty()
        && sq.limit.is_none()
        && sq.offset.is_none()
    {
        return false;
    }
    if grouped_block(sq) {
        return true;
    }
    let counts = [sq.limit.as_deref(), sq.offset.as_deref()];
    if !counts
        .into_iter()
        .flatten()
        .all(|count| statement_constant(count, registry))
    {
        return true;
    }
    sq.order_by
        .iter()
        .any(|key| mentions_subquery(&key.expression))
        || sq
            .distinct_on
            .iter()
            .any(|key| matches!(key, Expression::IntegerLiteral(_)) || mentions_subquery(key))
        || function_keys_read_drawing_item(sq, registry)
}

/// A key that sent an uncounted table function to the statement path,
/// where its range is narrowed per call, even when a source column shadows
/// the alias
fn function_keys_read_drawing_item(sq: &SelectStatement, registry: &FunctionRegistry) -> bool {
    if sq.limit.is_some()
        || sq.offset.is_some()
        || !matches!(
            sq.table_expr.as_deref(),
            Some(Expression::FunctionTableSource(_))
        )
    {
        return false;
    }
    let draws = |name: &str| {
        sq.columns.iter().any(|column| {
            matches!(column, Expression::Aliased(item)
                if item.alias.value_lower == name && volatile(&item.expression, registry))
        })
    };
    sq.order_by
        .iter()
        .any(|ob| !order_by_names_an_alias(&ob.expression, sq) && names_any(&ob.expression, &draws))
        || sq.distinct_on.iter().any(|key| names_any(key, &draws))
}

/// A key that chooses rows and needs a volatile item, which the cut would
/// evaluate again for an expression key or for a DISTINCT ON alias
pub(super) fn volatile_alias_keys(
    sq: &SelectStatement,
    registry: &FunctionRegistry,
    columns: Option<&[String]>,
    exists: bool,
) -> bool {
    let uncounted = sq.limit.is_none() && sq.offset.is_none();
    if (uncounted && exists) || ((sq.order_by.is_empty() || uncounted) && sq.distinct_on.is_empty())
    {
        return false;
    }
    let aliases = Executor::build_alias_map_excluding(&sq.columns, columns);
    let reads = |key: &Expression| {
        !aliases.is_empty()
            && names_any(key, &|name| {
                aliases
                    .get(name)
                    .is_some_and(|item| expression_draws_per_call(item, registry))
            })
    };
    sq.order_by
        .iter()
        .any(|ob| !order_by_names_an_alias(&ob.expression, sq) && reads(&ob.expression))
        || sq.distinct_on.iter().any(|key| {
            if order_by_names_an_alias(key, sq) {
                expression_draws_per_call(
                    &bound_key(key, sq, columns.unwrap_or_default()),
                    registry,
                )
            } else {
                reads(key)
            }
        })
}

impl Executor {
    /// Whether `stmt` belongs to the prepared family, or why not. Decided
    /// from its syntax and the catalog only, before anything is bound
    pub(crate) fn prepared_family(
        &self,
        stmt: &SelectStatement,
        shape: &QueryClassification,
    ) -> std::result::Result<(), OutOfFamily> {
        self.family(stmt, shape, true)
    }

    /// Whether the runner reads `stmt`, a statement over one source that
    /// may hold no subquery, or why not
    pub(crate) fn planned_family(
        &self,
        stmt: &SelectStatement,
        shape: &QueryClassification,
    ) -> std::result::Result<(), OutOfFamily> {
        if matches!(stmt.table_expr.as_deref(), Some(Expression::JoinSource(_))) {
            return Err("a join");
        }
        self.family(stmt, shape, false)
    }

    /// [`Self::prepared_family`], which with `needs_subquery` takes only a
    /// statement holding one; `shape` is `stmt`'s classification
    fn family(
        &self,
        stmt: &SelectStatement,
        shape: &QueryClassification,
        needs_subquery: bool,
    ) -> std::result::Result<(), OutOfFamily> {
        // A statement the runner aggregates computes its SELECT list and
        // ORDER BY over its groups, as the aggregation does on any source
        let aggregates = PreparedSelect::runs_aggregate(stmt, shape);
        if !aggregates && QueryClassification::groups(stmt) {
            return Err("a clause outside the family");
        }
        // The window step runs no subquery of a WINDOW definition; the
        // grouped family's blocks do
        let definitions = Executor::used_window_defs(stmt);
        if !aggregates
            && definitions
                .iter()
                .any(|def| def.expressions().any(mentions_subquery))
        {
            return Err("a WINDOW definition holding a subquery");
        }
        // One whose groups a subquery reads is the grouped family's
        if !aggregates && PreparedSelect::aggregates(stmt) {
            return Err("an aggregate whose output holds a subquery");
        }
        let family = Family {
            executor: self,
            blocks: RefCell::new(SmallVec::new()),
        };
        let mut found = false;
        if let Some(where_clause) = stmt.where_clause.as_deref() {
            family.expression(where_clause, 1, Site::Subqueries, &mut found)?;
        }
        // A statement that does not aggregate computes its windows over the
        // rows it reads, a set operation's over its first branch's, when no
        // item or key holds a subquery the window step would run
        let list = match !aggregates && shape.has_window_functions && !shape.output_has_subqueries {
            true => Site::Rows,
            false => Site::Subqueries,
        };
        for column in stmt.columns.iter().filter(|_| !aggregates) {
            if !matches!(column, Expression::Star(_) | Expression::QualifiedStar(_)) {
                family.expression(unaliased(column), 1, list, &mut found)?;
            }
        }
        // A set operation's ORDER BY is the whole one's, over its rows
        if !stmt.set_operations.is_empty() {
            if stmt
                .order_by
                .iter()
                .any(|ob| mentions_subquery(&ob.expression))
            {
                return Err("an ORDER BY subquery over a set operation");
            }
            // The first branch's DISTINCT ON keys are its own
            for key in stmt.distinct_on.iter().filter(|_| !aggregates) {
                family.expression(key, 1, Site::Subqueries, &mut found)?;
            }
        } else if !aggregates {
            // A DISTINCT ON key is computed for each row as an ORDER BY key is
            for key in stmt
                .order_by
                .iter()
                .map(|ob| &ob.expression)
                .chain(&stmt.distinct_on)
            {
                family.expression(key, 1, list, &mut found)?;
            }
        }
        family.statement_from(stmt.table_expr.as_deref(), &mut found)?;
        if needs_subquery && !found {
            return Err("no WHERE, SELECT list, ORDER BY or DISTINCT ON subquery");
        }
        family.catalog()
    }

    /// Whether `stmt`, as `classification` says, is a statement the grouped
    /// family may take, which `grouped_family` then decides
    pub(crate) fn grouped_family_reach(
        stmt: &SelectStatement,
        classification: &QueryClassification,
    ) -> bool {
        let rows_where = classification.where_has_subqueries
            && !matches!(stmt.table_expr.as_deref(), Some(Expression::JoinSource(_)));
        let grouped_keys = (classification.has_aggregation || classification.has_window_functions)
            && stmt
                .order_by
                .iter()
                .any(|ob| Self::has_subqueries(&ob.expression));
        let distinct_on = stmt.distinct_on.iter().any(Self::has_subqueries);
        let source = source_values(stmt.table_expr.as_deref()).is_some();
        (classification.has_aggregation || classification.has_window_functions)
            && (classification.grouped_has_subqueries
                || rows_where
                || grouped_keys
                || distinct_on
                || source)
    }

    /// Whether `stmt` groups its rows or has window functions, and holds
    /// subqueries in its SELECT list, HAVING, GROUP BY or DISTINCT ON, in the
    /// ORDER BY of one that groups without windows, or in the WHERE of one
    /// that does not join, all of the family's forms, or why not
    pub(crate) fn grouped_family(
        &self,
        stmt: &SelectStatement,
    ) -> std::result::Result<(), OutOfFamily> {
        let grouped = grouped_block(stmt);
        // A grouped statement's DISTINCT ON key runs as an item, its windows
        // too, and an ORDER BY window as a hidden item the window path adds
        let windowed = stmt
            .columns
            .iter()
            .chain(stmt.distinct_on.iter().filter(|_| grouped))
            .chain(stmt.order_by.iter().map(|ob| &ob.expression))
            .any(QueryClassification::expression_has_window_function);
        if !grouped && !windowed {
            return Err("a statement that neither groups nor has window functions");
        }
        // The windows run over the groups when the statement aggregates first
        if windowed && grouped != get_classification(stmt).has_aggregation {
            return Err("windows over a grouping the aggregation does not run");
        }
        // A set operation's ORDER BY, LIMIT and OFFSET are the whole one's,
        // read over its rows once the blocks gave the first branch's
        let whole = stmt.set_operations.is_empty();
        // A key holding a subquery is computed for each group or row
        let keys: SmallVec<[&Expression; 2]> = stmt
            .order_by
            .iter()
            .map(|ob| &ob.expression)
            .filter(|key| whole && mentions_subquery(key))
            .collect();
        let windows = Executor::used_window_defs(stmt);
        let family = Family {
            executor: self,
            blocks: RefCell::new(SmallVec::new()),
        };
        let mut found = false;
        let list = if grouped {
            Site::GroupedList
        } else {
            Site::Rows
        };
        for column in &stmt.columns {
            if !matches!(column, Expression::Star(_) | Expression::QualifiedStar(_)) {
                family.expression(unaliased(column), 1, list, &mut found)?;
            }
        }
        // A named window's keys are read as an OVER's own
        let over = if grouped {
            Site::GroupedOutput
        } else {
            Site::Subqueries
        };
        for def in &windows {
            let window = (&def.partition_by[..], &def.order_by[..], &def.frame);
            family.window(window, 1, over, &mut found)?;
        }
        if let Some(having) = stmt.having.as_deref() {
            family.expression(having, 1, Site::GroupedOutput, &mut found)?;
        }
        // A key's window functions run as items do
        for key in keys {
            family.expression(key, 1, list, &mut found)?;
        }
        // A DISTINCT ON key is computed as a SELECT item of the statement is
        for key in &stmt.distinct_on {
            family.expression(key, 1, list, &mut found)?;
        }
        for item in grouping_items(stmt) {
            family.expression(item, 1, Site::Subqueries, &mut found)?;
        }
        // The WHERE runs as the statement's blocks too, unless a join's path
        // asks it
        let joined = matches!(stmt.table_expr.as_deref(), Some(Expression::JoinSource(_)));
        if !joined {
            found |= stmt.where_clause.as_deref().is_some_and(mentions_subquery);
        }
        found |= source_values(stmt.table_expr.as_deref()).is_some();
        if !found {
            return Err("no clause the blocks run holds a subquery");
        }
        // A join's rows pass its ON and WHERE as the join path asks them
        match stmt.table_expr.as_deref() {
            Some(Expression::JoinSource(_)) => {}
            table_expr => {
                if let Some(where_clause) = stmt.where_clause.as_deref() {
                    family.expression(where_clause, 1, Site::Subqueries, &mut found)?;
                }
                family.statement_from(table_expr, &mut found)?;
            }
        }
        family.catalog()
    }
}
