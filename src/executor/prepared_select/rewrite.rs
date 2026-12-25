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

/// What a block's SELECT list may hold
pub(super) fn list_site(sq: &SelectStatement) -> Site {
    if grouped_block(sq) {
        Site::Grouped
    } else {
        Site::Subqueries
    }
}

/// The comparison `op` makes of two rows
fn row_comparison(op: InfixOperator) -> Option<RowComparison> {
    Some(match op {
        InfixOperator::Equal => RowComparison::Eq,
        InfixOperator::NotEqual => RowComparison::Ne,
        InfixOperator::LessThan => RowComparison::Lt,
        InfixOperator::LessEqual => RowComparison::Le,
        InfixOperator::GreaterThan => RowComparison::Gt,
        InfixOperator::GreaterEqual => RowComparison::Ge,
        InfixOperator::IsDistinctFrom => RowComparison::Distinct,
        InfixOperator::IsNotDistinctFrom => RowComparison::NotDistinct,
        _ => return None,
    })
}

/// `(a, b) op (SELECT x, y ..)`, either way round: the row, the block, and
/// the comparison with the row on its left
pub(super) fn row_subquery(
    infix: &InfixExpression,
) -> Option<(&Expression, &ScalarSubquery, RowComparison)> {
    let comparison = row_comparison(infix.op_type)?;
    match (&*infix.left, &*infix.right) {
        (row, Expression::ScalarSubquery(sq)) if width(row) > 1 => Some((row, sq, comparison)),
        (Expression::ScalarSubquery(sq), row) if width(row) > 1 => {
            Some((row, sq, comparison.flipped()))
        }
        _ => None,
    }
}

/// `infix` with its row and its block replaced, each on its side
pub(super) fn row_against(
    infix: &InfixExpression,
    row: Expression,
    block: &ScalarSubquery,
    mark: Box<SelectStatement>,
) -> Expression {
    let block = Expression::ScalarSubquery(ScalarSubquery {
        token: block.token.clone(),
        subquery: mark,
    });
    let (left, right) = match &*infix.right {
        Expression::ScalarSubquery(_) => (row, block),
        _ => (block, row),
    };
    Expression::Infix(InfixExpression {
        token: infix.token.clone(),
        left: Box::new(left),
        operator: infix.operator.clone(),
        op_type: infix.op_type,
        right: Box::new(right),
    })
}

/// The values `expr` holds: a row's, `(a, b)`, else one
pub(super) fn width(expr: &Expression) -> usize {
    match expr {
        Expression::List(list) => list.elements.len().max(1),
        Expression::ExpressionList(list) => list.expressions.len().max(1),
        _ => 1,
    }
}

/// Whether `expr` reads a bare name passing `matches` on every row: only
/// through places the compiled program always runs, a FROM-less block's
/// item among them; any other form reads it on no row it can be sure of
fn reads_always(expr: &Expression, matches: &impl Fn(&str) -> bool) -> bool {
    use InfixOperator as I;
    let read = |expr: &Expression| reads_always(expr, matches);
    let first = |expr: Option<&Expression>| expr.is_some_and(read);
    let block_reads = |s: &SelectStatement| {
        let whole = s.table_expr.is_none()
            && s.with.is_none()
            && s.where_clause.is_none()
            && s.group_by.columns.is_empty()
            && s.having.is_none()
            && s.order_by.is_empty()
            && s.limit.is_none()
            && s.offset.is_none()
            && s.set_operations.is_empty()
            && s.prepared.is_none();
        whole && s.columns.iter().any(read)
    };
    match expr {
        Expression::Identifier(id) => matches(&id.value_lower),
        Expression::Aliased(aliased) => read(&aliased.expression),
        Expression::Prefix(prefix) => read(&prefix.right),
        Expression::Cast(cast) => read(&cast.expr),
        // A row is compared value by value, each one run
        Expression::List(_) | Expression::ExpressionList(_) => {
            row_values(expr).is_some_and(|values| values.iter().any(read))
        }
        Expression::Infix(infix) => match infix.op_type {
            I::And | I::Or | I::Is | I::IsNot => read(&infix.left),
            I::Equal
            | I::NotEqual
            | I::LessThan
            | I::LessEqual
            | I::GreaterThan
            | I::GreaterEqual
            | I::IsDistinctFrom
            | I::IsNotDistinctFrom
            | I::Add
            | I::Subtract
            | I::Multiply
            | I::Divide
            | I::Modulo
            | I::Concat
            | I::BitwiseAnd
            | I::BitwiseOr
            | I::BitwiseXor
            | I::LeftShift
            | I::RightShift
            | I::Xor
            | I::JsonAccess
            | I::JsonAccessText
            | I::VectorDistance => read(&infix.left) || read(&infix.right),
            _ => false,
        },
        Expression::In(list) => match &*list.right {
            Expression::ScalarSubquery(_) => read(&list.left) || read(&list.right),
            // An empty list runs nothing
            members => row_values(members).is_some_and(|members| {
                !members.is_empty() && (read(&list.left) || members.iter().any(read))
            }),
        },
        Expression::AllAny(set) => read(&set.left) || block_reads(&set.subquery),
        Expression::Between(between) => {
            read(&between.expr) || read(&between.lower) || read(&between.upper)
        }
        Expression::Like(like) => {
            read(&like.left)
                || read(&like.pattern)
                || (like.reads_escape() && like.escape.as_deref().is_some_and(read))
        }
        Expression::Case(case) => {
            first(case.value.as_deref()) || first(case.when_clauses.first().map(|w| &w.condition))
        }
        Expression::FunctionCall(call)
            if call.is_distinct || call.filter.is_some() || !call.order_by.is_empty() =>
        {
            false
        }
        Expression::FunctionCall(call) => match call.function.to_uppercase().as_str() {
            "COALESCE" => first(call.arguments.first()),
            "GROUPING" => false,
            "NULLIF" | "GREATEST" | "LEAST" => call.arguments.iter().any(read),
            name if global_registry().is_scalar(name) => call.arguments.iter().any(read),
            _ => false,
        },
        Expression::ScalarSubquery(block) => block_reads(&block.subquery),
        _ => false,
    }
}

/// `expr` with what `hide` gives in place of each `RANDOM()` it calls outside
/// aggregates, windows, subqueries and the expressions `grouped`, which a key
/// reads whole from its group. The call cannot fail, so a row that draws it
/// for a key that never reads it answers the same; one written with an
/// argument is an error, left where the key reads it
fn with_draws_hidden(
    expr: &Expression,
    grouped: &[ExprKey],
    hide: &mut dyn FnMut(&Expression) -> Expression,
) -> Expression {
    if !grouped.is_empty() && grouped.contains(&ExprKey::of(expr)) {
        return expr.clone();
    }
    match expr {
        Expression::FunctionCall(call)
            if call.arguments.is_empty() && call.function.eq_ignore_ascii_case("RANDOM") =>
        {
            hide(expr)
        }
        Expression::FunctionCall(call) if global_registry().is_aggregate(&call.function) => {
            expr.clone()
        }
        Expression::Window(_) => expr.clone(),
        _ => {
            let mapped = expr.try_map_children(&mut |child| {
                Ok::<_, std::convert::Infallible>(with_draws_hidden(child, grouped, hide))
            });
            match mapped {
                Ok(mapped) => mapped,
                Err(never) => match never {},
            }
        }
    }
}

/// The values of the row `expr` as written, `(a, b)`
fn row_values(expr: &Expression) -> Option<&[Expression]> {
    match expr {
        Expression::List(list) => Some(&list.elements),
        Expression::ExpressionList(list) => Some(&list.expressions),
        _ => None,
    }
}

/// A block selecting other than the `width` values its place takes is an
/// error: a value or a member is never read from part of the block's row
pub(super) fn block_width(selected: usize, width: usize) -> Result<()> {
    match selected == width {
        true => Ok(()),
        false => Err(Error::invalid_argument(format!(
            "a subquery selects {selected} values where its place takes {width}"
        ))),
    }
}

/// `items` with each star written as the columns of `scope`, a block's one
/// source, each read by its position: names may repeat or read as a
/// literal; None when no item is a star
pub(super) fn star_items(
    items: &[Expression],
    scope: &ScopeTable,
) -> Result<Option<Vec<Expression>>> {
    let star =
        |item: &Expression| matches!(item, Expression::Star(_) | Expression::QualifiedStar(_));
    if !items.iter().any(star) {
        return Ok(None);
    }
    let name = scope.tables.first().and_then(|(name, _)| name.as_deref());
    let mut written = Vec::with_capacity(items.len() + scope.lower.len());
    for item in items {
        match item {
            Expression::Star(_) => {}
            Expression::QualifiedStar(star)
                if name.is_some_and(|name| star.qualifier.to_lowercase() == name) => {}
            Expression::QualifiedStar(star) => {
                return Err(Error::invalid_argument(unknown_qualifier(&star.qualifier)))
            }
            item => {
                written.push(item.clone());
                continue;
            }
        }
        written.extend(
            star_columns(scope, scope.lower.len())
                .into_iter()
                .map(|index| {
                    let column = &scope.lower[index];
                    Expression::Column(ColumnRef {
                        index: index as u32,
                        name: ident(column, column),
                    })
                }),
        );
    }
    Ok(Some(written))
}

/// `stmt`, its stars expanded by `star_items`, with each star column read
/// by its name, quoted, as a statement run of the block binds it
pub(super) fn named_star_columns(stmt: &SelectStatement, scope: &ScopeTable) -> SelectStatement {
    let source = scope.tables.first().and_then(|(name, _)| name.as_deref());
    let named = |value: &str, lower: &str| Identifier {
        quoted: true,
        ..ident(value, lower)
    };
    let columns = stmt
        .columns
        .iter()
        .map(|item| match item {
            Expression::Column(column) => {
                let at = column.index as usize;
                let name = named(&scope.columns[at], &scope.lower[at]);
                match source {
                    None => Expression::Identifier(name),
                    Some(source) => Expression::QualifiedIdentifier(QualifiedIdentifier {
                        qualifier: ident(source, source),
                        name,
                    }),
                }
            }
            item => item.clone(),
        })
        .collect();
    SelectStatement {
        columns,
        ..stmt.clone()
    }
}

/// A set operation's first branch, which runs without the whole one's
/// ORDER BY, LIMIT and OFFSET, limited only where the whole one bounds the
/// branch: to LIMIT + OFFSET rows, the bound each run sets; any other
/// statement as it is
pub(super) fn first_branch(mut stmt: SelectStatement) -> SelectStatement {
    if stmt.set_operations.is_empty() {
        return stmt;
    }
    let bounded = bounds_first_branch(&stmt);
    let limit = match (stmt.limit.take(), stmt.offset.take()) {
        (Some(limit), None) if bounded => Some(limit),
        (Some(limit), Some(offset)) if bounded => Some(Box::new(Expression::Infix(
            InfixExpression::new(stmt.token.clone(), limit, "+", offset),
        ))),
        _ => None,
    };
    SelectStatement {
        set_operations: Vec::new(),
        order_by: Vec::new(),
        limit,
        offset: None,
        ..stmt
    }
}

/// Whether a set operation needs at most LIMIT + OFFSET rows from each of
/// its branches: every one a UNION ALL, without ORDER BY or DISTINCT
pub(crate) fn bounds_first_branch(stmt: &SelectStatement) -> bool {
    stmt.set_operations
        .iter()
        .all(|op| matches!(op.operation, SetOperationType::UnionAll))
        && stmt.order_by.is_empty()
        && !stmt.distinct
}

/// [`first_branch`] of a borrowed statement, copied only for a set operation
pub(crate) fn first_branch_of(stmt: &SelectStatement) -> std::borrow::Cow<'_, SelectStatement> {
    match stmt.set_operations.is_empty() {
        true => std::borrow::Cow::Borrowed(stmt),
        false => std::borrow::Cow::Owned(first_branch(stmt.clone())),
    }
}

/// [`first_branch_of`] as a prepared select runs it, without the whole set
/// operation's DISTINCT ON too, which reads its rows by their columns, and
/// whether there is one, which the branch's layout then binds
pub(crate) fn prepared_branch(
    stmt: &SelectStatement,
) -> (std::borrow::Cow<'_, SelectStatement>, bool) {
    let keyed = !stmt.set_operations.is_empty() && !stmt.distinct_on.is_empty();
    let branch = match first_branch_of(stmt) {
        // The DISTINCT that marks a DISTINCT ON goes with it, or the branch
        // would drop its repeated rows before the set operation reads them
        std::borrow::Cow::Owned(branch) if keyed => std::borrow::Cow::Owned(SelectStatement {
            distinct: false,
            distinct_on: Vec::new(),
            ..branch
        }),
        branch => branch,
    };
    (branch, keyed)
}

/// `stmt`, a SELECT DISTINCT of columns of `schema`, as the GROUP BY of
/// them, which gives the same rows and the grouped reads; None otherwise,
/// and where DISTINCT reads better: one column without a WHERE (its
/// distinct values), a LIMIT without ORDER BY (it stops early)
pub(super) fn distinct_as_grouping(
    stmt: &SelectStatement,
    schema: &Schema,
) -> Option<SelectStatement> {
    if !stmt.distinct
        || stmt.limit.is_some() && stmt.order_by.is_empty()
        || !stmt.distinct_on.is_empty()
        || !stmt.set_operations.is_empty()
        || !stmt.group_by.columns.is_empty()
        || !matches!(stmt.group_by.modifier, GroupByModifier::None)
        || stmt.having.is_some()
    {
        return None;
    }
    let shape = get_classification(stmt);
    // A subquery leaves the rows to the run, which holds them all to group
    if shape.has_aggregation
        || shape.has_window_functions
        || shape.where_has_subqueries
        || shape.output_has_subqueries
        || distinct_values_column(stmt, &shape, schema).is_some()
    {
        return None;
    }
    let columns = stmt
        .columns
        .iter()
        .map(|item| {
            let alias = match item {
                Expression::Aliased(aliased) => Some(&aliased.alias.value_lower),
                _ => None,
            };
            let item = unaliased(item);
            let name = match item {
                Expression::Identifier(id) => &id.value_lower,
                Expression::QualifiedIdentifier(qid) => &qid.name.value_lower,
                _ => return None,
            };
            // A group key reads an alias before a column: one naming
            // another column would group by the wrong one
            let renames = alias.is_some_and(|a| a != name && schema.has_column(a));
            (schema.has_column(name) && !renames).then(|| item.clone())
        })
        .collect::<Option<Vec<_>>>()?;
    Some(SelectStatement {
        distinct: false,
        group_by: GroupByClause {
            columns,
            modifier: GroupByModifier::None,
        },
        ..stmt.clone()
    })
}

/// The rows a run of a set operation needs from its first branch, None
/// when it needs every row; the outer None for a statement of its own
pub(crate) type BranchBound = Option<Option<usize>>;

/// `computed`, the statement an aggregation computes for a set operation's
/// first branch, with the run's `bound` as its LIMIT, as the general path's
/// branch takes it; a statement of its own as it is
pub(crate) fn bounded_branch(
    computed: &SelectStatement,
    bound: BranchBound,
) -> std::borrow::Cow<'_, SelectStatement> {
    match bound {
        Some(bound) if bound.is_some() || computed.limit.is_some() => {
            std::borrow::Cow::Owned(SelectStatement {
                limit: bound.map(|bound| {
                    Box::new(Expression::IntegerLiteral(IntegerLiteral {
                        token: computed.token.clone(),
                        value: i64::try_from(bound).unwrap_or(i64::MAX),
                    }))
                }),
                ..computed.clone()
            })
        }
        _ => std::borrow::Cow::Borrowed(computed),
    }
}

/// A set operation whose ORDER BY holds a subquery, as the statement that
/// orders and limits its rows read as a derived table, whose columns the keys
/// read; any other statement as it is
pub(crate) fn set_operation_ordered(stmt: SelectStatement) -> SelectStatement {
    if stmt.set_operations.is_empty()
        || !stmt.distinct_on.is_empty()
        || !stmt
            .order_by
            .iter()
            .any(|ob| mentions_subquery(&ob.expression))
    {
        return stmt;
    }
    let mut rows = stmt;
    let mut order_by = std::mem::take(&mut rows.order_by);
    let registry = crate::functions::registry::global_registry();
    for ob in order_by.iter_mut() {
        if let Some(at) = set_operation_key_column(&ob.expression, &rows, registry) {
            ob.expression = Expression::IntegerLiteral(IntegerLiteral {
                token: rows.token.clone(),
                value: at as i64 + 1,
            });
        }
    }
    let limit = rows.limit.take();
    let offset = rows.offset.take();
    let with = rows.with.take();
    let param_count = std::mem::take(&mut rows.param_count);
    let prepared = rows.prepared.take();
    let token = rows.token.clone();
    SelectStatement {
        token: token.clone(),
        param_count,
        distinct: false,
        distinct_on: Vec::new(),
        columns: vec![Expression::Star(StarExpression {
            token: token.clone(),
        })],
        with,
        table_expr: Some(Box::new(Expression::SubquerySource(Box::new(
            SubqueryTableSource {
                token,
                subquery: Box::new(rows),
                alias: None,
                keeps_names: true,
            },
        )))),
        where_clause: None,
        group_by: GroupByClause::default(),
        having: None,
        window_defs: Vec::new(),
        order_by,
        limit,
        offset,
        set_operations: Vec::new(),
        prepared,
    }
}

/// The item of `stmt`'s first SELECT whose column its set operation's ORDER
/// BY `key` reads, the key being computed as that item; None for a name, a
/// position or a key no item computes
pub(crate) fn set_operation_key_column(
    key: &Expression,
    stmt: &SelectStatement,
    registry: &FunctionRegistry,
) -> Option<usize> {
    let star = stmt
        .columns
        .iter()
        .any(|c| matches!(c, Expression::Star(_) | Expression::QualifiedStar(_)));
    if star || !super::query::order_key_is_expression(key, stmt) {
        return None;
    }
    let key = ExprKey::of(key);
    stmt.columns
        .iter()
        .position(|item| set_operation_key_item(item, registry) && ExprKey::of(item) == key)
}

/// Whether a set operation's ORDER BY key that is `item` reads the item's
/// column: an aliased item or an aggregate call, as the rows name no other
pub(crate) fn set_operation_key_item(item: &Expression, registry: &FunctionRegistry) -> bool {
    match item {
        Expression::Aliased(_) => true,
        Expression::FunctionCall(f) => registry.is_aggregate(&f.function),
        _ => false,
    }
}

pub(super) fn unaliased(expr: &Expression) -> &Expression {
    match expr {
        Expression::Aliased(aliased) => &aliased.expression,
        other => other,
    }
}

fn null_literal() -> Expression {
    Expression::NullLiteral(NullLiteral {
        token: super::utils::dummy_token("NULL", TokenType::Keyword),
    })
}

/// A block without FROM selecting `width` NULLs
pub(super) fn null_block(token: &Token, width: usize) -> SelectStatement {
    SelectStatement {
        token: token.clone(),
        param_count: 0,
        distinct: false,
        distinct_on: Vec::new(),
        columns: (0..width.max(1)).map(|_| null_literal()).collect(),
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
    }
}

/// `expr` with each subquery a block of as many NULLs as `width` says it
/// selects, so a row or a member test of it keeps its width; an EXISTS stays
/// one, as a NULL in its place would fold when compiled
pub(super) fn null_blocks(
    expr: &Expression,
    width: &mut dyn FnMut(&SelectStatement) -> Result<usize>,
) -> Result<Expression> {
    match expr {
        _ if !mentions_subquery(expr) => Ok(expr.clone()),
        Expression::Exists(block) => Ok(Expression::Exists(ExistsExpression {
            token: block.token.clone(),
            subquery: Box::new(null_block(&block.token, 1)),
        })),
        Expression::ScalarSubquery(block) => Ok(Expression::ScalarSubquery(ScalarSubquery {
            token: block.token.clone(),
            subquery: Box::new(null_block(&block.token, width(&block.subquery)?)),
        })),
        Expression::AllAny(all_any) => Ok(Expression::AllAny(AllAnyExpression {
            token: all_any.token.clone(),
            left: Box::new(null_blocks(&all_any.left, width)?),
            operator: all_any.operator.clone(),
            all_any_type: all_any.all_any_type,
            subquery: Box::new(null_block(&all_any.token, width(&all_any.subquery)?)),
        })),
        other => rebuild(other, &mut |child| null_blocks(child, width)),
    }
}

/// The SELECT item `item` bound whole: a row, or a block `selects` says
/// selects more than one value, compared with as many NULLs
pub(super) fn read_whole(
    item: &Expression,
    selects: &mut dyn FnMut(&SelectStatement) -> Result<usize>,
) -> Result<Expression> {
    let values = match item {
        Expression::ScalarSubquery(block) => selects(&block.subquery)?,
        other => width(other),
    };
    if values < 2 {
        return Ok(item.clone());
    }
    Ok(Expression::Infix(InfixExpression {
        token: super::utils::dummy_token("=", TokenType::Operator),
        left: Box::new(Expression::ExpressionList(Box::new(ExpressionList {
            token: super::utils::dummy_token("(", TokenType::Punctuator),
            expressions: (0..values).map(|_| null_literal()).collect(),
        }))),
        operator: SmartString::from("="),
        op_type: InfixOperator::Equal,
        right: Box::new(item.clone()),
    }))
}

/// The EXISTS block `stmt`, run as a statement, asked only whether it has
/// a row: one value per row it returns in place of its SELECT items, each
/// alias or position that read an item reading its expression, no ORDER
/// BY; with an item that draws, a value a key reads on every row stays
/// listed. What it drops is still bound, as the general path does.
///
/// The run binds its clauses once more, over this list, and must bind each
/// name as `stmt` does: WHERE, GROUP BY, HAVING and DISTINCT ON hold what
/// their names were bound to, a bound integer as no position, and an item
/// that stays is listed under a name no query can write, unless a key's
/// subquery reads its alias, which then no column of the FROM has. A grouped
/// block with such a key keeps its clauses and its list as written: it runs
/// as the statement does, whose keys read what the row shows
pub(super) fn existence(
    executor: &Executor,
    stmt: SelectStatement,
    from_names: &[String],
    (nested_aliases, named): (&[SmartString], &[SmartString]),
    selects: &mut dyn FnMut(&SelectStatement) -> Result<usize>,
) -> Result<SelectStatement> {
    // A name a key's EXISTS list binds, which never computes it, binds to a NULL
    let unlisted = |columns: &[Expression]| {
        let aliased = Executor::build_alias_map_excluding(&stmt.columns, Some(from_names));
        (named.iter())
            .filter(|name| aliased.contains_key(name.as_str()) && !nested_aliases.contains(name))
            .filter(|name| {
                !(columns.iter()).any(
                    |item| matches!(item, Expression::Aliased(a) if a.alias.value_lower == **name),
                )
            })
            .map(|name| {
                let token = Token::new(TokenType::Identifier, name, Position::default());
                Expression::Aliased(AliasedExpression {
                    token: token.clone(),
                    expression: Box::new(Expression::NullLiteral(NullLiteral {
                        token: Token::new(TokenType::Keyword, "NULL", Position::default()),
                    })),
                    alias: Identifier::new(token, name.as_str()),
                })
            })
            .collect::<Vec<_>>()
    };
    let grouped = !stmt.group_by.columns.is_empty()
        || stmt.having.is_some()
        || stmt.columns.iter().any(expression_contains_aggregate);
    if grouped {
        check_grouped_reads(executor, &stmt, from_names)?;
    }
    let where_clause = stmt
        .where_clause
        .as_deref()
        .map(|w| Box::new(with_aliases(w, &stmt.columns, from_names).into_owned()));
    let group_by = GroupByClause {
        columns: (group_by_expressions(executor, &stmt, from_names)?.into_iter())
            .map(no_position)
            .collect(),
        modifier: stmt.group_by.modifier.clone(),
    };
    let having = stmt
        .having
        .as_deref()
        .map(|h| grouped_having(executor, &stmt, h).map(Box::new))
        .transpose()?;
    let distinct_on = stmt
        .distinct_on
        .iter()
        .map(|key| {
            let bound = bound_key(key, &stmt, from_names);
            match &*bound {
                Expression::IntegerLiteral(_) if std::ptr::eq(&*bound, key) => Err(
                    Error::invalid_argument(format!("DISTINCT ON key {key} names no column")),
                ),
                _ => Ok(no_position(bound.into_owned())),
            }
        })
        .collect::<Result<Vec<_>>>()?;
    if grouped && !(nested_aliases.is_empty() && named.is_empty()) {
        return Ok(SelectStatement {
            order_by: Vec::new(),
            ..stmt
        });
    }
    // A key over an item that draws reads the value its row drew once: the
    // list keeps the items the keys read, the others read a value of the row
    let read = distinct_items(&stmt, from_names, nested_aliases);
    let keeps_items = read
        .iter()
        .any(|&at| expression_draws_per_call(unaliased(&stmt.columns[at]), global_registry()));
    let token = |kind, text: &str| Token::new(kind, text, Position::default());
    let unread = || match grouped {
        true => Expression::FunctionCall(Box::new(FunctionCall {
            token: token(TokenType::Identifier, "COUNT"),
            function: SmartString::from("COUNT"),
            arguments: vec![Expression::Star(StarExpression {
                token: token(TokenType::Operator, "*"),
            })],
            is_distinct: false,
            order_by: Vec::new(),
            filter: None,
        })),
        false => Expression::IntegerLiteral(IntegerLiteral {
            token: token(TokenType::Integer, "1"),
            value: 1,
        }),
    };
    if keeps_items {
        // A value a key reads on every row is listed once; a drawing `(a, b)` so read, by its values
        let aliased = Executor::build_alias_map_excluding(&stmt.columns, Some(from_names));
        let bound: SmallVec<[_; 2]> = (stmt.distinct_on.iter())
            .map(|key| bound_key(key, &stmt, from_names))
            .collect();
        let listed = |bound: &Expression| {
            (stmt.columns.iter()).any(|item| std::ptr::eq(unaliased(item), bound))
        };
        // A key bound to an item reads only that one
        let always = |item: &Expression| {
            let named = |name: &str| aliased.get(name).is_some_and(|i| std::ptr::eq(*i, item));
            (stmt.distinct_on.iter().zip(&bound)).any(|(key, bound)| match listed(bound) {
                true => std::ptr::eq(&**bound, item),
                false => reads_always(key, &named),
            })
        };
        let group_keys: SmallVec<[ExprKey; 2]> = group_by.columns.iter().map(ExprKey::of).collect();
        // Its place and what a key reads in its stead
        let mut written: SmallVec<[(usize, Expression); 2]> = SmallVec::new();
        let mut parts = Vec::new();
        for &at in &read {
            let item = unaliased(&stmt.columns[at]);
            let values = match item {
                Expression::ScalarSubquery(block) => selects(&block.subquery)?,
                other => width(other),
            };
            let kept = always(item);
            let nested = (nested_aliases.iter())
                .any(|name| (aliased.get(name.as_str())).is_some_and(|i| std::ptr::eq(*i, item)));
            if values <= 1 && kept && nested {
                continue;
            }
            let mut hide = |value: &Expression| {
                let name = format!("\u{0}{at}.{}", parts.len());
                let alias = Identifier::new(token(TokenType::Identifier, &name), &*name);
                parts.push(Expression::Aliased(AliasedExpression {
                    token: token(TokenType::Identifier, &name),
                    expression: Box::new(value.clone()),
                    alias: alias.clone(),
                }));
                Expression::Identifier(alias)
            };
            let read_as = match row_values(item) {
                Some(values) if kept && expression_draws_per_call(item, global_registry()) => {
                    let names = values.iter().map(|value| hide(unaliased(value)));
                    Expression::ExpressionList(Box::new(ExpressionList {
                        token: token(TokenType::Punctuator, "("),
                        expressions: names.collect(),
                    }))
                }
                _ if kept && values <= 1 => hide(item),
                _ if kept => item.clone(),
                // A key that skips the item skips its errors, not its draws
                _ => with_draws_hidden(item, &group_keys, &mut hide),
            };
            written.push((at, read_as));
        }
        let written_of = |expr: &Expression| {
            (written.iter()).find(|(at, _)| std::ptr::eq(unaliased(&stmt.columns[*at]), expr))
        };
        // A bare name reads the first item so named, one in an expression the last
        let mut aliases: KeyMap<String, &Expression> = KeyMap::default();
        for (name, item) in &aliased {
            if let Some((_, read_as)) = written_of(item) {
                aliases.insert(name.clone(), read_as);
            }
        }
        let distinct_on = (stmt.distinct_on.iter().zip(&bound))
            .map(|(key, bound)| match written_of(bound) {
                Some((_, read_as)) => read_as.clone(),
                None if listed(bound) || aliases.is_empty() => key.clone(),
                None => Executor::substitute_aliases(key, &aliases),
            })
            .collect();
        let mut columns: Vec<Expression> = stmt
            .columns
            .iter()
            .enumerate()
            .map(
                |(at, item)| match read.contains(&at) && !written.iter().any(|w| w.0 == at) {
                    true => item.clone(),
                    false => unread(),
                },
            )
            .chain(parts)
            .collect();
        // Removing the last alias must not expose an earlier one to a subquery
        for name in nested_aliases {
            if let Some(last) = aliased.get(name.as_str())
                && written_of(last).is_some()
                && columns.iter().any(
                    |kept| matches!(kept, Expression::Aliased(a) if a.alias.value_lower == *name),
                )
            {
                return Err(Error::ColumnNotFound(name.to_string()));
            }
        }
        columns.extend(unlisted(&columns));
        drop(bound);
        return Ok(SelectStatement {
            columns,
            where_clause,
            group_by,
            having,
            distinct_on,
            order_by: Vec::new(),
            ..stmt
        });
    }
    let mut columns = vec![unread()];
    columns.extend(unlisted(&columns));
    Ok(SelectStatement {
        columns,
        where_clause,
        group_by,
        having,
        distinct_on,
        order_by: Vec::new(),
        ..stmt
    })
}

/// `bound`, what a GROUP BY or DISTINCT ON key was bound to, to bind again:
/// an integer puts every row in one group as any constant does, but would
/// read as a position
fn no_position(bound: Expression) -> Expression {
    match bound {
        Expression::IntegerLiteral(literal) => Expression::BooleanLiteral(BooleanLiteral {
            token: literal.token,
            value: true,
        }),
        other => other,
    }
}

/// `sq`'s GROUP BY items as the general path binds a SELECT alias or a
/// position, over the columns `columns` of its FROM
pub(super) fn group_by_expressions(
    executor: &Executor,
    sq: &SelectStatement,
    columns: &[String],
) -> Result<Vec<Expression>> {
    let bound = executor.parse_group_by(sq, columns)?;
    let mut items = Vec::with_capacity(bound.len());
    for (item, written) in bound.iter().zip(&sq.group_by.columns) {
        let expr = match (item, written) {
            (GroupByItem::Expression { expr, .. }, _) => expr,
            (GroupByItem::Column(_), Expression::IntegerLiteral(position)) => {
                let at = usize::try_from(position.value - 1).ok();
                at.and_then(|at| sq.columns.get(at))
                    .map(unaliased)
                    .ok_or_else(|| Error::internal("a GROUP BY position not bound"))?
            }
            (GroupByItem::Column(_), written) => written,
        };
        items.push(expr.clone());
    }
    Ok(items)
}

/// What a block answers as written, the signature of its form, and
/// whether a keyed set may answer it
pub(super) fn block_identity(sq: &SelectStatement, form: Form<'_>) -> (Expression, String, bool) {
    let as_value = |block: &SelectStatement| {
        Expression::ScalarSubquery(ScalarSubquery {
            token: block.token.clone(),
            subquery: Box::new(block.clone()),
        })
    };
    match form {
        Form::Scalar => (as_value(sq), "value".to_string(), false),
        Form::Exists(exists) => (Expression::Exists(exists.clone()), String::new(), true),
        Form::Members {
            block,
            read_as,
            test,
            ..
        } => (
            as_value(block),
            format!("{read_as:?}{test:?}"),
            test == MemberTest::In,
        ),
    }
}

/// What the block answers and how its members are read, then the names,
/// columns and types of the scopes `outer`: part of what is kept
pub(super) fn scope_signature(signature: String, outer: &[&ScopeTable]) -> Arc<str> {
    use std::fmt::Write as _;
    let mut scopes = signature;
    for scope in outer {
        for (name, _) in &scope.tables {
            match name {
                Some(name) => scopes.push_str(name),
                None => scopes.push('\u{3}'),
            }
            scopes.push('\u{2}');
        }
        for (column, data_type) in scope.lower.iter().zip(&scope.types) {
            // Writing to a String cannot fail
            let _ = write!(scopes, "\u{0}{column}:{data_type:?}");
        }
        scopes.push('\u{1}');
    }
    Arc::from(scopes)
}

pub(super) fn compile_error(error: CompileError) -> Error {
    Error::internal(format!("Compile error: {}", error))
}

/// The error of a LIMIT or OFFSET of `stmt` that names a column outside its
/// subqueries: a count reads no column, and a double-quoted bare name in one
/// reads as text
pub(super) fn count_reads_column(stmt: &SelectStatement) -> Result<()> {
    let mut named = None;
    for count in stmt.limit.iter().chain(&stmt.offset) {
        visit_column_refs(count, &mut |column| {
            if named.is_none() && !matches!(column, Expression::Identifier(id) if id.quoted) {
                named = Some(column.to_string());
            }
        });
    }
    named.map_or(Ok(()), |column| {
        Err(compile_error(CompileError::ColumnNotFound(column)))
    })
}

/// That each ORDER BY position of the block `sq`, whose FROM gives `columns`
/// columns, names a column its list shows: a star shows them all, as a
/// block's FROM is one source
pub(super) fn check_block_positions(sq: &SelectStatement, columns: usize) -> Result<()> {
    let width = sq
        .columns
        .iter()
        .map(|item| match item {
            Expression::Star(_) | Expression::QualifiedStar(_) => columns,
            _ => 1,
        })
        .sum();
    check_block_position_width(sq, width)
}

pub(super) fn check_block_position_width(sq: &SelectStatement, width: usize) -> Result<()> {
    match crate::parser::scope::order_position_outside(sq, Some(width)) {
        Some(position) => Err(Error::invalid_argument(
            crate::parser::scope::order_position_message(position.value),
        )),
        None => Ok(()),
    }
}

/// `key`, an ORDER BY or DISTINCT ON key of `stmt`, as the statement binds
/// it: a position or a bare SELECT alias reads its item, any other key binds
/// as a WHERE does over `columns`; a position past the items or beside a
/// star stays as written
pub(super) fn bound_key<'e>(
    key: &'e Expression,
    stmt: &'e SelectStatement,
    columns: &[String],
) -> std::borrow::Cow<'e, Expression> {
    match key_item(key, stmt) {
        Some(item) => std::borrow::Cow::Borrowed(item),
        None => with_aliases(key, &stmt.columns, columns),
    }
}

/// The item of `stmt` its key `key` names whole, by position or bare alias
pub(super) fn key_item<'e>(key: &Expression, stmt: &'e SelectStatement) -> Option<&'e Expression> {
    let star = |c: &Expression| matches!(c, Expression::Star(_) | Expression::QualifiedStar(_));
    let item = match key {
        Expression::IntegerLiteral(position) if !stmt.columns.iter().any(star) => position
            .value
            .checked_sub(1)
            .and_then(|at| usize::try_from(at).ok())
            .and_then(|at| stmt.columns.get(at)),
        Expression::Identifier(name) if order_by_names_an_alias(key, stmt) => {
            stmt.columns.iter().find(|item| {
                matches!(item, Expression::Aliased(a) if a.alias.value_lower == name.value_lower)
            })
        }
        _ => None,
    };
    item.map(unaliased)
}

/// The positions of the items of `stmt` its DISTINCT ON keys read, as
/// [`bound_key`] binds them over `columns`
pub(super) fn distinct_items(
    stmt: &SelectStatement,
    columns: &[String],
    nested_aliases: &[SmartString],
) -> SmallVec<[usize; 2]> {
    let alias_map = Executor::build_alias_map_excluding(&stmt.columns, Some(columns));
    let at = |expr: &Expression| {
        let at = stmt
            .columns
            .iter()
            .position(|item| std::ptr::eq(expr, unaliased(item)));
        at.into_iter()
    };
    let mut read = SmallVec::<[usize; 2]>::new();
    for name in nested_aliases {
        if let Some(item) = alias_map.get(name.as_str()) {
            read.extend(at(item));
        }
    }
    for key in &stmt.distinct_on {
        let bound = bound_key(key, stmt, columns);
        let mut items: SmallVec<[usize; 2]> = at(&bound).collect();
        // Any other key reads the item its alias names last, as `with_aliases`
        // binds it
        if items.is_empty() {
            for (alias, item) in &alias_map {
                if names_any(key, &|name| name == alias) {
                    items.extend(at(item));
                }
            }
        }
        for item in items {
            if !read.contains(&item) {
                read.push(item);
            }
        }
    }
    read
}

/// A block's WHERE with its SELECT aliases read as their expressions, as
/// the general path reads them: not inside subqueries, and not where a
/// column of the block's table has the alias's name
pub(super) fn with_aliases<'e>(
    where_clause: &'e Expression,
    select: &[Expression],
    columns: &[String],
) -> std::borrow::Cow<'e, Expression> {
    let alias_map = Executor::build_alias_map_excluding(select, Some(columns));
    if alias_map.is_empty() || !names_any(where_clause, &|name| alias_map.contains_key(name)) {
        return std::borrow::Cow::Borrowed(where_clause);
    }
    std::borrow::Cow::Owned(Executor::substitute_aliases(where_clause, &alias_map))
}

/// The reads a block's clauses make of its SELECT aliases, as
/// [`with_aliases`] reads them. A clause bound for its errors only reads an
/// item's blocks as NULLs once they are bound whole, so the levels of a nested
/// block do not multiply its reads
pub(super) struct AliasReads<'e> {
    select: &'e [Expression],
    columns: &'e [String],
    /// Built at the first clause that may read one
    aliases: Option<KeyMap<String, &'e Expression>>,
    pub(super) bound: BoundItems<'e>,
}

/// The SELECT items whose blocks are bound whole already
pub(super) enum BoundItems<'e> {
    All,
    Some(SmallVec<[&'e Expression; 2]>),
}

impl<'e> AliasReads<'e> {
    pub(super) fn new(select: &'e [Expression], columns: &'e [String]) -> Self {
        Self {
            select,
            columns,
            aliases: None,
            bound: BoundItems::Some(SmallVec::new()),
        }
    }

    /// `expr`, which a run computes, with each item it reads whole
    pub(super) fn computed<'k>(
        &mut self,
        expr: &'k Expression,
    ) -> std::borrow::Cow<'k, Expression> {
        let read = &mut |bound: &mut BoundItems<'e>, item: &'e Expression| {
            bound.insert(item);
            Ok::<_, std::convert::Infallible>(item.clone())
        };
        match self.substitute(expr, read) {
            Ok(expr) => expr,
            Err(never) => match never {},
        }
    }

    /// `expr` to bind for its errors only, `selects` counting the values a
    /// block selects
    pub(super) fn checked<'k>(
        &mut self,
        expr: &'k Expression,
        selects: &mut dyn FnMut(&SelectStatement) -> Result<usize>,
    ) -> Result<std::borrow::Cow<'k, Expression>> {
        self.substitute(expr, &mut |bound, item| bound.read(item, selects))
    }

    fn substitute<'k, E>(
        &mut self,
        expr: &'k Expression,
        read: &mut dyn FnMut(
            &mut BoundItems<'e>,
            &'e Expression,
        ) -> std::result::Result<Expression, E>,
    ) -> std::result::Result<std::borrow::Cow<'k, Expression>, E> {
        if !names_any(expr, &|_| true) {
            return Ok(std::borrow::Cow::Borrowed(expr));
        }
        let (select, columns) = (self.select, self.columns);
        let aliases = &*self
            .aliases
            .get_or_insert_with(|| Executor::build_alias_map_excluding(select, Some(columns)));
        if aliases.is_empty() || !names_any(expr, &|name| aliases.contains_key(name)) {
            return Ok(std::borrow::Cow::Borrowed(expr));
        }
        let bound = &mut self.bound;
        // `rewrite` binds a row before the block it is compared with, so the
        // row's read of an item is its first
        let row_first = |infix: &InfixExpression| {
            row_comparison(infix.op_type).is_some()
                && width(&infix.right) > 1
                && matches!(&*infix.left, Expression::Identifier(id)
                    if matches!(aliases.get(id.value_lower.as_str()), Some(Expression::ScalarSubquery(_))))
        };
        Executor::try_substitute_aliases(expr, &row_first, &mut |name| {
            (aliases.get(name))
                .map(|item| read(bound, item))
                .transpose()
        })
        .map(std::borrow::Cow::Owned)
    }
}

impl<'e> BoundItems<'e> {
    /// Whether the blocks of `item` are bound whole
    pub(super) fn contains(&self, item: &Expression) -> bool {
        match self {
            Self::All => true,
            Self::Some(items) => items.iter().any(|&seen| std::ptr::eq(seen, item)),
        }
    }

    /// Whether `item` was not bound yet; one without blocks is not recorded
    fn insert(&mut self, item: &'e Expression) -> bool {
        let new = !self.contains(item);
        if let Self::Some(items) = self
            && new
            && mentions_subquery(item)
        {
            items.push(item);
        }
        new
    }

    /// `item` as a clause bound for its errors only reads it
    pub(super) fn read(
        &mut self,
        item: &'e Expression,
        selects: &mut dyn FnMut(&SelectStatement) -> Result<usize>,
    ) -> Result<Expression> {
        match self.insert(item) {
            true => Ok(item.clone()),
            false => null_blocks(item, selects),
        }
    }
}

/// Which items of an EXISTS block `stmt` its WHERE or ORDER BY reads by
/// alias, bound over `columns` as [`with_aliases`] binds them
pub(super) fn clause_read_items(stmt: &SelectStatement, columns: &[String]) -> Vec<bool> {
    fn visit<'e>(expr: &'e Expression, read: &mut impl FnMut(&'e Identifier, &'e Expression)) {
        match expr {
            Expression::Identifier(id) => read(id, expr),
            Expression::FunctionCall(call) => {
                for arg in &call.arguments {
                    visit(arg, read);
                }
            }
            other if Executor::alias_substitution_operands(other) => {
                let _ = for_each_child(other, &mut |child| {
                    visit(child, read);
                    Ok(())
                });
            }
            _ => {}
        }
    }
    let alias_map = Executor::build_alias_map_excluding(&stmt.columns, Some(columns));
    if alias_map.is_empty() {
        return Vec::new();
    }
    let mut read = KeySet::default();
    let clauses = stmt.order_by.iter().map(|o| &o.expression);
    for expr in stmt.where_clause.as_deref().into_iter().chain(clauses) {
        visit(expr, &mut |id, name| {
            if let Some(&item) = alias_map.get(id.value_lower.as_str())
                && item != name
            {
                read.insert(std::ptr::from_ref(item));
            }
        });
    }
    stmt.columns
        .iter()
        .map(|c| match c {
            Expression::Aliased(a) => read.contains(&std::ptr::from_ref(a.expression.as_ref())),
            _ => false,
        })
        .collect()
}

/// `having` of the grouped `stmt`, each bare name outside its subqueries
/// that the grouped path reads as a SELECT alias spelled as that item
pub(super) fn grouped_having(
    executor: &Executor,
    stmt: &SelectStatement,
    having: &Expression,
) -> Result<Expression> {
    let aggregations = executor.parse_aggregation_calls(stmt)?;
    let items = executor.parse_group_by(stmt, &[])?;
    let slots = aggregate_slot_keys(&items, &aggregations, &stmt.columns);
    let aliased = |name: &str| {
        let slot = slots.get(&ExprKey::column(name))?;
        stmt.columns.iter().find_map(|column| match column {
            Expression::Aliased(aliased)
                if aliased.alias.value_lower == name
                    && slots.get(&ExprKey::of(&aliased.expression)) == Some(slot) =>
            {
                Some(&*aliased.expression)
            }
            _ => None,
        })
    };
    // A group item or aggregate is read from its slot whole, and an
    // aggregate's arguments read the input row, as the grouped compile reads them
    let bound = |expr: &Expression| match expr {
        Expression::FunctionCall(call) if is_aggregate_function(&call.function) => true,
        _ => slots.contains_key(&ExprKey::of(expr)),
    };
    fn open<'s>(
        expr: &Expression,
        aliased: &impl Fn(&str) -> Option<&'s Expression>,
        bound: &impl Fn(&Expression) -> bool,
    ) -> Result<Expression> {
        match expr {
            Expression::Identifier(id) => Ok(aliased(&id.value_lower)
                .cloned()
                .unwrap_or_else(|| expr.clone())),
            _ if bound(expr) => Ok(expr.clone()),
            other => rebuild(other, &mut |child| open(child, aliased, bound)),
        }
    }
    open(having, &aliased, &bound)
}

/// `expr` of a grouped statement with each GROUP BY item `items` holds, by
/// its identity as written, read as its rewritten form, and each aggregate
/// call holding a subquery rewritten by `call`, outside its subqueries
pub(super) fn read_inputs(
    expr: &Expression,
    items: &KeyMap<ExprKey, Expression>,
    call: &mut impl FnMut(&Expression) -> Result<Expression>,
) -> Result<Expression> {
    if let Some(item) = items.get(&ExprKey::of(expr)) {
        return Ok(item.clone());
    }
    match expr {
        Expression::FunctionCall(f) if is_aggregate_function(&f.function) => {
            match mentions_subquery(expr) {
                true => call(expr),
                false => Ok(expr.clone()),
            }
        }
        other => rebuild(other, &mut |child| read_inputs(child, items, call)),
    }
}

/// Whether a bare name outside any subquery of `expr` passes `matches`
pub(in crate::executor) fn names_any(expr: &Expression, matches: &impl Fn(&str) -> bool) -> bool {
    match expr {
        Expression::Identifier(id) => matches(&id.value_lower),
        other => {
            let mut found = false;
            let _ = for_each_child(other, &mut |child| {
                found |= names_any(child, matches);
                Ok(())
            });
            found
        }
    }
}

/// Whether a qualified name sits outside any subquery or aggregate call of `expr`
pub(in crate::executor) fn qualifies_outside_aggregates(
    expr: &Expression,
    registry: &FunctionRegistry,
) -> bool {
    match expr {
        Expression::QualifiedIdentifier(_) => true,
        Expression::FunctionCall(call) if registry.is_aggregate(&call.function) => false,
        other => {
            let mut found = false;
            let _ = for_each_child(other, &mut |child| {
                found |= qualifies_outside_aggregates(child, registry);
                Ok(())
            });
            found
        }
    }
}

pub(super) fn compile_with(ctx: &CompileContext<'_>, expr: &Expression) -> Result<SharedProgram> {
    ExprCompiler::new(ctx)
        .compile(expr)
        .map(CompactArc::new)
        .map_err(compile_error)
}
