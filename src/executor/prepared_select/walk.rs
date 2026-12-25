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

/// Each column of the projected row `expr` reads past the statement's first
/// `from` columns, by its position on that row
pub(super) fn projected_columns(expr: &Expression, from: usize, out: &mut SmallVec<[usize; 2]>) {
    if let Expression::Column(column) = expr
        && let Some(at) = (column.index as usize).checked_sub(from)
        && !out.contains(&at)
    {
        out.push(at);
    }
    let _ = for_each_child(expr, &mut |child| {
        projected_columns(child, from, out);
        Ok(())
    });
}

/// Each direct operand of an expression, by the one children rule
pub(in crate::executor) fn for_each_child<'e>(
    expr: &'e Expression,
    f: &mut impl FnMut(&'e Expression) -> Result<()>,
) -> Result<()> {
    expr.try_for_each_child(f)
}

/// `expr` with each direct operand replaced by what `f` makes of it, by the
/// one children rule
pub(in crate::executor) fn rebuild(
    expr: &Expression,
    f: &mut impl FnMut(&Expression) -> Result<Expression>,
) -> Result<Expression> {
    expr.try_map_children(f)
}

/// `expr` with each parameter replaced by the literal its value in
/// `params` is written as; None when a parameter has no value there
pub(crate) fn parameters_as_literals(expr: &Expression, params: &[Value]) -> Option<Expression> {
    fn bind(expr: &Expression, params: &[Value]) -> Result<Expression> {
        match expr {
            Expression::Parameter(param) => parameter_slot(param)
                .ok()
                .and_then(|slot| params.get(slot as usize))
                .map(value_to_expression)
                .ok_or_else(|| Error::internal("a parameter without a value")),
            _ => rebuild(expr, &mut |child| bind(child, params)),
        }
    }
    bind(expr, params).ok()
}

/// `expr`, bound over a side alone, with each of its columns read from
/// the joined row, where the side's first is at `offset`
pub(super) fn in_joined(expr: &Expression, offset: usize) -> Result<Expression> {
    match expr {
        Expression::Column(c) => Ok(Expression::Column(ColumnRef {
            index: (offset + c.index as usize) as u32,
            name: c.name.clone(),
        })),
        _ => rebuild(expr, &mut |child| in_joined(child, offset)),
    }
}

/// `expr` with each name of the chain's own scope bound to its column; a
/// name `keep` takes, or one the compiler reads as a literal, stays
pub(super) fn bind_own(
    chain: &Chain<'_>,
    expr: &Expression,
    keep: &dyn Fn(&Identifier) -> bool,
) -> Result<Expression> {
    match expr {
        Expression::Identifier(id) if keep(id) => Ok(expr.clone()),
        Expression::Identifier(_) | Expression::QualifiedIdentifier(_) => {
            match chain.resolve(expr)? {
                Some((0, index)) => Ok(chain.column(0, index)),
                Some(_) => Err(Error::internal("an enclosing column read by a statement")),
                None => Ok(expr.clone()),
            }
        }
        _ => rebuild(expr, &mut |child| bind_own(chain, child, keep)),
    }
}

/// `expr` with each column bound over `scope` named again, quoted as its
/// column is, for a statement the general path runs
pub(super) fn spelled_columns(expr: &Expression, scope: &ScopeTable) -> Result<Expression> {
    match expr {
        Expression::Column(c) => {
            let name = scope.columns[c.index as usize].as_str();
            let mut id = ident(name, &scope.lower[c.index as usize]);
            id.quoted = true;
            Ok(Expression::Identifier(id))
        }
        _ => rebuild(expr, &mut |child| spelled_columns(child, scope)),
    }
}

/// The column of its scope's row a name the builder bound reads
pub(super) fn bound_column(expr: &Expression) -> Option<usize> {
    match expr {
        Expression::Column(c) => Some(c.index as usize),
        _ => None,
    }
}

/// The values `conjunct` names the row ids at `slot` by: an equality with one
/// value, or an IN list of values
pub(super) fn slot_keys(conjunct: &Expression, slot: usize) -> Option<Vec<PreparedValue>> {
    let value = |expr: &Expression| match expr {
        Expression::Parameter(p) if p.index > 0 => Some(PreparedValue::Slot(p.index - 1)),
        other => extract_literal_value(other).map(PreparedValue::Const),
    };
    match conjunct {
        Expression::Infix(infix) if infix.op_type == InfixOperator::Equal => {
            match (bound_column(&infix.left), bound_column(&infix.right)) {
                (Some(at), _) if at == slot => Some(vec![value(&infix.right)?]),
                (_, Some(at)) if at == slot => Some(vec![value(&infix.left)?]),
                _ => None,
            }
        }
        Expression::In(in_expr) if !in_expr.not && bound_column(&in_expr.left) == Some(slot) => {
            let members = match in_expr.right.as_ref() {
                Expression::List(list) => &list.elements,
                Expression::ExpressionList(list) => &list.expressions,
                _ => return None,
            };
            members.iter().map(value).collect()
        }
        _ => None,
    }
}

/// Each bare name in `key` of an alias in `positions`, by node address, to
/// that alias's position on the projected row
pub(super) fn bind_aliases(
    key: &Expression,
    positions: &KeyMap<&str, u16>,
    out: &mut KeyMap<usize, u16>,
) {
    match key {
        Expression::Identifier(id) => {
            if let Some(&i) = positions.get(id.value_lower.as_str()) {
                out.insert(id as *const Identifier as usize, i);
            }
        }
        other => {
            let _ = for_each_child(other, &mut |child| {
                bind_aliases(child, positions, out);
                Ok(())
            });
        }
    }
}

/// Whether the scan's filter takes `conjunct` whole after the conjuncts
/// before it, `taken` when it took them all; None when a run's values
/// decide that
pub(super) fn filter_takes(conjunct: &Expression, schema: &Schema, taken: bool) -> Option<bool> {
    if super::utils::expression_has_parameters(conjunct)
        || expression_volatility(conjunct, global_registry()) != Volatility::Fixed
    {
        return None;
    }
    Some(match pushdown::try_pushdown(conjunct, schema, None) {
        (Some(filter), false) => pushdown::runs_ahead(&*filter, taken),
        _ => false,
    })
}

/// Whether every column `expr` reads is one the scan compares
pub(super) fn scans_whole(expr: &Expression, schema: &Schema) -> bool {
    match expr {
        Expression::Column(c) => schema
            .columns
            .get(c.index as usize)
            .is_none_or(|column| scan_compares(column.data_type)),
        other => {
            let mut whole = true;
            let _ = for_each_child(other, &mut |child| {
                whole &= scans_whole(child, schema);
                Ok(())
            });
            whole
        }
    }
}

/// Whether `expr` reads a column of the row its program runs over; a
/// subquery's value is a value, whatever its own block reads
pub(super) fn reads_row_column(expr: &Expression) -> bool {
    match expr {
        Expression::Identifier(_) | Expression::QualifiedIdentifier(_) | Expression::Column(_) => {
            true
        }
        other => {
            let mut reads = false;
            let _ = for_each_child(other, &mut |child| {
                reads |= reads_row_column(child);
                Ok(())
            });
            reads
        }
    }
}

/// Every value a WHERE program compares with a column of `schema`, by node
/// address, to the column's type: the program reads it as the scan reads a
/// pushed comparison's value, so both give one answer
pub(super) fn compare_as_scan(
    expr: &Expression,
    schema: &Schema,
    out: &mut KeyMap<usize, DataType>,
) {
    let column_type = |e: &Expression| {
        bound_column(e)
            .and_then(|i| schema.columns.get(i))
            .map(|column| column.data_type)
            .filter(|t| *t != DataType::Null)
    };
    let mut read_as = |value: &Expression, t: DataType| {
        // A literal of the column's own type, or NULL, already reads as the scan's
        let as_is = extract_literal_value(value).is_some_and(|v| v.is_null() || v.data_type() == t);
        if !as_is && !reads_row_column(value) {
            out.insert(value as *const Expression as usize, t);
        }
    };
    match expr {
        Expression::Infix(infix)
            if is_comparison(infix.op_type)
                || matches!(
                    infix.op_type,
                    InfixOperator::IsDistinctFrom | InfixOperator::IsNotDistinctFrom
                ) =>
        {
            match (column_type(&infix.left), column_type(&infix.right)) {
                (Some(t), None) => read_as(&infix.right, t),
                (None, Some(t)) => read_as(&infix.left, t),
                _ => {}
            }
        }
        Expression::Between(between) => {
            if let Some(t) = column_type(&between.expr) {
                read_as(&between.lower, t);
                read_as(&between.upper, t);
            }
        }
        Expression::In(in_expr) => {
            if let Some(t) = column_type(&in_expr.left) {
                let elements = match &*in_expr.right {
                    Expression::List(list) => &list.elements[..],
                    Expression::ExpressionList(list) => &list.expressions[..],
                    _ => &[],
                };
                for element in elements {
                    read_as(element, t);
                }
            }
        }
        _ => {}
    }
    let _ = for_each_child(expr, &mut |child| {
        compare_as_scan(child, schema, out);
        Ok(())
    });
}

/// Bind a cache hit's remaining WHERE to the same columns and comparison
/// types as a prepared scan of the table.
pub(in crate::executor) fn narrowing_filter(
    expr: &Expression,
    schema: &Schema,
    alias: &str,
) -> Result<Program> {
    let scope = ScopeTable::of(SmartString::from(alias), schema);
    let chain = Chain { scopes: &[&scope] };
    let bound = bind_own(&chain, expr, &|_| false)?;
    let mut read_as = KeyMap::default();
    compare_as_scan(&bound, schema, &mut read_as);
    let compile = CompileContext::bound(global_registry()).with_read_as(&read_as);
    ExprCompiler::new(&compile)
        .compile(&bound)
        .map_err(compile_error)
}

/// Whether a call anywhere in `expr` draws a new value each time it runs
pub(super) fn volatile(expr: &Expression, registry: &FunctionRegistry) -> bool {
    expression_volatility(expr, registry) == Volatility::PerCall
}

pub(super) fn is_leaf(expr: &Expression) -> bool {
    matches!(
        expr,
        Expression::Identifier(_)
            | Expression::QualifiedIdentifier(_)
            | Expression::Column(_)
            | Expression::IntegerLiteral(_)
            | Expression::FloatLiteral(_)
            | Expression::StringLiteral(_)
            | Expression::BooleanLiteral(_)
            | Expression::NullLiteral(_)
            | Expression::Parameter(_)
    )
}

pub(super) fn is_comparison(op: InfixOperator) -> bool {
    matches!(
        op,
        InfixOperator::Equal
            | InfixOperator::NotEqual
            | InfixOperator::LessThan
            | InfixOperator::LessEqual
            | InfixOperator::GreaterThan
            | InfixOperator::GreaterEqual
    )
}

/// The top-level AND chain of a WHERE, in order
pub(super) fn conjuncts<'e>(expr: &'e Expression, out: &mut Vec<&'e Expression>) {
    match expr {
        Expression::Infix(infix) if infix.op_type == InfixOperator::And => {
            conjuncts(&infix.left, out);
            conjuncts(&infix.right, out);
        }
        other => out.push(other),
    }
}

/// `parts` joined by AND, or None when there are none
pub(super) fn conjunction(parts: Vec<Expression>) -> Option<Expression> {
    combine_predicates_with_and(parts)
}

/// The condition every row passes
pub(super) fn true_literal() -> Expression {
    Expression::BooleanLiteral(BooleanLiteral {
        token: Token::new(TokenType::Keyword, "TRUE", Position::default()),
        value: true,
    })
}

pub(super) fn slot_parameter(slot: usize) -> Expression {
    let name = format!("${}", slot + 1);
    Expression::Parameter(Parameter {
        token: Token::new(TokenType::Parameter, &name, Position::default()),
        name: SmartString::from_string(name),
        index: slot + 1,
    })
}

/// The run slot of the value `expr`, shown as the value is written
pub(super) fn written_slot(slot: usize, expr: &Expression) -> Expression {
    let name = expr.to_string();
    Expression::Parameter(Parameter {
        token: Token::new(TokenType::Parameter, &name, Position::default()),
        name: SmartString::from_string(name),
        index: slot + 1,
    })
}

/// Every positional parameter or slot `expr` reads, zero-based
pub(super) fn slots_read(expr: &Expression, out: &mut SmallVec<[usize; 2]>) {
    match expr {
        Expression::Parameter(p) if p.index > 0 => {
            if !out.contains(&(p.index - 1)) {
                out.push(p.index - 1);
            }
        }
        other => {
            let _ = for_each_child(other, &mut |child| {
                slots_read(child, out);
                Ok(())
            });
        }
    }
}

/// The slot a rewritten correlation equality compares its own column with
pub(super) fn slot_compared(conjunct: &Expression) -> Option<usize> {
    let Expression::Infix(infix) = conjunct else {
        return None;
    };
    [&infix.left, &infix.right]
        .into_iter()
        .find_map(|side| match side.as_ref() {
            Expression::Parameter(p) if p.index > 0 => Some(p.index - 1),
            _ => None,
        })
}

/// Whether the pushdown would have to evaluate part of `expr` itself:
/// an operand that reads no column and is more than a literal or parameter
pub(super) fn needs_folding(expr: &Expression) -> bool {
    let mut folds = false;
    let _ = for_each_child(expr, &mut |child| {
        folds |= (!is_leaf(child) && !mentions_column(child)) || needs_folding(child);
        Ok(())
    });
    folds
}

/// The conjuncts of a block's `where_clause` that read no column, or compare
/// a column of its table function `name` with a value that reads none: they
/// narrow the range it generates, or skip it, as a statement's WHERE does
pub(super) fn function_range(
    where_clause: Option<&Expression>,
    name: &str,
) -> Option<Box<Expression>> {
    let own = |expr: &Expression| match expr {
        Expression::Identifier(_) => true,
        Expression::QualifiedIdentifier(qi) => qi.qualifier.value_lower == name,
        _ => false,
    };
    let mut parts = Vec::new();
    conjuncts(where_clause?, &mut parts);
    let range = parts
        .into_iter()
        .filter(|part| {
            !mentions_column(part)
                || match part {
                    Expression::Infix(infix) => {
                        (own(&infix.left) && !mentions_column(&infix.right))
                            || (own(&infix.right) && !mentions_column(&infix.left))
                    }
                    Expression::Between(between) => {
                        !between.not
                            && own(&between.expr)
                            && !mentions_column(&between.lower)
                            && !mentions_column(&between.upper)
                    }
                    _ => false,
                }
        })
        .cloned()
        .collect();
    combine_predicates_with_and(range).map(Box::new)
}

/// Whether `expr`, rewritten with its blocks in `blocks`, asks one of them
/// of each row: any but an uncorrelated block's value or members, which a
/// run reads once
pub(super) fn asks_per_row(expr: &Expression, blocks: &[Option<PreparedSubquery>]) -> bool {
    let block = |mark: &SelectStatement| {
        mark.prepared
            .and_then(|id| blocks.get(usize::from(id))?.as_ref())
    };
    let members =
        |mark: &SelectStatement| block(mark).is_some_and(|sq| sq.member_set_test().is_some());
    let once = |mark: &SelectStatement| block(mark).is_some_and(|sq| sq.uncorrelated());
    match expr {
        Expression::In(in_expr) => match in_expr.right.as_ref() {
            Expression::ScalarSubquery(mark) => {
                !members(&mark.subquery) || asks_per_row(&in_expr.left, blocks)
            }
            right => asks_per_row(&in_expr.left, blocks) || asks_per_row(right, blocks),
        },
        Expression::AllAny(all_any) => {
            !members(&all_any.subquery) || asks_per_row(&all_any.left, blocks)
        }
        Expression::ScalarSubquery(mark) => !once(&mark.subquery),
        Expression::Exists(mark) => !once(&mark.subquery),
        other => {
            let mut found = false;
            let _ = for_each_child(other, &mut |child| {
                found |= asks_per_row(child, blocks);
                Ok(())
            });
            found
        }
    }
}

/// Whether `expr` holds a subquery anywhere in it
pub(crate) fn mentions_subquery(expr: &Expression) -> bool {
    match expr {
        Expression::ScalarSubquery(_) | Expression::Exists(_) | Expression::AllAny(_) => true,
        other => {
            let mut found = false;
            let _ = for_each_child(other, &mut |child| {
                found |= mentions_subquery(child);
                Ok(())
            });
            found
        }
    }
}
