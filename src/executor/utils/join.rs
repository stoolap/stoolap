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

use crate::core::predicate::kind;
use crate::core::{DataType, Row, Schema};
use crate::executor::operators::index_nested_loop::ColumnSource;
use crate::parser::ast::{
    BetweenExpression, Expression, Identifier, InExpression, InfixExpression, InfixOperator,
    LikeExpression, QualifiedIdentifier,
};
use crate::parser::token::TokenType;

use super::columns::{
    bare_name, by_qualifier, eq_folded_qualified, extract_base_column_name, extract_column_name,
    extract_column_name_with_qualifier, find_column_index,
};
use super::syntax::combine_predicates_with_and;
use crate::common::names::{eq_folded, eq_names};
use crate::parser::reads::visit_column_refs_outside;
use crate::parser::text::{dummy_token, qualified, split_qualified};

/// Whether a table that keeps rows outside its index answers an equality
/// probe of `column` key by key: a B-tree on it, or a hash on a TEXT column
pub(crate) fn probes_by_equality(table: &dyn crate::storage::traits::Table, column: &str) -> bool {
    use crate::core::IndexType;
    table
        .get_index_on_column(column)
        .is_some_and(|index| match index.index_type() {
            IndexType::BTree => true,
            IndexType::Hash => table
                .schema()
                .columns
                .iter()
                .any(|c| c.data_type == DataType::Text && eq_names(&c.name_lower, column)),
            _ => false,
        })
}

// ============================================================================
// Join Key Extraction
// ============================================================================

/// Extract equality join keys and residual conditions from a join condition.
///
/// Returns (left_indices, right_indices, residual_conditions) where residual
/// contains non-equality conditions that must be applied after the hash join.
pub fn extract_join_keys_and_residual(
    condition: &Expression,
    left_columns: &[String],
    right_columns: &[String],
) -> (Vec<usize>, Vec<usize>, Vec<Expression>) {
    extract_join_keys_and_residual_keeping(condition, left_columns, right_columns, &|_, _| true)
}

/// What an index join asks of each pair besides its lookup key: every other
/// conjunct of the ON clause. The sides come in the statement's order, as a
/// bound column reads them, and `key` is the looked-up pair in that order
pub(crate) fn index_join_residual(
    on: &Expression,
    left_columns: &[String],
    right_columns: &[String],
    key: (Option<usize>, Option<usize>),
) -> Option<Expression> {
    let (_, _, residual) =
        extract_join_keys_and_residual_keeping(on, left_columns, right_columns, &|l, r| {
            (Some(l), Some(r)) == key
        });
    combine_predicates_with_and(residual)
}

/// The same extraction, where a column pair that `keep` refuses stays in the
/// residual as an ordinary equality.
pub fn extract_join_keys_and_residual_keeping(
    condition: &Expression,
    left_columns: &[String],
    right_columns: &[String],
    keep: &dyn Fn(usize, usize) -> bool,
) -> (Vec<usize>, Vec<usize>, Vec<Expression>) {
    let keep = |pair: KeyPair| match pair {
        KeyPair::Columns(left, right) => keep(left, right),
        KeyPair::Expressions(_) => false,
    };
    let keys = join_keys(condition, left_columns, right_columns, &keep);
    (keys.left, keys.right, keys.residual)
}

/// A key pair the extraction asks `keep` about: a column of each side, or
/// an equality conjunct, by its place among the condition's conjuncts,
/// whose sides each read one side's columns and are not both a column
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum KeyPair {
    Columns(usize, usize),
    Expressions(usize),
}

/// The equality keys of a join condition and the rest of it. A key index
/// past a side's columns reads that side's key expression at its place
/// after them; each expression comes with its conjunct
#[derive(Debug, Clone, Default)]
pub(crate) struct JoinKeys {
    pub(crate) left: Vec<usize>,
    pub(crate) right: Vec<usize>,
    pub(crate) left_expressions: Vec<(usize, Expression)>,
    pub(crate) right_expressions: Vec<(usize, Expression)>,
    pub(crate) residual: Vec<Expression>,
}

/// The keys of `condition` over the two sides' columns, each pair `keep`
/// refuses left in the residual as an ordinary equality
pub(crate) fn join_keys(
    condition: &Expression,
    left_columns: &[String],
    right_columns: &[String],
    keep: &dyn Fn(KeyPair) -> bool,
) -> JoinKeys {
    let mut keys = JoinKeys::default();
    let mut conjunct = 0;
    let sides = (left_columns, right_columns);
    extract_join_keys_recursive(condition, sides, keep, &mut conjunct, &mut keys);
    keys
}

/// Whether [`join_keys`] takes a key of a column of each side from
/// `condition`, over the columns it names by the sides' aliases
/// `[left, right]`, before either side is read. A bare or a bound column
/// tells no side, and the answer is then false
pub(crate) fn takes_join_key(condition: &Expression, [left, right]: [&str; 2]) -> bool {
    let bound = std::cell::Cell::new(false);
    let skip = |e: &Expression| {
        let column = matches!(e, Expression::Column(_));
        bound.set(bound.get() || column);
        column
    };
    let mut sides: [Vec<String>; 2] = Default::default();
    let mut bare = false;
    let walked = visit_column_refs_outside(condition, &skip, &mut |name| {
        match extract_column_name_with_qualifier(name) {
            Some((Some(qualifier), column)) if qualifier.eq_ignore_ascii_case(left) => {
                sides[0].push(qualified(&qualifier, &column))
            }
            Some((Some(qualifier), column)) if qualifier.eq_ignore_ascii_case(right) => {
                sides[1].push(qualified(&qualifier, &column))
            }
            _ => bare = true,
        }
    });
    if !walked || bare || bound.get() || left.eq_ignore_ascii_case(right) {
        return false;
    }
    // A key of expressions is no hash key the streamed probe reads
    let columns = |pair: KeyPair| matches!(pair, KeyPair::Columns(..));
    let keys = join_keys(condition, &sides[0], &sides[1], &columns);
    !keys.left.is_empty()
}

/// The kinds a key column holds: by the schema of a side that reads a base
/// table, else by its rows
pub fn column_kinds(rows: &[Row], columns: &[String], schema: Option<&Schema>, idx: usize) -> u8 {
    let name = columns.get(idx).map(|column| bare_name(column));
    match schema
        .zip(name)
        .and_then(|(schema, name)| schema.get_column_type(name))
    {
        Some(data_type) => kind::of_type(data_type),
        None => key_kinds(rows, idx),
    }
}

/// The kinds a key column holds in any rows, read until a TEXT and a kind a
/// TEXT is read as are both found, which settles every crossing
pub fn key_kinds(rows: &[Row], idx: usize) -> u8 {
    let mut kinds = 0;
    for row in rows {
        kinds |= row.get(idx).map_or(0, kind::of);
        if kinds & kind::TEXT != 0 && kinds & kind::READ_FROM_TEXT != 0 {
            break;
        }
    }
    kinds
}

/// Whether an AND term of `condition` is an equality whose sides are not
/// both plain column references, the only terms that can be key expressions
pub(crate) fn may_key_on_expressions(condition: &Expression) -> bool {
    match condition {
        Expression::Infix(infix) if infix.op_type == InfixOperator::And => {
            may_key_on_expressions(&infix.left) || may_key_on_expressions(&infix.right)
        }
        Expression::Infix(infix) if infix.op_type == InfixOperator::Equal => {
            !(plain_reference(&infix.left) && plain_reference(&infix.right))
        }
        _ => false,
    }
}

/// Whether `expr` names a column and nothing more
fn plain_reference(expr: &Expression) -> bool {
    matches!(
        expr,
        Expression::Column(_) | Expression::Identifier(_) | Expression::QualifiedIdentifier(_)
    )
}

/// Recursively extract equality join keys from AND expressions, counting
/// the conjuncts in `conjunct`.
fn extract_join_keys_recursive(
    condition: &Expression,
    (left_columns, right_columns): (&[String], &[String]),
    keep: &dyn Fn(KeyPair) -> bool,
    conjunct: &mut usize,
    keys: &mut JoinKeys,
) {
    if let Expression::Infix(infix) = condition
        && infix.op_type == InfixOperator::And
    {
        // Recurse into AND branches
        let sides = (left_columns, right_columns);
        extract_join_keys_recursive(&infix.left, sides, keep, conjunct, keys);
        extract_join_keys_recursive(&infix.right, sides, keep, conjunct, keys);
        return;
    }
    let at = *conjunct;
    *conjunct += 1;
    let keep_columns = |l: usize, r: usize| keep(KeyPair::Columns(l, r));
    let (left_indices, right_indices) = (&mut keys.left, &mut keys.right);
    match condition {
        Expression::Infix(infix) if infix.op_type == InfixOperator::Equal => {
            // Columns bound over the joined row, the right side's after the left's
            if let (Expression::Column(a), Expression::Column(b)) = (&*infix.left, &*infix.right) {
                let split = left_columns.len();
                let (a, b) = (a.index as usize, b.index as usize);
                let pair = match (a < split, b < split) {
                    (true, false) => Some((a, b - split)),
                    (false, true) => Some((b, a - split)),
                    _ => None,
                };
                if let Some((left_idx, right_idx)) = pair.filter(|(l, r)| keep_columns(*l, *r)) {
                    left_indices.push(left_idx);
                    right_indices.push(right_idx);
                    return;
                }
            }
            // Extract equality condition
            if let (Some(left_col), Some(right_col)) = (
                extract_column_name_with_qualifier(&infix.left),
                extract_column_name_with_qualifier(&infix.right),
            ) {
                // Case 1: left.col = right.col
                if let (Some(left_idx), Some(right_idx)) = (
                    find_join_side_index(&left_col, left_columns, right_columns),
                    find_join_side_index(&right_col, right_columns, left_columns),
                ) && keep_columns(left_idx, right_idx)
                {
                    left_indices.push(left_idx);
                    right_indices.push(right_idx);
                    return;
                }

                // Case 2: right.col = left.col (swapped)
                if let (Some(left_idx), Some(right_idx)) = (
                    find_join_side_index(&right_col, left_columns, right_columns),
                    find_join_side_index(&left_col, right_columns, left_columns),
                ) && keep_columns(left_idx, right_idx)
                {
                    left_indices.push(left_idx);
                    right_indices.push(right_idx);
                    return;
                }
            }
            let sides = (left_columns, right_columns);
            if !(plain_reference(&infix.left) && plain_reference(&infix.right))
                && keep(KeyPair::Expressions(at))
            {
                let pair = match (key_side(&infix.left, sides), key_side(&infix.right, sides)) {
                    (Some(false), Some(true)) => Some((&*infix.left, &*infix.right)),
                    (Some(true), Some(false)) => Some((&*infix.right, &*infix.left)),
                    _ => None,
                };
                if let Some((left, right)) = pair {
                    let left_idx = side_key(left, at, false, sides, &mut keys.left_expressions);
                    let right_idx = side_key(right, at, true, sides, &mut keys.right_expressions);
                    keys.left.push(left_idx);
                    keys.right.push(right_idx);
                    return;
                }
            }
            // Non-join equality (e.g., a.x = 5) - add to residual
            keys.residual.push(condition.clone());
        }
        _ => {
            // Non-equality condition - add to residual filters
            keys.residual.push(condition.clone());
        }
    }
}

/// The side whose columns `expr` reads, true for the right one: None when
/// it reads both, neither, a name either side or none holds, or anything a
/// key cannot hold (a row value, a subquery, a call that draws per row)
fn key_side(expr: &Expression, (left, right): (&[String], &[String])) -> Option<bool> {
    const LEFT: u8 = 1;
    const RIGHT: u8 = 2;
    const OTHER: u8 = 4;
    if matches!(expr, Expression::List(_) | Expression::ExpressionList(_)) {
        return None;
    }
    let reads = std::cell::Cell::new(0u8);
    let bound = |e: &Expression| match e {
        Expression::Column(column) => {
            let side = match (column.index as usize) < left.len() {
                true => LEFT,
                false => RIGHT,
            };
            reads.set(reads.get() | side);
            true
        }
        _ => false,
    };
    let walked = visit_column_refs_outside(expr, &bound, &mut |name| {
        let side = extract_column_name_with_qualifier(name).map(|info| {
            (
                find_join_side_index(&info, left, right).is_some(),
                find_join_side_index(&info, right, left).is_some(),
            )
        });
        let side = match side {
            Some((true, false)) => LEFT,
            Some((false, true)) => RIGHT,
            _ => OTHER,
        };
        reads.set(reads.get() | side);
    });
    let registry = crate::functions::registry::global_registry();
    if !walked
        || crate::executor::volatility::expression_volatility(expr, registry)
            == crate::functions::Volatility::PerCall
    {
        return None;
    }
    match reads.get() {
        LEFT => Some(false),
        RIGHT => Some(true),
        _ => None,
    }
}

/// The key index of `expr` on its side, the right one when `right`: its
/// column when it is one, else past the side's columns, `expressions`
/// taking it with its conjunct `at`
fn side_key(
    expr: &Expression,
    at: usize,
    right: bool,
    (left_columns, right_columns): (&[String], &[String]),
    expressions: &mut Vec<(usize, Expression)>,
) -> usize {
    let (columns, other) = match right {
        false => (left_columns, right_columns),
        true => (right_columns, left_columns),
    };
    let column = match expr {
        Expression::Column(column) => match right {
            false => Some(column.index as usize),
            true => (column.index as usize).checked_sub(left_columns.len()),
        },
        _ => extract_column_name_with_qualifier(expr)
            .and_then(|info| find_join_side_index(&info, columns, other)),
    };
    column.unwrap_or_else(|| {
        expressions.push((at, expr.clone()));
        columns.len() + expressions.len() - 1
    })
}

/// A qualified column the other side names exactly belongs to that side, even
/// when this side holds a bare column of the same name, such as a USING column.
fn find_join_side_index(
    col_info: &(Option<String>, String),
    columns: &[String],
    other_columns: &[String],
) -> Option<usize> {
    if let (Some(qualifier), col_name) = col_info {
        let qualified = qualified(qualifier, col_name);
        if other_columns
            .iter()
            .any(|column| column.to_lowercase() == qualified)
        {
            return None;
        }
    }
    find_column_index(col_info, columns)
}

// ============================================================================
// Join Key Equivalence - Column Substitution
// ============================================================================

/// Substitute a column reference in a filter expression with a new column name.
/// This is used for join key equivalence: when filter `o.user_id IN (1,2,3)`
/// can be transformed to `u.id IN (1,2,3)` based on join condition `u.id = o.user_id`.
///
/// Only handles simple cases where the column is directly referenced.
/// Returns None if substitution is not possible.
pub fn substitute_filter_column(
    expr: &Expression,
    from_col: &str,
    to_col: &str,
) -> Option<Expression> {
    let from_lower = from_col.to_lowercase();
    let from_base = extract_base_column_name(from_col);

    match expr {
        Expression::In(in_expr) => {
            // Substitute column in IN expression
            if let Some(col_name) = extract_column_name(&in_expr.left) {
                let col_lower = col_name.to_lowercase();
                let col_base = extract_base_column_name(&col_name);

                if col_lower == from_lower || col_base == from_base {
                    // Create new identifier with the target column name
                    let new_left = create_column_identifier(to_col);
                    return Some(Expression::In(InExpression {
                        token: in_expr.token.clone(),
                        left: Box::new(new_left),
                        right: in_expr.right.clone(),
                        not: in_expr.not,
                    }));
                }
            }
        }
        Expression::Infix(infix) => {
            // Substitute column in comparison expression
            let left_col = extract_column_name(&infix.left);
            let right_col = extract_column_name(&infix.right);

            // Check if left side is the target column
            if let Some(col_name) = &left_col {
                let col_lower = col_name.to_lowercase();
                let col_base = extract_base_column_name(col_name);

                if col_lower == from_lower || col_base == from_base {
                    let new_left = create_column_identifier(to_col);
                    return Some(Expression::Infix(InfixExpression::new(
                        infix.token.clone(),
                        Box::new(new_left),
                        infix.operator.clone(),
                        infix.right.clone(),
                    )));
                }
            }

            // Check if right side is the target column (for value = col cases)
            if let Some(col_name) = &right_col {
                let col_lower = col_name.to_lowercase();
                let col_base = extract_base_column_name(col_name);

                if col_lower == from_lower || col_base == from_base {
                    let new_right = create_column_identifier(to_col);
                    return Some(Expression::Infix(InfixExpression::new(
                        infix.token.clone(),
                        infix.left.clone(),
                        infix.operator.clone(),
                        Box::new(new_right),
                    )));
                }
            }
        }
        Expression::Between(between) => {
            if let Some(col_name) = extract_column_name(&between.expr) {
                let col_lower = col_name.to_lowercase();
                let col_base = extract_base_column_name(&col_name);

                if col_lower == from_lower || col_base == from_base {
                    let new_expr = create_column_identifier(to_col);
                    return Some(Expression::Between(BetweenExpression {
                        token: between.token.clone(),
                        expr: Box::new(new_expr),
                        lower: between.lower.clone(),
                        upper: between.upper.clone(),
                        not: between.not,
                    }));
                }
            }
        }
        Expression::Like(like) => {
            if let Some(col_name) = extract_column_name(&like.left) {
                let col_lower = col_name.to_lowercase();
                let col_base = extract_base_column_name(&col_name);

                if col_lower == from_lower || col_base == from_base {
                    let new_left = create_column_identifier(to_col);
                    return Some(Expression::Like(LikeExpression {
                        token: like.token.clone(),
                        left: Box::new(new_left),
                        pattern: like.pattern.clone(),
                        operator: like.operator.clone(),
                        escape: like.escape.clone(),
                    }));
                }
            }
        }
        _ => {}
    }
    None
}

/// Create a column identifier expression from a column name.
/// Handles qualified names (table.column) and unqualified names (column).
pub(super) fn create_column_identifier(col_name: &str) -> Expression {
    if let Some((qualifier, name)) = split_qualified(col_name) {
        Expression::QualifiedIdentifier(QualifiedIdentifier {
            qualifier: Identifier::new(
                dummy_token(qualifier, TokenType::Identifier),
                qualifier.to_string(),
            ),
            name: Identifier::new(dummy_token(name, TokenType::Identifier), name.to_string()),
        })
    } else {
        Expression::Identifier(Identifier::new(
            dummy_token(col_name, TokenType::Identifier),
            col_name.to_string(),
        ))
    }
}

// ============================================================================
// Join Projection Utilities
// ============================================================================

/// Result of computing join projection indices.
/// Contains the column sources in SELECT order to satisfy the SELECT expressions.
pub struct JoinProjectionIndices {
    /// Column sources in SELECT order (preserves original column ordering)
    pub columns: Vec<ColumnSource>,
    /// Output column names for the projected result
    pub output_columns: Vec<String>,
}

/// Compute projection indices for a join operator.
///
/// Analyzes SELECT expressions and determines which columns from the outer and inner
/// sides are needed. Returns columns in SELECT order (not outer-first/inner-second).
///
/// # Arguments
/// * `select_exprs` - The SELECT expressions to analyze
/// * `outer_columns` - Column names from the outer (left) side of the join
/// * `inner_columns` - Column names from the inner (right) side of the join
///
/// # Returns
/// Some(JoinProjectionIndices) if all expressions are simple column references,
/// None otherwise.
pub fn compute_join_projection(
    select_exprs: &[Expression],
    outer_columns: &[String],
    inner_columns: &[String],
) -> Option<JoinProjectionIndices> {
    let outer_col_count = outer_columns.len();
    // Resolved by scanning the two short column lists instead of building a
    // map with an owned copy of every name on every execution.
    let columns_all = || outer_columns.iter().chain(inner_columns.iter());
    // Duplicate full names resolve to the later column, as the index map
    // built from these lists always did.
    let resolve = |name: &str| -> Option<usize> {
        if let Some((i, _)) = columns_all()
            .enumerate()
            .filter(|(_, c)| eq_folded(c, name))
            .last()
        {
            return Some(i);
        }
        // "t.val" answers to "val" when no other column has that base name
        let mut found = None;
        for (i, c) in columns_all().enumerate() {
            if let Some((_, bare)) = split_qualified(c)
                && eq_folded(bare, name)
            {
                if found.is_some() {
                    return None;
                }
                found = Some(i);
            }
        }
        found
    };
    let resolve_qualified = |qualifier: &str, name: &str| -> Option<usize> {
        by_qualifier(
            columns_all()
                .enumerate()
                .filter(|(_, c)| eq_folded_qualified(c, qualifier, name))
                .last()
                .map(|(i, _)| i),
            qualifier,
            name,
            resolve,
            |qualifier| {
                columns_all()
                    .any(|c| split_qualified(c).is_some_and(|(q, _)| eq_folded(q, qualifier)))
            },
            |index| {
                columns_all()
                    .nth(index)
                    .is_some_and(|c| split_qualified(c).is_none())
            },
        )
    };
    let source = |idx: usize| {
        if idx < outer_col_count {
            ColumnSource::Outer(idx)
        } else {
            ColumnSource::Inner(idx - outer_col_count)
        }
    };

    let mut columns = Vec::with_capacity(select_exprs.len());
    let mut output_columns = Vec::with_capacity(select_exprs.len());
    for expr in select_exprs {
        let (idx, name) = match expr {
            Expression::Identifier(id) => (resolve(&id.value_lower)?, id.value.to_string()),
            Expression::QualifiedIdentifier(qid) => (
                resolve_qualified(&qid.qualifier.value_lower, &qid.name.value_lower)?,
                qid.name.value.to_string(),
            ),
            Expression::Aliased(aliased) => {
                let alias = aliased.alias.value.to_string();
                match &*aliased.expression {
                    Expression::Identifier(id) => (resolve(&id.value_lower)?, alias),
                    Expression::QualifiedIdentifier(qid) => (
                        resolve_qualified(&qid.qualifier.value_lower, &qid.name.value_lower)?,
                        alias,
                    ),
                    _ => return None, // Complex expression - cannot push down
                }
            }
            _ => return None,
        };
        columns.push(source(idx));
        output_columns.push(name);
    }

    Some(JoinProjectionIndices {
        columns,
        output_columns,
    })
}
