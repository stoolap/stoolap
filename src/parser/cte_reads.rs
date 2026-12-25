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

//! Where a statement reads a CTE

use super::ast::{Expression, FunctionCall, GroupByModifier, SelectStatement, WindowDefinition};
use crate::common::StringMap;

/// Whether `stmt` reads the CTE named `name`, in any of its clauses
pub(crate) fn statement_reads_cte(stmt: &SelectStatement, name: &str) -> bool {
    let name = name.to_lowercase();
    let mut counts: StringMap<usize> = StringMap::new();
    counts.insert(name.clone(), 0);
    count_cte_references_in_stmt(stmt, &mut counts);
    counts.get(&name).is_some_and(|&count| count > 0)
}

/// Count CTE references in a SELECT statement; a WITH of its own hides
/// each counted name it redefines from the parts that see its CTE
pub(crate) fn count_cte_references_in_stmt(
    stmt: &SelectStatement,
    ref_counts: &mut StringMap<usize>,
) {
    let Some(with) = stmt.with.as_ref() else {
        return count_cte_references_in_body(stmt, ref_counts);
    };
    let mut hidden = Vec::new();
    for cte in &with.ctes {
        let name = cte.name.value_lower.as_str();
        // A recursive CTE's first member runs before its name is bound
        match cte.is_recursive {
            true => count_cte_references_in_member(&cte.query, ref_counts),
            false => count_cte_references_in_stmt(&cte.query, ref_counts),
        }
        if let Some(entry) = ref_counts.remove_entry(name) {
            hidden.push(entry);
        }
        if cte.is_recursive {
            for set_op in &cte.query.set_operations {
                count_cte_references_in_stmt(&set_op.right, ref_counts);
            }
        }
    }
    count_cte_references_in_body(stmt, ref_counts);
    ref_counts.extend(hidden);
}

/// Count CTE references in a SELECT statement's clauses, its WITH aside
pub(crate) fn count_cte_references_in_body(
    stmt: &SelectStatement,
    ref_counts: &mut StringMap<usize>,
) {
    count_cte_references_in_member(stmt, ref_counts);
    for set_op in &stmt.set_operations {
        count_cte_references_in_stmt(&set_op.right, ref_counts);
    }
}

/// Count CTE references in a SELECT statement's first member: its clauses
/// without its WITH and its set-operation branches
fn count_cte_references_in_member(stmt: &SelectStatement, ref_counts: &mut StringMap<usize>) {
    // Check table expression
    if let Some(ref table_expr) = stmt.table_expr {
        count_cte_references_in_expr(table_expr, ref_counts);
    }

    // Check WHERE clause
    if let Some(ref where_clause) = stmt.where_clause {
        count_cte_references_in_expr(where_clause, ref_counts);
    }

    count_cte_references_in_clauses(stmt, ref_counts);
}

/// Count CTE references in every clause other than FROM, WHERE and WITH,
/// the set-operation branches included
pub(crate) fn count_cte_references_outside_from(
    stmt: &SelectStatement,
    ref_counts: &mut StringMap<usize>,
) {
    count_cte_references_in_clauses(stmt, ref_counts);
    for set_op in &stmt.set_operations {
        count_cte_references_in_stmt(&set_op.right, ref_counts);
    }
}

/// Count CTE references in the clauses other than FROM, WHERE and WITH of
/// a statement's first member
fn count_cte_references_in_clauses(stmt: &SelectStatement, ref_counts: &mut StringMap<usize>) {
    let windows = stmt
        .window_defs
        .iter()
        .flat_map(WindowDefinition::expressions);
    let grouping_sets = match &stmt.group_by.modifier {
        GroupByModifier::GroupingSets(sets) => sets.as_slice(),
        _ => &[],
    };
    for expr in stmt
        .columns
        .iter()
        .chain(stmt.distinct_on.iter())
        .chain(stmt.group_by.columns.iter())
        .chain(grouping_sets.iter().flatten())
        .chain(stmt.having.as_deref())
        .chain(stmt.order_by.iter().map(|o| &o.expression))
        .chain(stmt.limit.as_deref())
        .chain(stmt.offset.as_deref())
        .chain(windows)
    {
        count_cte_references_in_expr(expr, ref_counts);
    }
}

/// Count the CTE references in a function call's arguments, ORDER BY and FILTER
fn count_cte_references_in_call(func: &FunctionCall, ref_counts: &mut StringMap<usize>) {
    for arg in func
        .arguments
        .iter()
        .chain(func.order_by.iter().map(|o| &o.expression))
        .chain(func.filter.as_deref())
    {
        count_cte_references_in_expr(arg, ref_counts);
    }
}

/// Count CTE references in an expression
pub(crate) fn count_cte_references_in_expr(expr: &Expression, ref_counts: &mut StringMap<usize>) {
    match expr {
        Expression::TableSource(ts) => {
            let name: &str = ts.name.value_lower.as_str();
            if let Some(count) = ref_counts.get_mut(name) {
                *count += 1;
            }
        }
        // A bare name is a column: a source is parsed as a TableSource
        Expression::Identifier(_) | Expression::Column(_) => {}
        Expression::JoinSource(js) => {
            count_cte_references_in_expr(&js.left, ref_counts);
            count_cte_references_in_expr(&js.right, ref_counts);
            if let Some(condition) = js.condition.as_deref() {
                count_cte_references_in_expr(condition, ref_counts);
            }
        }
        Expression::SubquerySource(sq) => {
            count_cte_references_in_stmt(&sq.subquery, ref_counts);
        }
        Expression::List(list) => {
            for element in &list.elements {
                count_cte_references_in_expr(element, ref_counts);
            }
        }
        Expression::ExpressionList(list) => {
            for element in &list.expressions {
                count_cte_references_in_expr(element, ref_counts);
            }
        }
        Expression::QuantifiedSet(quantified) => {
            count_cte_references_in_expr(&quantified.left, ref_counts);
        }
        Expression::ValuesSource(values) => {
            for value in values.rows.iter().flatten() {
                count_cte_references_in_expr(value, ref_counts);
            }
        }
        Expression::FunctionTableSource(source) => {
            for arg in &source.arguments {
                count_cte_references_in_expr(arg, ref_counts);
            }
        }
        Expression::ScalarSubquery(sq) => {
            count_cte_references_in_stmt(&sq.subquery, ref_counts);
        }
        Expression::In(in_expr) => {
            count_cte_references_in_expr(&in_expr.left, ref_counts);
            count_cte_references_in_expr(&in_expr.right, ref_counts);
        }
        Expression::Exists(ex) => {
            count_cte_references_in_stmt(&ex.subquery, ref_counts);
        }
        Expression::AllAny(all_any) => {
            count_cte_references_in_expr(&all_any.left, ref_counts);
            count_cte_references_in_stmt(&all_any.subquery, ref_counts);
        }
        Expression::Infix(infix) => {
            count_cte_references_in_expr(&infix.left, ref_counts);
            count_cte_references_in_expr(&infix.right, ref_counts);
        }
        Expression::Prefix(prefix) => {
            count_cte_references_in_expr(&prefix.right, ref_counts);
        }
        Expression::Between(between) => {
            count_cte_references_in_expr(&between.expr, ref_counts);
            count_cte_references_in_expr(&between.lower, ref_counts);
            count_cte_references_in_expr(&between.upper, ref_counts);
        }
        Expression::Cast(cast) => {
            count_cte_references_in_expr(&cast.expr, ref_counts);
        }
        Expression::Like(like) => {
            count_cte_references_in_expr(&like.left, ref_counts);
            count_cte_references_in_expr(&like.pattern, ref_counts);
            if let Some(escape) = like.escape.as_deref() {
                count_cte_references_in_expr(escape, ref_counts);
            }
        }
        Expression::FunctionCall(func) => count_cte_references_in_call(func, ref_counts),
        Expression::Case(case) => {
            for expr in case
                .value
                .as_deref()
                .into_iter()
                .chain(
                    case.when_clauses
                        .iter()
                        .flat_map(|w| [&w.condition, &w.then_result]),
                )
                .chain(case.else_value.as_deref())
            {
                count_cte_references_in_expr(expr, ref_counts);
            }
        }
        Expression::Aliased(aliased) => {
            count_cte_references_in_expr(&aliased.expression, ref_counts);
        }
        Expression::Window(window) => {
            count_cte_references_in_call(&window.function, ref_counts);
            for expr in window
                .partition_by
                .iter()
                .chain(window.order_by.iter().map(|o| &o.expression))
                .chain(window.frame_offsets())
            {
                count_cte_references_in_expr(expr, ref_counts);
            }
        }
        Expression::QualifiedIdentifier(_)
        | Expression::IntegerLiteral(_)
        | Expression::FloatLiteral(_)
        | Expression::StringLiteral(_)
        | Expression::BooleanLiteral(_)
        | Expression::NullLiteral(_)
        | Expression::IntervalLiteral(_)
        | Expression::Parameter(_)
        | Expression::Star(_)
        | Expression::QualifiedStar(_)
        | Expression::Default(_) => {}
    }
}
