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

/// Each statement `stmt` holds, not those inside them: its derived tables,
/// subqueries, set operation branches and CTE bodies
fn statements_inside<'s>(stmt: &'s SelectStatement, out: &mut Vec<&'s SelectStatement>) {
    each_statement_inside(stmt, &mut |inside| out.push(inside));
}

/// [`statements_inside`], each given to `f`
fn each_statement_inside<'s>(stmt: &'s SelectStatement, f: &mut dyn FnMut(&'s SelectStatement)) {
    fn from<'s>(source: &'s Expression, f: &mut dyn FnMut(&'s SelectStatement)) {
        match source {
            Expression::SubquerySource(derived) => f(&derived.subquery),
            Expression::JoinSource(join) => {
                from(&join.left, f);
                from(&join.right, f);
                if let Some(on) = join.condition.as_deref() {
                    each_nested_statement(on, f);
                }
            }
            Expression::ValuesSource(values) => {
                for value in values.rows.iter().flatten() {
                    each_nested_statement(value, f);
                }
            }
            Expression::FunctionTableSource(function) => {
                for argument in &function.arguments {
                    each_nested_statement(argument, f);
                }
            }
            _ => {}
        }
    }
    if let Some(source) = stmt.table_expr.as_deref() {
        from(source, f);
    }
    let grouping_sets = match &stmt.group_by.modifier {
        GroupByModifier::GroupingSets(sets) => sets.as_slice(),
        _ => &[],
    };
    for expr in stmt
        .columns
        .iter()
        .chain(&stmt.distinct_on)
        .chain(stmt.where_clause.as_deref())
        .chain(&stmt.group_by.columns)
        .chain(grouping_sets.iter().flatten())
        .chain(stmt.having.as_deref())
        .chain(stmt.order_by.iter().map(|o| &o.expression))
        .chain(stmt.limit.as_deref())
        .chain(stmt.offset.as_deref())
    {
        each_nested_statement(expr, f);
    }
    // A named window runs as far as a window names it
    let _ = Executor::try_for_each_used_window_value(stmt, &mut |value| {
        each_nested_statement(value, f);
        Ok::<(), std::convert::Infallible>(())
    });
    stmt.set_operations.iter().for_each(|op| f(&op.right));
    stmt.with
        .iter()
        .flat_map(|with| &with.ctes)
        .for_each(|cte| f(&cte.query));
}

/// Whether `stmt` reads a table AS OF anywhere: its FROM, a join side, or
/// any statement inside it
pub(crate) fn holds_as_of(stmt: &SelectStatement) -> bool {
    let mut holds = false;
    each_as_of(stmt, &mut |_, _| holds = true);
    holds
}

/// Each table `stmt` reads AS OF, at any depth
pub(crate) fn each_as_of<'s>(
    stmt: &'s SelectStatement,
    f: &mut dyn FnMut(&'s SimpleTableSource, &'s AsOfClause),
) {
    fn from<'s>(source: &'s Expression, f: &mut dyn FnMut(&'s SimpleTableSource, &'s AsOfClause)) {
        match source {
            Expression::TableSource(table) => {
                if let Some(as_of) = &table.as_of {
                    f(table, as_of);
                }
            }
            Expression::JoinSource(join) => {
                from(&join.left, f);
                from(&join.right, f);
            }
            _ => {}
        }
    }
    if let Some(source) = stmt.table_expr.as_deref() {
        from(source, f);
    }
    each_statement_inside(stmt, &mut |inside| each_as_of(inside, f));
}

/// Each table a subquery of `expr` reads AS OF, at any depth
pub(crate) fn each_as_of_in<'s>(
    expr: &'s Expression,
    f: &mut dyn FnMut(&'s SimpleTableSource, &'s AsOfClause),
) {
    each_nested_statement(expr, &mut |inside| each_as_of(inside, f));
}

/// A CTE `stmt` reads AS OF, by the names the statements around it,
/// `enclosing`, and its own WITH define where each is read
pub(crate) fn cte_read_as_of(stmt: &SelectStatement, enclosing: &[&str]) -> Option<SmartString> {
    scoped_cte_read_as_of(stmt, enclosing, None)
}

/// [`cte_read_as_of`] for the body of a recursive CTE named `recursive`,
/// which its UNION branches read and its anchor does not
fn scoped_cte_read_as_of<'a>(
    stmt: &'a SelectStatement,
    enclosing: &[&'a str],
    recursive: Option<&'a str>,
) -> Option<SmartString> {
    fn from(source: &Expression, names: &[&str]) -> Option<SmartString> {
        match source {
            Expression::TableSource(ts)
                if ts.as_of.is_some() && names.contains(&ts.name.value_lower.as_str()) =>
            {
                Some(ts.name.value_lower.clone())
            }
            Expression::JoinSource(join) => {
                from(&join.left, names).or_else(|| from(&join.right, names))
            }
            _ => None,
        }
    }
    let (mut found, names) = ctes_read_as_of(stmt.with.as_ref(), enclosing);
    if found.is_none() {
        found = stmt.table_expr.as_deref().and_then(|s| from(s, &names));
    }
    let branch_names: Vec<&str> = names.iter().copied().chain(recursive).collect();
    let ctes = stmt.with.iter().flat_map(|with| &with.ctes);
    each_statement_inside(stmt, &mut |inside| {
        let body = ctes.clone().any(|cte| std::ptr::eq(&*cte.query, inside));
        let branch = stmt
            .set_operations
            .iter()
            .any(|op| std::ptr::eq(&*op.right, inside));
        if found.is_none() && !body {
            found = cte_read_as_of(inside, if branch { &branch_names } else { &names });
        }
    });
    found
}

/// A CTE the bodies of `with` read AS OF, each body seeing the CTEs before
/// it, and a recursive one itself in its UNION branches; and the names the
/// statement then sees
pub(crate) fn ctes_read_as_of<'w>(
    with: Option<&'w WithClause>,
    enclosing: &[&'w str],
) -> (Option<SmartString>, Vec<&'w str>) {
    let mut names = enclosing.to_vec();
    let mut found = None;
    for cte in with.iter().flat_map(|with| &with.ctes) {
        let recursive = cte.is_recursive || with.is_some_and(|with| with.is_recursive);
        let own = cte.name.value_lower.as_str();
        if found.is_none() {
            found = scoped_cte_read_as_of(&cte.query, &names, recursive.then_some(own));
        }
        names.push(own);
    }
    (found, names)
}

/// A CTE named in `names` that a subquery of `expr` reads AS OF
pub(crate) fn expr_cte_read_as_of(expr: &Expression, names: &[&str]) -> Option<SmartString> {
    let mut found = None;
    each_nested_statement(expr, &mut |inside| {
        if found.is_none() {
            found = cte_read_as_of(inside, names);
        }
    });
    found
}

/// Whether a statement inside `stmt`, at any depth, has its own WITH with
/// a CTE `names` takes: there a name read by its text is that CTE
pub(crate) fn redefines_cte(stmt: &SelectStatement, names: &dyn Fn(&str) -> bool) -> bool {
    let mut inside = Vec::new();
    statements_inside(stmt, &mut inside);
    inside.into_iter().any(|nested| {
        nested
            .with
            .iter()
            .flat_map(|with| &with.ctes)
            .any(|cte| names(&cte.name.value_lower))
            || redefines_cte(nested, names)
    })
}

/// Each statement `expr` holds as a subquery, not those inside them
pub(super) fn nested_statements<'e>(expr: &'e Expression, out: &mut Vec<&'e SelectStatement>) {
    each_nested_statement(expr, &mut |nested| out.push(nested));
}

/// [`nested_statements`], each given to `f`
fn each_nested_statement<'e>(expr: &'e Expression, f: &mut dyn FnMut(&'e SelectStatement)) {
    match expr {
        Expression::ScalarSubquery(sq) => f(&sq.subquery),
        Expression::Exists(exists) => f(&exists.subquery),
        Expression::AllAny(all_any) => {
            each_nested_statement(&all_any.left, f);
            f(&all_any.subquery);
        }
        Expression::Aliased(aliased) => each_nested_statement(&aliased.expression, f),
        other => {
            let _ = for_each_child(other, &mut |child| {
                each_nested_statement(child, f);
                Ok(())
            });
        }
    }
}
