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

use crate::common::{KeyMap, SmartString, StringMap};
use crate::parser::ast::{
    Expression, GroupByModifier, Identifier, QualifiedIdentifier, SelectStatement,
};

use crate::common::names::{eq_folded, eq_names};
use crate::parser::reads::{visit_column_refs, visit_column_refs_outside};
use crate::parser::text::{qualified, split_qualified, QUALIFIER_SEP};

// ============================================================================
// Column Index Utilities
// ============================================================================

/// Build a column name to index map for fast column lookups.
/// Column names are lowercased for case-insensitive matching.
/// Also adds unqualified base names as fallbacks for qualified columns
/// (e.g., "t.val" also registers "val") when the base name is unambiguous.
pub fn build_column_index_map(columns: &[String]) -> StringMap<usize> {
    let mut map: StringMap<usize> = StringMap::with_capacity(columns.len());
    let mut bases: Vec<(String, usize)> = Vec::new();
    for (i, c) in columns.iter().enumerate() {
        let lower = c.to_lowercase();
        if let Some((_, base)) = split_qualified(&lower) {
            bases.push((base.to_string(), i));
        }
        map.insert(lower, i);
    }
    // Add unqualified fallbacks for qualified column names (e.g., "t.val" → "val")
    // Only add when the base name is unambiguous (appears in exactly one table)
    // and doesn't conflict with an existing entry (e.g., an unqualified column)
    let mut base_count: KeyMap<&str, u8> = KeyMap::default();
    for (base, _) in &bases {
        let entry = base_count.entry(base.as_str()).or_insert(0);
        *entry = entry.saturating_add(1);
    }
    let unique: Vec<bool> = bases
        .iter()
        .map(|(base, _)| base_count.get(base.as_str()) == Some(&1))
        .collect();
    for ((base, i), unique) in bases.into_iter().zip(unique) {
        if unique && !map.contains_key(&base) {
            map.insert(base, i);
        }
    }
    map
}

/// The column `qualifier.name` reads, lowercase, `own` the column so
/// qualified, `find` finding a column by its name, `qualifies` telling
/// whether a column is qualified by a qualifier and `bare` whether a column
/// is named bare: `own`, else the bare name when no column is qualified by
/// the qualifier, as over one source named bare, or when that column is
/// named bare, as one a USING or NATURAL join merges; None for another
/// source's
pub(crate) fn by_qualifier(
    own: Option<usize>,
    qualifier: &str,
    name: &str,
    find: impl FnOnce(&str) -> Option<usize>,
    qualifies: impl FnOnce(&str) -> bool,
    bare: impl FnOnce(usize) -> bool,
) -> Option<usize> {
    if own.is_some() {
        return own;
    }
    let found = find(name)?;
    (!qualifies(qualifier) || bare(found)).then_some(found)
}

/// [`by_qualifier`] over `map`, built by [`build_column_index_map`]
pub(crate) fn qualified_key_index(map: &StringMap<usize>, key: &str) -> Option<usize> {
    let own = map.get(key).copied();
    let Some((qualifier, name)) = split_qualified(key) else {
        return own;
    };
    by_qualifier(
        own,
        qualifier,
        name,
        |name| map.get(name).copied(),
        |qualifier| {
            map.keys()
                .any(|key| split_qualified(key).is_some_and(|(q, _)| q == qualifier))
        },
        |index| {
            !map.iter()
                .any(|(key, &at)| at == index && split_qualified(key).is_some())
        },
    )
}

/// [`qualified_key_index`] of `qualifier.name`, both lowercase
pub(crate) fn qualified_index(
    map: &StringMap<usize>,
    qualifier: &str,
    name: &str,
) -> Option<usize> {
    qualified_key_index(map, &qualified(qualifier, name))
}

// ============================================================================
// Expression Extraction Utilities
// ============================================================================

/// The columns an expression reads, by lower-case name; false when the
/// expression reads something a name cannot stand for (a star outside a
/// function's argument, a subquery, a window), so the caller reads every
/// column instead
pub(crate) fn collect_column_names(
    expr: &Expression,
    out: &mut Vec<crate::common::SmartString>,
) -> bool {
    visit_column_refs(expr, &mut |column| push_column_name(column, out))
}

/// The bare name of `column`, a column reference, added to `out`
fn push_column_name(column: &Expression, out: &mut Vec<crate::common::SmartString>) {
    match column {
        Expression::Identifier(id) => out.push(id.value_lower.clone()),
        Expression::QualifiedIdentifier(q) => out.push(q.name.value_lower.clone()),
        _ => {}
    }
}

/// The columns a statement reads, as a mask over the columns of its row,
/// each name marking every column it spells, from its SELECT list,
/// `filters`, GROUP BY, HAVING and ORDER BY; None when any of them reads
/// something a name cannot stand for, or a name that is neither a column
/// nor a SELECT alias
pub(crate) fn needed_columns<'a, 'c>(
    stmt: &'a SelectStatement,
    filters: impl IntoIterator<Item = &'a Expression>,
    columns_lower: impl Iterator<Item = &'c str> + Clone,
) -> Option<Vec<bool>> {
    let mut names = Vec::new();
    let grouping_sets = match &stmt.group_by.modifier {
        GroupByModifier::GroupingSets(sets) => sets.as_slice(),
        _ => &[],
    };
    let exprs = stmt
        .columns
        .iter()
        .chain(stmt.distinct_on.iter())
        .chain(stmt.group_by.columns.iter())
        .chain(grouping_sets.iter().flatten())
        .chain(stmt.having.as_deref())
        .chain(stmt.order_by.iter().map(|o| &o.expression))
        .chain(filters);
    // A window's columns are its call's, and its partition's, its order's and
    // its frame's as it runs with them, a named window's from its definition
    let window_names = std::cell::RefCell::new(Vec::new());
    let windows_read = std::cell::Cell::new(true);
    let skip = |expr: &Expression| {
        let Expression::Window(window) = expr else {
            return false;
        };
        let Some((partition_by, order_by, frame)) = window.resolved(&stmt.window_defs) else {
            windows_read.set(false);
            return true;
        };
        let call = &window.function;
        let parts = call
            .arguments
            .iter()
            .filter(|a| !matches!(a, Expression::Star(_)))
            .chain(call.filter.as_deref())
            .chain(call.order_by.iter().map(|o| &o.expression))
            .chain(partition_by)
            .chain(order_by.iter().map(|o| &o.expression))
            .chain(frame.into_iter().flat_map(|frame| frame.offsets()));
        let mut window_names = window_names.borrow_mut();
        let read = parts.fold(true, |read, part| {
            collect_column_names(part, &mut window_names) & read
        });
        windows_read.set(windows_read.get() && read);
        true
    };
    for expr in exprs {
        let read = visit_column_refs_outside(expr, &skip, &mut |c| push_column_name(c, &mut names));
        if !read {
            return None;
        }
    }
    if !windows_read.get() {
        return None;
    }
    names.extend(window_names.into_inner());
    let mut mask = vec![false; columns_lower.clone().count()];
    for name in names {
        let mut spelled = false;
        for (read, column) in mask.iter_mut().zip(columns_lower.clone()) {
            if column == name.as_str() {
                *read = true;
                spelled = true;
            }
        }
        let is_alias = || {
            stmt.columns
                .iter()
                .any(|c| matches!(c, Expression::Aliased(a) if a.alias.value_lower == name))
        };
        if !spelled && !is_alias() {
            return None;
        }
    }
    Some(mask)
}

/// Extract the column name from an Identifier or QualifiedIdentifier expression.
/// Returns the column name without table qualifier.
#[inline]
pub fn extract_column_name(expr: &Expression) -> Option<String> {
    column_name_of(expr).map(SmartString::to_string)
}

/// The column name `extract_column_name` returns, as the expression holds it
#[inline]
pub fn column_name_of(expr: &Expression) -> Option<&SmartString> {
    match expr {
        Expression::Identifier(Identifier { value, .. }) => Some(value),
        Expression::QualifiedIdentifier(QualifiedIdentifier { name, .. }) => Some(&name.value),
        // A column the prepared builder bound in the table's own scope
        Expression::Column(column) => Some(&column.name.value),
        _ => None,
    }
}

// ============================================================================
// Column Name Utilities
// ============================================================================

/// Extract the base (unqualified) column name from a potentially qualified column name.
/// For "table.column" returns "column", for "column" returns "column".
/// The result is always lowercase for case-insensitive comparisons.
#[inline]
pub fn extract_base_column_name(col_name: &str) -> String {
    bare_name(col_name).to_lowercase()
}

// ============================================================================
// Column Index Utilities
// ============================================================================

/// Extract column name from identifier expression with optional qualifier.
/// Returns (qualifier, column_name) where qualifier is Some for qualified identifiers.
/// Column names are returned in lowercase for case-insensitive matching.
#[inline]
pub fn extract_column_name_with_qualifier(expr: &Expression) -> Option<(Option<String>, String)> {
    match expr {
        Expression::Identifier(id) => Some((None, id.value_lower.to_string())),
        Expression::QualifiedIdentifier(qid) => Some((
            Some(qid.qualifier.value_lower.to_string()),
            qid.name.value_lower.to_string(),
        )),
        _ => None,
    }
}

/// Find column index in column list, handling qualified names.
/// Supports exact match and qualified match (table.column).
///
/// IMPORTANT: When a qualifier is provided (e.g., "t2" for "t2.id"),
/// we ONLY match columns that have that exact qualifier. This prevents
/// incorrectly matching "t1.id" when looking for "t2.id".
pub fn find_column_index(col_info: &(Option<String>, String), columns: &[String]) -> Option<usize> {
    let (qualifier, col_name) = col_info;

    // Pre-compute qualified name if qualifier exists (avoid format! in loop)
    let qualified = qualifier.as_ref().map(|q| qualified(q, col_name));

    // First pass: try exact or qualified match
    for (idx, column) in columns.iter().enumerate() {
        let col_lower = column.to_lowercase();

        // Try exact match (unqualified column name)
        if col_lower == *col_name {
            return Some(idx);
        }

        // Try qualified match (table.column)
        if let Some(ref q) = qualified
            && col_lower == *q
        {
            return Some(idx);
        }
    }

    // Second pass: ONLY if no qualifier was provided, try suffix match
    // This allows matching "id" against "t1.id" when the column ref is just "id"
    if qualifier.is_none() {
        for (idx, column) in columns.iter().enumerate() {
            if split_qualified(column).is_some_and(|(_, name)| name.to_lowercase() == *col_name) {
                return Some(idx);
            }
        }
    }

    None
}

/// The one column of `columns` that `name`, spelled as a condition names
/// it, can mean: a qualified name its own column alone, a bare one any
/// column of that name. None when none or more than one could be meant,
/// as a bare name after a USING merge, whose column the kind of join decides
pub fn find_sole_column(name: &str, columns: &[String]) -> Option<usize> {
    let lower = name.to_lowercase();
    let qualified = split_qualified(&lower).is_some();
    let mut found = None;
    for (at, column) in columns.iter().enumerate() {
        let column = column.to_lowercase();
        let meant = column == lower
            || (!qualified && split_qualified(&column).is_some_and(|(_, bare)| bare == lower));
        if meant {
            if found.is_some() {
                return None;
            }
            found = Some(at);
        }
    }
    found
}

/// A column's own name, without the qualifier its text may carry
#[inline]
pub fn bare_name(column: &str) -> &str {
    split_qualified(column).map_or(column, |(_, name)| name)
}

/// The name a column text shows: its qualifier and name joined by a dot
pub fn shown_name(column: &str) -> std::borrow::Cow<'_, str> {
    match column.contains(QUALIFIER_SEP) {
        true => std::borrow::Cow::Owned(column.replace(QUALIFIER_SEP, ".")),
        false => std::borrow::Cow::Borrowed(column),
    }
}

/// The same for a column `qualifier` qualifies, named `name`
#[inline]
pub(crate) fn eq_folded_qualified(column: &str, qualifier: &str, name: &str) -> bool {
    split_qualified(column).is_some_and(|(q, n)| eq_folded(q, qualifier) && eq_folded(n, name))
}

/// Each column a qualified star over `qualifier` takes from `columns`, as
/// its index and where its bare name starts: the columns named
/// `qualifier.name`, the part before the dot lowercased on its own, or,
/// when none is and `table_alias` is the qualifier, every column. The one
/// rule every projection expands `qualifier.*` by
pub(crate) fn for_each_qualified_star_column(
    columns: &[String],
    qualifier: &str,
    table_alias: Option<&str>,
    mut take: impl FnMut(usize, usize),
) {
    let mut found = false;
    for (idx, column) in columns.iter().enumerate() {
        if let Some(start) = qualified_name_start(column, qualifier) {
            take(idx, start);
            found = true;
        }
    }
    if !found && table_alias.is_some_and(|alias| eq_names(alias, qualifier)) {
        (0..columns.len()).for_each(|idx| take(idx, 0));
    }
}

/// Where the bare name of `column` starts when its qualifier is `qualifier`
fn qualified_name_start(column: &str, qualifier: &str) -> Option<usize> {
    let (q, _) = split_qualified(column)?;
    eq_names(q, qualifier).then_some(q.len() + QUALIFIER_SEP.len_utf8())
}
