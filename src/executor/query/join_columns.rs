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

use crate::common::names::eq_folded;
use crate::common::{KeyMap, KeySet};
use crate::core::RowVec;
use crate::executor::prepared_select::JoinBlocks;
use crate::executor::utils::{bare_name, combine_predicates_with_and, extract_base_column_name};
use crate::expr::compiler::RowAliases;
use crate::parser::ast::*;
use crate::parser::reads::visit_column_refs;
use crate::parser::text::split_qualified;
use crate::parser::token::{Position, Token, TokenType};

use super::join::MergedValues;

pub(super) type NamedJoinRows = (Vec<String>, RowVec, RowAliases);

/// `column` of the join side `alias` names, the two kept apart: either may
/// hold a dot
pub(super) fn side_column(alias: &str, column: &str) -> Expression {
    Expression::QualifiedIdentifier(QualifiedIdentifier {
        qualifier: Identifier::new(
            Token::new(TokenType::Identifier, alias, Position::default()),
            alias.to_string(),
        ),
        name: Identifier::new(
            Token::new(TokenType::Identifier, column, Position::default()),
            column.to_string(),
        ),
    })
}

/// The joined rows of `all_columns`, each NATURAL or USING pair shown once:
/// `excluded` holds each pair's right column and `renames` its left one's
/// place, the column its merged column reads and its bare name. A SELECT *
/// drops the right column and shows the merged one bare in the left one's
/// place; an explicit select list finds the merged one by its bare name too,
/// as a column of its own beside the qualified ones, so `a`, `x.a` and
/// `x.*` all see it
pub(super) fn merged_columns(
    stmt: &SelectStatement,
    all_columns: &[String],
    filtered_rows: RowVec,
    (excluded_column_indices, join_col_renames): (&[usize], &[(usize, usize, String)]),
    share_slots: bool,
) -> NamedJoinRows {
    if excluded_column_indices.is_empty() && join_col_renames.is_empty() {
        return (all_columns.to_vec(), filtered_rows, RowAliases::default());
    }
    // Check if SELECT * is used (need to deduplicate columns)
    let has_star = stmt
        .columns
        .iter()
        .any(|c| matches!(c, Expression::Star(_)));

    if has_star {
        // Create a set for O(1) lookup
        let excluded_set: KeySet<usize> = excluded_column_indices.iter().copied().collect();

        // Create rename map for join columns
        let rename_map: KeyMap<usize, (usize, &String)> = join_col_renames
            .iter()
            .map(|(place, read, name)| (*place, (*read, name)))
            .collect();

        // Build list of indices to keep (all except excluded)
        let kept_indices: Vec<usize> = (0..all_columns.len())
            .filter(|i| !excluded_set.contains(i))
            .collect();

        // Filter columns and apply renames for join columns
        let filtered_columns: Vec<String> = kept_indices
            .iter()
            .map(|&i| {
                if let Some((_, base_name)) = rename_map.get(&i) {
                    // Use unqualified name for join columns per SQL standard
                    (*base_name).clone()
                } else {
                    all_columns[i].clone()
                }
            })
            .collect();
        // A merged column shows the column it reads
        let read_indices: Vec<usize> = kept_indices
            .iter()
            .map(|i| rename_map.get(i).map_or(*i, |(read, _)| *read))
            .collect();

        // Filter row values using clone_subset, preserving row IDs
        let filtered_rows: RowVec = filtered_rows
            .into_iter()
            .map(|(row_id, row)| (row_id, row.clone_subset(&read_indices)))
            .collect();

        (filtered_columns, filtered_rows, RowAliases::default())
    } else if share_slots {
        let mut columns = all_columns.to_vec();
        let aliases = alias_merges(&mut columns, join_col_renames);
        (columns, filtered_rows, aliases)
    } else {
        let mut columns = all_columns.to_vec();
        let mut rows = filtered_rows;
        let appended = appended_merges(all_columns, join_col_renames);
        columns.extend(appended.clone().map(|(_, _, name)| name.clone()));
        let reads: Vec<usize> = appended.map(|(_, read, _)| *read).collect();
        let merged = MergedValues {
            coalesced: &[],
            appended: &reads,
        };
        for (_, row) in rows.iter_mut() {
            merged.push_onto(row);
        }
        (columns, rows, RowAliases::default())
    }
}

/// Append the merged names without appending their values to the joined row.
pub(super) fn alias_merges(
    columns: &mut Vec<String>,
    renames: &[(usize, usize, String)],
) -> RowAliases {
    let width = columns.len();
    let (names, reads): (
        smallvec::SmallVec<[String; 1]>,
        smallvec::SmallVec<[usize; 1]>,
    ) = appended_merges(columns, renames)
        .map(|(_, read, name)| (name.clone(), *read))
        .unzip();
    columns.extend(names);
    RowAliases::new(width, reads)
}

/// The merges of `join_col_renames` a select list without a star reads as
/// a column of its own, at the end; a full join's merged column is its own,
/// named bare already
pub(super) fn appended_merges<'a>(
    all_columns: &'a [String],
    join_col_renames: &'a [(usize, usize, String)],
) -> impl Iterator<Item = &'a (usize, usize, String)> + Clone {
    join_col_renames
        .iter()
        .filter(|(_, read, name)| all_columns[*read] != *name)
}

/// `named`, the names of joined rows holding each of the pairs `merges`
/// apart, renamed in place: the column each pair's merged column reads
/// bare, as the one a bare name reads; the other, when no qualifier names
/// it, takes a name no reference spells, as only that merged column answers
/// its name. A column a later merge reads through as its other column
/// keeps its name: a table's column keeps its qualifier
pub(super) fn merged_names(
    mut named: Vec<String>,
    merges: &[(usize, usize, usize)],
) -> Vec<String> {
    if merges.is_empty() {
        return named;
    }
    // Each pair's other column, one bit a column up to the last pair column;
    // a merge's pairs read the columns of the merges under it, so a column
    // read and also another pair's other column is one a later merge reads
    // through. A full join's merged column, past the pairs, is no other
    let last = merges.iter().map(|&(left, right, _)| left.max(right));
    let mut others: smallvec::SmallVec<[u64; 4]> =
        smallvec::smallvec![0; last.max().unwrap_or(0) / 64 + 1];
    for &(left, right, read) in merges {
        for other in [left, right].into_iter().filter(|&at| at != read) {
            others[other / 64] |= 1 << (other % 64);
        }
    }
    let passed = |at: usize| {
        others
            .get(at / 64)
            .is_some_and(|bits| bits & (1 << (at % 64)) != 0)
    };
    for &(left, right, read) in merges {
        if !passed(read) {
            // Its name less the qualifier, in place
            let cut = named[read].len() - bare_name(&named[read]).len();
            named[read].replace_range(..cut, "");
        }
        for other in [left, right].into_iter().filter(|&at| at != read) {
            if split_qualified(&named[other]).is_none() {
                named[other] = format!("\u{0}merged#{other}");
            }
        }
    }
    named
}

/// Into `excluded` and `renames`, as [`merged_columns`] takes them, the pairs
/// `held`'s joined sides merge, which the blocks read apart, over `columns`,
/// for `stmt`'s star or a qualified star; the left columns a clause names
/// bare otherwise, to name bare in place. A column already named is named once
pub(super) fn side_pairs(
    stmt: &SelectStatement,
    held: &JoinBlocks,
    columns: &[String],
    (excluded, renames): (&mut Vec<usize>, &mut Vec<(usize, usize, String)>),
) -> Vec<(usize, String)> {
    let star = stmt
        .columns
        .iter()
        .any(|c| matches!(c, Expression::Star(_)));
    let qualified_star = stmt
        .columns
        .iter()
        .any(|c| matches!(c, Expression::QualifiedStar(_)));
    let mut in_place: Vec<(usize, String)> = Vec::new();
    for (left, right, slot) in held.side_merges() {
        if star {
            excluded.push(right);
            // A full join's merged column shows in its left column's place
            if slot != left && slot != right {
                excluded.push(slot);
            }
        }
        // A merge over another reads the column at the end of their chain,
        // named once there, the outer join's merge included
        let read = held.side_merged_at(left);
        let name = bare_name(&columns[left]);
        let named = renames
            .iter()
            .any(|(place, at, _)| held.side_merged_at(*place) == read || *at == read)
            || in_place.iter().any(|(at, _)| *at == read);
        if named || !(star || names_bare(stmt, name)) {
            continue;
        }
        match star || qualified_star {
            true => renames.push((left, read, name.to_string())),
            false => in_place.push((read, name.to_string())),
        }
    }
    in_place
}

/// `columns` and `rows`, joined rows of a join path that does not run
/// [`merged_columns`] itself, with the pairs of `held`'s joined sides shown
/// as the join's own are; as they are without `held`
pub(super) fn merged_side_rows(
    stmt: &SelectStatement,
    held: Option<&JoinBlocks>,
    columns: Vec<String>,
    rows: RowVec,
    share_slots: bool,
) -> NamedJoinRows {
    let Some(held) = held else {
        return (columns, rows, RowAliases::default());
    };
    let (mut excluded, mut renames) = (Vec::new(), Vec::new());
    let in_place = side_pairs(stmt, held, &columns, (&mut excluded, &mut renames));
    let (mut columns, rows, aliases) = match excluded.is_empty() && renames.is_empty() {
        true => (columns, rows, RowAliases::default()),
        false => merged_columns(stmt, &columns, rows, (&excluded, &renames), share_slots),
    };
    for (at, name) in in_place {
        columns[at] = name;
    }
    (columns, rows, aliases)
}

/// Whether a clause of `stmt` the projection, grouping or sort reads by name
/// names `name` bare, or reads more than its names say
fn names_bare(stmt: &SelectStatement, name: &str) -> bool {
    if !stmt.window_defs.is_empty() {
        return true;
    }
    let mut named = false;
    let clauses = stmt
        .columns
        .iter()
        .chain(&stmt.group_by.columns)
        .chain(stmt.having.as_deref())
        .chain(stmt.order_by.iter().map(|ob| &ob.expression))
        .chain(&stmt.distinct_on);
    for clause in clauses {
        let read_all = visit_column_refs(clause, &mut |column| {
            if let Expression::Identifier(id) = column {
                named |= eq_folded(name, &id.value_lower);
            }
        });
        if !read_all || named {
            return true;
        }
    }
    false
}

/// Each column a join merges: its place, the column it reads, its bare name
type MergedRenames = Vec<(usize, usize, String)>;

/// The pairs a join merges, each its left and right column in the joined row
/// and the one its merged column reads, past the row for a full join's
type MergedPairs = Vec<(usize, usize, usize)>;

/// The equalities a NATURAL join or a USING list makes of the sides'
/// columns, each spelled by `column(right, index)`, the columns SELECT *
/// leaves out, each merged column's place, the column it reads and its
/// unqualified name, and the pairs; none for any other join
pub(super) fn natural_join_condition(
    join_type: &str,
    join_source: &JoinTableSource,
    left_columns: &[String],
    right_columns: &[String],
    column: impl Fn(bool, usize) -> Expression,
) -> (Option<Expression>, Vec<usize>, MergedRenames, MergedPairs) {
    if !join_type.contains("NATURAL") && join_source.using_columns.is_empty() {
        return (None, Vec::new(), Vec::new(), Vec::new());
    }
    // Find common columns between left and right tables
    // For this, we extract the base column name (without table qualifier)
    let left_base_cols: Vec<(usize, String)> = left_columns
        .iter()
        .enumerate()
        .map(|(i, c)| (i, extract_base_column_name(c)))
        .collect();

    let right_base_cols: Vec<(usize, String)> = right_columns
        .iter()
        .enumerate()
        .map(|(i, c)| (i, extract_base_column_name(c)))
        .collect();

    // Determine which columns to match
    // For NATURAL JOIN: all common columns
    // For USING clause: only specified columns
    let using_col_names: Vec<String> = join_source
        .using_columns
        .iter()
        .map(|c| c.value_lower.to_string())
        .collect();

    // Find matching column pairs and track excluded right-side columns
    // Also track left columns to rename to unqualified names per SQL standard
    let mut conditions: Vec<Expression> = Vec::new();
    let mut excluded_right_indices: Vec<usize> = Vec::new();
    let mut join_column_renames: Vec<(usize, usize, String)> = Vec::new();

    // Each name the join merges is one column of each side: the one named
    // bare, a side that is a join's merged column, else its first of that name
    let side_column = |columns: &[String], base: &[(usize, String)], name: &str| {
        let bare = columns
            .iter()
            .position(|c| split_qualified(c).is_none() && extract_base_column_name(c) == name);
        bare.or_else(|| base.iter().find(|(_, b)| b == name).map(|(at, _)| *at))
    };
    // The names it merges in the order its scope takes them: the USING
    // list's, else the left side's columns'
    let names: Vec<&str> = match using_col_names.is_empty() {
        true => left_base_cols.iter().map(|(_, b)| b.as_str()).collect(),
        false => using_col_names.iter().map(String::as_str).collect(),
    };
    let width = left_columns.len() + right_columns.len();
    let mut pairs: MergedPairs = Vec::new();
    for left_base in names {
        if join_column_renames
            .iter()
            .any(|(_, _, name)| name.as_str() == left_base)
        {
            continue;
        }
        let (Some(left_idx), Some(right_idx), Some(&(left_place, _))) = (
            side_column(left_columns, &left_base_cols, left_base),
            side_column(right_columns, &right_base_cols, left_base),
            left_base_cols.iter().find(|(_, b)| b.as_str() == left_base),
        ) else {
            continue;
        };

        // Track right-side columns to exclude from SELECT *
        // The index in all_columns is left_columns.len() + right_idx
        let right_at = left_columns.len() + right_idx;
        excluded_right_indices.push(right_at);
        // The merged column, in the left side's first column's place, under
        // its bare name; a full join's past the joined row, which no star shows
        let past = width + pairs.iter().filter(|p| p.2 >= width).count();
        let read = super::prepared_select::merged_slot(join_type, left_idx, right_at, past);
        if read == past {
            excluded_right_indices.push(read);
        }
        pairs.push((left_idx, right_at, read));
        join_column_renames.push((left_place, read, left_base.to_string()));

        // Create equality condition: left_col = right_col
        conditions.push(Expression::Infix(InfixExpression::new(
            Token::new(TokenType::Operator, "=", Position::default()),
            Box::new(column(false, left_idx)),
            "=".to_string(),
            Box::new(column(true, right_idx)),
        )));
    }

    match combine_predicates_with_and(conditions) {
        None => (None, Vec::new(), Vec::new(), Vec::new()),
        combined => (combined, excluded_right_indices, join_column_renames, pairs),
    }
}
