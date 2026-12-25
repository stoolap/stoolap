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

//! The form of a statement, as flags the planner reads

/// Pre-computed characteristics of a SELECT statement
/// Some fields are computed for future optimizations but not yet used.
#[derive(Debug, Clone)]
pub struct QueryClassification {
    // === Basic query structure ===
    /// Whether the query has aggregate functions (COUNT, SUM, etc.)
    pub has_aggregation: bool,
    /// Whether the query has window functions (ROW_NUMBER, etc.)
    pub has_window_functions: bool,
    /// Whether the query has GROUP BY clause
    pub has_group_by: bool,
    /// Whether the query has ORDER BY clause
    pub has_order_by: bool,
    /// Whether the query has LIMIT clause
    pub has_limit: bool,
    /// Whether the query has OFFSET clause
    pub has_offset: bool,
    /// Whether the query has DISTINCT
    pub has_distinct: bool,
    /// Whether the query has DISTINCT ON (expr, ...)
    pub has_distinct_on: bool,
    /// Whether the query has CTEs (WITH clause)
    pub has_cte: bool,
    /// Whether the query has set operations (UNION, etc.)
    pub has_set_operations: bool,
    /// Whether the query has HAVING clause
    pub has_having: bool,

    // === SELECT clause analysis ===
    /// Whether the SELECT is `*` (all columns)
    pub is_select_star: bool,

    // === JOIN analysis ===
    /// Whether the query has any joins
    pub has_joins: bool,

    // === WHERE clause analysis ===
    /// Whether query has a WHERE clause
    pub has_where: bool,
    /// Whether WHERE clause has parameters ($1, $2, etc.)
    pub where_has_parameters: bool,
    /// Whether WHERE clause has any subqueries
    pub where_has_subqueries: bool,
    /// Whether WHERE has correlated subqueries (references outer columns)
    pub where_has_correlated_subqueries: bool,
    /// Whether WHERE or SELECT has non-deterministic functions (NOW, RANDOM, UUID, etc.)
    /// that return different values per execution and must not be semantically cached
    pub has_nondeterministic_functions: bool,

    // === SELECT clause correlated subqueries ===
    /// Whether any SELECT column has correlated subqueries
    pub select_has_correlated_subqueries: bool,
    /// Whether the SELECT list, HAVING, GROUP BY or a part of a named window
    /// an OVER reads holds a subquery of any form
    pub grouped_has_subqueries: bool,
    /// Whether the SELECT list, ORDER BY or DISTINCT ON holds a subquery of any form
    pub output_has_subqueries: bool,

    // === ORDER BY analysis ===
    /// Whether ORDER BY has correlated subqueries
    pub order_by_has_correlated_subqueries: bool,

    /// Whether the statement, or one inside it, names `_rowid_` or the row id
    /// slot a spelled one reads
    pub names_rowid: bool,
}
