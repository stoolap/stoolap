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

//! SELECT Query Execution
//!
//! This module implements SELECT query execution including:
//! - Simple table scans
//! - WHERE clause filtering
//! - Column projection
//! - ORDER BY sorting
//! - LIMIT/OFFSET
//! - DISTINCT
//! - Aggregate functions and GROUP BY
//! - JOIN operations

use crate::common::CompactArc;
use crate::core::Result;
use crate::storage::traits::QueryResult;

use super::{
    aggregation, context, derived_merge, dml, explain, expression, join_executor, prepared_join,
    prepared_select, result, row_count, semantic_cache, ActiveTransaction,
};

mod aliases;
mod grouped;
mod join;
mod join_columns;
mod join_plan;
mod join_read;
mod layout;
mod select;
mod semantic;
mod session;
mod sources;

#[cfg(test)]
mod tests;

pub(crate) use join_plan::{
    any_constant_term, has_constant_term, split_join_where, true_for_no_row, CteNames,
    JoinIndexUse, SplitSide,
};
pub(in crate::executor) use join_read::{HOT_INNER_ROWS_PER_KEY, SMALL_OUTER_ROWS};
pub(crate) use layout::{
    bound_sort_inputs, order_by_inputs, refuse_ambiguous_inputs, uncopied_sort_inputs,
    ColumnSource, JoinOutput, LayoutSources, OutputLayout,
};
pub(crate) use semantic::{CacheReadAhead, EarlySemantic, ReadAhead};
pub(in crate::executor) use sources::FunctionRows;

use layout::SelectShape;
/// Maximum depth for nested views to prevent stack overflow. Unoptimized
/// code takes more stack per level, so a debug build allows fewer
pub const MAX_VIEW_DEPTH: usize = if cfg!(debug_assertions) { 16 } else { 32 };

/// Type alias for select execution results: (result, column_names, limit_offset_applied, shape)
/// Using CompactArc<Vec<String>> for column names enables zero-copy sharing across query execution.
type SelectOutput = (
    Box<dyn QueryResult>,
    CompactArc<Vec<String>>,
    bool,
    Option<SelectShape>,
);
type SelectResult = Result<SelectOutput>;
