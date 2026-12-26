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

//! Aggregation and GROUP BY Execution
//!
//! This module implements aggregation with GROUP BY and HAVING clauses:
//!
//! - Global aggregation (without GROUP BY): `SELECT COUNT(*) FROM table`
//! - Grouped aggregation: `SELECT category, SUM(amount) FROM sales GROUP BY category`
//! - HAVING clause: `SELECT category, SUM(amount) FROM sales GROUP BY category HAVING SUM(amount) > 100`

pub(crate) use crate::expr::calls::grouping_flag_calls;
use crate::parser::ast::Expression;

use super::Executor;
use super::{expression, prepared_select, query_classification, row_count, utils, volatility};

mod calls;
mod execute;
mod feed;
mod grouping;
mod projection;

pub use calls::SqlAggregateFunction;
pub(crate) use calls::{
    aggregate_extra_args, extra_args_failure, extra_args_literal, row_args, CallInputs, Modifiers,
    COUNT_STAR,
};
pub(super) use feed::{FeedInput, PartRun, RowSource};
pub(crate) use feed::{HeldFeed, HeldNames};
pub use grouping::GroupByItem;
pub(crate) use grouping::{
    aggregate_alias_key, aggregate_group_key, aggregate_slot_keys, check_grouped_reads,
    group_item_read, grouped_item, grouping_items, repeated_columns, ungrouped_column, GroupName,
    KeyOf,
};
pub(crate) use projection::{
    column_refs, compile_over_groups, compile_over_pair, compile_over_slots, has_group_by,
    item_slot, run_context, slot_context, slot_params, sort_key_call_slots, AggregateSlots,
    PostProjection,
};

// Re-export for backward compatibility
pub use super::utils::{expression_contains_aggregate, is_aggregate_function};

/// Every path that builds an aggregate result. Each ends in
/// `finish_aggregation`, which records the path for the equivalence tests
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AggregatePath {
    General,
    /// One row from what the table keeps: counts, distinct counts, sums, bounds
    Stats,
    /// One row the table computes over the rows the WHERE passes
    StorageFiltered,
    /// One row fed by every row of the table
    GlobalScan,
    StorageGrouped,
    StreamingGroupBy,
    /// MIN or MAX read from an index's end
    IndexBound,
    /// A prepared subquery block that aggregates, per call or by key
    PreparedBlock,
    /// A prepared block's COUNT(*) of one indexed key, counted from the index
    IndexCount,
    /// The groups of a planned statement, fed by the rows its read passes
    HashGroups,
}

impl AggregatePath {
    /// Notes, under test-failpoints and for an EXPLAIN ANALYZE run, that this
    /// path answered; the shortcuts that do not end in `finish_aggregation`
    /// call it themselves
    #[inline]
    pub(crate) fn taken(self) {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::aggregate_path_taken(self as usize);
        super::path_trace::note("aggregate", self.name());
    }

    pub(crate) const fn name(self) -> &'static str {
        match self {
            AggregatePath::General => "general",
            AggregatePath::Stats => "stats",
            AggregatePath::StorageFiltered => "storage_filtered",
            AggregatePath::GlobalScan => "global_scan",
            AggregatePath::StorageGrouped => "storage_grouped",
            AggregatePath::StreamingGroupBy => "streaming_group_by",
            AggregatePath::IndexBound => "index_bound",
            AggregatePath::PreparedBlock => "prepared_block",
            AggregatePath::IndexCount => "index_count",
            AggregatePath::HashGroups => "hash_groups",
        }
    }
}

#[cfg(any(test, feature = "test-failpoints"))]
impl AggregatePath {
    pub(crate) const ALL: [AggregatePath; 10] = [
        AggregatePath::General,
        AggregatePath::Stats,
        AggregatePath::StorageFiltered,
        AggregatePath::GlobalScan,
        AggregatePath::StorageGrouped,
        AggregatePath::StreamingGroupBy,
        AggregatePath::IndexBound,
        AggregatePath::PreparedBlock,
        AggregatePath::IndexCount,
        AggregatePath::HashGroups,
    ];
}

impl Executor {
    /// Convert an expression to a display string: the one stringifier, so
    /// two aggregates over different expressions never share a name
    fn expression_to_string(&self, expr: &Expression) -> String {
        super::utils::expression_to_string(expr)
    }
}

#[cfg(test)]
mod tests;
