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

//! The prepared runner: a plain single-table SELECT, or a statement whose
//! subqueries a family takes, prepared once per cached plan into programs,
//! and run with each subquery as a block whose outer reads fill parameter
//! slots.

use parking_lot::RwLock;
use std::cell::{Cell, OnceCell, RefCell};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use crate::common::{KeyMap, KeySet};
use smallvec::SmallVec;

use crate::common::names::eq_names;
use crate::common::{CompactArc, SmartString, StringMap};
use crate::core::predicate::{kind, KeySide, PredicateSet};
use crate::core::{
    is_rowid_name, DataType, Error, Operator, ParamVec, Result, Row, RowVec, Schema, SchemaColumn,
    Value, ROWID_NAME, ROWID_SLOT,
};
use crate::functions::aggregate::{CallTemplate, ColumnsKey, CompiledAggregate, GroupedAggregates};
use crate::functions::{global_registry, FunctionRegistry, Volatility};
use crate::parser::ast::*;
pub(crate) use crate::parser::order_keys::{set_operation_key_column, set_operation_key_item};
pub(super) use crate::parser::reads::for_each_child;
pub(crate) use crate::parser::reads::mentions_subquery;
use crate::parser::scope::unknown_qualifier;
use crate::parser::token::{Position, Token, TokenType};
use crate::storage::expression::InListExpr;
use crate::storage::expression::{
    AndExpr, ComparisonExpr, ConstBoolExpr, Expression as StorageExpr,
};
use crate::storage::mvcc::engine::ViewDefinition;
use crate::storage::mvcc::index_plan;
use crate::storage::mvcc::version_store::LayoutToken;
use crate::storage::traits::transaction::TableUse;
use crate::storage::traits::{
    CappedEqual, Engine, ProbeScratch, QueryResult, ScanAccess, Scanner, Table, Transaction,
};

use super::aggregation::{
    aggregate_alias_key, aggregate_extra_args, aggregate_group_key, aggregate_slot_keys,
    check_grouped_reads, compile_over_slots, group_item_read, grouped_item, grouping_items,
    ungrouped_column, AggregatePath, CallInputs, FeedInput, GroupByItem, HeldFeed, HeldNames,
    Modifiers, PartRun, PostProjection, RowSource, SqlAggregateFunction, COUNT_STAR,
};
use super::context::{
    cache_block_answer, get_cached_block_answer, subquery_cache_tables, BlockAnswer, BlockOrigin,
    CteScope, ExecutionContext, ExistsKeys, ExistsOutcome, KeptMembers, MemberKeys, MemberSet,
    SubqueryStamp,
};
use super::expr_key::ExprKey;
use super::expression::{
    known_params, more_than_one_row, parameter_slot, CompareOp, CompileContext, CompileError,
    ExecuteContext, ExprCompiler, ExprVM, HeldOnce, Op, Program, QuantifiedMembers, RowComparison,
    RowFilter, RowMembers, RowTest, SharedProgram, SubqueryExecutor,
};
use super::operators::index_nested_loop::{crosses_inner_key, EQUALITY_CANDIDATE_CAP};
use super::planned_aggregate::{AggregatePlan, AggregateRead, GlobalSource};
use super::prepared_join::{JoinSide, JoinSides, Shelf, SideLeaf};
use super::projection::{Item, Projection};
use super::pushdown::{self, coerce_constant, read_as_column, scan_compares};
use super::query::{
    any_constant_term, has_constant_term, true_for_no_row, ColumnSource, FunctionRows,
    OutputLayout, ReadAhead,
};
use super::query_cache::{CompiledExecution, NestedPlan, PlanValidity};
use super::query_classification::{get_classification, QueryClassification};
use super::result::{
    AliasedResult, DistinctResult, DistinctRows, ExecutorResult, FilteredResult, LimitedResult,
    ProjectionResult, ScannerResult,
};
use super::utils::{
    bare_name, build_column_index_map, combine_predicates_with_and, expr_names_rowid,
    expression_contains_aggregate, extract_literal_value, flip_operator,
    for_each_qualified_star_column, get_table_alias_from_expr, infix_to_operator,
    is_aggregate_function, item_name, named_as_written, names_rowid, needed_columns,
    order_by_names_an_alias, qualified, qualified_reference, rowids_respelled, split_qualified,
    strip_table_qualifier, value_to_expression, visit_column_refs, visit_column_refs_outside,
    where_without_aggregates, QUALIFIER_SEP,
};
use super::volatility::{
    expression_draws_per_call, expression_volatility, statement_constant, statement_draws_per_call,
};
use super::window::{
    HeldWindow, WindowOutput, WindowPreGroupedState, WindowPreSortedState, WindowRows,
};
use super::{
    aggregation, cte, dml, expression, parallel, path_trace, planned_aggregate, query,
    query_classification, result, row_count, utils, window, Executor,
};
use crate::common::deadline::{Deadline, DeadlineSite};
use crate::expr::subquery::has_subqueries;
use crate::planner::block::{self as block_plan, BlockRuns, CallRead};
use crate::planner::{
    distinct_values_column, keys_ordered_read, nearest_read, ordered_read, scan_choice, KeyRead,
    NearestRead, OrderedRead, Plan, PlanText, Read, ScanChoice, Step,
};
use crate::storage::mvcc::VersionStore;

mod as_of;
mod builder;
mod family;
mod filter;
mod grouped;
mod join;
mod names;
mod paths;
mod projection;
mod rewrite;
mod runner;
mod select;
mod source;
mod statement;
mod subquery;
mod walk;
mod writes;

use as_of::nested_statements;
pub(crate) use as_of::{
    cte_read_as_of, ctes_read_as_of, expr_cte_read_as_of, expr_holds_as_of, holds_as_of,
    redefines_cte,
};
use builder::{Builder, Rewritten, SelectItems};
use family::{
    clause_block, exists_drops_order, exists_rewrites_items, grouped_block, grouped_with_subquery,
    statement_order, volatile_alias_keys, windowed_block, Family, Site,
};
use filter::{
    keyset_start, member_rows, BoundPushdown, PassedRows, Passing, PreparedWhere, SetScan, SetSlot,
    SourceRead, StreamedRows, Take, WhereParts, WhereProgram, WhereRest, WhereScan,
};
pub(crate) use grouped::{GroupedRun, PreparedGrouped};
pub(crate) use join::{explain_crossing_parts, JoinBlocks};
pub(crate) use names::{
    ambiguous_column, joined_aliases, merged_condition, merged_leaf, merged_slot,
};
use names::{
    check_key_names, check_names, ident, leaf_scope, mentions_column, merged_once, output_width,
    projected_aliases, qualified_star_columns, qualified_star_in, side_scopes, star_columns,
    star_width, view_names, Chain, Check, KeyReads, Level, Reach, Reads, ScopeTable, StatementWalk,
};
#[cfg(any(feature = "parallel", test, feature = "test-failpoints"))]
pub(crate) use paths::ScanPath;
pub(crate) use paths::{KeyReadBy, KeyReadPath};
use projection::Output;
pub(crate) use projection::PreparedProjection;
use rewrite::{
    block_identity, block_width, bound_key, bounded_branch, check_block_position_width,
    check_block_positions, clause_read_items, compile_error, compile_with, count_reads_column,
    distinct_as_grouping, distinct_items, existence, first_branch, group_by_expressions,
    grouped_having, key_item, list_site, named_star_columns, null_block, null_blocks, read_inputs,
    read_whole, row_against, row_subquery, scope_signature, star_items, unaliased, width,
    with_aliases, AliasReads, BoundItems,
};
pub(crate) use rewrite::{bounds_first_branch, first_branch_of, prepared_branch, BranchBound};
pub(super) use rewrite::{names_any, qualifies_outside_aggregates};
pub(crate) use runner::{Bound, PreparedRunner, SiteRunner};
use select::{HeldCalls, RowsRead, SourcePrograms};
pub(crate) use select::{PreparedCalls, PreparedSelect};
pub(crate) use source::{read_names, widened, JoinLeaf, NO_COLUMNS};
use source::{
    source_fits, source_programs, source_values, untyped_schema, widened_rows, BlockInput,
    BlockTables, FunctionInput, MadeRows, MadeScanner, OneRow, PointRows, SourceRows,
    SourceScanner, Widened,
};
use statement::{
    alias_blocks, held_columns, open_items, outside_blocks, over_items, over_late_row,
    reference_name, result_rows, with_key_windows, Named, OpenedSource, SortInput, SourceRow,
    StatementSource,
};
use subquery::{
    deferred, Answer, BlockOrder, BlockSource, CutReader, FailedSlots, Form, FromEntry,
    GroupedKeys, Grouping, HeldRow, Hole, HoleSet, Kept, KeyReader, KeyedPlan, MemberGroup,
    MemberTest, Members, NamedSource, Narrowing, PreparedBlocks, PreparedSubquery, PreparedValue,
    SideReading, SideSource, StatementBlock, StatementForm, StatementRun,
};
pub(crate) use subquery::{explain_held_blocks, PreparedComparison};
pub(crate) use walk::parameters_as_literals;
use walk::{
    asks_per_row, bind_aliases, bind_own, bound_column, compare_as_scan, conjunction, conjuncts,
    filter_takes, function_range, in_joined, is_comparison, is_leaf, needs_folding,
    projected_columns, reads_row_column, scans_whole, slot_compared, slot_keys, slot_parameter,
    slots_read, spelled_columns, true_literal, volatile, written_slot,
};
pub(super) use walk::{narrowing_filter, rebuild};
use writes::DmlTables;
pub(crate) use writes::{
    returning_values, Candidates, ConflictSites, DmlRunner, PreparedDml, ReturningSites,
};

/// Scopes one chain may hold: a block's own table and every enclosing one
const MAX_SCOPES: usize = 32;

/// The qualifier of a column the resolver bound: NUL, which the lexer
/// takes in no name, so no table or column can spell it
const RESOLVED: &str = "\u{0}";

/// Why a statement runs on the general path instead of the prepared one
pub(crate) type OutOfFamily = &'static str;

/// The rows, their columns, whether LIMIT and OFFSET were applied, how many
/// of the columns the statement shows, and their layout for an ORDER BY
type PreparedOutput = (
    Box<dyn crate::storage::traits::QueryResult>,
    CompactArc<Vec<String>>,
    bool,
    usize,
    Option<CompactArc<OutputLayout>>,
    // Whether its rows are already distinct
    bool,
);
