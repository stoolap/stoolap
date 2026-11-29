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

//! Modern streaming JOIN executor using Volcano-style operators.
//!
//! This module provides high-performance JOIN execution with:
//! - **Hash Join**: Build smaller side, probe larger side with O(N+M) complexity
//! - **Nested Loop**: O(N*M) fallback for non-equality joins or small tables
//! - **Early Termination**: LIMIT stops execution immediately
//! - **Residual Filters**: Non-equality conditions applied during streaming
//!
//! # Architecture
//!
//! ```text
//! JoinRequest
//!     │
//!     ▼
//! ┌─────────────────────────────────┐
//! │ JoinExecutor::execute()         │
//! │  1. Analyze join condition      │
//! │  2. Select optimal algorithm    │
//! │  3. Execute with streaming      │
//! │  4. Early terminate at LIMIT    │
//! └─────────────────────────────────┘
//!     │
//!     ▼
//! JoinResult { rows, columns }
//! ```
//!
//! # Design Decisions & Tradeoffs
//!
//! ## Hybrid Execution: Streaming vs Parallel
//!
//! This executor uses a **hybrid approach** that dynamically chooses between
//! Volcano-style streaming and parallel bulk processing based on query characteristics:
//!
//! ### Streaming Volcano Path (default for small datasets or any LIMIT)
//! - **When**: Build side < 10,000 rows OR a LIMIT
//! - **Benefits**:
//!   - O(1) memory for probe side (streaming, not materialized)
//!   - Early termination: LIMIT 10 stops after 10 rows
//!   - Low latency to first row (important for interactive queries)
//!   - Composable operators (Filter → Join → Project → Limit)
//!
//! ### Parallel Hash Join Path (for large analytical queries)
//! - **When**: Build side ≥ 10,000 rows AND no LIMIT
//! - **Benefits**:
//!   - Parallel hash build into partitioned maps, one thread per partition
//!   - Parallel probe with Rayon work-stealing
//!   - 2-4x speedup on multi-core systems for large joins
//!   - Atomic tracking for OUTER join unmatched rows
//!
//! ### Why Not Always Parallel?
//! Parallel execution has overhead (task scheduling, synchronization). For:
//! - Small datasets: overhead exceeds benefit
//! - A LIMIT: streaming stops early; parallel would build every match first
//!
//! ## Bloom Filter Optimization (Not Yet Implemented)
//!
//! Bloom filters can accelerate hash joins by filtering probe rows that
//! definitely won't match before touching the hash table. This is particularly
//! effective for:
//! - High selectivity joins (few matches relative to probe size)
//! - Multi-way joins (filter cascades through the plan)
//!
//! The optimizer has bloom filter propagation logic, but runtime bloom filter
//! checks are not yet integrated into the streaming operators.

use crate::common::deadline::DeadlineSite;
use crate::common::CompactArc;
use crate::core::predicate::{kind, KeySide};
use crate::core::{Result, Row, RowVec, Schema, Value};
use crate::executor::aggregation::{compile_over_pair, compile_over_slots};
use crate::executor::context::ExecutionContext;
use crate::executor::expression::{
    ExecuteContext, ExprVM, JoinFilter, Program, RowFilter, SharedProgram, SubqueryExecutor,
};
use crate::executor::hash_table::{ComputedKeys, JoinHashTable, SideKeys};
use crate::executor::operator::{MaterializedOperator, Operator, RowRef};
use crate::executor::operators::hash_join::{HashJoinOperator, JoinSide, JoinType};
use crate::executor::operators::index_nested_loop::{
    BatchIndexNestedLoopJoinOperator, IndexNestedLoopJoinOperator,
};
use crate::executor::operators::nested_loop_join::NestedLoopJoinOperator;
use crate::executor::parallel::{
    parallel_hash_join_computed, parallel_hash_join_with_room, HashJoinSlices, ParallelConfig,
    DEFAULT_PARALLEL_JOIN_THRESHOLD,
};
use crate::executor::prepared_join::{BuiltPrograms, Held, JoinProgramKey, PreparedJoin};
use crate::executor::prepared_select::{JoinBlocks, PreparedRunner, SiteRunner};
use crate::executor::utils::{bare_name, column_kinds, join_keys, KeyPair};
use crate::functions::registry::global_registry;
use crate::parser::ast::Expression;
use crate::planner::join::{pair_method, PairMethod};

/// Every operator that produces a join's rows. Each notes, under
/// test-failpoints, that it ran, for the join path equivalence test, and
/// for an EXPLAIN ANALYZE run
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum JoinPath {
    /// Index nested loop, outer rows fetched in chunks
    IndexNestedLoop,
    /// Index nested loop over a primary key, one batch fetch
    BatchIndexNestedLoop,
    /// Index nested loop feeding a GROUP BY with LIMIT
    GroupedIndexJoin,
    /// Hash join that stops at a small LIMIT, probe side streamed
    LimitHash,
    /// Hash join built across threads
    ParallelHash,
    Hash,
    NestedLoop,
}

impl JoinPath {
    #[inline]
    pub(crate) fn taken(self) {
        #[cfg(feature = "test-failpoints")]
        crate::test_failpoints::join_path_taken(self as usize);
        super::path_trace::note("join", self.name());
    }

    pub(crate) const fn name(self) -> &'static str {
        match self {
            JoinPath::IndexNestedLoop => "index_nested_loop",
            JoinPath::BatchIndexNestedLoop => "batch_index_nested_loop",
            JoinPath::GroupedIndexJoin => "grouped_index_join",
            JoinPath::LimitHash => "limit_hash",
            JoinPath::ParallelHash => "parallel_hash",
            JoinPath::Hash => "hash",
            JoinPath::NestedLoop => "nested_loop",
        }
    }
}

#[cfg(any(test, feature = "test-failpoints"))]
impl JoinPath {
    pub(crate) const ALL: [JoinPath; 7] = [
        JoinPath::IndexNestedLoop,
        JoinPath::BatchIndexNestedLoop,
        JoinPath::GroupedIndexJoin,
        JoinPath::LimitHash,
        JoinPath::ParallelHash,
        JoinPath::Hash,
        JoinPath::NestedLoop,
    ];
}

/// Result of a streaming join execution.
#[derive(Debug)]
pub struct JoinResult {
    /// The joined rows with synthetic row IDs.
    pub rows: RowVec,
    /// Column names for the combined result.
    pub columns: Vec<String>,
}

/// Analysis of a join operation for algorithm selection.
#[derive(Debug, Clone)]
pub struct JoinAnalysis {
    /// Left side key column indices for equality join.
    pub left_key_indices: Vec<usize>,
    /// Right side key column indices for equality join.
    pub right_key_indices: Vec<usize>,
    /// Each side's key expressions with their conjuncts, read by the key
    /// indices past the side's columns
    pub(crate) key_expressions: KeyExpressions,
    /// Non-equality conditions to apply after hash matching.
    pub residual_conditions: Vec<Expression>,
    /// The parsed join type.
    pub join_type: JoinType,
    /// Join type as string (for compatibility).
    pub join_type_str: String,
}

/// The left and the right side's key expressions, each with its conjunct
pub(crate) type KeyExpressions = (Vec<(usize, Expression)>, Vec<(usize, Expression)>);

impl JoinAnalysis {
    /// The conjuncts the key expressions came from, in key order
    fn key_conjuncts(&self) -> Vec<usize> {
        let (left, right) = &self.key_expressions;
        let mut conjuncts: Vec<usize> = left.iter().chain(right).map(|(at, _)| *at).collect();
        conjuncts.sort_unstable();
        conjuncts.dedup();
        conjuncts
    }
}

/// Request to execute a join operation.
///
/// Uses `CompactArc<Vec<Row>>` to enable zero-copy sharing with CTE results.
/// When dropping, only decrements refcount (O(1)) instead of deallocating rows.
/// The caller should pass Arc-wrapped data for CTE sources.
pub struct JoinRequest<'a> {
    /// Left side rows (Arc for zero-copy sharing with CTE results).
    pub left_rows: CompactArc<Vec<Row>>,
    /// Right side rows (Arc for zero-copy sharing with CTE results).
    pub right_rows: CompactArc<Vec<Row>>,
    /// Left side column names.
    pub left_columns: &'a [String],
    /// Right side column names.
    pub right_columns: &'a [String],
    /// Join condition (if any).
    pub condition: Option<&'a Expression>,
    /// Join type string (INNER, LEFT, RIGHT, FULL, CROSS).
    pub join_type: &'a str,
    /// LIMIT for early termination.
    pub limit: Option<u64>,
    /// Execution context for expression evaluation.
    pub ctx: &'a ExecutionContext,
    /// The schema of a side that reads a base table directly, which says
    /// what its key columns hold without reading the rows
    pub left_schema: Option<CompactArc<Schema>>,
    pub right_schema: Option<CompactArc<Schema>>,
    /// The programs the statement's plan holds for its join
    pub prepared: Option<&'a PreparedJoin>,
    /// The statement's blocks and their run, when its ON holds a subquery
    pub(crate) blocks: Option<StatementRun<'a>>,
}

/// Request to execute a streaming hash join.
///
/// Unlike `JoinRequest`, this takes a streaming operator for the probe side,
/// enabling true streaming without full materialization. This is optimal for
/// LIMIT queries where early termination can stop the probe scan early.
///
/// # Memory Model
///
/// - **Build side**: Fully materialized (required for hash table construction)
/// - **Probe side**: Streams row-by-row from the operator (O(1) memory)
///
/// # When to Use
///
/// Use `StreamingJoinRequest` when:
/// - Query has LIMIT (early termination benefit)
/// - Probe side is large (avoid full materialization)
/// - Join algorithm is Hash Join
pub struct StreamingJoinRequest<'a> {
    /// Build side rows (Arc for zero-copy sharing with CTE results).
    pub build_rows: CompactArc<Vec<Row>>,
    /// Build side column names.
    pub build_columns: &'a [String],
    /// Probe side as streaming operator (NOT materialized).
    pub probe_source: Box<dyn Operator>,
    /// Probe side column names.
    pub probe_columns: Vec<String>,
    /// Join condition (if any).
    pub condition: Option<&'a Expression>,
    /// Join type string (INNER, LEFT, RIGHT, FULL, CROSS).
    pub join_type: &'a str,
    /// Whether build side is left (false = build is right).
    pub build_is_left: bool,
    /// LIMIT for early termination.
    pub limit: Option<u64>,
    /// Execution context for expression evaluation.
    pub ctx: &'a ExecutionContext,
    /// Pre-built hash table (if available). When provided, skips the hash table
    /// build phase in HashJoinOperator, avoiding double iteration of build_rows.
    pub pre_built_hash_table: Option<JoinHashTable>,
    /// The one key's build side, when a probe key that meets it across types
    /// may come and is answered as it streams
    pub cross_key: Option<KeySide>,
    /// The programs the statement's plan holds for its join
    pub prepared: Option<&'a PreparedJoin>,
    /// The statement's blocks and their run, when its ON holds a subquery
    pub(crate) blocks: Option<StatementRun<'a>>,
    /// The join's analysis, with the build side key expression values the
    /// pre-built hash table holds; None to analyze it with column keys
    pub(crate) analysis: Option<Box<LimitPlan>>,
}

/// A LIMIT hash join's analysis, with the build side's key expression values
pub(crate) type LimitPlan = (Held<JoinAnalysis>, Option<ComputedKeys>);

/// A LIMIT hash join's build side: its rows, columns and table schema
pub(crate) type BuildSide<'a> = (
    &'a CompactArc<Vec<Row>>,
    &'a [String],
    Option<&'a CompactArc<Schema>>,
);

/// A join statement's blocks, rewritten with its ON, and this execution's
/// one run of them
#[derive(Clone, Copy)]
pub(crate) struct StatementRun<'a> {
    pub(crate) blocks: &'a JoinBlocks,
    pub(crate) run: &'a PreparedRunner<'a>,
    /// The run as a site over the joined row, then over the pair
    sites: Option<&'a [SiteRunner<'a>; 2]>,
}

impl<'a> StatementRun<'a> {
    /// `blocks` and their `run`, its `sites` made by [`Self::sites`]
    pub(crate) fn new(
        blocks: &'a JoinBlocks,
        run: &'a PreparedRunner<'a>,
        sites: Option<&'a [SiteRunner<'a>; 2]>,
    ) -> Self {
        Self { blocks, run, sites }
    }

    /// The sites over the joined row and over the pair a run of `blocks`
    /// asks through; none when the statement asks nothing of a site
    pub(crate) fn sites(
        blocks: &'a JoinBlocks,
        run: &'a PreparedRunner<'a>,
    ) -> Option<[SiteRunner<'a>; 2]> {
        blocks
            .asks_sites()
            .then(|| [false, true].map(|pair| SiteRunner::new(run, blocks.holes(pair))))
    }

    /// The run as a site over the joined row, or over the pair when `pair`
    pub(crate) fn site(self, pair: bool) -> Option<&'a dyn SubqueryExecutor> {
        self.sites
            .map(|sites| &sites[usize::from(pair)] as &dyn SubqueryExecutor)
    }
}

/// The residual conditions of `analysis` as filters over `all_columns`,
/// held with the statement's plan when it has one; with the statement's
/// `blocks`, conditions of the ON they rewrote
fn residual_filters(
    analysis: &JoinAnalysis,
    all_columns: &[String],
    ctx: &ExecutionContext,
    prepared: Option<&PreparedJoin>,
    blocks: Option<StatementRun<'_>>,
) -> Result<Vec<RowFilter>> {
    let compile_one = |cond: &Expression| match blocks {
        Some(blocks) => blocks.blocks.compile(cond, false, global_registry()),
        None => compile_over_slots(cond, all_columns, global_registry(), None, false, None),
    };
    let compile = || {
        analysis
            .residual_conditions
            .iter()
            .map(compile_one)
            .collect::<Result<BuiltPrograms>>()
    };
    let read = |programs: &[SharedProgram]| {
        programs
            .iter()
            .map(|program| RowFilter::from_program(CompactArc::clone(program)).with_context(ctx))
            .collect()
    };
    let conjuncts = analysis.key_conjuncts();
    Ok(match prepared {
        Some(prepared) => prepared.programs(
            |held| {
                matches!(held, JoinProgramKey::HashResidual { left_keys, right_keys, key_conjuncts, columns }
                    if *left_keys == analysis.left_key_indices
                        && *right_keys == analysis.right_key_indices
                        && *key_conjuncts == conjuncts
                        && columns == all_columns)
            },
            || JoinProgramKey::HashResidual {
                left_keys: analysis.left_key_indices.clone(),
                right_keys: analysis.right_key_indices.clone(),
                key_conjuncts: conjuncts.clone(),
                columns: all_columns.to_vec(),
            },
            compile,
            read,
        )?,
        None => analysis
            .residual_conditions
            .iter()
            .map(|cond| {
                compile_one(cond).map(|program| RowFilter::from_program(program).with_context(ctx))
            })
            .collect::<Result<_>>()?,
    })
}

/// Modern streaming join executor.
///
/// Uses Volcano-style operators for efficient join execution with:
/// - Streaming probe side (no full materialization)
/// - Early termination for LIMIT
/// - Residual filter application during iteration
pub struct JoinExecutor {
    /// The values its caller appends to each joined row, which each row is
    /// made with room for
    room: usize,
}

impl JoinExecutor {
    /// Create a new join executor.
    pub fn new() -> Self {
        Self::with_room(0)
    }

    /// A join executor making each joined row with room for `room` values more
    pub(crate) fn with_room(room: usize) -> Self {
        Self { room }
    }

    /// Execute a join operation.
    ///
    /// This is the main entry point that:
    /// 1. Analyzes the join condition
    /// 2. Chooses the algorithm from the row counts and the keys
    /// 3. Executes with streaming
    /// 4. Applies early termination
    pub fn execute(&self, request: JoinRequest<'_>) -> Result<JoinResult> {
        // Build combined column list
        let mut all_columns = request.left_columns.to_vec();
        all_columns.extend(request.right_columns.iter().cloned());

        let (method, analysis, keys) = self.plan(&request)?;
        let rows = self.run(method, request, (&analysis, keys))?;

        Ok(JoinResult {
            rows,
            columns: all_columns,
        })
    }

    /// The rows of `request`'s join, made as they are read: a hash join's,
    /// probed in slices when it builds across threads, or a nested loop's,
    /// with no LIMIT, asking the statement's subqueries through its sites;
    /// else made at once
    pub(crate) fn execute_each<'a>(&self, request: JoinRequest<'a>) -> Result<JoinRows<'a>> {
        if request.limit.is_some() {
            return self
                .execute(request)
                .map(|result| JoinRows::Held(result.rows));
        }
        let (method, analysis, keys) = self.plan(&request)?;
        let sides = (
            request.left_rows,
            request.right_rows,
            request.left_columns,
            request.right_columns,
        );
        let (source, residual_filters) = match method {
            PairMethod::Hash { build_left } => {
                let build_rows = match build_left {
                    true => sides.0.len(),
                    false => sides.1.len(),
                };
                let mut all_columns = request.left_columns.to_vec();
                all_columns.extend(request.right_columns.iter().cloned());
                let (ctx, prepared, blocks) = (request.ctx, request.prepared, request.blocks);
                let site = blocks.and_then(|blocks| blocks.site(false));
                if Self::uses_parallel(&analysis, build_rows, None) {
                    JoinPath::ParallelHash.taken();
                    let counts = (sides.2.len(), sides.3.len());
                    let (rows, (probe_keys, build_keys), counts, swapped) =
                        Self::probe_and_build((sides.0, sides.1), &analysis, counts, build_left);
                    let computed = match swapped {
                        true => (keys.1, keys.0),
                        false => keys,
                    };
                    let slices = HashJoinSlices::new(
                        rows,
                        ((probe_keys.to_vec(), build_keys.to_vec()), computed),
                        analysis.join_type,
                        (counts.0, counts.1, self.room),
                        swapped,
                        (ParallelConfig::default(), ctx.deadline_of_call()),
                    )?;
                    let filters = residual_filters(&analysis, &all_columns, ctx, prepared, blocks)?;
                    let source = StreamSource::Slices(Box::new(slices), Vec::new().into_iter());
                    return JoinStream::new(source, (filters, site), self.room)
                        .map(JoinRows::Streamed);
                }
                JoinPath::Hash.taken();
                let (op, filters) = self.hash_join_operator(
                    sides,
                    (&analysis, keys),
                    &all_columns,
                    build_left,
                    ctx,
                    prepared,
                    blocks,
                    site,
                )?;
                (StreamSource::Operator(Box::new(op)), (filters, site))
            }
            PairMethod::NestedLoop => {
                JoinPath::NestedLoop.taken();
                let blocks = request.blocks;
                let op = self.nested_loop_operator(
                    sides,
                    request.condition,
                    &analysis.join_type_str,
                    request.ctx,
                    request.prepared,
                    blocks,
                    blocks.and_then(|blocks| blocks.site(true)),
                )?;
                (StreamSource::Operator(Box::new(op)), (Vec::new(), None))
            }
        };
        JoinStream::new(source, residual_filters, self.room).map(JoinRows::Streamed)
    }

    /// The method `request`'s join runs by, the keys it runs with, and the
    /// values each side computed for its key expressions. A key expression
    /// that fails on a row, or that does not compile, leaves its equality in
    /// the residual, as does a key pair that can meet as a TEXT the
    /// comparison reads as the other side's type; the algorithm is then
    /// chosen again
    fn plan(
        &self,
        request: &JoinRequest<'_>,
    ) -> Result<(PairMethod, Held<JoinAnalysis>, SideKeys)> {
        let analysis_of = |kept_out: &[KeyPair], expressions: bool| {
            self.analysis_of(
                request.prepared,
                request.left_columns,
                request.right_columns,
                request.condition,
                request.join_type,
                (kept_out, expressions),
                request.blocks,
            )
        };
        let method_of = |analysis: &JoinAnalysis| {
            pair_method(
                request.left_rows.len(),
                request.right_rows.len(),
                !analysis.left_key_indices.is_empty(),
                &analysis.join_type_str,
            )
        };
        let mut analysis = analysis_of(&[], true);
        let mut kept_out = Self::crossing_columns(request, &analysis);
        if !kept_out.is_empty() {
            analysis = analysis_of(&kept_out, true);
        }
        let (left, right) = &analysis.key_expressions;
        if (left.is_empty() && right.is_empty())
            || !matches!(method_of(&analysis), PairMethod::Hash { .. })
        {
            let method = method_of(&analysis);
            return Ok((method, analysis, (None, None)));
        }
        let (keys, refused) = self.key_pass(request, &analysis)?;
        if refused.is_empty() {
            return Ok((method_of(&analysis), analysis, keys));
        }
        kept_out.extend(refused.into_iter().map(KeyPair::Expressions));
        analysis = analysis_of(&kept_out, true);
        let (keys, refused) = self.key_pass(request, &analysis)?;
        if !refused.is_empty() {
            analysis = analysis_of(&kept_out, false);
            return Ok((method_of(&analysis), analysis, (None, None)));
        }
        Ok((method_of(&analysis), analysis, keys))
    }

    /// The analysis of a small LIMIT's hash join whose probe side streams,
    /// and the build side's key expression values: without a column key, a
    /// pair of a build side expression and a probe column of a known type is
    /// a key; any other expression pair stays in the residual
    #[inline(never)]
    pub(crate) fn limit_keys(
        &self,
        (build_rows, build_columns, build_schema): BuildSide<'_>,
        (probe_columns, probe_schema): (&[String], Option<&CompactArc<Schema>>),
        build_left: bool,
        (condition, join_type): (&Expression, &str),
        ctx: &ExecutionContext,
        (prepared, blocks): (Option<&PreparedJoin>, Option<StatementRun<'_>>),
    ) -> Result<LimitPlan> {
        let build = (CompactArc::clone(build_rows), build_columns, build_schema);
        let probe = (CompactArc::new(Vec::new()), probe_columns, probe_schema);
        let (left, right) = match build_left {
            true => (build, probe),
            false => (probe, build),
        };
        let request = &JoinRequest {
            left_rows: left.0,
            right_rows: right.0,
            left_columns: left.1,
            right_columns: right.1,
            condition: Some(condition),
            join_type,
            limit: None,
            ctx,
            left_schema: left.2.cloned(),
            right_schema: right.2.cloned(),
            prepared,
            blocks,
        };
        let analysis_of = |kept_out: &[KeyPair], expressions: bool| {
            self.analysis_of(
                request.prepared,
                request.left_columns,
                request.right_columns,
                request.condition,
                request.join_type,
                (kept_out, expressions),
                request.blocks,
            )
        };
        let mut analysis = analysis_of(&[], true);
        if analysis.key_conjuncts().is_empty() {
            return Ok((analysis, None));
        }
        let (left_width, right_width) = (request.left_columns.len(), request.right_columns.len());
        let mut pairs = analysis
            .left_key_indices
            .iter()
            .zip(&analysis.right_key_indices);
        if pairs.any(|(&l, &r)| l < left_width && r < right_width) {
            return Ok((analysis_of(&[], false), None));
        }
        let mut kept_out = Self::streamed_expressions(request, &analysis, build_left);
        for _ in 0..2 {
            if !kept_out.is_empty() {
                analysis = analysis_of(&kept_out, true);
            }
            if analysis.key_conjuncts().is_empty() {
                break;
            }
            let ((left, right), refused) = self.key_pass(request, &analysis)?;
            if refused.is_empty() {
                let keys = match build_left {
                    true => left,
                    false => right,
                };
                return Ok((analysis, keys));
            }
            kept_out.extend(refused.into_iter().map(KeyPair::Expressions));
        }
        Ok((analysis_of(&[], false), None))
    }

    /// The expression pairs a streamed probe side cannot key on: its side an
    /// expression, or a column of no type its schema names
    fn streamed_expressions(
        request: &JoinRequest<'_>,
        analysis: &JoinAnalysis,
        build_left: bool,
    ) -> Vec<KeyPair> {
        let (left_width, right_width) = (request.left_columns.len(), request.right_columns.len());
        let (left_exprs, right_exprs) = &analysis.key_expressions;
        let (probe_columns, probe_schema) = match build_left {
            true => (request.right_columns, request.right_schema.as_deref()),
            false => (request.left_columns, request.left_schema.as_deref()),
        };
        analysis
            .left_key_indices
            .iter()
            .zip(&analysis.right_key_indices)
            .filter_map(|(&l, &r)| {
                let at = match (l.checked_sub(left_width), r.checked_sub(right_width)) {
                    (Some(slot), _) => left_exprs[slot].0,
                    (None, Some(slot)) => right_exprs[slot].0,
                    (None, None) => return None,
                };
                let probe = probe_columns.get(if build_left { r } else { l });
                let typed = probe
                    .zip(probe_schema)
                    .and_then(|(column, schema)| schema.get_column_type(bare_name(column)))
                    .is_some();
                (!typed).then_some(KeyPair::Expressions(at))
            })
            .collect()
    }

    /// The column key pairs that can meet as a TEXT the comparison reads as
    /// the other side's type
    fn crossing_columns(request: &JoinRequest<'_>, analysis: &JoinAnalysis) -> Vec<KeyPair> {
        let (left_width, right_width) = (request.left_columns.len(), request.right_columns.len());
        analysis
            .left_key_indices
            .iter()
            .zip(&analysis.right_key_indices)
            .filter(|(l, r)| {
                if **l >= left_width || **r >= right_width {
                    return false;
                }
                let left = column_kinds(
                    &request.left_rows,
                    request.left_columns,
                    request.left_schema.as_deref(),
                    **l,
                );
                if left & (kind::TEXT | kind::READ_FROM_TEXT) == 0 {
                    return false;
                }
                let right = column_kinds(
                    &request.right_rows,
                    request.right_columns,
                    request.right_schema.as_deref(),
                    **r,
                );
                kind::crosses(left, right)
            })
            .map(|(l, r)| KeyPair::Columns(*l, *r))
            .collect()
    }

    /// The values each side computes for `analysis`'s key expressions, one
    /// pass over each side's rows, and the conjuncts whose expressions do not
    /// compile or fail on a row, or whose pair can meet across types
    fn key_pass(
        &self,
        request: &JoinRequest<'_>,
        analysis: &JoinAnalysis,
    ) -> Result<(SideKeys, Vec<usize>)> {
        let (left_exprs, right_exprs) = &analysis.key_expressions;
        let programs = match self.key_programs(request, analysis) {
            Ok(programs) => programs,
            Err(_) => {
                return Ok(((None, None), analysis.key_conjuncts()));
            }
        };
        let ctx = request.ctx;
        let programs: Vec<SharedProgram> = programs
            .into_iter()
            .map(|program| Program::bound(program, ctx.params()))
            .collect();
        let (left_programs, right_programs) = programs.split_at(left_exprs.len());
        let site = request.blocks.and_then(|blocks| blocks.site(true));
        let deadline = ctx.deadline_of_call();
        let mut vm = ExprVM::new();
        let mut refused = Vec::new();
        let mut side = |rows: &[Row],
                        width: usize,
                        exprs: &[(usize, Expression)],
                        programs: &[SharedProgram],
                        right: bool|
         -> Result<(Option<ComputedKeys>, Vec<u8>)> {
            if exprs.is_empty() {
                return Ok((None, Vec::new()));
            }
            let per_row = exprs.len();
            let mut values = Vec::with_capacity(rows.len() * per_row);
            let mut kinds = vec![0u8; per_row];
            let mut failed = vec![false; per_row];
            let empty = Row::new();
            for row in rows {
                deadline.charge(DeadlineSite::HashJoin, 1)?;
                let (row1, row2) = match right {
                    false => (row, &empty),
                    true => (&empty, row),
                };
                let run = ExecuteContext::for_join(row1, row2).with_run(
                    ctx.params(),
                    ctx.transaction_id(),
                    site,
                );
                for (slot, program) in programs.iter().enumerate() {
                    let value = match failed[slot] {
                        true => Value::null_unknown(),
                        false => vm.execute(program, &run).unwrap_or_else(|_| {
                            failed[slot] = true;
                            Value::null_unknown()
                        }),
                    };
                    kinds[slot] |= kind::of(&value);
                    values.push(value);
                }
            }
            refused.extend(
                exprs
                    .iter()
                    .zip(&failed)
                    .filter(|(_, failed)| **failed)
                    .map(|((at, _), _)| *at),
            );
            let keys = ComputedKeys {
                width,
                per_row,
                values,
            };
            Ok((Some(keys), kinds))
        };
        let (left, left_kinds) = side(
            &request.left_rows,
            request.left_columns.len(),
            left_exprs,
            left_programs,
            false,
        )?;
        let (right, right_kinds) = side(
            &request.right_rows,
            request.right_columns.len(),
            right_exprs,
            right_programs,
            true,
        )?;
        refused.extend(self.crossing_expressions(request, analysis, (&left_kinds, &right_kinds)));
        refused.sort_unstable();
        refused.dedup();
        Ok(((left, right), refused))
    }

    /// The conjuncts of the key expression pairs that can meet a TEXT the
    /// comparison reads as the other side's type, by the kinds each side's
    /// computed keys hold
    fn crossing_expressions(
        &self,
        request: &JoinRequest<'_>,
        analysis: &JoinAnalysis,
        (left_kinds, right_kinds): (&[u8], &[u8]),
    ) -> Vec<usize> {
        let (left_width, right_width) = (request.left_columns.len(), request.right_columns.len());
        let (left_exprs, right_exprs) = &analysis.key_expressions;
        let kinds_of = |idx: usize, right: bool| match right {
            false => match idx.checked_sub(left_width) {
                Some(slot) => left_kinds[slot],
                None => column_kinds(
                    &request.left_rows,
                    request.left_columns,
                    request.left_schema.as_deref(),
                    idx,
                ),
            },
            true => match idx.checked_sub(right_width) {
                Some(slot) => right_kinds[slot],
                None => column_kinds(
                    &request.right_rows,
                    request.right_columns,
                    request.right_schema.as_deref(),
                    idx,
                ),
            },
        };
        analysis
            .left_key_indices
            .iter()
            .zip(&analysis.right_key_indices)
            .filter_map(|(&l, &r)| {
                let at = match (l.checked_sub(left_width), r.checked_sub(right_width)) {
                    (Some(slot), _) => left_exprs[slot].0,
                    (None, Some(slot)) => right_exprs[slot].0,
                    (None, None) => return None,
                };
                let left = kinds_of(l, false);
                let crosses = left & (kind::TEXT | kind::READ_FROM_TEXT) != 0
                    && kind::crosses(left, kinds_of(r, true));
                crosses.then_some(at)
            })
            .collect()
    }

    /// The programs of `analysis`'s key expressions over a (left, right)
    /// pair, the left side's then the right's, held with the statement's
    /// plan when it has one
    fn key_programs(
        &self,
        request: &JoinRequest<'_>,
        analysis: &JoinAnalysis,
    ) -> Result<Vec<SharedProgram>> {
        let (left_exprs, right_exprs) = &analysis.key_expressions;
        let compile = || {
            left_exprs
                .iter()
                .chain(right_exprs)
                .map(|(_, expr)| match request.blocks {
                    Some(blocks) => blocks.blocks.compile(expr, true, global_registry()),
                    None => compile_over_pair(expr, request.left_columns, request.right_columns),
                })
                .collect::<Result<BuiltPrograms>>()
        };
        let read = |programs: &[SharedProgram]| programs.to_vec();
        match request.prepared {
            None => compile().map(|programs| programs.into_vec()),
            Some(prepared) => {
                let conjuncts = |exprs: &[(usize, Expression)]| -> Vec<usize> {
                    exprs.iter().map(|(at, _)| *at).collect()
                };
                let (left, right) = (conjuncts(left_exprs), conjuncts(right_exprs));
                prepared.programs(
                    |held| {
                        matches!(held, JoinProgramKey::KeyExpressions { left: l, right: r, left_cols, right_cols }
                            if *l == left
                                && *r == right
                                && left_cols == request.left_columns
                                && right_cols == request.right_columns)
                    },
                    || JoinProgramKey::KeyExpressions {
                        left: left.clone(),
                        right: right.clone(),
                        left_cols: request.left_columns.to_vec(),
                        right_cols: request.right_columns.to_vec(),
                    },
                    compile,
                    read,
                )
            }
        }
    }

    /// Run the join by `method` (takes ownership of rows)
    fn run(
        &self,
        method: PairMethod,
        request: JoinRequest<'_>,
        (analysis, keys): (&JoinAnalysis, SideKeys),
    ) -> Result<RowVec> {
        match method {
            PairMethod::Hash { build_left } => self.execute_hash_join(
                request.left_rows,
                request.right_rows,
                (analysis, keys),
                request.left_columns,
                request.right_columns,
                build_left,
                request.limit,
                request.ctx,
                request.prepared,
                request.blocks,
            ),
            PairMethod::NestedLoop => self.execute_nested_loop(
                request.left_rows,
                request.right_rows,
                request.condition,
                request.left_columns,
                request.right_columns,
                &analysis.join_type_str,
                request.limit,
                request.ctx,
                request.prepared,
                request.blocks,
            ),
        }
    }

    /// Execute a streaming hash join where probe side streams from an operator.
    ///
    /// This is the optimized path for LIMIT queries:
    /// - Build side is materialized (required for hash table)
    /// - Probe side streams row-by-row (O(1) memory)
    /// - Early termination stops probe scan immediately when LIMIT is reached
    ///
    /// # Performance
    ///
    /// For `SELECT ... JOIN ... LIMIT 10`:
    /// - **Old path**: Materialize 10M + 10M rows, then return 10
    /// - **This path**: Materialize 10M rows, stream until 10 matches
    ///
    /// Memory usage is halved, and early termination actually stops work.
    pub fn execute_streaming(&self, request: StreamingJoinRequest<'_>) -> Result<JoinResult> {
        JoinPath::LimitHash.taken();
        // Build combined column list based on build side position
        let (left_columns, right_columns) = if request.build_is_left {
            (
                request.build_columns.to_vec(),
                request.probe_columns.clone(),
            )
        } else {
            (
                request.probe_columns.clone(),
                request.build_columns.to_vec(),
            )
        };

        let mut all_columns = left_columns.clone();
        all_columns.extend(right_columns.iter().cloned());

        // The analysis the caller planned, else one with plain column keys
        let (analysis, computed) = match request.analysis {
            Some(planned) => *planned,
            None => (
                self.analysis_of(
                    request.prepared,
                    &left_columns,
                    &right_columns,
                    request.condition,
                    request.join_type,
                    (&[], false),
                    request.blocks,
                ),
                None,
            ),
        };

        // Probe side is already a streaming operator
        let probe_op = request.probe_source;

        let build_side = if request.build_is_left {
            JoinSide::Left
        } else {
            JoinSide::Right
        };

        // Create hash join operator - use pre-built hash table if available
        let mut join_op = if let Some(hash_table) = request.pre_built_hash_table {
            // Fast path: hash table already built (avoids double iteration of build_rows)
            let (probe_keys, build_keys) = if request.build_is_left {
                (&analysis.right_key_indices, &analysis.left_key_indices)
            } else {
                (&analysis.left_key_indices, &analysis.right_key_indices)
            };
            HashJoinOperator::with_prebuilt(
                probe_op,
                request.build_rows,
                hash_table,
                analysis.join_type,
                probe_keys.clone(),
                build_keys.clone(),
                request.build_is_left,
            )
        } else {
            // Standard path: build hash table during open()
            // Unwrap CompactArc if sole owner, otherwise clone (MaterializedOperator needs Vec<Row>)
            let build_rows_vec =
                CompactArc::try_unwrap(request.build_rows).unwrap_or_else(|arc| (*arc).clone());
            let build_op = Box::new(MaterializedOperator::new(
                build_rows_vec,
                request.build_columns.len(),
            ));

            let (left_op, right_op): (Box<dyn Operator>, Box<dyn Operator>) =
                if request.build_is_left {
                    (build_op, probe_op)
                } else {
                    (probe_op, build_op)
                };

            HashJoinOperator::new(
                left_op,
                right_op,
                analysis.join_type,
                analysis.left_key_indices.clone(),
                analysis.right_key_indices.clone(),
                build_side,
            )
        };
        join_op = join_op.with_deadline(request.ctx.deadline_of_call());
        if let Some(build) = request.cross_key {
            join_op = join_op.with_cross_key(build);
        }
        if let Some(keys) = computed {
            join_op = join_op.with_computed_keys(match request.build_is_left {
                true => (Some(keys), None),
                false => (None, Some(keys)),
            });
        }

        // Compile the non-equality part of the ON clause
        let is_inner = !analysis.join_type_str.contains("LEFT")
            && !analysis.join_type_str.contains("RIGHT")
            && !analysis.join_type_str.contains("FULL");

        let residual_filters = residual_filters(
            &analysis,
            &all_columns,
            request.ctx,
            request.prepared,
            request.blocks,
        )?;
        let site = request.blocks.and_then(|blocks| blocks.site(false));

        // OUTER joins have to reject a pair inside the operator so the row it
        // came from still counts as unmatched; INNER joins can filter the
        // output rows, which avoids materializing a candidate per pair.
        let inline_filters: &[RowFilter] = if is_inner {
            &residual_filters
        } else {
            join_op = join_op.with_residual(residual_filters).with_blocks(site);
            &[]
        };

        // Execute with Volcano model - this is where true streaming happens!
        let rows =
            self.execute_operator_with_filter(&mut join_op, request.limit, inline_filters, site)?;

        Ok(JoinResult {
            rows,
            columns: all_columns,
        })
    }

    /// The analysis that leaves the key pairs of `kept_out` in the residual,
    /// held with the statement's plan when it has one
    #[allow(clippy::too_many_arguments)]
    fn analysis_of(
        &self,
        prepared: Option<&PreparedJoin>,
        left_columns: &[String],
        right_columns: &[String],
        condition: Option<&Expression>,
        join_type_str: &str,
        (kept_out, expressions): (&[KeyPair], bool),
        blocks: Option<StatementRun<'_>>,
    ) -> Held<JoinAnalysis> {
        let keep = |pair: KeyPair| match pair {
            KeyPair::Expressions(_) if !expressions => false,
            pair => !kept_out.contains(&pair),
        };
        // With the statement's blocks, the ON they rewrote over the scope's
        // names, which lay the columns out as the sides do
        let analyze = || match blocks {
            Some(blocks) => self.analyze(
                &blocks.blocks.left,
                &blocks.blocks.right,
                blocks.blocks.on.as_ref(),
                join_type_str,
                &keep,
            ),
            None => self.analyze(left_columns, right_columns, condition, join_type_str, &keep),
        };
        match prepared {
            Some(prepared) => Held::Shared(prepared.analysis(
                (left_columns, right_columns),
                (kept_out, expressions),
                analyze,
            )),
            None => Held::Own(analyze()),
        }
    }

    /// Analyze join for algorithm selection and key extraction.
    fn analyze(
        &self,
        left_columns: &[String],
        right_columns: &[String],
        condition: Option<&Expression>,
        join_type_str: &str,
        keep: &dyn Fn(KeyPair) -> bool,
    ) -> JoinAnalysis {
        let join_type = JoinType::parse(join_type_str);

        // Extract equality keys and residual conditions
        let keys = condition
            .map(|cond| join_keys(cond, left_columns, right_columns, keep))
            .unwrap_or_default();

        JoinAnalysis {
            left_key_indices: keys.left,
            right_key_indices: keys.right,
            key_expressions: (keys.left_expressions, keys.right_expressions),
            residual_conditions: keys.residual,
            join_type,
            join_type_str: join_type_str.to_uppercase(),
        }
    }

    /// Whether a hash join of `build_rows` builds its matches across threads:
    /// with a large build side and no LIMIT, which the streaming operator
    /// stops at, and no OUTER residual, which only the operator asks per pair
    fn uses_parallel(analysis: &JoinAnalysis, build_rows: usize, limit: Option<u64>) -> bool {
        let is_outer = analysis.join_type_str.contains("LEFT")
            || analysis.join_type_str.contains("RIGHT")
            || analysis.join_type_str.contains("FULL");
        build_rows >= DEFAULT_PARALLEL_JOIN_THRESHOLD
            && limit.is_none()
            && !(is_outer && !analysis.residual_conditions.is_empty())
    }

    /// Execute hash join using streaming HashJoinOperator or parallel execution.
    ///
    /// Chooses between:
    /// - **Parallel hash join**: When build side exceeds threshold (10,000 rows) and
    ///   LIMIT is absent or large (> 1,000). Better for bulk analytics.
    /// - **Streaming Volcano**: When LIMIT is small (early termination benefit) or
    ///   data is below parallel threshold. Better for interactive queries.
    #[allow(clippy::too_many_arguments)]
    fn execute_hash_join(
        &self,
        left_rows: CompactArc<Vec<Row>>,
        right_rows: CompactArc<Vec<Row>>,
        (analysis, keys): (&JoinAnalysis, SideKeys),
        left_columns: &[String],
        right_columns: &[String],
        build_left: bool,
        limit: Option<u64>,
        ctx: &ExecutionContext,
        prepared: Option<&PreparedJoin>,
        blocks: Option<StatementRun<'_>>,
    ) -> Result<RowVec> {
        // Use schema for column counts (not row data - handles empty tables correctly)
        let left_col_count = left_columns.len();
        let right_col_count = right_columns.len();

        // Build combined column list for residual filter compilation
        let mut all_columns = left_columns.to_vec();
        all_columns.extend(right_columns.iter().cloned());

        let build_row_count = if build_left {
            left_rows.len()
        } else {
            right_rows.len()
        };
        if Self::uses_parallel(analysis, build_row_count, limit) {
            // Parallel execution path
            self.execute_hash_join_parallel(
                left_rows,
                right_rows,
                (analysis, keys),
                left_col_count,
                right_col_count,
                &all_columns,
                build_left,
                ctx,
                prepared,
                blocks,
            )
        } else {
            // Streaming Volcano execution path
            self.execute_hash_join_streaming(
                left_rows,
                right_rows,
                (analysis, keys),
                left_columns,
                right_columns,
                &all_columns,
                build_left,
                limit,
                ctx,
                prepared,
                blocks,
            )
        }
    }

    /// Execute hash join using parallel execution (partitioned build + Rayon).
    ///
    /// Uses parallel hash build and probe phases for bulk analytics workloads.
    /// Taken only by a join without a LIMIT, since it builds every match.
    #[allow(clippy::too_many_arguments)]
    fn execute_hash_join_parallel(
        &self,
        left_rows: CompactArc<Vec<Row>>,
        right_rows: CompactArc<Vec<Row>>,
        (analysis, keys): (&JoinAnalysis, SideKeys),
        left_col_count: usize,
        right_col_count: usize,
        all_columns: &[String],
        build_left: bool,
        ctx: &ExecutionContext,
        prepared: Option<&PreparedJoin>,
        blocks: Option<StatementRun<'_>>,
    ) -> Result<RowVec> {
        JoinPath::ParallelHash.taken();
        let config = ParallelConfig::default();
        let counts = (left_col_count, right_col_count);
        let ((probe_rows, build_rows), (probe_key_indices, build_key_indices), counts, swapped) =
            Self::probe_and_build((left_rows, right_rows), analysis, counts, build_left);
        let (probe_col_count, build_col_count) = counts;

        // Execute parallel hash join
        let key_indices = (probe_key_indices, build_key_indices);
        let shape = (probe_col_count, build_col_count, self.room);
        let run = (&config, ctx.deadline_of_call());
        let result = match keys {
            (None, None) => parallel_hash_join_with_room(
                probe_rows.as_slice(),
                build_rows.as_slice(),
                key_indices,
                analysis.join_type,
                shape,
                swapped,
                run,
            )?,
            (left, right) => {
                let (probe, build) = match swapped {
                    true => (right, left),
                    false => (left, right),
                };
                parallel_hash_join_computed(
                    (probe_rows.as_slice(), build_rows.as_slice()),
                    key_indices,
                    (probe.as_ref(), build.as_ref()),
                    analysis.join_type,
                    shape,
                    swapped,
                    run,
                )?
            }
        };

        // Wrap with synthetic row IDs for join results
        let mut rows: RowVec = result
            .rows
            .into_iter()
            .enumerate()
            .map(|(i, row)| (i as i64, row))
            .collect();

        // Only INNER joins reach this path: execute_hash_join() routes OUTER
        // joins carrying a residual to the streaming operator.
        let site = blocks.and_then(|blocks| blocks.site(false));
        for filter in residual_filters(analysis, all_columns, ctx, prepared, blocks)? {
            filter.retain_checked_with(&mut rows, site)?;
        }

        Ok(rows)
    }

    /// The probe side and the build side of a parallel hash join that builds
    /// the left side when `build_left`, with their keys and column counts,
    /// and whether the build side is the left one
    #[allow(clippy::type_complexity)]
    fn probe_and_build(
        (left_rows, right_rows): (CompactArc<Vec<Row>>, CompactArc<Vec<Row>>),
        analysis: &JoinAnalysis,
        (left_col_count, right_col_count): (usize, usize),
        build_left: bool,
    ) -> (
        (CompactArc<Vec<Row>>, CompactArc<Vec<Row>>),
        (&[usize], &[usize]),
        (usize, usize),
        bool,
    ) {
        let (left_keys, right_keys) = (&analysis.left_key_indices, &analysis.right_key_indices);
        match build_left {
            true => (
                (right_rows, left_rows),
                (right_keys, left_keys),
                (right_col_count, left_col_count),
                true,
            ),
            false => (
                (left_rows, right_rows),
                (left_keys, right_keys),
                (left_col_count, right_col_count),
                false,
            ),
        }
    }

    /// Execute hash join using streaming Volcano-style operators.
    ///
    /// Uses iterator-based execution for low latency to first row and
    /// early termination with LIMIT.
    #[allow(clippy::too_many_arguments)]
    fn execute_hash_join_streaming(
        &self,
        left_rows: CompactArc<Vec<Row>>,
        right_rows: CompactArc<Vec<Row>>,
        analysis: (&JoinAnalysis, SideKeys),
        left_columns: &[String],
        right_columns: &[String],
        all_columns: &[String],
        build_left: bool,
        limit: Option<u64>,
        ctx: &ExecutionContext,
        prepared: Option<&PreparedJoin>,
        blocks: Option<StatementRun<'_>>,
    ) -> Result<RowVec> {
        JoinPath::Hash.taken();
        let site = blocks.and_then(|blocks| blocks.site(false));
        let sides = (left_rows, right_rows, left_columns, right_columns);
        let (mut join_op, inline_filters) = self.hash_join_operator(
            sides,
            analysis,
            all_columns,
            build_left,
            ctx,
            prepared,
            blocks,
            site,
        )?;

        // Execute with Volcano model
        self.execute_operator_with_filter(&mut join_op, limit, &inline_filters, site)
    }

    /// The hash join operator over both sides, an OUTER join asking its
    /// residual of each pair inside it with `site`, and the residual filters
    /// an INNER join's rows pass after it
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn hash_join_operator<'s>(
        &self,
        (left_rows, right_rows, left_columns, right_columns): (
            CompactArc<Vec<Row>>,
            CompactArc<Vec<Row>>,
            &[String],
            &[String],
        ),
        (analysis, keys): (&JoinAnalysis, SideKeys),
        all_columns: &[String],
        build_left: bool,
        ctx: &ExecutionContext,
        prepared: Option<&PreparedJoin>,
        blocks: Option<StatementRun<'_>>,
        site: Option<&'s dyn SubqueryExecutor>,
    ) -> Result<(HashJoinOperator<'s>, Vec<RowFilter>)> {
        // Create input operators from Arc (unwraps if sole owner, clones if shared)
        let left_op = Box::new(MaterializedOperator::from_arc(
            left_rows,
            left_columns.len(),
        ));
        let right_op = Box::new(MaterializedOperator::from_arc(
            right_rows,
            right_columns.len(),
        ));

        let build_side = if build_left {
            JoinSide::Left
        } else {
            JoinSide::Right
        };

        // Create hash join operator
        let mut join_op = HashJoinOperator::new(
            left_op,
            right_op,
            analysis.join_type,
            analysis.left_key_indices.clone(),
            analysis.right_key_indices.clone(),
            build_side,
        )
        .with_deadline(ctx.deadline_of_call())
        .with_computed_keys(keys);

        // Compile the non-equality part of the ON clause
        let is_inner = !analysis.join_type_str.contains("LEFT")
            && !analysis.join_type_str.contains("RIGHT")
            && !analysis.join_type_str.contains("FULL");

        let residual_filters = residual_filters(analysis, all_columns, ctx, prepared, blocks)?;

        // OUTER joins have to reject a pair inside the operator so the row it
        // came from still counts as unmatched; INNER joins can filter the
        // output rows, which avoids materializing a candidate per pair.
        if is_inner {
            return Ok((join_op, residual_filters));
        }
        join_op = join_op.with_residual(residual_filters).with_blocks(site);
        Ok((join_op, Vec::new()))
    }

    /// Execute nested loop join using NestedLoopJoinOperator.
    #[allow(clippy::too_many_arguments)]
    fn execute_nested_loop(
        &self,
        left_rows: CompactArc<Vec<Row>>,
        right_rows: CompactArc<Vec<Row>>,
        condition: Option<&Expression>,
        left_columns: &[String],
        right_columns: &[String],
        join_type_str: &str,
        limit: Option<u64>,
        ctx: &ExecutionContext,
        prepared: Option<&PreparedJoin>,
        blocks: Option<StatementRun<'_>>,
    ) -> Result<RowVec> {
        JoinPath::NestedLoop.taken();
        let site = blocks.and_then(|blocks| blocks.site(true));
        let sides = (left_rows, right_rows, left_columns, right_columns);
        let mut nl_op = self.nested_loop_operator(
            sides,
            condition,
            join_type_str,
            ctx,
            prepared,
            blocks,
            site,
        )?;

        // Execute with Volcano model
        self.execute_operator_with_filter(&mut nl_op, limit, &[], None)
    }

    /// The nested loop operator over both sides, asking `condition` of each
    /// pair with `site`
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn nested_loop_operator<'s>(
        &self,
        (left_rows, right_rows, left_columns, right_columns): (
            CompactArc<Vec<Row>>,
            CompactArc<Vec<Row>>,
            &[String],
            &[String],
        ),
        condition: Option<&Expression>,
        join_type_str: &str,
        ctx: &ExecutionContext,
        prepared: Option<&PreparedJoin>,
        blocks: Option<StatementRun<'_>>,
        site: Option<&'s dyn SubqueryExecutor>,
    ) -> Result<NestedLoopJoinOperator<'s>> {
        // Unwrap CompactArc if sole owner, otherwise clone (MaterializedOperator needs Vec<Row>)
        let left_vec = CompactArc::try_unwrap(left_rows).unwrap_or_else(|arc| (*arc).clone());
        let right_vec = CompactArc::try_unwrap(right_rows).unwrap_or_else(|arc| (*arc).clone());

        // Create input operators - takes ownership, no clone
        let left_op = Box::new(MaterializedOperator::new(left_vec, left_columns.len()));
        let right_op = Box::new(MaterializedOperator::new(right_vec, right_columns.len()));

        // Convert join type string to enum
        let join_type = if join_type_str.contains("CROSS") {
            JoinType::Cross
        } else if join_type_str.contains("FULL") {
            JoinType::Full
        } else if join_type_str.contains("RIGHT") {
            JoinType::Right
        } else if join_type_str.contains("LEFT") {
            JoinType::Left
        } else {
            JoinType::Inner
        };

        let mut filter = None;
        if let Some(cond) = condition {
            // With the statement's blocks, the ON they rewrote, over the pair
            let compile = || -> Result<BuiltPrograms> {
                let program = match blocks.and_then(|b| Some((b, b.blocks.on.as_ref()?))) {
                    Some((blocks, on)) => blocks.blocks.compile(on, true, global_registry())?,
                    None => compile_over_pair(cond, left_columns, right_columns)?,
                };
                Ok(std::iter::once(program).collect())
            };
            let read = |programs: &[SharedProgram]| {
                programs
                    .first()
                    .map(|program| JoinFilter::from_program(CompactArc::clone(program)))
            };
            let compiled = match prepared {
                Some(prepared) => prepared.programs(
                    |held| {
                        matches!(held, JoinProgramKey::Pair { left_cols, right_cols }
                            if left_cols == left_columns && right_cols == right_columns)
                    },
                    || JoinProgramKey::Pair {
                        left_cols: left_columns.to_vec(),
                        right_cols: right_columns.to_vec(),
                    },
                    compile,
                    read,
                )?,
                None => read(&compile()?),
            };
            filter = compiled.map(|filter| filter.with_context(ctx));
        }

        // Create nested loop join operator
        Ok(
            NestedLoopJoinOperator::new(left_op, right_op, join_type, filter)
                .with_blocks(site)
                .with_room(self.room)
                .with_deadline(ctx.deadline_of_call()),
        )
    }

    /// Execute operator with Volcano model and optional residual filter.
    fn execute_operator_with_filter(
        &self,
        op: &mut dyn Operator,
        limit: Option<u64>,
        residual_filters: &[RowFilter],
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<RowVec> {
        op.open()?;

        let max_rows = limit.map(|l| l as usize).unwrap_or(usize::MAX);
        let mut rows = RowVec::with_capacity(max_rows.min(1000));
        let mut row_id = 0i64;

        while let Some(row) = next_passing(op, residual_filters, blocks, self.room)? {
            rows.push((row_id, row));
            row_id += 1;

            // Early termination
            if rows.len() >= max_rows {
                break;
            }
        }

        op.close()?;
        Ok(rows)
    }
}

/// The next row of the opened `op` that every one of `residual_filters`
/// passes, made with room for `room` values more; None at its end
#[inline]
fn next_passing(
    op: &mut dyn Operator,
    residual_filters: &[RowFilter],
    blocks: Option<&dyn SubqueryExecutor>,
    room: usize,
) -> Result<Option<Row>> {
    while let Some(row_ref) = op.next()? {
        let row = row_ref.into_owned_with_room(room);
        if passes(residual_filters, &row, blocks)? {
            return Ok(Some(row));
        }
    }
    Ok(None)
}

/// Whether `row` passes every one of `residual_filters`
#[inline]
fn passes(
    residual_filters: &[RowFilter],
    row: &Row,
    blocks: Option<&dyn SubqueryExecutor>,
) -> Result<bool> {
    // Specialized unrolling for common cases (1-4 filters)
    Ok(match residual_filters.len() {
        0 => true,
        1 => residual_filters[0].matches_checked_with(row, blocks)?,
        2 => {
            residual_filters[0].matches_checked_with(row, blocks)?
                && residual_filters[1].matches_checked_with(row, blocks)?
        }
        3 => {
            residual_filters[0].matches_checked_with(row, blocks)?
                && residual_filters[1].matches_checked_with(row, blocks)?
                && residual_filters[2].matches_checked_with(row, blocks)?
        }
        4 => {
            residual_filters[0].matches_checked_with(row, blocks)?
                && residual_filters[1].matches_checked_with(row, blocks)?
                && residual_filters[2].matches_checked_with(row, blocks)?
                && residual_filters[3].matches_checked_with(row, blocks)?
        }
        _ => {
            let mut all_pass = true;
            for f in residual_filters {
                if !f.matches_checked_with(row, blocks)? {
                    all_pass = false;
                    break;
                }
            }
            all_pass
        }
    })
}

/// The joined rows an aggregation reads in one part, and a parallel hash
/// join makes in one slice: about 30 MB of rows of a few columns
const JOIN_PART_ROWS: usize = 262_144;

/// `JOIN_PART_ROWS`, or the size a test sets
pub(crate) fn join_part_rows() -> usize {
    #[cfg(feature = "test-failpoints")]
    if let Some(rows) = crate::test_failpoints::join_part_rows() {
        return rows;
    }
    JOIN_PART_ROWS
}

/// What makes a stream's joined rows: an operator, an index join, a batch
/// index join, or a parallel hash join a slice at a time with the rows of its
/// slice not yet read
enum StreamSource<'a> {
    Operator(Box<dyn Operator + 'a>),
    Index(Box<IndexNestedLoopJoinOperator<'a>>),
    IndexBatch(Box<BatchIndexNestedLoopJoinOperator<'a>>),
    Slices(Box<HashJoinSlices>, std::vec::IntoIter<Row>),
}

/// A join's rows as they are made, each passed by the residual filters, an
/// operator closed at their end
pub(crate) struct JoinStream<'a> {
    source: StreamSource<'a>,
    residual_filters: Vec<RowFilter>,
    /// The site the residual filters ask their subqueries through
    site: Option<&'a dyn SubqueryExecutor>,
    room: usize,
    open: bool,
}

impl<'a> JoinStream<'a> {
    /// The rows the index join `op` makes, opened here, filled into a part
    /// without a call per row
    pub(crate) fn of_index(op: IndexNestedLoopJoinOperator<'a>) -> Result<Self> {
        Self::new(StreamSource::Index(Box::new(op)), (Vec::new(), None), 0)
    }

    /// The rows the batch index join `op` makes, opened here, filled into
    /// a part without a call per row
    pub(crate) fn of_index_batch(op: BatchIndexNestedLoopJoinOperator<'a>) -> Result<Self> {
        Self::new(
            StreamSource::IndexBatch(Box::new(op)),
            (Vec::new(), None),
            0,
        )
    }

    fn new(
        mut source: StreamSource<'a>,
        (residual_filters, site): (Vec<RowFilter>, Option<&'a dyn SubqueryExecutor>),
        room: usize,
    ) -> Result<Self> {
        match &mut source {
            StreamSource::Operator(op) => op.open()?,
            StreamSource::Index(op) => op.open()?,
            StreamSource::IndexBatch(op) => op.open()?,
            StreamSource::Slices(..) => {}
        }
        Ok(Self {
            source,
            residual_filters,
            site,
            room,
            open: true,
        })
    }

    /// The next joined row; None once every row was made
    pub(crate) fn next_row(&mut self, ctx: &ExecutionContext) -> Result<Option<Row>> {
        if !self.open {
            return Ok(None);
        }
        let row = match &mut self.source {
            StreamSource::Operator(op) => {
                next_passing(&mut **op, &self.residual_filters, self.site, self.room)?
            }
            StreamSource::Index(op) => op.next()?.map(RowRef::into_owned),
            StreamSource::IndexBatch(op) => op.next_joined()?,
            StreamSource::Slices(slices, rows) => loop {
                match rows.next() {
                    Some(row) => break Some(row),
                    None if next_slice(slices, rows, (&self.residual_filters, self.site), ctx)? => {
                    }
                    None => break None,
                }
            },
        };
        if row.is_none() {
            self.close()?;
        }
        Ok(row)
    }

    /// Marks the stream ended, its operator closed
    fn close(&mut self) -> Result<()> {
        self.open = false;
        match &mut self.source {
            StreamSource::Operator(op) => op.close(),
            StreamSource::Index(op) => op.close(),
            StreamSource::IndexBatch(op) => op.close(),
            StreamSource::Slices(..) => Ok(()),
        }
    }

    /// Into `part`, the next joined rows until it holds `rows` of them;
    /// false once every row was made. A slice moves the rows its residual
    /// passed over at once, a batch index join fills a hundred at a time;
    /// every row moved is charged against the deadline
    pub(crate) fn fill(
        &mut self,
        part: &mut RowVec,
        rows: usize,
        ctx: &ExecutionContext,
    ) -> Result<bool> {
        while part.len() < rows {
            let held = part.len();
            match &mut self.source {
                StreamSource::Slices(slices, made) => {
                    let wanted = rows - part.len();
                    part.extend(made.by_ref().take(wanted).map(|row| (0, row)));
                    ctx.charge(DeadlineSite::JoinParts, part.len() - held)?;
                    if part.len() < rows
                        && !next_slice(slices, made, (&self.residual_filters, self.site), ctx)?
                    {
                        self.open = false;
                        return Ok(false);
                    }
                }
                StreamSource::IndexBatch(op) if self.open => {
                    let until = (part.len() + 100).min(rows);
                    if !op.fill_joined(part, until)? {
                        self.close()?;
                        return Ok(false);
                    }
                    ctx.charge(DeadlineSite::JoinParts, part.len() - held)?;
                }
                StreamSource::Index(op) if self.open => {
                    let until = (part.len() + 100).min(rows);
                    if !op.fill_joined(part, until)? {
                        self.close()?;
                        return Ok(false);
                    }
                    ctx.charge(DeadlineSite::JoinParts, part.len() - held)?;
                }
                _ => match self.next_row(ctx)? {
                    Some(row) => {
                        part.push((0, row));
                        ctx.charge(DeadlineSite::JoinParts, 1)?;
                    }
                    None => return Ok(false),
                },
            }
        }
        Ok(true)
    }
}

/// The next slice of `slices` in `rows`, the rows `residual_filters` pass
/// through `site`, each row asked charged against `ctx`'s deadline; false
/// after the last
fn next_slice(
    slices: &mut HashJoinSlices,
    rows: &mut std::vec::IntoIter<Row>,
    (residual_filters, site): (&[RowFilter], Option<&dyn SubqueryExecutor>),
    ctx: &ExecutionContext,
) -> Result<bool> {
    let mut slice = slices.next_slice(join_part_rows())?;
    #[cfg(feature = "test-failpoints")]
    crate::test_failpoints::join_part_held(slice.len());
    if slice.is_empty() {
        return Ok(false);
    }
    if !residual_filters.is_empty() {
        let mut failed = None;
        slice.retain(|row| {
            if failed.is_some() {
                return false;
            }
            let asked = ctx.charge(DeadlineSite::JoinParts, 1);
            asked
                .and_then(|()| passes(residual_filters, row, site))
                .unwrap_or_else(|e| {
                    failed = Some(e);
                    false
                })
        });
        if let Some(e) = failed {
            return Err(e);
        }
    }
    *rows = slice.into_iter();
    Ok(true)
}

/// A join's rows: all of them made at once, or made as they are read
pub(crate) enum JoinRows<'a> {
    Held(RowVec),
    Streamed(JoinStream<'a>),
}

impl Default for JoinExecutor {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::Value;

    fn make_rows(data: Vec<Vec<i64>>) -> Vec<Row> {
        data.into_iter()
            .map(|vals| Row::from_values(vals.into_iter().map(Value::integer).collect()))
            .collect()
    }

    #[test]
    fn test_inner_join() {
        let executor = JoinExecutor::new();
        let ctx = ExecutionContext::new();

        let left = make_rows(vec![vec![1, 10], vec![2, 20], vec![3, 30]]);
        let right = make_rows(vec![vec![1, 100], vec![3, 300]]);

        let left_cols = vec!["a.id".to_string(), "a.val".to_string()];
        let right_cols = vec!["b.id".to_string(), "b.data".to_string()];

        // Create equality condition: a.id = b.id
        use crate::parser::ast::{Identifier, InfixExpression};
        use crate::parser::token::{Position, Token, TokenType};

        let cond = Expression::Infix(InfixExpression::new(
            Token::new(TokenType::Operator, "=", Position::default()),
            Box::new(Expression::Identifier(Identifier::new(
                Token::new(TokenType::Identifier, "a.id", Position::default()),
                "a.id".to_string(),
            ))),
            "=".to_string(),
            Box::new(Expression::Identifier(Identifier::new(
                Token::new(TokenType::Identifier, "b.id", Position::default()),
                "b.id".to_string(),
            ))),
        ));

        let request = JoinRequest {
            left_rows: CompactArc::new(left),
            right_rows: CompactArc::new(right),
            left_columns: &left_cols,
            right_columns: &right_cols,
            condition: Some(&cond),
            join_type: "INNER",
            limit: None,
            ctx: &ctx,
            left_schema: None,
            right_schema: None,
            prepared: None,
            blocks: None,
        };

        let result = executor.execute(request).unwrap();

        assert_eq!(result.rows.len(), 2);
        assert_eq!(result.columns.len(), 4);
    }

    #[test]
    fn test_left_join() {
        let executor = JoinExecutor::new();
        let ctx = ExecutionContext::new();

        let left = make_rows(vec![vec![1, 10], vec![2, 20], vec![3, 30]]);
        let right = make_rows(vec![vec![1, 100]]);

        let left_cols = vec!["a.id".to_string(), "a.val".to_string()];
        let right_cols = vec!["b.id".to_string(), "b.data".to_string()];

        use crate::parser::ast::{Identifier, InfixExpression};
        use crate::parser::token::{Position, Token, TokenType};

        let cond = Expression::Infix(InfixExpression::new(
            Token::new(TokenType::Operator, "=", Position::default()),
            Box::new(Expression::Identifier(Identifier::new(
                Token::new(TokenType::Identifier, "a.id", Position::default()),
                "a.id".to_string(),
            ))),
            "=".to_string(),
            Box::new(Expression::Identifier(Identifier::new(
                Token::new(TokenType::Identifier, "b.id", Position::default()),
                "b.id".to_string(),
            ))),
        ));

        let request = JoinRequest {
            left_rows: CompactArc::new(left),
            right_rows: CompactArc::new(right),
            left_columns: &left_cols,
            right_columns: &right_cols,
            condition: Some(&cond),
            join_type: "LEFT",
            limit: None,
            ctx: &ctx,
            left_schema: None,
            right_schema: None,
            prepared: None,
            blocks: None,
        };

        let result = executor.execute(request).unwrap();

        // All 3 left rows should be preserved
        assert_eq!(result.rows.len(), 3);
    }

    #[test]
    fn test_early_termination() {
        let executor = JoinExecutor::new();
        let ctx = ExecutionContext::new();

        let left = make_rows(vec![vec![1], vec![2], vec![3]]);
        let right = make_rows(vec![vec![1], vec![2], vec![3]]);

        let left_cols = vec!["a.id".to_string()];
        let right_cols = vec!["b.id".to_string()];

        use crate::parser::ast::{Identifier, InfixExpression};
        use crate::parser::token::{Position, Token, TokenType};

        let cond = Expression::Infix(InfixExpression::new(
            Token::new(TokenType::Operator, "=", Position::default()),
            Box::new(Expression::Identifier(Identifier::new(
                Token::new(TokenType::Identifier, "a.id", Position::default()),
                "a.id".to_string(),
            ))),
            "=".to_string(),
            Box::new(Expression::Identifier(Identifier::new(
                Token::new(TokenType::Identifier, "b.id", Position::default()),
                "b.id".to_string(),
            ))),
        ));

        let request = JoinRequest {
            left_rows: CompactArc::new(left),
            right_rows: CompactArc::new(right),
            left_columns: &left_cols,
            right_columns: &right_cols,
            condition: Some(&cond),
            join_type: "INNER",
            limit: Some(1), // Only need 1 row
            ctx: &ctx,
            left_schema: None,
            right_schema: None,
            prepared: None,
            blocks: None,
        };

        let result = executor.execute(request).unwrap();

        // Should stop after 1 row
        assert_eq!(result.rows.len(), 1);
    }

    #[test]
    fn test_cross_join() {
        let executor = JoinExecutor::new();
        let ctx = ExecutionContext::new();

        let left = make_rows(vec![vec![1], vec![2]]);
        let right = make_rows(vec![vec![10], vec![20]]);

        let left_cols = vec!["a.id".to_string()];
        let right_cols = vec!["b.val".to_string()];

        let request = JoinRequest {
            left_rows: CompactArc::new(left),
            right_rows: CompactArc::new(right),
            left_columns: &left_cols,
            right_columns: &right_cols,
            condition: None,
            join_type: "CROSS",
            limit: None,
            ctx: &ctx,
            left_schema: None,
            right_schema: None,
            prepared: None,
            blocks: None,
        };

        let result = executor.execute(request).unwrap();

        // 2 x 2 = 4 rows
        assert_eq!(result.rows.len(), 4);
    }

    fn on_clause(condition: &str) -> Expression {
        let sql = format!("SELECT * FROM a JOIN b ON {condition}");
        match &crate::parser::parse_sql(&sql).unwrap()[0] {
            crate::parser::ast::Statement::Select(select) => match select.table_expr.as_deref() {
                Some(Expression::JoinSource(join)) => join.condition.as_deref().unwrap().clone(),
                other => panic!("not a join: {other:?}"),
            },
            other => panic!("not a SELECT: {other:?}"),
        }
    }

    #[test]
    fn every_join_algorithm_returns_the_rows_of_the_nested_loop() {
        // A new method fails to compile here until the cases below take it
        match PairMethod::NestedLoop {
            PairMethod::Hash { .. } | PairMethod::NestedLoop => {}
        }
        let left: Vec<Row> = [
            (1, Value::integer(1)),
            (2, Value::integer(1)),
            (3, Value::float(2.0)),
            (4, Value::null_unknown()),
            (5, Value::integer(7)),
            (6, Value::integer(3)),
        ]
        .into_iter()
        .map(|(v, k)| Row::from_values(vec![k, Value::integer(v)]))
        .collect();
        let right: Vec<Row> = [
            (Value::integer(2), 5),
            (Value::integer(1), 1),
            (Value::null_unknown(), 9),
            (Value::integer(1), 9),
            (Value::integer(3), 0),
            (Value::integer(8), 2),
        ]
        .into_iter()
        .map(|(k, w)| Row::from_values(vec![k, Value::integer(w)]))
        .collect();
        use crate::executor::utils::qualified;
        let left_cols = vec![qualified("a", "k"), qualified("a", "v")];
        let right_cols = vec![qualified("b", "k"), qualified("b", "w")];
        let ctx = ExecutionContext::new();
        let executor = JoinExecutor::new();
        let mut cases = 0;
        for condition in ["a.k = b.k", "a.k = b.k AND a.v < b.w"] {
            let condition = on_clause(condition);
            for join_type in ["INNER", "LEFT", "RIGHT", "FULL"] {
                let analysis = executor.analyze(
                    &left_cols,
                    &right_cols,
                    Some(&condition),
                    join_type,
                    &|_| true,
                );
                let rows_of = |method: PairMethod| {
                    let request = JoinRequest {
                        left_rows: CompactArc::new(left.clone()),
                        right_rows: CompactArc::new(right.clone()),
                        left_columns: &left_cols,
                        right_columns: &right_cols,
                        condition: Some(&condition),
                        join_type,
                        limit: None,
                        ctx: &ctx,
                        left_schema: None,
                        right_schema: None,
                        prepared: None,
                        blocks: None,
                    };
                    let rows = executor
                        .run(method, request, (&analysis, (None, None)))
                        .unwrap();
                    let mut rows: Vec<String> = rows
                        .iter()
                        .map(|(_, row)| format!("{:?}", row.as_slice()))
                        .collect();
                    rows.sort();
                    rows
                };
                let expected = rows_of(PairMethod::NestedLoop);
                // Every method the rule picks for the join type, a hash table
                // on either side an inner join may build
                let methods = [
                    pair_method(3, 500, true, join_type),
                    pair_method(500, 3, true, join_type),
                ];
                for method in methods {
                    assert_eq!(
                        rows_of(method),
                        expected,
                        "{method:?} on {join_type} JOIN ON {condition}"
                    );
                    cases += 1;
                }
            }
        }
        assert_eq!(cases, 2 * 4 * 2);
    }
}
