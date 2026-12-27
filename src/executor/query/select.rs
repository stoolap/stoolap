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

use std::sync::Arc;

use crate::common::deadline::DeadlineSite;
use crate::common::names::eq_folded;
use crate::common::{CompactArc, SmartString};
use crate::core::{Error, Result, Row, RowVec, Value};
use crate::executor::context::{ExecutionContext, StatementSnapshot};
use crate::executor::prepared_select::ambiguous_column;
use crate::executor::query_cache::NestedPlan;
use crate::executor::query_classification::get_classification;
use crate::executor::result::{
    AliasedResult, DistinctResult, LimitedResult, OrderLimitPath, OrderedResult, ProjectedResult,
    RadixOrderSpec, TopNResult,
};
use crate::executor::row_count::{row_counts, RowCounts};
use crate::executor::utils::{bare_name, item_name, shown_name, where_without_aggregates};
use crate::executor::volatility::expression_volatility;
use crate::executor::Executor;
use crate::expr::subquery::has_subqueries;
use crate::expr::vm::ExprVM;
use crate::functions::{global_registry, Volatility};
use crate::optimizer::ExpressionSimplifier;
use crate::parser::ast::*;
use crate::parser::expr_key::ExprKey;
use crate::parser::order_keys::set_operation_key_column;
use crate::parser::reads::visit_column_refs;
use crate::parser::text::{dummy_token, split_qualified};
use crate::parser::token::TokenType;
use crate::planner::QueryClassification;
use crate::storage::traits::result::ExecutorResult;
use crate::storage::traits::QueryResult;

use super::aliases::is_star_item;
use super::layout::{LaidOut, SelectShape};
use super::semantic::{CacheReadAhead, ReadAhead};
use super::{SelectOutput, SelectResult};

impl Executor {
    /// `ctx` with the snapshot a statement reading its LIMIT or OFFSET
    /// subqueries, or its CTEs before its prepared subqueries, reads; None in
    /// an explicit transaction, read through itself
    #[cold]
    #[inline(never)]
    fn with_counts_snapshot(&self, ctx: &ExecutionContext) -> Result<Option<ExecutionContext>> {
        let in_transaction = self.active_transaction.lock().is_some();
        if in_transaction {
            return Ok(None);
        }
        let snapshot = self.new_statement_snapshot(self.isolation_level(), ctx.statement_view())?;
        Ok(Some(ctx.with_statement_snapshot(snapshot)))
    }

    /// `ctx` with `stmt`'s LIMIT and OFFSET read once when one draws a new
    /// value per call and none holds a subquery, which is read after the
    /// statement's CTEs instead; None otherwise
    pub(crate) fn read_volatile_counts(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
    ) -> Result<Option<ExecutionContext>> {
        let counts = [stmt.limit.as_deref(), stmt.offset.as_deref()];
        let volatile = counts.into_iter().flatten().any(|count| {
            !matches!(
                count,
                Expression::IntegerLiteral(_) | Expression::Parameter(_)
            ) && expression_volatility(count, global_registry()) == Volatility::PerCall
        });
        if !volatile || counts.into_iter().flatten().any(has_subqueries) {
            return Ok(None);
        }
        self.read_row_counts(stmt, ctx, None).map(Some)
    }

    /// `ctx` with the counts the subqueries of `stmt`'s LIMIT and OFFSET
    /// answer, read once before the statement reads a row, under its
    /// snapshot; their blocks are held in `stmt`'s plan `compiled`
    #[cold]
    #[inline(never)]
    fn read_row_counts(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        compiled: Option<&NestedPlan>,
    ) -> Result<ExecutionContext> {
        #[cfg(feature = "test-failpoints")]
        crate::executor::failpoints::row_counts_read();
        let clauses = [
            (stmt.limit.as_deref(), "LIMIT"),
            (stmt.offset.as_deref(), "OFFSET"),
        ];
        let counts = clauses.iter().filter_map(|(count, _)| *count);
        // Counts without a subquery are evaluated as they are written
        if !counts.clone().any(has_subqueries) {
            let mut read = smallvec::SmallVec::new();
            for (count, clause) in clauses {
                if let Some(count) = count {
                    read.push(super::context::ReadCount {
                        clause,
                        address: count as *const Expression as usize,
                        key: ExprKey::of(count),
                        count: super::row_count::row_count(count, ctx, clause)?,
                    });
                }
            }
            return Ok(ctx.with_read_counts(super::context::ReadCounts {
                depth: ctx.query_depth,
                counts: read,
            }));
        }
        if let Err(reason) = self.dml_family(None, counts) {
            return Err(Error::invalid_argument(format!(
                "a LIMIT or OFFSET subquery is not supported here: {reason}"
            )));
        }
        // A count is read before any row: its scope is a table without columns
        let slot = compiled.map(|plan| plan.counts(stmt));
        let values = clauses.map(|(count, _)| count.map_or(&[][..], std::slice::from_ref));
        let (prepared, tables) = self.open_prepared_dml(
            slot.map(|slot| slot.compiled.slot()),
            None,
            &super::prepared_select::NO_COLUMNS,
            &SmartString::default(),
            None,
            &[],
            &values,
            None,
            None,
            None,
            ctx,
        )?;
        let run = super::prepared_select::DmlRunner::new(self, &prepared, ctx, tables, 0)?;
        let mut vm = ExprVM::new();
        let no_row = Row::new();
        let exec = run.context(&no_row);
        // A plan keeps the expressions' identities; only a statement run
        // without one hashes them here
        let keys = match slot {
            Some(slot) => slot.keys,
            None => clauses.map(|(count, _)| count.map(ExprKey::of)),
        };
        let mut counts = smallvec::SmallVec::new();
        for (((count, clause), key), programs) in clauses.iter().zip(keys).zip(run.values()) {
            if let (Some(count), Some(key), Some(Some(program))) = (count, key, programs.first()) {
                let value = vm.execute(program, &exec)?;
                counts.push(super::context::ReadCount {
                    clause,
                    address: *count as *const Expression as usize,
                    key,
                    count: super::row_count::count_of(value, clause)?,
                });
            }
        }
        drop(run);
        Ok(ctx.with_read_counts(super::context::ReadCounts {
            depth: ctx.query_depth,
            counts,
        }))
    }

    /// `execute_select` with the cached plan's classification slot, so
    /// repeated executions skip the AST hash and the global
    /// classification-cache mutex after the first resolution. `read_ahead`
    /// as [`Self::select_for_consumer`] takes it
    pub(crate) fn execute_select_with_plan(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        plan_classification: Option<&std::sync::OnceLock<Arc<QueryClassification>>>,
        compiled: Option<&NestedPlan>,
        read_ahead: CacheReadAhead,
    ) -> Result<Box<dyn QueryResult>> {
        let result =
            self.select_for_consumer(stmt, ctx, plan_classification, compiled, read_ahead)?;
        // A column read through a FROM entry shows as `entry.name`
        if !result
            .columns()
            .iter()
            .any(|c| split_qualified(c).is_some())
        {
            return Ok(result);
        }
        let shown = result
            .columns()
            .iter()
            .map(|c| shown_name(c).into_owned())
            .collect();
        Ok(Box::new(AliasedResult::renamed(result, shown)))
    }

    /// `stmt` run as the source a FROM entry reads: each column by its own
    /// name, as a qualifier a join's star gives only shows the statement's
    /// output, so a derived table, CTE or view over it reads `k` and `d.k`
    pub(crate) fn execute_source_statement(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        plan_classification: Option<&std::sync::OnceLock<Arc<QueryClassification>>>,
        compiled: Option<&NestedPlan>,
        read_ahead: CacheReadAhead,
    ) -> Result<Box<dyn QueryResult>> {
        let result =
            self.select_for_consumer(stmt, ctx, plan_classification, compiled, read_ahead)?;
        if !result
            .columns()
            .iter()
            .any(|c| split_qualified(c).is_some())
        {
            return Ok(result);
        }
        let own = result
            .columns()
            .iter()
            .map(|c| bare_name(c).to_string())
            .collect();
        Ok(Box::new(AliasedResult::renamed(result, own)))
    }

    /// The rows of the derived table `source`, its columns named as a source's
    /// are, or as its statement shows them when it keeps those names
    pub(crate) fn execute_derived(
        &self,
        source: &SubqueryTableSource,
        ctx: &ExecutionContext,
        compiled: Option<&NestedPlan>,
        read_ahead: bool,
    ) -> Result<Box<dyn QueryResult>> {
        let stmt = &source.subquery;
        let read_ahead = CacheReadAhead::for_consumer(read_ahead);
        match source.keeps_names {
            true => self.select_for_consumer(stmt, ctx, None, compiled, read_ahead),
            false => self.execute_source_statement(stmt, ctx, None, compiled, read_ahead),
        }
    }

    /// `execute_select_with_plan` with each column under its internal name,
    /// which its caller shows as a statement's output or a source's columns.
    /// A miss reads ahead for a whole reader or a qualifying small probe.
    /// A reader that stops early can still use a hit.
    pub(crate) fn select_for_consumer(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        plan_classification: Option<&std::sync::OnceLock<Arc<QueryClassification>>>,
        compiled: Option<&NestedPlan>,
        read_ahead: CacheReadAhead,
    ) -> Result<Box<dyn QueryResult>> {
        ctx.check_deadline()?;

        where_without_aggregates(stmt.where_clause.as_deref())?;

        // A LIMIT or OFFSET subquery reads the snapshot the statement's CTEs
        // and rows read, so it is taken before the CTEs run
        let reads_blocks = [stmt.limit.as_deref(), stmt.offset.as_deref()]
            .into_iter()
            .flatten()
            .any(has_subqueries);
        let snapshot_ctx;
        let ctx = if reads_blocks && ctx.statement_snapshot().is_none() {
            snapshot_ctx = self.with_counts_snapshot(ctx)?;
            snapshot_ctx.as_ref().unwrap_or(ctx)
        } else {
            ctx
        };
        // Without a subquery a count reads no CTE, so it is read before the
        // CTEs, whose statement may take a path of its own
        let volatile_ctx = self.read_volatile_counts(stmt, ctx)?;
        let ctx = volatile_ctx.as_ref().unwrap_or(ctx);

        // A run of INNER joins runs in the order its plan decided
        if let Some(ordered) = self.ordered_plan(stmt, ctx, compiled) {
            #[cfg(feature = "test-failpoints")]
            crate::executor::failpoints::join_order_ran();
            return self.select_for_consumer(
                &ordered.order.stmt,
                ctx,
                None,
                Some(&ordered.plan),
                read_ahead,
            );
        }

        // A FROM subquery that only names columns and filters is read as
        // its table, under every path the table's statement takes
        if let Some(merged) = self.held_merge(stmt, ctx, compiled) {
            return self.select_for_consumer(&merged, ctx, None, compiled, read_ahead);
        }

        // Check for CTEs (WITH clause). A statement with one keeps every
        // subquery for the aggregation entry, which runs with the CTEs bound
        // A statement of the prepared or grouped family keeps its plan: its
        // CTEs inline as the CTE path inlines them, or are read from the
        // context, materialized under the snapshot its subqueries read and
        // cut as the CTE path cuts them
        if self.has_cte(stmt) {
            let classified = std::cell::OnceCell::new();
            let shape = || classified.get_or_init(|| get_classification(stmt));
            let grouped =
                || Self::grouped_family_reach(stmt, shape()) && self.grouped_family(stmt).is_ok();
            let with = stmt
                .with
                .as_ref()
                .ok_or_else(|| Error::internal("a statement with CTEs without WITH"))?;
            let slot = compiled.map(NestedPlan::slot);
            if !self.holds_prepared_select(slot, ctx)
                && !self.holds_prepared_grouped(slot, ctx)
                && self.prepared_family(stmt, shape()).is_err()
                && !(slot.is_some()
                    && self.reads_source(stmt, ctx)
                    && self.planned_family(stmt, shape()).is_ok())
                && !grouped()
                && !self.run_keeps_join_plan(slot, stmt, with, ctx)
            {
                return self.execute_select_with_ctes(stmt, ctx, compiled, read_ahead);
            }
            if let Some(inlined) = self.try_inline_ctes(stmt, with) {
                return self.select_for_consumer(&inlined, ctx, None, compiled, read_ahead);
            }
            let snapshot = match ctx.statement_snapshot() {
                Some(_) => None,
                None => self.with_counts_snapshot(ctx)?,
            };
            let ctx = snapshot.as_ref().unwrap_or(ctx);
            return self.run_over_cut_ctes(stmt, with, compiled, ctx, |ctes| {
                let ctx = ctx.with_cte_data(ctes.data());
                let at = (reads_blocks, false);
                self.select_rows_with_plan(
                    stmt,
                    &ctx,
                    at,
                    plan_classification,
                    compiled,
                    read_ahead,
                )
            });
        }
        self.select_rows_with_plan(
            stmt,
            ctx,
            (reads_blocks, false),
            plan_classification,
            compiled,
            read_ahead,
        )
    }

    /// `select_with_plan` past its CTEs, which `ctx` holds; `spelled` when
    /// `stmt` is its entry's spelling of the statement
    fn select_rows_with_plan(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        (reads_blocks, spelled): (bool, bool),
        plan_classification: Option<&std::sync::OnceLock<Arc<QueryClassification>>>,
        compiled: Option<&NestedPlan>,
        read_ahead: CacheReadAhead,
    ) -> Result<Box<dyn QueryResult>> {
        // The subquery is read once, before any path reads a row, with the
        // CTEs of the statement bound
        let counts_ctx;
        let ctx = if reads_blocks {
            counts_ctx = self.read_row_counts(stmt, ctx, compiled)?;
            &counts_ctx
        } else {
            ctx
        };

        // OPTIMIZATION: Get cached query classification ONCE at entry point
        // This classification is passed through the call chain to avoid
        // redundant hash computations and cache lookups (was 10+ calls per query)
        // A plan holds the classification of its entry's statement, not of
        // that statement's spelling
        let own = compiled
            .filter(|_| !spelled)
            .map(NestedPlan::classification);
        let held = plan_classification.or(own);
        let classification = match held {
            Some(slot) => slot.get_or_init(|| get_classification(stmt)).clone(),
            None => get_classification(stmt),
        };
        // Every path reads a rowid as the column it is, and a star over a
        // hidden column as the columns it shows, spelled once here
        let grouped = classification.has_aggregation || classification.has_group_by;
        let shown = match spelled {
            true => None,
            false => self.hidden_columns_spelled(stmt, grouped, ctx)?,
        };
        let respelled = match classification.names_rowid && !spelled {
            true => self.rowids_spelled(shown.as_ref().unwrap_or(stmt), ctx)?,
            false => None,
        };
        if let Some(spelled) = respelled.or(shown) {
            debug_assert!(
                self.rowids_spelled(&spelled, ctx)
                    .is_ok_and(|again| again.is_none()),
                "a statement's rowid spelled twice"
            );
            return self.select_rows_with_plan(
                &spelled,
                ctx,
                (false, true),
                None,
                compiled,
                read_ahead,
            );
        }

        // A statement of the prepared family runs on that path and no other,
        // and so does one over a single source with a plan slot to keep
        let slot = compiled.map(NestedPlan::slot);
        // A nested statement is planned into its slot as the router plans
        // the statement it runs
        let held = self.holds_prepared_select(slot, ctx)
            || match slot {
                Some(slot) => self.plan_for_select_run(stmt, slot, plan_classification, ctx)?,
                None => false,
            };
        let in_family = held
            || ((classification.where_has_subqueries || classification.output_has_subqueries)
                && self.prepared_family(stmt, &classification).is_ok())
            || (slot.is_some()
                && self.reads_source(stmt, ctx)
                && self.planned_family(stmt, &classification).is_ok());
        // A grouped or windowed statement whose clauses hold subqueries runs
        // them as its blocks
        let grouped_family = Self::grouped_family_reach(stmt, &classification)
            && !in_family
            && (self.holds_prepared_grouped(slot, ctx) || self.grouped_family(stmt).is_ok());

        // A SELECT * the runner answers is kept in the semantic cache as the
        // general path keeps it, under a stamp taken before its snapshot
        let semantic_stamp = match (in_family, stmt.table_expr.as_deref()) {
            (true, Some(Expression::TableSource(source)))
                if !self.active_transaction.is_open()
                    && Self::semantic_source(
                        ctx,
                        &source.name.value_lower,
                        source.as_of.as_ref(),
                        classification.is_select_star,
                        || {
                            stmt.where_clause.is_some()
                                && classification.semantic_cacheable(ctx.literal_params())
                        },
                    ) =>
            {
                self.semantic_write_stamp(&source.name.value_lower, ctx)
                    .map(|stamp| (source, stamp))
            }
            _ => None,
        };

        // Correlated probes read the statement's tables through one transaction
        let snapshot_ctx;
        let ctx = if (classification.where_has_correlated_subqueries
            || classification.select_has_correlated_subqueries
            || classification.order_by_has_correlated_subqueries
            || in_family
            || grouped_family)
            && ctx.statement_snapshot().is_none()
            && !self.active_transaction.is_open()
        {
            let snapshot =
                self.new_statement_snapshot(self.isolation_level(), ctx.statement_view())?;
            snapshot_ctx = ctx.with_statement_snapshot(snapshot);
            &snapshot_ctx
        } else {
            ctx
        };

        // The LIMIT and OFFSET are read before any path reads a row, a grouped
        // statement's source included
        let RowCounts { limit, offset } = row_counts(stmt, ctx)?;

        // A join prepares its grouped blocks once it has laid out its rows
        let grouped_join =
            grouped_family && matches!(stmt.table_expr.as_deref(), Some(Expression::JoinSource(_)));
        let grouped = match grouped_family && !grouped_join {
            true => self.prepared_grouped(compiled, stmt, ctx)?,
            false => None,
        };

        // Execute the main query
        // The third return value indicates if LIMIT/OFFSET was already applied (by storage-level pushdown)
        // A pure UNION ALL without ORDER BY or DISTINCT needs LIMIT + OFFSET
        // rows at most from each branch, so that many bound the first
        // branch and the set operation; the whole is cut below
        let set_limit = if super::prepared_select::bounds_first_branch(stmt) {
            // A sum past i64 is no bound the branch can take
            limit
                .and_then(|l| l.checked_add(offset))
                .filter(|bound| i64::try_from(*bound).is_ok())
        } else {
            None
        };

        // ORDER BY, LIMIT and OFFSET belong to the whole set operation, so
        // the first branch runs without them, apart from that bound. With
        // no ORDER BY or OFFSET the statement's own LIMIT is that bound,
        // so the statement runs as it is, without a copy
        let branch_stmt;
        let branch = if stmt.set_operations.is_empty()
            || (stmt.order_by.is_empty()
                && stmt.offset.is_none()
                && (stmt.limit.is_none() || set_limit.is_some()))
        {
            stmt
        } else {
            branch_stmt = SelectStatement {
                order_by: Vec::new(),
                limit: set_limit.map(|l| {
                    Box::new(Expression::IntegerLiteral(IntegerLiteral {
                        token: dummy_token(&l.to_string(), TokenType::Integer),
                        value: l as i64,
                    }))
                }),
                offset: None,
                ..stmt.clone()
            };
            &branch_stmt
        };
        // A DISTINCT ON key the aggregation or window path computes rides along
        // as a hidden item, which the visible column count trims after
        let keyed_stmt;
        let keyed_classification;
        let written_items = branch.columns.len();
        let (branch, branch_classification) =
            match Self::with_distinct_on_items(branch, &classification) {
                Some(keyed) => {
                    keyed_stmt = keyed;
                    keyed_classification = get_classification(&keyed_stmt);
                    (&keyed_stmt, &keyed_classification)
                }
                None => (branch, &classification),
            };
        // The columns past the visible ones: the carried keys, and the ORDER BY
        // windows no item, a carried key included, computes
        let hidden_keys = branch.columns.len() - written_items;
        let hidden_windows = match branch_classification.has_window_functions {
            true => Self::hidden_order_by_windows(branch).len(),
            false => 0,
        };
        // A prepared statement knows how many columns it shows, a star included
        let mut prepared_visible = None;
        let mut distinct_applied = false;
        // The WHERE as the cache reads and keeps it, simplified by the
        // statement's start or here
        let simplified = match (semantic_stamp, stmt.where_clause.as_deref()) {
            (Some(_), Some(where_expr)) if ctx.semantic_miss(stmt).is_none() => {
                ExpressionSimplifier::new().try_simplify(where_expr)
            }
            _ => None,
        };
        // A statement of the family the start did not look up, a nested one,
        // reads the cache first, as the table scan does, unless its snapshot
        // keeps a point of its own, which the stamp may predate
        let cached = match (in_family, semantic_stamp, stmt.where_clause.as_deref()) {
            (true, Some((source, stamp)), Some(where_expr))
                if ctx.semantic_miss(stmt).is_none() && Self::reads_cacheable_rows(ctx) =>
            {
                let predicate = simplified.as_ref().unwrap_or(where_expr);
                let params = classification.where_has_parameters.then(|| ctx.params());
                // Filtered at once where a miss below reads ahead
                let whole = read_ahead.whole();
                self.semantic_source_answer(source, stmt, predicate, params, stamp, ctx, whole)?
            }
            _ => None,
        };
        let executed = if let Some(answer) = cached {
            answer
        } else if in_family {
            // DISTINCT reads every row before a LIMIT counts them; a set
            // operation's branch takes the bound its whole one allows
            let (limit, offset) = match (stmt.set_operations.is_empty(), stmt.distinct) {
                (false, _) => (set_limit, 0),
                (true, true) => (None, 0),
                (true, false) => (limit, offset),
            };
            // An answer kept for the cache is the WHERE's whole one, read
            // ahead up to the rows an entry keeps; the caller then skips the
            // OFFSET's rows
            let whole = read_ahead.whole();
            let offset = if whole && semantic_stamp.is_some() {
                0
            } else {
                offset
            };
            // Only the statement the caller runs itself skips an OFFSET's
            // rows as they come; a join's side it may stop reading early
            // reads an index's rows as they are asked for
            let skips = (
                offset,
                read_ahead == CacheReadAhead::Statement,
                read_ahead.first_rows(),
            );
            let (result, columns, applied, visible, layout, distinct) =
                self.execute_prepared_select((stmt, &classification), ctx, compiled, limit, skips)?;
            let result = match (semantic_stamp, stmt.where_clause.as_deref()) {
                (Some((source, stamp)), Some(where_expr))
                    if !distinct
                        && (whole
                            || (read_ahead == CacheReadAhead::SmallProbe
                                && self.small_probe_can_read_ahead(source, where_expr, stamp))) =>
                {
                    let limit = self.semantic_cache.max_rows();
                    match Self::semantic_read_ahead(result, limit, ctx.deadline_of_call())? {
                        // A longer answer is not kept, and comes as it is read
                        ReadAhead::Over(result) => result,
                        ReadAhead::Fits(rows) => {
                            let predicate = match ctx.semantic_miss(stmt) {
                                Some(miss) => miss.simplified.as_deref().unwrap_or(where_expr),
                                None => simplified.as_ref().unwrap_or(where_expr),
                            };
                            let table_name = &source.name.value_lower;
                            let params = classification.where_has_parameters.then(|| ctx.params());
                            self.semantic_write(
                                table_name,
                                &columns,
                                rows.rows(),
                                predicate,
                                params,
                                stamp,
                            );
                            let rows = ExecutorResult::with_arc_columns(columns.clone(), rows);
                            Box::new(rows.with_deadline(ctx.deadline_of_call()))
                        }
                    }
                }
                _ => result,
            };
            prepared_visible = Some(visible);
            distinct_applied = distinct;
            let shape = SelectShape {
                layout: layout.map(LaidOut::Shared),
                visible: None,
            };
            (result, columns, applied, Some(shape))
        } else if let Some(grouped) = grouped {
            self.execute_prepared_grouped(grouped, branch, ctx)?
        } else {
            self.execute_select_internal(branch, ctx, branch_classification, compiled)?
        };
        self.finish_select(
            (stmt, ctx, compiled),
            (executed, prepared_visible, distinct_applied),
            (limit, offset, set_limit),
            (written_items, hidden_keys, hidden_windows),
        )
    }

    /// `stmt`'s rows from what its executor gave, `executed`, with the
    /// output columns a prepared statement shows and whether it applied the
    /// DISTINCT: its DISTINCT, set operations, ORDER BY, DISTINCT ON and
    /// LIMIT, each unless the executor applied it, and only its own columns
    fn finish_select(
        &self,
        (stmt, ctx, compiled): (&SelectStatement, &ExecutionContext, Option<&NestedPlan>),
        (executed, prepared_visible, distinct_applied): (SelectOutput, Option<usize>, bool),
        (limit, offset, set_limit): (Option<usize>, usize, Option<usize>),
        (written_items, hidden_keys, hidden_windows): (usize, usize, usize),
    ) -> Result<Box<dyn QueryResult>> {
        let (mut result, columns, limit_offset_applied, shape) = executed;
        let SelectShape { layout, visible } = shape.unwrap_or_default();
        let prepared_visible = prepared_visible.or(visible);

        // Count expected SELECT columns (before any extra ORDER BY columns).
        // Beside a star the count is unknown: the layout says which columns
        // a SELECT item gives; without one, the only columns past the
        // visible ones are the window functions ORDER BY had computed for
        // it, so those are counted off the end
        let expected_columns =
            match prepared_visible.unwrap_or_else(|| self.count_select_columns(stmt)) {
                0 if stmt.set_operations.is_empty() && layout.is_some() => {
                    layout.as_deref().map_or(0, |l| l.shown(written_items))
                }
                0 if hidden_windows + hidden_keys > 0 => {
                    let hidden = hidden_windows + hidden_keys;
                    if hidden > 0 {
                        columns.len().saturating_sub(hidden)
                    } else {
                        0
                    }
                }
                counted => counted,
            };
        // Beside a star only the rows know the width an ORDER BY position
        // counts in: the columns before those appended for the sort
        if stmt.columns.iter().any(is_star_item) {
            let width = match expected_columns {
                0 => columns.len(),
                shown => shown,
            };
            if let Some(position) = crate::parser::scope::order_position_outside(stmt, Some(width))
            {
                return Err(Error::invalid_argument(
                    crate::parser::scope::order_position_message(position.value),
                ));
            }
        }

        // Apply DISTINCT (skip for DISTINCT ON — it's applied after ORDER BY)
        // When ORDER BY references columns not in SELECT, we add extra columns for sorting.
        // DISTINCT should only consider the original SELECT columns, not the extra ORDER BY columns.
        // A set operation's DISTINCT is its first SELECT's, so it comes first
        if stmt.distinct && stmt.distinct_on.is_empty() && !distinct_applied {
            if columns.len() > expected_columns && expected_columns > 0 {
                // Extra ORDER BY columns present - only hash SELECT columns for distinctness
                result = Box::new(DistinctResult::with_column_count(
                    result,
                    Some(expected_columns),
                ));
            } else {
                result = Box::new(DistinctResult::new(result));
            }
        }

        // Apply set operations (UNION, INTERSECT, EXCEPT)
        // Pass limit+offset to enable early termination for UNION ALL
        let mut limit_offset_applied = limit_offset_applied;
        if !stmt.set_operations.is_empty() {
            result = self.execute_set_operations(result, stmt, compiled, ctx, set_limit)?;

            // The set operation gathers LIMIT + OFFSET rows at most; the
            // OFFSET is skipped and the LIMIT cut below, on the whole
            limit_offset_applied = false;
        }

        // Apply ORDER BY (with TOP-N optimization if LIMIT is present)
        // Note: LIMIT/OFFSET was already evaluated earlier for set operations optimization
        // Skip ORDER BY if storage-level optimization already applied sorting + LIMIT/OFFSET
        // classification was already obtained at entry point and passed through
        // A DISTINCT ON key reads only where the first branch put its items,
        // which a set operation's rows keep
        let item_layout = layout.as_deref();
        // A name two of a set operation's columns carry is ambiguous, as in a derived table
        if !stmt.set_operations.is_empty() {
            // Beside a star over a join the count is unknown: every column is shown
            let shown = match expected_columns {
                0 => &columns[..],
                count => &columns[..count.min(columns.len())],
            };
            let reads = |c: &str, name: &str| {
                eq_folded(c, name)
                    || split_qualified(c).is_some_and(|(_, last)| eq_folded(last, name))
            };
            let mut twice = None;
            let registry = global_registry();
            for ob in &stmt.order_by {
                if set_operation_key_column(&ob.expression, stmt, registry).is_some() {
                    continue;
                }
                visit_column_refs(&ob.expression, &mut |column| {
                    if let Expression::Identifier(id) = column {
                        let named = shown.iter().filter(|c| reads(c, &id.value_lower));
                        if twice.is_none() && named.count() > 1 {
                            twice = Some(id);
                        }
                    }
                });
            }
            if let Some(id) = twice {
                return Err(ambiguous_column(&id.value));
            }
        }
        if !stmt.order_by.is_empty() && !limit_offset_applied {
            // A set operation's rows come from other branches too: there a
            // column stands for a sort key only when aliased or an aggregate,
            // as on main, and aggregates are not read inside keys
            let set_operation = !stmt.set_operations.is_empty();
            // The rows' layout names each column's source; a set operation's
            // rows are the branches' too, so there only output names stand
            let layout = layout.as_ref().filter(|_| !set_operation);
            // Mapped once: the correlated path below asks for every row
            let (mapped_columns, aggregate_slots) =
                self.order_by_columns(stmt, &columns, layout.map(|l| &**l), set_operation);

            // Check if any ORDER BY expression needs evaluation (not just column refs or position)
            let has_complex_order_by = mapped_columns.iter().any(Option::is_none);

            // If ORDER BY has complex expressions, evaluate them and sort by keys
            if has_complex_order_by {
                // Materialize current result if needed
                let mut rows = RowVec::new();
                let mut row_id_counter = 0i64;
                while result.next() {
                    rows.push((row_id_counter, result.take_row()));
                    row_id_counter += 1;
                }
                if let Some(err) = result.last_error() {
                    return Err(err);
                }

                // Create evaluator for ORDER BY expressions
                #[cfg(feature = "test-failpoints")]
                crate::executor::failpoints::general_path_reached(
                    crate::executor::failpoints::GeneralPath::OrderByEvaluator,
                );
                // What a sort expression reads from the row: an aggregate the
                // column computing it, a name the input column at the
                // position the layout gives it
                let mut sort_slots = aggregate_slots;
                if let Some(layout) = layout {
                    layout.sort_slots(stmt, &mut sort_slots)?;
                }
                let mut vm = ExprVM::new();

                // OPTIMIZATION: Instead of cloning rows and appending sort keys,
                // compute sort keys separately and use index-based sorting.
                // This avoids O(n * row_size) cloning overhead.
                let num_order_cols = stmt.order_by.len();

                let sort_keys: Vec<Vec<Value>> = {
                    // A key the projection already put in a column is read
                    // from it: the row no longer carries what it was
                    // computed from. The rest are compiled once, so per row
                    // only the VM runs (no row clone, no expression re-hash)
                    #[allow(clippy::type_complexity)]
                    let key_sources: Vec<(
                        Option<usize>,
                        Option<crate::expr::program::SharedProgram>,
                    )> = stmt
                        .order_by
                        .iter()
                        .zip(mapped_columns.iter())
                        .map(|(ob, mapped)| {
                            Ok(match *mapped {
                                Some(idx) => (Some(idx), None),
                                None => (
                                    None,
                                    // A set operation's rows are its branches', no groups
                                    Some(match set_operation {
                                        false => super::aggregation::compile_over_groups(
                                            &ob.expression,
                                            (stmt, &columns),
                                            global_registry(),
                                            &sort_slots,
                                            false,
                                            Some(ctx.params()),
                                        ),
                                        true => super::aggregation::compile_over_slots(
                                            &ob.expression,
                                            &columns,
                                            global_registry(),
                                            Some(&sort_slots),
                                            false,
                                            Some(ctx.params()),
                                        ),
                                    }?),
                                ),
                            })
                        })
                        .collect::<Result<_>>()?;
                    rows.iter()
                        .map(|(_, row)| {
                            ctx.charge(DeadlineSite::Sort, 1)?;
                            key_sources
                                .iter()
                                .map(|source| match source {
                                    (Some(idx), _) => Ok(row
                                        .get(*idx)
                                        .cloned()
                                        .unwrap_or_else(Value::null_unknown)),
                                    (None, Some(p)) => {
                                        vm.execute(p, &super::aggregation::slot_context(row, ctx))
                                    }
                                    (None, None) => Ok(Value::null_unknown()),
                                })
                                .collect::<Result<Vec<Value>>>()
                        })
                        .collect::<Result<_>>()?
                };

                // Create indices and sort them based on sort_keys
                let mut indices: Vec<usize> = (0..rows.len()).collect();
                ctx.charge(DeadlineSite::Sort, indices.len())?;

                // Top-K: with LIMIT (and no DISTINCT ON, which dedups after
                // the sort), select the needed prefix in O(n) and sort only
                // that, instead of sorting all n rows
                let top_k = if stmt.distinct_on.is_empty() {
                    limit
                        .map(|l| l.saturating_add(offset))
                        .filter(|&k| k > 0 && k < indices.len())
                } else {
                    None
                };
                // A tie keeps the order the rows came in: the indices'
                // until a selection moves them, then by their value
                let by_keys = |&a_idx: &usize, &b_idx: &usize| {
                    Self::compare_by_sort_keys_impl(
                        &sort_keys[a_idx],
                        &sort_keys[b_idx],
                        &stmt.order_by,
                        num_order_cols,
                    )
                };
                let tied = |a: &usize, b: &usize| by_keys(a, b).then(a.cmp(b));
                match top_k {
                    Some(k) => {
                        indices.select_nth_unstable_by(k - 1, tied);
                        indices.truncate(k);
                        indices.sort_unstable_by(tied);
                    }
                    None => indices.sort_by(by_keys),
                }
                // A sort runs to its end; a deadline it outlasted fails it after
                ctx.check_deadline()?;

                // Reorder rows using sorted indices
                // OPTIMIZATION: For LIMIT queries without DISTINCT ON, only collect needed rows
                // For full results, use in-place cycle-based permutation
                // When DISTINCT ON is active, skip early LIMIT (applied after dedup)
                let has_distinct_on = !stmt.distinct_on.is_empty();
                let final_rows: RowVec = if (limit.is_some() || offset > 0) && !has_distinct_on {
                    OrderLimitPath::ComputedKeys.taken();
                    // With LIMIT/OFFSET: Only collect the rows we actually need
                    let take_count = limit.unwrap_or(usize::MAX);
                    indices
                        .into_iter()
                        .skip(offset)
                        .take(take_count)
                        .enumerate()
                        .map(|(new_idx, i)| (new_idx as i64, std::mem::take(&mut rows[i].1)))
                        .collect()
                } else {
                    // No LIMIT or DISTINCT ON active: Use in-place cycle-based permutation
                    let n = rows.len();
                    for start in 0..n {
                        // Skip if already in correct position or already processed
                        if indices[start] == start || indices[start] == usize::MAX {
                            continue;
                        }

                        // Follow the cycle
                        let mut current = start;
                        loop {
                            let target = indices[current];
                            if target == start {
                                // Cycle complete
                                indices[current] = usize::MAX; // Mark as processed
                                break;
                            }
                            rows.swap(current, target);
                            indices[current] = usize::MAX; // Mark as processed
                            current = target;
                        }
                    }
                    rows
                };

                // Project to expected columns if needed
                // When DISTINCT ON is active, keep extra columns until after dedup
                let mut result_rows = final_rows;
                let needs_extra_col_removal =
                    columns.len() > expected_columns && expected_columns > 0;
                if needs_extra_col_removal && !has_distinct_on {
                    for (_, row) in result_rows.iter_mut() {
                        row.truncate(expected_columns);
                    }
                }

                // Use original column names if expected_columns matches
                let output_columns = if needs_extra_col_removal && !has_distinct_on {
                    CompactArc::new(columns[..expected_columns].to_vec())
                } else {
                    CompactArc::clone(&columns)
                };
                let mut result: Box<dyn QueryResult> = Box::new(ExecutorResult::with_arc_columns(
                    CompactArc::clone(&output_columns),
                    result_rows,
                ));

                // Apply DISTINCT ON if active
                if has_distinct_on {
                    result = self.distinct_on_result(stmt, result, item_layout, ctx)?;

                    // Remove extra columns after DISTINCT ON dedup
                    if needs_extra_col_removal {
                        result = Box::new(ProjectedResult::new(result, expected_columns));
                    }

                    // Apply LIMIT/OFFSET after DISTINCT ON
                    if limit.is_some() || offset > 0 {
                        result = Box::new(LimitedResult::new(result, limit, offset));
                    }
                }

                return Ok(result);
            }

            // Pre-compute column indices to avoid string comparisons during sort
            // OPTIMIZATION: Use eq_ignore_ascii_case to avoid allocations
            // Tuple: (col_idx, ascending, nulls_first)
            let order_specs: Vec<(Option<usize>, bool, Option<bool>)> = stmt
                .order_by
                .iter()
                .zip(mapped_columns.iter())
                .map(|(ob, mapped)| (*mapped, ob.ascending, ob.nulls_first))
                .collect();

            // TOP-N OPTIMIZATION: Use bounded heap when LIMIT is present
            // This is O(n log k) instead of O(n log n), where k = limit
            // Skip when DISTINCT ON is active: DISTINCT ON must happen between ORDER BY and LIMIT
            if let Some(lim) = limit
                && stmt.distinct_on.is_empty()
            {
                // Use TopNResult for ORDER BY + LIMIT (5-50x faster for large datasets)
                result = Box::new(TopNResult::new(
                    result,
                    move |a, b| Self::compare_rows_with_indices(a, b, &order_specs),
                    lim,
                    offset,
                    ctx.deadline_of_call(),
                )?);

                OrderLimitPath::TopN.taken();
                if columns.len() > expected_columns && expected_columns > 0 {
                    // Remove extra ORDER BY columns if needed
                    result = Box::new(ProjectedResult::new(result, expected_columns));
                }

                // LIMIT/OFFSET already applied by TopNResult
                return Ok(result);
            }
            // DISTINCT ON with LIMIT: fall through to full sort
            // (DISTINCT ON is applied after ORDER BY, LIMIT after DISTINCT ON)
            {
                // No LIMIT - use full sort
                // OPTIMIZATION: Try radix sort for integer columns (O(n) vs O(n log n))
                // Build RadixOrderSpec only if all columns have valid indices
                let radix_specs: Vec<RadixOrderSpec> = order_specs
                    .iter()
                    .filter_map(|(col_idx, ascending, nulls_first)| {
                        col_idx.map(|idx| RadixOrderSpec {
                            col_idx: idx,
                            ascending: *ascending,
                            nulls_first: *nulls_first,
                        })
                    })
                    .collect();

                // Use radix sort if all columns have valid indices
                if radix_specs.len() == order_specs.len() {
                    // All columns have valid indices - try radix sort
                    result = Box::new(OrderedResult::new_radix(
                        result,
                        &radix_specs,
                        move |a, b| Self::compare_rows_with_indices(a, b, &order_specs),
                        ctx.deadline_of_call(),
                    )?);
                } else {
                    // Some columns missing - use comparison sort
                    result = Box::new(OrderedResult::new(
                        result,
                        move |a, b| Self::compare_rows_with_indices(a, b, &order_specs),
                        ctx.deadline_of_call(),
                    )?);
                }
            }
        }

        // Apply DISTINCT ON before removing extra columns, so keys can reference
        // columns not in SELECT (they may be among the extra ORDER BY columns or
        // the full source columns).
        if !stmt.distinct_on.is_empty() {
            result = self.distinct_on_result(stmt, result, item_layout, ctx)?;
        }

        // Remove extra ORDER BY columns that were added for sorting
        // This happens when ORDER BY references columns not in SELECT
        if columns.len() > expected_columns && expected_columns > 0 {
            result = Box::new(ProjectedResult::new(result, expected_columns));
        }

        // Apply LIMIT/OFFSET (only if not already applied by TopNResult or storage-level pushdown)
        if !limit_offset_applied && (limit.is_some() || offset > 0) {
            result = Box::new(LimitedResult::new(result, limit, offset));
        }

        Ok(result)
    }

    /// Count the number of columns in the SELECT clause
    pub(crate) fn count_select_columns(&self, stmt: &SelectStatement) -> usize {
        // Check for SELECT * or SELECT t.* anywhere in the select list
        // If there's any Star or QualifiedStar, we can't determine the exact count
        // without knowing the table columns, so return 0 to disable projection truncation
        for col in &stmt.columns {
            if matches!(col, Expression::Star(_) | Expression::QualifiedStar(_)) {
                return 0; // Don't project - star expansion makes count unknown
            }
        }
        stmt.columns.len()
    }

    /// Execute the core SELECT logic
    /// Returns (result, columns, limit_offset_applied)
    /// The third value indicates if LIMIT/OFFSET was already applied at the storage level
    pub(crate) fn execute_select_internal(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        classification: &std::sync::Arc<QueryClassification>,
        compiled: Option<&NestedPlan>,
    ) -> SelectResult {
        // Get table source
        let table_expr = match &stmt.table_expr {
            Some(expr) => expr.as_ref(),
            None => {
                // SELECT without FROM (e.g., SELECT 1+1)
                return self.execute_expression_select(stmt, ctx, classification);
            }
        };

        // A statement over one source runs on its plan
        match table_expr {
            Expression::JoinSource(join_source) => {
                let slot = compiled.map(NestedPlan::slot);
                self.execute_join_source(
                    join_source,
                    stmt,
                    ctx,
                    classification,
                    slot,
                    Default::default(),
                )
            }
            _ => Err(Error::internal(
                "a statement over one source ran without its plan",
            )),
        }
    }

    /// LIMIT + OFFSET of a positive LIMIT, for fetch paths that stop early and
    /// leave OFFSET to be applied afterwards; None when either is not a count,
    /// which the general path reports
    pub(crate) fn fetch_limit(stmt: &SelectStatement, ctx: &ExecutionContext) -> Option<usize> {
        let counts = row_counts(stmt, ctx).ok()?;
        let limit = counts.limit.filter(|limit| *limit > 0)?;
        Some(limit.saturating_add(counts.offset))
    }

    /// Execute SELECT without FROM (expressions only)
    fn execute_expression_select(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        classification: &std::sync::Arc<QueryClassification>,
    ) -> SelectResult {
        // classification is passed from caller to avoid redundant cache lookups

        // The one row without columns, unless the WHERE keeps it out
        let mut passes = true;
        if let Some(where_clause) = &stmt.where_clause {
            let where_result = super::expression::evaluate_once(where_clause, Some(ctx))?;
            passes = ExprVM::passes(&where_result)?;
        }

        // Aggregates and windows read the row the WHERE passed, as in
        // SELECT SUM(3+5); over none, an aggregate still answers one row
        if classification.has_aggregation || classification.has_window_functions {
            let mut rows = RowVec::new();
            if passes {
                rows.push((0, Row::from_values(vec![])));
            }
            return self.grouped_select(stmt, ctx, classification, rows, &[], None, None);
        }
        if !passes {
            // Still need to determine column names for the schema
            let columns = CompactArc::new(stmt.columns.iter().map(item_name).collect());
            let result =
                ExecutorResult::with_arc_columns(CompactArc::clone(&columns), RowVec::new());
            let shape = SelectShape::laid_out(Self::result_layout(stmt, &[], None, &columns));
            return Ok((Box::new(result), columns, false, shape));
        }

        let mut columns = Vec::new();
        let mut values = Vec::new();

        for col_expr in &stmt.columns {
            columns.push(item_name(col_expr));
            values.push(super::expression::evaluate_once(col_expr, Some(ctx))?);
        }

        let row = Row::from_values(values);
        let columns = CompactArc::new(columns);
        let mut rows = RowVec::with_capacity(1);
        rows.push((0, row));
        let result = ExecutorResult::with_arc_columns(CompactArc::clone(&columns), rows);

        let shape = SelectShape::laid_out(Self::result_layout(stmt, &[], None, &columns));
        Ok((Box::new(result), columns, false, shape))
    }

    /// One transaction for every read of a statement. Under the statement's
    /// view its reads already keep one point, so the view stands in for a
    /// snapshot isolation that is asked for
    pub(in crate::executor) fn new_statement_snapshot(
        &self,
        isolation: crate::core::IsolationLevel,
        view: Option<&crate::storage::mvcc::registry::StatementView>,
    ) -> Result<StatementSnapshot> {
        let isolation = if view.is_some() {
            crate::core::IsolationLevel::ReadCommitted
        } else {
            isolation
        };
        StatementSnapshot::for_reads(&self.engine, isolation, view.cloned())
    }

    /// Execute an expression statement (SELECT 1+1)
    pub(crate) fn execute_expression_stmt(
        &self,
        stmt: &ExpressionStatement,
        ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        let value = super::expression::evaluate_once(&stmt.expression, Some(ctx))?;
        let columns = vec!["result".to_string()];
        let mut rows = RowVec::with_capacity(1);
        rows.push((0, Row::from_values(vec![value])));

        Ok(Box::new(ExecutorResult::new(columns, rows)))
    }
}
