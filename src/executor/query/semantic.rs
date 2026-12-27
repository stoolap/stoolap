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

use crate::common::deadline::{Deadline, DeadlineSite};
use crate::common::CompactArc;
use crate::core::{Result, Row, RowVec, Schema, Value};
use crate::executor::context::{ExecutionContext, SemanticMiss};
use crate::executor::result::{NarrowedResult, PrefixedResult};
use crate::executor::Executor;
use crate::optimizer::ExpressionSimplifier;
use crate::parser::ast::*;
use crate::parser::reads::expression_contains_aggregate;
use crate::planner::QueryClassification;
use crate::storage::traits::result::ExecutorResult;
use crate::storage::traits::{Engine, QueryResult};

use super::layout::SelectShape;
use super::SelectOutput;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum CacheReadAhead {
    Off,
    Whole,
    SmallProbe,
    /// Whole, and the statement the caller runs itself, whose OFFSET skips
    /// its rows as they come
    Statement,
    /// Off, for a side a join with a limit may stop reading early
    FirstRows,
}

impl CacheReadAhead {
    pub(crate) fn for_consumer(whole: bool) -> Self {
        if whole {
            Self::Whole
        } else {
            Self::Off
        }
    }

    pub(crate) fn whole(self) -> bool {
        matches!(self, Self::Whole | Self::Statement)
    }

    /// Whether the reader is a join side the join may stop reading early
    pub(crate) fn first_rows(self) -> bool {
        matches!(self, Self::FirstRows | Self::SmallProbe)
    }
}

/// A semantic cache answer and its output columns
type CachedAnswer = (Box<dyn QueryResult>, CompactArc<Vec<String>>);

/// What a semantic cache lookup before a statement's view came to
pub(crate) enum EarlySemantic {
    /// The statement's whole answer
    Hit(Box<dyn QueryResult>),
    /// A miss, which the statement's scan takes over
    Miss(SemanticMiss),
    /// Not a statement the lookup can answer alone
    NotTried,
}

/// An answer read ahead for the semantic cache
pub(crate) enum ReadAhead {
    /// The whole answer, within the cache's rows per entry
    Fits(RowVec),
    /// A longer answer: the rows read, then the rest of the same result
    Over(Box<dyn QueryResult>),
}

impl Executor {
    /// The semantic cache answer to a read committed autocommit `SELECT *`
    /// over one base table, looked up before the statement takes its view.
    /// Only a statement nothing completes or reshapes after its scan is tried
    pub(crate) fn semantic_cache_before_view(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        classification: &QueryClassification,
    ) -> Result<EarlySemantic> {
        let source = match stmt.table_expr.as_deref() {
            Some(Expression::TableSource(source)) => source,
            _ => return Ok(EarlySemantic::NotTried),
        };
        let Some(where_expr) = stmt.where_clause.as_deref() else {
            return Ok(EarlySemantic::NotTried);
        };
        let table_name = source.name.value_lower.as_str();
        if !Self::semantic_source(
            ctx,
            table_name,
            source.as_of.as_ref(),
            classification.is_select_star,
            || classification.semantic_cacheable(ctx.literal_params()),
        ) || classification.has_offset
            || classification.has_cte
            || classification.has_set_operations
            || classification.has_having
            || classification.has_distinct_on
            || ctx.statement_view().is_some()
            || ctx.statement_snapshot().is_some()
            || ctx.query_depth > 0
            || expression_contains_aggregate(where_expr)
            || self.isolation_level() != crate::core::IsolationLevel::ReadCommitted
        {
            return Ok(EarlySemantic::NotTried);
        }
        // The one entry that runs before the name is resolved to a table:
        // the others reach the cache only by a base table's read
        if self.engine.get_view_lowercase(table_name)?.is_some() {
            return Ok(EarlySemantic::NotTried);
        }
        ctx.check_deadline()?;
        let Some(statement) = std::num::NonZeroUsize::new(stmt as *const _ as usize) else {
            return Ok(EarlySemantic::NotTried);
        };
        let miss = SemanticMiss {
            statement,
            simplified: ExpressionSimplifier::new()
                .try_simplify(where_expr)
                .map(Arc::new),
        };
        let Some((stamp, schema)) =
            self.semantic_cache_stamp(table_name, None, |store| store.schema())
        else {
            return Ok(EarlySemantic::Miss(miss));
        };
        // Its entries hold whole rows, a hidden column no star shows with them
        if schema.is_versioned() {
            return Ok(EarlySemantic::NotTried);
        }
        let alias = source
            .alias
            .as_ref()
            .map_or(table_name, |alias| alias.value_lower.as_str());
        let predicate = miss.simplified.as_deref().unwrap_or(where_expr);
        let params = classification.where_has_parameters.then(|| ctx.params());
        let output_columns = || {
            CompactArc::new(self.get_output_column_names(
                &stmt.columns,
                schema.column_names_owned(),
                Some(alias),
            ))
        };
        // A statement's own read, which a miss reads ahead
        match self.semantic_cache_answer(
            table_name,
            (&schema, alias),
            predicate,
            params,
            stamp,
            (ctx.deadline_of_call(), true),
            output_columns,
        )? {
            Some((result, _)) => Ok(EarlySemantic::Hit(result)),
            None => Ok(EarlySemantic::Miss(miss)),
        }
    }

    /// Whether the semantic cache answers, and keeps, a read of base table
    /// `table`'s rows: no AS OF point, whole rows asked for (`whole_rows`:
    /// a statement's SELECT *, or a join side with no condition, LIMIT or
    /// OFFSET of its own; the join checks the columns its scan reads once
    /// the table is open), by reads no older than a stamp taken before them, as
    /// a cached subquery's are, and by a filter the cache's rule takes,
    /// asked only once the cheaper checks pass; a CTE of the same name is
    /// not the table the stamp names. Each entry to the cache asks this one
    /// decision
    pub(crate) fn semantic_source(
        ctx: &ExecutionContext,
        table: &str,
        as_of: Option<&AsOfClause>,
        whole_rows: bool,
        filter: impl FnOnce() -> bool,
    ) -> bool {
        whole_rows
            && as_of.is_none()
            && Self::reads_cacheable_rows(ctx)
            && filter()
            && !ctx.has_cte_by_lower(table)
    }

    /// The stamp a semantic cache entry of `table_name` is written under,
    /// taken before the rows it keeps are read, so an entry is never older
    /// than its stamp; None while the cache cannot take one
    pub(crate) fn semantic_write_stamp(
        &self,
        table_name: &str,
        ctx: &ExecutionContext,
    ) -> Option<super::semantic_cache::CacheStamp> {
        self.semantic_cache_stamp(table_name, ctx.statement_view(), |_| ())
            .map(|(stamp, ())| stamp)
    }

    pub(super) fn small_probe_can_read_ahead(
        &self,
        source: &SimpleTableSource,
        predicate: &Expression,
        stamp: super::semantic_cache::CacheStamp,
    ) -> bool {
        let table = &source.name.value_lower;
        // This bounds speculative work on a partial read, not cache admission.
        if self
            .engine
            .row_count_hint(table)
            .is_none_or(|rows| rows > self.semantic_cache.max_rows())
        {
            return false;
        }
        let scope = source.alias.as_ref().unwrap_or(&source.name);
        self.engine.get_table_schema(table).is_ok_and(|schema| {
            self.engine.schema_epoch() == stamp.schema
                && super::derived_merge::typed_filter_cannot_fail(predicate, &schema, &|name| {
                    name.value_lower == scope.value_lower
                })
        })
    }

    /// Keeps `rows`, the answer over the columns `columns` of `table_name`
    /// to a WHERE the cache's lookup reads as `predicate`, under `stamp`;
    /// `params` are the values of a predicate holding parameters
    pub(crate) fn semantic_write<'r>(
        &self,
        table_name: &str,
        columns: &CompactArc<Vec<String>>,
        rows: impl Iterator<Item = &'r Row>,
        predicate: &Expression,
        params: Option<&[Value]>,
        stamp: super::semantic_cache::CacheStamp,
    ) {
        let predicate = match params {
            Some(params) => match super::prepared_select::parameters_as_literals(predicate, params)
            {
                Some(bound) => bound,
                None => return,
            },
            None => predicate.clone(),
        };
        self.semantic_cache.insert(
            table_name,
            CompactArc::clone(columns),
            rows.cloned().collect(),
            Some(predicate),
            stamp,
        );
    }

    /// The cached answer to `stmt`, a SELECT * of `source` filtered by
    /// `where_expr`, shaped as the table scan shapes the answers it takes
    /// from the cache; None on a miss. `whole`: its reader reads every row,
    /// as [`Self::semantic_cache_answer`] takes it
    #[allow(clippy::too_many_arguments)]
    pub(super) fn semantic_source_answer(
        &self,
        source: &SimpleTableSource,
        stmt: &SelectStatement,
        where_expr: &Expression,
        params: Option<&[Value]>,
        stamp: super::semantic_cache::CacheStamp,
        ctx: &ExecutionContext,
        whole: bool,
    ) -> Result<Option<SelectOutput>> {
        let table_name = &source.name.value_lower;
        let table = self.prepared_table(table_name, ctx, None)?;
        let all_columns = table.schema().column_names_arc();
        let alias = source.alias.as_ref().map_or(table_name, |a| &a.value_lower);
        let output_columns = || {
            CompactArc::new(self.get_output_column_names(&stmt.columns, &all_columns, Some(alias)))
        };
        let Some((result, columns)) = self.semantic_cache_answer(
            table_name,
            (table.schema(), alias),
            where_expr,
            params,
            stamp,
            (ctx.deadline_of_call(), whole),
            output_columns,
        )?
        else {
            return Ok(None);
        };
        let shape = SelectShape::laid_out(Self::shared_result_layout(
            stmt,
            &all_columns,
            Some(alias),
            &columns,
        ));
        Ok(Some((result, columns, false, shape)))
    }

    /// The cached rows of `table_name` over `schema` whose WHERE the
    /// cache reads as `where_expr`, shown under `output_columns`; `params`
    /// are the values of one holding parameters, which the cache reads as
    /// the literals they are written as; the rows are charged to `deadline`
    /// as they are given. A wider answer is filtered as it is read, unless
    /// `whole`: a reader of every row, which a miss reads ahead, is told of
    /// the filter's error before the answer returns, as the miss tells it
    #[allow(clippy::too_many_arguments)]
    pub(in crate::executor) fn semantic_cache_answer(
        &self,
        table_name: &str,
        (schema, alias): (&Schema, &str),
        where_expr: &Expression,
        params: Option<&[Value]>,
        stamp: super::semantic_cache::CacheStamp,
        (deadline, whole): (Deadline, bool),
        output_columns: impl FnOnce() -> CompactArc<Vec<String>>,
    ) -> Result<Option<CachedAnswer>> {
        use super::semantic_cache::CacheLookupResult;
        if self.engine.schema_epoch() != stamp.schema {
            return Ok(None);
        }
        let all_columns = schema.column_names_owned();
        let bound;
        let where_expr = match params {
            Some(params) => {
                match super::prepared_select::parameters_as_literals(where_expr, params) {
                    Some(expr) => {
                        bound = expr;
                        &bound
                    }
                    None => return Ok(None),
                }
            }
            None => where_expr,
        };
        match self
            .semantic_cache
            .lookup(table_name, all_columns, Some(where_expr), stamp)
        {
            CacheLookupResult::ExactHit(rows) => {
                // Zero-copy sharing of the cached rows
                let columns = output_columns();
                let result =
                    ExecutorResult::with_arc_columns_shared_rows(CompactArc::clone(&columns), rows);
                Ok(Some((Box::new(result.with_deadline(deadline)), columns)))
            }
            CacheLookupResult::SubsumptionHit { rows, filter, .. } => {
                // Judged as read, so a reader that stops early judges no
                // row past its last; a reader of every row, at once
                let filter = super::prepared_select::narrowing_filter(&filter, schema, alias)?;
                let columns = output_columns();
                let result =
                    NarrowedResult::new(CompactArc::clone(&columns), rows, filter, deadline);
                let result = match whole {
                    true => result.judged()?,
                    false => result,
                };
                Ok(Some((Box::new(result), columns)))
            }
            CacheLookupResult::Miss => Ok(None),
        }
    }

    /// `result`'s rows when it ends within `limit` of them, so the semantic
    /// cache may keep them; past that, the rows read and then the rest of
    /// the same result. Each row read is charged to `deadline`, and an error
    /// within the rows read is returned here
    pub(crate) fn semantic_read_ahead(
        mut result: Box<dyn QueryResult>,
        limit: usize,
        deadline: Deadline,
    ) -> Result<ReadAhead> {
        let estimate = result.estimated_count();
        let capacity = estimate.unwrap_or(0).min(limit + 1);
        let mut rows = RowVec::with_capacity(capacity);
        let mut row_id = 0i64;
        while result.next() {
            deadline.charge(DeadlineSite::Result, 1)?;
            rows.push((row_id, result.take_row()));
            row_id += 1;
            if rows.len() > limit {
                let result = PrefixedResult::new(rows, result, estimate, deadline);
                return Ok(ReadAhead::Over(Box::new(result)));
            }
        }
        if let Some(err) = result.last_error() {
            return Err(err);
        }
        Ok(ReadAhead::Fits(rows))
    }
}
