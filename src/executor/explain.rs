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

//! EXPLAIN statement execution
//!
//! This module handles EXPLAIN and EXPLAIN ANALYZE query plan output,
//! showing the execution strategy and cost estimates for SQL statements.

use crate::common::SmartString;
use crate::core::{Result, Row, RowVec, Value};
use crate::expr::subquery::has_subqueries;
use crate::parser::ast::*;
use crate::planner::join::{pair_method, PairMethod};
use crate::planner::ScanChoice;
use crate::storage::traits::transaction::{StatementTable, TableUse};
use crate::storage::traits::{QueryResult, ScanPlan};
use std::sync::Weak;

use super::context::ExecutionContext;
use super::join_order::JoinOrder;
use super::operators::index_nested_loop::IndexLookupStrategy;
use super::planned_dml::DmlStatement;
use super::planned_join::pick_index_join_side;
use super::prepared_join::JoinSides;
use super::prepared_select::{
    explain_crossing_parts, explain_held_blocks, returning_values, OutOfFamily,
};
use super::pushdown;
use super::query::{split_join_where, CteNames, JoinIndexUse, SplitSide};
use super::query_cache::NestedPlan;
use super::query_classification::get_classification;
use super::utils::{get_table_alias_from_expr, join_keys};
use super::Executor;
use crate::storage::traits::result::ExecutorResult;

impl Executor {
    /// Execute EXPLAIN statement - shows query plan; EXPLAIN ANALYZE runs
    /// its statement under the plan `plan` holds for it
    pub(crate) fn execute_explain(
        &self,
        stmt: &ExplainStatement,
        ctx: &ExecutionContext,
        plan: Option<&NestedPlan>,
    ) -> Result<Box<dyn QueryResult>> {
        let mut plan_lines: Vec<String>;

        // For SELECT statements with CTEs, try to get the inlined version for accurate EXPLAIN
        // and a FROM subquery merged as a run merges it
        let inlined_statement: Option<Box<Statement>> =
            if let Statement::Select(select) = &*stmt.statement {
                let inlined = (select.with.as_ref())
                    .and_then(|with_clause| self.try_inline_ctes(select, with_clause));
                let merged = self.merge_derived(inlined.as_ref().unwrap_or(select), ctx);
                merged
                    .or(inlined)
                    .map(|statement| Box::new(Statement::Select(statement)))
            } else {
                None
            };

        // Use inlined statement if available, otherwise original
        let explain_stmt = inlined_statement.as_ref().unwrap_or(&stmt.statement);
        // A run of INNER joins is explained in the order the plan `ran` ran
        // it in, or the order a run would take now
        let order_of = |ran: Option<&NestedPlan>| match &**explain_stmt {
            Statement::Select(select) => (ran
                .and_then(|ran| super::join_order::taken_join_order(select, ctx, ran)))
            .unwrap_or_else(|| self.reorder_joins(select, CteNames::Context(ctx))),
            _ => None,
        };
        let note_order = |lines: &mut Vec<String>, ordered: &Option<JoinOrder>| {
            let Some(order) = ordered else {
                return;
            };
            let at = lines.iter().position(|line| line.starts_with("SELECT"));
            let line = format!(
                "  Join order: {} (written {})",
                order.chosen.join(", "),
                order.written.join(", ")
            );
            lines.insert(at.map_or(0, |at| at + 1), line);
        };
        let ordered_statement = |ordered: &Option<JoinOrder>| {
            (ordered.as_ref()).map(|o| Box::new(Statement::Select(o.stmt.clone())))
        };
        // The plan EXPLAIN prints, joined in the order `ordered` names
        let plan_of = |ordered: &Option<JoinOrder>| {
            let reordered = ordered_statement(ordered);
            let explain_stmt = reordered.as_ref().unwrap_or(explain_stmt);
            let planned = match &**explain_stmt {
                Statement::Select(select) => self.explain_plan(select, ctx),
                Statement::Update(update) => self.explain_dml(DmlStatement::Update(update)),
                Statement::Delete(delete) => self.explain_dml(DmlStatement::Delete(delete)),
                _ => None,
            };
            let mut lines = planned.unwrap_or_else(|| {
                let mut lines = Vec::new();
                self.explain_statement(explain_stmt, &mut lines, 0, ctx);
                lines
            });
            note_order(&mut lines, ordered);
            lines
        };

        if stmt.analyze {
            // EXPLAIN ANALYZE: Execute the query and collect statistics
            let start = crate::common::time_compat::Instant::now();
            let holds = super::statement_holds_as_of(&stmt.statement);
            let ctx = std::borrow::Cow::Borrowed(ctx);
            let ctx =
                (self.with_statement_cut(&stmt.statement, ctx, holds, || self.active_txn_id()))?;
            let trace = crate::common::path_trace::Trace::open();
            let mut result = self.execute_statement_inner(
                &stmt.statement,
                ctx,
                self.active_txn_id(),
                None,
                plan.and_then(NestedPlan::source),
            )?;

            // The rows it returned, else the rows a write affected
            let mut row_count = 0usize;
            while result.next() {
                row_count += 1;
            }
            if let Some(err) = result.last_error() {
                return Err(err);
            }
            if row_count == 0 {
                row_count = result.rows_affected().max(0) as usize;
            }
            let duration = start.elapsed();
            let paths = trace.paths();
            drop(trace);

            // Format duration nicely
            let time_str = if duration.as_secs() > 0 {
                format!("{:.2}s", duration.as_secs_f64())
            } else if duration.as_millis() > 0 {
                format!(
                    "{:.2}ms",
                    duration.as_millis() as f64 + (duration.as_micros() % 1000) as f64 / 1000.0
                )
            } else {
                format!("{:.2}µs", duration.as_micros() as f64)
            };

            // A SELECT run as a parsed tree, an INSERT's or a CREATE TABLE's
            // included, held the plan its structure keys
            let statement_plan = match &*stmt.statement {
                Statement::Select(select) if plan.is_none() => {
                    self.query_cache.statement_plan(select)
                }
                Statement::Insert(insert) if plan.is_none() => insert
                    .select
                    .as_ref()
                    .and_then(|select| self.query_cache.statement_plan(select)),
                Statement::CreateTable(create) if plan.is_none() => create
                    .as_select
                    .as_ref()
                    .and_then(|select| self.query_cache.statement_plan(select)),
                _ => None,
            };
            let ran = plan
                .and_then(NestedPlan::source)
                .or(statement_plan.as_deref());
            plan_lines = plan_of(&order_of(ran));
            if let Some(top) = plan_lines.first_mut() {
                top.push_str(&format!(" (actual time={time_str}, rows={row_count})"));
            }
            // The subqueries as the plan the run held prepared and ran them
            if let Some(ran) = ran {
                splice_held_blocks(&mut plan_lines, explain_held_blocks(ran, 0));
            }
            if !paths.is_empty() {
                plan_lines.push(format!("Paths: {}", paths.join(", ")));
            }
        } else {
            plan_lines = plan_of(&order_of(None));
        }

        let columns = vec!["plan".to_string()];
        let rows: RowVec = plan_lines
            .into_iter()
            .enumerate()
            .map(|(i, line)| {
                (
                    i as i64,
                    Row::from_values(vec![Value::Text(SmartString::from_string(line))]),
                )
            })
            .collect();
        Ok(Box::new(ExecutorResult::new(columns, rows)))
    }

    /// The table `name` names and the index plan the rule decides for the
    /// part of `where_clause` the storage layer takes, with `ctx`'s
    /// parameters bound as a run binds them; None when the table cannot be read
    fn table_read(
        &self,
        name: &str,
        where_clause: Option<&Expression>,
        ctx: &ExecutionContext,
    ) -> Option<(String, ScanChoice)> {
        let tx = self.begin_transaction().ok()?;
        let table = tx.get_read_table_at(name, None, TableUse::Read).ok()?;
        let storage_expr =
            where_clause.and_then(|w| pushdown::try_pushdown(w, table.schema(), Some(ctx)).0);
        let choice = match storage_expr.as_deref().and_then(|e| table.index_plan(e)) {
            Some(plan) => ScanChoice::Index(plan, Weak::new()),
            None => ScanChoice::Seq,
        };
        Some((table.schema().table_name.clone(), choice))
    }

    /// The rows an UPDATE or DELETE reads, shown as a SELECT of its WHERE
    /// shows its read: the read a run of the prepared family decides, else
    /// the index the rule decides, else the scan
    fn explain_write_read(
        &self,
        stmt: DmlStatement<'_>,
        prefix: &str,
        lines: &mut Vec<String>,
        ctx: &ExecutionContext,
    ) {
        let (table, scope, where_clause, others): (_, _, _, Vec<&Expression>) = match stmt {
            DmlStatement::Update(update) => (
                &update.table_name.value,
                (update.table_name.value_lower.as_str(), update.with.as_ref()),
                update.where_clause.as_deref(),
                (update.updates.values())
                    .chain(returning_values(&update.returning))
                    .collect(),
            ),
            DmlStatement::Delete(delete) => (
                &delete.table_name.value,
                (
                    (delete.alias.as_ref()).map_or(delete.table_name.value_lower.as_str(), |a| {
                        a.value_lower.as_str()
                    }),
                    delete.with.as_ref(),
                ),
                delete.where_clause.as_deref(),
                returning_values(&delete.returning).collect(),
            ),
        };
        let (scope, with) = scope;
        let prepared =
            where_clause.and_then(|w| self.prepared_dml_read(ctx, (table, scope, with), w, others));
        let (table, choice) = match prepared {
            Some((table, Some(choice))) => (table, choice),
            // A run picks its read once the sets its blocks give are known
            Some((table, None)) => {
                let w = where_clause.map(|w| format!(" {w}")).unwrap_or_default();
                lines.push(format!("{prefix}  Scan {table}{w}"));
                lines.push(format!("{prefix}    read chosen per run, over its sets"));
                return;
            }
            None => self
                .table_read(table, where_clause, ctx)
                .unwrap_or_else(|| (table.to_string(), ScanChoice::Seq)),
        };
        for line in choice.explain(&table, where_clause) {
            lines.push(format!("{prefix}  {line}"));
        }
    }

    /// Generate EXPLAIN output for a statement
    pub(super) fn explain_statement(
        &self,
        stmt: &Statement,
        lines: &mut Vec<String>,
        indent: usize,
        ctx: &ExecutionContext,
    ) {
        let prefix = "  ".repeat(indent);

        match stmt {
            Statement::Select(select) => {
                self.explain_select(select, lines, indent, true, ctx);
            }
            Statement::Insert(insert) => {
                lines.push(format!("{}INSERT INTO {}", prefix, insert.table_name));
                if let Some(ref select) = insert.select {
                    lines.push(format!("{}  Source:", prefix));
                    self.explain_select(select, lines, indent + 2, true, ctx);
                } else {
                    lines.push(format!(
                        "{}  Values: {} row(s)",
                        prefix,
                        insert.values.len()
                    ));
                }
            }
            Statement::Update(update) => {
                lines.push(format!("{}UPDATE {}", prefix, update.table_name));
                lines.push(format!(
                    "{}  Set: {} column(s)",
                    prefix,
                    update.updates.len()
                ));
                self.explain_write_read(DmlStatement::Update(update), &prefix, lines, ctx);
            }
            Statement::Delete(delete) => {
                lines.push(format!("{}DELETE FROM {}", prefix, delete.table_name));
                self.explain_write_read(DmlStatement::Delete(delete), &prefix, lines, ctx);
            }
            _ => {
                lines.push(format!("{}Statement: {}", prefix, stmt));
            }
        }
    }

    /// Whether the join `select` reads from runs its subqueries as prepared
    /// blocks, as the statement run alone decides it, or why not; `own`
    /// when `select` holds a plan, `with` the clause naming its CTEs
    fn join_prepared(
        &self,
        select: &SelectStatement,
        join: &JoinTableSource,
        own: bool,
        with: Option<&WithClause>,
    ) -> std::result::Result<(), OutOfFamily> {
        if !own {
            return Err("a join in a SELECT that holds no plan");
        }
        // A join with CTEs keeps its plan as execution keeps it, its CTE
        // sides named by their bodies
        let ctx = match with {
            Some(with) if self.join_keeps_plan(select, with, None) => {
                self.named_ctes(with, None).map_err(|_| "a WITH clause")?
            }
            Some(_) => return Err("a WITH clause"),
            None => ExecutionContext::new(),
        };
        // EXPLAIN runs no view to name it
        let sides = self.join_side_schemas(join, &ctx, false);
        self.join_blocks_family(
            select,
            join,
            &join.join_type.to_uppercase(),
            (
                get_table_alias_from_expr(&join.left).as_deref(),
                get_table_alias_from_expr(&join.right).as_deref(),
            ),
            sides.as_ref(),
        )
    }

    /// Whether the join `select` reads from runs its subqueries as prepared
    /// blocks, `own` when `select` holds a plan
    fn join_runs_blocks(&self, select: &SelectStatement, own: bool) -> bool {
        match select.table_expr.as_deref() {
            Some(Expression::JoinSource(join)) => self
                .join_prepared(select, join, own, select.with.as_ref())
                .is_ok(),
            _ => false,
        }
    }

    /// Generate EXPLAIN output for a SELECT statement; `own` when it holds a
    /// plan: the statement's own, an INSERT's source, or a branch, a derived
    /// FROM or a join side of one that does
    fn explain_select(
        &self,
        select: &SelectStatement,
        lines: &mut Vec<String>,
        indent: usize,
        own: bool,
        ctx: &ExecutionContext,
    ) {
        let prefix = "  ".repeat(indent);

        // CTE info
        if let Some(ref with) = select.with {
            lines.push(format!("{}WITH (CTEs: {})", prefix, with.ctes.len()));
            for cte in &with.ctes {
                lines.push(format!(
                    "{}  {} = ({})",
                    prefix,
                    cte.name,
                    if cte.is_recursive {
                        "RECURSIVE"
                    } else {
                        "non-recursive"
                    }
                ));
            }
        }

        // Main operation
        if select.distinct {
            lines.push(format!("{}SELECT DISTINCT", prefix));
        } else {
            lines.push(format!("{}SELECT", prefix));
        }

        // Columns - use same threshold as EXPLAIN ANALYZE (5 columns)
        let col_count = select.columns.len();
        if col_count <= 5 {
            let cols: Vec<String> = select.columns.iter().map(|c| format!("{}", c)).collect();
            lines.push(format!("{}  Columns: {}", prefix, cols.join(", ")));
        } else {
            lines.push(format!("{}  Columns: {} column(s)", prefix, col_count));
        }

        let join = match select.table_expr.as_deref() {
            Some(Expression::JoinSource(join)) => Some(&**join),
            _ => None,
        };
        let on_subqueries = join.is_some_and(Self::ons_hold_subqueries);
        let classification = get_classification(select);
        let grouped_output = Self::grouped_family_reach(select, &classification);
        let grouped = grouped_output.then(|| self.grouped_family(select));
        let from_plan = own;
        if on_subqueries
            || classification.output_has_subqueries
            || grouped_output
            || select.where_clause.as_deref().is_some_and(has_subqueries)
        {
            let prepared = match (grouped, join) {
                (Some(grouped), _) => grouped,
                (None, Some(join)) => self.join_prepared(select, join, own, select.with.as_ref()),
                (None, None) => self.prepared_family(select, &classification),
            };
            match prepared {
                Ok(()) => lines.push(format!("{}  Prepared: yes", prefix)),
                Err(reason) => lines.push(format!("{}  Prepared: no ({})", prefix, reason)),
            }
        }

        // FROM clause with access plan
        if let Some(ref table_expr) = select.table_expr {
            self.explain_table_expr_with_where(
                table_expr,
                select.where_clause.as_deref(),
                lines,
                indent + 1,
                self.join_index_use(select, self.join_runs_blocks(select, own)),
                &cte_names(select),
                (from_plan, select.with.as_ref()),
                ctx,
            );
        }

        // GROUP BY (including ROLLUP, CUBE, GROUPING SETS)
        {
            let gb_str = format!("{}", select.group_by);
            if !gb_str.is_empty() {
                lines.push(format!("{}  Group By: {}", prefix, gb_str));
            }
        }

        // HAVING
        if let Some(ref having) = select.having {
            lines.push(format!("{}  Having: {}", prefix, having));
        }

        // ORDER BY
        if !select.order_by.is_empty() {
            let orders: Vec<String> = select.order_by.iter().map(|o| format!("{}", o)).collect();
            lines.push(format!("{}  Order By: {}", prefix, orders.join(", ")));
        }

        // LIMIT/OFFSET
        if let Some(ref limit) = select.limit {
            lines.push(format!("{}  Limit: {}", prefix, limit));
        }
        if let Some(ref offset) = select.offset {
            lines.push(format!("{}  Offset: {}", prefix, offset));
        }

        // Set operations
        if !select.set_operations.is_empty() {
            for set_op in &select.set_operations {
                lines.push(format!("{}  {}", prefix, set_op.operation));
                self.explain_select(&set_op.right, lines, indent + 2, own, ctx);
            }
        }
    }

    /// `plans`: whether `expr`, a derived table or a join of them, holds a
    /// plan for each, and the WITH clause naming the statement's CTEs
    #[allow(clippy::too_many_arguments)]
    fn explain_table_expr_with_where(
        &self,
        expr: &Expression,
        where_clause: Option<&Expression>,
        lines: &mut Vec<String>,
        indent: usize,
        index_use: JoinIndexUse,
        ctes: &[String],
        plans: (bool, Option<&WithClause>),
        ctx: &ExecutionContext,
    ) {
        self.explain_table_expr_inner(
            expr,
            where_clause,
            lines,
            indent,
            index_use,
            ctes,
            plans,
            ctx,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn explain_table_expr_inner(
        &self,
        expr: &Expression,
        where_clause: Option<&Expression>,
        lines: &mut Vec<String>,
        indent: usize,
        index_use: JoinIndexUse,
        ctes: &[String],
        (from_plan, with): (bool, Option<&WithClause>),
        ctx: &ExecutionContext,
    ) {
        let prefix = "  ".repeat(indent);

        match expr {
            Expression::TableSource(simple) => {
                // The access the rule decides, shown as the runner shows it
                let read = self.table_read(&simple.name.value, where_clause, ctx);
                if let Some((table, choice)) = read {
                    let plan_str = match choice {
                        // For SeqScan, use the AST expression's Display format instead of storage expr Debug
                        ScanChoice::Seq => ScanPlan::SeqScan {
                            table,
                            filter: where_clause.map(|w| format!("{}", w)),
                        }
                        .to_string(),
                        choice => choice.explain(&table, where_clause).join("\n"),
                    };

                    // Format the scan plan with indentation
                    for (i, line) in plan_str.lines().enumerate() {
                        if i == 0 {
                            lines.push(format!("{}-> {}", prefix, line));
                        } else {
                            lines.push(format!("{}   {}", prefix, line));
                        }
                    }

                    // Add alias if present
                    if let Some(ref alias) = simple.alias {
                        lines.push(format!("{}   Alias: {}", prefix, alias));
                    }

                    return;
                }

                // Fallback if table not found
                let mut table_info = format!("{}-> Seq Scan on {}", prefix, simple.name);
                if let Some(ref alias) = simple.alias {
                    table_info.push_str(&format!(" AS {}", alias));
                }
                lines.push(table_info);
                if let Some(ref where_expr) = where_clause {
                    lines.push(format!("{}   Filter: {}", prefix, where_expr));
                }
            }
            Expression::SubquerySource(subquery) => {
                let mut sub_info = format!("{}-> Subquery Scan", prefix);
                if let Some(ref alias) = subquery.alias {
                    sub_info.push_str(&format!(" AS {}", alias));
                }
                lines.push(sub_info);
                if let Some(wc) = where_clause {
                    lines.push(format!("{}     Filter: {}", prefix, wc));
                }
                self.explain_select(&subquery.subquery, lines, indent + 1, from_plan, ctx);
            }
            Expression::JoinSource(join) => {
                let sides = self.unrun_join_sides(join, with);
                // Determine join algorithm including INLJ check
                let (join_algorithm, _) = self.determine_join_algorithm_for_explain(
                    &join.left,
                    &join.right,
                    join.condition.as_deref(),
                    join.join_type.as_ref(),
                    &join.using_columns,
                    where_clause,
                    index_use,
                    ctes,
                    sides.as_ref(),
                );

                // Partition WHERE predicates by which table they reference
                let (left_where, right_where, join_filter) = match where_clause {
                    Some(wc) => self.explain_where_split(wc, join, sides.as_ref(), ctes, ctx),
                    None => (None, None, None),
                };
                // Each table side's rows as the estimator counts them under its
                // own conditions: the smaller bounds a keyed join's rows, their
                // product a join without a condition's
                let estimated = || {
                    let sides = [&*join.left, &*join.right];
                    let filters = [left_where.as_ref(), right_where.as_ref()];
                    let shares = self.join_side_shares(None, sides, filters, &[]);
                    let rows = [0, 1].map(|i| self.estimate_side_rows(sides[i], shares[i]));
                    let [Some(left), Some(right)] =
                        rows.map(|rows| (rows != u64::MAX).then_some(rows))
                    else {
                        return None;
                    };
                    if join.condition.is_none() && join.using_columns.is_empty() {
                        return Some(left.saturating_mul(right));
                    }
                    let kept = [left as f64, right as f64];
                    let inner = self.equality_join_rows(join, kept)?;
                    // An outer join keeps every row of its kept side
                    let kept_side = match join.join_type.as_str() {
                        "LEFT" => kept[0],
                        "RIGHT" => kept[1],
                        "FULL" => kept[0].max(kept[1]),
                        _ => 0.0,
                    };
                    Some(inner.max(kept_side).ceil() as u64)
                };
                match estimated() {
                    Some(rows) => lines.push(format!(
                        "{}-> {} ({} Join) (rows={})",
                        prefix, join_algorithm, join.join_type, rows
                    )),
                    None => lines.push(format!(
                        "{}-> {} ({} Join)",
                        prefix, join_algorithm, join.join_type
                    )),
                }
                if let Some(ref condition) = join.condition {
                    lines.push(format!("{}   Join Cond: {}", prefix, condition));
                }
                if !join.using_columns.is_empty() {
                    let cols: Vec<String> =
                        join.using_columns.iter().map(|c| c.to_string()).collect();
                    lines.push(format!("{}   Using: ({})", prefix, cols.join(", ")));
                }
                if let Some(ref jf) = join_filter {
                    lines.push(format!("{}   Join Filter: {}", prefix, jf));
                }
                self.explain_table_expr_inner(
                    &join.left,
                    left_where.as_ref(),
                    lines,
                    indent + 1,
                    index_use,
                    ctes,
                    (from_plan, with),
                    ctx,
                );
                self.explain_table_expr_inner(
                    &join.right,
                    right_where.as_ref(),
                    lines,
                    indent + 1,
                    index_use,
                    ctes,
                    (from_plan, with),
                    ctx,
                );
            }
            Expression::FunctionTableSource(fs) => {
                let mut info = format!("{}-> Function Scan on {}", prefix, fs.function.value);
                if let Some(ref alias) = fs.alias {
                    info.push_str(&format!(" AS {}", alias.value));
                }
                lines.push(info);
                if let Some(ref wc) = where_clause {
                    lines.push(format!("{}     Filter: {}", prefix, wc));
                }
            }
            Expression::ValuesSource(vs) => {
                let mut info = format!("{}-> Values Scan", prefix);
                if let Some(ref alias) = vs.alias {
                    info.push_str(&format!(" AS {}", alias));
                }
                lines.push(info);
                if let Some(ref wc) = where_clause {
                    lines.push(format!("{}     Filter: {}", prefix, wc));
                }
            }
            _ => {
                lines.push(format!("{}-> Scan: {}", prefix, expr));
            }
        }
    }

    /// The WHERE of a join over `join` split as its run splits it, over
    /// `sides` as its blocks read them when they are known
    fn explain_where_split(
        &self,
        where_clause: &Expression,
        join: &JoinTableSource,
        sides: Option<&JoinSides>,
        ctes: &[String],
        ctx: &ExecutionContext,
    ) -> (Option<Expression>, Option<Expression>, Option<Expression>) {
        let schemas = [&join.left, &join.right]
            .map(|side| self.base_table_side_schema(side, CteNames::Listed(ctes)));
        let aliases = [&join.left, &join.right].map(|side| get_table_alias_from_expr(side));
        let (left, right, joined) = split_join_where(
            where_clause,
            SplitSide::both(
                sides,
                [aliases[0].as_deref(), aliases[1].as_deref()],
                [schemas[0].as_deref(), schemas[1].as_deref()],
            ),
            &join.join_type.to_uppercase(),
        );
        // A side's part whose subquery reads the other side is the joined row's
        let split = [left, right, joined];
        let crossing =
            sides.and_then(|sides| explain_crossing_parts(self, ctx, join, sides, &split));
        let [left, right, joined] = crossing.unwrap_or(split);
        (left, right, joined)
    }

    /// Determine the join algorithm for EXPLAIN output
    /// This uses the same rules as actual execution for consistency
    #[allow(clippy::too_many_arguments)]
    fn determine_join_algorithm_for_explain(
        &self,
        join_left: &Expression,
        join_right: &Expression,
        join_condition: Option<&Expression>,
        join_type: &str,
        using_columns: &[Identifier],
        where_clause: Option<&Expression>,
        index_use: JoinIndexUse,
        ctes: &[String],
        sides: Option<&JoinSides>,
    ) -> (String, Option<IndexLookupStrategy>) {
        // The index join is reported only where execution takes it: never
        // for a shape the reduction plan takes without the grouped operator,
        // and for the grouped operator on the right side only
        let (bounded, rows) = match index_use {
            JoinIndexUse::None => (None, [false; 2]),
            JoinIndexUse::Streaming { bounded, rows } => (Some(bounded), rows),
            JoinIndexUse::Grouped => (Some(true), [false; 2]),
        };
        // Check for INLJ opportunity on right side (default check)
        if let (Some(cond), Some(bounded)) = (join_condition, bounded) {
            // Get aliases for the check
            let left_alias = extract_table_alias(join_left);
            let right_alias = extract_table_alias(join_right);
            let join_type_upper = join_type.to_uppercase();
            // An INNER join without a limit narrows the inner side by a
            // table's candidates only when its outer side turns out small,
            // which EXPLAIN cannot run
            let small_outer = !bounded && join_type_upper == "INNER";
            let name = |strategy: &IndexLookupStrategy| match strategy {
                IndexLookupStrategy::PrimaryKey => "Index Nested Loop (PK)".to_string(),
                IndexLookupStrategy::TableEquality { .. } if small_outer => {
                    "Standard Join (conditional: a small outer narrows the inner side by its keys)"
                        .to_string()
                }
                IndexLookupStrategy::SecondaryIndex(_)
                | IndexLookupStrategy::TableEquality { .. } => "Index Nested Loop".to_string(),
            };

            let left_schema = self.base_table_side_schema(join_left, CteNames::Listed(ctes));
            let right_schema = self.base_table_side_schema(join_right, CteNames::Listed(ctes));
            let left_is_table = left_schema.is_some();
            let right_is_table = right_schema.is_some();
            let [right_probe, left_probe] = self.join_probes(
                CteNames::Listed(ctes),
                [join_left, join_right],
                Some(cond),
                &join_type_upper,
                [left_alias.as_deref(), right_alias.as_deref()],
                (rows, sides),
            );
            let inlj_info = right_probe
                .as_ref()
                .and_then(|probe| self.probe_strategy(probe, bounded, small_outer, !left_is_table));

            // The side execution probes, by the rule it picks it with
            let picked = if index_use == JoinIndexUse::Grouped {
                inlj_info.map(|info| (info, false))
            } else {
                let [left_filter, right_filter] = match where_clause {
                    Some(where_clause) => {
                        let aliases = [join_left, join_right].map(get_table_alias_from_expr);
                        let (left, right, _) = split_join_where(
                            where_clause,
                            SplitSide::both(
                                sides,
                                [aliases[0].as_deref(), aliases[1].as_deref()],
                                [left_schema.as_deref(), right_schema.as_deref()],
                            ),
                            &join_type_upper,
                        );
                        [left, right]
                    }
                    None => [None, None],
                };
                pick_index_join_side(
                    &join_type_upper,
                    right_is_table,
                    right_filter.is_some(),
                    left_filter.is_some(),
                    inlj_info,
                    || {
                        left_probe.as_ref().and_then(|probe| {
                            self.probe_strategy(probe, bounded, small_outer, !right_is_table)
                        })
                    },
                    || {
                        let sides = [join_left, join_right];
                        let filters = [left_filter.as_ref(), right_filter.as_ref()];
                        let shares = self.join_side_shares(None, sides, filters, &[]);
                        self.right_small_beside(sides, shares)
                    },
                    |(_, strategy, _, _)| matches!(strategy, IndexLookupStrategy::PrimaryKey),
                )
            };

            if let Some(((_, strategy, _, _), _)) = picked {
                return (name(&strategy), Some(strategy));
            }
        }

        // The rule a run picks the method by, over the tables' statistics
        let planner = self.get_query_planner();
        let left_table_name = extract_table_name(join_left);
        let right_table_name = extract_table_name(join_right);

        // Get row counts from statistics (or use defaults)
        let left_rows = left_table_name
            .as_ref()
            .and_then(|name| planner.get_table_stats(name))
            .map(|s| s.row_count as usize)
            .unwrap_or(1000);
        let right_rows = right_table_name
            .as_ref()
            .and_then(|name| planner.get_table_stats(name))
            .map(|s| s.row_count as usize)
            .unwrap_or(1000);

        // The keys a run extracts, over the sides' columns when they are known
        let has_equality_keys = match (join_condition, sides) {
            (Some(cond), Some([left, right])) => {
                let left: Vec<String> = left.column_texts().collect();
                let right: Vec<String> = right.column_texts().collect();
                !join_keys(cond, &left, &right, &|_| true).left.is_empty()
            }
            (Some(cond), None) => is_equality_condition(cond),
            (None, _) => !using_columns.is_empty(),
        };

        let algo_name = match pair_method(
            left_rows,
            right_rows,
            has_equality_keys,
            &join_type.to_uppercase(),
        ) {
            PairMethod::Hash { build_left: true } => "Hash Join (build: left)".to_string(),
            PairMethod::Hash { build_left: false } => "Hash Join (build: right)".to_string(),
            PairMethod::NestedLoop => "Nested Loop".to_string(),
        };

        (algo_name, None)
    }
}

/// `lines` with every `Subqueries:` section of its plans, nested ones too,
/// replaced by `held`, the run's list of them all, at the top level section's
/// place, else before its `Ctes:` or at its end; as it is when `held` is empty
fn splice_held_blocks(lines: &mut Vec<String>, held: Vec<String>) {
    if held.is_empty() {
        return;
    }
    let indent = |line: &str| line.len() - line.trim_start().len();
    let mut top = None;
    let mut at = 0;
    while at < lines.len() {
        if lines[at].trim_start() != "Subqueries:" {
            at += 1;
            continue;
        }
        let depth = indent(&lines[at]);
        let under = (lines[at + 1..].iter())
            .take_while(|line| indent(line) > depth)
            .count();
        lines.drain(at..at + 1 + under);
        if depth == 0 {
            top = Some(at);
        }
    }
    let at = top
        .unwrap_or_else(|| (lines.iter().position(|line| line == "Ctes:")).unwrap_or(lines.len()));
    lines.splice(at..at, held);
}

/// Extract table alias from a table expression
/// The names the WITH of `select` gives its CTEs, which hide tables of the
/// same name in its FROM
pub(crate) fn cte_names(select: &SelectStatement) -> Vec<String> {
    select
        .with
        .iter()
        .flat_map(|with| with.ctes.iter().map(|cte| cte.name.value_lower.to_string()))
        .collect()
}

fn extract_table_alias(expr: &Expression) -> Option<String> {
    match expr {
        Expression::TableSource(simple) => simple
            .alias
            .as_ref()
            .map(|a| a.value.to_string())
            .or_else(|| Some(simple.name.value.to_string())),
        Expression::Aliased(aliased) => Some(aliased.alias.value.to_string()),
        _ => None,
    }
}

// ============================================================================
// Helper Functions
// ============================================================================

/// Check if an expression is an equality condition (for EXPLAIN join algorithm display)
pub(crate) fn is_equality_condition(expr: &Expression) -> bool {
    match expr {
        Expression::Infix(infix) => {
            // Check for equality operator
            if infix.operator == "=" {
                // Check that both sides are column references (not literals)
                let left_is_col = matches!(
                    infix.left.as_ref(),
                    Expression::Identifier(_) | Expression::QualifiedIdentifier(_)
                );
                let right_is_col = matches!(
                    infix.right.as_ref(),
                    Expression::Identifier(_) | Expression::QualifiedIdentifier(_)
                );
                left_is_col && right_is_col
            } else if infix.operator.eq_ignore_ascii_case("AND") {
                // AND condition - check if any part is an equality join
                is_equality_condition(&infix.left) || is_equality_condition(&infix.right)
            } else {
                false
            }
        }
        _ => false,
    }
}

/// Extract table name from a table expression (for statistics lookup)
pub(crate) fn extract_table_name(expr: &Expression) -> Option<String> {
    match expr {
        Expression::TableSource(simple) => Some(simple.name.value.to_string()),
        Expression::JoinSource(join) => extract_table_name(&join.left),
        Expression::SubquerySource(_) => None, // Can't get stats for subquery
        _ => None,
    }
}
