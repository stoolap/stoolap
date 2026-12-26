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

use crate::common::KeySet;
use crate::core::{condition_truth, Result, Value};
use crate::executor::context::ExecutionContext;
use crate::executor::expr_key::ExprKey;
use crate::executor::expression::{ExprVM, SubqueryExecutor};
use crate::executor::utils::qualified;
use crate::functions::aggregate::{AggregateState, CallTemplate, CompiledAggregate};
use crate::parser::ast::*;

use super::{expression_contains_aggregate, is_aggregate_function, Executor};

/// Represents an aggregate function call in a SELECT list
#[derive(Clone, Debug)]
pub struct SqlAggregateFunction {
    /// Function name (COUNT, SUM, AVG, MIN, MAX, etc.)
    pub name: String,
    /// Column name the function operates on (* for COUNT(*))
    pub column: String,
    /// Pre-computed lowercase column name for index lookups
    pub column_lower: String,
    /// Alias for the result column
    pub alias: Option<String>,
    /// Whether DISTINCT is specified
    pub distinct: bool,
    /// Extra arguments (e.g., separator for STRING_AGG)
    pub extra_args: Vec<Value>,
    /// Whether the call writes arguments after the first, read or not
    pub(crate) extra_written: bool,
    /// The error an extra argument gave when evaluated, the result of
    /// every group that reads this call
    pub(crate) extra_error: Option<crate::core::Error>,
    /// The extra arguments as written when one is not a literal, which a
    /// subquery block evaluates for each call; None otherwise
    pub(crate) extra_exprs: Option<Box<[Expression]>>,
    /// The extra arguments when one of them is not one value for the call,
    /// all then read for each row as the first is
    pub(crate) row_args: Option<Box<[Expression]>>,
    /// The expression to evaluate for each row (for SUM(val * 2), AVG(a + b), etc.)
    /// If None, use column directly; if Some, evaluate expression first
    pub expression: Option<Expression>,
    /// ORDER BY clause for ordered-set aggregates like STRING_AGG
    pub order_by: Vec<crate::parser::ast::OrderByExpression>,
    /// FILTER clause condition - only accumulate rows where this is true
    pub filter: Option<Expression>,
    /// Whether this aggregate is hidden (only used for ORDER BY, not in SELECT)
    pub hidden: bool,
    /// The identity of the call, shared by every place that writes it alike
    pub(crate) key: ExprKey,
}

impl SqlAggregateFunction {
    /// The modifiers this call carries
    pub(crate) fn modifiers(&self) -> Modifiers {
        let mut modifiers = Modifiers::NONE;
        if self.distinct {
            modifiers = modifiers.and(Modifiers::DISTINCT);
        }
        if self.filter.is_some() {
            modifiers = modifiers.and(Modifiers::FILTER);
        }
        if !self.order_by.is_empty() {
            modifiers = modifiers.and(Modifiers::ORDER_BY);
        }
        if self.expression.is_some() {
            modifiers = modifiers.and(Modifiers::EXPRESSION);
        }
        if self.row_args.is_some() {
            modifiers = modifiers.and(Modifiers::ROW_ARGS);
        } else if self.extra_written {
            modifiers = modifiers.and(Modifiers::EXTRA_ARGS);
        }
        modifiers
    }

    /// Whether a path implementing `supported` may answer this call
    pub(crate) fn answered_with(&self, supported: Modifiers) -> bool {
        self.modifiers().within(supported)
    }

    /// The column FIRST or LAST of a column orders by and its order, when
    /// the call has one ORDER BY key, an unqualified column, and no modifier
    /// but DISTINCT, which leaves its answer as it is
    pub(crate) fn order_column(&self) -> Option<(&str, crate::functions::AggregateOrder)> {
        if !matches!(self.name.as_str(), "FIRST" | "LAST")
            || !self.answered_with(Modifiers::ORDER_BY.and(Modifiers::DISTINCT))
        {
            return None;
        }
        match self.order_by.as_slice() {
            [order] => match &order.expression {
                Expression::Identifier(column) => Some((
                    column.value.as_str(),
                    crate::functions::AggregateOrder {
                        ascending: order.ascending,
                        nulls_first: order.nulls_first,
                    },
                )),
                _ => None,
            },
            _ => None,
        }
    }

    /// Whether this is a COUNT of every row: COUNT(*), or a COUNT of a
    /// constant that is never NULL
    pub(crate) fn counts_rows(&self) -> bool {
        self.name == "COUNT"
            && self.answered_with(Modifiers::EXPRESSION)
            && match &self.expression {
                None => self.column == "*",
                Some(Expression::IntegerLiteral(_) | Expression::FloatLiteral(_)) => true,
                Some(Expression::StringLiteral(_) | Expression::BooleanLiteral(_)) => true,
                Some(_) => false,
            }
    }

    /// The running state of this call, see [`Executor::aggregate_state`]
    pub(crate) fn state(
        &self,
        registry: &crate::functions::FunctionRegistry,
    ) -> Option<AggregateState> {
        Executor::aggregate_state(
            registry,
            &self.name,
            self.distinct,
            &self.extra_args,
            &self.order_by,
        )
    }

    /// How every group runs this call
    pub(crate) fn template(
        &self,
        registry: &crate::functions::FunctionRegistry,
    ) -> Result<CallTemplate> {
        self.template_reading(registry, &self.extra_args, self.extra_error.clone())
    }

    /// How every group runs this call with the extra arguments `extra_args`
    /// a block read for one call, and `failed` the error one of them gave
    pub(crate) fn template_reading(
        &self,
        registry: &crate::functions::FunctionRegistry,
        extra_args: &[Value],
        failed: Option<crate::core::Error>,
    ) -> Result<CallTemplate> {
        let function = registry.get_aggregate(&self.name).ok_or_else(|| {
            crate::core::Error::internal(format!("unknown aggregate function {}", self.name))
        })?;
        Ok(CallTemplate::new(
            function,
            self.name == "COUNT" && self.column == "*",
            self.distinct,
            extra_args,
            Executor::aggregate_order_keys(&self.order_by),
            failed,
        ))
    }

    /// Get the result column name
    pub fn get_column_name(&self) -> String {
        match self.alias {
            Some(ref alias) => alias.clone(),
            None => aggregate_call_name(&self.name, self.distinct, &self.column, &self.extra_args),
        }
    }

    /// Get the expression name (without alias) for HAVING clause matching
    /// This returns `SUM(price)` even if there's an alias like `AS total`
    pub fn get_expression_name(&self) -> String {
        aggregate_call_name(&self.name, self.distinct, &self.column, &[])
    }
}

/// The name an unaliased aggregate call's result column takes, as written:
/// `COUNT(*)`, `SUM(a)`, `COUNT(DISTINCT g)`, `STRING_AGG(b, ' | ')`
pub(crate) fn aggregate_call_name(
    name: &str,
    distinct: bool,
    column: &str,
    extra_args: &[Value],
) -> String {
    if column == "*" {
        return format!("{}(*)", name);
    }
    let mut args = String::new();
    if distinct {
        args.push_str("DISTINCT ");
    }
    args.push_str(column);
    for arg in extra_args {
        args.push_str(", ");
        match arg {
            Value::Text(s) => {
                args.push('\'');
                args.push_str(s);
                args.push('\'');
            }
            other => args.push_str(&other.to_string()),
        }
    }
    format!("{}({})", name, args)
}

/// The modifiers an aggregate call carries. A path that answers aggregates
/// states the ones it implements, and takes a call only when the call's
/// modifiers are among them: the one admission rule for every such path
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Modifiers(u8);

impl Modifiers {
    pub(crate) const NONE: Modifiers = Modifiers(0);
    pub(crate) const DISTINCT: Modifiers = Modifiers(1);
    pub(crate) const FILTER: Modifiers = Modifiers(1 << 1);
    pub(crate) const ORDER_BY: Modifiers = Modifiers(1 << 2);
    /// The argument is an expression, not a column or `*`
    pub(crate) const EXPRESSION: Modifiers = Modifiers(1 << 3);
    /// Arguments after the first, such as a separator
    pub(crate) const EXTRA_ARGS: Modifiers = Modifiers(1 << 4);
    /// Arguments after the first read for each row
    pub(crate) const ROW_ARGS: Modifiers = Modifiers(1 << 5);

    pub(crate) const fn and(self, other: Modifiers) -> Modifiers {
        Modifiers(self.0 | other.0)
    }

    /// Whether every modifier here is among `supported`
    pub(crate) const fn within(self, supported: Modifiers) -> bool {
        self.0 & !supported.0 == 0
    }
}

/// An aggregate call's extra argument values and the error one of them gave
pub(crate) type ExtraArgs = (Vec<Value>, Option<crate::core::Error>);

/// An aggregate call's extra arguments when they are read for each row
type RowArgs = Option<Box<[Expression]>>;

/// What a parse of aggregate calls does with their extra arguments
#[derive(Clone, Copy)]
enum ExtraArgsRead<'a> {
    /// Reads them, a parameter bound by the context and a block answered by
    /// the statement's blocks
    With(
        Option<&'a ExecutionContext>,
        Option<&'a dyn SubqueryExecutor>,
    ),
    /// Reads the literal ones and keeps them as written, for a subquery
    /// block that reads the others for each call
    Block,
    /// Reads the literal ones and keeps the others as written, for a
    /// statement that reads them on each run
    Held,
    /// Leaves them unread, the calls wanted for their identities alone
    Unread,
}

impl ExtraArgsRead<'_> {
    /// The extra arguments of a call to `args` as a block keeps them
    fn written(self, args: &[Expression]) -> Option<Box<[Expression]>> {
        match self {
            ExtraArgsRead::Block | ExtraArgsRead::Held => written_extra_args(args),
            ExtraArgsRead::With(..) | ExtraArgsRead::Unread => None,
        }
    }
}

/// The error an extra argument of one of `aggregations` gave, which a path
/// that reads groups itself reports at its first group
pub(crate) fn extra_args_failure(
    aggregations: &[SqlAggregateFunction],
) -> Option<&crate::core::Error> {
    aggregations.iter().find_map(|agg| agg.extra_error.as_ref())
}

/// The extra arguments of an aggregate call (a STRING_AGG separator), the
/// ones after its first in `extra`, each one value for the statement, read
/// once with the parameters of `ctx` and a block in them answered by
/// `blocks`; a prepared statement's programs from `held`, one for each. An
/// argument that fails to evaluate is NULL here and its error comes second,
/// for the first group or frame that reads the call to report
pub(crate) fn aggregate_extra_args(
    extra: &[Expression],
    ctx: Option<&ExecutionContext>,
    blocks: Option<&dyn SubqueryExecutor>,
    held: Option<&[super::expression::HeldOnce]>,
) -> Result<ExtraArgs> {
    let mut values = Vec::with_capacity(extra.len());
    let mut failed = None;
    for (at, arg) in extra.iter().enumerate() {
        let value = match literal_extra_arg(arg) {
            Some(value) => value,
            None => {
                let compiled;
                let program = match held.and_then(|held| held.get(at)) {
                    Some(held) => super::expression::held_once(held, arg, blocks.is_some())?,
                    None => {
                        compiled = super::expression::compile_once(arg, blocks.is_some())?;
                        &compiled
                    }
                };
                super::expression::execute_once(program, ctx, blocks).unwrap_or_else(|error| {
                    failed.get_or_insert(error);
                    Value::null_unknown()
                })
            }
        };
        values.push(value);
    }
    Ok((values, failed))
}

/// Whether an aggregate's extra argument is written as its value, a literal;
/// a quoted name is not, as it reads the column it names when there is one
fn is_literal_extra_arg(arg: &Expression) -> bool {
    matches!(
        arg,
        Expression::IntegerLiteral(_)
            | Expression::FloatLiteral(_)
            | Expression::StringLiteral(_)
            | Expression::BooleanLiteral(_)
            | Expression::NullLiteral(_)
    )
}

/// The value of an extra argument written as its value
fn literal_extra_arg(arg: &Expression) -> Option<Value> {
    match is_literal_extra_arg(arg) {
        true => super::utils::extract_literal_value(arg),
        false => None,
    }
}

/// Whether every argument of a call to `args` after the first is a literal,
/// which `aggregate_extra_args` reads without a run's parameters
pub(crate) fn extra_args_literal(args: &[Expression]) -> bool {
    args.get(1..)
        .is_none_or(|extra| extra.iter().all(is_literal_extra_arg))
}

/// The extra arguments of a call to `args` as written, when one of them is
/// not a literal
fn written_extra_args(args: &[Expression]) -> Option<Box<[Expression]>> {
    let extra = args.get(1..)?;
    (!extra.iter().all(is_literal_extra_arg)).then(|| extra.into())
}

/// The arguments after the first of a call to `args` when one of them is
/// not one value for the call: it reads a row the aggregate reads or draws
/// a value per call, a block in it answered by `blocks`
pub(crate) fn row_args(
    args: &[Expression],
    blocks: Option<&dyn SubqueryExecutor>,
) -> Option<Box<[Expression]>> {
    let later = args.get(1..)?;
    let reads_parent = |id| blocks.is_none_or(|blocks| blocks.reads_parent(id));
    let registry = crate::functions::registry::global_registry();
    let once = |arg: &Expression| {
        is_literal_extra_arg(arg)
            || super::volatility::statement_constant_in(arg, registry, (true, &reads_parent))
    };
    (!later.iter().all(once)).then(|| later.into())
}

/// What one aggregate call reads from each input row, compiled once: the
/// FILTER that decides whether the row counts, the argument expression, the
/// arguments after the first when read for each row, and the keys of the
/// call's own ORDER BY
#[derive(Clone, Debug)]
pub(crate) struct CallInputs {
    pub(super) filter: Option<super::expression::SharedProgram>,
    pub(super) argument: Option<super::expression::SharedProgram>,
    pub(super) args: Vec<super::expression::SharedProgram>,
    pub(super) order: Vec<super::expression::SharedProgram>,
}

impl CallInputs {
    /// The inputs of every call, each program made by `compile`
    pub(crate) fn compile_with(
        aggregations: &[SqlAggregateFunction],
        compile: impl Fn(&Expression) -> Result<super::expression::SharedProgram>,
    ) -> Result<Vec<CallInputs>> {
        aggregations
            .iter()
            .map(|agg| {
                Ok(CallInputs {
                    filter: agg.filter.as_ref().map(&compile).transpose()?,
                    argument: agg.expression.as_ref().map(&compile).transpose()?,
                    args: (agg.row_args.iter().flatten())
                        .map(&compile)
                        .collect::<Result<_>>()?,
                    order: agg
                        .order_by
                        .iter()
                        .map(|o| compile(&o.expression))
                        .collect::<Result<_>>()?,
                })
            })
            .collect()
    }

    /// Feeds one input row to the call's run. `column` is the call's
    /// column value, read when it has no argument expression; a VM is made
    /// on the first program that runs
    #[inline(always)]
    pub(crate) fn feed(
        &self,
        state: &mut CompiledAggregate,
        column: Option<&Value>,
        vm: &mut Option<ExprVM>,
        row: &super::expression::ExecuteContext<'_>,
        agg: &SqlAggregateFunction,
    ) -> Result<()> {
        let programs = self.filter.is_some() || self.argument.is_some();
        if !programs && self.args.is_empty() && self.order.is_empty() {
            if let Some(value) = column {
                state.accumulate(value);
            }
            return Ok(());
        }
        self.feed_programs(state, column, vm, row, agg)
    }

    /// `feed` for a call with a FILTER, an argument expression, arguments
    /// read for each row or ORDER BY
    fn feed_programs(
        &self,
        state: &mut CompiledAggregate,
        column: Option<&Value>,
        vm: &mut Option<ExprVM>,
        row: &super::expression::ExecuteContext<'_>,
        agg: &SqlAggregateFunction,
    ) -> Result<()> {
        if let Some(filter) = &self.filter {
            let vm = vm.get_or_insert_with(ExprVM::new);
            if condition_truth(&vm.execute(filter, row)?)? != Some(true) {
                return Ok(());
            }
        }
        let argument;
        let value = match &self.argument {
            Some(program) => {
                let vm = vm.get_or_insert_with(ExprVM::new);
                argument = vm.execute(program, row).map_err(|e| {
                    crate::core::Error::aggregate_argument(&agg.name, &agg.column, e)
                })?;
                &argument
            }
            None => match column {
                Some(value) => value,
                None => return Ok(()),
            },
        };
        if !self.args.is_empty() {
            return self.feed_args(state, value, vm.get_or_insert_with(ExprVM::new), row);
        }
        if !self.order.is_empty() && state.supports_order_by() {
            let vm = vm.get_or_insert_with(ExprVM::new);
            let mut keys = Vec::with_capacity(self.order.len());
            for program in &self.order {
                keys.push(vm.execute(program, row)?);
            }
            state.accumulate_with_sort_key(value, keys);
        } else {
            state.accumulate(value);
        }
        Ok(())
    }

    /// `feed_programs` for a call that reads its later arguments for each row
    #[inline(never)]
    fn feed_args(
        &self,
        state: &mut CompiledAggregate,
        value: &Value,
        vm: &mut ExprVM,
        row: &super::expression::ExecuteContext<'_>,
    ) -> Result<()> {
        let mut args = smallvec::SmallVec::<[Value; 1]>::new();
        for program in &self.args {
            args.push(vm.execute(program, row)?);
        }
        let keys = match !self.order.is_empty() && state.supports_order_by() {
            true => {
                let mut keys = Vec::with_capacity(self.order.len());
                for program in &self.order {
                    keys.push(vm.execute(program, row)?);
                }
                Some(keys)
            }
            false => None,
        };
        state.accumulate_with_args(value, &args, keys);
        Ok(())
    }
}

/// The value COUNT(*) is fed for each row
pub(crate) static COUNT_STAR: Value = Value::Integer(1);

impl Executor {
    /// Get the column name for an aggregate function
    pub(super) fn get_aggregate_column_name(
        &self,
        func: &crate::parser::ast::FunctionCall,
    ) -> String {
        super::utils::function_call_to_string(func)
    }

    /// The ORDER BY of an aggregate that orders its own input, with the
    /// NULLS placement the query asked for
    pub(crate) fn aggregate_order_keys(
        order_by: &[crate::parser::ast::OrderByExpression],
    ) -> Vec<crate::functions::AggregateOrder> {
        order_by
            .iter()
            .map(|order| crate::functions::AggregateOrder {
                ascending: order.ascending,
                nulls_first: order.nulls_first,
            })
            .collect()
    }

    /// The running state of one aggregate call: the registry's function with
    /// the call's extra arguments, ORDER BY and DISTINCT applied, the one way
    /// every path builds it; None for a name the registry does not know
    pub(crate) fn aggregate_state(
        registry: &crate::functions::FunctionRegistry,
        name: &str,
        distinct: bool,
        extra_args: &[Value],
        order_by: &[crate::parser::ast::OrderByExpression],
    ) -> Option<AggregateState> {
        registry.get_aggregate(name).map(|function| {
            AggregateState::new(
                function,
                distinct,
                extra_args,
                Self::aggregate_order_keys(order_by),
            )
        })
    }

    /// Parse aggregate functions from SELECT list; `ctx` binds the parameters
    /// an extra argument reads, None where only the shape is asked
    /// Returns: (aggregations, non_agg_columns, post_agg_expressions)
    pub(crate) fn parse_aggregations(
        &self,
        stmt: &SelectStatement,
        ctx: Option<&ExecutionContext>,
    ) -> Result<(Vec<SqlAggregateFunction>, Vec<String>)> {
        self.parse_calls(stmt, ExtraArgsRead::With(ctx, None))
    }

    /// [`Self::parse_aggregations`] with the calls' extra arguments unread,
    /// for the shape of a plan that does not run them
    pub(crate) fn parse_aggregation_shape(
        &self,
        stmt: &SelectStatement,
    ) -> Result<(Vec<SqlAggregateFunction>, Vec<String>)> {
        self.parse_calls(stmt, ExtraArgsRead::Unread)
    }

    /// The aggregate calls of `stmt` for their identities alone, their extra
    /// arguments unread: a block's name an enclosing row before it binds
    pub(crate) fn parse_aggregation_calls(
        &self,
        stmt: &SelectStatement,
    ) -> Result<Vec<SqlAggregateFunction>> {
        Ok(self.parse_calls(stmt, ExtraArgsRead::Unread)?.0)
    }

    /// The aggregate calls of a subquery block's bound `stmt`, each keeping
    /// its extra arguments as written when one is not a literal
    pub(crate) fn parse_block_aggregations(
        &self,
        stmt: &SelectStatement,
    ) -> Result<Vec<SqlAggregateFunction>> {
        Ok(self.parse_calls(stmt, ExtraArgsRead::Block)?.0)
    }

    /// The aggregate calls of a statement's `stmt`, each keeping its extra
    /// arguments as written when one is not a literal, for each run to read
    pub(crate) fn parse_held_aggregations(
        &self,
        stmt: &SelectStatement,
    ) -> Result<Vec<SqlAggregateFunction>> {
        Ok(self.parse_calls(stmt, ExtraArgsRead::Held)?.0)
    }

    fn parse_calls(
        &self,
        stmt: &SelectStatement,
        ctx: ExtraArgsRead<'_>,
    ) -> Result<(Vec<SqlAggregateFunction>, Vec<String>)> {
        let mut aggregations = Vec::new();
        let mut non_agg_columns = Vec::new();

        for col_expr in &stmt.columns {
            self.extract_aggregates_from_expr(
                col_expr,
                &mut aggregations,
                &mut non_agg_columns,
                ctx,
            )?;
        }
        let select_count = aggregations.len();

        // Also extract aggregates from HAVING clause
        // These need to be computed even if they're not in SELECT
        if let Some(ref having) = stmt.having {
            self.extract_aggregates_from_expr(
                having,
                &mut aggregations,
                &mut non_agg_columns,
                ctx,
            )?;
        }

        // Also extract aggregates from ORDER BY clause
        // These need to be computed even if they're not in SELECT (marked as hidden)
        // Record the count before adding ORDER BY aggregates
        let visible_count = aggregations.len();
        for order_expr in &stmt.order_by {
            self.extract_aggregates_from_expr(
                &order_expr.expression,
                &mut aggregations,
                &mut non_agg_columns,
                ctx,
            )?;
        }
        // A named window a function refers to with OVER w may partition or
        // order by an aggregate as well; it is computed like ORDER BY's
        for window in &stmt.window_defs {
            for expr in window
                .partition_by
                .iter()
                .chain(window.order_by.iter().map(|o| &o.expression))
            {
                self.extract_aggregates_from_expr(
                    expr,
                    &mut aggregations,
                    &mut non_agg_columns,
                    ctx,
                )?;
            }
        }
        // An ORDER BY aggregate the SELECT list does not compute is hidden
        for i in visible_count..aggregations.len() {
            let already_exists = aggregations[..visible_count]
                .iter()
                .any(|existing| existing.key == aggregations[i].key);
            if !already_exists {
                aggregations[i].hidden = true;
            }
        }
        // A HAVING aggregate the sort reads too is carried to it, unless SELECT holds it
        for i in select_count..visible_count {
            let key = aggregations[i].key;
            if aggregations[visible_count..]
                .iter()
                .any(|agg| agg.key == key)
                && !aggregations[..select_count]
                    .iter()
                    .any(|agg| agg.key == key)
            {
                aggregations[i].hidden = true;
            }
        }
        // One slot per distinct call, whichever clause wrote it first
        let mut seen: KeySet<ExprKey> = KeySet::default();
        aggregations.retain(|agg| seen.insert(agg.key));

        Ok((aggregations, non_agg_columns))
    }

    /// Extract aggregate functions from an expression (recursively)
    fn extract_aggregates_from_expr(
        &self,
        expr: &Expression,
        aggregations: &mut Vec<SqlAggregateFunction>,
        non_agg_columns: &mut Vec<String>,
        ctx: ExtraArgsRead<'_>,
    ) -> Result<()> {
        match expr {
            Expression::FunctionCall(func) => {
                if is_aggregate_function(&func.function) {
                    // Check for nested aggregates - this is invalid SQL
                    // e.g., SUM(COUNT(*)) or AVG(SUM(x)) should return an error
                    for arg in &func.arguments {
                        if expression_contains_aggregate(arg) {
                            return Err(crate::core::Error::InvalidArgument(format!(
                                "aggregate function calls cannot be nested: {}",
                                func.function
                            )));
                        }
                    }

                    let (column, distinct, (extra_args, extra_error), expression, row_args) =
                        self.extract_agg_column(&func.arguments, ctx)?;
                    let column_lower = column.to_lowercase();
                    aggregations.push(SqlAggregateFunction {
                        name: func.function.to_string(),
                        column,
                        column_lower,
                        alias: None,
                        distinct: distinct || func.is_distinct,
                        extra_args,
                        extra_written: func.arguments.len() > 1,
                        extra_error,
                        extra_exprs: ctx.written(&func.arguments).filter(|_| row_args.is_none()),
                        row_args,
                        expression,
                        order_by: func.order_by.clone(),
                        filter: func.filter.as_ref().map(|f| (**f).clone()),
                        hidden: false,
                        key: ExprKey::of_call(func),
                    });
                } else {
                    // Non-aggregate function: recursively check arguments for nested aggregates
                    // e.g., COALESCE(SUM(val), 0), ABS(SUM(val)), etc.
                    for arg in &func.arguments {
                        self.extract_aggregates_from_expr(arg, aggregations, non_agg_columns, ctx)?;
                    }
                }
            }
            Expression::Aliased(aliased) => {
                // For aliased expressions, extract aggregates from the inner expression
                self.extract_aggregates_from_aliased(aliased, aggregations, non_agg_columns, ctx)?;
            }
            Expression::Identifier(id) => {
                non_agg_columns.push(id.value.to_string());
            }
            Expression::Case(case) => {
                // Extract aggregates from CASE expression
                if let Some(value) = &case.value {
                    self.extract_aggregates_from_expr(value, aggregations, non_agg_columns, ctx)?;
                }
                for when_clause in &case.when_clauses {
                    self.extract_aggregates_from_expr(
                        &when_clause.condition,
                        aggregations,
                        non_agg_columns,
                        ctx,
                    )?;
                    self.extract_aggregates_from_expr(
                        &when_clause.then_result,
                        aggregations,
                        non_agg_columns,
                        ctx,
                    )?;
                }
                if let Some(ref else_val) = case.else_value {
                    self.extract_aggregates_from_expr(
                        else_val,
                        aggregations,
                        non_agg_columns,
                        ctx,
                    )?;
                }
            }
            Expression::Infix(infix) => {
                self.extract_aggregates_from_expr(&infix.left, aggregations, non_agg_columns, ctx)?;
                self.extract_aggregates_from_expr(
                    &infix.right,
                    aggregations,
                    non_agg_columns,
                    ctx,
                )?;
            }
            Expression::Prefix(prefix) => {
                self.extract_aggregates_from_expr(
                    &prefix.right,
                    aggregations,
                    non_agg_columns,
                    ctx,
                )?;
            }
            Expression::Cast(cast) => {
                self.extract_aggregates_from_expr(&cast.expr, aggregations, non_agg_columns, ctx)?;
            }
            Expression::QuantifiedSet(set) => {
                self.extract_aggregates_from_expr(&set.left, aggregations, non_agg_columns, ctx)?;
            }
            Expression::In(in_expr) => {
                for expr in [&in_expr.left, &in_expr.right] {
                    self.extract_aggregates_from_expr(expr, aggregations, non_agg_columns, ctx)?;
                }
            }
            Expression::AllAny(all_any) => {
                self.extract_aggregates_from_expr(
                    &all_any.left,
                    aggregations,
                    non_agg_columns,
                    ctx,
                )?;
            }
            Expression::Between(between) => {
                for expr in [&between.expr, &between.lower, &between.upper] {
                    self.extract_aggregates_from_expr(expr, aggregations, non_agg_columns, ctx)?;
                }
            }
            Expression::Like(like) => {
                for expr in [&like.left, &like.pattern].into_iter().chain(&like.escape) {
                    self.extract_aggregates_from_expr(expr, aggregations, non_agg_columns, ctx)?;
                }
            }
            Expression::ExpressionList(list) => {
                for expr in &list.expressions {
                    self.extract_aggregates_from_expr(expr, aggregations, non_agg_columns, ctx)?;
                }
            }
            Expression::List(list) => {
                for expr in &list.elements {
                    self.extract_aggregates_from_expr(expr, aggregations, non_agg_columns, ctx)?;
                }
            }
            // An aggregate a window function takes as its argument, or
            // partitions or orders by, is computed like any other
            Expression::Window(window) => {
                for expr in window
                    .function
                    .arguments
                    .iter()
                    .chain(window.partition_by.iter())
                    .chain(window.order_by.iter().map(|o| &o.expression))
                {
                    self.extract_aggregates_from_expr(expr, aggregations, non_agg_columns, ctx)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Extract aggregates from an aliased expression
    fn extract_aggregates_from_aliased(
        &self,
        aliased: &crate::parser::ast::AliasedExpression,
        aggregations: &mut Vec<SqlAggregateFunction>,
        non_agg_columns: &mut Vec<String>,
        ctx: ExtraArgsRead<'_>,
    ) -> Result<()> {
        match aliased.expression.as_ref() {
            Expression::FunctionCall(func) => {
                if is_aggregate_function(&func.function) {
                    // Check for nested aggregates - this is invalid SQL
                    // e.g., SUM(COUNT(*)) AS total should return an error
                    for arg in &func.arguments {
                        if expression_contains_aggregate(arg) {
                            return Err(crate::core::Error::InvalidArgument(format!(
                                "aggregate function calls cannot be nested: {}",
                                func.function
                            )));
                        }
                    }

                    let (column, distinct, (extra_args, extra_error), expression, row_args) =
                        self.extract_agg_column(&func.arguments, ctx)?;
                    let column_lower = column.to_lowercase();
                    aggregations.push(SqlAggregateFunction {
                        name: func.function.to_string(),
                        column,
                        column_lower,
                        alias: Some(aliased.alias.value.to_string()),
                        distinct: distinct || func.is_distinct,
                        extra_args,
                        extra_written: func.arguments.len() > 1,
                        extra_error,
                        extra_exprs: ctx.written(&func.arguments).filter(|_| row_args.is_none()),
                        row_args,
                        expression,
                        order_by: func.order_by.clone(),
                        filter: func.filter.as_ref().map(|f| (**f).clone()),
                        hidden: false,
                        key: ExprKey::of_call(func),
                    });
                } else {
                    // Non-aggregate function: recursively check arguments for nested aggregates
                    // e.g., COALESCE(SUM(val), 0) AS total, ABS(SUM(val)) AS abs_sum
                    for arg in &func.arguments {
                        self.extract_aggregates_from_expr(arg, aggregations, non_agg_columns, ctx)?;
                    }
                }
            }
            _ => {
                self.extract_aggregates_from_expr(
                    &aliased.expression,
                    aggregations,
                    non_agg_columns,
                    ctx,
                )?;
            }
        }
        Ok(())
    }

    /// Extract column name, expression, and extra arguments from aggregate function arguments
    ///
    /// Returns: (column_name, distinct, extra_args, expression)
    /// - column_name: The column or expression string the aggregate operates on (* for COUNT(*))
    /// - distinct: Whether DISTINCT was found in arguments
    /// - extra_args: Additional arguments (e.g., separator for STRING_AGG) and
    ///   the error one gave, see [`aggregate_extra_args`]
    /// - expression: The expression to evaluate (Some for complex expressions like val * 2)
    /// - row_args: The extra arguments when they are read for each row, see [`row_args`]
    fn extract_agg_column(
        &self,
        args: &[Expression],
        ctx: ExtraArgsRead<'_>,
    ) -> Result<(String, bool, ExtraArgs, Option<Expression>, RowArgs)> {
        if args.is_empty() {
            return Ok(("*".to_string(), false, (Vec::new(), None), None, None));
        }

        let (column, distinct, expression) = match &args[0] {
            Expression::Star(_) => ("*".to_string(), false, None),
            Expression::Identifier(id) => (id.value.to_string(), false, None),
            Expression::QualifiedIdentifier(qid) => {
                // Use full qualified name (e.g., "p.price" instead of just "price")
                // This is needed for JOIN queries where columns are qualified with table aliases
                let qualified_name = qualified(&qid.qualifier.value, &qid.name.value);
                (qualified_name, false, None)
            }
            // For expressions like val * 2, a + b, etc. - store the expression
            expr => {
                let expr_str = self.expression_to_string(expr);
                (expr_str, false, Some(expr.clone()))
            }
        };

        let later = args.get(1..).unwrap_or_default();
        let blocks = match ctx {
            ExtraArgsRead::With(_, blocks) => blocks,
            _ => None,
        };
        let row_args = row_args(args, blocks);
        let extra = match ctx {
            _ if row_args.is_some() => (Vec::new(), None),
            ExtraArgsRead::With(ctx, blocks) => aggregate_extra_args(later, ctx, blocks, None)?,
            // A call that reads one of them for each run keeps them all written
            ExtraArgsRead::Block | ExtraArgsRead::Held if written_extra_args(args).is_some() => {
                (Vec::new(), None)
            }
            ExtraArgsRead::Block | ExtraArgsRead::Held => {
                aggregate_extra_args(later, None, None, None)?
            }
            ExtraArgsRead::Unread => (Vec::new(), None),
        };
        Ok((column, distinct, extra, expression, row_args))
    }
}
