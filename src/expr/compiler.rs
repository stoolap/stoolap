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

// Expression Compiler
//
// Transforms AST Expressions into compiled Programs.
// This is where the magic happens - we convert recursive AST into linear bytecode.
//
// Design principles:
// 1. Resolve everything at compile time (column indices, function pointers, patterns)
// 2. Flatten recursion into linear instruction sequences
// 3. Handle short-circuit evaluation with jumps
// 4. Pre-compute constant expressions where possible

use std::cell::Cell;
use std::sync::Arc;

use crate::common::CompactArc;
use crate::common::SmartString;
use crate::common::StringMap;
use crate::common::{KeyMap, KeySet};

use super::ops::{CompareOp, IntervalStep, Op, QuantifiedMembers};
use super::program::{Program, ProgramBuilder};
use super::vm::{ExecuteContext, ExprVM};
use crate::core::interval::IntervalUnit;
use crate::core::pattern::Pattern;
use crate::core::predicate::PredicateSet;
use crate::core::{DataType, Row, Value, ValueSet, ROWID_SLOT};
use crate::expr::calls::derived_aggregate_column_name;
use crate::expr::constant::{
    extract_literal_value, read_as_column, string_literal_value, string_to_datatype,
};
use crate::expr::volatility::expression_volatility;
use crate::functions::scalar::vector::read_as_vector;
use crate::functions::{global_registry, FunctionRegistry, Volatility};
use crate::parser::ast::*;
use crate::parser::expr_key::ExprKey;
use crate::parser::text::split_qualified;
use smallvec::SmallVec;

/// Compilation error
#[derive(Debug, Clone)]
pub enum CompileError {
    /// Column not found
    ColumnNotFound(String),
    /// Function not found
    FunctionNotFound(String),
    /// Invalid expression
    InvalidExpression(String),
    /// Unsupported expression type
    UnsupportedExpression(String),
    /// Type error
    TypeError(String),
    /// A name two columns carry
    Ambiguous(String),
}

impl std::fmt::Display for CompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CompileError::ColumnNotFound(name) => {
                write!(f, "Column '{}' not found", name)
            }
            CompileError::FunctionNotFound(name) => write!(f, "Function not found: {}", name),
            CompileError::InvalidExpression(msg) => write!(f, "Invalid expression: {}", msg),
            CompileError::UnsupportedExpression(msg) => {
                write!(f, "Unsupported expression: {}", msg)
            }
            CompileError::TypeError(msg) => write!(f, "Type error: {}", msg),
            CompileError::Ambiguous(name) => {
                write!(f, "column reference '{}' is ambiguous", name)
            }
        }
    }
}

impl std::error::Error for CompileError {}

/// An INTERVAL literal, negated or not, alone or times the expressions in `by`
struct IntervalOperand<'a> {
    literal: &'a IntervalLiteral,
    negated: bool,
    by: SmallVec<[&'a Expression; 2]>,
}

impl IntervalOperand<'_> {
    fn step(&self) -> Result<IntervalStep, CompileError> {
        let unit = self
            .literal
            .value
            .split_whitespace()
            .nth(1)
            .and_then(IntervalUnit::parse)
            .ok_or_else(|| {
                CompileError::TypeError(format!("unknown INTERVAL unit in {}", self.literal))
            })?;
        let quantity = if self.negated {
            self.literal.quantity.checked_neg().ok_or_else(|| {
                CompileError::TypeError(format!("-{} is out of range", self.literal))
            })?
        } else {
            self.literal.quantity
        };
        Ok(IntervalStep { quantity, unit })
    }
}

/// Result of column resolution - indicates which row the column is from
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ColumnSource {
    /// Column from first row with given index
    Row1(u16),
    /// Column from second row (for joins) with given index
    Row2(u16),
}

/// What a name reads
#[derive(Debug)]
pub(crate) enum Reference {
    Column(ColumnSource),
    /// No column has it: the name as the error spells it
    Missing(String),
    /// Two columns carry it: the name as the error spells it
    Ambiguous(String),
}

impl Reference {
    /// The column of the first row it reads, when it reads one
    pub(crate) fn row_column(&self) -> Option<u16> {
        match self {
            Reference::Column(ColumnSource::Row1(idx)) => Some(*idx),
            _ => None,
        }
    }
}

/// Extra column identities at the end of a layout that read existing slots.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct RowAliases {
    first: usize,
    reads: smallvec::SmallVec<[usize; 1]>,
}

impl RowAliases {
    pub(crate) fn new(first: usize, reads: smallvec::SmallVec<[usize; 1]>) -> Self {
        debug_assert!(reads.iter().all(|&at| at < first));
        Self {
            first: if reads.is_empty() { 0 } else { first },
            reads,
        }
    }

    pub(crate) fn physical(&self, logical: usize) -> usize {
        logical
            .checked_sub(self.first)
            .and_then(|at| self.reads.get(at).copied())
            .unwrap_or(logical)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.reads.is_empty()
    }
}

/// Compilation context
///
/// Contains all the information needed to compile expressions:
/// - Column name to index mapping
/// - Function registry
/// - Outer query columns (for correlated subqueries)
pub struct CompileContext<'a> {
    /// Column name -> index (case-insensitive)
    columns: StringMap<u16>,

    /// Qualified column name -> (index, is_row2)
    /// For row1 columns: index is the direct row1 index
    /// For row2 columns: index is the row2 index (not offset)
    qualified_columns: StringMap<StringMap<ColumnSource>>,

    /// Second row columns (for joins)
    columns2: Option<StringMap<u16>>,

    /// Tables that belong to row2 (for tracking which tables are from second row)
    row2_tables: KeySet<String>,

    /// Function registry
    functions: &'a FunctionRegistry,

    /// The aggregated row's slot of each group item and aggregate, by identity
    expression_aliases: KeyMap<ExprKey, u16>,

    /// The rows are the groups of a statement with GROUP BY
    over_groups: bool,

    /// A prepared plan compiles: a subquery mark compiles to its block's id
    prepared_subqueries: bool,

    /// Identifiers read from the second row at a fixed position, by node address
    row2_bindings: Option<&'a KeyMap<usize, u16>>,

    /// Values read as the type of the column they are compared with, by node address
    read_as: Option<&'a KeyMap<usize, DataType>>,

    /// The parameters of the one execution the program serves, which folding reads
    params: Option<&'a [Value]>,

    /// A program over the prepared builder's bound columns: one below the
    /// split reads the first row, the rest the second row from the split on
    bound: Option<u32>,

    /// The first row's columns whose name another column carries: a name
    /// that resolves to one is ambiguous
    repeated: &'a [usize],

    row_aliases: Option<&'a RowAliases>,
}

impl<'a> CompileContext<'a> {
    /// Create a new compilation context over `columns`, a qualified one
    /// named by [`crate::parser::text::qualified`]
    pub fn new(columns: &[String], functions: &'a FunctionRegistry) -> Self {
        let mut col_map = StringMap::new();
        let mut qualified_map: StringMap<StringMap<ColumnSource>> = StringMap::new();

        for (i, col) in columns.iter().enumerate() {
            let lower = col.to_lowercase();
            col_map.insert(lower.clone(), i as u16);

            // Handle qualified names (table.column)
            if let Some((table, column)) = split_qualified(&lower) {
                let (table, column) = (table.to_string(), column.to_string());
                qualified_map
                    .entry(table)
                    .or_default()
                    .insert(column.clone(), ColumnSource::Row1(i as u16));

                // Also map unqualified column name for lookup without table prefix
                // Don't overwrite if already exists (first occurrence wins)
                col_map.entry(column).or_insert(i as u16);
            }
        }

        Self {
            columns: col_map,
            qualified_columns: qualified_map,
            columns2: None,
            row2_tables: KeySet::default(),
            functions,
            expression_aliases: KeyMap::default(),
            over_groups: false,
            prepared_subqueries: false,
            row2_bindings: None,
            read_as: None,
            params: None,
            bound: None,
            repeated: &[],
            row_aliases: None,
        }
    }

    /// A context for the prepared builder's programs, which read the bound
    /// columns of one row: no name is looked up, so one left unbound fails
    pub(crate) fn bound(functions: &'a FunctionRegistry) -> Self {
        Self {
            bound: Some(u32::MAX),
            ..Self::new(&[], functions)
        }
    }

    /// The same over a joined row whose second row starts at column `split`
    pub(crate) fn bound_pair(functions: &'a FunctionRegistry, split: u32) -> Self {
        Self {
            bound: Some(split),
            ..Self::new(&[], functions)
        }
    }

    /// Create context using global function registry
    pub fn with_global_registry(columns: &[String]) -> Self {
        Self::new(columns, global_registry())
    }

    /// Add second row columns (for join compilation)
    pub fn with_second_row(mut self, columns2: &[String]) -> Self {
        let mut col_map = StringMap::new();
        for (i, col) in columns2.iter().enumerate() {
            let lower = col.to_lowercase();
            col_map.insert(lower.clone(), i as u16);

            // Handle qualified names (table.column)
            if let Some((table, column)) = split_qualified(&lower) {
                let (table, column) = (table.to_string(), column.to_string());

                // Track this table as belonging to row2
                self.row2_tables.insert(table.clone());

                // Add qualified name with Row2 source (index is local to row2)
                self.qualified_columns
                    .entry(table)
                    .or_default()
                    .insert(column.clone(), ColumnSource::Row2(i as u16));

                // Also map unqualified column name (don't overwrite if exists)
                col_map.entry(column).or_insert(i as u16);
            }
        }
        self.columns2 = Some(col_map);
        self
    }

    /// Add expression aliases (for HAVING clause)
    pub(crate) fn with_expression_aliases(mut self, aliases: KeyMap<ExprKey, u16>) -> Self {
        self.expression_aliases = aliases;
        self
    }

    /// The rows are the groups of a statement with GROUP BY
    pub(crate) fn over_groups(mut self) -> Self {
        self.over_groups = true;
        self
    }

    /// Compile each subquery mark to the prepared id it carries; a written
    /// subquery is then a compile error
    pub fn with_prepared_subqueries(mut self) -> Self {
        self.prepared_subqueries = true;
        self
    }

    /// Compile each listed identifier node to the second row's column at
    /// its position, whatever its name; other names resolve as usual
    pub fn with_row2_bindings(mut self, bindings: &'a KeyMap<usize, u16>) -> Self {
        self.row2_bindings = Some(bindings);
        self
    }

    /// Read each listed expression node's value as the type the scan reads
    /// a value compared with a column of that type as
    pub fn with_read_as(mut self, read_as: &'a KeyMap<usize, DataType>) -> Self {
        self.read_as = Some(read_as);
        self
    }

    /// Refuse a name that resolves to one of the `repeated` columns, whose
    /// name another column carries, as ambiguous
    pub(crate) fn refusing_repeated(mut self, repeated: &'a [usize]) -> Self {
        self.repeated = repeated;
        self
    }

    pub(crate) fn with_row_aliases(mut self, aliases: Option<&'a RowAliases>) -> Self {
        self.row_aliases = aliases;
        self
    }

    fn physical(&self, index: u16) -> u16 {
        self.row_aliases
            .map_or(index, |aliases| aliases.physical(index.into()) as u16)
    }

    /// Fold what reads only `params` and constants, for a program compiled
    /// for one execution and dropped with it; a fold that errors is not taken
    pub fn with_params(mut self, params: &'a [Value]) -> Self {
        self.params = Some(params);
        self
    }

    /// Resolve a column name to its source (Row1 or Row2)
    fn resolve_column(&self, name: &str) -> Option<ColumnSource> {
        let lower = name.to_lowercase();

        // Direct lookup in primary columns (Row1)
        if let Some(&idx) = self.columns.get(&lower) {
            return Some(ColumnSource::Row1(idx));
        }

        // Try second row if available (Row2)
        if let Some(ref cols2) = self.columns2
            && let Some(&idx) = cols2.get(&lower)
        {
            return Some(ColumnSource::Row2(idx));
        }

        None
    }

    /// Resolve a qualified column name (table.column)
    fn resolve_qualified(&self, table: &str, column: &str) -> Option<ColumnSource> {
        let table_lower = table.to_lowercase();
        let column_lower = column.to_lowercase();

        // A table these columns name has its own columns, and a column named
        // bare, as one a USING or NATURAL join merges; never another table's
        if let Some(table_cols) = self.qualified_columns.get(&table_lower) {
            if let Some(&source) = table_cols.get(&column_lower) {
                return Some(source);
            }
            let spelled = |source: &ColumnSource| {
                !self
                    .qualified_columns
                    .values()
                    .any(|columns| columns.get(&column_lower) == Some(source))
            };
            return self.resolve_column(&column_lower).filter(spelled);
        }

        self.resolve_column(&column_lower)
    }

    /// What a bare or qualified name reads, by the one rule every compiled
    /// name is read by; None for an expression that is not a name
    pub(crate) fn reference(&self, expr: &Expression) -> Option<Reference> {
        let found = |source: Option<ColumnSource>| {
            source.map(|source| match source {
                ColumnSource::Row1(at) if self.repeated.contains(&usize::from(at)) => {
                    Reference::Ambiguous(match expr {
                        Expression::Identifier(id) => id.value.to_string(),
                        other => other.to_string(),
                    })
                }
                source => Reference::Column(source),
            })
        };
        Some(match expr {
            Expression::Identifier(id) => match split_qualified(&id.value_lower) {
                Some((table, column)) => found(self.resolve_qualified(table, column)),
                None => found(self.resolve_column(&id.value_lower)),
            }
            .unwrap_or_else(|| Reference::Missing(id.value.to_string())),
            Expression::QualifiedIdentifier(qid) => {
                let (table, column) = (&qid.qualifier.value_lower, &qid.name.value_lower);
                found(self.resolve_qualified(table, column))
                    .unwrap_or_else(|| Reference::Missing(format!("{table}.{column}")))
            }
            _ => return None,
        })
    }

    /// Check if an expression matches an expression alias
    fn check_expression_alias(&self, expr: &Expression) -> Option<u16> {
        if self.expression_aliases.is_empty() {
            return None;
        }
        self.expression_aliases.get(&ExprKey::of(expr)).copied()
    }
}

/// The error of a subquery of `form` compiled where no prepared plan runs it
fn outside_plan(form: &str) -> CompileError {
    CompileError::UnsupportedExpression(format!("{form} outside a prepared plan"))
}

/// Expression compiler
pub struct ExprCompiler<'a> {
    ctx: &'a CompileContext<'a>,
    /// Guard flag to prevent recursive constant folding
    folding: Cell<bool>,
}

impl<'a> ExprCompiler<'a> {
    pub fn new(ctx: &'a CompileContext<'a>) -> Self {
        Self {
            ctx,
            folding: Cell::new(false),
        }
    }

    /// The prepared id of a subquery block. Only a prepared plan compiles one
    /// into the program; any other caller substitutes its result first
    fn subquery_id(&self, block: &SelectStatement, form: &str) -> Result<u16, CompileError> {
        if !self.ctx.prepared_subqueries {
            return Err(outside_plan(form));
        }
        block
            .prepared
            .ok_or_else(|| CompileError::InvalidExpression(format!("unprepared {form}")))
    }

    /// Compile an expression into a Program
    pub fn compile(&self, expr: &Expression) -> Result<Program, CompileError> {
        #[cfg(feature = "test-failpoints")]
        crate::expr::failpoints::program_compiled();
        let mut builder = ProgramBuilder::new();
        self.compile_expr(expr, &mut builder)?;
        // A subquery a folding step dropped is still one no plan runs
        if !self.ctx.prepared_subqueries && crate::expr::subquery::has_subqueries(expr) {
            return Err(outside_plan("subquery"));
        }
        builder.emit(Op::Return);
        Ok(builder.build())
    }

    /// Flatten chained concatenation operators into a list of operands.
    /// For `a || b || c || d`, returns [a, b, c, d] in order.
    fn flatten_concat_chain_infix<'b>(
        infix: &'b InfixExpression,
        operands: &mut Vec<&'b Expression>,
    ) {
        // Flatten left side
        if let Expression::Infix(left_infix) = &*infix.left {
            if left_infix.op_type == InfixOperator::Concat {
                Self::flatten_concat_chain_infix(left_infix, operands);
            } else {
                operands.push(&infix.left);
            }
        } else {
            operands.push(&infix.left);
        }
        // Flatten right side
        if let Expression::Infix(right_infix) = &*infix.right {
            if right_infix.op_type == InfixOperator::Concat {
                Self::flatten_concat_chain_infix(right_infix, operands);
            } else {
                operands.push(&infix.right);
            }
        } else {
            operands.push(&infix.right);
        }
    }

    /// Try to fold a column-free expression into a constant at compile time.
    /// Compiles the expression into a temporary program, executes it with an empty
    /// row context, and returns the result if successful.
    fn try_fold_constant(&self, expr: &Expression) -> Option<Value> {
        use std::cell::RefCell;

        thread_local! {
            static FOLD_OPS: RefCell<Vec<Op>> = const { RefCell::new(Vec::new()) };
        }

        self.folding.set(true);

        let empty_cols: &[String] = &[];
        let ctx = CompileContext::new(empty_cols, self.ctx.functions);
        let compiler = ExprCompiler::new(&ctx);
        compiler.folding.set(true);

        let ops = FOLD_OPS.with(|ops| std::mem::take(&mut *ops.borrow_mut()));
        let mut builder = ProgramBuilder::reusing(ops);
        let ok = compiler.compile_expr(expr, &mut builder);
        self.folding.set(false);

        ok.ok()?;
        builder.emit(Op::Return);
        let program = builder.build_unoptimized();

        let value = run_fold(&program, self.ctx.params.unwrap_or(&[]));
        let mut spent = program.into_ops();
        spent.clear();
        FOLD_OPS.with(|ops| *ops.borrow_mut() = spent);
        value
    }

    /// Compile an expression, emitting ops to the builder
    fn compile_expr(
        &self,
        expr: &Expression,
        builder: &mut ProgramBuilder,
    ) -> Result<(), CompileError> {
        let start = builder.position();
        let params_loaded = builder.params_loaded();
        self.compile_node(expr, builder)?;
        // What folds once the execution's parameters are known is marked
        // for the program bound to them to fold
        if builder.params_loaded() > params_loaded
            && !self.folding.get()
            && self.ctx.params.is_none()
            && builder.emitted_since(start) > 1
            && foldable(expr, self.ctx, true)
        {
            builder.mark_fold(start);
        }
        if let Some(&column_type) = self
            .ctx
            .read_as
            .and_then(|r| r.get(&(expr as *const Expression as usize)))
        {
            // A value known when compiled is read as the column's type once
            match builder.take_constant_since(start) {
                Some(value) => builder.emit(Op::LoadConst(read_as_column(column_type, value))),
                None => builder.emit(Op::ReadAsColumn(column_type)),
            }
        }
        Ok(())
    }

    fn compile_node(
        &self,
        expr: &Expression,
        builder: &mut ProgramBuilder,
    ) -> Result<(), CompileError> {
        // Check if this expression matches an expression alias (for HAVING)
        if let Some(idx) = self.ctx.check_expression_alias(expr) {
            builder.emit(Op::LoadAggregateResult(idx));
            return Ok(());
        }
        // A derived table names an aggregate's column after it
        if let Some(source) =
            derived_aggregate_column_name(expr).and_then(|name| self.ctx.resolve_column(&name))
        {
            match source {
                ColumnSource::Row1(idx) => builder.emit(Op::LoadColumn(self.ctx.physical(idx))),
                ColumnSource::Row2(idx) => builder.emit(Op::LoadColumn2(idx)),
            }
            return Ok(());
        }

        // Constant folding: if not already folding and expression is column-free
        // and non-trivial, evaluate once at compile time and emit as LoadConst.
        // This optimizes deterministic expressions like ABS(-5) + 1 or UPPER('text').
        // Non-deterministic functions (NOW, RANDOM, etc.) are excluded by is_foldable_expr
        // and handled separately by pushdown's try_eval_constant_expr at query time.
        if !self.folding.get()
            && is_foldable_expr(expr, self.ctx)
            && let Some(value) = self.try_fold_constant(expr)
        {
            builder.emit(Op::LoadConst(value));
            return Ok(());
        }

        match expr {
            // === LITERALS ===
            Expression::IntegerLiteral(_)
            | Expression::FloatLiteral(_)
            | Expression::StringLiteral(_)
            | Expression::BooleanLiteral(_) => {
                if let Some(value) = literal_value(expr) {
                    builder.emit(Op::LoadConst(value));
                }
            }

            Expression::NullLiteral(_) => {
                builder.emit(Op::LoadNull(DataType::Null));
            }

            // === IDENTIFIERS ===
            Expression::Identifier(id) => {
                if let Some(&position) = self
                    .ctx
                    .row2_bindings
                    .and_then(|b| b.get(&(id as *const Identifier as usize)))
                {
                    builder.emit(Op::LoadColumn2(position));
                    return Ok(());
                }
                // CURRENT_DATE, CURRENT_TIME, CURRENT_TIMESTAMP are now parsed as
                // FunctionCall by the parser, so they no longer reach this path.
                // A double-quoted "true" or "false" names a column, not a literal.
                match id.value_lower.as_str() {
                    "true" if !id.quoted => {
                        builder.emit(Op::LoadConst(Value::Boolean(true)));
                        return Ok(());
                    }
                    "false" if !id.quoted => {
                        builder.emit(Op::LoadConst(Value::Boolean(false)));
                        return Ok(());
                    }
                    _ => {}
                }

                self.emit_reference(expr, builder)?;
            }

            Expression::QualifiedIdentifier(_) => {
                self.emit_reference(expr, builder)?;
            }

            Expression::Column(column) => match self.ctx.bound {
                Some(split) => {
                    // The row is chosen on the joined index, then the column within it
                    let (second, at) = match column.index.checked_sub(split) {
                        Some(at) => (true, at),
                        None => (false, column.index),
                    };
                    let at = u16::try_from(at).map_err(|_| {
                        CompileError::InvalidExpression(format!(
                            "column '{}' past the columns a row can hold",
                            column.name
                        ))
                    })?;
                    builder.emit(match second {
                        true => Op::LoadColumn2(at),
                        false if column.name.value_lower == ROWID_SLOT => {
                            Op::LoadRowId(self.ctx.physical(at))
                        }
                        false => Op::LoadColumn(self.ctx.physical(at)),
                    });
                }
                None => {
                    return Err(CompileError::InvalidExpression(format!(
                        "bound column '{}' outside a prepared program",
                        column.name
                    )))
                }
            },

            // === PARAMETERS ===
            Expression::Parameter(param) => {
                let slot = parameter_slot(param)?;
                match self.ctx.params.and_then(|params| params.get(slot as usize)) {
                    Some(value) => builder.emit(Op::LoadConst(value.clone())),
                    None => builder.emit(Op::LoadParam(slot)),
                }
            }

            // === INFIX EXPRESSIONS ===
            Expression::Infix(infix) => {
                self.compile_infix(infix, builder)?;
            }

            // === PREFIX EXPRESSIONS ===
            Expression::Prefix(prefix) => {
                self.compile_prefix(prefix, builder)?;
            }

            // === IN EXPRESSION ===
            Expression::In(in_expr) => {
                self.compile_in(in_expr, builder)?;
            }

            Expression::QuantifiedSet(quantified) => {
                let op = QuantifiedMembers::operator(&quantified.operator).ok_or_else(|| {
                    CompileError::UnsupportedExpression(format!(
                        "{} ANY or ALL",
                        quantified.operator
                    ))
                })?;
                self.compile_expr(&quantified.left, builder)?;
                builder.emit(Op::QuantifiedSet(CompactArc::new(QuantifiedMembers::new(
                    op,
                    quantified.all,
                    CompactArc::clone(&quantified.members),
                    quantified.has_null,
                ))));
            }

            // === BETWEEN EXPRESSION ===
            Expression::Between(between) => {
                self.compile_expr(&between.expr, builder)?;
                self.compile_expr(&between.lower, builder)?;
                self.compile_expr(&between.upper, builder)?;
                if between.not {
                    builder.emit(Op::NotBetween);
                } else {
                    builder.emit(Op::Between);
                }
            }

            // === LIKE EXPRESSION ===
            Expression::Like(like) => {
                self.compile_like(like, builder)?;
            }

            // === CASE EXPRESSION ===
            Expression::Case(case) => {
                self.compile_case(case, builder)?;
            }

            // === CAST EXPRESSION ===
            Expression::Cast(cast) => {
                self.compile_expr(&cast.expr, builder)?;
                // DATE type requires special handling - truncate time to midnight
                if cast.type_name.eq_ignore_ascii_case("DATE") {
                    builder.emit(Op::TruncateToDate);
                } else {
                    let dt = string_to_datatype(&cast.type_name);
                    builder.emit(Op::Cast(dt));
                }
            }

            // === FUNCTION CALL ===
            Expression::FunctionCall(func) => {
                self.compile_function(func, builder)?;
            }

            // === ALIASED EXPRESSION ===
            Expression::Aliased(aliased) => {
                self.compile_expr(&aliased.expression, builder)?;
            }

            // === LIST ===
            Expression::List(_) | Expression::ExpressionList(_) if row_values(expr).is_some() => {
                return Err(CompileError::TypeError(
                    "a row of values stands where one value is read".to_string(),
                ));
            }
            Expression::List(list) => {
                if list.elements.is_empty() {
                    builder.emit(Op::LoadNull(DataType::Null));
                } else {
                    // Compile first item (for single-value IN)
                    self.compile_expr(&list.elements[0], builder)?;
                }
            }

            Expression::ExpressionList(list) => {
                if list.expressions.is_empty() {
                    builder.emit(Op::LoadNull(DataType::Null));
                } else {
                    self.compile_expr(&list.expressions[0], builder)?;
                }
            }

            // === INTERVAL ===
            Expression::IntervalLiteral(literal) => {
                let operand = IntervalOperand {
                    literal,
                    negated: false,
                    by: SmallVec::new(),
                };
                self.compile_interval(&operand, builder)?;
            }

            // === SUBQUERIES ===
            Expression::ScalarSubquery(sq) => {
                let id = self.subquery_id(&sq.subquery, "scalar subquery")?;
                builder.emit(Op::ExecScalarSubquery(id));
            }

            Expression::Exists(exists) => {
                let id = self.subquery_id(&exists.subquery, "EXISTS")?;
                builder.emit(Op::ExecExists(id));
            }

            Expression::AllAny(all_any) => {
                let id = self.subquery_id(&all_any.subquery, "ANY or ALL")?;
                let compare_op =
                    QuantifiedMembers::operator(&all_any.operator).ok_or_else(|| {
                        CompileError::UnsupportedExpression(format!(
                            "ANY or ALL with {}",
                            all_any.operator
                        ))
                    })?;
                if let Some(row) = row_values(&all_any.left) {
                    return self.compile_row_members(id, row.iter(), builder);
                }
                self.compile_expr(&all_any.left, builder)?;
                let all = matches!(all_any.all_any_type, AllAnyType::All);
                builder.emit(Op::ExecQuantified(id, compare_op, all));
            }

            // === WINDOW (not supported in VM, requires special handling) ===
            Expression::Window(_) => {
                return Err(CompileError::UnsupportedExpression(
                    "Window functions require special execution context".to_string(),
                ));
            }

            // === TABLE SOURCES (not expressions) ===
            Expression::TableSource(_)
            | Expression::JoinSource(_)
            | Expression::SubquerySource(_)
            | Expression::ValuesSource(_)
            | Expression::FunctionTableSource(_)
            | Expression::Star(_)
            | Expression::QualifiedStar(_)
            | Expression::Default(_) => {
                return Err(CompileError::InvalidExpression(
                    "unexpected table reference or '*' in expression context".to_string(),
                ));
            }
        }

        Ok(())
    }

    /// Emit the load of the name `expr`, as `CompileContext::reference` reads it
    fn emit_reference(
        &self,
        expr: &Expression,
        builder: &mut ProgramBuilder,
    ) -> Result<(), CompileError> {
        let slot = match expr {
            Expression::Identifier(id) => id.value_lower == ROWID_SLOT,
            Expression::QualifiedIdentifier(q) => q.name.value_lower == ROWID_SLOT,
            _ => false,
        };
        match self.ctx.reference(expr) {
            Some(Reference::Column(ColumnSource::Row1(idx))) if slot => {
                builder.emit(Op::LoadRowId(self.ctx.physical(idx)))
            }
            Some(Reference::Column(ColumnSource::Row1(idx))) => {
                builder.emit(Op::LoadColumn(self.ctx.physical(idx)))
            }
            Some(Reference::Column(ColumnSource::Row2(idx))) => builder.emit(Op::LoadColumn2(idx)),
            Some(Reference::Missing(name)) => return Err(CompileError::ColumnNotFound(name)),
            Some(Reference::Ambiguous(name)) => return Err(CompileError::Ambiguous(name)),
            None => return Err(CompileError::InvalidExpression(expr.to_string())),
        }
        Ok(())
    }

    /// Compile an infix expression
    fn compile_infix(
        &self,
        infix: &InfixExpression,
        builder: &mut ProgramBuilder,
    ) -> Result<(), CompileError> {
        if self.compile_row_comparison(infix, builder)? {
            return Ok(());
        }
        match infix.op_type {
            // Short-circuit AND
            InfixOperator::And => {
                // Compile left side
                self.compile_expr(&infix.left, builder)?;

                // Emit AND with placeholder jump target
                let and_pos = builder.position();
                builder.emit(Op::And(0)); // Placeholder

                // Compile right side
                self.compile_expr(&infix.right, builder)?;

                // Emit finalize
                builder.emit(Op::AndFinalize);

                // Patch jump to skip right side if left is false
                let end_pos = builder.position();
                builder.patch_jump(and_pos as usize, end_pos);
            }

            // Short-circuit OR
            InfixOperator::Or => {
                // Compile left side
                self.compile_expr(&infix.left, builder)?;

                // Emit OR with placeholder jump target
                let or_pos = builder.position();
                builder.emit(Op::Or(0)); // Placeholder

                // Compile right side
                self.compile_expr(&infix.right, builder)?;

                // Emit finalize
                builder.emit(Op::OrFinalize);

                // Patch jump to skip right side if left is true
                let end_pos = builder.position();
                builder.patch_jump(or_pos as usize, end_pos);
            }

            // Comparison operators
            InfixOperator::Equal => {
                self.compile_expr(&infix.left, builder)?;
                self.compile_expr(&infix.right, builder)?;
                builder.emit(Op::Eq);
            }

            InfixOperator::NotEqual => {
                self.compile_expr(&infix.left, builder)?;
                self.compile_expr(&infix.right, builder)?;
                builder.emit(Op::Ne);
            }

            InfixOperator::LessThan => {
                self.compile_expr(&infix.left, builder)?;
                self.compile_expr(&infix.right, builder)?;
                builder.emit(Op::Lt);
            }

            InfixOperator::LessEqual => {
                self.compile_expr(&infix.left, builder)?;
                self.compile_expr(&infix.right, builder)?;
                builder.emit(Op::Le);
            }

            InfixOperator::GreaterThan => {
                self.compile_expr(&infix.left, builder)?;
                self.compile_expr(&infix.right, builder)?;
                builder.emit(Op::Gt);
            }

            InfixOperator::GreaterEqual => {
                self.compile_expr(&infix.left, builder)?;
                self.compile_expr(&infix.right, builder)?;
                builder.emit(Op::Ge);
            }

            // Arithmetic operators
            InfixOperator::Add => {
                if !self.compile_interval_shift(infix, false, builder)? {
                    self.compile_expr(&infix.left, builder)?;
                    self.compile_expr(&infix.right, builder)?;
                    builder.emit(Op::Add);
                }
            }

            InfixOperator::Subtract => {
                if !self.compile_interval_shift(infix, true, builder)? {
                    self.compile_expr(&infix.left, builder)?;
                    self.compile_expr(&infix.right, builder)?;
                    builder.emit(Op::Sub);
                }
            }

            InfixOperator::Multiply => match Self::interval_product(infix)? {
                Some(operand) => {
                    self.compile_interval(&operand, builder)?;
                }
                _ => {
                    self.compile_expr(&infix.left, builder)?;
                    self.compile_expr(&infix.right, builder)?;
                    builder.emit(Op::Mul);
                }
            },

            InfixOperator::Divide | InfixOperator::Modulo => {
                if Self::interval_operand(&infix.left)?.is_some()
                    || Self::interval_operand(&infix.right)?.is_some()
                {
                    return Err(CompileError::TypeError(format!(
                        "an INTERVAL takes no {}",
                        infix.operator
                    )));
                }
                self.compile_expr(&infix.left, builder)?;
                self.compile_expr(&infix.right, builder)?;
                builder.emit(if matches!(infix.op_type, InfixOperator::Divide) {
                    Op::Div
                } else {
                    Op::Mod
                });
            }

            // String concatenation - optimize chained || into single ConcatN
            InfixOperator::Concat => {
                // Flatten chained concatenations: a || b || c -> ConcatN(3)
                let mut operands = Vec::new();
                Self::flatten_concat_chain_infix(infix, &mut operands);

                if operands.len() > 2 && operands.len() <= 255 {
                    // Compile all operands in order
                    for operand in &operands {
                        self.compile_expr(operand, builder)?;
                    }
                    builder.emit(Op::ConcatN(operands.len() as u8));
                } else {
                    // Fallback to binary concat
                    self.compile_expr(&infix.left, builder)?;
                    self.compile_expr(&infix.right, builder)?;
                    builder.emit(Op::Concat);
                }
            }

            // Bitwise operators
            InfixOperator::BitwiseAnd => {
                self.compile_expr(&infix.left, builder)?;
                self.compile_expr(&infix.right, builder)?;
                builder.emit(Op::BitAnd);
            }

            InfixOperator::BitwiseOr => {
                self.compile_expr(&infix.left, builder)?;
                self.compile_expr(&infix.right, builder)?;
                builder.emit(Op::BitOr);
            }

            InfixOperator::BitwiseXor => {
                self.compile_expr(&infix.left, builder)?;
                self.compile_expr(&infix.right, builder)?;
                builder.emit(Op::BitXor);
            }

            InfixOperator::LeftShift => {
                self.compile_expr(&infix.left, builder)?;
                self.compile_expr(&infix.right, builder)?;
                builder.emit(Op::Shl);
            }

            InfixOperator::RightShift => {
                self.compile_expr(&infix.left, builder)?;
                self.compile_expr(&infix.right, builder)?;
                builder.emit(Op::Shr);
            }

            // XOR
            InfixOperator::Xor => {
                self.compile_expr(&infix.left, builder)?;
                self.compile_expr(&infix.right, builder)?;
                builder.emit(Op::Xor);
            }

            // IS / IS NOT
            InfixOperator::Is => {
                self.compile_expr(&infix.left, builder)?;
                // Check if right side is NULL, TRUE, or FALSE
                match &*infix.right {
                    Expression::NullLiteral(_) => {
                        builder.emit(Op::IsNull);
                    }
                    Expression::BooleanLiteral(lit) if lit.value => {
                        builder.emit(Op::IsTrue);
                    }
                    Expression::BooleanLiteral(lit) if !lit.value => {
                        builder.emit(Op::IsFalse);
                    }
                    Expression::Identifier(id) if id.value_lower == "true" => {
                        builder.emit(Op::IsTrue);
                    }
                    Expression::Identifier(id) if id.value_lower == "false" => {
                        builder.emit(Op::IsFalse);
                    }
                    _ => {
                        self.compile_expr(&infix.right, builder)?;
                        builder.emit(Op::IsNotDistinctFrom);
                    }
                }
            }

            InfixOperator::IsNot => {
                self.compile_expr(&infix.left, builder)?;
                match &*infix.right {
                    Expression::NullLiteral(_) => {
                        builder.emit(Op::IsNotNull);
                    }
                    Expression::BooleanLiteral(lit) if lit.value => {
                        builder.emit(Op::IsNotTrue);
                    }
                    Expression::BooleanLiteral(lit) if !lit.value => {
                        builder.emit(Op::IsNotFalse);
                    }
                    Expression::Identifier(id) if id.value_lower == "true" => {
                        builder.emit(Op::IsNotTrue);
                    }
                    Expression::Identifier(id) if id.value_lower == "false" => {
                        builder.emit(Op::IsNotFalse);
                    }
                    _ => {
                        self.compile_expr(&infix.right, builder)?;
                        builder.emit(Op::IsDistinctFrom);
                    }
                }
            }

            InfixOperator::IsDistinctFrom => {
                self.compile_expr(&infix.left, builder)?;
                self.compile_expr(&infix.right, builder)?;
                builder.emit(Op::IsDistinctFrom);
            }

            InfixOperator::IsNotDistinctFrom => {
                self.compile_expr(&infix.left, builder)?;
                self.compile_expr(&infix.right, builder)?;
                builder.emit(Op::IsNotDistinctFrom);
            }

            // Pattern matching via infix
            InfixOperator::Like
            | InfixOperator::ILike
            | InfixOperator::NotLike
            | InfixOperator::NotILike
            | InfixOperator::Glob
            | InfixOperator::NotGlob
            | InfixOperator::Regexp
            | InfixOperator::NotRegexp => {
                use InfixOperator as I;
                let kind = match infix.op_type {
                    I::Glob | I::NotGlob => PatternKind::Glob,
                    I::Regexp | I::NotRegexp => PatternKind::Regexp,
                    op => PatternKind::Like {
                        case_insensitive: matches!(op, I::ILike | I::NotILike),
                        escape: None,
                    },
                };
                self.compile_expr(&infix.left, builder)?;
                self.compile_pattern(&infix.right, kind, builder)?;
                if matches!(
                    infix.op_type,
                    I::NotLike | I::NotILike | I::NotGlob | I::NotRegexp
                ) {
                    builder.emit(Op::Not);
                }
            }

            // JSON operators
            InfixOperator::JsonAccess => {
                // json -> key (returns JSON)
                self.compile_expr(&infix.left, builder)?;
                self.compile_expr(&infix.right, builder)?;
                builder.emit(Op::JsonAccess);
            }

            InfixOperator::JsonAccessText => {
                // json ->> key (returns TEXT)
                self.compile_expr(&infix.left, builder)?;
                self.compile_expr(&infix.right, builder)?;
                builder.emit(Op::JsonAccessText);
            }

            InfixOperator::Index => {
                // Array/JSON index access - treat as JsonAccess
                self.compile_expr(&infix.left, builder)?;
                self.compile_expr(&infix.right, builder)?;
                builder.emit(Op::JsonAccess);
            }

            // Vector distance operator (<=>)
            InfixOperator::VectorDistance => {
                self.compile_vector_operand(&infix.left, builder)?;
                self.compile_vector_operand(&infix.right, builder)?;
                builder.emit(Op::VectorDistanceL2);
            }

            // Other/unknown operators
            InfixOperator::Other => {
                return Err(CompileError::UnsupportedExpression(format!(
                    "Unknown infix operator: {}",
                    infix.operator
                )));
            }
        }

        Ok(())
    }

    /// Compile a prefix expression
    fn compile_prefix(
        &self,
        prefix: &PrefixExpression,
        builder: &mut ProgramBuilder,
    ) -> Result<(), CompileError> {
        if let Some(operand) = Self::interval_sign(prefix)? {
            return self.compile_interval(&operand, builder);
        }
        self.compile_expr(&prefix.right, builder)?;

        match prefix.operator.to_uppercase().as_str() {
            "NOT" => builder.emit(Op::Not),
            "-" => builder.emit(Op::Neg),
            "+" => {} // Unary plus is a no-op
            "~" => builder.emit(Op::BitNot),
            _ => {
                return Err(CompileError::InvalidExpression(format!(
                    "Unknown prefix operator: {}",
                    prefix.operator
                )));
            }
        }

        Ok(())
    }

    /// `expr` as an interval operand; None when it holds no INTERVAL literal
    /// at its top, Err when it multiplies two of them
    fn interval_operand(expr: &Expression) -> Result<Option<IntervalOperand<'_>>, CompileError> {
        match expr {
            Expression::IntervalLiteral(literal) => Ok(Some(IntervalOperand {
                literal,
                negated: false,
                by: SmallVec::new(),
            })),
            Expression::Prefix(prefix) => Self::interval_sign(prefix),
            Expression::Infix(infix) if matches!(infix.op_type, InfixOperator::Multiply) => {
                Self::interval_product(infix)
            }
            _ => Ok(None),
        }
    }

    fn interval_sign(
        prefix: &PrefixExpression,
    ) -> Result<Option<IntervalOperand<'_>>, CompileError> {
        let negate = match prefix.op_type {
            PrefixOperator::Negate => true,
            PrefixOperator::Plus => false,
            _ => return Ok(None),
        };
        Ok(Self::interval_operand(&prefix.right)?.map(|mut operand| {
            operand.negated ^= negate;
            operand
        }))
    }

    fn interval_product(
        infix: &InfixExpression,
    ) -> Result<Option<IntervalOperand<'_>>, CompileError> {
        match (
            Self::interval_operand(&infix.left)?,
            Self::interval_operand(&infix.right)?,
        ) {
            (Some(_), Some(_)) => Err(CompileError::TypeError(
                "an INTERVAL cannot be multiplied by an INTERVAL".to_string(),
            )),
            (Some(mut operand), None) => {
                operand.by.push(&infix.right);
                Ok(Some(operand))
            }
            (None, Some(mut operand)) => {
                operand.by.push(&infix.left);
                Ok(Some(operand))
            }
            (None, None) => Ok(None),
        }
    }

    /// Emits an interval operand's value: the literal's text, or the
    /// product of its multipliers scaled into interval text
    fn compile_interval(
        &self,
        operand: &IntervalOperand<'_>,
        builder: &mut ProgramBuilder,
    ) -> Result<(), CompileError> {
        if !operand.by.is_empty() {
            let step = operand.step()?;
            let count = self.compile_multipliers(operand, builder)?;
            builder.emit(Op::ScaleInterval(step, count));
            return Ok(());
        }
        let text = if operand.negated {
            let step = operand.step()?;
            format!("{} {}", step.quantity, step.unit.name())
        } else {
            format!("{} {}", operand.literal.quantity, operand.literal.unit)
        };
        builder.emit(Op::LoadConst(Value::Text(SmartString::from_string(text))));
        Ok(())
    }

    /// Emits each multiplier and returns their count; the interval op
    /// checks and multiplies them, so a non-number is never a NULL
    fn compile_multipliers(
        &self,
        operand: &IntervalOperand<'_>,
        builder: &mut ProgramBuilder,
    ) -> Result<u8, CompileError> {
        let count = u8::try_from(operand.by.len()).map_err(|_| {
            CompileError::UnsupportedExpression(format!(
                "{} multipliers of one INTERVAL",
                operand.by.len()
            ))
        })?;
        for multiplier in &operand.by {
            self.compile_expr(multiplier, builder)?;
        }
        Ok(count)
    }

    /// Compiles `infix`, a `+` or, with `subtract`, a `-`, when one side is
    /// an interval operand; false when neither is
    fn compile_interval_shift(
        &self,
        infix: &InfixExpression,
        subtract: bool,
        builder: &mut ProgramBuilder,
    ) -> Result<bool, CompileError> {
        let (base, operand) = match (
            Self::interval_operand(&infix.left)?,
            Self::interval_operand(&infix.right)?,
        ) {
            (None, None) => return Ok(false),
            (Some(_), Some(_)) => {
                return Err(CompileError::TypeError(format!(
                    "an INTERVAL takes no {} with another INTERVAL",
                    infix.operator
                )))
            }
            (None, Some(operand)) => (&infix.left, operand),
            (Some(operand), None) if !subtract => (&infix.right, operand),
            (Some(_), None) => {
                return Err(CompileError::TypeError(
                    "nothing can be subtracted from an INTERVAL".to_string(),
                ))
            }
        };
        self.compile_expr(base, builder)?;
        if operand.by.is_empty() {
            self.compile_interval(&operand, builder)?;
            builder.emit(if subtract { Op::Sub } else { Op::Add });
        } else {
            let step = operand.step()?;
            let count = self.compile_multipliers(&operand, builder)?;
            builder.emit(Op::TimestampAddScaledInterval(step, subtract, count));
        }
        Ok(true)
    }

    /// Compile `infix` when a side is a row: two rows of one width compared
    /// value by value, each value read once; false when neither side is one
    fn compile_row_comparison(
        &self,
        infix: &InfixExpression,
        builder: &mut ProgramBuilder,
    ) -> Result<bool, CompileError> {
        let (left, right) = (row_values(&infix.left), row_values(&infix.right));
        if left.is_none() && right.is_none() {
            return Ok(false);
        }
        let op: fn(u16) -> Op = match infix.op_type {
            InfixOperator::Equal => |width| Op::CompareRows(CompareOp::Eq, width),
            InfixOperator::NotEqual => |width| Op::CompareRows(CompareOp::Ne, width),
            InfixOperator::LessThan => |width| Op::CompareRows(CompareOp::Lt, width),
            InfixOperator::LessEqual => |width| Op::CompareRows(CompareOp::Le, width),
            InfixOperator::GreaterThan => |width| Op::CompareRows(CompareOp::Gt, width),
            InfixOperator::GreaterEqual => |width| Op::CompareRows(CompareOp::Ge, width),
            InfixOperator::IsDistinctFrom => |width| Op::RowsDistinct(false, width),
            InfixOperator::IsNotDistinctFrom => |width| Op::RowsDistinct(true, width),
            _ => {
                return Err(CompileError::TypeError(format!(
                    "a row takes no {}",
                    infix.operator
                )))
            }
        };
        // A block a row is compared with holds the comparison, and its one row
        if let (Expression::ScalarSubquery(sq), _, None, Some(row))
        | (_, Expression::ScalarSubquery(sq), Some(row), None) =
            (&*infix.left, &*infix.right, left, right)
        {
            let id = self.subquery_id(&sq.subquery, "row subquery")?;
            self.compile_row_members(id, row.iter(), builder)?;
            return Ok(true);
        }
        let (left, right) = match (left, right) {
            (Some(left), Some(right)) if left.len() == right.len() => (left, right),
            (left, right) => {
                let width = |row: Option<&[Expression]>| row.map_or(1, <[Expression]>::len);
                return Err(CompileError::TypeError(format!(
                    "a row of {} values compared with {} values",
                    width(left),
                    width(right)
                )));
            }
        };
        let width = u16::try_from(left.len()).map_err(|_| {
            CompileError::UnsupportedExpression(format!("a row of {} values", left.len()))
        })?;
        for value in left.iter().chain(right) {
            self.compile_expr(value, builder)?;
        }
        builder.emit(op(width));
        Ok(true)
    }

    /// Compile `row` tested against the members of block `id`
    fn compile_row_members<'e>(
        &self,
        id: u16,
        row: impl ExactSizeIterator<Item = &'e Expression>,
        builder: &mut ProgramBuilder,
    ) -> Result<(), CompileError> {
        let width = u16::try_from(row.len()).map_err(|_| {
            CompileError::UnsupportedExpression(format!("a row of {} values", row.len()))
        })?;
        for value in row {
            self.compile_expr(value, builder)?;
        }
        builder.emit(Op::ExecRowMembers(id, width));
        Ok(())
    }

    /// Compile an IN expression
    fn compile_in(
        &self,
        in_expr: &InExpression,
        builder: &mut ProgramBuilder,
    ) -> Result<(), CompileError> {
        // Check if this is a multi-column IN: (a, b) IN ((1, 2), (3, 4))
        let left_columns: Vec<&Expression> = match &*in_expr.left {
            Expression::List(list) if list.elements.len() > 1 => list.elements.iter().collect(),
            Expression::ExpressionList(list) if list.expressions.len() > 1 => {
                list.expressions.iter().collect()
            }
            _ => Vec::new(),
        };

        if !left_columns.is_empty() {
            // Multi-column IN expression
            return self.compile_multi_column_in(in_expr, &left_columns, builder);
        }

        // The block's members answer, NOT IN keeping UNKNOWN
        if let Expression::ScalarSubquery(sq) = &*in_expr.right {
            let id = self.subquery_id(&sq.subquery, "IN (subquery)")?;
            self.compile_expr(&in_expr.left, builder)?;
            builder.emit(Op::ExecInSubquery(id));
            if in_expr.not {
                builder.emit(Op::Not);
            }
            return Ok(());
        }

        // Single-value IN expression
        // Build the set of values at compile time if possible
        let mut values = ValueSet::default();
        let mut has_null = false;
        let mut all_constant = true;

        // Check if right side is a list of constants
        let constant = |item: &Expression| {
            let value = try_eval_constant(item)?;
            Some(
                match self
                    .ctx
                    .read_as
                    .and_then(|r| r.get(&(item as *const Expression as usize)))
                {
                    Some(&column_type) => crate::expr::constant::read_as_column(column_type, value),
                    None => value,
                },
            )
        };
        match &*in_expr.right {
            Expression::List(list) => {
                for item in &list.elements {
                    match constant(item) {
                        Some(value) => {
                            if value.is_null() {
                                has_null = true;
                            } else {
                                values.insert(value);
                            }
                        }
                        _ => {
                            all_constant = false;
                            break;
                        }
                    }
                }
            }
            Expression::ExpressionList(list) => {
                for item in &list.expressions {
                    match constant(item) {
                        Some(value) => {
                            if value.is_null() {
                                has_null = true;
                            } else {
                                values.insert(value);
                            }
                        }
                        _ => {
                            all_constant = false;
                            break;
                        }
                    }
                }
            }
            _ => {
                all_constant = false;
            }
        }

        if all_constant {
            if values.is_empty() && !has_null {
                // Empty IN list with no NULLs:
                // x IN () -> FALSE (nothing matches)
                // x NOT IN () -> TRUE (x is not in empty set)
                if in_expr.not {
                    builder.emit(Op::LoadConst(Value::Boolean(true)));
                } else {
                    builder.emit(Op::LoadConst(Value::Boolean(false)));
                }
            } else {
                // Optimized: use pre-built HashSet
                self.compile_expr(&in_expr.left, builder)?;
                builder.emit(set_test(values, has_null, in_expr.not));
            }
        } else {
            // An item that is not a constant is compared in turn:
            // left = item OR left = item ..., with IN's NULL rule falling
            // out of OR's
            let items: Vec<&Expression> = match &*in_expr.right {
                Expression::List(list) => list.elements.iter().collect(),
                Expression::ExpressionList(list) => list.expressions.iter().collect(),
                _ => {
                    return Err(CompileError::UnsupportedExpression(
                        "IN over something that is not a list".to_string(),
                    ))
                }
            };
            // The value is evaluated once and judged against every item,
            // so a volatile left side rolls a single time
            if items.is_empty() {
                builder.emit(Op::LoadConst(Value::Boolean(in_expr.not)));
            } else {
                self.compile_expr(&in_expr.left, builder)?;
                for item in &items {
                    self.compile_expr(item, builder)?;
                }
                let count = u32::try_from(items.len()).map_err(|_| {
                    CompileError::UnsupportedExpression(format!(
                        "IN list holds {} items, more than an expression can hold",
                        items.len()
                    ))
                })?;
                builder.emit(Op::InList(count));
                if in_expr.not {
                    builder.emit(Op::Not);
                }
            }
        }

        Ok(())
    }

    /// Compile multi-column IN expression: (a, b) IN ((1, 2), (3, 4))
    fn compile_multi_column_in(
        &self,
        in_expr: &InExpression,
        left_columns: &[&Expression],
        builder: &mut ProgramBuilder,
    ) -> Result<(), CompileError> {
        let tuple_size = left_columns.len();
        let items: &[Expression] = match &*in_expr.right {
            Expression::List(list) => &list.elements,
            Expression::ExpressionList(list) => &list.expressions,
            Expression::ScalarSubquery(sq) => {
                let id = self.subquery_id(&sq.subquery, "IN (subquery)")?;
                self.compile_row_members(id, left_columns.iter().copied(), builder)?;
                if in_expr.not {
                    builder.emit(Op::Not);
                }
                return Ok(());
            }
            _ => {
                return Err(CompileError::UnsupportedExpression(
                    "Dynamic multi-column IN not yet supported in VM".to_string(),
                ))
            }
        };
        let mut rows = Vec::with_capacity(items.len());
        for item in items {
            match row_values(item) {
                Some(row) if row.len() == tuple_size => rows.push(row),
                row => {
                    return Err(CompileError::TypeError(format!(
                        "a row of {} values compared with {} values",
                        tuple_size,
                        row.map_or(1, <[Expression]>::len)
                    )))
                }
            }
        }

        // Extract tuples from right side
        let tuple_values: Option<Vec<Vec<Value>>> = rows
            .iter()
            .map(|row| row.iter().map(try_eval_constant).collect())
            .collect();
        let Some(tuple_values) = tuple_values.filter(|values| !values.is_empty()) else {
            let width = u16::try_from(tuple_size).map_err(|_| {
                CompileError::UnsupportedExpression(format!("a row of {} values", tuple_size))
            })?;
            let count = u32::try_from(rows.len()).map_err(|_| {
                CompileError::UnsupportedExpression(format!(
                    "IN list holds {} items, more than an expression can hold",
                    rows.len()
                ))
            })?;
            for value in left_columns
                .iter()
                .copied()
                .chain(rows.iter().copied().flatten())
            {
                self.compile_expr(value, builder)?;
            }
            builder.emit(Op::InRows(width, count));
            if in_expr.not {
                builder.emit(Op::Not);
            }
            return Ok(());
        };

        // Compile each column expression to push onto stack
        for col in left_columns {
            self.compile_expr(col, builder)?;
        }

        // Emit InTupleSet operation
        builder.emit(Op::InTupleSet {
            tuple_size: tuple_size as u8,
            values: Arc::new(tuple_values),
            negated: in_expr.not,
        });

        Ok(())
    }

    /// Compile a LIKE expression
    fn compile_like(
        &self,
        like: &LikeExpression,
        builder: &mut ProgramBuilder,
    ) -> Result<(), CompileError> {
        self.compile_expr(&like.left, builder)?;

        // Determine case sensitivity and negation from operator
        let op_upper = like.operator.to_uppercase();
        let case_insensitive = op_upper.contains("ILIKE");
        let negated = op_upper.contains("NOT");
        let reads_escape = like.reads_escape();

        // ESCAPE is baked in when it is a literal or folds to one. Anything else
        // is evaluated per row, never dropped.
        let mut runtime_escape: Option<&Expression> = None;
        let escape_char: Option<char> = match like.escape.as_deref() {
            None => None,
            Some(Expression::StringLiteral(lit)) => lit.value.chars().next(),
            Some(escape_expr) => {
                match may_fold(escape_expr, self.ctx)
                    .then(|| self.try_fold_constant(escape_expr))
                    .flatten()
                {
                    Some(Value::Text(text)) => text.chars().next(),
                    _ => {
                        runtime_escape = Some(escape_expr);
                        None
                    }
                }
            }
        };

        if let Some(escape_expr) = runtime_escape.filter(|_| reads_escape) {
            self.compile_expr(&like.pattern, builder)?;
            self.compile_expr(escape_expr, builder)?;
            builder.emit(Op::LikeDynamicEscapeExpr(case_insensitive));
            if negated {
                builder.emit(Op::Not);
            }
            return Ok(());
        }

        let kind = if reads_escape {
            PatternKind::Like {
                case_insensitive,
                escape: escape_char,
            }
        } else if op_upper.contains("GLOB") {
            PatternKind::Glob
        } else {
            PatternKind::Regexp
        };
        self.compile_pattern(&like.pattern, kind, builder)?;
        if negated {
            builder.emit(Op::Not);
        }
        Ok(())
    }

    /// `pattern` and the op matching by it as `kind`: compiled once when the
    /// pattern is known when compiled, else read each time the program runs
    fn compile_pattern(
        &self,
        pattern: &Expression,
        kind: PatternKind,
        builder: &mut ProgramBuilder,
    ) -> Result<(), CompileError> {
        match self.constant_pattern(pattern) {
            Some(text) => builder.emit(kind.constant_op(&text)?),
            None => {
                self.compile_expr(pattern, builder)?;
                builder.emit(kind.dynamic_op());
            }
        }
        Ok(())
    }

    /// The text of a pattern known when compiled: a literal or an expression
    /// that folds, a parameter the program's execution holds among them. None
    /// for NULL, read as the runtime op reads it
    fn constant_pattern(&self, expr: &Expression) -> Option<SmartString> {
        if let Some(text) = Self::extract_pattern_string(expr) {
            return Some(text);
        }
        if self.folding.get() || !may_fold(expr, self.ctx) {
            return None;
        }
        self.try_fold_constant(expr)?
            .as_string()
            .map(SmartString::from_string)
    }

    /// A pattern known when compiled: a literal read as its text form, or a
    /// typed literal by its value. None for a NULL and for an expression read
    /// per row
    fn extract_pattern_string(expr: &Expression) -> Option<SmartString> {
        extract_literal_value(expr)?
            .as_string()
            .map(SmartString::from_string)
    }

    /// Compile a CASE expression
    fn compile_case(
        &self,
        case: &CaseExpression,
        builder: &mut ProgramBuilder,
    ) -> Result<(), CompileError> {
        builder.emit(Op::CaseStart);

        let is_simple = case.value.is_some();
        let mut end_jumps = Vec::new();

        // For simple CASE, compile the operand once
        if let Some(ref operand) = case.value {
            self.compile_expr(operand, builder)?;
        }

        for when_clause in &case.when_clauses {
            if is_simple {
                // Simple CASE: compare the operand, which CaseCompare reads
                // without taking, so it is there for the branch after this
                self.compile_expr(&when_clause.condition, builder)?;
                builder.emit(Op::CaseCompare);
            } else {
                // Searched CASE: evaluate condition
                self.compile_expr(&when_clause.condition, builder)?;
            }

            // Jump to next branch if condition is false
            let when_pos = builder.position();
            builder.emit(Op::CaseWhen(0)); // Placeholder

            // Compile THEN result
            if is_simple {
                builder.emit(Op::Pop); // The operand has served its purpose
            }
            self.compile_expr(&when_clause.then_result, builder)?;

            // Jump to end after THEN
            let then_pos = builder.position();
            builder.emit(Op::CaseThen(0)); // Placeholder
            end_jumps.push(then_pos);

            // Patch WHEN jump to here
            let next_pos = builder.position();
            builder.patch_jump(when_pos as usize, next_pos);
        }

        // Compile ELSE
        if is_simple {
            builder.emit(Op::Pop); // Remove operand
        }
        if let Some(ref else_value) = case.else_value {
            builder.emit(Op::CaseElse);
            self.compile_expr(else_value, builder)?;
        } else {
            builder.emit(Op::LoadNull(DataType::Null));
        }

        // Patch all THEN jumps to end
        let end_pos = builder.position();
        builder.emit(Op::CaseEnd);

        for pos in end_jumps {
            builder.patch_jump(pos as usize, end_pos);
        }

        Ok(())
    }

    /// Compile a function call
    fn compile_function(
        &self,
        func: &FunctionCall,
        builder: &mut ProgramBuilder,
    ) -> Result<(), CompileError> {
        if let Some(error) =
            crate::expr::calls::modifier_outside_aggregate(func, self.ctx.functions)
        {
            return Err(CompileError::InvalidExpression(error));
        }
        let func_name = func.function.to_uppercase();

        // Special handling for certain functions
        match func_name.as_str() {
            "CURRENT_TRANSACTION_ID" => {
                // Context-dependent function - loads from ExecuteContext
                builder.emit(Op::LoadTransactionId);
                return Ok(());
            }
            // A call of several arguments reads each one's flag as a bit,
            // the first the most significant
            "GROUPING" if func.arguments.len() > 1 => {
                let calls = crate::expr::calls::grouping_flag_calls(func);
                for (at, call) in calls.into_iter().enumerate() {
                    if at > 0 {
                        builder.emit(Op::LoadConst(Value::Integer(2)));
                        builder.emit(Op::Mul);
                    }
                    self.compile_expr(
                        &Expression::FunctionCall(Box::new(call.into_owned())),
                        builder,
                    )?;
                    if at > 0 {
                        builder.emit(Op::Add);
                    }
                }
                return Ok(());
            }
            // Over grouped rows a GROUPING() call no alias binds to a flag
            // reads a group of every item: ROLLUP, CUBE and grouping sets bind theirs
            "GROUPING" if self.ctx.over_groups => {
                builder.emit(Op::LoadConst(Value::Integer(0)));
                return Ok(());
            }

            "COALESCE" => {
                // Short-circuit COALESCE: stop evaluation as soon as we find non-null
                // Bytecode pattern:
                //   Eval(Arg1)
                //   JumpIfNotNull(End)  // If not null, jump to end (keep value)
                //   Pop                  // Pop the null value
                //   Eval(Arg2)
                //   JumpIfNotNull(End)
                //   Pop
                //   ...
                //   Eval(ArgN)          // Last arg: keep on stack (null or not)
                //   Label(End)
                if func.arguments.is_empty() {
                    builder.emit(Op::LoadNull(DataType::Null));
                    return Ok(());
                }

                let mut jump_positions = Vec::new();
                let last_idx = func.arguments.len() - 1;

                for (i, arg) in func.arguments.iter().enumerate() {
                    self.compile_expr(arg, builder)?;

                    if i < last_idx {
                        // For all but last: jump to end if not null, else pop and continue
                        let jump_pos = builder.position();
                        builder.emit(Op::JumpIfNotNull(0)); // Placeholder, will patch
                        jump_positions.push(jump_pos);
                        builder.emit(Op::Pop); // Pop the null value
                    }
                    // Last argument: just leave on stack
                }

                // Patch all jumps to point to end
                let end_pos = builder.position();
                for pos in jump_positions {
                    builder.patch_jump(pos as usize, end_pos);
                }

                return Ok(());
            }

            "NULLIF" if func.arguments.len() == 2 => {
                self.compile_expr(&func.arguments[0], builder)?;
                self.compile_expr(&func.arguments[1], builder)?;
                builder.emit(Op::NullIf);
                return Ok(());
            }

            "GREATEST" => {
                for arg in &func.arguments {
                    self.compile_expr(arg, builder)?;
                }
                builder.emit(Op::Greatest(func.arguments.len() as u8));
                return Ok(());
            }

            "LEAST" => {
                for arg in &func.arguments {
                    self.compile_expr(arg, builder)?;
                }
                builder.emit(Op::Least(func.arguments.len() as u8));
                return Ok(());
            }

            _ => {}
        }

        // Get function from registry
        match self.ctx.functions.get_scalar(&func_name) {
            Some(scalar_func) => {
                // Compile arguments
                for arg in &func.arguments {
                    match scalar_func.reads_vectors() {
                        true => self.compile_vector_operand(arg, builder)?,
                        false => self.compile_expr(arg, builder)?,
                    }
                }

                // Try native function pointer for single-arg functions (no dynamic dispatch)
                if func.arguments.len() == 1
                    && let Some(native_fn) = scalar_func.native_fn1()
                {
                    builder.emit(Op::NativeFn1(native_fn));
                    return Ok(());
                }

                // Fallback to dynamic dispatch
                builder.emit(Op::CallScalar {
                    func: scalar_func.into(),
                    arg_count: func.arguments.len() as u8,
                });
                Ok(())
            }
            _ => {
                if self.ctx.functions.is_aggregate(&func_name) {
                    // An aggregate the grouping did not take reads no group here
                    Err(CompileError::InvalidExpression(format!(
                "aggregate function {func_name} is not allowed where the rows are not grouped"
            )))
                } else {
                    Err(CompileError::FunctionNotFound(func_name.to_string()))
                }
            }
        }
    }

    /// Compile an argument a vector function reads: a constant is read as a
    /// vector here, a parameter or what folds over parameters when its
    /// program is bound
    fn compile_vector_operand(
        &self,
        arg: &Expression,
        builder: &mut ProgramBuilder,
    ) -> Result<(), CompileError> {
        let start = builder.position();
        self.compile_expr(arg, builder)?;
        match builder.take_constant_since(start) {
            Some(value) => builder.emit(Op::LoadConst(read_as_vector(value))),
            None if matches!(arg, Expression::Parameter(_)) || builder.folds_since(start) => {
                builder.emit(Op::ReadAsVector)
            }
            None => {}
        }
        Ok(())
    }
}

// ============================================================================
// HELPER FUNCTIONS
// ============================================================================

thread_local! {
    static FOLD_VM: std::cell::RefCell<ExprVM> = std::cell::RefCell::new(ExprVM::new());
    static FOLD_ROW: Row = Row::new();
}

/// The value `program`, which reads no row, gives as a fold runs it; None
/// when it errors, and the fold is not taken
fn run_fold(program: &Program, params: &[Value]) -> Option<Value> {
    FOLD_ROW.with(|empty_row| {
        let exec_ctx = ExecuteContext::new(empty_row).with_run(params, None, None);
        FOLD_VM.with(|vm_cell| {
            let mut vm = vm_cell.borrow_mut();
            let value = vm.execute(program, &exec_ctx).ok();
            vm.release_values();
            value
        })
    })
}

/// The value the ops of a range the compiler marked to fold give, their
/// parameters bound in and their jumps relative to the range; None when it
/// errors, and the ops run per row
pub(crate) fn fold_ops(mut ops: Vec<Op>) -> Option<Value> {
    ops.push(Op::Return);
    run_fold(&Program::new_unoptimized(ops), &[])
}

/// The test of a value against an IN list of the constants `values`, NULL
/// among them when `has_null`; NOT IN when `not`
fn set_test(values: ValueSet, has_null: bool, not: bool) -> Op {
    let set = CompactArc::new(PredicateSet::new(CompactArc::new(values), has_null));
    match not {
        true => Op::NotInSet(set),
        false => Op::InSet(set),
    }
}

/// The set an IN list of the known `values` tests a value against
pub(crate) fn member_set(values: &[&Value]) -> CompactArc<PredicateSet> {
    let mut set = ValueSet::default();
    let mut has_null = false;
    for value in values {
        match value.is_null() {
            true => has_null = true,
            false => {
                set.insert((*value).clone());
            }
        }
    }
    CompactArc::new(PredicateSet::new(CompactArc::new(set), has_null))
}

/// The op that takes the last of `values`, known once the program's
/// execution starts and loaded by the ops before `consumer`, as the compiler
/// builds it from them written as literals: how many it takes, whether it
/// takes `next`, the op after, too, and the op; None when `consumer` reads
/// them as it runs either way
pub(crate) fn bound_consumer(
    consumer: &Op,
    values: &[&Value],
    next: Option<&Op>,
) -> Option<(usize, bool, Op)> {
    match (Consumer::of(consumer)?, values) {
        (Consumer::List(count), values) if values.len() >= count => {
            let set = member_set(&values[values.len() - count..]);
            // NOT IN is the list's test and a NOT after it
            let not = matches!(next, Some(Op::Not));
            Some((
                count,
                not,
                match not {
                    true => Op::NotInSet(set),
                    false => Op::InSet(set),
                },
            ))
        }
        (Consumer::ReadAs(column_type), [.., value]) => Some((
            1,
            false,
            Op::LoadConst(read_as_column(column_type, (*value).clone())),
        )),
        (Consumer::Vector, [.., value]) => {
            Some((1, false, Op::LoadConst(read_as_vector((*value).clone()))))
        }
        (Consumer::EscapedLike(case_insensitive), [.., pattern, escape]) => {
            let Value::Text(escape) = escape else {
                return None;
            };
            let kind = PatternKind::Like {
                case_insensitive,
                escape: Some(escape.chars().next()?),
            };
            let op = kind.constant_op(pattern.as_string()?.as_str()).ok()?;
            Some((2, false, op))
        }
        (Consumer::Pattern(kind), [.., value]) => Some((
            1,
            false,
            kind.constant_op(value.as_string()?.as_str()).ok()?,
        )),
        _ => None,
    }
}

/// Whether `op` takes values loaded before it that [`bound_consumer`]
/// builds again once they are known
pub(crate) fn takes_values(op: &Op) -> bool {
    Consumer::of(op).is_some()
}

/// How many values loaded before `op` it takes, when it takes any
pub(crate) fn values_taken(op: &Op) -> Option<usize> {
    Some(match Consumer::of(op)? {
        Consumer::List(count) => count,
        Consumer::ReadAs(_) | Consumer::Vector | Consumer::Pattern(_) => 1,
        Consumer::EscapedLike(_) => 2,
    })
}

/// An op reading values loaded before it, which the compiler builds
/// otherwise when they are literals
enum Consumer {
    /// An IN list of this many items
    List(usize),
    ReadAs(DataType),
    Vector,
    /// A LIKE whose pattern and escape are read as it runs
    EscapedLike(bool),
    Pattern(PatternKind),
}

impl Consumer {
    fn of(op: &Op) -> Option<Self> {
        Some(match *op {
            Op::InList(count) => Consumer::List(count as usize),
            Op::ReadAsColumn(column_type) => Consumer::ReadAs(column_type),
            Op::ReadAsVector => Consumer::Vector,
            Op::LikeDynamicEscapeExpr(case_insensitive) => Consumer::EscapedLike(case_insensitive),
            ref op => Consumer::Pattern(PatternKind::of_dynamic(op)?),
        })
    }
}

/// What a pattern operator matches by
#[derive(Clone, Copy)]
enum PatternKind {
    Like {
        case_insensitive: bool,
        escape: Option<char>,
    },
    Glob,
    Regexp,
}

impl PatternKind {
    /// The op matching by the pattern `text`, compiled once; an invalid
    /// regular expression is an error
    fn constant_op(self, text: &str) -> Result<Op, CompileError> {
        Ok(match self {
            PatternKind::Regexp => {
                let regex = regex::Regex::new(text).map_err(|e| {
                    CompileError::InvalidExpression(format!("Invalid regex: {}", e))
                })?;
                Op::Regexp(Arc::new(regex))
            }
            PatternKind::Glob => Op::Glob(Arc::new(Pattern::glob(text))),
            PatternKind::Like {
                case_insensitive,
                escape: Some(escape),
            } => {
                let text = like_escape_pattern(text, escape);
                Op::LikeEscape(Arc::new(Pattern::like(&text, case_insensitive)), escape)
            }
            PatternKind::Like {
                case_insensitive,
                escape: None,
            } => Op::Like(Arc::new(Pattern::like(text, case_insensitive))),
        })
    }

    /// The kind `op` matches by, when it is a [`Self::dynamic_op`]
    fn of_dynamic(op: &Op) -> Option<Self> {
        Some(match *op {
            Op::RegexpDynamic => PatternKind::Regexp,
            Op::GlobDynamic => PatternKind::Glob,
            Op::LikeDynamicEscape(case_insensitive, escape) => PatternKind::Like {
                case_insensitive,
                escape: Some(escape),
            },
            Op::LikeDynamic(case_insensitive) => PatternKind::Like {
                case_insensitive,
                escape: None,
            },
            _ => return None,
        })
    }

    /// The op matching by a pattern the program reads when it runs
    fn dynamic_op(self) -> Op {
        match self {
            PatternKind::Regexp => Op::RegexpDynamic,
            PatternKind::Glob => Op::GlobDynamic,
            PatternKind::Like {
                case_insensitive,
                escape: Some(escape),
            } => Op::LikeDynamicEscape(case_insensitive, escape),
            PatternKind::Like {
                case_insensitive,
                escape: None,
            } => Op::LikeDynamic(case_insensitive),
        }
    }
}

/// `pattern` with `escape` read away: whatever follows the escape stands for
/// itself, and a wildcard or backslash so freed keeps the backslash marker
/// `Pattern::like` reads; a trailing escape stands for itself
pub(crate) fn like_escape_pattern(pattern: &str, escape: char) -> String {
    let mut result = String::with_capacity(pattern.len());
    let mut chars = pattern.chars();
    while let Some(c) = chars.next() {
        if c != escape {
            result.push(c);
            continue;
        }
        match chars.next() {
            Some(next) => {
                if next == '%' || next == '_' || next == '\\' {
                    result.push('\\');
                }
                result.push(next);
            }
            None => result.push(c),
        }
    }
    result
}

/// Whether `expr` is worth folding into a constant and may be: an operator,
/// call or cast (a literal is a constant already)
fn is_foldable_expr(expr: &Expression, ctx: &CompileContext) -> bool {
    foldable(expr, ctx, ctx.params.is_some())
}

/// [`is_foldable_expr`] with the parameters known when `params`: what a
/// program binding its execution's parameters folds then
fn foldable(expr: &Expression, ctx: &CompileContext, params: bool) -> bool {
    matches!(
        expr,
        Expression::Infix(_)
            | Expression::Prefix(_)
            | Expression::FunctionCall(_)
            | Expression::Cast(_)
    ) && is_column_free(expr, ctx, params)
        && expression_volatility(expr, ctx.functions) == Volatility::Fixed
}

/// Whether `expr` may be folded into a constant under `ctx`: it reads no
/// column, no slot and no parameter `ctx` does not hold, and answers the
/// same every time
fn may_fold(expr: &Expression, ctx: &CompileContext) -> bool {
    is_column_free(expr, ctx, ctx.params.is_some())
        && expression_volatility(expr, ctx.functions) == Volatility::Fixed
}

/// Check if an expression references no columns (is entirely self-contained);
/// a part read from an aggregated row's slot counts as one, and so does a
/// parameter unless `params` says the values are known
fn is_column_free(expr: &Expression, ctx: &CompileContext, params: bool) -> bool {
    if ctx.check_expression_alias(expr).is_some() {
        return false;
    }
    let is_column_free = |expr: &Expression| is_column_free(expr, ctx, params);
    match expr {
        // Literals are always column-free
        Expression::IntegerLiteral(_)
        | Expression::FloatLiteral(_)
        | Expression::StringLiteral(_)
        | Expression::BooleanLiteral(_)
        | Expression::NullLiteral(_)
        | Expression::IntervalLiteral(_) => true,

        // Identifiers reference columns (not column-free)
        Expression::Identifier(_)
        | Expression::QualifiedIdentifier { .. }
        | Expression::Column(_) => false,

        // Parameters: known only for a program that serves one execution
        Expression::Parameter(_) => params,

        // Binary operations
        Expression::Infix(infix) => is_column_free(&infix.left) && is_column_free(&infix.right),

        // Unary operations
        Expression::Prefix(prefix) => is_column_free(&prefix.right),

        // Function calls (NOW(), UPPER('text'), etc.)
        Expression::FunctionCall(func) => func.arguments.iter().all(is_column_free),

        // CAST
        Expression::Cast(cast) => is_column_free(&cast.expr),

        // CASE WHEN
        Expression::Case(case) => {
            case.value.as_ref().is_none_or(|e| is_column_free(e))
                && case
                    .when_clauses
                    .iter()
                    .all(|wc| is_column_free(&wc.condition) && is_column_free(&wc.then_result))
                && case.else_value.as_ref().is_none_or(|e| is_column_free(e))
        }

        // Subqueries, EXISTS — not column-free
        Expression::ScalarSubquery(_) | Expression::Exists(_) => false,

        // Between
        Expression::Between(between) => {
            is_column_free(&between.expr)
                && is_column_free(&between.lower)
                && is_column_free(&between.upper)
        }

        // Anything else: conservatively assume it references columns
        _ => false,
    }
}

/// The zero-based slot `param` reads; the parser numbers `$n`, `?` and
/// `:name` alike from one. A slot a program cannot address is an error,
/// never another slot
pub(crate) fn parameter_slot(param: &Parameter) -> Result<u32, CompileError> {
    param
        .index
        .checked_sub(1)
        .and_then(|slot| u32::try_from(slot).ok())
        .ok_or_else(|| CompileError::InvalidExpression(format!("Invalid parameter {}", param.name)))
}

/// The value a program loads for a literal; None for any other expression
pub(crate) fn literal_value(expr: &Expression) -> Option<Value> {
    match expr {
        Expression::IntegerLiteral(lit) => Some(Value::Integer(lit.value)),
        Expression::FloatLiteral(lit) => Some(Value::Float(lit.value)),
        Expression::StringLiteral(lit) => Some(string_literal_value(lit)),
        Expression::BooleanLiteral(lit) => Some(Value::Boolean(lit.value)),
        Expression::NullLiteral(_) => Some(Value::Null(DataType::Null)),
        _ => None,
    }
}

/// The values of a row, `(a, b)`: a list of more than one
fn row_values(expr: &Expression) -> Option<&[Expression]> {
    match expr {
        Expression::List(list) if list.elements.len() > 1 => Some(&list.elements),
        Expression::ExpressionList(list) if list.expressions.len() > 1 => Some(&list.expressions),
        _ => None,
    }
}

/// Try to evaluate a constant expression at compile time
fn try_eval_constant(expr: &Expression) -> Option<Value> {
    match expr {
        Expression::IntegerLiteral(lit) => Some(Value::Integer(lit.value)),
        Expression::FloatLiteral(lit) => Some(Value::Float(lit.value)),
        Expression::StringLiteral(lit) => Some(string_literal_value(lit)),
        Expression::BooleanLiteral(lit) => Some(Value::Boolean(lit.value)),
        Expression::NullLiteral(_) => Some(Value::null_unknown()),
        _ => None,
    }
}

// Note: string_to_datatype and expression_to_string are now imported from utils

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::ast::IntegerLiteral;
    use crate::parser::token::{Position, Token, TokenType};

    fn make_token() -> Token {
        Token {
            token_type: TokenType::Integer,
            literal: "1".into(),
            position: Position {
                offset: 0,
                line: 1,
                column: 1,
            },
            quoted: false,
            keyword: None,
        }
    }

    #[test]
    fn test_compile_simple_comparison() {
        let columns = vec!["a".to_string(), "b".to_string()];
        let ctx = CompileContext::with_global_registry(&columns);
        let compiler = ExprCompiler::new(&ctx);

        // a > 5
        let expr = Expression::Infix(InfixExpression {
            token: make_token(),
            left: Box::new(Expression::Identifier(Identifier::new(
                make_token(),
                "a".to_string(),
            ))),
            operator: ">".into(),
            op_type: InfixOperator::GreaterThan,
            right: Box::new(Expression::IntegerLiteral(IntegerLiteral {
                token: make_token(),
                value: 5,
            })),
        });

        let program = compiler.compile(&expr).unwrap();
        assert!(!program.is_empty());
        println!("{}", program.disassemble());
    }

    #[test]
    fn test_compile_and_expression() {
        let columns = vec!["a".to_string(), "b".to_string()];
        let ctx = CompileContext::with_global_registry(&columns);
        let compiler = ExprCompiler::new(&ctx);

        // a > 5 AND b < 10
        let expr = Expression::Infix(InfixExpression {
            token: make_token(),
            left: Box::new(Expression::Infix(InfixExpression {
                token: make_token(),
                left: Box::new(Expression::Identifier(Identifier::new(
                    make_token(),
                    "a".to_string(),
                ))),
                operator: ">".into(),
                op_type: InfixOperator::GreaterThan,
                right: Box::new(Expression::IntegerLiteral(IntegerLiteral {
                    token: make_token(),
                    value: 5,
                })),
            })),
            operator: "AND".into(),
            op_type: InfixOperator::And,
            right: Box::new(Expression::Infix(InfixExpression {
                token: make_token(),
                left: Box::new(Expression::Identifier(Identifier::new(
                    make_token(),
                    "b".to_string(),
                ))),
                operator: "<".into(),
                op_type: InfixOperator::LessThan,
                right: Box::new(Expression::IntegerLiteral(IntegerLiteral {
                    token: make_token(),
                    value: 10,
                })),
            })),
        });

        let program = compiler.compile(&expr).unwrap();
        assert!(!program.is_empty());
        println!("{}", program.disassemble());
    }

    #[test]
    fn a_timestamp_moved_by_an_interval_product_compiles_to_one_op() {
        let columns = vec!["ts".to_string(), "n".to_string()];
        let ctx = CompileContext::with_global_registry(&columns);
        let compiler = ExprCompiler::new(&ctx);
        for (sql, subtract) in [
            ("ts + n * INTERVAL '1 hour'", false),
            ("n * INTERVAL '1 hour' + ts", false),
            ("ts - INTERVAL '1 hour' * n", true),
        ] {
            let expr = crate::parser::Parser::new(sql)
                .parse_expression(crate::parser::precedence::Precedence::Lowest)
                .unwrap();
            let program = compiler.compile(&expr).unwrap();
            let shifts: Vec<_> = program
                .ops()
                .iter()
                .filter_map(|op| match op {
                    Op::TimestampAddScaledInterval(step, s, 1) => Some((*step, *s)),
                    _ => None,
                })
                .collect();
            let step = IntervalStep {
                quantity: 1,
                unit: IntervalUnit::Hour,
            };
            assert_eq!(
                shifts,
                [(step, subtract)],
                "{sql}: {}",
                program.disassemble()
            );
            assert!(
                !program
                    .ops()
                    .iter()
                    .any(|op| matches!(op, Op::ScaleInterval(_, _) | Op::Mul)),
                "{sql}: no interval text per row"
            );
        }
    }

    fn parse(sql: &str) -> Expression {
        crate::parser::Parser::new(sql)
            .parse_expression(crate::parser::precedence::Precedence::Lowest)
            .unwrap()
    }

    #[test]
    fn a_pattern_known_when_compiled_compiles_as_its_literal() {
        let columns = vec!["s".to_string()];
        let params = [Value::text("a!%"), Value::text("^a")];
        let known = CompileContext::with_global_registry(&columns).with_params(&params);
        let plain = CompileContext::with_global_registry(&columns);
        for (sql, literal) in [
            ("s LIKE $1", "s LIKE 'a!%'"),
            ("s NOT ILIKE $1", "s NOT ILIKE 'a!%'"),
            ("s LIKE $1 ESCAPE '!'", "s LIKE 'a!%' ESCAPE '!'"),
            ("s GLOB $1", "s GLOB 'a!%'"),
            ("s REGEXP $2", "s REGEXP '^a'"),
            ("s LIKE 'a' || '%'", "s LIKE 'a%'"),
            ("s NOT GLOB UPPER('a*')", "s NOT GLOB 'A*'"),
        ] {
            let program = ExprCompiler::new(&known).compile(&parse(sql)).unwrap();
            let twin = ExprCompiler::new(&plain).compile(&parse(literal)).unwrap();
            assert_eq!(program.disassemble(), twin.disassemble(), "{sql}");
        }
        let program = ExprCompiler::new(&plain)
            .compile(&parse("s LIKE $1"))
            .unwrap();
        assert!(
            program
                .ops()
                .iter()
                .any(|op| matches!(op, Op::LikeDynamic(false))),
            "a parameter no execution holds is read when the program runs"
        );
    }

    #[test]
    fn a_value_read_as_the_column_type_is_read_once_when_known() {
        let columns = vec!["a".to_string()];
        let params = [Value::text("6")];
        for (sql, ctx_params) in [("a = '6'", None), ("a = $1", Some(&params[..]))] {
            let expr = parse(sql);
            let Expression::Infix(infix) = &expr else {
                panic!("{sql} is a comparison");
            };
            let mut read_as = KeyMap::default();
            read_as.insert(
                &*infix.right as *const Expression as usize,
                DataType::Integer,
            );
            let mut ctx = CompileContext::with_global_registry(&columns).with_read_as(&read_as);
            if let Some(params) = ctx_params {
                ctx = ctx.with_params(params);
            }
            let program = ExprCompiler::new(&ctx).compile(&expr).unwrap();
            let twin_ctx = CompileContext::with_global_registry(&columns);
            let twin = ExprCompiler::new(&twin_ctx)
                .compile(&parse("a = 6"))
                .unwrap();
            assert_eq!(program.disassemble(), twin.disassemble(), "{sql}");
        }
    }

    #[test]
    fn a_time_of_day_folds_to_its_time_on_1970_01_01() {
        let columns = vec!["ts".to_string()];
        for sql in [
            "ts = '12:00:00'",
            "ts IN ('12:00:00', '2024-01-15')",
            "ts = CAST('12:00:00' AS TIMESTAMP)",
            "ts = TIMESTAMP '12:00:00'",
            "ts = CAST('12' || ':00' AS TIMESTAMP)",
        ] {
            let expr = parse(sql);
            let mut read_as = KeyMap::default();
            let mut mark = |e: &Expression| {
                read_as.insert(e as *const Expression as usize, DataType::Timestamp);
            };
            match &expr {
                Expression::Infix(infix) => mark(&infix.right),
                Expression::In(in_expr) => match &*in_expr.right {
                    Expression::List(list) => list.elements.iter().for_each(&mut mark),
                    Expression::ExpressionList(list) => list.expressions.iter().for_each(&mut mark),
                    other => panic!("{sql}: a list, not {other:?}"),
                },
                other => panic!("{sql}: a comparison, not {other:?}"),
            }
            let ctx = CompileContext::with_global_registry(&columns).with_read_as(&read_as);
            let program = ExprCompiler::new(&ctx).compile(&expr).unwrap();
            let shown = program.disassemble();
            let at_run = program.ops().iter().any(|op| {
                matches!(
                    op,
                    Op::ReadAsColumn(DataType::Timestamp) | Op::Cast(DataType::Timestamp)
                )
            });
            assert!(!at_run, "{sql} reads its time when compiled: {shown}");
            if !sql.contains(" IN ") {
                assert!(shown.contains("1970-01-01T12:00:00"), "{sql}: {shown}");
            }
        }
    }
}
