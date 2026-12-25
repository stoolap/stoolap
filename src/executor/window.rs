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

//! Window Function Execution
//!
//! This module implements window function execution for SQL queries.
//!
//! Supports:
//! - ROW_NUMBER() - Sequential row numbering
//! - RANK() - Ranking with gaps
//! - DENSE_RANK() - Ranking without gaps
//! - NTILE(n) - Divides rows into n groups
//! - LEAD(col, offset, default) - Access next row's value
//! - LAG(col, offset, default) - Access previous row's value
//!
//! Window clauses:
//! - OVER () - Entire result set as one partition
//! - OVER (PARTITION BY col) - Partition by column values
//! - OVER (ORDER BY col) - Order within partition

use crate::common::KeyMap;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use smallvec::SmallVec;
use std::cmp::Ordering;
use std::sync::{Arc, OnceLock};

use crate::common::deadline::DeadlineSite;
use crate::common::{CompactVec, SmartString, StringMap};
use crate::core::row_vec::RowVec;
use crate::core::value::NULL_VALUE;
use crate::core::ROWID_SLOT;

/// Stack constant for COUNT(*) accumulation by reference
const COUNT_ONE: Value = Value::Integer(1);

/// The value a window aggregate reads from one row: its argument column,
/// the argument expression evaluated up front, or one per row for COUNT(*)
#[inline(always)]
fn window_argument_value<'a>(
    rows: &'a [(i64, Row)],
    idx: usize,
    arg_col_idx: Option<usize>,
    expression_values: &'a [Value],
) -> &'a Value {
    if let Some(col_idx) = arg_col_idx {
        rows[idx].1.get(col_idx).unwrap_or(&NULL_VALUE)
    } else if !expression_values.is_empty() {
        &expression_values[idx]
    } else {
        &COUNT_ONE
    }
}

/// What a window aggregate reads at each row it accumulates
#[derive(Clone, Copy)]
struct AggregateInput<'a> {
    rows: &'a [(i64, Row)],
    column: Option<usize>,
    values: &'a [Value],
    /// The keys the call's own ORDER BY gives each row, when it orders its input
    keys: Option<&'a [Vec<Value>]>,
    /// The arguments after the first of each row, `width` to a row, when
    /// they are read for each row
    args: &'a [Value],
    width: usize,
}

/// Accumulates the rows of `frame`
#[inline(always)]
fn accumulate_frame(
    agg_func: &mut crate::functions::aggregate::AggregateState,
    frame: &[usize],
    input: AggregateInput,
) {
    let AggregateInput {
        rows,
        column,
        values,
        ..
    } = input;
    match (input.width, input.keys) {
        (0, None) => {
            for &idx in frame {
                agg_func.accumulate(window_argument_value(rows, idx, column, values));
            }
        }
        (0, Some(keys)) => {
            for &idx in frame {
                let value = window_argument_value(rows, idx, column, values);
                agg_func.accumulate_with_sort_key(value, keys[idx].clone());
            }
        }
        (width, keys) => {
            for &idx in frame {
                let value = window_argument_value(rows, idx, column, values);
                let args = &input.args[idx * width..][..width];
                agg_func.accumulate_with_args(value, args, keys.map(|keys| keys[idx].clone()));
            }
        }
    }
}

/// Programs over the rows a window statement reads, each run with the
/// statement's parameters and transaction, and its subqueries
/// answered by the statement's `blocks`
struct RowPrograms<'a> {
    programs: SmallVec<[SharedProgram; 1]>,
    vm: ExprVM,
    ctx: &'a ExecutionContext,
    blocks: Option<&'a dyn SubqueryExecutor>,
}

/// The prefix of the name a window function's result column carries inside
/// the executor: unwritable, so no column a statement names shares it
const WINDOW_COLUMN: &str = "\u{0}wf#";

/// The base column a column reference `expr` reads: the slot of the GROUP
/// BY item it reads when the rows are groups, else the column of its name
fn base_column(
    expr: &Expression,
    col_index_map: &StringMap<usize>,
    group_slots: &KeyMap<ExprKey, usize>,
) -> Option<usize> {
    if let Some(&slot) = group_slots.get(&ExprKey::of(expr)) {
        return Some(slot);
    }
    match expr {
        Expression::Identifier(id) => col_index_map.get(id.value_lower.as_str()).copied(),
        Expression::QualifiedIdentifier(qid) => qualified_index(
            col_index_map,
            &qid.qualifier.value_lower,
            &qid.name.value_lower,
        ),
        _ => None,
    }
}

/// `expr` over `columns` as [`RowPrograms`] compiles it
fn row_program(
    expr: &Expression,
    columns: &[String],
    slots: Option<&KeyMap<ExprKey, usize>>,
    ctx: &ExecutionContext,
    blocks: Option<&dyn SubqueryExecutor>,
) -> Result<SharedProgram> {
    let program = compile_over_slots(
        expr,
        columns,
        global_registry(),
        slots,
        blocks.is_some(),
        Some(slot_params(ctx, blocks)),
    )?;
    Ok(blocks
        .and_then(|blocks| blocks.bind_members(&program))
        .unwrap_or(program))
}

/// One expression's program in a held plan, compiled over its columns by
/// the first run and bound to each run
type HeldProgram = OnceLock<SharedProgram>;

/// The programs of a held plan's window function, one per expression
#[derive(Debug, Default)]
pub(crate) struct WindowPrograms {
    partition: Box<[HeldProgram]>,
    order: Box<[HeldProgram]>,
    argument: [HeldProgram; 1],
    filter: [HeldProgram; 1],
    call_order: Box<[HeldProgram]>,
    default: HeldProgram,
    count: HeldProgram,
    count_once: HeldOnce,
    /// An aggregate's arguments after the first, when read for each row
    args: Box<[HeldProgram]>,
    /// The arguments read once for the call: an aggregate's after its first,
    /// the frame's offsets
    extra: Box<[HeldOnce]>,
    frame_start: HeldOnce,
    frame_end: HeldOnce,
}

/// The programs of a held plan's expression items: those `run_window`
/// computes over the input and over the windows, and each item's own
#[derive(Debug)]
struct ItemPrograms {
    base: Box<[HeldProgram]>,
    ext: Box<[HeldProgram]>,
    items: Box<[HeldProgram]>,
}

/// A prepared statement's window programs, made for the first plan of it
/// and held by every plan made for it after, each run's alike in shape
#[derive(Debug, Default)]
pub(crate) struct HeldWindow(OnceLock<PlanPrograms>);

/// The programs of one plan's shape: each window's, then the items'
#[derive(Debug)]
struct PlanPrograms {
    windows: Box<[Arc<WindowPrograms>]>,
    items: Arc<ItemPrograms>,
}

/// `n` held programs, none compiled yet
fn held_programs(n: usize) -> Box<[HeldProgram]> {
    (0..n).map(|_| HeldProgram::new()).collect()
}

/// `expr`'s program in `held`, compiled over `columns` as [`RowPrograms`]
/// compiles it by the first run, bound to this run's parameters and blocks
fn held_program(
    expr: &Expression,
    held: &HeldProgram,
    columns: &[String],
    slots: Option<&KeyMap<ExprKey, usize>>,
    ctx: &ExecutionContext,
    blocks: Option<&dyn SubqueryExecutor>,
) -> Result<SharedProgram> {
    let program = held_or_compile(held, || {
        compile_over_slots(
            expr,
            columns,
            global_registry(),
            slots,
            blocks.is_some(),
            None,
        )
    })?
    .clone();
    let program = Program::bound(program, slot_params(ctx, blocks));
    Ok(blocks
        .and_then(|blocks| blocks.bind_members(&program))
        .unwrap_or(program))
}

impl<'a> RowPrograms<'a> {
    /// `exprs` over `columns`, a group item or aggregate read from its slot
    /// by identity when `slots` are given; a held plan's from `held`, one
    /// for each expression
    fn compile<'e>(
        exprs: impl IntoIterator<Item = &'e Expression>,
        columns: &[String],
        slots: Option<&KeyMap<ExprKey, usize>>,
        ctx: &'a ExecutionContext,
        blocks: Option<&'a dyn SubqueryExecutor>,
        held: Option<&[HeldProgram]>,
    ) -> Result<Self> {
        let programs = match held {
            Some(held) => exprs
                .into_iter()
                .zip(held)
                .map(|(expr, held)| held_program(expr, held, columns, slots, ctx, blocks))
                .collect::<Result<_>>()?,
            None => exprs
                .into_iter()
                .map(|expr| row_program(expr, columns, slots, ctx, blocks))
                .collect::<Result<_>>()?,
        };
        Ok(Self {
            programs,
            vm: ExprVM::new(),
            ctx,
            blocks,
        })
    }

    /// The first program's value for `row`
    #[inline]
    fn eval(&mut self, row: &Row) -> Result<Value> {
        let exec = run_context(row, self.ctx, self.blocks);
        self.vm.execute(&self.programs[0], &exec)
    }

    /// Each program's value for `row`, in order, into `out`
    #[inline]
    fn eval_into(&mut self, row: &Row, out: &mut Vec<Value>) -> Result<()> {
        let exec = run_context(row, self.ctx, self.blocks);
        out.clear();
        for program in &self.programs {
            out.push(self.vm.execute(program, &exec)?);
        }
        Ok(())
    }
}

/// How a window argument is read: a literal by its value, resolved once
/// for the call; a parameter from the statement; anything else by a
/// program compiled the first time a partition reads it
enum ArgSource {
    Literal(Value),
    Parameter,
    Program(HeldOnce),
}

impl ArgSource {
    fn of(expr: &Expression) -> Self {
        match literal_value(expr) {
            Some(value) => ArgSource::Literal(value),
            None if matches!(expr, Expression::Parameter(_)) => ArgSource::Parameter,
            None => ArgSource::Program(OnceLock::new()),
        }
    }
}

/// A window-function argument that cannot reference row columns, read as
/// its source says and kept for the call
struct ConstArg<'w> {
    expr: &'w Expression,
    source: ArgSource,
    /// The error of an argument that reads the row, raised when it is read
    reads_row: Option<Error>,
    /// Its program when a prepared statement holds it
    held: Option<&'w HeldOnce>,
}

impl<'w> ConstArg<'w> {
    /// `expr`, the argument `what`, a block in it answered by `blocks`, its
    /// program `held` when a prepared statement holds it
    fn new(
        expr: &'w Expression,
        registry: &FunctionRegistry,
        what: &str,
        (blocks, held): (Option<&dyn SubqueryExecutor>, Option<&'w HeldOnce>),
    ) -> Self {
        let source = ArgSource::of(expr);
        let reads_parent = |id| blocks.is_none_or(|blocks| blocks.reads_parent(id));
        let reads_row = match source {
            ArgSource::Program(_) => read_once(expr, registry, what, (false, &reads_parent)).err(),
            ArgSource::Literal(_) | ArgSource::Parameter => None,
        };
        Self {
            expr,
            source,
            reads_row,
            held,
        }
    }

    fn evaluate(
        &self,
        (ctx, blocks): (&ExecutionContext, Option<&dyn SubqueryExecutor>),
    ) -> Result<Value> {
        if let Some(error) = &self.reads_row {
            return Err(error.clone());
        }
        match &self.source {
            ArgSource::Literal(value) => Ok(value.clone()),
            ArgSource::Parameter => evaluate_once(self.expr, Some(ctx)),
            ArgSource::Program(program) => {
                let program = held_once(self.held.unwrap_or(program), self.expr, blocks.is_some())?;
                execute_once(program, Some(ctx), blocks)
            }
        }
    }
}

/// An argument a window function that is no aggregate reads at a row, as
/// it reads its input: LAG and LEAD's offset and default, NTILE's and
/// NTH_VALUE's n
struct RowArg<'w> {
    expr: &'w Expression,
    source: ArgSource,
    /// Its program, as the input's is compiled
    program: OnceLock<Result<SharedProgram>>,
    /// Its program when a prepared statement holds it
    held: Option<&'w HeldProgram>,
}

impl<'w> RowArg<'w> {
    fn new(expr: &'w Expression, held: Option<&'w HeldProgram>) -> Self {
        Self {
            expr,
            source: ArgSource::of(expr),
            program: OnceLock::new(),
            held,
        }
    }

    /// Its program over the input `columns`, a group item or aggregate read
    /// from its slot in `slots`, compiled on first read; None for a literal
    /// or a parameter, read without one
    fn program(
        &self,
        (columns, slots): (&[String], &KeyMap<ExprKey, usize>),
        (ctx, blocks): (&ExecutionContext, Option<&dyn SubqueryExecutor>),
    ) -> Result<Option<&Program>> {
        if !matches!(self.source, ArgSource::Program(_)) {
            return Ok(None);
        }
        let slots = Some(slots);
        let program = self.program.get_or_init(|| match self.held {
            Some(held) => held_program(self.expr, held, columns, slots, ctx, blocks),
            None => row_program(self.expr, columns, slots, ctx, blocks),
        });
        program.as_deref().map(Some).map_err(Clone::clone)
    }

    /// Its value at `row`, `program` the one [`Self::program`] gave
    fn value(
        &self,
        program: Option<&Program>,
        vm: &mut ExprVM,
        row: &Row,
        (ctx, blocks): (&ExecutionContext, Option<&dyn SubqueryExecutor>),
    ) -> Result<Value> {
        match (program, &self.source) {
            (Some(program), _) => vm.execute(program, &run_context(row, ctx, blocks)),
            (None, ArgSource::Literal(value)) => Ok(value.clone()),
            (None, _) => evaluate_once(self.expr, Some(ctx)),
        }
    }
}

/// The programs of a call's [`RowArg`]s, None for one read without one
#[derive(Clone, Copy, Default)]
struct ArgPrograms<'p> {
    count: Option<&'p Program>,
    default: Option<&'p Program>,
}

/// The position of the argument of a window function that is no aggregate
/// counting rows, and its name: NTILE's, LAG and LEAD's offset, NTH_VALUE's n
fn count_argument(function: &str) -> Option<(usize, &'static str)> {
    match function {
        "NTILE" => Some((0, "the bucket count of NTILE")),
        "LEAD" => Some((1, "the offset of LEAD")),
        "LAG" => Some((1, "the offset of LAG")),
        "NTH_VALUE" => Some((1, "the n of NTH_VALUE")),
        _ => None,
    }
}

/// The arguments of one window function call that are not its input:
/// the frame offsets, LAG and LEAD's offset and default, NTILE's and
/// NTH_VALUE's n. Built once per call; each compiles on first read
struct CallArgs<'w> {
    frame_start: Option<ConstArg<'w>>,
    frame_end: Option<ConstArg<'w>>,
    /// NTILE's n, read at the first row of each partition; LAG and LEAD's
    /// offset and NTH_VALUE's n, read at each row
    count: Option<RowArg<'w>>,
    /// The count instead when it is one value for the statement, read once
    count_once: Option<ConstArg<'w>>,
    /// LAG and LEAD's default, read at each row
    default: Option<RowArg<'w>>,
    /// A value function's first argument for each row, when it is not a column
    input: Vec<Value>,
}

/// How a value function reads its first argument at a row: from its column,
/// else from the values read for each row; None when it has neither
#[derive(Clone, Copy)]
struct ValueInput<'a> {
    column: Option<usize>,
    values: &'a [Value],
}

impl ValueInput<'_> {
    #[inline]
    fn at(self, rows: &[(i64, Row)], row_idx: usize) -> Option<Value> {
        match self.column {
            Some(column) => Some(
                rows[row_idx]
                    .1
                    .get(column)
                    .cloned()
                    .unwrap_or_else(Value::null_unknown),
            ),
            None => self.values.get(row_idx).cloned(),
        }
    }
}

impl<'w> CallArgs<'w> {
    /// The arguments of `wf_info`, a block in them answered by `blocks`
    fn of(
        wf_info: &'w WindowFunctionInfo,
        registry: &FunctionRegistry,
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Self {
        let held = wf_info.held.as_deref();
        let offset_of = |bound: &'w WindowFrameBound, held: Option<&'w HeldOnce>| match bound {
            WindowFrameBound::Preceding(expr) | WindowFrameBound::Following(expr) => {
                Some(ConstArg::new(expr, registry, FRAME_OFFSET, (blocks, held)))
            }
            _ => None,
        };
        let frame = wf_info.frame.as_ref();
        let lead_lag = matches!(wf_info.name.as_str(), "LEAD" | "LAG");
        let count = count_argument(&wf_info.name).and_then(|(at, _)| wf_info.arguments.get(at));
        // A count that is one value for the statement reads alike at every row
        let reads_parent = |id| blocks.is_none_or(|blocks| blocks.reads_parent(id));
        let once = count.is_some_and(|expr| {
            super::volatility::statement_constant_in(expr, registry, (true, &reads_parent))
        });
        Self {
            frame_start: frame.and_then(|f| offset_of(&f.start, held.map(|h| &h.frame_start))),
            frame_end: (frame.and_then(|f| f.end.as_ref()))
                .and_then(|end| offset_of(end, held.map(|h| &h.frame_end))),
            count: count
                .filter(|_| !once)
                .map(|expr| RowArg::new(expr, held.map(|h| &h.count))),
            count_once: count.filter(|_| once).map(|expr| {
                let what = count_argument(&wf_info.name).map_or("", |(_, what)| what);
                ConstArg::new(expr, registry, what, (blocks, held.map(|h| &h.count_once)))
            }),
            default: wf_info
                .arguments
                .get(2)
                .filter(|_| lead_lag)
                .map(|expr| RowArg::new(expr, held.map(|h| &h.default))),
            input: Vec::new(),
        }
    }

    /// The programs of the count and the default over the input `columns`,
    /// a group item or aggregate read from its slot in `slots`
    fn programs(
        &self,
        over: (&[String], &KeyMap<ExprKey, usize>),
        read: (&ExecutionContext, Option<&dyn SubqueryExecutor>),
    ) -> Result<ArgPrograms<'_>> {
        let count = self.count.as_ref().map(|arg| arg.program(over, read));
        let default = self.default.as_ref().map(|arg| arg.program(over, read));
        Ok(ArgPrograms {
            count: count.transpose()?.flatten(),
            default: default.transpose()?.flatten(),
        })
    }

    /// Whether the default or the count read a subquery, which only the
    /// statement's blocks answer, so the partitions read them on this thread
    fn reads_blocks(&self) -> bool {
        let once = self.count_once.as_ref().map(|arg| arg.expr);
        [&self.count, &self.default]
            .into_iter()
            .flatten()
            .map(|arg| arg.expr)
            .chain(once)
            .any(Executor::has_subqueries)
    }

    /// LAG and LEAD's default for the current `row`, NULL without one
    fn default_value(
        &self,
        programs: ArgPrograms,
        vm: &mut ExprVM,
        row: &Row,
        read: (&ExecutionContext, Option<&dyn SubqueryExecutor>),
    ) -> Result<Value> {
        match &self.default {
            Some(arg) => arg.value(programs.default, vm, row, read),
            None => Ok(Value::null_unknown()),
        }
    }

    /// The count at `row`, read as `what` of at least `min`; None without one
    fn count_value(
        &self,
        programs: ArgPrograms,
        vm: &mut ExprVM,
        row: &Row,
        (read, what, min): (
            (&ExecutionContext, Option<&dyn SubqueryExecutor>),
            &str,
            i64,
        ),
    ) -> Result<Option<usize>> {
        let value = match (&self.count, &self.count_once) {
            (Some(arg), _) => arg.value(programs.count, vm, row, read)?,
            (None, Some(arg)) => arg.evaluate(read)?,
            (None, None) => return Ok(None),
        };
        window_count(&value, what, min).map(Some)
    }
}

/// Reads a window argument that counts rows (a ROWS frame offset, the
/// offset of LAG and LEAD, the n of NTILE and NTH_VALUE): an INTEGER of at
/// least `min`, read as every INTEGER argument is
fn window_count(value: &Value, what: &str, min: i64) -> Result<usize> {
    match integer_from(value)? {
        Some(n) if n >= min => Ok(usize::try_from(n).unwrap_or(usize::MAX)),
        _ => Err(Error::invalid_argument(format!(
            "{what} must be an integer of at least {min}, got {value}"
        ))),
    }
}

/// Reads a RANGE frame offset, a distance in the units of the ORDER BY:
/// a number of zero or more
fn range_distance(value: &Value) -> Result<f64> {
    let distance = match value {
        Value::Integer(n) => *n as f64,
        Value::Float(f) => *f,
        _ => f64::NAN,
    };
    if distance >= 0.0 {
        Ok(distance)
    } else {
        Err(Error::invalid_argument(format!(
            "a RANGE frame offset must be a number of at least 0, got {value}"
        )))
    }
}

/// How far a frame edge lies from the current row
#[derive(Clone, Copy)]
enum FrameOffset {
    Rows(usize),
    Range(f64),
}

#[derive(Clone, Copy)]
enum FrameEdge {
    UnboundedPreceding,
    Preceding(FrameOffset),
    CurrentRow,
    Following(FrameOffset),
    UnboundedFollowing,
}

/// The frame of one window function call, its offsets read once and the
/// default filled in; `range` makes CURRENT ROW reach the row's peers
struct Frame {
    start: FrameEdge,
    end: FrameEdge,
    range: bool,
}

impl Frame {
    fn read(
        wf_info: &WindowFunctionInfo,
        args: &CallArgs,
        read: (&ExecutionContext, Option<&dyn SubqueryExecutor>),
    ) -> Result<Self> {
        let Some(frame) = &wf_info.frame else {
            let end = if wf_info.order_by.is_empty() {
                FrameEdge::UnboundedFollowing
            } else {
                FrameEdge::CurrentRow
            };
            return Ok(Frame {
                start: FrameEdge::UnboundedPreceding,
                end,
                range: true,
            });
        };
        let range = frame.unit == WindowFrameUnit::Range;
        let offset = |arg: &Option<ConstArg>| -> Result<FrameOffset> {
            let arg = arg
                .as_ref()
                .ok_or_else(|| Error::internal("a frame offset with no argument"))?;
            let value = arg.evaluate(read)?;
            Ok(if range {
                FrameOffset::Range(range_distance(&value)?)
            } else {
                FrameOffset::Rows(window_count(&value, "a ROWS frame offset", 0)?)
            })
        };
        let edge = |bound: &WindowFrameBound, arg: &Option<ConstArg>| -> Result<FrameEdge> {
            Ok(match bound {
                WindowFrameBound::UnboundedPreceding => FrameEdge::UnboundedPreceding,
                WindowFrameBound::Preceding(_) => FrameEdge::Preceding(offset(arg)?),
                WindowFrameBound::CurrentRow => FrameEdge::CurrentRow,
                WindowFrameBound::Following(_) => FrameEdge::Following(offset(arg)?),
                WindowFrameBound::UnboundedFollowing => FrameEdge::UnboundedFollowing,
            })
        };
        Ok(Frame {
            start: edge(&frame.start, &args.frame_start)?,
            end: match &frame.end {
                Some(end) => edge(end, &args.frame_end)?,
                None => FrameEdge::CurrentRow,
            },
            range,
        })
    }

    /// Whether the frame never loses a row as the current row advances,
    /// so an aggregate can accumulate it instead of recomputing
    fn only_grows(&self) -> bool {
        matches!(self.start, FrameEdge::UnboundedPreceding)
            && match self.end {
                FrameEdge::UnboundedPreceding | FrameEdge::Preceding(_) => false,
                // A NULL key frames to its peers, which can end before an earlier row's frame
                FrameEdge::Following(FrameOffset::Range(_)) => false,
                _ => true,
            }
    }
}

/// What the frame bounds of one sorted partition read: its peer groups,
/// and for a RANGE offset each row's first ORDER BY key as a number
/// measured in the sort direction (None for a key that is not a number)
struct PartitionFrames {
    peers: Vec<(usize, usize)>,
    keys: Vec<Option<f64>>,
}

impl PartitionFrames {
    fn new(frame: &Frame, sorted: &[usize], order_by: &ColumnarOrderByValues) -> Self {
        let has_range_offset = |edge: FrameEdge| {
            matches!(
                edge,
                FrameEdge::Preceding(FrameOffset::Range(_))
                    | FrameEdge::Following(FrameOffset::Range(_))
            )
        };
        let keys = if has_range_offset(frame.start) || has_range_offset(frame.end) {
            let sign = if order_by.is_ascending(0) { 1.0 } else { -1.0 };
            sorted
                .iter()
                .map(|&idx| match order_by.get_first(idx) {
                    Some(Value::Integer(i)) => Some(sign * *i as f64),
                    Some(Value::Float(f)) if !f.is_nan() => Some(sign * *f),
                    _ => None,
                })
                .collect()
        } else {
            Vec::new()
        };
        PartitionFrames {
            peers: Executor::precompute_peer_groups(sorted, order_by),
            keys,
        }
    }

    /// The frame of position `i` as a range of positions, end exclusive
    fn bounds(&self, frame: &Frame, i: usize) -> (usize, usize) {
        let len = self.peers.len();
        let start = match frame.start {
            FrameEdge::UnboundedPreceding => 0,
            FrameEdge::CurrentRow if frame.range => self.peers[i].0,
            FrameEdge::CurrentRow => i,
            FrameEdge::Preceding(FrameOffset::Rows(n)) => i.saturating_sub(n),
            FrameEdge::Following(FrameOffset::Rows(n)) => i.saturating_add(n).min(len),
            FrameEdge::Preceding(FrameOffset::Range(d)) => self.first_key_at_least(i, -d),
            FrameEdge::Following(FrameOffset::Range(d)) => self.first_key_at_least(i, d),
            FrameEdge::UnboundedFollowing => len,
        };
        let end = match frame.end {
            FrameEdge::UnboundedPreceding => 0,
            FrameEdge::CurrentRow if frame.range => self.peers[i].1,
            FrameEdge::CurrentRow => i + 1,
            FrameEdge::Preceding(FrameOffset::Rows(n)) => (i + 1).saturating_sub(n),
            FrameEdge::Following(FrameOffset::Rows(n)) => {
                i.saturating_add(n).saturating_add(1).min(len)
            }
            FrameEdge::Preceding(FrameOffset::Range(d)) => self.past_last_key_at_most(i, -d),
            FrameEdge::Following(FrameOffset::Range(d)) => self.past_last_key_at_most(i, d),
            FrameEdge::UnboundedFollowing => len,
        };
        (start, end.max(start))
    }

    /// The first position whose key is at least the current key plus
    /// `shift`; a row without a numeric key starts at its peers. An infinite
    /// key shifted by an infinite distance has every numeric key within it.
    fn first_key_at_least(&self, i: usize, shift: f64) -> usize {
        let Some(current) = self.keys[i] else {
            return self.peers[i].0;
        };
        let bound = current + shift;
        self.keys
            .iter()
            .position(|key| key.is_some_and(|k| k >= bound || bound.is_nan()))
            .unwrap_or(self.keys.len())
    }

    /// One past the last position whose key is at most the current key
    /// plus `shift`; a row without a numeric key ends at its peers
    fn past_last_key_at_most(&self, i: usize, shift: f64) -> usize {
        let Some(current) = self.keys[i] else {
            return self.peers[i].1;
        };
        let bound = current + shift;
        self.keys
            .iter()
            .rposition(|key| key.is_some_and(|k| k <= bound || bound.is_nan()))
            .map_or(0, |j| j + 1)
    }
}

/// Whether this expression yields the same value every time it is evaluated
/// against the same row within the statement
fn expr_is_deterministic(expr: &Expression, registry: &FunctionRegistry) -> bool {
    expression_volatility(expr, registry) != Volatility::PerCall
}
use crate::core::integer::integer_from;
use crate::core::{condition_truth, Error, Result, Row, Value};

/// Type alias for partition keys - stack-allocated for common case (up to 4 columns)
type PartitionKey = SmallVec<[Value; 4]>;

/// Partitions of row indices, each already sorted by its ORDER BY,
/// shared across window functions with the same OVER clause
type SharedSortedPartitions = std::sync::Arc<Vec<Vec<usize>>>;

/// Identity of one ORDER BY item: the expression as written, direction and
/// NULLS placement
type OrderByItemKey = (ExprKey, bool, Option<bool>);
type OrderByKey = SmallVec<[OrderByItemKey; 2]>;

/// Identity of a whole OVER clause: partition items then ORDER BY items
type OverClauseKey = (SmallVec<[ExprKey; 2]>, OrderByKey);

use crate::functions::registry::{global_registry, FunctionRegistry};
use crate::functions::{Volatility, WindowFunction};
use crate::parser::ast::*;
use crate::storage::traits::{QueryResult, Table};

use super::aggregation::{aggregate_extra_args, compile_over_slots, run_context, slot_params};
use super::context::ExecutionContext;
use super::expr_key::ExprKey;
use super::expression::{
    evaluate_once, execute_once, held_once, held_or_compile, literal_value, ExprVM, HeldOnce,
    Program, SharedProgram, SubqueryExecutor,
};
use super::query::{
    bound_sort_inputs, order_by_inputs, refuse_ambiguous_inputs, ColumnSource, OutputLayout,
};
use super::result::{ColumnarResult, ExecutorResult};
use super::utils::{
    build_column_index_map, derived_aggregate_column_name, for_each_qualified_star_column,
    get_table_alias_from_expr, item_name, qualified, qualified_index,
};
use super::volatility::{expression_volatility, read_once, FRAME_OFFSET};
use super::Executor;

/// Wrapper for parallel writes to disjoint indices in a Vec<Value>.
///
/// SAFETY INVARIANT: Each index must be written by at most one thread.
/// In window function computation, each partition writes to its own row indices,
/// which are guaranteed to be disjoint (each row belongs to exactly one partition).
struct ParallelVec {
    ptr: *mut Value,
    len: usize,
}

// SAFETY: ParallelVec is Send because we only write to disjoint indices
// and Value is Send. Each partition writes to its own indices.
unsafe impl Send for ParallelVec {}

// SAFETY: ParallelVec is Sync because parallel writes to disjoint indices
// don't race with each other. Each row index belongs to exactly one partition.
unsafe impl Sync for ParallelVec {}

impl ParallelVec {
    /// Create from a mutable Vec reference.
    /// The Vec must not be accessed through other references while ParallelVec exists.
    #[inline]
    fn new(vec: &mut Vec<Value>) -> Self {
        Self {
            ptr: vec.as_mut_ptr(),
            len: vec.len(),
        }
    }

    /// Write a value at the given index.
    /// SAFETY: No two threads may write to the same index concurrently.
    #[inline]
    fn write(&self, idx: usize, value: Value) {
        debug_assert!(idx < self.len, "index out of bounds");
        // SAFETY: Caller guarantees no concurrent writes to the same index.
        // In window functions, each partition writes to disjoint row indices.
        unsafe {
            *self.ptr.add(idx) = value;
        }
    }
}

/// Information about a window function call in a SELECT list
#[derive(Clone, Debug)]
pub struct WindowFunctionInfo {
    /// The window function name (ROW_NUMBER, RANK, etc.)
    pub name: String,
    /// Arguments to the function (for LEAD, LAG, NTILE)
    pub arguments: Vec<Expression>,
    /// Partition by column names (simple identifiers only, for fast-path lookups)
    pub partition_by: Vec<String>,
    /// Original PARTITION BY expressions (includes function calls, complex exprs)
    pub partition_by_exprs: Vec<Expression>,
    /// Order by expressions
    pub order_by: Vec<OrderByExpression>,
    /// Window frame specification (e.g., ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING)
    pub frame: Option<WindowFrame>,
    /// Result column name (may include alias)
    pub column_name: String,
    /// Whether DISTINCT was specified (for COUNT(DISTINCT col) OVER())
    pub is_distinct: bool,
    /// The aggregate's FILTER (WHERE ...) clause
    pub filter: Option<Box<Expression>>,
    /// The aggregate's own ORDER BY, for an aggregate that orders its input
    pub call_order_by: Box<[OrderByExpression]>,
    /// An aggregate's arguments after the first, read once for the statement
    pub extra_args: Vec<Value>,
    /// The error one of them gave, reported once there is a row to aggregate
    pub extra_error: Option<Error>,
    /// Whether they are read for each row instead, one of them not one
    /// value for the call
    pub(crate) row_args: bool,
    /// The structural identity of its ORDER BY, and of its whole OVER
    /// clause, which caches of sorted values and partitions are keyed by
    pub(crate) order_key: OrderByKey,
    pub(crate) over_key: OverClauseKey,
    /// Its programs when a held plan holds it
    pub(crate) held: Option<Arc<WindowPrograms>>,
}

/// A window result, with the layout its ORDER BY reads when it has one
pub(crate) type WindowOutput = (Box<dyn QueryResult>, Option<OutputLayout>);

/// What a windowed statement computes over rows of known columns, which no
/// row and no run changes: its window functions and how each output
/// column is made of them
pub(crate) struct WindowPlan<'s> {
    /// The statement, a window only its ORDER BY reads added to its items
    stmt: std::borrow::Cow<'s, SelectStatement>,
    /// The items the statement wrote, before the ORDER BY's own windows
    written_items: usize,
    window_functions: Vec<WindowFunctionInfo>,
    /// Every OVER clause shares its partitions, one partition map serving all
    streams: bool,
    col_index_map: StringMap<usize>,
    select_items: Vec<SelectItem>,
    /// The item each output column computes, for the ORDER BY's layout
    item_of: Vec<usize>,
    /// Each item with windows inside it, the windows read as columns
    transformed: Vec<Option<Expression>>,
    /// The input columns, then the windows an expression item reads
    extended_columns: Vec<String>,
    added_wf_names: Vec<String>,
    /// The item programs, when a prepared statement holds them
    held: Option<Arc<ItemPrograms>>,
}

impl WindowPlan<'_> {
    /// This plan holding the programs `held` keeps for its statement, each
    /// compiled by its first run
    fn holding(mut self, held: &HeldWindow) -> Self {
        let PlanPrograms { windows, items } = held.0.get_or_init(|| {
            let windows = (self.window_functions.iter())
                .map(|wf| {
                    Arc::new(WindowPrograms {
                        partition: held_programs(wf.partition_by_exprs.len()),
                        order: held_programs(wf.order_by.len()),
                        call_order: held_programs(wf.call_order_by.len()),
                        args: held_programs(wf.arguments.len().saturating_sub(1)),
                        extra: (1..wf.arguments.len()).map(|_| HeldOnce::new()).collect(),
                        ..WindowPrograms::default()
                    })
                })
                .collect();
            let base = (self.select_items.iter())
                .filter(|item| matches!(item.source, SelectItemSource::Expression(_)))
                .count();
            let items = Arc::new(ItemPrograms {
                base: held_programs(base),
                ext: held_programs(self.transformed.iter().flatten().count()),
                items: held_programs(self.select_items.len()),
            });
            PlanPrograms { windows, items }
        });
        debug_assert_eq!(windows.len(), self.window_functions.len());
        debug_assert_eq!(items.items.len(), self.select_items.len());
        for (wf, held) in self.window_functions.iter_mut().zip(windows.iter()) {
            wf.held = Some(Arc::clone(held));
        }
        self.held = Some(Arc::clone(items));
        self
    }
}

impl std::fmt::Debug for WindowPlan<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WindowPlan")
            .field("windows", &self.window_functions.len())
            .field("items", &self.select_items.len())
            .finish_non_exhaustive()
    }
}

/// What a window index read gives: the rows, sorted or grouped as it read
/// them, or a partition-at-a-time read's whole answer
pub(crate) enum WindowRows {
    Answer(Box<dyn QueryResult>),
    Rows(
        RowVec,
        Option<WindowPreSortedState>,
        Option<WindowPreGroupedState>,
    ),
}

/// Information about a SELECT list item for window function processing
pub struct SelectItem {
    pub output_name: String,
    pub source: SelectItemSource,
}

/// Source of a SELECT item value
#[allow(clippy::large_enum_variant)]
pub enum SelectItemSource {
    BaseColumn(usize),
    /// Window function name - stored in lowercase for O(1) lookup in window_value_map
    WindowFunction(String),
    Expression(Expression),
    /// Expression containing one or more window functions.
    /// Stores (expression, list_of_window_function_names_lowercase).
    /// Each Window node in the expression is replaced with a placeholder identifier
    /// referencing the corresponding name at the same index.
    ExpressionWithWindow(Expression, Vec<String>),
}

/// Pre-sorted state for window function optimization
/// When rows are pre-sorted by an indexed column, we can skip sorting in window functions
#[derive(Clone, Debug)]
pub struct WindowPreSortedState {
    /// Column name that rows are sorted by (lowercase)
    pub column: String,
    /// Whether sorted in ascending order
    pub ascending: bool,
}

/// Columnar layout for ORDER BY values - optimized for sorting performance
///
/// Instead of `Vec<Vec<(Value, bool)>>` (row-oriented, N allocations for N rows),
/// this uses `Vec<Vec<Value>>` (column-oriented, K allocations for K ORDER BY columns).
///
/// Benefits:
/// - Reduces allocations from O(N) to O(K) where K = number of ORDER BY columns
/// - Stores ascending flags once per column instead of once per value
/// - Better cache locality when accessing sort keys across rows
#[derive(Clone, Debug)]
pub struct ColumnarOrderByValues {
    /// Column values: columns[col_idx][row_idx] = value
    columns: Vec<Vec<Value>>,
    /// Ascending flags: one per ORDER BY column
    ascending: Vec<bool>,
    /// Where NULLs sort, one per ORDER BY column: NULLS FIRST / LAST when
    /// given, otherwise last ascending and first descending
    nulls_first: Vec<bool>,
    /// Number of rows
    num_rows: usize,
}

impl ColumnarOrderByValues {
    /// Check if empty
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.num_rows == 0 || self.columns.is_empty()
    }

    /// Get number of columns
    #[inline]
    pub fn num_columns(&self) -> usize {
        self.columns.len()
    }

    /// Get value at (row, column)
    #[inline]
    pub fn get(&self, row_idx: usize, col_idx: usize) -> Option<&Value> {
        self.columns.get(col_idx).and_then(|col| col.get(row_idx))
    }

    /// Get first ORDER BY value for a row
    #[inline]
    pub fn get_first(&self, row_idx: usize) -> Option<&Value> {
        self.get(row_idx, 0)
    }

    /// Get ascending flag for column
    #[inline]
    pub fn is_ascending(&self, col_idx: usize) -> bool {
        self.ascending.get(col_idx).copied().unwrap_or(true)
    }

    /// Whether NULLs sort before non-NULL values in this column
    #[inline]
    pub fn nulls_first(&self, col_idx: usize) -> bool {
        self.nulls_first
            .get(col_idx)
            .copied()
            .unwrap_or_else(|| !self.is_ascending(col_idx))
    }

    /// Compare ORDER BY values of two rows for equality (without cloning)
    /// Returns true if all ORDER BY column values are equal
    #[inline]
    pub fn rows_equal(&self, row_a: usize, row_b: usize) -> bool {
        for col in &self.columns {
            let val_a = col.get(row_a);
            let val_b = col.get(row_b);
            match (val_a, val_b) {
                (Some(a), Some(b)) if a == b => continue,
                (None, None) => continue,
                _ => return false,
            }
        }
        true
    }
}

/// Pre-grouped state for window function PARTITION BY optimization
/// When rows are fetched grouped by an indexed partition column, we can skip hash-based grouping
#[derive(Clone)]
pub struct WindowPreGroupedState {
    /// Each partition's row indices, in the order the index gave them
    pub partitions: Vec<Vec<usize>>,
    /// The column name (lowercase) that the partition map was built from
    pub partition_column: String,
}

impl Executor {
    /// Execute SELECT with window functions
    /// Accepts &[(i64, Row)] to allow RowVec to be passed directly via deref
    /// The window functions ORDER BY reads that no select column is named
    /// for, each as a column named by its identity, so the sort finds it by
    /// that and the projection drops it afterwards
    pub(crate) fn hidden_order_by_windows(stmt: &SelectStatement) -> Vec<Expression> {
        let mut keys: Vec<ExprKey> = Vec::new();
        stmt.order_by
            .iter()
            .map(|ob| &ob.expression)
            .filter(|expr| {
                super::query_classification::QueryClassification::expression_has_window_function(
                    expr,
                )
            })
            .filter_map(|expr| {
                // Named by its identity, which the sort reads, so a visible
                // column that only writes alike is never taken for it
                let key = ExprKey::of(expr);
                let carried = keys.contains(&key)
                    || stmt.columns.iter().any(|c| match c {
                        Expression::Aliased(a) => ExprKey::of(&a.expression) == key,
                        _ => false,
                    });
                if carried {
                    return None;
                }
                keys.push(key);
                let name = key.hidden_column_name();
                let token = crate::parser::token::Token::new(
                    crate::parser::token::TokenType::Identifier,
                    name.clone(),
                    crate::parser::token::Position::default(),
                );
                Some(Expression::Aliased(crate::parser::ast::AliasedExpression {
                    token: token.clone(),
                    expression: Box::new(expr.clone()),
                    alias: crate::parser::ast::Identifier::new(token, name),
                }))
            })
            .collect()
    }

    /// The index read the window functions of `stmt`, reading every row of
    /// a table of `schema`, take where `indexed` says a column has an index:
    /// grouped by the one PARTITION BY column every window shares, else in
    /// the order of the first window's one ORDER BY column when it holds no
    /// NULL. A statement whose subqueries run as `blocks` reads no partition
    /// at a time
    pub(crate) fn window_read(
        stmt: &SelectStatement,
        schema: &crate::core::Schema,
        indexed: impl Fn(&str) -> bool,
        blocks: bool,
    ) -> Option<crate::planner::WindowRead> {
        use crate::planner::WindowRead;
        let pk_columns = schema.primary_key_columns();
        let is_pk = |lower: &str| pk_columns.len() == 1 && pk_columns[0].name_lower == lower;
        let distinct = stmt.distinct || !stmt.distinct_on.is_empty();
        if let Some(column) = Self::extract_window_partition_info(stmt) {
            if !is_pk(&column.to_lowercase()) && !indexed(&column) {
                return None;
            }
            let lazy = stmt.order_by.is_empty()
                && !distinct
                && !blocks
                && stmt.limit.is_some()
                && !Self::windows_hold_subquery(stmt);
            let column = SmartString::from(column.as_str());
            return Some(WindowRead::Partitions { column, lazy });
        }
        let (column, ascending) = Self::extract_window_order_info(stmt)?;
        let lower = column.to_lowercase();
        // The index orders NULLs its own way, so only a column without them
        // gives rows the window takes as sorted
        let no_nulls = is_pk(&lower)
            || schema
                .columns
                .iter()
                .any(|c| c.name_lower == lower && !c.nullable);
        if !no_nulls || !is_pk(&lower) && !indexed(&column) {
            return None;
        }
        let limited = stmt.order_by.is_empty()
            && !distinct
            && Self::is_window_safe_for_limit_pushdown(stmt, &column, ascending);
        let column = SmartString::from(column.as_str());
        Some(WindowRead::Ordered {
            column,
            ascending,
            limited,
        })
    }

    /// The rows `read` takes of `table`, holding `columns`, for the window
    /// functions of `stmt`, by its `plan` or one made now holding the
    /// programs `held` keeps, or a partition-at-a-time read's whole answer;
    /// None when the table cannot read them so in this run. A row decoded
    /// from a volume reads only the columns `needed` marks
    pub(crate) fn read_window_rows(
        &self,
        read: &crate::planner::WindowRead,
        (stmt, plan, held): (
            &SelectStatement,
            Option<&WindowPlan<'_>>,
            Option<&HeldWindow>,
        ),
        ctx: &ExecutionContext,
        table: &dyn Table,
        (columns, needed): (&[String], Option<&[bool]>),
    ) -> Result<Option<WindowRows>> {
        use crate::planner::WindowRead;
        match read {
            WindowRead::Partitions { column, lazy } => {
                if let Some(limit) = lazy.then(|| Self::fetch_limit(stmt, ctx)).flatten() {
                    let made;
                    let plan = match plan {
                        Some(plan) => plan,
                        None => {
                            made = self.window_plan(
                                std::borrow::Cow::Borrowed(stmt),
                                (columns, columns.len(), stmt.columns.len()),
                                &KeyMap::default(),
                                (ctx, None, held),
                            )?;
                            &made
                        }
                    };
                    let answer = self.execute_select_with_window_functions_lazy_partition(
                        plan, ctx, table, columns, column, limit,
                    )?;
                    if let Some(answer) = answer {
                        return Ok(Some(WindowRows::Answer(answer)));
                    }
                }
                let deadline = ctx.deadline_of_call();
                let grouped = table.collect_rows_grouped_by_partition(column, needed, deadline)?;
                let Some(grouped) = grouped else {
                    return Ok(None);
                };
                let mut rows = RowVec::new();
                let mut partitions = Vec::new();
                for (_, partition) in grouped {
                    let start = rows.len();
                    rows.extend(partition);
                    partitions.push((start..rows.len()).collect());
                }
                let grouped = WindowPreGroupedState {
                    partitions,
                    partition_column: column.as_str().to_lowercase(),
                };
                Ok(Some(WindowRows::Rows(rows, None, Some(grouped))))
            }
            WindowRead::Ordered {
                column,
                ascending,
                limited,
            } => {
                let limit = limited
                    .then(|| Self::fetch_limit(stmt, ctx))
                    .flatten()
                    .unwrap_or(usize::MAX);
                let sorted = table.collect_rows_ordered_by_index(
                    column,
                    *ascending,
                    !*ascending,
                    limit,
                    0,
                    needed,
                    ctx.deadline_of_call(),
                )?;
                Ok(sorted.map(|rows| {
                    let sorted = WindowPreSortedState {
                        column: column.as_str().to_lowercase(),
                        ascending: *ascending,
                    };
                    WindowRows::Rows(rows, Some(sorted), None)
                }))
            }
        }
    }

    /// Window functions over `rows` of `columns`, read in the order or the
    /// partitions `sorted` or `grouped` says, the statement's subqueries
    /// answered by its `blocks`, its programs those `held` keeps for it
    pub(crate) fn window_over(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        (rows, columns): (&[(i64, Row)], &[String]),
        (sorted, grouped): (Option<WindowPreSortedState>, Option<WindowPreGroupedState>),
        run: (Option<&dyn SubqueryExecutor>, Option<&HeldWindow>),
    ) -> Result<WindowOutput> {
        self.execute_select_with_window_functions_internal(
            stmt,
            ctx,
            rows,
            columns,
            &KeyMap::default(),
            sorted,
            grouped,
            run,
        )
    }

    /// `window_over` by a plan prepared with the statement
    pub(crate) fn window_by_plan(
        &self,
        plan: &WindowPlan<'_>,
        ctx: &ExecutionContext,
        (rows, columns): (&[(i64, Row)], &[String]),
        order: (Option<WindowPreSortedState>, Option<WindowPreGroupedState>),
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<WindowOutput> {
        Self::named_window_failure(blocks, rows)?;
        self.run_window(
            plan,
            ctx,
            (rows, columns),
            &KeyMap::default(),
            order,
            blocks,
        )
    }

    /// The error a named window the `blocks` read raised, once the windows
    /// run over a row of `rows`
    fn named_window_failure(
        blocks: Option<&dyn SubqueryExecutor>,
        rows: &[(i64, Row)],
    ) -> Result<()> {
        match blocks.and_then(|b| b.window_failure()) {
            Some(e) if !rows.is_empty() => Err(e.clone()),
            _ => Ok(()),
        }
    }

    /// Window functions over the rows
    pub(crate) fn execute_select_with_window_functions(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        base_rows: &[(i64, Row)],
        base_columns: &[String],
    ) -> Result<WindowOutput> {
        self.execute_select_with_window_functions_internal(
            stmt,
            ctx,
            base_rows,
            base_columns,
            &KeyMap::default(),
            None,
            None,
            (None, None),
        )
    }

    /// Window functions over aggregated rows, whose group items and aggregates
    /// are found by identity at `group_slots`, their programs those `held`
    /// keeps for the statement
    pub(crate) fn execute_select_with_window_functions_over_groups(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        (base_rows, base_columns): (&[(i64, Row)], &[String]),
        group_slots: &KeyMap<ExprKey, usize>,
        run: (Option<&dyn SubqueryExecutor>, Option<&HeldWindow>),
    ) -> Result<WindowOutput> {
        self.execute_select_with_window_functions_internal(
            stmt,
            ctx,
            base_rows,
            base_columns,
            group_slots,
            None,
            None,
            run,
        )
    }

    /// Internal implementation with pre-sorted and pre-grouped state parameters
    #[allow(clippy::too_many_arguments)]
    fn execute_select_with_window_functions_internal(
        &self,
        stmt: &SelectStatement,
        ctx: &ExecutionContext,
        base_rows: &[(i64, Row)],
        base_columns: &[String],
        group_slots: &KeyMap<ExprKey, usize>,
        pre_sorted: Option<WindowPreSortedState>,
        pre_grouped: Option<WindowPreGroupedState>,
        (blocks, held): (Option<&dyn SubqueryExecutor>, Option<&HeldWindow>),
    ) -> Result<WindowOutput> {
        // A window over a row reads its named window's parts
        Self::named_window_failure(blocks, base_rows)?;
        // A window function in ORDER BY that the select list does not carry
        // is computed into a column of its own, named after it, which the
        // sort reads and the projection then drops
        let written_items = stmt.columns.len();
        let stmt = Self::with_hidden_order_by_windows(stmt);
        let visible_columns = base_columns.len();

        let plan = self.window_plan(
            stmt,
            (base_columns, visible_columns, written_items),
            group_slots,
            (ctx, blocks, held),
        )?;
        self.run_window(
            &plan,
            ctx,
            (base_rows, base_columns),
            group_slots,
            (pre_sorted, pre_grouped),
            blocks,
        )
    }

    /// `stmt` with each window only its ORDER BY reads added to its items
    fn with_hidden_order_by_windows(
        stmt: &SelectStatement,
    ) -> std::borrow::Cow<'_, SelectStatement> {
        let hidden = Self::hidden_order_by_windows(stmt);
        if hidden.is_empty() {
            return std::borrow::Cow::Borrowed(stmt);
        }
        let mut extended = stmt.clone();
        extended.columns.extend(hidden);
        std::borrow::Cow::Owned(extended)
    }

    /// The window plan of a windowed statement a prepared plan runs, over
    /// rows of `columns`, made once with the statement and holding the
    /// programs `held` keeps for it; None, read nothing, when a run would
    /// change it
    pub(crate) fn prepared_window_plan(
        &self,
        stmt: &SelectStatement,
        columns: &[String],
        ctx: &ExecutionContext,
        held: &HeldWindow,
    ) -> Result<Option<WindowPlan<'static>>> {
        let extended = Self::with_hidden_order_by_windows(stmt).into_owned();
        // An argument after the first that is no literal is read with the
        // run's parameters, a subquery answered, as the plan is made
        let mut windows = Vec::new();
        for item in &extended.columns {
            Self::collect_all_windows_in_expression(item, &mut windows);
        }
        let fixed = windows.iter().all(|window| {
            let arguments = &window.function.arguments;
            super::aggregation::extra_args_literal(arguments)
                && !arguments.iter().any(Executor::has_subqueries)
        });
        if !fixed {
            return Ok(None);
        }
        self.window_plan(
            std::borrow::Cow::Owned(extended),
            (columns, columns.len(), stmt.columns.len()),
            &KeyMap::default(),
            (ctx, None, Some(held)),
        )
        .map(Some)
    }

    /// The window plan of `stmt` over rows of `base_columns`, of which the
    /// first `visible_columns` are the read's own, its first `written_items`
    /// items the ones it wrote; holding the programs `held` keeps for it,
    /// through which it reads each aggregate's later arguments
    fn window_plan<'s>(
        &self,
        stmt: std::borrow::Cow<'s, SelectStatement>,
        (base_columns, visible_columns, written_items): (&[String], usize, usize),
        group_slots: &KeyMap<ExprKey, usize>,
        (ctx, blocks, held): (
            &ExecutionContext,
            Option<&dyn SubqueryExecutor>,
            Option<&HeldWindow>,
        ),
    ) -> Result<WindowPlan<'s>> {
        // Parse window functions from the SELECT list
        let read = held.is_none().then_some((ctx, blocks));
        let window_functions = self.parse_window_functions(&stmt, base_columns, read)?;
        // Over groups each name was bound to its source when the rows were grouped
        if group_slots.is_empty() {
            let parts = window_functions.iter().flat_map(|wf| {
                wf.arguments
                    .iter()
                    .chain(&wf.partition_by_exprs)
                    .chain(wf.order_by.iter().map(|o| &o.expression))
                    .chain(wf.call_order_by.iter().map(|o| &o.expression))
                    .chain(wf.filter.as_deref())
            });
            refuse_ambiguous_inputs(&stmt, base_columns, parts)?;
        }

        // LIMIT pushdown for PARTITION BY queries is safe only when there is
        // no top-level ORDER BY, when every window function shares the same
        // PARTITION BY, and when no OVER clause is volatile. The streamed
        // rows meet the LIMIT before DISTINCT runs, so DISTINCT keeps it off
        let streams = window_functions
            .iter()
            .all(|wf| self.over_clause_is_shareable(wf))
            && stmt.order_by.is_empty()
            && stmt.offset.is_none()
            && !stmt.distinct
            && stmt.distinct_on.is_empty()
            && window_functions
                .iter()
                .any(|wf| !wf.partition_by_exprs.is_empty())
            && Self::all_partitions_match(&window_functions);

        let col_index_map = build_column_index_map(base_columns);

        // Parse the SELECT list to determine output column order
        let laid_out = !stmt.order_by.is_empty() || !stmt.distinct_on.is_empty();
        let mut item_of = Vec::new();
        let select_items = self.parse_select_list_for_window(
            &stmt,
            base_columns,
            visible_columns,
            &window_functions,
            group_slots,
            laid_out.then_some(&mut item_of),
        );

        // Each window inside an expression item is read as a column of its own
        let transformed: Vec<Option<Expression>> = select_items
            .iter()
            .map(|item| match &item.source {
                SelectItemSource::ExpressionWithWindow(expr, wf_names) => {
                    let mut counter = 0;
                    Some(Self::replace_windows_with_identifiers(
                        expr,
                        wf_names,
                        &mut counter,
                    ))
                }
                _ => None,
            })
            .collect();
        let mut extended_columns = base_columns.to_vec();
        let mut added_wf_names: Vec<String> = Vec::new();
        for item in &select_items {
            if let SelectItemSource::ExpressionWithWindow(_, wf_names) = &item.source {
                for wf_name in wf_names {
                    if !added_wf_names.contains(wf_name) {
                        extended_columns.push(wf_name.clone());
                        added_wf_names.push(wf_name.clone());
                    }
                }
            }
        }
        let plan = WindowPlan {
            stmt,
            written_items,
            window_functions,
            streams,
            col_index_map,
            select_items,
            item_of,
            transformed,
            extended_columns,
            added_wf_names,
            held: None,
        };
        let Some(held) = held else {
            return Ok(plan);
        };
        let mut plan = plan.holding(held);
        for wf in &mut plan.window_functions {
            if global_registry().is_aggregate(&wf.name) && !wf.row_args {
                let later = wf.arguments.get(1..).unwrap_or_default();
                let held = wf.held.as_deref().map(|held| &*held.extra);
                let read = aggregate_extra_args(later, Some(ctx), blocks, held)?;
                (wf.extra_args, wf.extra_error) = read;
            }
        }
        Ok(plan)
    }

    /// The window functions of `plan` over `base_rows`, read in the order or
    /// the partitions `pre_sorted` or `pre_grouped` says, the statement's
    /// subqueries answered by its `blocks`
    fn run_window(
        &self,
        plan: &WindowPlan<'_>,
        ctx: &ExecutionContext,
        (base_rows, base_columns): (&[(i64, Row)], &[String]),
        group_slots: &KeyMap<ExprKey, usize>,
        (pre_sorted, pre_grouped): (Option<WindowPreSortedState>, Option<WindowPreGroupedState>),
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<WindowOutput> {
        let stmt = &*plan.stmt;
        let written_items = plan.written_items;
        let window_functions = &plan.window_functions;
        if window_functions.is_empty() {
            // No window functions found, return base result
            let mut rows = RowVec::with_capacity(base_rows.len());
            for (id, row) in base_rows.iter() {
                rows.push((*id, row.clone()));
            }
            let layout = (!stmt.order_by.is_empty() || !stmt.distinct_on.is_empty())
                .then(|| OutputLayout::of_input(base_columns));
            return Ok((
                Box::new(ExecutorResult::new(base_columns.to_vec(), rows)),
                layout,
            ));
        }

        // LIMIT pushdown for PARTITION BY queries, as the plan admits it
        if plan.streams
            && let Some(limit_val) = super::row_count::rows_needed(stmt, ctx)
            && limit_val > 0
        {
            // Streaming runs without an ORDER BY, which reads no layout
            let result = self.execute_select_with_window_functions_streaming(
                plan,
                ctx,
                base_rows,
                base_columns,
                group_slots,
                limit_val,
                blocks,
            )?;
            return Ok((result, None));
        }

        let col_index_map = &plan.col_index_map;

        // Step 1: Compute all window function values upfront
        // OPTIMIZATION: Use KeyMap for fastest lookups with trusted keys

        // OPTIMIZATION: Precompute ORDER BY values ONCE for each unique ORDER BY clause
        // This avoids redundant computation when multiple window functions share the same ORDER BY
        // We use a Vec for the cache since the number of unique ORDER BY clauses is typically small
        // NOTE: We use string representation for semantic comparison because PartialEq on expressions
        // compares token positions, making structurally identical expressions from different window
        // functions appear different.
        let mut order_by_cache: Vec<(OrderByKey, ColumnarOrderByValues)> = Vec::new();
        for wf in window_functions {
            if !wf.order_by.is_empty() {
                // Create a semantic key from the ORDER BY expressions (ignores token positions)
                let cache_key = &wf.order_key;
                // Check if this ORDER BY clause is already in the cache
                let already_cached = order_by_cache.iter().any(|(key, _)| key == cache_key);
                if !already_cached {
                    let precomputed = self.precompute_order_by_values(
                        wf,
                        base_rows,
                        base_columns,
                        col_index_map,
                        group_slots,
                        ctx,
                        blocks,
                    )?;
                    order_by_cache.push((cache_key.clone(), precomputed));
                }
            }
        }

        let mut window_value_map: StringMap<Vec<Value>> = StringMap::new();
        // Sorted partitions shared across window functions with the same
        // OVER clause (K functions pay one map build and one sort)
        let mut partition_cache: Vec<(OverClauseKey, SharedSortedPartitions)> = Vec::new();
        for wf in window_functions {
            ctx.charge(DeadlineSite::Window, base_rows.len())?;
            let window_values = self.compute_window_function(
                wf,
                base_rows,
                base_columns,
                col_index_map,
                group_slots,
                ctx,
                pre_sorted.as_ref(),
                pre_grouped.as_ref(),
                &order_by_cache,
                &mut partition_cache,
                blocks,
            )?;
            window_value_map.insert(wf.column_name.to_lowercase(), window_values);
        }

        // Step 2: Build output columns and rows based on the SELECT list
        // The result should respect the SELECT list order, not just append window functions
        let laid_out = !stmt.order_by.is_empty() || !stmt.distinct_on.is_empty();
        let select_items = &plan.select_items;
        let item_of = &plan.item_of;
        let result_columns: Vec<String> = select_items
            .iter()
            .map(|item| item.output_name.clone())
            .collect();

        // Step 3: Build result using COLUMNAR storage
        // OPTIMIZATION: Instead of allocating one Row per result row, we store data column-major
        // and use ColumnarResult which materializes rows lazily with a single reused buffer.
        // This reduces allocations from O(num_rows) to O(num_columns).
        let num_rows = base_rows.len();
        let extended_columns = &plan.extended_columns;
        let added_wf_names = &plan.added_wf_names;

        // Collect Expression items (with base_columns) and their indices
        let base_expr_items: Vec<(usize, &Expression)> = select_items
            .iter()
            .enumerate()
            .filter_map(|(i, item)| {
                if let SelectItemSource::Expression(expr) = &item.source {
                    Some((i, expr))
                } else {
                    None
                }
            })
            .collect();

        // Collect ExpressionWithWindow transformed expressions and their indices
        let ext_expr_items: Vec<(usize, &Expression)> = plan
            .transformed
            .iter()
            .enumerate()
            .filter_map(|(i, transformed)| transformed.as_ref().map(|t| (i, t)))
            .collect();

        // Pre-compile base expressions (Expression items with base_columns)
        // CRITICAL: Propagate compilation errors instead of silently producing NULLs
        let base_exprs: Vec<Expression> =
            base_expr_items.iter().map(|(_, e)| (*e).clone()).collect();
        let mut base_eval = if !base_exprs.is_empty() {
            Some(RowPrograms::compile(
                &base_exprs,
                base_columns,
                Some(group_slots),
                ctx,
                blocks,
                plan.held.as_ref().map(|held| &*held.base),
            )?)
        } else {
            None
        };

        // Pre-compile extended expressions (ExpressionWithWindow with extended_columns)
        // CRITICAL: Propagate compilation errors instead of silently producing NULLs
        let ext_exprs: Vec<Expression> = ext_expr_items.iter().map(|(_, e)| (*e).clone()).collect();
        let mut ext_eval = if !ext_exprs.is_empty() {
            Some(RowPrograms::compile(
                &ext_exprs,
                extended_columns,
                Some(group_slots),
                ctx,
                blocks,
                plan.held.as_ref().map(|held| &*held.ext),
            )?)
        } else {
            None
        };

        // OPTIMIZATION: Pre-allocate ext_values buffer for extended expressions
        let ext_values_capacity = if !ext_expr_items.is_empty() {
            base_rows.first().map_or(0, |r| r.1.len()) + added_wf_names.len()
        } else {
            0
        };
        // One row buffer reused for every evaluated row. Handing the buffer to
        // the Row and taking it back with `mem::take` left a zero-capacity
        // vector behind, so each row paid two allocations to rebuild it.
        let mut ext_row = Row::from_compact_vec(CompactVec::with_capacity(ext_values_capacity));
        let mut ext_results: Vec<Value> = Vec::with_capacity(ext_expr_items.len());
        let mut base_results: Vec<Value> = Vec::with_capacity(base_expr_items.len());

        // Number of output columns
        let num_items = select_items.len();

        // COLUMNAR STORAGE OPTIMIZATION: Build columns in column-major order
        // This is more cache-efficient than row-by-row iteration and enables
        // moving window function Vecs directly (zero-copy for window results).
        //
        // Phase 1: Build non-expression columns (WindowFunction, BaseColumn)
        // Phase 2: Fill expression columns row-by-row (requires evaluation)
        let mut column_data: Vec<Vec<Value>> = Vec::with_capacity(num_items);

        // Track which window functions are used in expressions (need to keep them)
        let wf_names_in_exprs: std::collections::HashSet<&str> =
            added_wf_names.iter().map(|s| s.as_str()).collect();

        // Phase 1: Build columns for WindowFunction and BaseColumn items
        // Expression columns get placeholder Vecs (filled in Phase 2)
        for item in select_items {
            match &item.source {
                SelectItemSource::WindowFunction(wf_name_lower) => {
                    // OPTIMIZATION: Move or clone the entire Vec at once
                    // If this window function is also used in an expression, we need to keep it
                    if wf_names_in_exprs.contains(wf_name_lower.as_str()) {
                        // Clone the entire Vec (more cache-efficient than element-by-element)
                        let values = window_value_map
                            .get(wf_name_lower)
                            .cloned()
                            .unwrap_or_else(|| vec![NULL_VALUE; num_rows]);
                        column_data.push(values);
                    } else {
                        // Move the Vec directly (zero-copy)
                        let values = window_value_map
                            .remove(wf_name_lower)
                            .unwrap_or_else(|| vec![NULL_VALUE; num_rows]);
                        column_data.push(values);
                    }
                }
                SelectItemSource::BaseColumn(base_col_idx) => {
                    // OPTIMIZATION: Build base column in one pass (column-wise)
                    let mut values = Vec::with_capacity(num_rows);
                    for (_, base_row) in base_rows {
                        values.push(base_row.get(*base_col_idx).cloned().unwrap_or(NULL_VALUE));
                    }
                    column_data.push(values);
                }
                SelectItemSource::Expression(_) | SelectItemSource::ExpressionWithWindow(_, _) => {
                    // Placeholder - will be filled in Phase 2
                    column_data.push(vec![NULL_VALUE; num_rows]);
                }
            }
        }

        // Phase 2: Fill expression columns row-by-row (requires evaluation)
        let has_expressions = !base_expr_items.is_empty() || !ext_expr_items.is_empty();
        if has_expressions {
            for (row_idx, (_, base_row)) in base_rows.iter().enumerate() {
                ctx.charge(DeadlineSite::Window, 1)?;
                // Evaluate base expressions and update their column values
                if let Some(ref mut eval) = base_eval {
                    eval.eval_into(base_row, &mut base_results)?;
                    for (eval_idx, (item_idx, _)) in base_expr_items.iter().enumerate() {
                        if eval_idx < base_results.len() {
                            column_data[*item_idx][row_idx] = base_results[eval_idx].clone();
                        }
                    }
                }

                // Evaluate extended expressions (if any) and update their column values
                if !ext_expr_items.is_empty()
                    && let Some(ref mut eval) = ext_eval
                {
                    ext_row.clear();
                    ext_row.extend_from_slice(base_row.as_slice());
                    for wf_name in added_wf_names {
                        let wf_value = window_value_map
                            .get(wf_name)
                            .and_then(|vals| vals.get(row_idx).cloned())
                            .unwrap_or(NULL_VALUE);
                        ext_row.push(wf_value);
                    }

                    ext_results.clear();
                    eval.eval_into(&ext_row, &mut ext_results)?;
                    for (eval_idx, (item_idx, _)) in ext_expr_items.iter().enumerate() {
                        if eval_idx < ext_results.len() {
                            column_data[*item_idx][row_idx] = ext_results[eval_idx].clone();
                        }
                    }
                }
            }
        }

        // Every input column ORDER BY reads that no output column copies is
        // carried for the sort, which the expected-column trim then drops
        let (mut result_columns, mut column_data) = (result_columns, column_data);
        let mut sources: super::query::LayoutSources = select_items
            .iter()
            .zip(item_of)
            .map(|(select_item, &item)| ColumnSource {
                item: (item < written_items).then_some(item),
                input: match select_item.source {
                    SelectItemSource::BaseColumn(idx) => Some(idx),
                    _ => (stmt.columns.get(item))
                        .and_then(|item| super::aggregation::hidden_item_slot(item, group_slots)),
                },
            })
            .collect();
        let bound = bound_sort_inputs(stmt, base_columns, group_slots);
        let inputs = order_by_inputs(stmt, base_columns, &bound)
            .unwrap_or_else(|| (0..base_columns.len()).collect());
        for idx in inputs {
            if sources.iter().any(|source| source.input == Some(idx)) {
                continue;
            }
            result_columns.push(base_columns[idx].clone());
            column_data.push(
                base_rows
                    .iter()
                    .map(|(_, row)| row.get(idx).cloned().unwrap_or_else(Value::null_unknown))
                    .collect(),
            );
            sources.push(ColumnSource {
                item: None,
                input: Some(idx),
            });
        }
        // A GROUPING() call or an aggregate ORDER BY or DISTINCT ON writes
        // reads its group's value from a column named after the call
        for (key, slot) in super::aggregation::sort_key_call_slots(stmt, group_slots) {
            result_columns.push(key.hidden_column_name());
            column_data.push(
                base_rows
                    .iter()
                    .map(|(_, row)| row.get(slot).cloned().unwrap_or_else(Value::null_unknown))
                    .collect(),
            );
            sources.push(ColumnSource {
                item: None,
                input: Some(slot),
            });
        }
        let layout = laid_out.then(|| OutputLayout {
            input_columns: crate::common::CompactArc::new(base_columns.to_vec()),
            sources,
            bound,
        });
        // The rows reach the statement's ORDER BY in row id order, which its
        // ties keep, whatever order the windows read them in
        if laid_out && group_slots.is_empty() && !base_rows.is_sorted_by_key(|(id, _)| *id) {
            let mut order: Vec<usize> = (0..num_rows).collect();
            order.sort_by_key(|&i| base_rows[i].0);
            // Each cycle of the order moved in place: row `k` takes row
            // `order[k]`'s values, in every column
            let mut placed = vec![false; num_rows];
            for start in 0..num_rows {
                let mut k = start;
                while !placed[k] {
                    placed[k] = true;
                    let from = order[k];
                    if from == start {
                        break;
                    }
                    for column in &mut column_data {
                        column.swap(k, from);
                    }
                    k = from;
                }
            }
        }

        // Return ColumnarResult which materializes rows lazily with zero per-row allocation
        Ok((
            Box::new(ColumnarResult::new(result_columns, column_data)),
            layout,
        ))
    }

    /// Streaming execution for window functions with LIMIT pushdown
    /// Processes partitions one at a time and stops early when LIMIT is reached
    #[allow(clippy::too_many_arguments)]
    fn execute_select_with_window_functions_streaming(
        &self,
        plan: &WindowPlan<'_>,
        ctx: &ExecutionContext,
        base_rows: &[(i64, Row)],
        base_columns: &[String],
        group_slots: &KeyMap<ExprKey, usize>,
        limit: usize,
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<Box<dyn QueryResult>> {
        let window_functions = &plan.window_functions[..];
        // Use the first window function with PARTITION BY for partitioning
        let primary_wf = window_functions
            .iter()
            .find(|wf| !wf.partition_by_exprs.is_empty())
            .unwrap(); // Safe: we checked has_partition_by before calling this

        let col_index_map = &plan.col_index_map;

        // Build partition map from the primary window function
        let partitions = Self::build_partition_map(
            primary_wf,
            base_rows,
            base_columns,
            col_index_map,
            group_slots,
            ctx,
            blocks,
        )?;

        // The plan's items: a streamed statement has no ORDER BY to lay out
        let select_items = &plan.select_items;
        let result_columns: Vec<String> =
            select_items.iter().map(|i| i.output_name.clone()).collect();

        // Precompute ORDER BY values once for each unique ORDER BY clause
        let mut order_by_cache: Vec<(OrderByKey, ColumnarOrderByValues)> = Vec::new();
        for wf in window_functions {
            if !wf.order_by.is_empty() {
                let cache_key = &wf.order_key;
                let already_cached = order_by_cache.iter().any(|(key, _)| key == cache_key);
                if !already_cached {
                    let precomputed = self.precompute_order_by_values(
                        wf,
                        base_rows,
                        base_columns,
                        col_index_map,
                        group_slots,
                        ctx,
                        blocks,
                    )?;
                    order_by_cache.push((cache_key.clone(), precomputed));
                }
            }
        }

        // Resolve window functions from registry
        let resolved_wfs: Vec<_> = window_functions
            .iter()
            .map(|wf| {
                let is_agg = global_registry().is_aggregate(&wf.name);
                let func = if is_agg {
                    None
                } else {
                    global_registry().get_window(&wf.name)
                };
                let mut args = CallArgs::of(wf, global_registry(), blocks);
                args.input = self.window_input(
                    wf,
                    base_rows,
                    base_columns,
                    col_index_map,
                    group_slots,
                    ctx,
                    blocks,
                )?;
                Ok((wf, func, is_agg, args))
            })
            .collect::<Result<_>>()?;

        // Precompute aggregate window functions once over all rows (not per partition)
        let mut precomputed_agg: StringMap<Vec<Value>> = StringMap::new();
        let mut streaming_partition_cache: Vec<(OverClauseKey, SharedSortedPartitions)> =
            Vec::new();
        for (wf, _, is_agg, args) in &resolved_wfs {
            if *is_agg {
                let cache_key = &wf.order_key;
                let precomputed_order_by = order_by_cache
                    .iter()
                    .find(|(key, _)| key == cache_key)
                    .map(|(_, v)| v);
                let agg_results = self.compute_aggregate_window_function(
                    wf,
                    base_rows,
                    base_columns,
                    col_index_map,
                    group_slots,
                    ctx,
                    None,
                    precomputed_order_by,
                    &mut streaming_partition_cache,
                    args,
                    blocks,
                )?;
                precomputed_agg.insert(wf.column_name.to_lowercase(), agg_results);
            }
        }

        // Process partitions one at a time, stopping when we have enough rows
        // A user-supplied limit can be i64::MAX; only pre-allocate up
        // to the rows that can actually be produced
        let mut result_rows = RowVec::with_capacity(limit.min(base_rows.len().max(16)));
        let mut result_row_id = 0i64;

        for row_indices in partitions {
            if result_rows.len() >= limit {
                break;
            }
            ctx.charge(DeadlineSite::Window, row_indices.len())?;

            // Compute window functions for this partition.
            let mut window_value_map: StringMap<Vec<Value>> = StringMap::new();

            for (wf, win_func_opt, is_agg, args) in &resolved_wfs {
                if *is_agg {
                    // Slice precomputed aggregate results for this partition
                    let key = wf.column_name.to_lowercase();
                    if let Some(all_results) = precomputed_agg.get(&key) {
                        let partition_vals: Vec<Value> = row_indices
                            .iter()
                            .map(|&i| all_results[i].clone())
                            .collect();
                        window_value_map.insert(key, partition_vals);
                    }
                } else if let Some(win_func) = win_func_opt {
                    let cache_key = &wf.order_key;
                    let precomputed_order_by = order_by_cache
                        .iter()
                        .find(|(key, _)| key == cache_key)
                        .map(|(_, v)| v);
                    let (sorted_values, sorted_indices) = self.compute_window_for_partition(
                        win_func.as_ref(),
                        wf,
                        base_rows,
                        row_indices.clone(),
                        precomputed_order_by,
                        base_columns,
                        col_index_map,
                        group_slots,
                        (ctx, blocks),
                        args,
                        false,
                    )?;
                    // Remap: sorted_values[pos] corresponds to row sorted_indices[pos].
                    // Build a vec indexed by position within row_indices using an O(n) index map.
                    let orig_to_local: KeyMap<usize, usize> = row_indices
                        .iter()
                        .enumerate()
                        .map(|(local, &orig)| (orig, local))
                        .collect();
                    let mut by_orig = vec![NULL_VALUE; row_indices.len()];
                    for (pos, &orig_idx) in sorted_indices.iter().enumerate() {
                        if let Some(&local) = orig_to_local.get(&orig_idx) {
                            by_orig[local] = sorted_values[pos].clone();
                        }
                    }
                    window_value_map.insert(wf.column_name.to_lowercase(), by_orig);
                }
            }

            // Precompile expression evaluators once per partition (not per row)
            enum CompiledItem<'a, 'p> {
                BaseColumn(usize),
                WindowFunction(&'a str),
                Expression(RowPrograms<'p>),
                ExpressionWithWindow(RowPrograms<'p>, Vec<&'a str>),
            }
            let num_items = select_items.len();
            let mut compiled_items: Vec<CompiledItem<'_, '_>> = Vec::with_capacity(num_items);
            for (at, item) in select_items.iter().enumerate() {
                let held = plan
                    .held
                    .as_ref()
                    .and_then(|held| held.items.get(at..at + 1));
                compiled_items.push(match &item.source {
                    SelectItemSource::BaseColumn(idx) => CompiledItem::BaseColumn(*idx),
                    SelectItemSource::WindowFunction(name) => {
                        CompiledItem::WindowFunction(name.as_str())
                    }
                    SelectItemSource::Expression(expr) => {
                        CompiledItem::Expression(RowPrograms::compile(
                            [expr],
                            base_columns,
                            Some(group_slots),
                            ctx,
                            blocks,
                            held,
                        )?)
                    }
                    SelectItemSource::ExpressionWithWindow(expr, wf_names) => {
                        let mut counter = 0;
                        let transformed =
                            Self::replace_windows_with_identifiers(expr, wf_names, &mut counter);
                        let mut ext_columns = base_columns.to_vec();
                        for wf_name in wf_names {
                            ext_columns.push(wf_name.clone());
                        }
                        let eval = RowPrograms::compile(
                            [&transformed],
                            &ext_columns,
                            Some(group_slots),
                            ctx,
                            blocks,
                            held,
                        )?;
                        let name_refs: Vec<&str> = wf_names.iter().map(|s| s.as_str()).collect();
                        CompiledItem::ExpressionWithWindow(eval, name_refs)
                    }
                });
            }

            let ext_capacity = base_rows.first().map_or(0, |r| r.1.len()) + 1;
            // Reused for every row, see the note on the other window path.
            let mut ext_row = Row::from_compact_vec(CompactVec::with_capacity(ext_capacity));

            // Output rows in partition order (row_indices order)
            for (local_pos, &orig_idx) in row_indices.iter().enumerate() {
                if result_rows.len() >= limit {
                    break;
                }
                ctx.charge(DeadlineSite::Window, 1)?;

                let base_row = &base_rows[orig_idx].1;
                let mut values: CompactVec<Value> = CompactVec::with_capacity(num_items);

                for ci in &mut compiled_items {
                    let value = match ci {
                        CompiledItem::BaseColumn(col_idx) => {
                            base_row.get(*col_idx).cloned().unwrap_or(NULL_VALUE)
                        }
                        CompiledItem::WindowFunction(wf_name_lower) => window_value_map
                            .get(*wf_name_lower)
                            .and_then(|vals| vals.get(local_pos).cloned())
                            .unwrap_or(NULL_VALUE),
                        CompiledItem::Expression(eval) => eval.eval(base_row)?,
                        CompiledItem::ExpressionWithWindow(eval, wf_name_refs) => {
                            ext_row.clear();
                            ext_row.extend_from_slice(base_row.as_slice());
                            for wf_name in wf_name_refs.iter() {
                                let wf_value = window_value_map
                                    .get(*wf_name)
                                    .and_then(|vals| vals.get(local_pos).cloned())
                                    .unwrap_or(NULL_VALUE);
                                ext_row.push(wf_value);
                            }
                            eval.eval(&ext_row)?
                        }
                    };
                    values.push(value);
                }
                result_rows.push((result_row_id, Row::from_compact_vec(values)));
                result_row_id += 1;
            }
        }

        Ok(Box::new(ExecutorResult::new(result_columns, result_rows)))
    }

    /// Lazy partition fetching for window functions with LIMIT pushdown
    /// Fetches partitions one at a time from the index and stops when LIMIT is reached
    /// This is the key optimization for PARTITION BY + LIMIT queries
    pub(crate) fn execute_select_with_window_functions_lazy_partition(
        &self,
        plan: &WindowPlan<'_>,
        ctx: &ExecutionContext,
        table: &dyn Table,
        base_columns: &[String],
        partition_col: &str,
        limit: usize,
    ) -> Result<Option<Box<dyn QueryResult>>> {
        let window_functions = &plan.window_functions;
        if window_functions.is_empty() {
            return Ok(None);
        }

        let col_index_map = &plan.col_index_map;
        // Rows read straight from the table: nothing aggregated precedes the window
        let group_slots = KeyMap::default();

        // Resolve window functions from registry
        let mut resolved_wfs: Vec<_> = window_functions
            .iter()
            .map(|wf| {
                let is_agg = global_registry().is_aggregate(&wf.name);
                let func = if is_agg {
                    None
                } else {
                    global_registry().get_window(&wf.name)
                };
                (wf, func, is_agg, CallArgs::of(wf, global_registry(), None))
            })
            .collect();

        // The plan's items: a partition-at-a-time read has no ORDER BY to lay out
        let select_items = &plan.select_items;
        let result_columns: Vec<String> =
            select_items.iter().map(|i| i.output_name.clone()).collect();

        // Get partition values from the index (lazy iteration key!)
        let partition_values =
            match table.get_partition_values(partition_col, ctx.deadline_of_call())? {
                Some(values) => values,
                None => return Ok(None),
            };
        // A read whose last charge read no clock is checked once more
        ctx.check_deadline()?;

        // Process partitions one at a time, stopping when we have enough rows
        // Process partitions one at a time, stopping when we have enough
        // rows. A user-supplied limit can be i64::MAX, so cap the
        // pre-allocation; rows are fetched lazily per partition
        let mut result_rows = RowVec::with_capacity(limit.min(4096));
        let mut result_row_id = 0i64;

        for partition_value in partition_values {
            if result_rows.len() >= limit {
                break;
            }

            // Fetch rows for this partition only (KEY OPTIMIZATION!); a
            // table that cannot answer for one leaves the query to the scan
            let deadline = ctx.deadline_of_call();
            let partition_rows = match table.get_rows_for_partition_value(
                partition_col,
                &partition_value,
                deadline,
            )? {
                Some(rows) => rows,
                None => return Ok(None),
            };

            if partition_rows.is_empty() {
                continue;
            }
            ctx.charge(DeadlineSite::Window, partition_rows.len())?;

            // Precompute ORDER BY values for each unique ORDER BY clause
            let mut order_by_cache: Vec<(OrderByKey, ColumnarOrderByValues)> = Vec::new();
            for wf in window_functions {
                if !wf.order_by.is_empty() {
                    let cache_key = &wf.order_key;
                    let already_cached = order_by_cache.iter().any(|(key, _)| key == cache_key);
                    if !already_cached {
                        let precomputed = self.precompute_order_by_values(
                            wf,
                            &partition_rows,
                            base_columns,
                            col_index_map,
                            &group_slots,
                            ctx,
                            None,
                        )?;
                        order_by_cache.push((cache_key.clone(), precomputed));
                    }
                }
            }

            // Compute ALL window functions for this partition.
            // Values are stored keyed by local position within row_indices.
            let row_indices: Vec<usize> = (0..partition_rows.len()).collect();
            let mut window_value_map: StringMap<Vec<Value>> = StringMap::new();
            // Per-partition rows: the shared cache would key on the OVER
            // clause while indices differ per partition, so keep it local
            let mut lazy_partition_cache: Vec<(OverClauseKey, SharedSortedPartitions)> = Vec::new();

            for (wf, win_func_opt, is_agg, args) in &mut resolved_wfs {
                let cache_key = &wf.order_key;
                let precomputed_order_by = order_by_cache
                    .iter()
                    .find(|(key, _)| key == cache_key)
                    .map(|(_, v)| v);
                args.input = self.window_input(
                    wf,
                    &partition_rows,
                    base_columns,
                    col_index_map,
                    &group_slots,
                    ctx,
                    None,
                )?;

                if *is_agg {
                    let agg_results = self.compute_aggregate_window_function(
                        wf,
                        &partition_rows,
                        base_columns,
                        col_index_map,
                        &group_slots,
                        ctx,
                        None,
                        precomputed_order_by,
                        &mut lazy_partition_cache,
                        args,
                        None,
                    )?;
                    // agg_results is already indexed by local row index
                    window_value_map.insert(wf.column_name.to_lowercase(), agg_results);
                } else if let Some(win_func) = win_func_opt {
                    let (sorted_values, sorted_indices) = self.compute_window_for_partition(
                        win_func.as_ref(),
                        wf,
                        &partition_rows,
                        row_indices.clone(),
                        precomputed_order_by,
                        base_columns,
                        col_index_map,
                        &group_slots,
                        (ctx, None),
                        args,
                        false,
                    )?;
                    // Remap from sorted order to local row order
                    let mut by_local = vec![NULL_VALUE; row_indices.len()];
                    for (pos, &local_idx) in sorted_indices.iter().enumerate() {
                        by_local[local_idx] = sorted_values[pos].clone();
                    }
                    window_value_map.insert(wf.column_name.to_lowercase(), by_local);
                }
            }

            // Precompile expression evaluators once per partition (not per row)
            enum CompiledItemLazy<'a, 'p> {
                BaseColumn(usize),
                WindowFunction(&'a str),
                Expression(RowPrograms<'p>),
                ExpressionWithWindow(RowPrograms<'p>, Vec<&'a str>),
            }
            let num_items = select_items.len();
            let mut compiled_items: Vec<CompiledItemLazy<'_, '_>> = Vec::with_capacity(num_items);
            for (at, item) in select_items.iter().enumerate() {
                let held = plan
                    .held
                    .as_ref()
                    .and_then(|held| held.items.get(at..at + 1));
                compiled_items.push(match &item.source {
                    SelectItemSource::BaseColumn(idx) => CompiledItemLazy::BaseColumn(*idx),
                    SelectItemSource::WindowFunction(name) => {
                        CompiledItemLazy::WindowFunction(name.as_str())
                    }
                    SelectItemSource::Expression(expr) => CompiledItemLazy::Expression(
                        RowPrograms::compile([expr], base_columns, None, ctx, None, held)?,
                    ),
                    SelectItemSource::ExpressionWithWindow(expr, wf_names) => {
                        let mut counter = 0;
                        let transformed =
                            Self::replace_windows_with_identifiers(expr, wf_names, &mut counter);
                        let mut ext_columns = base_columns.to_vec();
                        for wf_name in wf_names {
                            ext_columns.push(wf_name.clone());
                        }
                        let eval = RowPrograms::compile(
                            [&transformed],
                            &ext_columns,
                            None,
                            ctx,
                            None,
                            held,
                        )?;
                        let name_refs: Vec<&str> = wf_names.iter().map(|s| s.as_str()).collect();
                        CompiledItemLazy::ExpressionWithWindow(eval, name_refs)
                    }
                });
            }

            // Reused for every row, see the note on the other window path.
            let mut ext_row = Row::from_compact_vec(CompactVec::with_capacity(
                partition_rows.first().map_or(0, |r| r.1.len()) + 1,
            ));

            // Output rows in partition order
            for (local_pos, &row_idx) in row_indices.iter().enumerate() {
                if result_rows.len() >= limit {
                    break;
                }
                ctx.charge(DeadlineSite::Window, 1)?;

                let (_, base_row) = &partition_rows[row_idx];
                let mut values: CompactVec<Value> = CompactVec::with_capacity(num_items);

                for ci in &mut compiled_items {
                    let val = match ci {
                        CompiledItemLazy::BaseColumn(col_idx) => {
                            base_row.get(*col_idx).cloned().unwrap_or(NULL_VALUE)
                        }
                        CompiledItemLazy::WindowFunction(wf_name_lower) => window_value_map
                            .get(*wf_name_lower)
                            .and_then(|vals| vals.get(local_pos).cloned())
                            .unwrap_or(NULL_VALUE),
                        CompiledItemLazy::Expression(eval) => eval.eval(base_row)?,
                        CompiledItemLazy::ExpressionWithWindow(eval, wf_name_refs) => {
                            ext_row.clear();
                            ext_row.extend_from_slice(base_row.as_slice());
                            for wf_name in wf_name_refs.iter() {
                                let wf_value = window_value_map
                                    .get(*wf_name)
                                    .and_then(|vals| vals.get(local_pos).cloned())
                                    .unwrap_or(NULL_VALUE);
                                ext_row.push(wf_value);
                            }
                            eval.eval(&ext_row)?
                        }
                    };
                    values.push(val);
                }
                result_rows.push((result_row_id, Row::from_compact_vec(values)));
                result_row_id += 1;
            }
        }
        // A read whose last charge read no clock is checked once more
        ctx.check_deadline()?;

        Ok(Some(Box::new(ExecutorResult::new(
            result_columns,
            result_rows,
        ))))
    }

    /// Parse SELECT list to determine output order and sources, and into
    /// `item_of` the SELECT item each output column comes from
    fn parse_select_list_for_window(
        &self,
        stmt: &SelectStatement,
        base_columns: &[String],
        visible_columns: usize,
        window_functions: &[WindowFunctionInfo],
        group_slots: &KeyMap<ExprKey, usize>,
        mut item_of: Option<&mut Vec<usize>>,
    ) -> Vec<SelectItem> {
        let col_index_map = build_column_index_map(base_columns);

        let mut items = Vec::new();
        let mut wf_idx = 0;

        for (item, col_expr) in stmt.columns.iter().enumerate() {
            match col_expr {
                Expression::Window(_) => {
                    // Window function - use pre-computed values, named as written
                    let output_name = super::utils::expression_to_string(col_expr);
                    let key = if wf_idx < window_functions.len() {
                        window_functions[wf_idx].column_name.to_lowercase()
                    } else {
                        output_name.to_lowercase()
                    };
                    items.push(SelectItem {
                        output_name,
                        source: SelectItemSource::WindowFunction(key),
                    });
                    wf_idx += 1;
                }
                Expression::Aliased(aliased) => {
                    if let Expression::Window(_) = aliased.expression.as_ref() {
                        // Aliased window function
                        let key = if wf_idx < window_functions.len() {
                            window_functions[wf_idx].column_name.to_lowercase()
                        } else {
                            aliased.alias.value.to_string().to_lowercase()
                        };
                        items.push(SelectItem {
                            output_name: aliased.alias.value.to_string(),
                            source: SelectItemSource::WindowFunction(key),
                        });
                        wf_idx += 1;
                    } else if let Expression::Identifier(_) = aliased.expression.as_ref() {
                        // Aliased column reference
                        if let Some(idx) =
                            base_column(&aliased.expression, &col_index_map, group_slots)
                        {
                            items.push(SelectItem {
                                output_name: aliased.alias.value.to_string(),
                                source: SelectItemSource::BaseColumn(idx),
                            });
                        } else {
                            items.push(SelectItem {
                                output_name: aliased.alias.value.to_string(),
                                source: SelectItemSource::Expression(
                                    aliased.expression.as_ref().clone(),
                                ),
                            });
                        }
                    } else {
                        // Collect all embedded window functions
                        let mut embedded_windows = Vec::new();
                        Self::collect_all_windows_in_expression(
                            aliased.expression.as_ref(),
                            &mut embedded_windows,
                        );
                        if !embedded_windows.is_empty() {
                            let mut wf_names = Vec::with_capacity(embedded_windows.len());
                            for _ in &embedded_windows {
                                let name = if wf_idx < window_functions.len() {
                                    window_functions[wf_idx].column_name.to_lowercase()
                                } else {
                                    format!("{WINDOW_COLUMN}{wf_idx}")
                                };
                                wf_names.push(name);
                                wf_idx += 1;
                            }
                            items.push(SelectItem {
                                output_name: aliased.alias.value.to_string(),
                                source: SelectItemSource::ExpressionWithWindow(
                                    aliased.expression.as_ref().clone(),
                                    wf_names,
                                ),
                            });
                        } else if let Expression::FunctionCall(_) = aliased.expression.as_ref() {
                            // An aggregate computed before the window reads its slot
                            if let Some(&idx) = group_slots.get(&ExprKey::of(&aliased.expression)) {
                                items.push(SelectItem {
                                    output_name: aliased.alias.value.to_string(),
                                    source: SelectItemSource::BaseColumn(idx),
                                });
                            } else {
                                items.push(SelectItem {
                                    output_name: aliased.alias.value.to_string(),
                                    source: SelectItemSource::Expression(
                                        aliased.expression.as_ref().clone(),
                                    ),
                                });
                            }
                        } else {
                            items.push(SelectItem {
                                output_name: aliased.alias.value.to_string(),
                                source: SelectItemSource::Expression(
                                    aliased.expression.as_ref().clone(),
                                ),
                            });
                        }
                    }
                }
                // A column a star shows, read by its position under its name
                Expression::Column(column) => items.push(SelectItem {
                    output_name: column.name.value.to_string(),
                    source: SelectItemSource::BaseColumn(column.index as usize),
                }),
                Expression::Identifier(id) => {
                    // Simple column reference
                    if let Some(idx) = base_column(col_expr, &col_index_map, group_slots) {
                        items.push(SelectItem {
                            output_name: id.value.to_string(),
                            source: SelectItemSource::BaseColumn(idx),
                        });
                    } else {
                        // A name no column alone carries is compiled, which
                        // reads it as every compiled name is read
                        items.push(SelectItem {
                            output_name: id.value.to_string(),
                            source: SelectItemSource::Expression(col_expr.clone()),
                        });
                    }
                }
                Expression::QualifiedIdentifier(_) => {
                    if let Some(idx) = base_column(col_expr, &col_index_map, group_slots) {
                        items.push(SelectItem {
                            output_name: item_name(col_expr),
                            source: SelectItemSource::BaseColumn(idx),
                        });
                    } else {
                        // Column not found - treat as expression and let evaluator handle it
                        items.push(SelectItem {
                            output_name: item_name(col_expr),
                            source: SelectItemSource::Expression(col_expr.clone()),
                        });
                    }
                }
                Expression::Star(_) => {
                    // SELECT * - include all base columns but a row id slot
                    let columns = base_columns.iter().take(visible_columns).enumerate();
                    for (idx, col) in columns.filter(|(_, col)| *col != ROWID_SLOT) {
                        items.push(SelectItem {
                            output_name: col.clone(),
                            source: SelectItemSource::BaseColumn(idx),
                        });
                    }
                }
                Expression::QualifiedStar(qs) => {
                    let table_alias = stmt
                        .table_expr
                        .as_deref()
                        .and_then(get_table_alias_from_expr);
                    let visible = &base_columns[..visible_columns.min(base_columns.len())];
                    for_each_qualified_star_column(
                        visible,
                        &qs.qualifier,
                        table_alias.as_deref(),
                        |idx, start| {
                            if visible[idx] != ROWID_SLOT {
                                items.push(SelectItem {
                                    output_name: visible[idx][start..].to_string(),
                                    source: SelectItemSource::BaseColumn(idx),
                                })
                            }
                        },
                    );
                }
                Expression::FunctionCall(func) => {
                    // First check for embedded window functions (e.g., ABS(ROW_NUMBER() OVER (...)))
                    let mut embedded_windows = Vec::new();
                    Self::collect_all_windows_in_expression(col_expr, &mut embedded_windows);
                    if !embedded_windows.is_empty() {
                        let mut wf_names = Vec::with_capacity(embedded_windows.len());
                        for _ in &embedded_windows {
                            let name = if wf_idx < window_functions.len() {
                                window_functions[wf_idx].column_name.to_lowercase()
                            } else {
                                format!("{WINDOW_COLUMN}{wf_idx}")
                            };
                            wf_names.push(name);
                            wf_idx += 1;
                        }
                        items.push(SelectItem {
                            output_name: item_name(col_expr),
                            source: SelectItemSource::ExpressionWithWindow(
                                col_expr.clone(),
                                wf_names,
                            ),
                        });
                    } else {
                        // An aggregate computed before the window reads its slot
                        let source = match group_slots.get(&ExprKey::of_call(func)) {
                            Some(&idx) => SelectItemSource::BaseColumn(idx),
                            None => SelectItemSource::Expression(col_expr.clone()),
                        };
                        items.push(SelectItem {
                            output_name: item_name(col_expr),
                            source,
                        });
                    }
                }
                _ => {
                    // Other expressions - collect all embedded window functions
                    let mut embedded_windows = Vec::new();
                    Self::collect_all_windows_in_expression(col_expr, &mut embedded_windows);
                    if !embedded_windows.is_empty() {
                        let mut wf_names = Vec::with_capacity(embedded_windows.len());
                        for _ in &embedded_windows {
                            let name = if wf_idx < window_functions.len() {
                                window_functions[wf_idx].column_name.to_lowercase()
                            } else {
                                format!("{WINDOW_COLUMN}{wf_idx}")
                            };
                            wf_names.push(name);
                            wf_idx += 1;
                        }
                        items.push(SelectItem {
                            output_name: item_name(col_expr),
                            source: SelectItemSource::ExpressionWithWindow(
                                col_expr.clone(),
                                wf_names,
                            ),
                        });
                    } else {
                        items.push(SelectItem {
                            output_name: item_name(col_expr),
                            source: SelectItemSource::Expression(col_expr.clone()),
                        });
                    }
                }
            }
            if let Some(item_of) = item_of.as_deref_mut() {
                item_of.resize(items.len(), item);
            }
        }

        items
    }

    /// Parse window functions from SELECT list.
    /// Collects ALL window functions, including multiple ones nested in a single expression.
    /// An aggregate's later arguments are read as `read` says, else left unread
    fn parse_window_functions(
        &self,
        stmt: &SelectStatement,
        _base_columns: &[String],
        read: Option<(&ExecutionContext, Option<&dyn SubqueryExecutor>)>,
    ) -> Result<Vec<WindowFunctionInfo>> {
        let mut window_functions = Vec::new();
        let mut col_idx = 0;

        for col_expr in &stmt.columns {
            match col_expr {
                Expression::Window(window_expr) => {
                    let mut wf_info =
                        self.extract_window_function_info(window_expr, &stmt.window_defs, read)?;
                    // Two unaliased windows of the same function would share a
                    // name; the internal one is unique, the output keeps the
                    // function's own
                    wf_info.column_name = format!("{WINDOW_COLUMN}{col_idx}_0");
                    window_functions.push(wf_info);
                    col_idx += 1;
                }
                Expression::Aliased(aliased) => {
                    if let Expression::Window(window_expr) = aliased.expression.as_ref() {
                        let mut wf_info = self.extract_window_function_info(
                            window_expr,
                            &stmt.window_defs,
                            read,
                        )?;
                        // The alias is only the output name; the internal name
                        // cannot collide with an alias or another window
                        wf_info.column_name = format!("{WINDOW_COLUMN}{col_idx}_0");
                        window_functions.push(wf_info);
                    } else {
                        // Collect ALL window functions in the expression
                        let mut windows = Vec::new();
                        Self::collect_all_windows_in_expression(
                            aliased.expression.as_ref(),
                            &mut windows,
                        );
                        for (i, window_expr) in windows.into_iter().enumerate() {
                            let mut wf_info = self.extract_window_function_info(
                                window_expr,
                                &stmt.window_defs,
                                read,
                            )?;
                            wf_info.column_name = format!("{WINDOW_COLUMN}{col_idx}_{i}");
                            window_functions.push(wf_info);
                        }
                    }
                    col_idx += 1;
                }
                _ => {
                    let mut windows = Vec::new();
                    Self::collect_all_windows_in_expression(col_expr, &mut windows);
                    for (i, window_expr) in windows.into_iter().enumerate() {
                        let mut wf_info = self.extract_window_function_info(
                            window_expr,
                            &stmt.window_defs,
                            read,
                        )?;
                        wf_info.column_name = format!("{WINDOW_COLUMN}{col_idx}_{i}");
                        window_functions.push(wf_info);
                    }
                    col_idx += 1;
                }
            }
        }

        Ok(window_functions)
    }

    /// The named windows of `stmt` as its windows read them: the parts an
    /// OVER resolves to, the others emptied, and a window no OVER names left out
    pub(crate) fn used_window_defs(stmt: &SelectStatement) -> Vec<WindowDefinition> {
        if stmt.window_defs.is_empty() {
            return Vec::new();
        }
        // Whether each definition is named, and its ORDER BY and frame read
        let mut used = vec![(false, false, false); stmt.window_defs.len()];
        let mut windows: SmallVec<[&WindowExpression; 4]> = SmallVec::new();
        Self::windows_read(stmt, &mut windows);
        for window in windows {
            let Some((at, order_by, frame)) = definition_read(window, &stmt.window_defs) else {
                continue;
            };
            let read = &mut used[at];
            read.0 = true;
            read.1 |= order_by;
            read.2 |= frame;
        }
        stmt.window_defs
            .iter()
            .zip(used)
            .filter(|(_, (named, ..))| *named)
            .map(|(def, (_, order_by, frame))| WindowDefinition {
                name: def.name.clone(),
                partition_by: def.partition_by.clone(),
                order_by: if order_by {
                    def.order_by.clone()
                } else {
                    Vec::new()
                },
                frame: def.frame.clone().filter(|_| frame),
            })
            .collect()
    }

    /// `f` over each value of a named window of `stmt` that one of its
    /// windows reads, the parts [`Self::used_window_defs`] keeps, once for
    /// each window naming it
    pub(crate) fn try_for_each_used_window_value<'a, E>(
        stmt: &'a SelectStatement,
        f: &mut impl FnMut(&'a Expression) -> std::result::Result<(), E>,
    ) -> std::result::Result<(), E> {
        if stmt.window_defs.is_empty() {
            return Ok(());
        }
        let defs = &stmt.window_defs;
        for expr in Self::window_sites(stmt) {
            expr.try_for_each_window(&mut |window| {
                let Some((at, order_by, frame)) = definition_read(window, defs) else {
                    return Ok(());
                };
                let def = &defs[at];
                def.partition_by.iter().try_for_each(&mut *f)?;
                if order_by {
                    def.order_by.iter().try_for_each(|o| f(&o.expression))?;
                }
                match def.frame.as_ref().filter(|_| frame) {
                    Some(frame) => frame.offsets().try_for_each(&mut *f),
                    None => Ok(()),
                }
            })?;
        }
        Ok(())
    }

    /// Every window `stmt` reads, in its SELECT list, ORDER BY and DISTINCT
    /// ON, into `out`
    fn windows_read<'a>(stmt: &'a SelectStatement, out: &mut impl Extend<&'a WindowExpression>) {
        for expr in Self::window_sites(stmt) {
            Self::collect_all_windows_in_expression(expr, out);
        }
    }

    /// The expressions of `stmt` a window may stand in
    fn window_sites(stmt: &SelectStatement) -> impl Iterator<Item = &Expression> {
        stmt.columns
            .iter()
            .chain(stmt.order_by.iter().map(|ob| &ob.expression))
            .chain(&stmt.distinct_on)
    }

    /// Each window expression of `expr` outside its subqueries, in the order
    /// the children rule meets them, which `replace_windows_with_identifiers`
    /// replaces them in
    pub(crate) fn collect_all_windows_in_expression<'a>(
        expr: &'a Expression,
        out: &mut impl Extend<&'a WindowExpression>,
    ) {
        let _ = expr.try_for_each_window(&mut |window| {
            out.extend([window]);
            Ok::<(), ()>(())
        });
    }

    /// Replace window expressions in an expression tree with identifier references.
    /// Each Window node is replaced with a unique placeholder from `wf_names` in
    /// depth-first order (matching `collect_all_windows_in_expression`).
    fn replace_windows_with_identifiers(
        expr: &Expression,
        wf_names: &[String],
        counter: &mut usize,
    ) -> Expression {
        use crate::parser::token::{Position, Token, TokenType};

        match expr {
            Expression::Window(_) => {
                let unknown = format!("{WINDOW_COLUMN}unknown");
                let name = wf_names
                    .get(*counter)
                    .map_or(unknown.as_str(), |s| s.as_str());
                *counter += 1;
                let dummy_token = Token::new(TokenType::Identifier, name, Position::new(0, 0, 0));
                Expression::Identifier(Identifier::new(dummy_token, name.to_string()))
            }
            other => {
                let replaced = other.try_map_children(&mut |child| {
                    Ok::<_, std::convert::Infallible>(Self::replace_windows_with_identifiers(
                        child, wf_names, counter,
                    ))
                });
                match replaced {
                    Ok(replaced) => replaced,
                    Err(never) => match never {},
                }
            }
        }
    }

    /// Extract window function info from WindowExpression
    fn extract_window_function_info(
        &self,
        window_expr: &WindowExpression,
        window_defs: &[WindowDefinition],
        read: Option<(&ExecutionContext, Option<&dyn SubqueryExecutor>)>,
    ) -> Result<WindowFunctionInfo> {
        let func = &window_expr.function;

        let (partition_by_exprs, order_by, frame) = match window_expr.resolved(window_defs) {
            Some((partition_by, order_by, frame)) => {
                (partition_by.to_vec(), order_by.to_vec(), frame.cloned())
            }
            None => {
                let name = window_expr.window_ref.as_deref().unwrap_or_default();
                return Err(Error::NotSupported(format!(
                    "Unknown window name: {}",
                    name
                )));
            }
        };

        // Extract partition by column names (identifiers only, for fast-path)
        // For qualified identifiers (e.g., l.grp), keep the full qualified name
        // to properly match columns from JOINs
        let partition_by: Vec<String> = partition_by_exprs
            .iter()
            .filter_map(|e| match e {
                Expression::Identifier(id) => Some(id.value.to_string()),
                Expression::QualifiedIdentifier(qid) => {
                    Some(qualified(&qid.qualifier.value, &qid.name.value))
                }
                _ => None,
            })
            .collect();

        // Build column name
        let column_name = format!("{}()", func.function);
        let aggregate = global_registry().is_aggregate(&func.function);
        let row_args = aggregate
            && super::aggregation::row_args(&func.arguments, read.and_then(|(_, blocks)| blocks))
                .is_some();
        let (extra_args, extra_error) = match read {
            Some((ctx, blocks)) if aggregate && !row_args => {
                let later = func.arguments.get(1..).unwrap_or_default();
                super::aggregation::aggregate_extra_args(later, Some(ctx), blocks, None)?
            }
            _ => (Vec::new(), None),
        };

        // OPTIMIZATION: func.function is already uppercase from parsing
        let order_key = Self::order_by_cache_key(&order_by);
        let over_key = Self::over_clause_cache_key(&partition_by_exprs, order_key.clone());
        Ok(WindowFunctionInfo {
            name: func.function.to_string(),
            arguments: func.arguments.clone(),
            partition_by,
            partition_by_exprs: partition_by_exprs.to_vec(),
            order_by,
            frame,
            column_name,
            is_distinct: func.is_distinct,
            filter: func.filter.clone(),
            call_order_by: func.order_by.clone().into_boxed_slice(),
            extra_args,
            extra_error,
            row_args,
            order_key,
            over_key,
            held: None,
        })
    }

    /// Resolve the sorted partitions for a window function's OVER clause,
    /// sharing the partition map build and the per-partition sort across
    /// window functions with identical PARTITION BY and ORDER BY
    #[allow(clippy::too_many_arguments)]
    fn shared_sorted_partitions(
        &self,
        wf_info: &WindowFunctionInfo,
        rows: &[(i64, Row)],
        columns: &[String],
        col_index_map: &StringMap<usize>,
        group_slots: &KeyMap<ExprKey, usize>,
        ctx: &ExecutionContext,
        pre_grouped: Option<&WindowPreGroupedState>,
        order_by_values: Option<&ColumnarOrderByValues>,
        partition_cache: &mut Vec<(OverClauseKey, SharedSortedPartitions)>,
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<SharedSortedPartitions> {
        let shareable = self.over_clause_is_shareable(wf_info);
        let key = &wf_info.over_key;
        if shareable && let Some((_, cached)) = partition_cache.iter().find(|(k, _)| k == key) {
            return Ok(std::sync::Arc::clone(cached));
        }

        let mut partition_vec: Vec<Vec<usize>> = if wf_info.partition_by_exprs.is_empty() {
            vec![(0..rows.len()).collect()]
        } else if let Some(pg) = pre_grouped.filter(|pg| {
            wf_info.partition_by.len() == 1
                && wf_info.partition_by.len() == wf_info.partition_by_exprs.len()
                && wf_info.partition_by[0].to_lowercase() == pg.partition_column
        }) {
            pg.partitions.clone()
        } else {
            Self::build_partition_map(
                wf_info,
                rows,
                columns,
                col_index_map,
                group_slots,
                ctx,
                blocks,
            )?
        };

        if let Some(order_by) = order_by_values.filter(|v| !v.is_empty()) {
            for indices in partition_vec.iter_mut() {
                ctx.charge(DeadlineSite::Window, indices.len())?;
                Self::sort_by_order_values(indices, order_by);
            }
        }

        let shared: SharedSortedPartitions = std::sync::Arc::new(partition_vec);
        if shareable {
            partition_cache.push((key.clone(), std::sync::Arc::clone(&shared)));
        }
        Ok(shared)
    }

    /// Structural cache key for a (PARTITION BY, ORDER BY) pair; window
    /// functions sharing both reuse one partition map and one sort
    fn over_clause_cache_key(partition_by: &[Expression], order_key: OrderByKey) -> OverClauseKey {
        let partition = partition_by.iter().map(ExprKey::exact).collect();
        (partition, order_key)
    }

    /// Window functions whose OVER clause contains a volatile expression
    /// (RANDOM, UUID, NOW, ...) must not share partitions: each function
    /// evaluates its own draw
    fn over_clause_is_shareable(&self, wf: &WindowFunctionInfo) -> bool {
        wf.partition_by_exprs
            .iter()
            .all(|e| expr_is_deterministic(e, global_registry()))
            && wf
                .order_by
                .iter()
                .all(|ob| expr_is_deterministic(&ob.expression, global_registry()))
    }

    /// Structural identity of an ORDER BY clause. Rendered SQL cannot
    /// serve here: Display prints bare positional parameters as "?"
    /// without their index, so two clauses binding different values
    /// would share a cache entry.
    #[inline]
    fn order_by_cache_key(order_by: &[OrderByExpression]) -> OrderByKey {
        order_by
            .iter()
            .map(|ob| (ExprKey::exact(&ob.expression), ob.ascending, ob.nulls_first))
            .collect()
    }

    /// Check that ALL window functions share the exact same PARTITION BY clause.
    /// Returns false if any window function is unpartitioned (global) or uses a
    /// different partition scheme, because the streaming path builds only one
    /// partition map and computes per-partition subsets.
    fn all_partitions_match(window_functions: &[WindowFunctionInfo]) -> bool {
        let mut canonical: Option<SmallVec<[ExprKey; 2]>> = None;
        for wf in window_functions {
            // A global (unpartitioned) window must see all rows, so
            // per-partition streaming is unsafe.
            if wf.partition_by_exprs.is_empty() {
                return false;
            }
            // Same identity the partition cache uses, per item
            let key: SmallVec<[ExprKey; 2]> =
                wf.partition_by_exprs.iter().map(ExprKey::exact).collect();
            match &canonical {
                None => canonical = Some(key),
                Some(c) if c != &key => return false,
                _ => {}
            }
        }
        canonical.is_some()
    }

    /// Build partition map from PARTITION BY expressions.
    /// Handles both simple column references (fast path) and complex expressions like
    /// function calls (e.g., TIME_TRUNC('30m', timestamp)) evaluated per row.
    /// Partitions come in the order of their first rows, whatever the hash
    fn build_partition_map(
        wf_info: &WindowFunctionInfo,
        rows: &[(i64, Row)],
        columns: &[String],
        col_index_map: &StringMap<usize>,
        group_slots: &KeyMap<ExprKey, usize>,
        ctx: &ExecutionContext,
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<Vec<Vec<usize>>> {
        let mut slots: KeyMap<PartitionKey, usize> = KeyMap::default();
        let mut partitions: Vec<Vec<usize>> = Vec::new();
        let mut add = |key: PartitionKey, i: usize| {
            let at = *slots.entry(key).or_insert_with(|| {
                partitions.push(Vec::new());
                partitions.len() - 1
            });
            partitions[at].push(i);
        };

        // Each key a column holds, by its name; none when a key is computed
        // or names no column, which the compiled path reports
        let partition_indices: Option<SmallVec<[usize; 4]>> =
            match wf_info.partition_by.len() == wf_info.partition_by_exprs.len() {
                true => wf_info
                    .partition_by_exprs
                    .iter()
                    .map(|expr| base_column(expr, col_index_map, group_slots))
                    .collect(),
                false => None,
            };

        if let Some(partition_indices) = partition_indices {
            for (i, (_, row)) in rows.iter().enumerate() {
                ctx.charge(DeadlineSite::Window, 1)?;
                let key: PartitionKey = partition_indices
                    .iter()
                    .map(|&idx| row.get(idx).cloned().unwrap_or_else(Value::null_unknown))
                    .collect();
                add(key, i);
            }
        } else {
            // Complex path: evaluate the expressions per row
            let mut eval = RowPrograms::compile(
                &wf_info.partition_by_exprs,
                columns,
                Some(group_slots),
                ctx,
                blocks,
                wf_info.held.as_ref().map(|held| &*held.partition),
            )?;
            let mut values = Vec::with_capacity(wf_info.partition_by_exprs.len());
            for (i, (_, row)) in rows.iter().enumerate() {
                ctx.charge(DeadlineSite::Window, 1)?;
                eval.eval_into(row, &mut values).map_err(|e| {
                    Error::internal(format!("Failed to evaluate PARTITION BY expression: {}", e))
                })?;
                let key: PartitionKey = values.drain(..).collect();
                add(key, i);
            }
        }

        Ok(partitions)
    }

    /// Compute window function values for all rows
    /// pre_sorted: Optional info about whether rows are already sorted by an indexed column
    /// pre_grouped: Optional pre-grouped partitions from index (avoids hash-based grouping)
    /// order_by_cache: Precomputed ORDER BY values cache (keyed by semantic string representation)
    #[allow(clippy::too_many_arguments)]
    fn compute_window_function(
        &self,
        wf_info: &WindowFunctionInfo,
        rows: &[(i64, Row)],
        columns: &[String],
        col_index_map: &StringMap<usize>,
        group_slots: &KeyMap<ExprKey, usize>,
        ctx: &ExecutionContext,
        pre_sorted: Option<&WindowPreSortedState>,
        pre_grouped: Option<&WindowPreGroupedState>,
        order_by_cache: &[(OrderByKey, ColumnarOrderByValues)],
        partition_cache: &mut Vec<(OverClauseKey, SharedSortedPartitions)>,
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<Vec<Value>> {
        // Check if this is an aggregate function used as window function
        let is_aggregate = global_registry().is_aggregate(&wf_info.name);

        if is_aggregate {
            // Handle aggregate functions as window functions (SUM, COUNT, AVG, etc.)
            // Look up precomputed ORDER BY values from cache using semantic key
            let cache_key = &wf_info.order_key;
            let cached_order_by = order_by_cache
                .iter()
                .find(|(key, _)| key == cache_key)
                .map(|(_, v)| v);
            return self.compute_aggregate_window_function(
                wf_info,
                rows,
                columns,
                col_index_map,
                group_slots,
                ctx,
                pre_sorted,
                cached_order_by,
                partition_cache,
                &CallArgs::of(wf_info, global_registry(), blocks),
                blocks,
            );
        }

        // Get the window function from registry
        let window_func = global_registry().get_window(&wf_info.name).ok_or_else(|| {
            Error::NotSupported(format!("Unknown window function: {}", wf_info.name))
        })?;

        // Look up precomputed ORDER BY values from cache using semantic key
        let precomputed_order_by: Option<&ColumnarOrderByValues> = if !wf_info.order_by.is_empty() {
            let cache_key = &wf_info.order_key;
            order_by_cache
                .iter()
                .find(|(key, _)| key == cache_key)
                .map(|(_, v)| v)
        } else {
            None
        };

        // Resolve partitions once per distinct OVER clause: the map build
        // and the per-partition sort are shared across window functions
        let partitions = self.shared_sorted_partitions(
            wf_info,
            rows,
            columns,
            col_index_map,
            group_slots,
            ctx,
            pre_grouped,
            precomputed_order_by,
            partition_cache,
            blocks,
        )?;

        // No row, no frame offset evaluates
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let mut args = CallArgs::of(wf_info, global_registry(), blocks);
        args.input = self.window_input(
            wf_info,
            rows,
            columns,
            col_index_map,
            group_slots,
            ctx,
            blocks,
        )?;
        let frame = Frame::read(wf_info, &args, (ctx, blocks))?;

        // If there's no partitioning, all rows form one partition
        if wf_info.partition_by_exprs.is_empty() {
            // Pre-allocate results array and use direct-writing variant
            let mut results: Vec<Value> = vec![NULL_VALUE; rows.len()];

            self.compute_window_for_partition_direct(
                &*window_func,
                wf_info,
                rows,
                partitions[0].clone(),
                true,
                precomputed_order_by,
                columns,
                col_index_map,
                group_slots,
                (ctx, blocks),
                &frame,
                &args,
                &mut results,
            )?;

            return Ok(results);
        }

        // Compute window function for each partition
        // Use parallel execution for large number of partitions
        let partition_count = partitions.len();
        let use_parallel = partition_count >= 10 && rows.len() >= 1000 && !args.reads_blocks();

        if use_parallel {
            // Parallel execution: process partitions concurrently
            // MEMORY OPTIMIZATION: Use ParallelVec for direct writes to disjoint indices.
            // This eliminates:
            //   1. Per-partition Vec<Value> allocation from compute_window_for_partition
            //   2. The final .collect() mapping step
            // Each partition writes to its own row indices (guaranteed disjoint).
            let mut results: Vec<Value> = vec![NULL_VALUE; rows.len()];
            let parallel_results = ParallelVec::new(&mut results);
            let programs = args.programs((columns, group_slots), (ctx, blocks))?;

            // An argument holding a REGEXP is copied once per thread, not per job
            #[cfg(feature = "parallel")]
            let held_state = |program: Option<&Program>| {
                program
                    .filter(|program| program.holds_thread_state())
                    .map(Program::worker_copy)
            };
            #[cfg(feature = "parallel")]
            let min_len = match [programs.count, programs.default]
                .into_iter()
                .flatten()
                .any(Program::holds_thread_state)
            {
                true => partitions.len().div_ceil(rayon::current_num_threads()),
                false => 1,
            };
            #[cfg(feature = "parallel")]
            let iter_result = partitions
                .par_iter()
                .with_min_len(min_len)
                .try_for_each_init(
                    || (held_state(programs.count), held_state(programs.default)),
                    |(count, default), row_indices| -> Result<()> {
                        let programs = ArgPrograms {
                            count: count.as_ref().or(programs.count),
                            default: default.as_ref().or(programs.default),
                        };
                        // Direct writing: each partition writes to its own indices
                        self.compute_window_for_partition_parallel(
                            &*window_func,
                            wf_info,
                            rows,
                            row_indices.clone(),
                            true,
                            precomputed_order_by,
                            col_index_map,
                            group_slots,
                            ctx,
                            &frame,
                            &args,
                            programs,
                            &parallel_results,
                        )
                    },
                );
            #[cfg(not(feature = "parallel"))]
            let iter_result = partitions.iter().try_for_each(|row_indices| -> Result<()> {
                // Direct writing: each partition writes to its own indices
                self.compute_window_for_partition_parallel(
                    &*window_func,
                    wf_info,
                    rows,
                    row_indices.clone(),
                    true,
                    precomputed_order_by,
                    col_index_map,
                    group_slots,
                    ctx,
                    &frame,
                    &args,
                    programs,
                    &parallel_results,
                )
            });
            iter_result?;

            // ParallelVec is done, results are written in place
            Ok(results)
        } else {
            // Sequential execution for small partition counts
            // MEMORY OPTIMIZATION: Write directly to final results array instead of
            // creating per-partition Vec<Value> and then mapping back
            let mut results: Vec<Value> = vec![NULL_VALUE; rows.len()];

            for row_indices in partitions.iter() {
                // MEMORY OPTIMIZATION: Direct writing variant - writes to results in-place
                self.compute_window_for_partition_direct(
                    &*window_func,
                    wf_info,
                    rows,
                    row_indices.clone(),
                    true,
                    precomputed_order_by,
                    columns,
                    col_index_map,
                    group_slots,
                    (ctx, blocks),
                    &frame,
                    &args,
                    &mut results,
                )?;
            }

            Ok(results)
        }
    }

    /// Compute window function for a single partition
    /// Returns (results in sorted order, sorted row indices) to avoid re-sorting in the caller
    /// precomputed_order_by: Optional precomputed ORDER BY values for ALL rows (avoids recomputation)
    /// skip_sorting: If true, skip sorting (rows are already pre-sorted by index)
    ///
    /// MEMORY OPTIMIZATION: This function uses index-based value access instead of cloning
    /// values into intermediate Vec<Value> collections. For LEAD/LAG/FIRST_VALUE/LAST_VALUE,
    /// values are accessed directly from all_rows via indices. For RANK/DENSE_RANK, we use
    /// ColumnarOrderByValues::rows_equal() to compare ORDER BY values without cloning.
    #[allow(clippy::too_many_arguments)]
    fn compute_window_for_partition(
        &self,
        window_func: &dyn WindowFunction,
        wf_info: &WindowFunctionInfo,
        all_rows: &[(i64, Row)],
        mut row_indices: Vec<usize>,
        precomputed_order_by: Option<&ColumnarOrderByValues>,
        columns: &[String],
        col_index_map: &StringMap<usize>,
        group_slots: &KeyMap<ExprKey, usize>,
        (ctx, blocks): (&ExecutionContext, Option<&dyn SubqueryExecutor>),
        args: &CallArgs,
        skip_sorting: bool,
    ) -> Result<(Vec<Value>, Vec<usize>)> {
        // Empty fallback for when no precomputed values are provided
        let empty_order_by = ColumnarOrderByValues {
            columns: vec![],
            ascending: vec![],
            nulls_first: vec![],
            num_rows: 0,
        };
        let order_by_values = precomputed_order_by.unwrap_or(&empty_order_by);

        // Sort partition by ORDER BY if specified (skip if already pre-sorted by index)
        if !skip_sorting && !wf_info.order_by.is_empty() && !order_by_values.is_empty() {
            ctx.charge(DeadlineSite::Window, row_indices.len())?;
            Self::sort_by_order_values(&mut row_indices, order_by_values);
        }

        // Empty partition: nothing to compute, and no argument evaluates
        if row_indices.is_empty() {
            return Ok((Vec::new(), row_indices));
        }
        let frame = Frame::read(wf_info, args, (ctx, blocks))?;
        let mut results = Vec::with_capacity(row_indices.len());
        self.compute_sorted_partition(
            window_func,
            wf_info,
            &frame,
            args,
            args.programs((columns, group_slots), (ctx, blocks))?,
            all_rows,
            &row_indices,
            order_by_values,
            col_index_map,
            group_slots,
            (ctx, blocks),
            |_, value| results.push(value),
        )?;
        Ok((results, row_indices))
    }

    /// Computes a window function that is not an aggregate over one sorted,
    /// non-empty partition, handing each row index its value
    #[allow(clippy::too_many_arguments)]
    fn compute_sorted_partition(
        &self,
        window_func: &dyn WindowFunction,
        wf_info: &WindowFunctionInfo,
        frame: &Frame,
        args: &CallArgs,
        programs: ArgPrograms,
        all_rows: &[(i64, Row)],
        row_indices: &[usize],
        order_by_values: &ColumnarOrderByValues,
        col_index_map: &StringMap<usize>,
        group_slots: &KeyMap<ExprKey, usize>,
        (ctx, blocks): (&ExecutionContext, Option<&dyn SubqueryExecutor>),
        mut emit: impl FnMut(usize, Value),
    ) -> Result<()> {
        // OPTIMIZATION: Pre-compute column index for function argument
        let input = ValueInput {
            column: wf_info
                .arguments
                .first()
                .and_then(|arg| self.resolve_column_index(arg, col_index_map, group_slots)),
            values: &args.input,
        };

        // MEMORY OPTIMIZATION: Compute rank info directly from ColumnarOrderByValues
        // instead of cloning ORDER BY values into a Vec<Value>
        // This uses rows_equal() for O(n) comparison without allocating order_values
        let is_rank_function = matches!(
            wf_info.name.as_str(),
            "RANK" | "DENSE_RANK" | "PERCENT_RANK"
        );
        let is_rank = wf_info.name == "RANK";
        let rank_info = if is_rank_function && !order_by_values.is_empty() {
            Self::precompute_rank_info_columnar(row_indices, order_by_values)
        } else {
            vec![]
        };

        let partition_len = row_indices.len();
        let frames = PartitionFrames::new(frame, row_indices, order_by_values);

        let mut vm = ExprVM::new();
        let what = count_argument(&wf_info.name).map_or("", |(_, what)| what);
        let count_at = |vm: &mut ExprVM, row_idx: usize, min: i64| {
            args.count_value(
                programs,
                vm,
                &all_rows[row_idx].1,
                ((ctx, blocks), what, min),
            )
        };
        // NTILE reads its bucket count at the partition's first row; LAG and
        // LEAD's offset is one value there when it is one for the statement
        let once = match wf_info.name.as_str() {
            "NTILE" => Some(count_at(&mut vm, row_indices[0], 1)?.unwrap_or(1)),
            "LEAD" | "LAG" if args.count.is_none() => {
                Some(count_at(&mut vm, row_indices[0], 0)?.unwrap_or(1))
            }
            _ => None,
        };
        // NTH_VALUE's n, kept from the first frame that reads it when it is
        // one for the statement
        let mut nth_once: Option<Option<usize>> = None;

        for (i, &row_idx) in row_indices.iter().enumerate() {
            ctx.charge(DeadlineSite::Window, 1)?;
            // Handle special functions
            let value = match wf_info.name.as_str() {
                // MEMORY OPTIMIZATION: Access values directly from all_rows via indices
                // instead of cloning into partition_values Vec
                "LEAD" | "LAG" => Self::compute_lead_lag_indexed(
                    wf_info.name == "LEAD",
                    match once {
                        Some(offset) => offset,
                        None => count_at(&mut vm, row_idx, 0)?.unwrap_or(1),
                    },
                    args.default_value(programs, &mut vm, &all_rows[row_idx].1, (ctx, blocks))?,
                    all_rows,
                    row_indices,
                    input,
                    i,
                )?,
                "NTILE" => Self::compute_ntile(once.unwrap_or(1), partition_len, i),
                "RANK" | "DENSE_RANK" => Self::compute_rank_fast(is_rank, &rank_info, i),
                "FIRST_VALUE" | "LAST_VALUE" | "NTH_VALUE" => {
                    let (frame_start, frame_end) = frames.bounds(frame, i);

                    // MEMORY OPTIMIZATION: Access values directly via indices
                    match wf_info.name.as_str() {
                        "FIRST_VALUE" => self.compute_first_value_indexed(
                            all_rows,
                            row_indices,
                            input,
                            frame_start,
                            frame_end,
                        )?,
                        "LAST_VALUE" => self.compute_last_value_indexed(
                            all_rows,
                            row_indices,
                            input,
                            frame_start,
                            frame_end,
                        )?,
                        // NTH_VALUE's n evaluates only for a frame that is not empty
                        "NTH_VALUE" if frame_start >= frame_end => Value::null_unknown(),
                        "NTH_VALUE" => {
                            let n = match nth_once {
                                Some(n) => n,
                                None => {
                                    let n = count_at(&mut vm, row_idx, 1)?;
                                    if args.count.is_none() {
                                        nth_once = Some(n);
                                    }
                                    n
                                }
                            };
                            match n {
                                Some(n) => Self::compute_nth_value_indexed(
                                    n,
                                    all_rows,
                                    row_indices,
                                    input,
                                    frame_start,
                                    frame_end,
                                ),
                                None => Value::null_unknown(),
                            }
                        }
                        _ => unreachable!(),
                    }
                }
                "PERCENT_RANK" => {
                    // (rank - 1) / (n - 1) with rank from the O(n) precompute
                    if partition_len <= 1 {
                        Value::Float(0.0)
                    } else {
                        let rank = rank_info.get(i).map(|&(gs, _)| gs + 1).unwrap_or(1);
                        Value::Float((rank - 1) as f64 / (partition_len - 1) as f64)
                    }
                }
                // peer-group end / n from the O(n) precompute
                "CUME_DIST" => Value::Float(frames.peers[i].1 as f64 / partition_len as f64),
                _ => {
                    // ROW_NUMBER and other simple functions - no values needed
                    window_func.process(&[], &[], i)?
                }
            };
            emit(row_idx, value);
        }

        Ok(())
    }

    /// Direct-writing variant of compute_window_for_partition
    /// Writes results directly to the provided results array, avoiding per-partition Vec allocation
    ///
    /// MEMORY OPTIMIZATION: Instead of returning (Vec<Value>, Vec<usize>) and mapping back,
    /// this writes directly to results[orig_idx] for each computed value.
    #[allow(clippy::too_many_arguments)]
    fn compute_window_for_partition_direct(
        &self,
        window_func: &dyn WindowFunction,
        wf_info: &WindowFunctionInfo,
        all_rows: &[(i64, Row)],
        mut row_indices: Vec<usize>,
        already_sorted: bool,
        precomputed_order_by: Option<&ColumnarOrderByValues>,
        columns: &[String],
        col_index_map: &StringMap<usize>,
        group_slots: &KeyMap<ExprKey, usize>,
        (ctx, blocks): (&ExecutionContext, Option<&dyn SubqueryExecutor>),
        frame: &Frame,
        args: &CallArgs,
        results: &mut [Value],
    ) -> Result<()> {
        // Empty fallback for when no precomputed values are provided
        let empty_order_by = ColumnarOrderByValues {
            columns: vec![],
            ascending: vec![],
            nulls_first: vec![],
            num_rows: 0,
        };
        let order_by_values = precomputed_order_by.unwrap_or(&empty_order_by);

        // Sort partition by ORDER BY if specified (the shared-partition
        // cache hands in pre-sorted indices)
        if !already_sorted && !wf_info.order_by.is_empty() && !order_by_values.is_empty() {
            ctx.charge(DeadlineSite::Window, row_indices.len())?;
            Self::sort_by_order_values(&mut row_indices, order_by_values);
        }

        if row_indices.is_empty() {
            return Ok(());
        }
        // DIRECT WRITE: Write to original row position, avoiding the mapping step
        self.compute_sorted_partition(
            window_func,
            wf_info,
            frame,
            args,
            args.programs((columns, group_slots), (ctx, blocks))?,
            all_rows,
            &row_indices,
            order_by_values,
            col_index_map,
            group_slots,
            (ctx, blocks),
            |row_idx, value| results[row_idx] = value,
        )
    }

    /// Parallel-safe variant of compute_window_for_partition_direct.
    /// Uses ParallelVec for safe writes to disjoint indices from multiple threads.
    ///
    /// MEMORY OPTIMIZATION: Eliminates per-partition Vec<Value> allocation and the
    /// final mapping/collect step in parallel execution path.
    #[allow(clippy::too_many_arguments)]
    fn compute_window_for_partition_parallel(
        &self,
        window_func: &dyn WindowFunction,
        wf_info: &WindowFunctionInfo,
        all_rows: &[(i64, Row)],
        mut row_indices: Vec<usize>,
        already_sorted: bool,
        precomputed_order_by: Option<&ColumnarOrderByValues>,
        col_index_map: &StringMap<usize>,
        group_slots: &KeyMap<ExprKey, usize>,
        ctx: &ExecutionContext,
        frame: &Frame,
        args: &CallArgs,
        programs: ArgPrograms,
        results: &ParallelVec,
    ) -> Result<()> {
        // Empty fallback for when no precomputed values are provided
        let empty_order_by = ColumnarOrderByValues {
            columns: vec![],
            ascending: vec![],
            nulls_first: vec![],
            num_rows: 0,
        };
        let order_by_values = precomputed_order_by.unwrap_or(&empty_order_by);

        // Sort partition by ORDER BY if specified (the shared-partition
        // cache hands in pre-sorted indices)
        if !already_sorted && !wf_info.order_by.is_empty() && !order_by_values.is_empty() {
            ctx.charge(DeadlineSite::Window, row_indices.len())?;
            Self::sort_by_order_values(&mut row_indices, order_by_values);
        }

        if row_indices.is_empty() {
            return Ok(());
        }
        // DIRECT WRITE: Write to original row position using ParallelVec
        self.compute_sorted_partition(
            window_func,
            wf_info,
            frame,
            args,
            programs,
            all_rows,
            &row_indices,
            order_by_values,
            col_index_map,
            group_slots,
            (ctx, None),
            |row_idx, value| results.write(row_idx, value),
        )
    }

    /// Precompute rank information using ColumnarOrderByValues directly (no cloning)
    ///
    /// Returns a vector of (group_start, dense_rank) for each position in sorted_indices.
    /// Uses rows_equal() for O(n) comparison without allocating intermediate Vec<Value>.
    #[inline]
    fn precompute_rank_info_columnar(
        sorted_indices: &[usize],
        order_by: &ColumnarOrderByValues,
    ) -> Vec<(usize, i64)> {
        let n = sorted_indices.len();
        if n == 0 {
            return vec![];
        }

        let mut result = Vec::with_capacity(n);

        // First row: group starts at 0, dense_rank = 1
        result.push((0, 1));

        let mut current_group_start = 0;
        let mut current_dense_rank: i64 = 1;

        for i in 1..n {
            // Compare ORDER BY values of adjacent sorted rows without cloning
            if !order_by.rows_equal(sorted_indices[i - 1], sorted_indices[i]) {
                // New group starts
                current_group_start = i;
                current_dense_rank += 1;
            }
            result.push((current_group_start, current_dense_rank));
        }

        result
    }

    /// The peer group of each sorted position as (start, exclusive end):
    /// rows with equal ORDER BY values, every row without an ORDER BY
    fn precompute_peer_groups(
        sorted_indices: &[usize],
        order_by: &ColumnarOrderByValues,
    ) -> Vec<(usize, usize)> {
        let n = sorted_indices.len();
        let mut groups = Vec::with_capacity(n);
        let mut group_start = 0;
        for i in 1..=n {
            if i == n || !order_by.rows_equal(sorted_indices[i - 1], sorted_indices[i]) {
                groups.resize(i, (group_start, i));
                group_start = i;
            }
        }
        groups
    }

    /// Compute LEAD or LAG using index-based access (no cloning).
    /// The offset and the current row's default are read by the caller;
    /// the default evaluates per row because it can reference row columns.
    fn compute_lead_lag_indexed(
        is_lead: bool,
        offset: usize,
        default_value: Value,
        all_rows: &[(i64, Row)],
        sorted_indices: &[usize],
        input: ValueInput<'_>,
        current_pos: usize,
    ) -> Result<Value> {
        // Calculate target position in sorted order
        let target_pos = if is_lead {
            current_pos.checked_add(offset)
        } else {
            // LAG
            current_pos.checked_sub(offset)
        };

        match target_pos {
            Some(pos) if pos < sorted_indices.len() => Ok(input
                .at(all_rows, sorted_indices[pos])
                .unwrap_or(default_value)),
            _ => Ok(default_value),
        }
    }

    /// Compute FIRST_VALUE using index-based access (no cloning)
    fn compute_first_value_indexed(
        &self,
        all_rows: &[(i64, Row)],
        sorted_indices: &[usize],
        input: ValueInput<'_>,
        frame_start: usize,
        frame_end: usize,
    ) -> Result<Value> {
        if frame_start >= frame_end || frame_start >= sorted_indices.len() {
            return Ok(Value::null_unknown());
        }
        Ok(input
            .at(all_rows, sorted_indices[frame_start])
            .unwrap_or_else(Value::null_unknown))
    }

    /// Compute LAST_VALUE using index-based access (no cloning)
    fn compute_last_value_indexed(
        &self,
        all_rows: &[(i64, Row)],
        sorted_indices: &[usize],
        input: ValueInput<'_>,
        frame_start: usize,
        frame_end: usize,
    ) -> Result<Value> {
        if frame_start >= frame_end || frame_end > sorted_indices.len() {
            return Ok(Value::null_unknown());
        }
        Ok(input
            .at(all_rows, sorted_indices[frame_end - 1])
            .unwrap_or_else(Value::null_unknown))
    }

    /// Compute NTH_VALUE using index-based access (no cloning); `n` counts
    /// from 1 within a frame that is not empty
    fn compute_nth_value_indexed(
        n: usize,
        all_rows: &[(i64, Row)],
        sorted_indices: &[usize],
        input: ValueInput<'_>,
        frame_start: usize,
        frame_end: usize,
    ) -> Value {
        if n > frame_end - frame_start {
            return Value::null_unknown();
        }
        input
            .at(all_rows, sorted_indices[frame_start + n - 1])
            .unwrap_or_else(Value::null_unknown)
    }

    /// Compute NTILE function; the bucket count is pre-resolved by the caller
    fn compute_ntile(n: usize, partition_size: usize, current_row: usize) -> Value {
        // NTILE divides rows into n buckets as evenly as possible.
        // If partition_size doesn't divide evenly by n, the first (partition_size % n)
        // buckets get one extra row.
        //
        // For example, NTILE(3) with 7 rows:
        // - base_size = 7 / 3 = 2 (rows per bucket)
        // - remainder = 7 % 3 = 1 (1 bucket gets an extra row)
        // - Bucket 1: rows 0, 1, 2 (3 rows - gets extra)
        // - Bucket 2: rows 3, 4 (2 rows)
        // - Bucket 3: rows 5, 6 (2 rows)

        if n >= partition_size {
            // More buckets than rows - each row gets its own bucket
            return Value::Integer((current_row + 1).min(n) as i64);
        }

        let base_size = partition_size / n;
        let remainder = partition_size % n;

        // Calculate which bucket this row belongs to
        // First 'remainder' buckets have (base_size + 1) rows
        // Remaining buckets have base_size rows
        let bucket = if current_row < remainder * (base_size + 1) {
            // Row is in one of the larger buckets
            current_row / (base_size + 1) + 1
        } else {
            // Row is in one of the smaller buckets
            let rows_in_larger_buckets = remainder * (base_size + 1);
            let row_in_smaller_section = current_row - rows_in_larger_buckets;
            remainder + row_in_smaller_section / base_size + 1
        };

        Value::Integer(bucket as i64)
    }

    /// Compute RANK or DENSE_RANK function using precomputed rank info.
    ///
    /// This is an O(1) lookup using the precomputed (group_start, dense_rank) tuple.
    #[inline]
    fn compute_rank_fast(is_rank: bool, rank_info: &[(usize, i64)], current_row: usize) -> Value {
        if rank_info.is_empty() || current_row >= rank_info.len() {
            return Value::Integer(1);
        }

        let (group_start, dense_rank) = rank_info[current_row];

        if is_rank {
            // RANK: 1-indexed position of first row in group
            Value::Integer((group_start + 1) as i64)
        } else {
            // DENSE_RANK: sequential group number
            Value::Integer(dense_rank)
        }
    }

    /// A value function's first argument for each of `rows` when it is not a
    /// column, read once ahead of the partitions; empty otherwise
    #[allow(clippy::too_many_arguments)]
    fn window_input(
        &self,
        wf_info: &WindowFunctionInfo,
        rows: &[(i64, Row)],
        columns: &[String],
        col_index_map: &StringMap<usize>,
        group_slots: &KeyMap<ExprKey, usize>,
        ctx: &ExecutionContext,
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<Vec<Value>> {
        let reads_values = matches!(
            wf_info.name.as_str(),
            "LAG" | "LEAD" | "FIRST_VALUE" | "LAST_VALUE" | "NTH_VALUE"
        );
        let Some(arg) = wf_info.arguments.first().filter(|arg| {
            reads_values
                && !matches!(arg, Expression::Star(_))
                && self
                    .resolve_column_index(arg, col_index_map, group_slots)
                    .is_none()
        }) else {
            return Ok(Vec::new());
        };
        let held = wf_info.held.as_ref().map(|held| &held.argument[..]);
        let mut eval = RowPrograms::compile([arg], columns, Some(group_slots), ctx, blocks, held)?;
        rows.iter().map(|(_, row)| eval.eval(row)).collect()
    }

    /// Resolve column index from expression, trying both qualified and unqualified names
    fn resolve_column_index(
        &self,
        expr: &Expression,
        col_index_map: &StringMap<usize>,
        group_slots: &KeyMap<ExprKey, usize>,
    ) -> Option<usize> {
        match expr {
            Expression::Identifier(_) | Expression::QualifiedIdentifier(_) => {
                base_column(expr, col_index_map, group_slots)
            }
            // A group item or aggregate computed before the window reads its slot,
            // and a derived table's aggregate column the name it carries
            _ => (!group_slots.is_empty())
                .then(|| group_slots.get(&ExprKey::of(expr)).copied())
                .flatten()
                .or_else(|| {
                    derived_aggregate_column_name(expr)
                        .and_then(|name| col_index_map.get(name.to_lowercase().as_str()).copied())
                }),
        }
    }

    /// Precompute `wf`'s ORDER BY values for all rows using columnar layout
    /// Returns a ColumnarOrderByValues structure for cache-efficient sorting
    #[allow(clippy::too_many_arguments)]
    fn precompute_order_by_values(
        &self,
        wf: &WindowFunctionInfo,
        rows: &[(i64, Row)],
        columns: &[String],
        col_index_map: &StringMap<usize>,
        group_slots: &KeyMap<ExprKey, usize>,
        ctx: &ExecutionContext,
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<ColumnarOrderByValues> {
        let order_by = &wf.order_by[..];
        let num_rows = rows.len();
        let num_cols = order_by.len();

        if num_cols == 0 || num_rows == 0 {
            return Ok(ColumnarOrderByValues {
                columns: vec![],
                ascending: vec![],
                nulls_first: vec![],
                num_rows: 0,
            });
        }

        // Extract ascending flags once (not per row!)
        let ascending_flags: Vec<bool> = order_by.iter().map(|ob| ob.ascending).collect();
        let nulls_first_flags: Vec<bool> = order_by
            .iter()
            .map(|ob| crate::core::value::nulls_first(ob.ascending, ob.nulls_first))
            .collect();

        // Each key a column holds, by its name; none when a key is computed
        // or names no column, which the compiled path reports
        let order_by_indices: Option<Vec<usize>> = order_by
            .iter()
            .map(|ob| base_column(&ob.expression, col_index_map, group_slots))
            .collect();

        // Pre-allocate columns with exact capacity
        let mut result_columns: Vec<Vec<Value>> = (0..num_cols)
            .map(|_| Vec::with_capacity(num_rows))
            .collect();

        if let Some(order_by_indices) = order_by_indices {
            // Extract values column by column for better cache locality
            for (col_idx, src_idx) in order_by_indices.iter().enumerate() {
                let col = &mut result_columns[col_idx];
                for (_, row) in rows {
                    col.push(
                        row.get(*src_idx)
                            .cloned()
                            .unwrap_or_else(Value::null_unknown),
                    );
                }
            }
        } else {
            // Extract order_by expressions
            let order_exprs: Vec<Expression> =
                order_by.iter().map(|ob| ob.expression.clone()).collect();

            // A group item or aggregate in ORDER BY reads its slot
            let mut eval = RowPrograms::compile(
                &order_exprs,
                columns,
                Some(group_slots),
                ctx,
                blocks,
                wf.held.as_ref().map(|held| &*held.order),
            )?;
            let mut values = Vec::with_capacity(num_cols);
            for (_, row) in rows {
                ctx.charge(DeadlineSite::Window, 1)?;
                eval.eval_into(row, &mut values)?;
                for (col_idx, value) in values.drain(..).enumerate() {
                    if col_idx < result_columns.len() {
                        result_columns[col_idx].push(value);
                    }
                }
            }
        }

        Ok(ColumnarOrderByValues {
            columns: result_columns,
            ascending: ascending_flags,
            nulls_first: nulls_first_flags,
            num_rows,
        })
    }

    /// Check if rows are already pre-sorted by the window ORDER BY column
    /// Returns true if we can skip sorting
    fn check_rows_presorted(
        &self,
        wf_info: &WindowFunctionInfo,
        pre_sorted: Option<&WindowPreSortedState>,
    ) -> bool {
        let pre_sorted = match pre_sorted {
            Some(ps) => ps,
            None => return false,
        };

        // Only optimize if there's exactly one ORDER BY column (simple case)
        if wf_info.order_by.len() != 1 {
            return false;
        }

        let order_by = &wf_info.order_by[0];

        // Extract column name from ORDER BY expression
        let order_col = match &order_by.expression {
            Expression::Identifier(id) => id.value_lower.clone(),
            Expression::QualifiedIdentifier(qid) => qid.name.value_lower.clone(),
            _ => return false, // Complex expressions can't be pre-sorted
        };

        // Check if pre-sorted column matches and direction matches
        order_col == pre_sorted.column && order_by.ascending == pre_sorted.ascending
    }

    /// Sort row indices using precomputed ORDER BY values (columnar layout)
    fn sort_by_order_values(row_indices: &mut [usize], order_by_values: &ColumnarOrderByValues) {
        if row_indices.len() < 2 || order_by_values.is_empty() {
            return;
        }

        // Check if single ORDER BY column (most common case) - use fast path
        let is_single_order_by = order_by_values.num_columns() == 1;

        if is_single_order_by {
            // Fast path: single ORDER BY column with type-specific comparison
            let ascending = order_by_values.is_ascending(0);
            let nulls_first = order_by_values.nulls_first(0);

            // Get direct reference to the column for cache-efficient access
            let col = &order_by_values.columns[0];

            // Detect column type from first non-null value (single pass)
            #[derive(Clone, Copy, PartialEq)]
            enum DetectedType {
                Unknown,
                Integer,
                Float,
                Mixed,
            }

            // A 100-row sample picks the candidate fast path; the typed
            // extractors bail to the generic sort when the type drifts
            // past the sample, so this is only a hint
            let mut detected = DetectedType::Unknown;
            for &idx in row_indices.iter().take(100) {
                if let Some(val) = col.get(idx) {
                    match val {
                        Value::Integer(_) => {
                            if detected == DetectedType::Unknown {
                                detected = DetectedType::Integer;
                            } else if detected != DetectedType::Integer {
                                detected = DetectedType::Mixed;
                                break;
                            }
                        }
                        Value::Float(_) => {
                            if detected == DetectedType::Unknown {
                                detected = DetectedType::Float;
                            } else if detected != DetectedType::Float {
                                detected = DetectedType::Mixed;
                                break;
                            }
                        }
                        Value::Null(_) => {
                            // Skip nulls, they're handled by unwrap_or in sort functions
                        }
                        _ => {
                            detected = DetectedType::Mixed;
                            break;
                        }
                    }
                }
            }

            match detected {
                DetectedType::Integer
                    if Self::sort_by_integer_key_columnar(
                        row_indices,
                        col,
                        ascending,
                        nulls_first,
                    ) =>
                {
                    return;
                }
                DetectedType::Float
                    if Self::sort_by_float_key_columnar(
                        row_indices,
                        col,
                        ascending,
                        nulls_first,
                    ) =>
                {
                    return;
                }
                _ => {}
            }
            // Mixed types, unknown, or drift past the sample - generic sort
            Self::sort_single_column_columnar(row_indices, col, ascending, nulls_first);
            return;
        }

        // Multi-column ORDER BY: use parallel sort for large partitions
        const PARALLEL_THRESHOLD: usize = 10_000;

        if row_indices.len() >= PARALLEL_THRESHOLD {
            #[cfg(feature = "parallel")]
            row_indices.par_sort_unstable_by(|&a, &b| {
                Self::compare_order_values_columnar(order_by_values, a, b)
            });
            #[cfg(not(feature = "parallel"))]
            row_indices.sort_unstable_by(|&a, &b| {
                Self::compare_order_values_columnar(order_by_values, a, b)
            });
        } else {
            row_indices.sort_unstable_by(|&a, &b| {
                Self::compare_order_values_columnar(order_by_values, a, b)
            });
        }
    }

    /// Compare two rows by their ORDER BY values (columnar layout)
    #[inline]
    fn compare_order_values_columnar(
        order_by_values: &ColumnarOrderByValues,
        a: usize,
        b: usize,
    ) -> Ordering {
        for col_idx in 0..order_by_values.num_columns() {
            let a_val = order_by_values.get(a, col_idx).filter(|v| !v.is_null());
            let b_val = order_by_values.get(b, col_idx).filter(|v| !v.is_null());
            let cmp = match (a_val, b_val) {
                (Some(av), Some(bv)) => {
                    let cmp = Self::compare_values_fast(av, bv);
                    if order_by_values.is_ascending(col_idx) {
                        cmp
                    } else {
                        cmp.reverse()
                    }
                }
                (None, None) => Ordering::Equal,
                (None, _) if order_by_values.nulls_first(col_idx) => Ordering::Less,
                (None, _) => Ordering::Greater,
                (_, None) if order_by_values.nulls_first(col_idx) => Ordering::Greater,
                (_, None) => Ordering::Less,
            };

            if cmp != Ordering::Equal {
                return cmp;
            }
        }
        Ordering::Equal
    }

    /// Value comparison for the window sort, ascending with NULL last
    #[inline]
    fn compare_values_fast(a: &Value, b: &Value) -> Ordering {
        crate::core::value::compare_order_key(Some(a), Some(b), true, None)
    }

    /// Ultra-fast sort for integer ORDER BY column (columnar layout)
    /// Returns false without touching row_indices when a non-Integer,
    /// non-NULL value appears (type drift past the detection sample)
    fn sort_by_integer_key_columnar(
        row_indices: &mut [usize],
        col: &[Value],
        ascending: bool,
        nulls_first: bool,
    ) -> bool {
        const PARALLEL_THRESHOLD: usize = 50_000;

        // OPTIMIZATION: Pre-extract sort keys to avoid bounds checking in the comparison hot path.
        // The sort comparator is called O(n log n) times, and each .get() does bounds checking.
        // By pre-extracting into a Vec<i64>, we pay O(k) allocation cost but get O(1) unchecked
        // access during sorting, which is a significant win for large partitions.
        //
        // We build a parallel array of (original_position, sort_key) and sort by key,
        // then extract the sorted positions back to row_indices.
        let n = row_indices.len();
        if n < 2 {
            return true;
        }

        // Pre-extract sort keys: O(k) where k = partition size.
        // NULL rows are kept out of band instead of using a sentinel key,
        // so a genuine i64::MAX row can never tie with NULLs and the hot
        // sort stays a bare-u64 comparison. The i64 -> u64 map is
        // order-preserving (flip the sign bit).
        let mut keyed: Vec<(usize, u64)> = Vec::with_capacity(n);
        let mut null_indices: Vec<usize> = Vec::new();
        for &idx in row_indices.iter() {
            match col.get(idx) {
                Some(Value::Integer(i)) => keyed.push((idx, (*i as u64) ^ (1u64 << 63))),
                Some(Value::Null(_)) | None => null_indices.push(idx),
                _ => return false, // type drift
            }
        }

        // Sort by pre-extracted key - no bounds checking in comparison!
        if n >= PARALLEL_THRESHOLD {
            if ascending {
                #[cfg(feature = "parallel")]
                keyed.par_sort_unstable_by_key(|&(_, key)| key);
                #[cfg(not(feature = "parallel"))]
                keyed.sort_unstable_by_key(|&(_, key)| key);
            } else {
                #[cfg(feature = "parallel")]
                keyed.par_sort_unstable_by_key(|&(_, key)| std::cmp::Reverse(key));
                #[cfg(not(feature = "parallel"))]
                keyed.sort_unstable_by_key(|&(_, key)| std::cmp::Reverse(key));
            }
        } else if ascending {
            keyed.sort_unstable_by_key(|&(_, key)| key);
        } else {
            keyed.sort_unstable_by_key(|&(_, key)| std::cmp::Reverse(key));
        }

        // Write back: NULLs strictly first or last, as the ORDER BY places them.
        // For floats this also fixes the old sentinel's misplacement of
        // NULLs before +inf and NaN
        let mut pos = 0;
        if nulls_first {
            for &idx in &null_indices {
                row_indices[pos] = idx;
                pos += 1;
            }
        }
        for (idx, _) in keyed {
            row_indices[pos] = idx;
            pos += 1;
        }
        if !nulls_first {
            for &idx in &null_indices {
                row_indices[pos] = idx;
                pos += 1;
            }
        }
        true
    }

    /// Fast sort for float ORDER BY column (columnar layout)
    /// Returns false without touching row_indices when a value that is
    /// neither Float nor NULL appears (type drift past the sample)
    fn sort_by_float_key_columnar(
        row_indices: &mut [usize],
        col: &[Value],
        ascending: bool,
        nulls_first: bool,
    ) -> bool {
        const PARALLEL_THRESHOLD: usize = 50_000;

        // OPTIMIZATION: Pre-extract sort keys to avoid bounds checking in the comparison hot path.
        // The sort comparator is called O(n log n) times, and each .get() does bounds checking.
        // By pre-extracting into a Vec<f64>, we pay O(k) allocation cost but get O(1) unchecked
        // access during sorting. For floats, we also use to_bits() to enable faster integer
        // comparison via sort_by_key instead of sort_by with a closure.
        let n = row_indices.len();
        if n < 2 {
            return true;
        }

        // Pre-extract sort keys as ordered bits for fast integer
        // comparison. The leading class separates NULLs from values, so a
        // genuine f64::MAX row can never tie with NULL rows; NaN keeps a
        // maximal key inside the value class (after all reals, before
        // NULLs, matching the generic comparator)
        let mut keyed: Vec<(usize, u64)> = Vec::with_capacity(n);
        let mut null_indices: Vec<usize> = Vec::new();
        for &idx in row_indices.iter() {
            match col.get(idx) {
                Some(Value::Float(f)) => {
                    let bits = if f.is_nan() {
                        u64::MAX // all NaNs equal, after every real
                    } else {
                        let b = f.to_bits();
                        // Flip sign bit and conditionally flip all bits
                        // for proper ordering
                        if (b & (1u64 << 63)) != 0 {
                            !b // Negative: flip all bits
                        } else {
                            b | (1u64 << 63) // Positive: set sign bit
                        }
                    };
                    keyed.push((idx, bits));
                }
                Some(Value::Null(_)) | None => null_indices.push(idx),
                _ => return false, // type drift
            }
        }

        // Sort by pre-extracted key - no bounds checking, pure integer comparison!
        if n >= PARALLEL_THRESHOLD {
            if ascending {
                #[cfg(feature = "parallel")]
                keyed.par_sort_unstable_by_key(|&(_, key)| key);
                #[cfg(not(feature = "parallel"))]
                keyed.sort_unstable_by_key(|&(_, key)| key);
            } else {
                #[cfg(feature = "parallel")]
                keyed.par_sort_unstable_by_key(|&(_, key)| std::cmp::Reverse(key));
                #[cfg(not(feature = "parallel"))]
                keyed.sort_unstable_by_key(|&(_, key)| std::cmp::Reverse(key));
            }
        } else if ascending {
            keyed.sort_unstable_by_key(|&(_, key)| key);
        } else {
            keyed.sort_unstable_by_key(|&(_, key)| std::cmp::Reverse(key));
        }

        // Write back: NULLs strictly first or last, as the ORDER BY places them.
        // For floats this also fixes the old sentinel's misplacement of
        // NULLs before +inf and NaN
        let mut pos = 0;
        if nulls_first {
            for &idx in &null_indices {
                row_indices[pos] = idx;
                pos += 1;
            }
        }
        for (idx, _) in keyed {
            row_indices[pos] = idx;
            pos += 1;
        }
        if !nulls_first {
            for &idx in &null_indices {
                row_indices[pos] = idx;
                pos += 1;
            }
        }
        true
    }

    /// Single column generic sort (columnar layout)
    fn sort_single_column_columnar(
        row_indices: &mut [usize],
        col: &[Value],
        ascending: bool,
        nulls_first: bool,
    ) {
        const PARALLEL_THRESHOLD: usize = 10_000;
        let compare = |&a: &usize, &b: &usize| -> Ordering {
            let a_val = col.get(a).filter(|v| !v.is_null());
            let b_val = col.get(b).filter(|v| !v.is_null());
            match (a_val, b_val) {
                (Some(a), Some(b)) => {
                    let cmp = Self::compare_values_fast(a, b);
                    if ascending {
                        cmp
                    } else {
                        cmp.reverse()
                    }
                }
                (None, None) => Ordering::Equal,
                (None, _) if nulls_first => Ordering::Less,
                (None, _) => Ordering::Greater,
                (_, None) if nulls_first => Ordering::Greater,
                (_, None) => Ordering::Less,
            }
        };

        if row_indices.len() >= PARALLEL_THRESHOLD {
            #[cfg(feature = "parallel")]
            row_indices.par_sort_unstable_by(compare);
            #[cfg(not(feature = "parallel"))]
            row_indices.sort_unstable_by(compare);
        } else {
            row_indices.sort_unstable_by(compare);
        }
    }

    /// The aggregate's argument per row, NULL where its FILTER rejects the
    /// row, and whether it keeps each row; a held plan's FILTER program in
    /// `held`, a group item or aggregate read from its slot in `slots`
    #[allow(clippy::too_many_arguments)]
    fn window_filtered_values(
        &self,
        (filter, held): (&Expression, Option<&[HeldProgram]>),
        rows: &[(i64, Row)],
        (columns, slots): (&[String], &KeyMap<ExprKey, usize>),
        ctx: &ExecutionContext,
        arg_col_idx: Option<usize>,
        expression_values: &[Value],
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<(Vec<Value>, Vec<bool>)> {
        let mut eval = RowPrograms::compile([filter], columns, Some(slots), ctx, blocks, held)?;
        let mut values = Vec::with_capacity(rows.len());
        let mut kept = Vec::with_capacity(rows.len());
        for (idx, (_, row)) in rows.iter().enumerate() {
            ctx.charge(DeadlineSite::Window, 1)?;
            let keeps = condition_truth(&eval.eval(row)?)? == Some(true);
            values.push(if keeps {
                window_argument_value(rows, idx, arg_col_idx, expression_values).clone()
            } else {
                Value::null_unknown()
            });
            kept.push(keeps);
        }
        Ok((values, kept))
    }

    /// The running state of an aggregate window call, built as every
    /// aggregate path builds it; `ordered` when the call's ORDER BY keys are fed
    fn window_aggregate_state(
        &self,
        wf_info: &WindowFunctionInfo,
        ordered: bool,
    ) -> Result<crate::functions::aggregate::AggregateState> {
        let order_by: &[OrderByExpression] = if ordered { &wf_info.call_order_by } else { &[] };
        Self::aggregate_state(
            global_registry(),
            &wf_info.name,
            wf_info.is_distinct,
            &wf_info.extra_args,
            order_by,
        )
        .ok_or_else(|| Error::NotSupported(format!("Unknown aggregate function: {}", wf_info.name)))
    }

    /// The keys the call's own ORDER BY gives each row, empty without one or
    /// for an aggregate that does not order its input; a group item or
    /// aggregate read from its slot in `slots`
    fn window_call_sort_keys(
        &self,
        wf_info: &WindowFunctionInfo,
        rows: &[(i64, Row)],
        (columns, slots): (&[String], &KeyMap<ExprKey, usize>),
        ctx: &ExecutionContext,
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<Vec<Vec<Value>>> {
        if wf_info.call_order_by.is_empty()
            || !global_registry()
                .get_aggregate(&wf_info.name)
                .is_some_and(|f| f.supports_order_by())
        {
            return Ok(Vec::new());
        }
        let mut evals = RowPrograms::compile(
            wf_info.call_order_by.iter().map(|order| &order.expression),
            columns,
            Some(slots),
            ctx,
            blocks,
            wf_info.held.as_ref().map(|held| &*held.call_order),
        )?;
        let mut sort_keys = Vec::with_capacity(rows.len());
        for (_, row) in rows {
            ctx.charge(DeadlineSite::Window, 1)?;
            let mut key = Vec::with_capacity(wf_info.call_order_by.len());
            evals.eval_into(row, &mut key)?;
            sort_keys.push(key);
        }
        Ok(sort_keys)
    }

    /// Compute aggregate function as window function (SUM, COUNT, AVG, MIN, MAX)
    /// cached_order_by: Optional precomputed ORDER BY values from cache to avoid redundant computation
    #[allow(clippy::too_many_arguments)]
    fn compute_aggregate_window_function(
        &self,
        wf_info: &WindowFunctionInfo,
        rows: &[(i64, Row)],
        columns: &[String],
        col_index_map: &StringMap<usize>,
        group_slots: &KeyMap<ExprKey, usize>,
        ctx: &ExecutionContext,
        pre_sorted: Option<&WindowPreSortedState>,
        cached_order_by: Option<&ColumnarOrderByValues>,
        partition_cache: &mut Vec<(OverClauseKey, SharedSortedPartitions)>,
        args: &CallArgs,
        blocks: Option<&dyn SubqueryExecutor>,
    ) -> Result<Vec<Value>> {
        // Check if this is COUNT(*) - Star expression means count all rows
        let is_count_star =
            !wf_info.arguments.is_empty() && matches!(wf_info.arguments[0], Expression::Star(_));

        // Get the column index for the aggregate argument
        let mut arg_col_idx: Option<usize> = if !wf_info.arguments.is_empty() && !is_count_star {
            self.resolve_column_index(&wf_info.arguments[0], col_index_map, group_slots)
        } else {
            // COUNT(*) has no arguments or Star expression
            None
        };

        // Check if the argument is an expression that needs evaluation
        // This handles cases like SUM(val * 2) or SUM(SUM(val)) in grouped results
        // But NOT for COUNT(*) which should just count rows
        let has_expression_arg =
            !wf_info.arguments.is_empty() && !is_count_star && arg_col_idx.is_none();

        // Pre-compute expression values for all rows if needed
        let mut expression_values: Vec<Value> = if has_expression_arg {
            let held = wf_info.held.as_ref().map(|held| &held.argument[..]);
            let mut eval = RowPrograms::compile(
                &wf_info.arguments[..1],
                columns,
                Some(group_slots),
                ctx,
                blocks,
                held,
            )?;
            rows.iter()
                .map(|(_, row)| {
                    ctx.charge(DeadlineSite::Window, 1)?;
                    eval.eval(row)
                })
                .collect::<Result<_>>()?
        } else {
            vec![]
        };

        // A FILTER hides a row by handing the aggregate a NULL, which every
        // aggregate skips, so the frames below read one plain value column
        let mut kept = Vec::new();
        if let Some(filter) = wf_info.filter.as_deref() {
            (expression_values, kept) = self.window_filtered_values(
                (filter, wf_info.held.as_ref().map(|held| &held.filter[..])),
                rows,
                (columns, group_slots),
                ctx,
                arg_col_idx,
                &expression_values,
                blocks,
            )?;
            arg_col_idx = None;
        }

        // The keys the call's own ORDER BY gives each row, empty without one
        let sort_keys =
            self.window_call_sort_keys(wf_info, rows, (columns, group_slots), ctx, blocks)?;
        let keys: Option<&[Vec<Value>]> = (!sort_keys.is_empty()).then_some(&sort_keys);

        // The arguments after the first of each row, when read for each row;
        // NULL at a row the FILTER rejects, which reads none
        let later = match wf_info.row_args {
            true => wf_info.arguments.get(1..).unwrap_or_default(),
            false => &[],
        };
        let mut row_args = Vec::with_capacity(rows.len() * later.len());
        if !later.is_empty() {
            let held = wf_info.held.as_ref().map(|held| &*held.args);
            let mut evals =
                RowPrograms::compile(later, columns, Some(group_slots), ctx, blocks, held)?;
            let mut read = Vec::with_capacity(later.len());
            for (idx, (_, row)) in rows.iter().enumerate() {
                ctx.charge(DeadlineSite::Window, 1)?;
                match kept.get(idx) {
                    Some(false) => read.resize(later.len(), Value::null_unknown()),
                    _ => evals.eval_into(row, &mut read)?,
                }
                row_args.append(&mut read);
            }
        }
        let input = AggregateInput {
            rows,
            column: arg_col_idx,
            values: &expression_values,
            keys,
            args: &row_args,
            width: later.len(),
        };

        // Use precomputed ORDER BY values from cache if available
        let empty_order_by = ColumnarOrderByValues {
            columns: vec![],
            ascending: vec![],
            nulls_first: vec![],
            num_rows: 0,
        };
        let order_by_values: &ColumnarOrderByValues = cached_order_by.unwrap_or(&empty_order_by);

        // Check if we can skip sorting (index optimization)
        // Only applies when there's no PARTITION BY (single partition)
        let skip_sorting =
            wf_info.partition_by_exprs.is_empty() && self.check_rows_presorted(wf_info, pre_sorted);

        // Resolve partitions once per distinct OVER clause (map build and
        // per-partition sort shared across window functions). The
        // presorted-by-index path keeps unsorted indices, so it bypasses
        // the shared cache
        let owned_partitions: Option<Vec<Vec<usize>>> = if skip_sorting {
            Some(Self::build_partition_map(
                wf_info,
                rows,
                columns,
                col_index_map,
                group_slots,
                ctx,
                blocks,
            )?)
        } else {
            None
        };
        let shared_partitions = match &owned_partitions {
            Some(_) => None,
            None => Some(self.shared_sorted_partitions(
                wf_info,
                rows,
                columns,
                col_index_map,
                group_slots,
                ctx,
                None,
                cached_order_by,
                partition_cache,
                blocks,
            )?),
        };
        // Borrow the shared entry instead of cloning the index vectors
        let partitions: &[Vec<usize>] = match (&owned_partitions, &shared_partitions) {
            (Some(owned), _) => owned,
            (None, Some(shared)) => shared,
            (None, None) => &[],
        };

        // Compute aggregate for each partition
        // OPTIMIZATION: Use Option<Value> with vec![None; n] - None is just a discriminant
        // (no data to clone), much faster than vec![NULL_VALUE; n] which clones ~32 byte Values
        // No row, no frame offset evaluates
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(error) = &wf_info.extra_error {
            return Err(error.clone());
        }
        let frame = Frame::read(wf_info, args, (ctx, blocks))?;
        let mut results: Vec<Option<Value>> = vec![None; rows.len()];

        for row_indices in partitions.iter() {
            let row_indices = row_indices.as_slice();
            ctx.charge(DeadlineSite::Window, row_indices.len())?;
            // Partitions from the shared cache arrive pre-sorted
            if !wf_info.order_by.is_empty() || wf_info.frame.is_some() {
                let frames = PartitionFrames::new(&frame, row_indices, order_by_values);

                // Get aggregate function ONCE, reuse with reset() for each row
                let mut agg_func = self.window_aggregate_state(wf_info, keys.is_some())?;

                // O(n) incremental accumulation instead of O(n²) reset when
                // the frame only grows; DISTINCT needs the full set
                if frame.only_grows() && !wf_info.is_distinct {
                    // O(n) incremental path: frame start is always 0, only end grows.
                    // Accumulate new values as frame_end advances, never reset.
                    let mut prev_end = 0usize;
                    for (i, &row_idx) in row_indices.iter().enumerate() {
                        let frame_end = frames.bounds(&frame, i).1;

                        // Accumulate only the new values since prev_end
                        accumulate_frame(&mut agg_func, &row_indices[prev_end..frame_end], input);
                        if frame_end > prev_end {
                            prev_end = frame_end;
                        }
                        results[row_idx] = Some(agg_func.result()?);
                    }
                } else {
                    for (i, &row_idx) in row_indices.iter().enumerate() {
                        // Reset aggregate state for new frame computation
                        agg_func.reset();
                        let (frame_start, frame_end) = frames.bounds(&frame, i);
                        ctx.charge(
                            DeadlineSite::Window,
                            frame_end.saturating_sub(frame_start) + 1,
                        )?;

                        // Accumulate values within the frame
                        accumulate_frame(
                            &mut agg_func,
                            &row_indices[frame_start..frame_end],
                            input,
                        );
                        results[row_idx] = Some(agg_func.result()?);
                    }
                } // end of else (non-incremental path)
            } else {
                // Without ORDER BY or a frame, compute aggregate over entire partition
                let mut agg_func = self.window_aggregate_state(wf_info, keys.is_some())?;

                // Accumulate all values in the partition
                accumulate_frame(&mut agg_func, row_indices, input);
                let aggregate_result = agg_func.result()?;

                // Assign the same aggregate result to all rows in the partition
                for &row_idx in row_indices {
                    results[row_idx] = Some(aggregate_result.clone());
                }
            }
        }

        // Unwrap all values (all indices should have been written)
        Ok(results
            .into_iter()
            .map(|opt| opt.unwrap_or(NULL_VALUE))
            .collect())
    }
}

/// The definition among `defs` that `window` names and resolves to, by its
/// position, and whether the window reads that definition's ORDER BY and frame
fn definition_read(
    window: &WindowExpression,
    defs: &[WindowDefinition],
) -> Option<(usize, bool, bool)> {
    let (Some((at, def)), Some((_, order_by, frame))) = (window.named(defs), window.resolved(defs))
    else {
        return None;
    };
    let frame_read = frame.is_some_and(|f| def.frame.as_ref().is_some_and(|d| std::ptr::eq(f, d)));
    Some((
        at,
        std::ptr::eq(order_by, def.order_by.as_slice()),
        frame_read,
    ))
}

#[cfg(test)]
mod tests {

    use super::*;
    use crate::storage::mvcc::engine::MVCCEngine;
    use std::sync::Arc;

    fn create_test_executor() -> Executor {
        let engine = MVCCEngine::in_memory();
        engine.open_engine().unwrap();
        Executor::new(Arc::new(engine))
    }

    fn setup_test_data(executor: &Executor) {
        executor
            .execute(
                "CREATE TABLE employees (id INTEGER PRIMARY KEY, name TEXT, dept TEXT, salary INTEGER)",
            )
            .unwrap();
        executor
            .execute("INSERT INTO employees VALUES (1, 'Alice', 'Engineering', 100000)")
            .unwrap();
        executor
            .execute("INSERT INTO employees VALUES (2, 'Bob', 'Engineering', 90000)")
            .unwrap();
        executor
            .execute("INSERT INTO employees VALUES (3, 'Carol', 'Sales', 80000)")
            .unwrap();
        executor
            .execute("INSERT INTO employees VALUES (4, 'Dave', 'Sales', 85000)")
            .unwrap();
        executor
            .execute("INSERT INTO employees VALUES (5, 'Eve', 'Engineering', 95000)")
            .unwrap();
    }

    #[test]
    fn a_group_value_a_hidden_item_carries_is_copied_once_for_the_sort() {
        let executor = create_test_executor();
        // A window in ORDER BY has the sort carry each group value no column copies
        let sql = "SELECT DISTINCT ON (r + a % 4) COUNT(*) % 5 AS r, ROW_NUMBER() OVER () AS n \
                   FROM t GROUP BY a % 4, id ORDER BY ROW_NUMBER() OVER ()";
        let mut statements = crate::parser::parse_sql(sql).unwrap();
        let Statement::Select(stmt) = statements.remove(0) else {
            panic!("{sql} is no SELECT");
        };
        let classification = crate::executor::query_classification::get_classification(&stmt);
        let stmt = Executor::with_distinct_on_items(&stmt, &classification).unwrap();
        // The slots of the groups: a % 4, id and the count
        let Expression::Infix(key) = &stmt.distinct_on[0] else {
            panic!("the key of {sql} adds two values");
        };
        let mut slots = KeyMap::default();
        slots.insert(ExprKey::of(&key.right), 0);
        slots.insert(ExprKey::column("id"), 1);
        slots.insert(ExprKey::of(&stmt.columns[0]), 2);
        let columns = ["a % 4", "id", "COUNT(*)"].map(String::from);
        let groups = [(
            0,
            Row::from_values([10, 20, 1].map(Value::Integer).to_vec()),
        )];
        let ctx = ExecutionContext::new();
        let (mut result, _) = executor
            .execute_select_with_window_functions_internal(
                &stmt,
                &ctx,
                &groups,
                &columns,
                &slots,
                None,
                None,
                (None, None),
            )
            .unwrap();
        assert!(result.next());
        for value in [10, 20] {
            let copies = (result.row().iter())
                .filter(|held| **held == Value::Integer(value))
                .count();
            assert_eq!(copies, 1, "{value} of {sql}: {:?}", result.row());
        }
    }

    #[test]
    fn test_row_number_basic() {
        let executor = create_test_executor();
        setup_test_data(&executor);

        let mut result = executor
            .execute("SELECT name, ROW_NUMBER() OVER () FROM employees")
            .unwrap();

        let columns = result.columns();
        assert!(columns.len() >= 2);

        let mut count = 0;
        while result.next() {
            count += 1;
        }
        assert_eq!(count, 5);
    }

    #[test]
    fn test_row_number_with_order() {
        let executor = create_test_executor();
        setup_test_data(&executor);

        let mut result = executor
            .execute("SELECT name, ROW_NUMBER() OVER (ORDER BY salary DESC) FROM employees")
            .unwrap();

        let mut found_rows = false;
        while result.next() {
            found_rows = true;
        }
        assert!(found_rows);
    }

    #[test]
    fn test_row_number_with_partition() {
        let executor = create_test_executor();
        setup_test_data(&executor);

        let mut result = executor
            .execute("SELECT name, dept, ROW_NUMBER() OVER (PARTITION BY dept) FROM employees")
            .unwrap();

        let mut count = 0;
        while result.next() {
            count += 1;
        }
        assert_eq!(count, 5);
    }

    #[test]
    fn test_has_window_functions() {
        use crate::executor::query_classification::get_classification;

        // Test with window function
        let mut parser = crate::parser::Parser::new("SELECT ROW_NUMBER() OVER () FROM test");
        if let Ok(program) = parser.parse_program()
            && let crate::parser::ast::Statement::Select(stmt) = &program.statements[0]
        {
            let classification = get_classification(stmt);
            assert!(classification.has_window_functions);
        }

        // Test without window function
        let mut parser2 = crate::parser::Parser::new("SELECT * FROM test");
        if let Ok(program) = parser2.parse_program()
            && let crate::parser::ast::Statement::Select(stmt) = &program.statements[0]
        {
            let classification = get_classification(stmt);
            assert!(!classification.has_window_functions);
        }
    }

    #[test]
    fn test_window_function_info() {
        let info = WindowFunctionInfo {
            name: "ROW_NUMBER".to_string(),
            arguments: vec![],
            partition_by: vec!["dept".to_string()],
            partition_by_exprs: vec![],
            order_by: vec![],
            frame: None,
            column_name: "rn".to_string(),
            is_distinct: false,
            filter: None,
            call_order_by: Box::new([]),
            extra_args: Vec::new(),
            extra_error: None,
            row_args: false,
            order_key: SmallVec::new(),
            over_key: (SmallVec::new(), SmallVec::new()),
            held: None,
        };

        assert_eq!(info.name, "ROW_NUMBER");
        assert_eq!(info.partition_by.len(), 1);
        assert_eq!(info.column_name, "rn");
    }

    #[test]
    fn test_percent_rank_with_order() {
        let executor = create_test_executor();
        setup_test_data(&executor);

        let mut result = executor
            .execute("SELECT salary, PERCENT_RANK() OVER (ORDER BY salary) AS pct FROM employees ORDER BY salary")
            .unwrap();

        let mut pct_ranks = Vec::new();
        let mut row_count = 0;
        while result.next() {
            let row = result.row();
            if let Some(pct) = row.get(1) {
                match pct {
                    crate::core::Value::Float(f) => pct_ranks.push(*f),
                    crate::core::Value::Integer(i) => pct_ranks.push(*i as f64),
                    _ => {}
                }
            }
            row_count += 1;
        }

        eprintln!("DEBUG: pct_ranks = {:?}", pct_ranks);
        eprintln!("DEBUG: row_count = {}", row_count);
        eprintln!("DEBUG: columns = {:?}", result.columns());

        // First row should have pct_rank = 0.0
        assert!(
            (pct_ranks[0] - 0.0).abs() < 0.001,
            "First pct_rank should be 0.0, got {}",
            pct_ranks[0]
        );

        // Verify monotonically non-decreasing
        for i in 1..pct_ranks.len() {
            assert!(
                pct_ranks[i] >= pct_ranks[i - 1],
                "pct_ranks should be non-decreasing"
            );
        }
    }
}
