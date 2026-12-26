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

//! The arguments of a window call, constant or read at each row

use super::*;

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
pub(super) struct ConstArg<'w> {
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

    pub(super) fn evaluate(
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
pub(super) struct RowArg<'w> {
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
pub(super) struct ArgPrograms<'p> {
    pub(super) count: Option<&'p Program>,
    pub(super) default: Option<&'p Program>,
}

/// The position of the argument of a window function that is no aggregate
/// counting rows, and its name: NTILE's, LAG and LEAD's offset, NTH_VALUE's n
pub(super) fn count_argument(function: &str) -> Option<(usize, &'static str)> {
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
pub(super) struct CallArgs<'w> {
    pub(super) frame_start: Option<ConstArg<'w>>,
    pub(super) frame_end: Option<ConstArg<'w>>,
    /// NTILE's n, read at the first row of each partition; LAG and LEAD's
    /// offset and NTH_VALUE's n, read at each row
    pub(super) count: Option<RowArg<'w>>,
    /// The count instead when it is one value for the statement, read once
    count_once: Option<ConstArg<'w>>,
    /// LAG and LEAD's default, read at each row
    default: Option<RowArg<'w>>,
    /// A value function's first argument for each row, when it is not a column
    pub(super) input: Vec<Value>,
}

/// How a value function reads its first argument at a row: from its column,
/// else from the values read for each row; None when it has neither
#[derive(Clone, Copy)]
pub(super) struct ValueInput<'a> {
    pub(super) column: Option<usize>,
    pub(super) values: &'a [Value],
}

impl ValueInput<'_> {
    #[inline]
    pub(super) fn at(self, rows: &[(i64, Row)], row_idx: usize) -> Option<Value> {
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
    pub(super) fn of(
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
    pub(super) fn programs(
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
    pub(super) fn reads_blocks(&self) -> bool {
        let once = self.count_once.as_ref().map(|arg| arg.expr);
        [&self.count, &self.default]
            .into_iter()
            .flatten()
            .map(|arg| arg.expr)
            .chain(once)
            .any(has_subqueries)
    }

    /// LAG and LEAD's default for the current `row`, NULL without one
    pub(super) fn default_value(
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
    pub(super) fn count_value(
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
pub(super) fn window_count(value: &Value, what: &str, min: i64) -> Result<usize> {
    match integer_from(value)? {
        Some(n) if n >= min => Ok(usize::try_from(n).unwrap_or(usize::MAX)),
        _ => Err(Error::invalid_argument(format!(
            "{what} must be an integer of at least {min}, got {value}"
        ))),
    }
}
