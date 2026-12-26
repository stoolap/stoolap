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

//! The columns and compiled programs a window call reads from a row

use super::*;

/// Programs over the rows a window statement reads, each run with the
/// statement's parameters and transaction, and its subqueries
/// answered by the statement's `blocks`
pub(super) struct RowPrograms<'a> {
    programs: SmallVec<[SharedProgram; 1]>,
    vm: ExprVM,
    ctx: &'a ExecutionContext,
    blocks: Option<&'a dyn SubqueryExecutor>,
}

/// The base column a column reference `expr` reads: the slot of the GROUP
/// BY item it reads when the rows are groups, else the column of its name
pub(super) fn base_column(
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
pub(super) fn row_program(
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
pub(super) type HeldProgram = OnceLock<SharedProgram>;

/// The programs of a held plan's window function, one per expression
#[derive(Debug, Default)]
pub(crate) struct WindowPrograms {
    pub(super) partition: Box<[HeldProgram]>,
    pub(super) order: Box<[HeldProgram]>,
    pub(super) argument: [HeldProgram; 1],
    pub(super) filter: [HeldProgram; 1],
    pub(super) call_order: Box<[HeldProgram]>,
    pub(super) default: HeldProgram,
    pub(super) count: HeldProgram,
    pub(super) count_once: HeldOnce,
    /// An aggregate's arguments after the first, when read for each row
    pub(super) args: Box<[HeldProgram]>,
    /// The arguments read once for the call: an aggregate's after its first,
    /// the frame's offsets
    pub(super) extra: Box<[HeldOnce]>,
    pub(super) frame_start: HeldOnce,
    pub(super) frame_end: HeldOnce,
}

/// The programs of a held plan's expression items: those `run_window`
/// computes over the input and over the windows, and each item's own
#[derive(Debug)]
pub(super) struct ItemPrograms {
    pub(super) base: Box<[HeldProgram]>,
    pub(super) ext: Box<[HeldProgram]>,
    pub(super) items: Box<[HeldProgram]>,
}

/// A prepared statement's window programs, made for the first plan of it
/// and held by every plan made for it after, each run's alike in shape
#[derive(Debug, Default)]
pub(crate) struct HeldWindow(pub(super) OnceLock<PlanPrograms>);

/// The programs of one plan's shape: each window's, then the items'
#[derive(Debug)]
pub(super) struct PlanPrograms {
    pub(super) windows: Box<[Arc<WindowPrograms>]>,
    pub(super) items: Arc<ItemPrograms>,
}

/// `n` held programs, none compiled yet
pub(super) fn held_programs(n: usize) -> Box<[HeldProgram]> {
    (0..n).map(|_| HeldProgram::new()).collect()
}

/// `expr`'s program in `held`, compiled over `columns` as [`RowPrograms`]
/// compiles it by the first run, bound to this run's parameters and blocks
pub(super) fn held_program(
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
    pub(super) fn compile<'e>(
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
    pub(super) fn eval(&mut self, row: &Row) -> Result<Value> {
        let exec = run_context(row, self.ctx, self.blocks);
        self.vm.execute(&self.programs[0], &exec)
    }

    /// Each program's value for `row`, in order, into `out`
    #[inline]
    pub(super) fn eval_into(&mut self, row: &Row, out: &mut Vec<Value>) -> Result<()> {
        let exec = run_context(row, self.ctx, self.blocks);
        out.clear();
        for program in &self.programs {
            out.push(self.vm.execute(program, &exec)?);
        }
        Ok(())
    }
}

impl Executor {
    /// Resolve column index from expression, trying both qualified and unqualified names
    pub(super) fn resolve_column_index(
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
}
