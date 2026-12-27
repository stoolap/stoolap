// Copyright 2026 Stoolap Contributors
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

//! The sets an autocommit statement's result reads past its call, each when
//! a row first needs it. The result keeps no run: it keeps what makes one,
//! which reads the set the statement's own view gives, or finds that a table
//! of the set went or changed since the call and ends the result.

use super::*;
use crate::executor::context::{AnsweredMembers, StatementSnapshot};
use crate::storage::mvcc::engine::MVCCEngine;

/// The sets a flowing WHERE tests that its statement's call did not read
pub(crate) struct LateSets {
    sets: SmallVec<[LateSet; 2]>,
    /// Let go once every set is read
    reader: Option<LateReader>,
    /// What ends the result, whatever the row that met it answers
    ended: OnceCell<Error>,
    /// A read since the filter was last told gave a set or ended the result
    news: Cell<bool>,
}

/// One set and what its read gave
struct LateSet {
    index: u16,
    sources: SetSources,
    members: OnceCell<Result<CompactArc<AnsweredMembers>>>,
}

/// What reads a set as its statement's run would have in the call
struct LateReader {
    executor: Executor,
    prepared: Arc<PreparedSelect>,
    ctx: ExecutionContext,
    /// The statement's parameters and the values its run computed once
    base: ParamVec,
    statement_rows: Option<usize>,
    statement_limit: Option<i64>,
}

/// The tables and views a set is read from, as the call found them
#[derive(Default)]
struct SetSources {
    tables: SmallVec<[SetTable; 2]>,
    views: Vec<Arc<ViewDefinition>>,
}

struct SetTable {
    name: SmartString,
    token: LayoutToken,
    schema: CompactArc<Schema>,
}

// A result moves between threads with what it reads late, and its own
// promise to be `Send` hides this from the compiler
const _: () = {
    const fn assert_send<T: Send>() {}
    assert_send::<LateSets>();
};

impl SetSources {
    /// Adds each of `names`, those a view's query reads included. `ctx`
    /// brings the CTEs the names may be, a view's own names none. None when
    /// one is nothing a later read could be checked against
    fn add(
        &mut self,
        executor: &Executor,
        ctx: Option<&ExecutionContext>,
        names: Vec<SmartString>,
    ) -> Option<()> {
        for name in names {
            if ctx.is_some_and(|ctx| ctx.has_cte_by_lower(&name))
                || self.tables.iter().any(|table| table.name == name)
                || self.views.iter().any(|view| view.name == *name)
            {
                continue;
            }
            if let Some(view) = executor.engine.get_view_lowercase(&name).ok()? {
                let plan = executor.parse_view_statement(&view.query).ok()?;
                let Statement::Select(query) = plan.statement.as_ref() else {
                    return None;
                };
                self.views.push(view);
                self.add(executor, None, executor.names_read(query)?)?;
                continue;
            }
            let store = executor.engine.get_version_store(&name).ok()?;
            let (schema, token) = store.schema_and_token();
            self.tables.push(SetTable {
                name,
                token,
                schema,
            });
        }
        Some(())
    }

    /// The first table or view that is not the one the call found, or whose
    /// columns changed
    fn changed(&self, engine: &MVCCEngine) -> Option<&str> {
        let table = self.tables.iter().find(|table| {
            !engine.get_version_store(&table.name).is_ok_and(|store| {
                // A rename of a column leaves the layout as it was
                store.check_token(table.token).is_ok()
                    && store.schema().columns == table.schema.columns
            })
        });
        let view = || {
            self.views.iter().find(|view| {
                !matches!(engine.get_view_lowercase(&view.name),
                    Ok(Some(now)) if now.query == view.query)
            })
        };
        match table {
            Some(table) => Some(&table.name),
            None => view().map(|view| view.name.as_str()),
        }
    }

    /// The epoch each name last changed at, which only grows
    fn epochs(&self, engine: &MVCCEngine) -> SmallVec<[u64; 4]> {
        let tables = self.tables.iter().map(|table| table.name.as_str());
        let views = self.views.iter().map(|view| view.name.as_str());
        tables
            .chain(views)
            .map(|name| engine.name_epoch(name))
            .collect()
    }
}

impl LateSets {
    /// The sets `program`, a flowing WHERE of `prepared` bound to `runner`,
    /// still asks `runner`, left to the result; None when the statement in
    /// `ctx` or one of the sets is to be read in the call
    pub(in crate::executor::prepared_select) fn of(
        runner: &PreparedRunner<'_>,
        prepared: &Arc<PreparedSelect>,
        program: &SharedProgram,
        ctx: &ExecutionContext,
    ) -> Option<Self> {
        let late_ctx = ctx.for_late_sets()?;
        let mut sets: SmallVec<[LateSet; 2]> = SmallVec::new();
        let mut unread = false;
        for op in program.ops() {
            let (Op::ExecInSubquery(index) | Op::ExecQuantified(index, ..)) = *op else {
                continue;
            };
            if sets.iter().any(|set| set.index == index) {
                continue;
            }
            let members = OnceCell::new();
            let block = &runner.blocks[usize::from(index)];
            let sources = match block.members.get() {
                Some(BlockAnswer::Members(set)) => {
                    let _ = members.set(Ok(CompactArc::clone(set)));
                    SetSources::default()
                }
                Some(_) => return None,
                // A read before the scan failed: the first row that needs
                // the set raises its error, in the call
                None if block.read_error.borrow().is_some() => return None,
                None => {
                    unread = true;
                    runner.set_sources(usize::from(index), prepared)?
                }
            };
            sets.push(LateSet {
                index,
                sources,
                members,
            });
        }
        let reader = unread.then(|| LateReader {
            executor: runner.executor.for_late_sets(),
            prepared: Arc::clone(prepared),
            ctx: late_ctx,
            base: runner.base.clone(),
            statement_rows: runner.statement_rows.get(),
            statement_limit: runner.statement_limit,
        });
        Some(Self {
            sets,
            reader,
            ended: OnceCell::new(),
            news: Cell::new(false),
        })
    }

    /// The members block `index` holds, read now by the first row that asks
    fn members(&self, index: u16) -> Result<&KeptMembers> {
        let set = self.sets.iter().find(|set| set.index == index);
        let (Some(set), None) = (set, self.ended.get()) else {
            return Err(self.ended.get().cloned().unwrap_or_else(unread_block));
        };
        if set.members.get().is_none() {
            let reader = self.reader.as_ref().ok_or_else(unread_block)?;
            self.news.set(true);
            match reader.read(set) {
                Ok(read) => drop(set.members.set(read)),
                Err(error) => {
                    let _ = self.ended.set(error.clone());
                    return Err(error);
                }
            }
        }
        match set.members.get() {
            Some(Ok(members)) => Ok(&members.members),
            Some(Err(error)) => Err(error.clone()),
            None => Err(unread_block()),
        }
    }

    /// Whether the last row read a set, for [`Self::settle`] to follow
    #[inline]
    pub(crate) fn has_news(&self) -> bool {
        self.news.get()
    }

    /// After a row read a set: the sets read by now are bound into `filter`,
    /// and what read them is let go with the last. Whether `filter` still
    /// asks one; an error ends the result
    pub(crate) fn settle(&mut self, filter: &mut RowFilter) -> Result<bool> {
        self.news.set(false);
        if let Some(error) = self.ended.get() {
            return Err(error.clone());
        }
        filter.learn(|op| match *op {
            Op::ExecInSubquery(index) | Op::ExecQuantified(index, ..) => {
                let set = self.sets.iter().find(|set| set.index == index)?;
                PreparedRunner::set_op(set.members.get()?.as_ref().ok()?)
            }
            _ => None,
        });
        if self.sets.iter().all(|set| set.members.get().is_some()) {
            self.reader = None;
        }
        Ok(filter.asks_blocks())
    }
}

fn unread_block() -> Error {
    Error::internal("a row past the call asks a block its result cannot read")
}

impl LateReader {
    /// `set` as the statement's view gives it, or the error reading it gave,
    /// which is every row's that needs it. An error that ends the result is
    /// returned as this call's own: the database closed, a truncate or drop
    /// overtook the view, a table of the set changed, or the deadline passed.
    /// Each is asked before the read and after it, whatever the read gave. The
    /// set is read again when one of its names changed in between: it may
    /// stand for the same by the end and not have done so under the read
    fn read(&self, set: &LateSet) -> Result<Result<CompactArc<AnsweredMembers>>> {
        // Admitted first, so no restore starts under the read
        let view = self.ctx.statement_view();
        let level = self.executor.isolation_level();
        let snapshot = match self.executor.new_statement_snapshot(level, view) {
            Err(_) if !self.executor.engine.is_open() => return Err(Error::EngineNotOpen),
            snapshot => snapshot?,
        };
        let engine = &*self.executor.engine;
        let read = loop {
            let epochs = set.sources.epochs(engine);
            self.check(&set.sources)?;
            let read = self.run(usize::from(set.index), snapshot.clone());
            self.check(&set.sources)?;
            if set.sources.epochs(engine) == epochs {
                break read;
            }
        };
        match read {
            Err(error) if matches!(error, Error::QueryCancelled) || error.is_retryable() => {
                Err(error)
            }
            read => Ok(read),
        }
    }

    /// Whether the set can still be read as the call would have read it
    fn check(&self, sources: &SetSources) -> Result<()> {
        let engine = &*self.executor.engine;
        // A drop overtakes the view before its table is gone, and a close
        // shuts the engine first: what is asked after names the cause
        let changed = sources.changed(engine);
        if !engine.is_open() {
            return Err(Error::EngineNotOpen);
        }
        self.ctx.view_held()?;
        match changed {
            Some(name) => Err(Error::SchemaChanged {
                table: name.to_string(),
            }),
            None => Ok(()),
        }
    }

    /// The members of block `index`, read by a run of its own over the
    /// tables that block and the ones in it read
    fn run(
        &self,
        index: usize,
        snapshot: StatementSnapshot,
    ) -> Result<CompactArc<AnsweredMembers>> {
        let ctx = self.ctx.with_statement_snapshot(snapshot);
        let inner_ctx = ctx.with_incremented_query_depth();
        let blocks = &self.prepared.blocks;
        let reads = |block: usize| blocks.is_within(block, index);
        let opened =
            PreparedRunner::open_tables_of(&self.executor, blocks, &inner_ctx, None, reads)?;
        // A table's columns are the ones the plan was made for, by the check
        // before; a change since is the one after's to name
        let tables = opened.ok_or_else(unread_block)?;
        let mut runner = PreparedRunner::new(
            &self.executor,
            blocks,
            &self.prepared.holes,
            &ctx,
            std::borrow::Cow::Owned(inner_ctx),
            tables,
            self.statement_rows,
            self.statement_limit,
        );
        runner.base.clone_from(&self.base);
        let empty = Row::new();
        let caller = ExecuteContext::new(&empty);
        runner.read_member_set(index, &caller, &self.prepared.holes)?;
        match runner.blocks[index].members.take() {
            Some(BlockAnswer::Members(set)) => Ok(set),
            _ => Err(unread_block()),
        }
    }
}

impl SubqueryExecutor for LateSets {
    fn execute_scalar(&self, _: u16, _: &ExecuteContext) -> Result<Value> {
        Err(unread_block())
    }

    fn execute_exists(&self, _: u16, _: &ExecuteContext) -> Result<bool> {
        Err(unread_block())
    }

    fn execute_in(&self, index: u16, value: &Value, _: &ExecuteContext) -> Result<Option<bool>> {
        self.members(index)?.answer(value)
    }

    fn execute_quantified(
        &self,
        index: u16,
        value: &Value,
        _op: CompareOp,
        _all: bool,
        _: &ExecuteContext,
    ) -> Result<Option<bool>> {
        self.members(index)?.answer(value)
    }

    fn kept_members(&self, index: u16) -> Option<&KeptMembers> {
        let set = self.sets.iter().find(|set| set.index == index)?;
        Some(&set.members.get()?.as_ref().ok()?.members)
    }

    fn reads_parent(&self, _: u16) -> bool {
        false
    }
}

impl PreparedBlocks {
    /// Whether subquery `block` is `outer` or one in it
    fn is_within(&self, block: usize, outer: usize) -> bool {
        let mut at = Some(block);
        while let Some(block) = at {
            if block == outer {
                return true;
            }
            at = self.subqueries[block].parent.map(usize::from);
        }
        false
    }
}

impl PreparedRunner<'_> {
    /// What set `index` is read from, as this run found it: the tables the
    /// run opened, and by name what a block run as a statement or over a
    /// source opens itself. None when something of it cannot be checked
    /// later, or already is not what the statement `prepared` was made for
    fn set_sources(&self, index: usize, prepared: &PreparedSelect) -> Option<SetSources> {
        let mut sources = SetSources::default();
        let mut by_name = false;
        for (at, sq) in self.prepared.subqueries.iter().enumerate() {
            if !self.prepared.is_within(at, index) {
                continue;
            }
            by_name |= sq.runs_alone()
                || matches!(sq.answer, Answer::Statement(..))
                || matches!(&sq.source, Some(source) if source.lazy());
            if let Some(BlockInput::Table(table)) = &self.tables[at] {
                sources.tables.push(SetTable {
                    name: SmartString::from(table.schema().table_name_lower.as_str()),
                    token: table.layout_token(),
                    schema: CompactArc::clone(&sq.schema),
                });
            }
        }
        if by_name {
            let (Answer::Members(kept, _) | Answer::Statement(kept, _)) =
                &self.prepared.subqueries[index].answer
            else {
                return None;
            };
            let Expression::ScalarSubquery(written) = &*kept.identity else {
                return None;
            };
            let names = self.executor.names_read(&written.subquery)?;
            sources.add(self.executor, Some(self.statement), names)?;
            // The names stand for what the plan was made from only while
            // none of them changed since
            let engine = &*self.executor.engine;
            if !prepared.validity.holds(engine, engine.schema_epoch()) {
                return None;
            }
        }
        // A table closed for a column change is read as the run opened it
        sources
            .changed(&self.executor.engine)
            .is_none()
            .then_some(sources)
    }
}
