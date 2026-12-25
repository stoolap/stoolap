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

use super::*;

/// The subquery blocks of one statement and the slots they read, which a
/// `PreparedRunner` runs for the statement's rows
#[derive(Debug)]
pub(super) struct PreparedBlocks {
    /// Positional parameters the statement takes; slots are numbered after them
    pub(super) param_count: usize,
    /// The statement's parameters and every slot
    pub(super) slot_count: usize,
    /// Values computed once per run before the statement reads a row
    pub(super) run_slots: Vec<(usize, SharedProgram)>,
    /// The run slots whose error is raised where a row reads the slot
    pub(super) where_slots: Vec<usize>,
    /// The run slots a named window's parts hold, whose error the window
    /// raises once it runs over a row
    pub(super) window_slots: Vec<usize>,
    /// Indexed by subquery id, nested ones included
    pub(super) subqueries: Vec<PreparedSubquery>,
}

/// A subquery over one table, prepared as its own scope: every value it
/// reads from an enclosing scope becomes a parameter slot, filled per call
/// by a hole program over the row it runs for
#[derive(Debug)]
pub(super) struct PreparedSubquery {
    /// The inner table's name as the catalog knows it; None without FROM
    pub(super) table: Option<SmartString>,
    /// A FROM that is no table: its rows, read once per run
    pub(super) source: Option<BlockSource>,
    pub(super) column_indices: Vec<usize>,
    /// Whether the table's rows carry their row ids past their columns
    pub(super) widen: bool,
    /// The table's schema the programs read positions of
    pub(super) schema: CompactArc<Schema>,
    /// The WHERE's conjuncts the scan can take
    pub(super) pushdown: Vec<PreparedComparison>,
    /// Every conjunct is one the scan takes: a call that pushes them all
    /// has the scan's answer, as the general path does, and skips the filter
    pub(super) pushed_whole: bool,
    /// The pushed equality on the table's primary key, by its position in
    /// `pushdown`: a call reads the row its key names instead of scanning
    pub(super) point: Option<usize>,
    /// An EXISTS block's correlation equalities, which pick its candidate rows
    pub(super) candidates: Option<SharedProgram>,
    /// The WHERE; for an EXISTS block, what of it the candidates leave
    pub(super) filter: Option<SharedProgram>,
    /// An EXISTS block's `filter` by conjunct, with the slots each reads:
    /// asked in its place when a slot's value raised an error
    pub(super) rest: Vec<(SharedProgram, SmallVec<[usize; 2]>)>,
    /// The slots its own programs read; a scalar block raises a failed one
    pub(super) reads: SmallVec<[usize; 2]>,
    pub(super) answer: Answer,
    /// A block that aggregates: its answer reads the slot rows of its groups
    pub(super) grouping: Option<Box<Grouping>>,
    /// A LIMIT or OFFSET, which choose the rows the block answers from
    pub(super) order: Option<Box<BlockOrder>>,
    /// The subquery whose row this one runs for; None for the statement's row
    pub(super) parent: Option<u16>,
    /// What fills each slot from the parent's row, including values a
    /// deeper subquery reads from it; empty for the statement's own blocks,
    /// whose holes its `HoleSet` keeps
    pub(super) holes: Vec<(usize, Hole)>,
    /// A join statement's own block's holes as written, compiled again for
    /// each layout of the row its sites run over
    pub(super) hole_exprs: Vec<(usize, Expression)>,
    /// A grouped statement's own block's holes as the block wrote them,
    /// which choose between group items holding one column
    pub(super) hole_written: Vec<(usize, Expression)>,
    pub(super) runs: BlockRuns,
    /// Whether a run draws a new value, itself or in a block it runs again
    pub(super) draws: bool,
}

/// What reads a block's cut rows, which decides how many it needs
#[derive(Clone, Copy)]
pub(super) enum CutReader {
    /// Needs the first row alone
    Exists,
    /// A second row fails it, so a cut with neither LIMIT nor order stops
    /// there, as the block without an OFFSET does
    Scalar,
    /// Needs every row
    Members,
}

/// A block's LIMIT and OFFSET over the rows its WHERE passes, in the order
/// of its ORDER BY; an EXISTS keeps no keys, its answer the count alone
#[derive(Debug)]
pub(super) struct BlockOrder {
    /// Bound WHERE terms for a table function's per-call range hint
    pub(super) function_filter: Option<Box<Expression>>,
    /// Each key over the block's row, its direction and its NULLS clause;
    /// no program for a key that is the SELECT item, whose value it keeps
    pub(super) keys: Vec<(Option<SharedProgram>, bool, Option<bool>)>,
    /// The first key that is the SELECT item, which the answer reads
    pub(super) item: Option<usize>,
    /// For each of a row's values, the key that is it, which the member
    /// reads; empty for a single item
    pub(super) values: Vec<Option<usize>>,
    /// A row's key that names a value again, and the key that computed it
    pub(super) repeats: Vec<(usize, usize)>,
    /// The DISTINCT ON keys over the block's row: the first row in order of
    /// each of their values is kept, before the OFFSET
    pub(super) distinct: Vec<SharedProgram>,
    pub(super) limit: Option<SharedProgram>,
    pub(super) offset: Option<SharedProgram>,
    /// The table column that is the one key, as it stands: a call whose
    /// pushed conditions are its whole WHERE reads its first rows in that
    /// column's order from the table's top-k read, as the statement does
    pub(super) column: Option<usize>,
}

impl BlockOrder {
    /// The order of two rows' key values
    pub(super) fn compare(&self, a: &[Value], b: &[Value]) -> std::cmp::Ordering {
        self.keys
            .iter()
            .zip(a.iter().zip(b))
            .map(|((_, ascending, nulls), (a, b))| {
                crate::core::value::compare_order_key(Some(a), Some(b), *ascending, *nulls)
            })
            .find(|ordering| ordering.is_ne())
            .unwrap_or(std::cmp::Ordering::Equal)
    }
}

/// A row a block's LIMIT may keep: by its keys, then by its row id
pub(super) struct HeldRow<'o> {
    pub(super) keys: SmallVec<[Value; 2]>,
    pub(super) tie: i64,
    pub(super) row: Row,
    pub(super) order: &'o BlockOrder,
}

impl Ord for HeldRow<'_> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.order
            .compare(&self.keys, &other.keys)
            .then(self.tie.cmp(&other.tie))
    }
}

impl PartialOrd for HeldRow<'_> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for HeldRow<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for HeldRow<'_> {}

impl PreparedBlocks {
    /// One line for each block, labelled `label` and its number counted on
    /// from `first`; a block run as a statement lists that statement's blocks
    /// under it, labelled by its own number
    pub(super) fn explain(
        &self,
        prefix: &str,
        (label, first): (&str, usize),
        lines: &mut Vec<String>,
    ) {
        for (at, sq) in self.subqueries.iter().enumerate() {
            let number = format!("{label}{}", first + at + 1);
            lines.push(format!("{prefix}{number}: {}", sq.explain(label, first)));
            let (inner, label) = (format!("{prefix}  "), format!("{number}."));
            let mut next = 0;
            for run in sq.statement_runs() {
                next = held_blocks(&run.compiled, (&inner, &label), next, lines);
            }
        }
    }
}

/// The lines of the blocks the plan `plan` holds, under a heading; none for
/// a plan holding no block
pub(crate) fn explain_held_blocks(plan: &NestedPlan, indent: usize) -> Vec<String> {
    let mut lines = Vec::new();
    held_blocks(plan, (&"  ".repeat(indent + 1), ""), 0, &mut lines);
    if !lines.is_empty() {
        lines.insert(0, format!("{}Subqueries:", "  ".repeat(indent)));
    }
    lines
}

/// The lines of the blocks `plan` and every plan a run made in it hold (a
/// derived FROM's, a set operation branch's, a CTE's, a join side's, the
/// LIMIT's and OFFSET's), numbered on from `first`; the number after the last
fn held_blocks(
    plan: &NestedPlan,
    (prefix, label): (&str, &str),
    first: usize,
    lines: &mut Vec<String>,
) -> usize {
    let mut next = first;
    let mut list = |blocks: &PreparedBlocks, lines: &mut Vec<String>| {
        blocks.explain(prefix, (label, next), lines);
        next += blocks.subqueries.len();
    };
    let held = Some(plan.slot().read());
    let mut sides: SmallVec<[&NestedPlan; 2]> = SmallVec::new();
    match held.as_deref() {
        Some(CompiledExecution::PreparedSelect(p)) => list(&p.blocks, lines),
        Some(CompiledExecution::PreparedGrouped(p)) => list(&p.blocks, lines),
        Some(CompiledExecution::PreparedDml(p)) => list(&p.blocks, lines),
        Some(CompiledExecution::PreparedJoin(p)) => {
            let (join, grouped) = p.held_blocks();
            if let Some(join) = join {
                list(&join.blocks, lines);
            }
            if let Some(grouped) = grouped.as_deref().and_then(Option::as_ref) {
                list(&grouped.blocks, lines);
            }
            sides.extend([p.side_plan(0), p.side_plan(1)]);
            sides.extend([p.bare_side_plan(0), p.bare_side_plan(1)]);
        }
        _ => {}
    }
    for nested in sides.into_iter().chain(plan.made()) {
        next = held_blocks(nested, (prefix, label), next, lines);
    }
    next
}

impl PreparedSubquery {
    /// Reads no enclosing scope: its value is computed once per run
    pub(super) fn uncorrelated(&self) -> bool {
        self.runs == BlockRuns::Once
    }

    /// The statements the block runs whose plans hold blocks of their own:
    /// its own, an uncorrelated grouped one's, a derived table's
    fn statement_runs(&self) -> impl Iterator<Item = &StatementRun> {
        let own = match &self.answer {
            Answer::Statement(_, block) => Some(&block.run),
            _ => None,
        };
        let grouped = self.grouping.as_ref().and_then(|g| g.statement.as_deref());
        let derived = match &self.source {
            Some(BlockSource::Derived(run)) => Some(&**run),
            _ => None,
        };
        [own, grouped, derived].into_iter().flatten()
    }

    /// What the block tests, what it reads and how its nodes answer a call;
    /// its statement's blocks are labelled `label` and numbered from `first` + 1
    fn explain(&self, label: &str, first: usize) -> String {
        let member = |test: &MemberTest| match test {
            MemberTest::In => "IN",
            MemberTest::Quantified(_, true) => "ALL",
            MemberTest::Quantified(_, false) => "ANY",
            MemberTest::One(_) => "row comparison",
        };
        let (test, kept) = match &self.answer {
            Answer::Value(_, kept) => ("scalar", kept),
            Answer::Exists(kept) => ("EXISTS", kept),
            Answer::Members(kept, members) => (member(&members.test), kept),
            Answer::Statement(kept, block) => match &block.form {
                StatementForm::Value => ("scalar", kept),
                StatementForm::Exists => ("EXISTS", kept),
                StatementForm::Members(_, test) => (member(test), kept),
            },
        };
        let over = match (&self.answer, &self.source, &self.table) {
            (Answer::Statement(..), ..) => "a statement".to_string(),
            (_, Some(BlockSource::View(name, ..) | BlockSource::Cte(name)), _) => name.to_string(),
            (_, Some(BlockSource::Derived(..)), _) => "a derived table".to_string(),
            (_, Some(BlockSource::Values(..)), _) => "VALUES".to_string(),
            (_, Some(BlockSource::AsOf(name, _)), _) => format!("{name} AS OF"),
            (_, Some(BlockSource::Function(..)), _) => "a table function".to_string(),
            (_, None, Some(table)) => table.to_string(),
            (_, None, None) => "no table".to_string(),
        };
        let runs = match (self.runs, self.parent) {
            (BlockRuns::Once, _) => return format!("{test} over {over}, once per run"),
            (BlockRuns::PerParentRow, Some(parent)) => {
                let parent = first + usize::from(parent) + 1;
                return format!("{test} over {over}, once per row of {label}{parent}");
            }
            _ => "per call",
        };
        if matches!(self.answer, Answer::Statement(..)) {
            return format!("{test} over {over}, {runs}");
        }
        let column = |at: usize| self.schema.columns.get(at).map_or("", |c| c.name.as_str());
        let call = match (self.grouping.as_deref().map(|g| g.read), &self.pushdown[..]) {
            (Some(CallRead::CountByIndex), [equality]) => {
                format!(
                    "the count the index on {} holds, else a scan",
                    equality.column
                )
            }
            _ if self.point.is_some() => "the row its key names".to_string(),
            (_, []) => "a scan".to_string(),
            _ => match self.order.as_deref().and_then(|order| order.column) {
                Some(at) if self.pushed_whole => format!(
                    "its pushed conditions, the first rows by {} where the table reads them in that order",
                    column(at)
                ),
                _ => "its pushed conditions".to_string(),
            },
        };
        let keyed = kept
            .keyed
            .as_ref()
            .or(self.grouping.as_deref().and_then(|g| g.keyed.as_ref()));
        let read = match keyed {
            None => call,
            Some(plan) => format!(
                "a keyed set, or where the index on {} makes probing cheaper: {call}",
                plan.keys.first().map_or("", |key| column(key.0))
            ),
        };
        format!("{test} over {over}, {runs}: {read}")
    }

    /// The test an uncorrelated block's members answer, read once per run
    /// as a set: of a block over one source, or of one run as a statement
    pub(super) fn member_set_test(&self) -> Option<MemberTest> {
        if !self.uncorrelated() {
            return None;
        }
        match &self.answer {
            Answer::Members(_, members) => Some(members.test),
            Answer::Statement(_, block) => match block.form {
                StatementForm::Members(_, test) => Some(test),
                _ => None,
            },
            _ => None,
        }
    }

    /// How many values a member of the block holds: one, or a row's
    pub(super) fn member_width(&self) -> usize {
        match &self.answer {
            Answer::Members(_, members) => members.width(),
            Answer::Statement(_, block) => block.width,
            _ => 1,
        }
    }
}

/// What a block reads in place of a table, materialized once per run
/// before the statement's rows, as the statement's own source is
#[derive(Debug)]
pub(super) enum BlockSource {
    /// A view, with the query its columns were named for
    View(SmartString, String),
    /// A derived table that reads no enclosing scope
    Derived(Box<StatementRun>),
    Cte(SmartString),
    /// A VALUES list, with its rows compiled or the error compiling them
    /// raises when the block reads them
    Values(
        Box<ValuesTableSource>,
        std::result::Result<SourcePrograms, Error>,
    ),
    /// A table read AS OF
    AsOf(SmartString, Box<AsOfClause>),
    /// A table function, with the WHERE's conjuncts that narrow its range
    Function(Box<FunctionTableSource>, Option<Box<Expression>>),
}

impl BlockSource {
    /// Whether its rows are read when a call first needs them, not when the
    /// run opens: a CTE's are there already
    pub(super) fn lazy(&self) -> bool {
        !matches!(self, Self::Cte(_))
    }
}

/// A source a block's FROM names and its columns
pub(super) type NamedSource = (BlockSource, Vec<String>);

/// How a join side read as rows is read when its blocks ask all of its
/// conditions
#[derive(Debug)]
pub(super) enum SideSource {
    /// Whole from its source, with the columns it was prepared over
    Rows(BlockSource, CompactArc<Schema>),
    /// As the general path streams a view's or a derived table's rows, so a
    /// join that stops early reads no more of them
    Stream,
}

/// How a join reads one of its sides, with the conditions on it alone as
/// that read asks them
#[derive(Debug)]
pub(super) enum SideReading {
    /// Scanned as a table, TRUE for one without conditions
    Table(PreparedWhere),
    /// Read whole as rows, with those of its conditions the read asks
    Rows(Option<PreparedWhere>),
}

/// How a FROM entry other than a join is read, by a block or as a join's side
pub(super) enum FromEntry {
    /// A table, by its name, the name its scope bears and its schema
    Table(SmartString, SmartString, CompactArc<Schema>),
    /// A source read once per run, under its name when it has one, with its
    /// columns
    Source(Option<SmartString>, BlockSource, Vec<String>),
    /// One whose values read an enclosing scope, which runs as a statement
    Statement,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Narrowing {
    /// The block's id
    pub(super) id: u16,
    /// The statement column its key is
    pub(super) column: usize,
    /// It is the whole WHERE
    pub(super) whole: bool,
    /// NOT EXISTS or NOT IN: the rows its keys do not name
    pub(super) negated: bool,
    /// An uncorrelated `column IN (b)`, whose members are the keys
    pub(super) members: bool,
}

/// One key's members as read, and the first error one of its candidates raised
pub(super) type MemberGroup = (Vec<Value>, Option<Error>);

/// An error a candidate raised, kept until no candidate settles the answer;
/// a cancel ends the statement and is raised at once, so no answer kept
/// across statements holds it
pub(super) fn deferred(e: Error) -> Result<Error> {
    match e {
        Error::QueryCancelled => Err(e),
        other => Ok(other),
    }
}

/// Slots whose value raised an error, each with its error
pub(super) type FailedSlots = SmallVec<[(usize, Error); 1]>;

/// One slot's value over the row a subquery runs for
#[derive(Debug)]
pub(super) enum Hole {
    /// A column of that row, copied without a program
    Column(usize),
    /// A column of the second row of a pair, copied without a program
    Column2(usize),
    Program(SharedProgram),
}

impl Hole {
    pub(super) fn value(&self, vm: &mut ExprVM, row: &Row, ctx: &ExecuteContext) -> Result<Value> {
        match self {
            Hole::Column(index) => Ok(row.get(*index).cloned().unwrap_or_else(Value::null_unknown)),
            Hole::Column2(index) => Ok(ctx
                .row2
                .and_then(|row| row.get(*index))
                .cloned()
                .unwrap_or_else(Value::null_unknown)),
            Hole::Program(program) => vm.execute(program, ctx),
        }
    }
}

/// What fills the slots of the statement's own blocks from the row its
/// programs run over, by block id; a nested block's holes are its own
#[derive(Debug, Default)]
pub(crate) struct HoleSet {
    pub(super) holes: Vec<Vec<(usize, Hole)>>,
}

/// What a subquery block answers
#[derive(Debug)]
pub(super) enum Answer {
    /// Its one row's SELECT expression, NULL for no row
    Value(SharedProgram, Kept),
    /// Whether a candidate row passes its WHERE
    Exists(Kept),
    /// A value tested against the SELECT expression of its candidates
    Members(Kept, Members),
    /// The block run as a statement of its own for each call
    Statement(Kept, Box<StatementBlock>),
}

/// A block whose derived table reads an enclosing scope: the block with
/// each name bound beyond it reading a slot, and what it answers
#[derive(Debug)]
pub(super) struct StatementBlock {
    pub(super) run: StatementRun,
    pub(super) form: StatementForm,
    /// Runs as a statement solely to reuse the value of a volatile item
    pub(super) volatile_key: bool,
    /// The error binding its clauses raised when prepared, which a run
    /// that skips them for a zero LIMIT raises in its place
    pub(super) unbound: Option<Error>,
    /// Whether it computes a window function
    pub(super) windowed: bool,
    /// The values each of its rows gives, its stars counted; 0 for an EXISTS
    pub(super) width: usize,
}

#[derive(Debug, Clone, Copy)]
pub(super) enum StatementForm {
    Value,
    Exists,
    /// The tested value's column type and the test
    Members(Option<DataType>, MemberTest),
}

/// How a block that aggregates feeds each candidate row to its group. A
/// slot row holds the GROUP BY items, then one value per distinct call
pub(super) struct Grouping {
    pub(super) aggregations: Vec<SqlAggregateFunction>,
    pub(super) calls: Vec<CallTemplate>,
    pub(super) inputs: Vec<CallInputs>,
    /// Each call's own column; None for COUNT(*) and an argument program
    pub(super) columns: Vec<Option<usize>>,
    /// The GROUP BY items over the candidate row
    pub(super) items: Vec<Hole>,
    /// Over a slot row
    pub(super) having: Option<SharedProgram>,
    /// Each call whose extra arguments are not all literals, by index, with
    /// each one's program over the block's slots, read once per call
    pub(super) extra: Vec<(usize, Vec<SharedProgram>)>,
    /// The groups of every key read in one pass, for a block that reads
    /// its parent only through key equalities
    pub(super) keyed: Option<KeyedPlan>,
    /// An uncorrelated block without subqueries, as written: run once as a
    /// statement, so every aggregate path the general path admits answers it
    pub(super) statement: Option<Box<StatementRun>>,
    pub(super) read: CallRead,
}

/// A block run as a statement of its own, with the plan its runs keep, as
/// a cached statement keeps its own
pub(super) struct StatementRun {
    pub(super) statement: SelectStatement,
    pub(super) classification:
        std::sync::OnceLock<Arc<super::query_classification::QueryClassification>>,
    pub(super) compiled: NestedPlan,
}

impl std::fmt::Debug for StatementRun {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StatementRun")
            .field("statement", &self.statement.to_string())
            .finish_non_exhaustive()
    }
}

impl std::fmt::Debug for Grouping {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Grouping")
            .field("aggregations", &self.aggregations)
            .field("columns", &self.columns)
            .field("items", &self.items)
            .field("having", &self.having)
            .field("keyed", &self.keyed)
            .field("statement", &self.statement.is_some())
            .finish()
    }
}

impl Grouping {
    /// No groups yet, for keys of `prefix` key columns before the items;
    /// without either, the one group there with no rows. The extra arguments
    /// that are not literals are read for the call `call` runs over, an
    /// error read as NULL and kept for the first group, as a statement's are
    pub(super) fn groups(
        &self,
        prefix: usize,
        mut call: Option<(&mut ExprVM, &ExecuteContext, &FunctionRegistry)>,
    ) -> Result<GroupedAggregates> {
        let mut calls = Vec::with_capacity(self.calls.len());
        for (i, template) in self.calls.iter().enumerate() {
            let extra = self.extra.iter().find(|(at, _)| *at == i);
            let (Some((vm, exec, registry)), Some((_, programs))) = (call.as_mut(), extra) else {
                calls.push(template.duplicate());
                continue;
            };
            let mut failed = None;
            let values: SmallVec<[Value; 1]> = programs
                .iter()
                .map(|program| {
                    vm.execute(program, exec).unwrap_or_else(|error| {
                        failed.get_or_insert(error);
                        Value::null_unknown()
                    })
                })
                .collect();
            calls.push(self.aggregations[i].template_reading(registry, &values, failed)?);
        }
        Ok(match prefix + self.items.len() {
            0 => GroupedAggregates::global(calls),
            width => GroupedAggregates::new(calls, width),
        })
    }

    /// Feeds `row` to the runs of every call in `group`
    pub(super) fn feed(
        &self,
        groups: &mut GroupedAggregates,
        group: usize,
        row: &Row,
        exec: &ExecuteContext,
        vm: &mut Option<ExprVM>,
    ) -> Result<()> {
        for (i, run) in groups.aggregates(group).iter_mut().enumerate() {
            let column = match self.columns[i] {
                Some(column) => row.get(column),
                None => Some(&COUNT_STAR),
            };
            self.inputs[i].feed(run, column, vm, exec, &self.aggregations[i])?;
        }
        Ok(())
    }
}

/// How one run reads a candidate's group key: key columns, then the
/// items; borrowed from the row when every part is a column
pub(super) struct KeyReader {
    columns: Option<Vec<usize>>,
    prefix: Vec<usize>,
    values: Vec<Value>,
}

impl KeyReader {
    pub(super) fn new(grouping: &Grouping, prefix: Vec<usize>) -> Self {
        let columns = grouping
            .items
            .iter()
            .map(|item| match item {
                Hole::Column(column) => Some(*column),
                Hole::Column2(_) | Hole::Program(_) => None,
            })
            .collect::<Option<Vec<_>>>()
            .map(|items| prefix.iter().copied().chain(items).collect());
        Self {
            columns,
            prefix,
            values: Vec::new(),
        }
    }

    /// The group of `row`, made at its first row
    pub(super) fn group(
        &mut self,
        grouping: &Grouping,
        groups: &mut GroupedAggregates,
        row: &Row,
        vm: &mut ExprVM,
        exec: &ExecuteContext,
    ) -> Result<Option<usize>> {
        if let Some(columns) = &self.columns {
            return Ok(groups.group(&ColumnsKey {
                values: row.as_slice(),
                columns,
            }));
        }
        self.values.clear();
        for column in &self.prefix {
            self.values.push(
                row.get(*column)
                    .cloned()
                    .unwrap_or_else(Value::null_unknown),
            );
        }
        for item in &grouping.items {
            self.values.push(item.value(vm, row, exec)?);
        }
        Ok(groups.group(self.values.as_slice()))
    }
}

/// A keyed grouped block's slot rows by key, read in one pass. A key no
/// candidate has, or a NULL one, reads `missing`: without GROUP BY, the
/// one row of no input
pub(super) struct GroupedKeys {
    pub(super) groups: KeyMap<SmallVec<[Value; 1]>, Result<Vec<Row>>>,
    pub(super) missing: Vec<Row>,
}

/// The test a value block answers
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MemberTest {
    In,
    /// The operator, and whether it is ALL
    Quantified(CompareOp, bool),
    /// A row compared with the block's one row, `(a, b) = (SELECT x, y ..)`
    One(RowComparison),
}

impl MemberTest {
    /// The answer one member settles: TRUE for IN and ANY, FALSE for ALL
    pub(super) fn decides(self) -> bool {
        !matches!(self, MemberTest::Quantified(_, true))
    }
}

/// A value block's members: its SELECT expression, read as the tested
/// value's column type when that value is a column
#[derive(Debug)]
pub(super) struct Members {
    pub(super) projection: SharedProgram,
    /// A row's values after the first, which `projection` reads
    pub(super) rest: Vec<SharedProgram>,
    pub(super) read_as: Option<DataType>,
    pub(super) test: MemberTest,
}

impl Members {
    /// The values a member holds: one, or a row's
    pub(super) fn width(&self) -> usize {
        1 + self.rest.len()
    }

    /// A value of the SELECT expression as the tested value's column reads it
    pub(super) fn read(&self, value: Value) -> Value {
        match self.read_as {
            Some(column_type) => read_as_column(column_type, value),
            None => value,
        }
    }
}

/// What a block is prepared to answer
#[derive(Clone, Copy)]
pub(super) enum Form<'a> {
    Scalar,
    Exists(&'a ExistsExpression),
    Members {
        block: &'a SelectStatement,
        read_as: Option<DataType>,
        test: MemberTest,
        /// The values of the row a member is compared with
        width: usize,
    },
}

impl Form<'_> {
    /// The values the block selects where it stands; None for an EXISTS,
    /// which may select anything
    pub(super) fn width(&self) -> Option<usize> {
        match self {
            Form::Scalar => Some(1),
            Form::Exists(_) => None,
            Form::Members { width, .. } => Some(*width),
        }
    }
}

/// What an EXISTS or value block needs beyond its probe
#[derive(Debug)]
pub(super) struct Kept {
    /// The block as written: what a result kept across statements is of
    pub(super) identity: Arc<Expression>,
    pub(super) identity_key: ExprKey,
    /// The enclosing scopes' names, columns and types, which decide what
    /// each name of the block binds to
    pub(super) scopes: Arc<str>,
    /// Every table the block and the blocks in it read
    pub(super) tables: Vec<SmartString>,
    /// It or a block in it reads a source no stamp checks: never kept
    pub(super) reads_source: bool,
    /// The statement parameters the block and the blocks in it read, by
    /// position, which its answer depends on; None when it reads another slot
    pub(super) params: Option<Arc<[usize]>>,
    /// Its candidates grouped by key once per run, when that answers as the probe
    pub(super) keyed: Option<KeyedPlan>,
}

/// An EXISTS block that reads its parent only through `own column =
/// parent column` equalities of one type a hash tells apart
#[derive(Debug)]
pub(super) struct KeyedPlan {
    /// Each key's own column, the slot its parent value fills, and the
    /// parent's column that value is
    pub(super) keys: Vec<(usize, usize, usize)>,
    /// The comparisons of what the keys leave of the WHERE that the scan takes
    pub(super) pushdown: Vec<PreparedComparison>,
    pub(super) pushed_whole: bool,
    /// A parent column has no type: a call whose key value is not of its
    /// own column's type is asked without the keys
    pub(super) checked: bool,
}

impl KeyedPlan {
    /// Whether the WHERE asks more than the keys
    pub(super) fn asks_more(&self) -> bool {
        !self.pushdown.is_empty() || !self.pushed_whole
    }
}

/// `column operator value` with the column resolved at preparation; only
/// the value is bound per call
#[derive(Debug, Clone)]
pub struct PreparedComparison {
    pub(super) column: SmartString,
    pub(super) index: usize,
    data_type: DataType,
    pub(super) operator: Operator,
    value: PreparedValue,
}

#[derive(Debug, Clone)]
pub(super) enum PreparedValue {
    Const(Value),
    /// A parameter or a slot, zero-based
    Slot(usize),
}

impl PreparedComparison {
    /// The conjunct as `own column operator value`, when it is one
    pub(super) fn from_conjunct(conjunct: &Expression, schema: &Schema) -> Option<Self> {
        let Expression::Infix(infix) = conjunct else {
            return None;
        };
        let operator = infix_to_operator(infix.op_type)?;
        for (column, value, operator) in [
            (&infix.left, &infix.right, operator),
            (&infix.right, &infix.left, flip_operator(operator)),
        ] {
            let Some(column) = bound_column(column) else {
                continue;
            };
            let value = match value.as_ref() {
                Expression::Parameter(p) if p.index > 0 => PreparedValue::Slot(p.index - 1),
                other => PreparedValue::Const(extract_literal_value(other)?),
            };
            let read = schema.columns.get(column)?;
            if !scan_compares(read.data_type) {
                return None;
            }
            return Some(Self {
                column: SmartString::new(&read.name),
                index: column,
                data_type: read.data_type,
                operator,
                value,
            });
        }
        None
    }

    /// Whether it is `column = value` on the column at `index`
    pub(crate) fn equates(&self, index: usize) -> bool {
        self.index == index && self.operator == Operator::Eq
    }

    /// The position of the column compared
    pub(crate) fn column(&self) -> usize {
        self.index
    }

    /// The integer this call compares against, by [`Self::value`]'s rule;
    /// an integer is read as it is
    pub(crate) fn integer(&self, params: &[Value]) -> Option<i64> {
        let value = match &self.value {
            PreparedValue::Const(value) => value,
            PreparedValue::Slot(slot) => params.get(*slot)?,
        };
        match value {
            Value::Integer(key) => Some(*key),
            _ => match self.value(params)? {
                Value::Integer(key) => Some(key),
                _ => None,
            },
        }
    }

    /// The comparison as EXPLAIN shows it
    pub(crate) fn describe(&self) -> String {
        match &self.value {
            PreparedValue::Const(value) => {
                format!("{} = {}", self.column, value_to_expression(value))
            }
            PreparedValue::Slot(slot) => format!("{} = ${}", self.column, slot + 1),
        }
    }

    /// The value this call compares against, as the scan reads it, or
    /// None when the scan cannot read it by the comparison's own rule
    pub(crate) fn value(&self, params: &[Value]) -> Option<Value> {
        let value = match &self.value {
            PreparedValue::Const(value) => value.clone(),
            PreparedValue::Slot(slot) => params.get(*slot)?.clone(),
        };
        coerce_constant(Some(self.data_type), value)
    }

    /// Whether the value compared with is NULL, which equals no row
    pub(crate) fn compares_null(&self, params: &[Value]) -> bool {
        match &self.value {
            PreparedValue::Const(value) => value.is_null(),
            PreparedValue::Slot(slot) => params.get(*slot).is_some_and(Value::is_null),
        }
    }
}
