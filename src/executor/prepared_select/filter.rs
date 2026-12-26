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

/// The scan's filter for a WHERE's pushed conjuncts, and whether a row it
/// passes is still asked the rest
type ScanFilter = (Option<Box<dyn StorageExpr>>, bool);

/// A whole WHERE as the semantic cache reads a `SELECT *` by it: without
/// the side's qualifier, and whether the cache may answer it with and
/// without the statement's parameters being its text's literals
#[derive(Debug)]
struct SemanticWhere {
    predicate: Expression,
    has_parameters: bool,
    with_literals: bool,
    without_literals: bool,
}

/// A statement's WHERE over its table's row: its program, what of it a scan
/// takes, and the rows a set test's keys may narrow it to
#[derive(Debug)]
pub(crate) struct PreparedWhere {
    pub(super) whole: WhereProgram,
    /// What a row the scan read is still asked when the scan took
    /// `pushdown` whole: the conjuncts outside it
    scanned: Option<WhereProgram>,
    /// What a row the narrowing named is still asked when the narrowing's
    /// keys raised no error: the WHERE without the narrowing's conjunct
    narrowed: Option<WhereProgram>,
    /// `narrowed` without the conjuncts `pushdown` holds, for a named row
    /// the scan's filter passed when it took `pushdown` whole
    narrowed_scanned: Option<WhereProgram>,
    /// The conjuncts without a subquery, which the scan is narrowed by
    pub(super) pushdown: Option<Expression>,
    /// `pushdown` prepared, for a run to give its values
    pub(super) push: Option<PreparedPush>,
    /// `pushdown` as the scan's filter, built by the first run that asks it
    /// alone, when every run builds the same: it reads no parameter and no
    /// value a run draws
    pub(super) converted: Option<std::sync::OnceLock<ScanFilter>>,
    /// The programs of the WHERE's computed conditions, for each run that
    /// builds the filter the table's aggregates read with
    pub(super) held: pushdown::HeldComputed,
    /// A top-level EXISTS or NOT EXISTS conjunct with one key, whose keyed
    /// set's keys name the rows the WHERE may pass
    pub(super) narrowing: Option<Narrowing>,
    /// The top-level conjuncts testing a column against an uncorrelated
    /// block's members, which the scan takes once the run read them
    pub(super) sets: Vec<SetSlot>,
    /// The narrowing's own set conjunct, the scan's when it declines
    pub(super) narrowing_set: Option<SetSlot>,
    /// How many conjuncts `pushdown` holds, of the WHERE's `conjuncts`
    pub(super) pushed: usize,
    pub(super) conjuncts: usize,
    /// The conditions the semantic cache keys a join side's rows by, built
    /// by the first run that asks it
    semantic: std::sync::OnceLock<SemanticWhere>,
    /// The first conjunct equating the primary key, and the WHERE without
    /// it when it has another conjunct
    pub(super) point: Option<(PreparedComparison, Option<SharedProgram>)>,
    /// Each conjunct equating a column with a value, which a unique index
    /// of the column reads the row by; none beside a primary key equality
    pub(super) equalities: Vec<PreparedComparison>,
    /// The table columns a statement without blocks reads, for a table
    /// that reads by need to leave the others out
    pub(super) needed: Option<Vec<bool>>,
    /// Whether each row read carries its row id past its columns
    pub(super) widen: bool,
    /// The values naming the only row ids the WHERE may pass, by its row id
    /// slot; the rows are read by those ids
    pub(super) ids: Option<Vec<PreparedValue>>,
}

/// A program over the statement's row, with whether a run binds it: it
/// loads a parameter or asks an uncorrelated block, and binding can
/// shrink it
#[derive(Debug)]
pub(super) struct WhereProgram {
    pub(super) program: SharedProgram,
    pub(super) binds: bool,
    /// Which of the WHERE's programs it is, the run's bound copy's place
    pub(super) rest: WhereRest,
}

impl WhereProgram {
    fn of(program: SharedProgram, rest: WhereRest, blocks: &PreparedBlocks) -> Self {
        let asks_blocks = program.ops().iter().any(|op| match *op {
            Op::ExecScalarSubquery(id)
            | Op::ExecExists(id)
            | Op::ExecInSubquery(id)
            | Op::ExecQuantified(id, ..) => blocks
                .subqueries
                .get(id as usize)
                .is_some_and(|sq| sq.uncorrelated()),
            _ => false,
        });
        let loads = asks_blocks || program.binds_params();
        let binds = loads && (asks_blocks || !program.bind_never_shrinks());
        Self {
            program,
            binds,
            rest,
        }
    }
}

/// Which of a prepared WHERE's programs a row is asked
#[derive(Debug, Clone, Copy)]
pub(super) enum WhereRest {
    Whole,
    Scanned,
    Narrowed,
    NarrowedScanned,
}

impl PreparedWhere {
    /// The program `rest` names, the whole WHERE when there is none
    pub(super) fn rest(&self, rest: WhereRest) -> &WhereProgram {
        let program = match rest {
            WhereRest::Whole => None,
            WhereRest::Scanned => self.scanned.as_ref(),
            WhereRest::Narrowed => self.narrowed.as_ref(),
            WhereRest::NarrowedScanned => self.narrowed_scanned.as_ref(),
        };
        program.unwrap_or(&self.whole)
    }

    /// `conditions`, the ones of a side read under `alias` that this WHERE
    /// prepared, as the semantic cache reads them, with whether they hold
    /// parameters; None for conditions the cache does not answer
    pub(super) fn semantic_where(
        &self,
        conditions: &Expression,
        alias: &str,
        literal_params: bool,
    ) -> Option<(&Expression, bool)> {
        let semantic = self.semantic.get_or_init(|| {
            let predicate = strip_table_qualifier(conditions, alias);
            SemanticWhere {
                has_parameters: super::utils::expression_has_parameters(&predicate),
                with_literals: QueryClassification::semantic_filter(&predicate, true),
                without_literals: QueryClassification::semantic_filter(&predicate, false),
                predicate,
            }
        });
        let answers = match literal_params {
            true => semantic.with_literals,
            false => semantic.without_literals,
        };
        answers.then_some((&semantic.predicate, semantic.has_parameters))
    }
}

/// `column [NOT] IN (block)` or `column op ANY|ALL (block)` at the top of
/// a WHERE, over an uncorrelated block
#[derive(Debug, Clone, Copy)]
pub(super) struct SetSlot {
    pub(super) id: u16,
    pub(super) column: usize,
    pub(super) negated: bool,
}

/// The filter a scan of a prepared WHERE takes, whether it is the whole
/// WHERE, whether it takes the extra conditions whole, and which program
/// a row it reads is still asked
pub(super) type WhereScan = (Option<Box<dyn StorageExpr>>, bool, bool, WhereRest);

/// What a set slot's members make of its conjunct for one run
pub(super) enum SetScan {
    /// The scan takes it as this filter
    Filter(Box<dyn StorageExpr>),
    /// Every row passes it
    Every,
    /// No row passes it
    None,
    /// The program asks it of each row
    Program,
}

/// What a caller takes of a scan that holds the whole WHERE
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Take {
    /// Each row, handed to its `keep`
    Kept,
    /// The scan itself, its rows as they come
    Stream,
    /// The scan itself, for a reader that cannot ask the run of a row: the
    /// sets its WHERE asks are read before it is handed back
    Ahead,
    /// The rows read at once, for a sort that reads every one; a scan
    /// that reads only some columns streams instead
    Collected,
}

/// How a prepared WHERE's rows were read
pub(super) enum Passing {
    /// The scan proves that no row passes
    Pruned,
    /// The scan took the whole WHERE: its answers up to the target
    Answers(RowVec),
    /// The scan took the whole WHERE and the extra conditions: its rows,
    /// for a caller that takes them as they come
    Scan(Box<dyn Scanner>),
    /// The scan took the extra conditions, and its rows need the WHERE,
    /// bound to what the run knows: the rows and that program, for a caller
    /// that asks it of each row as it comes, and of the run until the sets
    /// it asks are read
    Filtered(Box<dyn Scanner>, Bound),
    /// Every row read that passes went to the caller
    Read,
}

/// How a statement's source was read: as a table's rows are, or as the
/// stream of a view or a derived table with the WHERE bound to the run,
/// for a caller that takes the rows as they come
pub(super) enum SourceRead {
    Passing(Passing),
    Stream(Box<dyn QueryResult>, Option<Bound>),
}

/// The rows of a scan a statement's WHERE passes, as an aggregation reads
/// them one at a time: each judged by the bound WHERE when the scan did not
/// take it whole, each row read charged against the deadline
pub(super) struct PassedRows<'r, 'a> {
    scan: Box<dyn Scanner>,
    bound: Option<Bound>,
    runner: &'r PreparedRunner<'a>,
    ctx: &'r ExecutionContext,
    vm: ExprVM,
}

impl<'r, 'a> PassedRows<'r, 'a> {
    pub(super) fn new(
        scan: Box<dyn Scanner>,
        bound: Option<Bound>,
        runner: &'r PreparedRunner<'a>,
        ctx: &'r ExecutionContext,
    ) -> Self {
        Self {
            scan,
            bound,
            runner,
            ctx,
            vm: ExprVM::new(),
        }
    }
}

/// Rows of a scan a split aggregation reads before it judges them, and
/// passing rows it gathers before it hands them over, as the join's parts
const SCAN_PART_ROWS: usize = 262_144;

/// `SCAN_PART_ROWS`, or the size a test sets
fn scan_part_rows() -> usize {
    #[cfg(feature = "test-failpoints")]
    if let Some(rows) = crate::executor::failpoints::scan_part_rows() {
        return rows;
    }
    SCAN_PART_ROWS
}

impl RowSource for PassedRows<'_, '_> {
    /// Rows the bound WHERE judges are judged as the drain judges them, on
    /// the thread pool when many
    fn held(mut self) -> Result<RowVec> {
        if let Some(bound) = self.bound {
            let rows = self.runner.drain(self.scan, Some(bound))?;
            #[cfg(feature = "test-failpoints")]
            crate::executor::failpoints::scan_part_held(rows.len());
            return Ok(rows);
        }
        let mut rows = RowVec::with_capacity(self.scan.estimated_count().unwrap_or(64));
        while self.scan.next() {
            self.ctx.charge(DeadlineSite::Scan, 1)?;
            rows.push((0, self.scan.take_row()));
        }
        #[cfg(feature = "test-failpoints")]
        crate::executor::failpoints::scan_part_held(rows.len());
        match self.scan.err() {
            Some(err) => Err(err.clone()),
            None => Ok(rows),
        }
    }

    fn next_row(&mut self) -> Result<Option<&Row>> {
        loop {
            if !self.scan.next() {
                return match self.scan.err() {
                    Some(err) => Err(err.clone()),
                    None => Ok(None),
                };
            }
            self.ctx.charge(DeadlineSite::Scan, 1)?;
            if let Some(bound) = &mut self.bound
                && !self
                    .runner
                    .bound_matches(&mut self.vm, bound, self.scan.row())?
            {
                continue;
            }
            return Ok(Some(self.scan.row()));
        }
    }

    /// Reads and judges the scan a part at a time, and hands over the
    /// passing rows once a part's worth gathers, in scan order, so the
    /// aggregation never holds the whole scan: fewer than two parts at
    /// once, in two buffers kept from part to part
    fn each_part(mut self, run: &mut PartRun<'_>) -> Result<()> {
        let size = scan_part_rows();
        // Grown as rows come: a split goes by the table's rows, and a scan
        // may read or pass few of them
        let mut read = RowVec::from_vec(Vec::new());
        let mut passed = RowVec::from_vec(Vec::new());
        let mut more = true;
        while more {
            while read.len() < size {
                if !self.scan.next() {
                    if let Some(err) = self.scan.err() {
                        return Err(err.clone());
                    }
                    more = false;
                    break;
                }
                self.ctx.charge(DeadlineSite::Scan, 1)?;
                read.push((self.scan.current_row_id(), self.scan.take_row()));
            }
            match &mut self.bound {
                Some(bound) => self.runner.judge(&mut read, bound, Some(&mut passed))?,
                None => passed.append(&mut read),
            }
            if passed.len() >= size || (!more && !passed.is_empty()) {
                #[cfg(feature = "test-failpoints")]
                crate::executor::failpoints::scan_part_held(passed.len());
                run(&passed)?;
                passed.clear();
            }
        }
        #[cfg(feature = "test-failpoints")]
        crate::executor::failpoints::scan_part_reserved(read.capacity() + passed.capacity());
        Ok(())
    }
}

/// A view's or a derived table's rows with no WHERE to pass, as an
/// aggregation reads them one at a time, each charged against the deadline
pub(super) struct StreamedRows<'c> {
    pub(super) result: Box<dyn QueryResult>,
    pub(super) ctx: &'c ExecutionContext,
}

impl RowSource for StreamedRows<'_> {
    fn held(mut self) -> Result<RowVec> {
        let mut rows = RowVec::with_capacity(self.result.estimated_count().unwrap_or(64));
        while self.result.next() {
            self.ctx.charge(DeadlineSite::Scan, 1)?;
            rows.push((0, self.result.take_row()));
        }
        match self.result.last_error() {
            Some(err) => Err(err),
            None => Ok(rows),
        }
    }

    fn next_row(&mut self) -> Result<Option<&Row>> {
        if !self.result.next() {
            return match self.result.last_error() {
                Some(err) => Err(err),
                None => Ok(None),
            };
        }
        self.ctx.charge(DeadlineSite::Scan, 1)?;
        Ok(Some(self.result.row()))
    }
}

/// A statement's WHERE rewritten for its blocks, before it compiles
pub(super) struct WhereParts {
    pub(super) clause: Expression,
    /// The conjuncts the scan takes, None when it takes the whole clause
    pub(super) pushed: Option<Vec<Expression>>,
    /// The clause without the pushed conjuncts, when some are pushed and
    /// some are not
    pub(super) scanned: Option<Expression>,
    /// For each set test, the clause without it, and without the pushed
    /// conjuncts too when some are pushed
    pub(super) narrowed: Vec<(Expression, Option<Expression>)>,
    /// Each top-level EXISTS or IN test: its block, whether negated, the
    /// statement column an IN tests, and its conjunct's position
    pub(super) set_tests: Vec<(u16, bool, Option<usize>, usize)>,
    /// The first conjunct equating the primary key, and the clause without
    /// it; None for the clause when it is the only conjunct
    pub(super) point: Option<(PreparedComparison, Option<Expression>)>,
    /// Each conjunct equating a column with a value; none beside a primary
    /// key equality
    pub(super) equalities: Vec<PreparedComparison>,
    /// The values of the first conjunct naming row ids by the row id slot
    pub(super) ids: Option<Vec<PreparedValue>>,
    pub(super) conjuncts: usize,
}

/// A WHERE's programs: the whole one, the one without the pushed
/// conjuncts when some are pushed and some are not, and for each set test
/// the one without the test, and without the pushed conjuncts too when
/// some are pushed
pub(super) struct WherePrograms {
    whole: SharedProgram,
    scanned: Option<SharedProgram>,
    narrowed: Vec<(SharedProgram, Option<SharedProgram>)>,
    /// The clause without its primary key equality, when it has another
    pointed: Option<SharedProgram>,
}

impl WhereParts {
    /// No conjunct: the scan reads every row with no filter, and takes it whole
    pub(super) fn every_row() -> Self {
        WhereParts {
            clause: true_literal(),
            pushed: Some(Vec::new()),
            scanned: None,
            narrowed: Vec::new(),
            set_tests: Vec::new(),
            point: None,
            equalities: Vec::new(),
            ids: None,
            conjuncts: 0,
        }
    }

    /// The WHERE's programs, each compiled by `compile`
    pub(super) fn programs(
        &self,
        compile: impl Fn(&Expression) -> Result<SharedProgram>,
    ) -> Result<WherePrograms> {
        let optional = |clause: &Option<Expression>| clause.as_ref().map(&compile).transpose();
        let narrowed = self
            .narrowed
            .iter()
            .map(|(clause, scanned)| Ok((compile(clause)?, optional(scanned)?)))
            .collect::<Result<_>>()?;
        let pointed = self.point.as_ref().and_then(|(_, rest)| rest.as_ref());
        Ok(WherePrograms {
            whole: compile(&self.clause)?,
            scanned: optional(&self.scanned)?,
            narrowed,
            pointed: pointed.map(&compile).transpose()?,
        })
    }

    /// Each value a clause of the WHERE compares with a column of `schema`,
    /// read as the scan reads it, by node address
    pub(super) fn read_as(&self, schema: &Schema, out: &mut KeyMap<usize, DataType>) {
        let narrowed = self
            .narrowed
            .iter()
            .flat_map(|(clause, scanned)| std::iter::once(clause).chain(scanned));
        let pointed = self.point.iter().filter_map(|(_, rest)| rest.as_ref());
        for clause in std::iter::once(&self.clause)
            .chain(&self.scanned)
            .chain(narrowed)
            .chain(pointed)
        {
            compare_as_scan(clause, schema, out);
        }
    }

    /// The WHERE as `programs` over `schema`, narrowed by the first set
    /// test whose block in `blocks` can name its rows
    pub(super) fn prepare(
        self,
        programs: WherePrograms,
        blocks: &PreparedBlocks,
        schema: &Schema,
        widen: bool,
    ) -> PreparedWhere {
        let whole = self.conjuncts == 1;
        let narrowing_test =
            self.set_tests
                .iter()
                .enumerate()
                .find_map(|(at, &(id, negated, column, _))| {
                    let sq = &blocks.subqueries[id as usize];
                    let (column, members) = match (&sq.answer, column) {
                        (
                            Answer::Exists(Kept {
                                keyed: Some(plan), ..
                            }),
                            None,
                        ) if plan.keys.len() == 1 => (plan.keys[0].2, false),
                        (_, Some(column)) if sq.member_set_test() == Some(MemberTest::In) => {
                            (column, true)
                        }
                        _ => return None,
                    };
                    // A row id slot is no column the table reads members of
                    if column >= schema.columns.len() {
                        return None;
                    }
                    Some((
                        at,
                        Narrowing {
                            id,
                            column,
                            whole,
                            negated,
                            members,
                        },
                    ))
                });
        let narrowing = narrowing_test.map(|(_, narrowing)| narrowing);
        let slot = |&(id, negated, column, _): &(u16, bool, Option<usize>, usize)| {
            let sq = &blocks.subqueries[id as usize];
            let column = column.filter(|&c| sq.uncorrelated() && c < schema.columns.len())?;
            sq.member_set_test().is_some().then_some(SetSlot {
                id,
                column,
                negated,
            })
        };
        // The block a narrowing reads the rows by is the scan's only when
        // the narrowing declines
        let narrowed = |id: u16| narrowing.is_some_and(|n| n.id == id);
        let sets = self
            .set_tests
            .iter()
            .filter(|test| !narrowed(test.0))
            .filter_map(slot)
            .collect();
        let narrowing_set = self
            .set_tests
            .iter()
            .filter(|test| narrowed(test.0))
            .find_map(slot);
        let (narrowed_program, narrowed_scanned) = narrowing_test
            .and_then(|(at, _)| programs.narrowed.get(at).cloned())
            .map_or((None, None), |(program, scanned)| {
                (
                    Some(WhereProgram::of(program, WhereRest::Narrowed, blocks)),
                    scanned.map(|p| WhereProgram::of(p, WhereRest::NarrowedScanned, blocks)),
                )
            });
        let (pushed, pushdown) = match self.pushed {
            None => (self.conjuncts, Some(self.clause)),
            Some(parts) => (parts.len(), conjunction(parts)),
        };
        PreparedWhere {
            point: self.point.map(|(key, _)| (key, programs.pointed)),
            equalities: self.equalities,
            needed: None,
            push: pushdown.as_ref().and_then(|p| PreparedPush::of(p, schema)),
            converted: pushdown
                .as_ref()
                .filter(|p| {
                    !super::utils::expression_has_parameters(p)
                        && expression_volatility(p, global_registry()) == Volatility::Fixed
                })
                .map(|_| std::sync::OnceLock::new()),
            held: Default::default(),
            whole: WhereProgram::of(programs.whole, WhereRest::Whole, blocks),
            scanned: programs
                .scanned
                .map(|program| WhereProgram::of(program, WhereRest::Scanned, blocks)),
            narrowed: narrowed_program,
            narrowed_scanned,
            pushed,
            conjuncts: self.conjuncts,
            semantic: std::sync::OnceLock::new(),
            pushdown,
            narrowing,
            sets,
            narrowing_set,
            ids: self.ids.filter(|_| widen),
            widen,
        }
    }
}

/// The rows the members of `filter`'s IN list name, read by the members:
/// on the primary key, up to `target` when the list is the whole filter;
/// on another column, under no LIMIT, by the candidates of a table that
/// keeps rows outside its index. None when no list is read so
pub(super) fn member_rows(
    table: &dyn Table,
    filter: Option<&dyn StorageExpr>,
    limited: bool,
    target: Option<usize>,
    deadline: Deadline,
) -> Result<Option<RowVec>> {
    let Some(filter) = filter else {
        return Ok(None);
    };
    let schema = table.schema();
    let mut scope = SmallVec::new();
    index_plan::conjuncts(filter, schema, &mut scope);
    let Some((list, column)) = scope.iter().find_map(|c| {
        let list = c.as_any().downcast_ref::<InListExpr>()?;
        (!list.is_not()).then_some((list, list.get_column_name()?))
    }) else {
        return Ok(None);
    };
    let pk = schema.pk_column_index().map(|pk| &schema.columns[pk]);
    match pk.filter(|pk| eq_names(&pk.name, column)) {
        Some(pk) => {
            let rows = Executor::rows_of_members(
                table,
                &pk.name_lower,
                list.get_values().iter(),
                target.is_some(),
                target.filter(|_| scope.len() == 1),
                deadline,
            )?;
            if rows.is_some() {
                KeyReadPath::KeyMembers.taken();
            }
            Ok(rows)
        }
        None if !limited && Executor::in_members_eligible(table, column) => {
            Executor::in_member_rows(
                table,
                column,
                list.get_values().to_vec(),
                || Ok(None),
                false,
                deadline,
            )
        }
        None => Ok(None),
    }
}

/// The first primary key `filter`'s lower bounds on the key let through,
/// Some(None) when none can pass; None when a conjunct is another
/// comparison or bounds by a value that is not an integer
pub(super) fn keyset_start(
    schema: &Schema,
    filter: Option<&dyn StorageExpr>,
) -> Option<Option<i64>> {
    let pk = &schema.columns[schema.pk_column_index()?];
    let mut scope = SmallVec::new();
    index_plan::conjuncts(filter?, schema, &mut scope);
    let mut start = i64::MIN;
    for conjunct in scope {
        let (column, operator, Value::Integer(bound)) = conjunct.get_comparison_info()? else {
            return None;
        };
        if !eq_names(column, &pk.name) {
            return None;
        }
        let first = match operator {
            Operator::Gte => *bound,
            Operator::Gt => match bound.checked_add(1) {
                Some(first) => first,
                None => return Some(None),
            },
            _ => return None,
        };
        start = start.max(first);
    }
    Some(Some(start))
}

/// A statement's pushed conjuncts as comparisons, in the AND tree that
/// `try_pushdown` builds from them, when every one is a comparison
#[derive(Debug)]
pub(super) enum PreparedPush {
    Comparison(PreparedComparison),
    And(Box<PreparedPush>, Box<PreparedPush>),
}

impl PreparedPush {
    fn of(expr: &Expression, schema: &Schema) -> Option<Self> {
        match expr {
            Expression::Infix(infix) if infix.op_type == InfixOperator::And => Some(Self::And(
                Box::new(Self::of(&infix.left, schema)?),
                Box::new(Self::of(&infix.right, schema)?),
            )),
            _ => PreparedComparison::from_conjunct(expr, schema).map(Self::Comparison),
        }
    }

    /// The scan's filter for a run with `params`, as `try_pushdown` builds
    /// it; None when a value is not read as its column's type
    pub(super) fn storage(&self, params: &[Value]) -> Option<Box<dyn StorageExpr>> {
        Some(match self {
            Self::Comparison(c) => Box::new(
                ComparisonExpr::new(c.column.clone(), c.operator, c.value(params)?)
                    .with_column_index(c.index),
            ),
            Self::And(left, right) => Box::new(AndExpr::new(vec![
                left.storage(params)?,
                right.storage(params)?,
            ])),
        })
    }
}

/// A subquery's pushed comparisons bound for one call: built on its first
/// call, then given each later call's values in place
pub(super) enum BoundPushdown {
    One(ComparisonExpr),
    All(AndExpr),
}

impl BoundPushdown {
    /// `bound` holding `values` for `pushdown`
    pub(super) fn bind(
        pushdown: &[PreparedComparison],
        bound: &mut Option<Self>,
        values: Vec<Value>,
    ) {
        match (pushdown, bound.as_mut()) {
            (_, Some(BoundPushdown::One(expr))) => {
                for value in values {
                    expr.set_comparison_value(value);
                }
            }
            (_, Some(BoundPushdown::All(and))) => {
                for (index, value) in values.into_iter().enumerate() {
                    and.set_comparison_value_at(index, value);
                }
            }
            ([one], None) => {
                *bound = values.into_iter().next().map(|value| {
                    BoundPushdown::One(
                        ComparisonExpr::new(one.column.clone(), one.operator, value)
                            .with_column_index(one.index),
                    )
                })
            }
            (many, None) => {
                *bound = Some(BoundPushdown::All(AndExpr::new(
                    many.iter()
                        .zip(values)
                        .map(|(c, value)| {
                            Box::new(
                                ComparisonExpr::new(c.column.clone(), c.operator, value)
                                    .with_column_index(c.index),
                            ) as Box<dyn StorageExpr>
                        })
                        .collect(),
                )))
            }
        }
    }

    pub(super) fn expr(&self) -> &dyn StorageExpr {
        match self {
            BoundPushdown::One(expr) => expr,
            BoundPushdown::All(and) => and,
        }
    }
}
