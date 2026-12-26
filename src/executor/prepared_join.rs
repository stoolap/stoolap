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

//! What a join statement builds once, held with its plan: programs by the
//! operator's choice they were compiled for, the join's analysis and its
//! output, each by the columns it reads

use parking_lot::RwLock;
use std::sync::Arc;

use smallvec::SmallVec;

use crate::common::{CompactArc, SmartString};
use crate::core::{Result, Schema};
use crate::parser::ast::Expression;
use crate::planner::join::JoinPlan;

use super::aggregation::HeldFeed;
use super::context::CteScope;
use super::join_executor::JoinAnalysis;
use super::prepared_select::{JoinBlocks, PreparedGrouped};
use super::query::JoinOutput;
use super::query_cache::{NestedPlan, PlanValidity};
use super::utils::KeyPair;
use crate::expr::compiler::RowAliases;
use crate::expr::program::SharedProgram;

/// The programs one compile builds, shared only once they are held
pub type BuiltPrograms = SmallVec<[SharedProgram; 2]>;

/// What a held program was compiled for: the part of the ON clause an
/// operator asks of each pair, by the keys it answers itself, or the WHERE
/// asked of each joined row
#[derive(Debug)]
pub enum JoinProgramKey {
    /// The ON clause without the equality an index probe answers, and the
    /// WHERE's filter on the inner table, over a (left, right) pair
    IndexResidual {
        swapped: bool,
        outer_col: String,
        inner_col: String,
        outer_cols: Vec<String>,
        inner_cols: Vec<String>,
        /// The inner fetch takes the WHERE's filter on the inner table
        inner_taken: bool,
    },
    /// The ON clause without the keys a hash join matches, over a (left,
    /// right) pair, by the conjuncts of its key expressions too
    HashResidual {
        left_keys: Vec<usize>,
        right_keys: Vec<usize>,
        key_conjuncts: Vec<usize>,
        left_cols: Vec<String>,
        right_cols: Vec<String>,
    },
    /// A hash join's key expressions over a (left, right) pair, the left
    /// side's then the right's, by their conjuncts on each side
    KeyExpressions {
        left: Vec<usize>,
        right: Vec<usize>,
        left_cols: Vec<String>,
        right_cols: Vec<String>,
    },
    /// The whole ON clause over a (left, right) pair
    Pair {
        left_cols: Vec<String>,
        right_cols: Vec<String>,
    },
    /// The ORDER BY keys an index join sorts its joined rows by
    OrderKeys { columns: Vec<String> },
}

/// Where a join asks its WHERE of the joined rows
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WhereSite {
    /// An index nested loop, per joined row toward its LIMIT
    IndexJoin,
    /// After the hash join or nested loop produced its rows
    AfterJoin,
}

/// The joined rows a WHERE was compiled over, by where it is asked
#[derive(Debug)]
struct WhereKey {
    site: WhereSite,
    columns: Vec<String>,
}

/// The key equalities a join's analysis was asked for: the sides' columns,
/// the key pairs it was told to leave in the residual, and whether it takes
/// key expressions
#[derive(Debug)]
struct AnalysisKey {
    left_cols: Vec<String>,
    right_cols: Vec<String>,
    kept_out: Vec<KeyPair>,
    expressions: bool,
}

/// The joined rows a statement's output was built for: their columns, and
/// whether the join ordered them already
#[derive(Debug)]
struct OutputKey {
    columns: Vec<String>,
    sorted: bool,
}

/// The joined rows and parameter count a grouped statement was prepared for
#[derive(Debug)]
struct GroupedKey {
    columns: Vec<String>,
    params: usize,
    aliases: RowAliases,
}

#[derive(Debug)]
struct FeedKey {
    columns: Vec<String>,
    aliases: RowAliases,
}

/// A value held with the plan, or built for this execution alone
pub enum Held<T> {
    Shared(Arc<T>),
    Own(T),
}

impl<T> std::ops::Deref for Held<T> {
    type Target = T;

    fn deref(&self) -> &T {
        match self {
            Held::Shared(value) => value,
            Held::Own(value) => value,
        }
    }
}

/// More of one kind than one statement's joins build are not kept
const MAX_HELD: usize = 16;

/// Values of one kind held by key; a lookup copies no key
#[derive(Debug)]
pub(crate) struct Shelf<K, T: ?Sized> {
    held: RwLock<Vec<(K, Arc<T>)>>,
}

impl<K, T: ?Sized> Shelf<K, T> {
    pub(crate) fn new() -> Self {
        Self {
            held: RwLock::new(Vec::new()),
        }
    }

    pub(crate) fn find(&self, wanted: impl Fn(&K) -> bool) -> Option<Arc<T>> {
        let held = self.held.read();
        held.iter()
            .find(|(key, _)| wanted(key))
            .map(|(_, value)| Arc::clone(value))
    }

    /// Holds `value` under `key` while there is room and no key `wanted` accepts
    pub(crate) fn hold(
        &self,
        wanted: impl Fn(&K) -> bool,
        key: impl FnOnce() -> K,
        value: impl FnOnce() -> Arc<T>,
    ) {
        let mut held = self.held.write();
        if held.len() < MAX_HELD && !held.iter().any(|(k, _)| wanted(k)) {
            held.push((key(), value()));
        }
    }
}

/// One side of a join as its blocks read it: each table it joins, by the
/// name that qualifies it as written, with its columns, one unless the side
/// is itself a join; and whether the side is read as rows
#[derive(Debug, Clone)]
pub(crate) struct JoinSide {
    pub(crate) leaves: SmallVec<[SideLeaf; 1]>,
    pub(crate) rows: bool,
}

/// A table of a join side: its name, None for a source without one, its
/// columns, and whether it is a stored table read as it is now, whose key a
/// rowid reads
pub(crate) type SideLeaf = (Option<SmartString>, CompactArc<Schema>, bool);

impl JoinSide {
    /// The side's columns when it is one table, not a join
    pub(crate) fn schema(&self) -> Option<&Schema> {
        match self.leaves.as_slice() {
            [(_, schema, _)] => Some(schema),
            _ => None,
        }
    }

    /// Each column as a reference spells it: its table's name, None for a
    /// source without one, and its own
    pub(crate) fn columns(&self) -> impl Iterator<Item = (Option<&str>, &str)> {
        self.leaves.iter().flat_map(|(name, schema, _)| {
            schema
                .columns
                .iter()
                .map(move |c| (name.as_deref(), c.name.as_str()))
        })
    }

    /// Each column's text, read through its table's name, bare for a source
    /// without one
    pub(crate) fn column_texts(&self) -> impl Iterator<Item = String> + '_ {
        self.columns().map(|(table, name)| match table {
            Some(table) => crate::parser::text::qualified(table, name),
            None => name.to_string(),
        })
    }
}

/// Each side's columns as a join's blocks read them
pub(crate) type JoinSides = [JoinSide; 2];

/// Where a join's runs ask its WHERE's and ON's conditions, the same for
/// every run of its plan
#[derive(Debug)]
pub(crate) struct JoinFilters {
    /// The WHERE split over the sides: each side's, then the joined row's
    pub split: [Option<Expression>; 3],
    /// Each side's conditions, as the blocks wrote them when they hold them
    pub sides: [Option<Expression>; 2],
    /// Each side's conditions without a subquery, for a side read as rows
    pub plain: [Option<Expression>; 2],
    /// The ON with the conditions the blocks moved into it, when they did
    pub on: Option<Option<Expression>>,
    /// The joined row's conditions, with those the blocks moved there
    pub cross: Option<Expression>,
}

/// The programs one join statement compiled, valid while its validity holds
#[derive(Debug)]
pub struct PreparedJoin {
    pub validity: PlanValidity,
    /// The CTEs its context bound
    pub cte_scope: CteScope,
    /// An empty list stands for a clause that leaves nothing to ask
    programs: Shelf<JoinProgramKey, [SharedProgram]>,
    analyses: Shelf<AnalysisKey, JoinAnalysis>,
    /// None stands for a SELECT list each execution projects anew
    outputs: Shelf<OutputKey, Option<JoinOutput>>,
    wheres: Shelf<WhereKey, SharedProgram>,
    /// Whether the ON's and the WHERE's subqueries run as the statement's
    /// blocks; decided on first need
    blocks_where: std::sync::OnceLock<bool>,
    /// Each side's columns as the blocks read them, and whether it is read
    /// as rows; None when a side's are not known before it is read
    sides: std::sync::OnceLock<Option<JoinSides>>,
    join_blocks: RwLock<Option<Arc<JoinBlocks>>>,
    /// Whether a grouped statement's subqueries run as its grouped blocks;
    /// decided on first need
    grouped: std::sync::OnceLock<bool>,
    /// None stands for blocks that read a column outside the groups
    grouped_blocks: Shelf<GroupedKey, Option<PreparedGrouped>>,
    /// The programs feeding the calls of a grouped statement its grouped
    /// blocks do not run, by the joined rows' columns
    feeds: Shelf<FeedKey, HeldFeed>,
    /// The names a grouped statement's blocks read the joined rows by, each
    /// merged pair apart, by the joined rows' columns
    apart_names: Shelf<Vec<String>, Vec<String>>,
    /// The plan of each side that runs as a statement of its own: a join or
    /// a derived table
    side_plans: [NestedPlan; 2],
    /// The plan of each side read as a statement with none of its own
    /// conditions, a statement apart from the one that has them
    bare_side_plans: [NestedPlan; 2],
    /// Where its runs ask the WHERE's and the ON's conditions, built by the
    /// first
    filters: std::sync::OnceLock<JoinFilters>,
    /// How the join runs, planned on first need
    join_plan: std::sync::OnceLock<JoinPlan>,
    /// Whether the statement's CTEs are named without reading them, which
    /// keeps the join's plan over them; decided on first need
    ctes_named: std::sync::OnceLock<bool>,
    side_arms: RwLock<Option<HeldArms>>,
}

/// The share arms of each side's conditions, with the statistics epoch they
/// were resolved at
type HeldArms = (u64, Arc<SideArms>);

/// The share arms of each side's conditions, None for a side with none
pub(crate) type SideArms = [Option<crate::planner::estimates::ShareArms>; 2];

impl PreparedJoin {
    pub fn new(validity: PlanValidity, cte_scope: CteScope) -> Self {
        Self {
            validity,
            cte_scope,
            programs: Shelf::new(),
            analyses: Shelf::new(),
            outputs: Shelf::new(),
            wheres: Shelf::new(),
            blocks_where: std::sync::OnceLock::new(),
            sides: std::sync::OnceLock::new(),
            join_blocks: RwLock::new(None),
            grouped: std::sync::OnceLock::new(),
            grouped_blocks: Shelf::new(),
            feeds: Shelf::new(),
            apart_names: Shelf::new(),
            side_plans: Default::default(),
            bare_side_plans: Default::default(),
            filters: std::sync::OnceLock::new(),
            join_plan: std::sync::OnceLock::new(),
            ctes_named: std::sync::OnceLock::new(),
            side_arms: RwLock::new(None),
        }
    }

    /// The filters its first run built, when one did
    pub(crate) fn held_filters(&self) -> Option<&JoinFilters> {
        self.filters.get()
    }

    /// `filters` held for the runs after this one
    pub(crate) fn hold_filters(&self, filters: JoinFilters) -> &JoinFilters {
        self.filters.get_or_init(|| filters)
    }

    /// How the join runs, as `plan` decides once
    pub(crate) fn join_plan(&self, plan: impl FnOnce() -> Result<JoinPlan>) -> Result<&JoinPlan> {
        if let Some(held) = self.join_plan.get() {
            return Ok(held);
        }
        let planned = plan()?;
        Ok(self.join_plan.get_or_init(|| planned))
    }

    /// The plan of side `side` when it runs as a statement of its own
    pub(crate) fn side_plan(&self, side: usize) -> &NestedPlan {
        &self.side_plans[side]
    }

    /// The plan of side `side` when it runs as a statement with none of its
    /// own conditions
    pub(crate) fn bare_side_plan(&self, side: usize) -> &NestedPlan {
        &self.bare_side_plans[side]
    }

    /// Whether the WHERE's subqueries run as the statement's blocks, as
    /// `decide` finds once
    pub fn blocks_where(&self, decide: impl FnOnce() -> bool) -> bool {
        *self.blocks_where.get_or_init(decide)
    }

    /// Each side's columns as the blocks read them, as `name` finds once
    pub(crate) fn sides(&self, name: impl FnOnce() -> Option<JoinSides>) -> Option<&JoinSides> {
        self.sides.get_or_init(name).as_ref()
    }

    /// The share arms of each side's conditions under the statistics of
    /// `epoch`, as `resolve` finds them once per epoch
    pub(crate) fn side_arms(
        &self,
        epoch: u64,
        resolve: impl FnOnce() -> SideArms,
    ) -> Arc<SideArms> {
        if let Some((_, arms)) = self
            .side_arms
            .read()
            .as_ref()
            .filter(|(at, _)| *at == epoch)
        {
            return Arc::clone(arms);
        }
        let arms = Arc::new(resolve());
        *self.side_arms.write() = Some((epoch, Arc::clone(&arms)));
        arms
    }

    /// Whether the statement's CTEs are named without reading them, as
    /// `decide` finds once
    pub(crate) fn ctes_named(&self, decide: impl FnOnce() -> bool) -> bool {
        *self.ctes_named.get_or_init(decide)
    }

    /// Whether the grouped statement's subqueries run as its grouped blocks,
    /// as `decide` finds once
    pub fn grouped(&self, decide: impl FnOnce() -> bool) -> bool {
        *self.grouped.get_or_init(decide)
    }

    /// Whether a run found the grouped statement's subqueries run as its
    /// grouped blocks; false until one did
    pub fn holds_grouped(&self) -> bool {
        self.grouped.get().copied().unwrap_or(false)
    }

    /// The grouped blocks held for joined rows of `columns` and `params`
    /// parameters, or the ones `build` prepares
    pub(crate) fn grouped_blocks(
        &self,
        columns: &[String],
        aliases: &RowAliases,
        params: usize,
        build: impl FnOnce() -> Result<Option<PreparedGrouped>>,
    ) -> Result<Arc<Option<PreparedGrouped>>> {
        let wanted = |held: &GroupedKey| {
            held.params == params && held.columns == columns && held.aliases == *aliases
        };
        if let Some(held) = self.grouped_blocks.find(wanted) {
            return Ok(held);
        }
        let built = Arc::new(build()?);
        self.grouped_blocks.hold(
            wanted,
            || GroupedKey {
                columns: columns.to_vec(),
                params,
                aliases: aliases.clone(),
            },
            || Arc::clone(&built),
        );
        Ok(built)
    }

    /// The feed for this logical and physical input layout, held with `plan`.
    pub(crate) fn feed(
        plan: Option<&Self>,
        columns: &[String],
        aliases: RowAliases,
    ) -> Option<Held<HeldFeed>> {
        let Some(plan) = plan else {
            return (!aliases.is_empty()).then(|| Held::Own(HeldFeed::of(aliases, false)));
        };
        let wanted = |held: &FeedKey| held.columns == columns && held.aliases == aliases;
        if let Some(held) = plan.feeds.find(wanted) {
            return Some(Held::Shared(held));
        }
        let feed = Arc::new(HeldFeed::of(aliases.clone(), true));
        plan.feeds.hold(
            wanted,
            || FeedKey {
                columns: columns.to_vec(),
                aliases: aliases.clone(),
            },
            || Arc::clone(&feed),
        );
        Some(Held::Shared(feed))
    }

    /// The names held for joined rows of `columns` with each merged pair
    /// apart, or the ones `name` gives
    pub(crate) fn apart_names(
        &self,
        columns: &[String],
        name: impl FnOnce() -> Vec<String>,
    ) -> Arc<Vec<String>> {
        let wanted = |held: &Vec<String>| held == columns;
        if let Some(held) = self.apart_names.find(wanted) {
            return held;
        }
        let named = Arc::new(name());
        self.apart_names
            .hold(wanted, || columns.to_vec(), || Arc::clone(&named));
        named
    }

    /// The output held for joined rows of `columns`, or the one `build`
    /// makes; none when the statement's output is not held
    pub(crate) fn output(
        &self,
        columns: &[String],
        sorted: bool,
        build: impl FnOnce() -> Result<Option<JoinOutput>>,
    ) -> Result<Arc<Option<JoinOutput>>> {
        let wanted = |held: &OutputKey| held.sorted == sorted && held.columns == columns;
        if let Some(held) = self.outputs.find(wanted) {
            return Ok(held);
        }
        let output = Arc::new(build()?);
        self.outputs.hold(
            wanted,
            || OutputKey {
                columns: columns.to_vec(),
                sorted,
            },
            || Arc::clone(&output),
        );
        Ok(output)
    }

    /// The analysis of the join of `left_cols` and `right_cols` that leaves
    /// the key pairs of `kept_out` in the residual, with key expressions when
    /// `expressions`, or the one `analyze` makes
    pub(crate) fn analysis(
        &self,
        (left_cols, right_cols): (&[String], &[String]),
        (kept_out, expressions): (&[KeyPair], bool),
        analyze: impl FnOnce() -> JoinAnalysis,
    ) -> Arc<JoinAnalysis> {
        let wanted = |held: &AnalysisKey| {
            held.left_cols == left_cols
                && held.right_cols == right_cols
                && held.kept_out == kept_out
                && held.expressions == expressions
        };
        if let Some(held) = self.analyses.find(wanted) {
            return held;
        }
        let analysis = Arc::new(analyze());
        self.analyses.hold(
            wanted,
            || AnalysisKey {
                left_cols: left_cols.to_vec(),
                right_cols: right_cols.to_vec(),
                kept_out: kept_out.to_vec(),
                expressions,
            },
            || Arc::clone(&analysis),
        );
        analysis
    }

    /// `read` over the programs held under a key `wanted` accepts, or over
    /// the ones `compile` builds, which are then held under `key`; a lookup
    /// copies no key
    pub fn programs<R>(
        &self,
        wanted: impl Fn(&JoinProgramKey) -> bool,
        key: impl FnOnce() -> JoinProgramKey,
        compile: impl FnOnce() -> Result<BuiltPrograms>,
        read: impl FnOnce(&[SharedProgram]) -> R,
    ) -> Result<R> {
        if let Some(held) = self.programs.find(&wanted) {
            return Ok(read(&held));
        }
        let built = compile()?;
        self.programs
            .hold(&wanted, key, || built.iter().cloned().collect());
        Ok(read(&built))
    }

    /// The WHERE program held for `site` over `columns`, or the one
    /// `compile` builds
    pub(crate) fn where_program(
        &self,
        site: WhereSite,
        columns: &[String],
        compile: impl FnOnce() -> Result<SharedProgram>,
    ) -> Result<SharedProgram> {
        let wanted = |held: &WhereKey| held.site == site && held.columns == columns;
        if let Some(held) = self.wheres.find(wanted) {
            return Ok(SharedProgram::clone(&held));
        }
        let built = compile()?;
        self.wheres.hold(
            wanted,
            || WhereKey {
                site,
                columns: columns.to_vec(),
            },
            || Arc::new(SharedProgram::clone(&built)),
        );
        Ok(built)
    }

    /// The statement's blocks, or the ones `build` prepares, then held; none
    /// when `build` prepares none
    pub(crate) fn join_blocks(
        &self,
        build: impl FnOnce() -> Result<Option<JoinBlocks>>,
    ) -> Result<Option<Arc<JoinBlocks>>> {
        let held = self.join_blocks.read().clone();
        if let Some(held) = held {
            return Ok(Some(held));
        }
        let Some(built) = build()? else {
            return Ok(None);
        };
        let built = Arc::new(built);
        self.join_blocks
            .write()
            .get_or_insert_with(|| Arc::clone(&built));
        Ok(Some(built))
    }

    /// The join's blocks and a grouped statement's blocks its runs prepared
    pub(crate) fn held_blocks(
        &self,
    ) -> (
        Option<Arc<JoinBlocks>>,
        Option<Arc<Option<PreparedGrouped>>>,
    ) {
        let join = self.join_blocks.read().clone();
        (join, self.grouped_blocks.find(|_| true))
    }
}
