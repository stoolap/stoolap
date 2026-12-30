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

use std::cell::RefCell;
use std::sync::atomic::AtomicBool;

use crate::storage::failpoints::mvcc::{run_hook, HookSlot};

thread_local! {
    static AS_OF_RESOLVING_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next AS OF value is about to resolve
/// to a point, after the statement it belongs to started
pub fn before_as_of_resolved(hook: impl FnOnce() + 'static) {
    AS_OF_RESOLVING_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn as_of_resolving() {
    let hook = AS_OF_RESOLVING_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static HISTORY_READ_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next AS OF read has read a
/// system-versioned table and is about to open its history table
pub fn before_history_read(hook: impl FnOnce() + 'static) {
    HISTORY_READ_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn history_reading() {
    if let Some(hook) = HISTORY_READ_HOOK.with(|slot| slot.borrow_mut().take()) {
        hook();
    }
}

thread_local! {
    static HISTORY_MERGE_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next AS OF read has read a history
/// table and is about to add its rows to those of the table
pub fn before_history_merge(hook: impl FnOnce() + 'static) {
    HISTORY_MERGE_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn history_read() {
    if let Some(hook) = HISTORY_MERGE_HOOK.with(|slot| slot.borrow_mut().take()) {
        hook();
    }
}

/// Run every text by its own plan, none shared by its literals
pub static LITERAL_SHARING_OFF: AtomicBool = AtomicBool::new(false);

thread_local! {
    static CASCADE_TARGETS_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread after an ON UPDATE or ON DELETE cascade reads its child rows, before it writes them.
pub fn after_cascade_targets_read(hook: impl FnOnce() + 'static) {
    CASCADE_TARGETS_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn cascade_targets_read() {
    let hook = CASCADE_TARGETS_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static KEY_READS_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static ANALYZE_ROWS_COLLECTED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Plan the statements this thread plans from now on without a key read,
/// for a test of what the scan path does under a statement's view
pub fn plan_without_key_reads() {
    KEY_READS_OFF.with(|off| off.set(true));
}

pub(crate) fn key_reads_off() -> bool {
    KEY_READS_OFF.with(std::cell::Cell::get)
}

/// Run once on this thread when its next ANALYZE collected a table's rows,
/// before it builds the zone maps
pub fn after_analyze_rows_collected(hook: impl FnOnce() + 'static) {
    ANALYZE_ROWS_COLLECTED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn analyze_rows_collected() {
    let hook = ANALYZE_ROWS_COLLECTED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static WHERE_PUSHDOWNS_CONVERTED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Prepared WHEREs whose scan filter was converted from the AST on this thread
pub fn where_pushdowns_converted() -> usize {
    WHERE_PUSHDOWNS_CONVERTED.with(std::cell::Cell::get)
}

pub(crate) fn where_pushdown_converted() {
    WHERE_PUSHDOWNS_CONVERTED.with(|c| c.set(c.get() + 1));
}

thread_local! {
    static IN_SUBQUERY_RUNS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static AGGREGATE_PATHS_TAKEN: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    static JOIN_PATHS_TAKEN: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    static ORDER_LIMIT_PATHS_TAKEN: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    static DISTINCT_PATHS_TAKEN: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    static KEY_READ_PATHS_TAKEN: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    static NEAREST_INDEX_ANSWERS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Nearest-vector reads an HNSW index answered on this thread, so far
pub fn nearest_index_answers() -> usize {
    NEAREST_INDEX_ANSWERS.with(std::cell::Cell::get)
}

pub(crate) fn nearest_index_answered() {
    NEAREST_INDEX_ANSWERS.with(|n| n.set(n.get() + 1));
}

/// The name of every path that builds an aggregate result
pub fn aggregate_paths() -> Vec<&'static str> {
    crate::executor::AggregatePath::ALL
        .iter()
        .map(|path| path.name())
        .collect()
}

/// The aggregate paths that answered on this thread since the last reset
pub fn aggregate_paths_taken() -> Vec<&'static str> {
    let taken = AGGREGATE_PATHS_TAKEN.with(std::cell::Cell::get);
    crate::executor::AggregatePath::ALL
        .iter()
        .filter(|path| taken & (1 << **path as u32) != 0)
        .map(|path| path.name())
        .collect()
}

pub fn reset_aggregate_paths() {
    AGGREGATE_PATHS_TAKEN.with(|taken| taken.set(0));
}

/// The name of every operator that produces a join's rows
pub fn join_paths() -> Vec<&'static str> {
    crate::executor::join_executor::JoinPath::ALL
        .iter()
        .map(|path| path.name())
        .collect()
}

/// The join paths that ran on this thread since the last reset
pub fn join_paths_taken() -> Vec<&'static str> {
    let taken = JOIN_PATHS_TAKEN.with(std::cell::Cell::get);
    crate::executor::join_executor::JoinPath::ALL
        .iter()
        .filter(|path| taken & (1 << **path as u32) != 0)
        .map(|path| path.name())
        .collect()
}

pub fn reset_join_paths() {
    JOIN_PATHS_TAKEN.with(|taken| taken.set(0));
}

pub(crate) fn join_path_taken(index: usize) {
    JOIN_PATHS_TAKEN.with(|taken| taken.set(taken.get() | 1 << index));
}

/// The name of every path that chooses the rows an ORDER BY LIMIT keeps
pub fn order_limit_paths() -> Vec<&'static str> {
    crate::executor::result::OrderLimitPath::ALL
        .iter()
        .map(|path| path.name())
        .collect()
}

/// The ORDER BY LIMIT paths that chose rows on this thread since the last reset
pub fn order_limit_paths_taken() -> Vec<&'static str> {
    let taken = ORDER_LIMIT_PATHS_TAKEN.with(std::cell::Cell::get);
    crate::executor::result::OrderLimitPath::ALL
        .iter()
        .filter(|path| taken & (1 << **path as u32) != 0)
        .map(|path| path.name())
        .collect()
}

pub fn reset_order_limit_paths() {
    ORDER_LIMIT_PATHS_TAKEN.with(|taken| taken.set(0));
}

pub(crate) fn order_limit_path_taken(index: usize) {
    ORDER_LIMIT_PATHS_TAKEN.with(|taken| taken.set(taken.get() | 1 << index));
}

/// The name of every path that answers a DISTINCT
pub fn distinct_paths() -> Vec<&'static str> {
    crate::executor::result::DistinctPath::ALL
        .iter()
        .map(|path| path.name())
        .collect()
}

/// The DISTINCT paths that answered on this thread since the last reset
pub fn distinct_paths_taken() -> Vec<&'static str> {
    let taken = DISTINCT_PATHS_TAKEN.with(std::cell::Cell::get);
    crate::executor::result::DistinctPath::ALL
        .iter()
        .filter(|path| taken & (1 << **path as u32) != 0)
        .map(|path| path.name())
        .collect()
}

pub fn reset_distinct_paths() {
    DISTINCT_PATHS_TAKEN.with(|taken| taken.set(0));
}

pub(crate) fn distinct_path_taken(index: usize) {
    DISTINCT_PATHS_TAKEN.with(|taken| taken.set(taken.get() | 1 << index));
}

/// The name of every path that reads rows by the keys or row ids named
pub fn key_read_paths() -> Vec<&'static str> {
    crate::executor::prepared_select::KeyReadPath::ALL
        .iter()
        .map(|path| path.name())
        .collect()
}

/// The key read paths that read rows on this thread since the last reset
pub fn key_read_paths_taken() -> Vec<&'static str> {
    let taken = KEY_READ_PATHS_TAKEN.with(std::cell::Cell::get);
    crate::executor::prepared_select::KeyReadPath::ALL
        .iter()
        .filter(|path| taken & (1 << **path as u32) != 0)
        .map(|path| path.name())
        .collect()
}

pub fn reset_key_read_paths() {
    KEY_READ_PATHS_TAKEN.with(|taken| taken.set(0));
}

pub(crate) fn key_read_path_taken(index: usize) {
    KEY_READ_PATHS_TAKEN.with(|taken| taken.set(taken.get() | 1 << index));
}

pub(crate) fn aggregate_path_taken(index: usize) {
    AGGREGATE_PATHS_TAKEN.with(|taken| taken.set(taken.get() | 1 << index));
}

/// IN subqueries this thread ran to take their members, so far
pub fn in_subquery_runs() -> usize {
    IN_SUBQUERY_RUNS.with(std::cell::Cell::get)
}

pub(crate) fn in_subquery_ran() {
    IN_SUBQUERY_RUNS.with(|n| n.set(n.get() + 1));
}

/// Process-wide: IN members read by a table's candidates, and by a scan
static IN_MEMBER_READS: [std::sync::atomic::AtomicUsize; 2] = [
    std::sync::atomic::AtomicUsize::new(0),
    std::sync::atomic::AtomicUsize::new(0),
];

/// IN member reads by candidates and by a scan of the members, so far
pub fn in_member_reads() -> (usize, usize) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        IN_MEMBER_READS[0].load(Relaxed),
        IN_MEMBER_READS[1].load(Relaxed),
    )
}

pub(crate) fn in_members_read(by_scan: bool) {
    IN_MEMBER_READS[by_scan as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    /// The joins whose inner rows an index over their key pairs named, and
    /// the ids it named, on this thread
    static TUPLE_MEMBER_READS: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

/// The joins whose inner rows an index over their key pairs named, and the
/// ids it named, on this thread so far
pub fn tuple_member_reads() -> (usize, usize) {
    TUPLE_MEMBER_READS.with(std::cell::Cell::get)
}

pub(crate) fn tuple_members_read(ids: usize) {
    TUPLE_MEMBER_READS.with(|n| n.set((n.get().0 + 1, n.get().1 + ids)));
}

/// Process-wide: IN members asked of a table's candidates
static IN_MEMBER_PROBES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// IN members asked of a table's candidates, so far
pub fn in_member_probes() -> usize {
    IN_MEMBER_PROBES.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn in_members_probed() {
    IN_MEMBER_PROBES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    static DELETE_ROWS_SCANNED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next DELETE that scans its rows first
/// has them and has not yet deleted them: the window another transaction's
/// commit slips into
pub fn after_delete_rows_scanned(hook: impl FnOnce() + 'static) {
    DELETE_ROWS_SCANNED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn delete_rows_scanned() {
    let hook = DELETE_ROWS_SCANNED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static VIOLATED_INDEX_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next ON CONFLICT has taken the index a
/// violation names and has not yet read the table's index generation
pub fn after_violated_index_taken(hook: impl FnOnce() + 'static) {
    VIOLATED_INDEX_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn violated_index_taken() {
    let hook = VIOLATED_INDEX_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static SCAN_ACCESSES: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

/// Notes on this thread the access a statement's scan read by, as EXPLAIN
/// names its index reads, `Seq` for every row
pub(crate) fn scan_access_taken(access: &crate::storage::traits::ScanAccess<'_>) {
    let taken = match access {
        crate::storage::traits::ScanAccess::Seq => "Seq".to_string(),
        crate::storage::traits::ScanAccess::Index(plan) => plan.explain().join("; "),
    };
    SCAN_ACCESSES.with(|accesses| accesses.borrow_mut().push(taken));
}

/// The accesses this thread's scans read by since the last call, in order
pub fn take_scan_accesses() -> Vec<String> {
    SCAN_ACCESSES.with(|accesses| std::mem::take(&mut *accesses.borrow_mut()))
}

thread_local! {
    static FK_CHILD_PROBE_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static FK_PARENT_HOLD_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static TRUNCATE_CHECKED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static JOIN_INDEX_CHOSEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static JOIN_NEXT_CHUNK_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static ALTER_DDL_GUARD_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static CACHE_STAMP_PUBLISH_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static PROGRAM_STATEMENT_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static SEMANTIC_CACHE_CLEARED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static STATEMENT_GATE_BLOCKED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next semantic cache clear has emptied
/// the cache and released its lock
pub fn after_semantic_cache_cleared(hook: impl FnOnce() + 'static) {
    SEMANTIC_CACHE_CLEARED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn semantic_cache_cleared() {
    run_hook(&SEMANTIC_CACHE_CLEARED_HOOK);
}

/// Run once on this thread when its next statement finds the statement gate
/// held against it and is about to wait for it
pub fn on_statement_gate_blocked(hook: impl FnOnce() + 'static) {
    STATEMENT_GATE_BLOCKED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn statement_gate_blocked() {
    run_hook(&STATEMENT_GATE_BLOCKED_HOOK);
}

/// Run once on this thread when a statement of its next multi-statement
/// program has finished and the next has not started
pub fn after_program_statement(hook: impl FnOnce() + 'static) {
    PROGRAM_STATEMENT_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn program_statement_done() {
    run_hook(&PROGRAM_STATEMENT_HOOK);
}

/// Process-wide: scalar, IN and semi-join results served from their caches
static SUBQUERY_CACHE_HITS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Subquery results served from the scalar, IN and semi-join caches, so far
pub fn subquery_cache_hits() -> usize {
    SUBQUERY_CACHE_HITS.load(std::sync::atomic::Ordering::Relaxed)
}

thread_local! {
    static SUBQUERY_CACHE_HITS_HERE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The same count for this thread alone, which a test running beside
/// others in one process reads
pub fn subquery_cache_hits_here() -> usize {
    SUBQUERY_CACHE_HITS_HERE.with(std::cell::Cell::get)
}

pub(crate) fn subquery_cache_hit() {
    SUBQUERY_CACHE_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    SUBQUERY_CACHE_HITS_HERE.with(|hits| hits.set(hits.get() + 1));
}

/// Run once on this thread when its next semantic or subquery cache stamp
/// has read the publish epochs and has not yet checked the schema epoch again
pub fn after_cache_stamp_publish_read(hook: impl FnOnce() + 'static) {
    CACHE_STAMP_PUBLISH_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn cache_stamp_publish_read() {
    run_hook(&CACHE_STAMP_PUBLISH_HOOK);
}

/// Run once on this thread when its next ALTER TABLE is about to take the
/// DDL guard
pub fn before_alter_ddl_guard(hook: impl FnOnce() + 'static) {
    ALTER_DDL_GUARD_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn alter_ddl_guard_next() {
    run_hook(&ALTER_DDL_GUARD_HOOK);
}

thread_local! {
    static PREPARED_SCALAR_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static PREPARED_PLAN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
    static PREPARED_EXISTS_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next prepared EXISTS block is about to
/// read its table, by its probe or to build its keyed set
pub fn before_prepared_exists(hook: impl FnOnce() + 'static) {
    PREPARED_EXISTS_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

/// Run once on this thread when its next prepared statement has taken its
/// plan and has not yet opened the tables its subqueries read
pub fn after_prepared_plan_taken(hook: impl FnOnce() + 'static) {
    PREPARED_PLAN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn prepared_plan_taken() {
    run_hook(&PREPARED_PLAN_HOOK);
}

/// Process-wide: statements prepared for the prepared family
static PREPARED_SELECTS_BUILT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Process-wide: scalar subqueries run by a prepared statement
static PREPARED_SCALAR_RUNS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Process-wide: projections run by a prepared statement
static PREPARED_PROJECTION_RUNS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Statements prepared for the prepared family, so far
pub fn prepared_selects_built() -> usize {
    PREPARED_SELECTS_BUILT.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn prepared_select_built() {
    PREPARED_SELECTS_BUILT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    static PREPARED_SLOTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The value slots, parameters included, of the blocks this thread
/// prepared last, which every run's buffers hold
pub fn prepared_slot_count() -> usize {
    PREPARED_SLOTS.with(std::cell::Cell::get)
}

pub(crate) fn prepared_slots(count: usize) {
    PREPARED_SLOTS.with(|slots| slots.set(count));
}

thread_local! {
    static PREPARED_BLOCKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The blocks this thread prepared last, which every run opens and sets up
pub fn prepared_block_count() -> usize {
    PREPARED_BLOCKS.with(std::cell::Cell::get)
}

pub(crate) fn prepared_blocks(count: usize) {
    PREPARED_BLOCKS.with(|blocks| blocks.set(count));
}

thread_local! {
    static BLOCKS_BOUND: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The blocks this thread has bound so far, those a look at a bound form
/// prepares and drops again included
pub fn blocks_bound() -> usize {
    BLOCKS_BOUND.with(std::cell::Cell::get)
}

pub(crate) fn block_bound() {
    BLOCKS_BOUND.with(|bound| bound.set(bound.get() + 1));
}

/// Process-wide: prepared statements that read their rows in ORDER BY
/// order through an index or a top-k scan
static PREPARED_ORDERED_READS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Prepared statements that read their rows in order, so far
pub fn prepared_ordered_reads() -> usize {
    PREPARED_ORDERED_READS.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn prepared_ordered_read() {
    PREPARED_ORDERED_READS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Scalar subqueries run by a prepared statement, so far
pub fn prepared_scalar_runs() -> usize {
    PREPARED_SCALAR_RUNS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Run once on this thread when its next prepared scalar subquery is
/// about to read its table
pub fn before_prepared_scalar(hook: impl FnOnce() + 'static) {
    PREPARED_SCALAR_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn prepared_scalar_next() {
    PREPARED_SCALAR_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    run_hook(&PREPARED_SCALAR_HOOK);
}

/// Process-wide: rows a parallel filter's worker copies evaluated
static WORKER_ROWS_FILTERED: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Rows a parallel filter's worker copies evaluated, so far
pub fn worker_rows_filtered() -> usize {
    WORKER_ROWS_FILTERED.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn worker_row_filtered() {
    WORKER_ROWS_FILTERED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Process-wide: prepared EXISTS blocks probed, keyed sets built, keyed
/// set lookups, and statements whose rows a keyed set's keys named
static PREPARED_EXISTS: [std::sync::atomic::AtomicUsize; 4] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; 4];

/// Prepared EXISTS probes, keyed sets built and keyed set lookups, so far
pub fn prepared_exists_counts() -> (usize, usize, usize) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        PREPARED_EXISTS[0].load(Relaxed),
        PREPARED_EXISTS[1].load(Relaxed),
        PREPARED_EXISTS[2].load(Relaxed),
    )
}

/// Prepared statements whose rows a keyed set's keys named, so far
pub fn prepared_rows_narrowed() -> usize {
    PREPARED_EXISTS[3].load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn prepared_rows_narrowed_by_keys(left_out: bool) {
    prepared_strategy_ran(if left_out {
        PreparedStrategy::NarrowedOut
    } else {
        PreparedStrategy::NarrowedByKeys
    });
    PREPARED_EXISTS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn prepared_exists_probed() {
    prepared_strategy_ran(PreparedStrategy::Probe);
    PREPARED_EXISTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    run_hook(&PREPARED_EXISTS_HOOK);
}

pub(crate) fn prepared_exists_set_built() {
    PREPARED_EXISTS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    run_hook(&PREPARED_EXISTS_HOOK);
}

thread_local! {
    static LEFT_OUT_IDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Row id sets a NOT EXISTS or NOT IN read by the primary key collected
/// from its block's answer on this thread
pub fn left_out_ids_collections() -> usize {
    LEFT_OUT_IDS.with(std::cell::Cell::get)
}

pub(crate) fn left_out_ids_collected() {
    LEFT_OUT_IDS.with(|c| c.set(c.get() + 1));
}

pub(crate) fn prepared_exists_looked_up() {
    PREPARED_EXISTS[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Every way a prepared EXISTS, IN, ANY or ALL block answers. The
/// equivalence test fails for a variant no case of it reaches
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreparedStrategy {
    /// A scan of the block per call
    Probe,
    /// An uncorrelated EXISTS answered once per run
    Once,
    /// A correlated EXISTS's candidates grouped by key
    KeyedSet,
    /// An uncorrelated value block's members, read once per run
    MemberSet,
    /// A correlated IN block's members grouped by key
    KeyedMembers,
    /// The statement's rows read by an EXISTS or IN block's keys
    NarrowedByKeys,
    /// The statement's rows read by its primary keys a set leaves out
    NarrowedOut,
    /// A block that aggregates, its candidates fed to their groups per call
    Grouped,
    /// A correlated block that aggregates, its groups read by key once
    KeyedGroups,
    /// An uncorrelated block that aggregates, run once as a statement
    Statement,
    /// An uncorrelated block's members the statement's scan tests
    ScanTakesMembers,
    /// An uncorrelated block's members read before the rows of a source
    /// that is no table, its conjunct tested over them
    RowsTakeMembers,
    /// A block whose derived table reads an enclosing scope, run per call
    /// as a statement of its own
    BlockStatement,
}

impl PreparedStrategy {
    pub const ALL: [PreparedStrategy; 13] = [
        PreparedStrategy::Probe,
        PreparedStrategy::Once,
        PreparedStrategy::KeyedSet,
        PreparedStrategy::MemberSet,
        PreparedStrategy::KeyedMembers,
        PreparedStrategy::NarrowedByKeys,
        PreparedStrategy::NarrowedOut,
        PreparedStrategy::Grouped,
        PreparedStrategy::KeyedGroups,
        PreparedStrategy::Statement,
        PreparedStrategy::ScanTakesMembers,
        PreparedStrategy::RowsTakeMembers,
        PreparedStrategy::BlockStatement,
    ];
}

/// Process-wide: how often each prepared strategy answered
static PREPARED_STRATEGY_RUNS: [std::sync::atomic::AtomicUsize; 13] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; 13];

/// How often `strategy` answered, so far
pub fn prepared_strategy_runs(strategy: PreparedStrategy) -> usize {
    PREPARED_STRATEGY_RUNS[strategy as usize].load(std::sync::atomic::Ordering::Relaxed)
}

thread_local! {
    static PREPARED_STRATEGY_RUNS_HERE: [std::cell::Cell<usize>; 13] =
        const { [const { std::cell::Cell::new(0) }; 13] };
}

/// How often `strategy` answered on this thread, so far: a statement's
/// blocks answer on the thread running it, which no other test counts on
pub fn prepared_strategy_runs_here(strategy: PreparedStrategy) -> usize {
    PREPARED_STRATEGY_RUNS_HERE.with(|runs| runs[strategy as usize].get())
}

pub(crate) fn prepared_strategy_ran(strategy: PreparedStrategy) {
    PREPARED_STRATEGY_RUNS[strategy as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    PREPARED_STRATEGY_RUNS_HERE.with(|runs| {
        let run = &runs[strategy as usize];
        run.set(run.get() + 1);
    });
}

/// Every place a literal of a text is read as a hidden parameter of the
/// plan its texts share. The equivalence test fails for a variant no case
/// of it reaches
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SharedLiteral {
    /// A comparison of a column with the literal
    Comparison,
    /// A bound of a BETWEEN on a column
    Range,
    /// A member of an IN list on a column
    List,
}

impl SharedLiteral {
    pub const ALL: [SharedLiteral; 3] = [
        SharedLiteral::Comparison,
        SharedLiteral::Range,
        SharedLiteral::List,
    ];
}

/// Process-wide: how many literals each place shared
static SHARED_LITERALS: [std::sync::atomic::AtomicUsize; 3] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; 3];

pub fn shared_literals(place: SharedLiteral) -> usize {
    SHARED_LITERALS[place as usize].load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn literal_shared(place: SharedLiteral) {
    SHARED_LITERALS[place as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Process-wide: how many texts ran a plan shared by their literals
static SHARED_PLAN_RUNS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

pub fn shared_plan_runs() -> usize {
    SHARED_PLAN_RUNS.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn shared_plan_ran() {
    SHARED_PLAN_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Every site of an UPDATE, DELETE or INSERT whose subqueries run prepared.
/// The equivalence test fails for a variant no case of it reaches
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreparedDmlSite {
    /// An UPDATE's WHERE, asked of each row it writes
    UpdateWhere,
    /// An UPDATE's SET values
    UpdateSet,
    /// A DELETE's WHERE
    DeleteWhere,
    /// An INSERT's VALUES
    InsertValues,
    /// An INSERT's ON CONFLICT DO UPDATE, its SET values and its WHERE
    ConflictUpdate,
    /// The RETURNING of an INSERT, UPDATE or DELETE, for each row returned
    Returning,
}

impl PreparedDmlSite {
    pub const ALL: [PreparedDmlSite; 6] = [
        PreparedDmlSite::UpdateWhere,
        PreparedDmlSite::UpdateSet,
        PreparedDmlSite::DeleteWhere,
        PreparedDmlSite::InsertValues,
        PreparedDmlSite::ConflictUpdate,
        PreparedDmlSite::Returning,
    ];
}

/// Process-wide: how often each prepared DML site ran
static PREPARED_DML_SITE_RUNS: [std::sync::atomic::AtomicUsize; 6] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; 6];

static PREPARED_DML_BUILT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// UPDATE, DELETE and INSERT statements prepared, so far
pub fn prepared_dml_built() -> usize {
    PREPARED_DML_BUILT.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn prepared_dml_was_built() {
    PREPARED_DML_BUILT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// How often `site` ran, so far
pub fn prepared_dml_site_runs(site: PreparedDmlSite) -> usize {
    PREPARED_DML_SITE_RUNS[site as usize].load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn prepared_dml_site_ran(site: PreparedDmlSite) {
    PREPARED_DML_SITE_RUNS[site as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// How a prepared EXISTS block that may take a keyed set is made to answer:
/// 0 by the rule, 1 by its probe, 2 by its keyed set
static FORCED_EXISTS_STRATEGY: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Make every prepared EXISTS block that may take a keyed set take it
/// (`Some(true)`) or its probe (`Some(false)`); None restores the rule
pub fn force_exists_strategy(keyed: Option<bool>) {
    let value = match keyed {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    };
    FORCED_EXISTS_STRATEGY.store(value, std::sync::atomic::Ordering::Relaxed);
}

pub(crate) fn forced_exists_strategy() -> Option<bool> {
    match FORCED_EXISTS_STRATEGY.load(std::sync::atomic::Ordering::Relaxed) {
        1 => Some(false),
        2 => Some(true),
        _ => None,
    }
}

/// Projections run by a prepared statement, so far
pub fn prepared_projection_runs() -> usize {
    PREPARED_PROJECTION_RUNS.load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn prepared_projection_ran() {
    PREPARED_PROJECTION_RUNS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

thread_local! {
    /// Rows table-valued functions generated on this thread: a statement
    /// generates on the thread that runs it, so tests in parallel never meet
    static TVF_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Rows table-valued functions have generated on this thread, so far
pub fn tvf_rows() -> usize {
    TVF_ROWS.with(std::cell::Cell::get)
}

pub(crate) fn tvf_rows_generated(rows: usize) {
    TVF_ROWS.with(|count| count.set(count.get() + rows));
}

thread_local! {
    /// The part size a test sets for a join an aggregation reads as it is
    /// made on this thread, 0 for the engine's own, and the most joined rows
    /// it has held at once since the last reset, a row read alone one
    static JOIN_PART_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static JOIN_PART_LARGEST: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Parts of at most `rows` rows for each join an aggregation reads as it is
/// made on this thread; 0 restores the engine's own size
pub fn set_join_part_rows(rows: usize) {
    JOIN_PART_ROWS.with(|n| n.set(rows));
}

pub(crate) fn join_part_rows() -> Option<usize> {
    Some(JOIN_PART_ROWS.with(std::cell::Cell::get)).filter(|&rows| rows > 0)
}

/// The most joined rows an aggregation reading them as they are made has
/// held at once on this thread since the last reset
pub fn join_part_largest() -> usize {
    JOIN_PART_LARGEST.with(std::cell::Cell::get)
}

pub fn reset_join_part_largest() {
    JOIN_PART_LARGEST.with(|n| n.set(0));
}

pub(crate) fn join_part_held(rows: usize) {
    JOIN_PART_LARGEST.with(|n| n.set(n.get().max(rows)));
}

thread_local! {
    /// The part size a test sets for a scan an aggregation splits on this
    /// thread, 0 for the engine's own, and the most rows of such a scan it
    /// has held at once since the last reset
    static SCAN_PART_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static SCAN_PART_LARGEST: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Parts of at most `rows` rows for each scan an aggregation splits on this
/// thread; 0 restores the engine's own size
pub fn set_scan_part_rows(rows: usize) {
    SCAN_PART_ROWS.with(|n| n.set(rows));
}

pub(crate) fn scan_part_rows() -> Option<usize> {
    Some(SCAN_PART_ROWS.with(std::cell::Cell::get)).filter(|&rows| rows > 0)
}

/// The most rows of a scan an aggregation splitting it has held at once on
/// this thread since the last reset
pub fn scan_part_largest() -> usize {
    SCAN_PART_LARGEST.with(std::cell::Cell::get)
}

pub fn reset_scan_part_largest() {
    SCAN_PART_LARGEST.with(|n| n.set(0));
}

pub(crate) fn scan_part_held(rows: usize) {
    SCAN_PART_LARGEST.with(|n| n.set(n.get().max(rows)));
}

thread_local! {
    /// The rows a scan split in parts on this thread last kept room for
    static SCAN_PART_RESERVED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The rows of room the last scan an aggregation split in parts on this
/// thread kept in its buffers when it ended
pub fn scan_part_reserved_rows() -> usize {
    SCAN_PART_RESERVED.with(std::cell::Cell::get)
}

pub(crate) fn scan_part_reserved(rows: usize) {
    SCAN_PART_RESERVED.with(|n| n.set(rows));
}

thread_local! {
    /// The parallel hash join probes made on this thread in fewer chunks
    /// than the threads could take, since the last reset
    static JOIN_PROBES_NARROW: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The parallel hash join probes made on this thread since the last reset
/// whose probe rows were cut into fewer chunks than the threads could take
pub fn join_probes_narrow() -> usize {
    JOIN_PROBES_NARROW.with(std::cell::Cell::get)
}

pub fn reset_join_probes_narrow() {
    JOIN_PROBES_NARROW.with(|n| n.set(0));
}

pub(crate) fn join_probe_chunks(rows: usize, chunk_rows: usize, threads: usize) {
    let even = rows.div_ceil(threads.max(1)).max(1);
    if rows.div_ceil(chunk_rows) < rows.div_ceil(even) {
        JOIN_PROBES_NARROW.with(|n| n.set(n.get() + 1));
    }
}

/// A mechanism of the general SELECT path that the prepared family no
/// longer reaches
#[derive(Clone, Copy, Debug)]
pub enum GeneralPath {
    /// A constant the pushdown evaluates itself
    PushdownConstant,
    /// The projection's programs for computed columns
    ProjectionEvaluator,
    /// The sort's programs for ORDER BY keys no column holds
    OrderByEvaluator,
}

/// Process-wide: how often each general path mechanism ran
static GENERAL_PATH_HITS: [std::sync::atomic::AtomicUsize; 3] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; 3];

/// How often `path` ran, so far
pub fn general_path_hits(path: GeneralPath) -> usize {
    GENERAL_PATH_HITS[path as usize].load(std::sync::atomic::Ordering::Relaxed)
}

pub(crate) fn general_path_reached(path: GeneralPath) {
    GENERAL_PATH_HITS[path as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// How often any general path mechanism ran, so far
pub fn general_path_total() -> usize {
    GENERAL_PATH_HITS
        .iter()
        .map(|hits| hits.load(std::sync::atomic::Ordering::Relaxed))
        .sum()
}

/// Run once on this thread when its next join plan has taken an inner
/// index from its planning handle, before the join opens a table to run on
pub fn after_join_index_chosen(hook: impl FnOnce() + 'static) {
    JOIN_INDEX_CHOSEN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn join_index_chosen() {
    run_hook(&JOIN_INDEX_CHOSEN_HOOK);
}

/// Run once on this thread when its next streaming index join has joined
/// one outer chunk and is about to fetch the next one
pub fn before_join_next_chunk(hook: impl FnOnce() + 'static) {
    JOIN_NEXT_CHUNK_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn join_next_chunk() {
    run_hook(&JOIN_NEXT_CHUNK_HOOK);
}

/// Run once on this thread when its next foreign key check is about to
/// open a child table, its key positions already taken
pub fn before_fk_child_probe(hook: impl FnOnce() + 'static) {
    FK_CHILD_PROBE_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn fk_child_probe_next() {
    run_hook(&FK_CHILD_PROBE_HOOK);
}

/// Run once on this thread when its next check of a child row's parent is
/// about to hold the parent key
pub fn before_fk_parent_hold(hook: impl FnOnce() + 'static) {
    FK_PARENT_HOLD_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn fk_parent_hold_next() {
    run_hook(&FK_PARENT_HOLD_HOOK);
}

/// Run once on this thread when its next TRUNCATE found no row that
/// references the table and has not begun to take the rows away
pub fn after_truncate_checked(hook: impl FnOnce() + 'static) {
    TRUNCATE_CHECKED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn truncate_checked() {
    run_hook(&TRUNCATE_CHECKED_HOOK);
}

thread_local! {
    static STATEMENT_VIEW_TAKEN_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next statement has taken its view and
/// has not yet read through it
pub fn after_statement_view_taken(hook: impl FnOnce() + 'static) {
    STATEMENT_VIEW_TAKEN_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn statement_view_taken() {
    STATEMENT_VIEWS_TAKEN.with(|n| n.set(n.get() + 1));
    run_hook(&STATEMENT_VIEW_TAKEN_HOOK);
}

thread_local! {
    static STATEMENT_VIEWS_TAKEN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static ROW_COUNTS_READ_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next statement is about to read the
/// subqueries of its LIMIT and OFFSET
pub fn before_row_counts_read(hook: impl FnOnce() + 'static) {
    ROW_COUNTS_READ_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn row_counts_read() {
    run_hook(&ROW_COUNTS_READ_HOOK);
}

/// Statement views the executor took on this thread so far
pub fn statement_views_taken() -> usize {
    STATEMENT_VIEWS_TAKEN.with(|n| n.get())
}

thread_local! {
    static JOIN_VIEW_KEY_SCANS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

pub(crate) fn join_view_keys_scanned() {
    JOIN_VIEW_KEY_SCANS.with(|n| n.set(n.get() + 1));
}

/// Index joins on this thread that read their inner keys by a scan
pub fn join_view_key_scans() -> usize {
    JOIN_VIEW_KEY_SCANS.with(|n| n.get())
}

thread_local! {
    static SELECT_TABLE_OPENED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next table scan SELECT has opened its
/// table and has not yet read a row
pub fn after_select_table_opened(hook: impl FnOnce() + 'static) {
    SELECT_TABLE_OPENED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn select_table_opened() {
    let hook = SELECT_TABLE_OPENED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static COMPILE_SCHEMA_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next PK fast path compile has taken
/// the schema it resolves positions from
pub fn after_compile_schema_read(hook: impl FnOnce() + 'static) {
    COMPILE_SCHEMA_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

thread_local! {
    static PK_LOOKUP_RESOLVED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next planned key read has passed its
/// checks and has not yet read the row
pub fn after_pk_lookup_resolved(hook: impl FnOnce() + 'static) {
    PK_LOOKUP_RESOLVED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn pk_lookup_resolved() {
    run_hook(&PK_LOOKUP_RESOLVED_HOOK);
}

pub(crate) fn compile_schema_read() {
    let hook = COMPILE_SCHEMA_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static JOIN_INNER_OPENED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next index join has opened its inner
/// table and has not yet looked at its compiled residual program
pub fn after_join_inner_opened(hook: impl FnOnce() + 'static) {
    JOIN_INNER_OPENED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn join_inner_opened() {
    let hook = JOIN_INNER_OPENED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static DML_TABLE_OPENED_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next INSERT, UPDATE or DELETE has
/// opened its table and has not yet resolved a column position
pub fn after_dml_table_opened(hook: impl FnOnce() + 'static) {
    DML_TABLE_OPENED_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn dml_table_opened() {
    let hook = DML_TABLE_OPENED_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static UPDATE_BY_ROW_IDS_HOOK: HookSlot = RefCell::new(None);
}

/// Run once on this thread after the executor has chosen the row IDs to update.
pub fn before_update_by_row_ids(hook: impl FnOnce() + 'static) {
    UPDATE_BY_ROW_IDS_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn updating_by_row_ids() {
    run_hook(&UPDATE_BY_ROW_IDS_HOOK);
}

thread_local! {
    static INSERT_AUTOCOMMIT_HOOK: HookSlot = RefCell::new(None);
}

/// Run once on this thread when its next autocommit upsert (ON CONFLICT,
/// ON DUPLICATE KEY UPDATE) has written its rows and is about to commit
/// them
pub fn before_insert_autocommit(hook: impl FnOnce() + 'static) {
    INSERT_AUTOCOMMIT_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn insert_autocommitting() {
    run_hook(&INSERT_AUTOCOMMIT_HOOK);
}

thread_local! {
    static COMPILED_EPOCH_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next held plan or compiled PK update or
/// delete has passed its validity check and has not yet opened its table
pub fn after_compiled_epoch_checked(hook: impl FnOnce() + 'static) {
    COMPILED_EPOCH_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn compiled_epoch_checked() {
    let hook = COMPILED_EPOCH_HOOK.with(|slot| slot.borrow_mut().take());
    if let Some(hook) = hook {
        hook();
    }
}

thread_local! {
    static KEPT_MEMBER_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static INNER_FETCH_FILTERS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static BOUND_SIDE_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static INNER_TABLE_READS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static MIN_MAX_INDEX_ANSWERS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// MIN and MAX aggregates this thread answered from an index's bound, so far
pub fn min_max_index_answers() -> usize {
    MIN_MAX_INDEX_ANSWERS.with(std::cell::Cell::get)
}

pub(crate) fn min_max_index_answered() {
    MIN_MAX_INDEX_ANSWERS.with(|n| n.set(n.get() + 1));
}

/// Semi-join sets and anti-joins this thread built by reading the inner
/// table of an EXISTS whole, so far
pub fn inner_table_reads() -> usize {
    INNER_TABLE_READS.with(std::cell::Cell::get)
}

pub(crate) fn inner_table_read_whole() {
    INNER_TABLE_READS.with(|n| n.set(n.get() + 1));
}

thread_local! {
    static JOIN_SIDE_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next join with prepared side
/// conditions is about to open a side's table
pub fn before_join_side_opened(hook: impl FnOnce() + 'static) {
    JOIN_SIDE_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn join_side_opening() {
    run_hook(&JOIN_SIDE_HOOK);
}

thread_local! {
    static GROUPED_TABLE_HOOK: RefCell<Option<Box<dyn FnOnce()>>> = RefCell::new(None);
}

/// Run once on this thread when its next grouped statement with prepared
/// blocks has opened their tables and is about to open its own
pub fn before_grouped_table_opened(hook: impl FnOnce() + 'static) {
    GROUPED_TABLE_HOOK.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
}

pub(crate) fn grouped_table_opening() {
    run_hook(&GROUPED_TABLE_HOOK);
}

/// Join side reads that stream their rows through a prepared WHERE
pub fn bound_side_reads() -> usize {
    BOUND_SIDE_READS.with(std::cell::Cell::get)
}

pub(crate) fn bound_side_read() {
    BOUND_SIDE_READS.with(|n| n.set(n.get() + 1));
}

/// Index joins on this thread whose inner fetch took the WHERE's
/// conditions on the inner table, so far
pub fn inner_fetch_filters() -> usize {
    INNER_FETCH_FILTERS.with(std::cell::Cell::get)
}

pub(crate) fn inner_fetch_filtered() {
    INNER_FETCH_FILTERS.with(|n| n.set(n.get() + 1));
}

/// Calls this thread made to an uncorrelated block for a member test, so far
pub fn kept_member_calls() -> usize {
    KEPT_MEMBER_CALLS.with(std::cell::Cell::get)
}

pub(crate) fn kept_member_called() {
    KEPT_MEMBER_CALLS.with(|n| n.set(n.get() + 1));
}

thread_local! {
    static SMALL_OUTER_JOINS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static JOIN_SIDE_RUNS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static JOIN_ORDERS_DECIDED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static JOIN_ORDER_RUNS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static JOIN_ORDER_KEYS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static STREAMING_JOINS_STREAMED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static INDEX_JOIN_OUTER_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static LIMIT_HASH_LEFT_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static LIMIT_HASH_BUILD_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static LIMIT_HASH_KEYS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Key pairs this thread's streaming LIMIT joins built their hash tables
/// on, so far
pub fn limit_hash_keys() -> usize {
    LIMIT_HASH_KEYS.with(std::cell::Cell::get)
}

pub(crate) fn limit_hash_keyed(keys: usize) {
    LIMIT_HASH_KEYS.with(|n| n.set(n.get() + keys));
}

thread_local! {
    static PARALLEL_JOIN_ROWS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static PARALLEL_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Rows the parallel hash joins this thread ran made, so far
pub fn parallel_join_rows() -> usize {
    PARALLEL_JOIN_ROWS.with(std::cell::Cell::get)
}

pub(crate) fn parallel_join_made(rows: usize) {
    PARALLEL_JOIN_ROWS.with(|n| n.set(n.get() + rows));
}

/// Probes this thread's hash joins spread across threads, so far
pub fn parallel_probes() -> usize {
    PARALLEL_PROBES.with(std::cell::Cell::get)
}

#[cfg(feature = "parallel")]
pub(crate) fn parallel_probed() {
    PARALLEL_PROBES.with(|n| n.set(n.get() + 1));
}

/// Rows this thread's streaming LIMIT joins built their hash tables on, so far
pub fn limit_hash_build_rows() -> usize {
    LIMIT_HASH_BUILD_ROWS.with(std::cell::Cell::get)
}

pub(crate) fn limit_hash_build_read(rows: usize) {
    LIMIT_HASH_BUILD_ROWS.with(|n| n.set(n.get() + rows));
}

/// Streaming LIMIT joins this thread ran that built their hash table on
/// the left side, so far
pub fn limit_hash_left_builds() -> usize {
    LIMIT_HASH_LEFT_BUILDS.with(std::cell::Cell::get)
}

pub(crate) fn limit_hash_built(left: bool) {
    if left {
        LIMIT_HASH_LEFT_BUILDS.with(|n| n.set(n.get() + 1));
    }
}

/// Outer rows this thread's streaming index joins read, so far
pub fn index_join_outer_rows() -> usize {
    INDEX_JOIN_OUTER_ROWS.with(std::cell::Cell::get)
}

pub(crate) fn index_join_outer_row() {
    INDEX_JOIN_OUTER_ROWS.with(|n| n.set(n.get() + 1));
}

/// Joins this thread ran by a table's candidates for a small outer side
pub fn small_outer_joins() -> usize {
    SMALL_OUTER_JOINS.with(std::cell::Cell::get)
}

pub(crate) fn small_outer_joined() {
    SMALL_OUTER_JOINS.with(|n| n.set(n.get() + 1));
}

/// Join orders this thread decided, and runs it took in a reordered one, so far
pub fn join_orders() -> (usize, usize) {
    (
        JOIN_ORDERS_DECIDED.with(std::cell::Cell::get),
        JOIN_ORDER_RUNS.with(std::cell::Cell::get),
    )
}

/// Join order keys this thread collected, each for a decision made, so far
pub fn join_order_keys() -> usize {
    JOIN_ORDER_KEYS.with(std::cell::Cell::get)
}

pub(crate) fn join_order_key_collected() {
    JOIN_ORDER_KEYS.with(|n| n.set(n.get() + 1));
}

pub(crate) fn join_order_decided() {
    JOIN_ORDERS_DECIDED.with(|n| n.set(n.get() + 1));
}

pub(crate) fn join_order_ran() {
    JOIN_ORDER_RUNS.with(|n| n.set(n.get() + 1));
}

/// Sides this thread's two-table joins executed, so far
pub fn join_side_runs() -> usize {
    JOIN_SIDE_RUNS.with(std::cell::Cell::get)
}

pub(crate) fn join_side_ran() {
    JOIN_SIDE_RUNS.with(|n| n.set(n.get() + 1));
}

/// Streaming LIMIT joins this thread ran as they stream, without leaving
/// for the standard join, so far
pub fn streaming_joins_streamed() -> usize {
    STREAMING_JOINS_STREAMED.with(std::cell::Cell::get)
}

pub(crate) fn streaming_join_streamed() {
    STREAMING_JOINS_STREAMED.with(|n| n.set(n.get() + 1));
}

pub(crate) fn reset_executor() {
    KEY_READS_OFF.with(|off| off.set(false));
    ANALYZE_ROWS_COLLECTED_HOOK.with(|slot| *slot.borrow_mut() = None);
    AS_OF_RESOLVING_HOOK.with(|slot| *slot.borrow_mut() = None);
    HISTORY_MERGE_HOOK.with(|slot| *slot.borrow_mut() = None);
    SELECT_TABLE_OPENED_HOOK.with(|slot| *slot.borrow_mut() = None);
    FK_CHILD_PROBE_HOOK.with(|slot| *slot.borrow_mut() = None);
    FK_PARENT_HOLD_HOOK.with(|slot| *slot.borrow_mut() = None);
    TRUNCATE_CHECKED_HOOK.with(|slot| *slot.borrow_mut() = None);
    JOIN_INDEX_CHOSEN_HOOK.with(|slot| *slot.borrow_mut() = None);
    JOIN_NEXT_CHUNK_HOOK.with(|slot| *slot.borrow_mut() = None);
    ALTER_DDL_GUARD_HOOK.with(|slot| *slot.borrow_mut() = None);
    JOIN_INNER_OPENED_HOOK.with(|slot| *slot.borrow_mut() = None);
    UPDATE_BY_ROW_IDS_HOOK.with(|slot| *slot.borrow_mut() = None);
    INSERT_AUTOCOMMIT_HOOK.with(|slot| *slot.borrow_mut() = None);
}
