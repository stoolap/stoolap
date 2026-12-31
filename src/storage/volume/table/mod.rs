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

//! SegmentedTable: wraps an MVCCTable (hot buffer) with immutable segments.
//!
//! Write operations delegate to the inner MVCCTable unchanged.
//! Read operations merge results from segments + hot buffer.
//! Aggregation pushdowns use pre-computed segment stats when possible.
//!
//! Key design: volume rows do NOT live in normal MVCC secondary indexes.
//! Hot indexes only cover hot rows. Cold data has its own immutable access
//! path via segment zone maps, binary search, dictionary pre-filters, and
//! (future) segment sidecars.
//!
//! This is the Table trait implementation that makes the executor unaware
//! of whether data lives in memory or frozen segments.

mod aggregates;
mod column_aggregates;
mod estimate;
mod first_past;
mod grouped;
mod indexes;
mod lookup;
mod operations;
mod ordered;
mod reach;
mod scan;
#[cfg(test)]
mod tests;
mod top_k;
mod visibility;
mod write;

pub(crate) use estimate::{sealed_equal_count, sealed_view, SealedView, SEALED_PROBES};

use aggregates::{
    accumulate_columnar, compare_f64, compare_i64, row_groups, runs_from_stats,
    typed_aggregates_answer, walk_column, BucketGroups, ColdInput, FixedGroup, GroupColumn,
    GroupOf, IntegerGroups, ManyGroups, RichInputs, ShownRows, TextGroups, VolumeInputs,
};
use indexes::{UniqueDecision, UniqueKey};
use reach::{
    positions_of, side_error, side_read_failed, start_walk, HotDecides, KeyRange, PrunedReach,
    ReachAsks, SideAdmission, SideDecision, VolumeReach, WalkVolume, SIDE_SCAN_SHARE,
};
use scan::{before_any_failure, ROW_COUNT_TRIES};
use visibility::{shown_count, ChargedPositions, ShownPositions};

use std::sync::Arc;

use crate::common::deadline::{Deadline, DeadlineSite, CHARGE_BEAT};
use crate::common::names::eq_names;
use crate::common::{CompactArc, I64Set};
use crate::common::{KeyMap, KeySet};

use crate::core::value::compare_floats;
use crate::core::{
    DataType, IndexType, Result, Row, RowVec, Schema, SumAccumulator, Value, ValueMap, ValueSet,
};
use crate::expr::argument::{ArgumentProgram, ArgumentRun, ExpressionBatch};
use crate::functions::aggregate::{CompiledAggregate, GroupedAggregates};
use crate::storage::expression::{passes, ComputedConditionExpr, Expression};
use crate::storage::index::id_list::GroupIds;
use crate::storage::mvcc::commit_log::ReadPoint;
use crate::storage::mvcc::engine::history_refused;
use crate::storage::mvcc::index_plan::{self, IndexPlan};
use crate::storage::mvcc::registry::{CommitCut, StatementView};
use crate::storage::mvcc::txn_gate::{Admission, GateRef, TxnGate};
use crate::storage::mvcc::version_store::{
    aggregate_bucketed_row, aggregate_row, column_calls, grouped_aggregates, plain_columns,
    AggregateCall, AggregateInput, AggregateOp, ExpressionCalls, GroupBy, LayoutToken, PlainCalls,
    RowCalls, EVERY_WRITE,
};
use crate::storage::scan_path::ProofPath;
use crate::storage::traits::table::{KeyPast, NewKey, ScanAccess};
use crate::storage::traits::{
    row_setter, CapturedGroups, ColdChange, FoundVersions, Index, IndexJudge, InsertCheck,
    PlannedUpdate, QueryResult, RowSetter, Scanner, SetRow, Table, VersionMark,
};

use super::column::ZoneMap;
use super::hidden_rows::{HiddenRows, ShownWindow};
use super::manifest::{Pending, SegmentManager, TombstoneSet};
use super::row_ids::{GroupRowIds, RowIds};
use super::scanner::{zone_rules_out, RowVecScanner, VolumeScanner};
use super::side_index::{resolve, ByteRange, Capability, Domain, KeyKind, Resolved, SideIndexDef};
use super::writer::FrozenVolume;
use super::{column, manifest, scanner, secondary, side_index, writer};

/// Times a statement releases the seal fence to read cold volumes a seal,
/// compaction or eviction left unread before it gives up
pub(crate) const COLD_READ_RETRIES: usize = 3;

/// A table backed by immutable segments (historical) + an MVCCTable (hot buffer).
///
/// The executor sees a single Table interface. Reads merge across all sources.
/// Writes go exclusively to the hot buffer (MVCCTable).
///
/// Visibility: cold segment rows are skipped via per-volume skip sets built
/// from hot row_ids and tombstones. Newer volumes shadow older ones.
///
/// Normal secondary indexes exist only for hot rows. Volume rows are never
/// inserted into hot indexes. Constraint checks (PK/UNIQUE) against cold data
/// use segment metadata (zone maps, sorted columns, dictionary pre-filters).
pub struct SegmentedTable {
    /// The hot buffer (current in-memory MVCC table for writes)
    hot: Box<dyn Table>,
    /// Segment manager (shared, engine-owned): segments, tombstones, manifest
    segment_mgr: Arc<SegmentManager>,
    /// The commits a snapshot transaction reads, taken as it began: a
    /// tombstone or a born volume counts only when the cut sees its commit.
    /// None for a read committed handle
    snapshot: Option<CommitCut>,
    /// The statement view this handle's reads are held to, the same one its
    /// hot table reads through: a tombstone counts only when it sees the commit
    view: Option<StatementView>,
    schema_generation: u64,
    /// The transaction's gate, which admits each statement once for both
    /// layers; the hot table it owns has none
    gate: Option<GateRef>,
    /// The write order the transaction's pending tombstones are read at, the
    /// one its hot table reads the transaction's rows at
    cut: i64,
    /// Whether the table holds another's history, which no statement writes
    history: bool,
}

impl SegmentedTable {
    /// Create a segmented table from a hot buffer and a segment manager.
    pub fn new(hot: Box<dyn Table>, segment_mgr: Arc<SegmentManager>) -> Self {
        let schema_generation = segment_mgr.schema_generation();
        Self::from_captured_schema(hot, segment_mgr, None, schema_generation)
    }

    /// Create a segmented table read by a snapshot whose commits are `cut`
    pub fn with_snapshot(
        hot: Box<dyn Table>,
        segment_mgr: Arc<SegmentManager>,
        cut: CommitCut,
    ) -> Self {
        let schema_generation = segment_mgr.schema_generation();
        Self::from_captured_schema(hot, segment_mgr, Some(cut), schema_generation)
    }

    pub(crate) fn from_captured_schema(
        hot: Box<dyn Table>,
        segment_mgr: Arc<SegmentManager>,
        snapshot: Option<CommitCut>,
        schema_generation: u64,
    ) -> Self {
        Self {
            hot,
            segment_mgr,
            snapshot,
            view: None,
            schema_generation,
            gate: None,
            cut: EVERY_WRITE,
            history: false,
        }
    }

    /// The table admits its statements through `gate`
    pub(crate) fn with_txn_gate(mut self, gate: Option<GateRef>) -> Self {
        self.gate = gate;
        self
    }

    /// The table is a history table when `history`: every write is refused
    pub(crate) fn with_history(mut self, history: bool) -> Self {
        self.history = history;
        self
    }

    /// Admits a statement that writes, through the transaction's gate
    fn admit_write(&self) -> Result<Option<Admission>> {
        if self.history {
            let name = &self.hot.schema().table_name_lower;
            return Err(history_refused(name, "a write"));
        }
        TxnGate::admit_for(&self.gate)
    }

    /// The table's cold reads see `view`, which its hot table reads through
    pub(crate) fn with_view(mut self, view: Option<StatementView>) -> Self {
        self.view = view;
        self
    }

    /// The table reads the transaction's pending tombstones as they stood at
    /// the write order `cut`, as its hot table reads the transaction's rows
    pub(crate) fn with_cut(mut self, cut: i64) -> Self {
        self.cut = cut;
        self
    }

    /// The transaction's pending tombstones this table's reads see
    fn pending(&self) -> Pending {
        Pending {
            txn_id: self.txn_id(),
            cut: self.cut,
        }
    }

    /// Whether this handle may see older rows than the newest committed
    /// ones: under a snapshot or a statement view
    #[inline]
    fn reads_back_in_time(&self) -> bool {
        self.snapshot.is_some() || self.view.is_some()
    }

    /// Create a segmented table with no segments (equivalent to plain MVCCTable).
    #[cfg(test)]
    pub fn hot_only(hot: Box<dyn Table>) -> Self {
        Self {
            segment_mgr: Arc::new(SegmentManager::new("", None)),
            hot,
            snapshot: None,
            view: None,
            schema_generation: 0,
            gate: None,
            cut: EVERY_WRITE,
            history: false,
        }
    }

    /// Get the schema default for a column, or typed NULL if no default.
    #[inline]
    fn column_default(&self, col_idx: usize) -> Value {
        Self::schema_column_default(self.hot.schema(), col_idx)
    }

    fn schema_column_default(schema: &Schema, col_idx: usize) -> Value {
        if col_idx < schema.columns.len() {
            crate::storage::mvcc::table::absent_cell(&schema.columns[col_idx])
        } else {
            Value::Null(crate::core::DataType::Null)
        }
    }

    /// Get the number of frozen segments.
    #[cfg(test)]
    pub fn segment_count(&self) -> usize {
        self.segment_mgr.segment_count()
    }

    /// Get the segment manager.
    pub fn segment_manager(&self) -> &Arc<SegmentManager> {
        &self.segment_mgr
    }
}
