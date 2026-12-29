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

//! MVCC Transaction implementation
//!
//! Provides transaction semantics with two-phase commit protocol.
//!

use crate::common::KeyMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use crate::core::{Error, IsolationLevel, Result, RowVec, Schema, SchemaColumn};
use crate::storage::mvcc::commit_log::ReadPoint;
use crate::storage::mvcc::persistence::DDL_TXN_ID;
use crate::storage::mvcc::registry::{ReaderAdmission, StatementView};
use crate::storage::mvcc::txn_gate::{GateRef, TxnGate};
use crate::storage::mvcc::version_store::{TxnTableStore, VersionStore};
use crate::storage::mvcc::TransactionRegistry;
use crate::storage::traits::transaction::{StatementAccess, TableUse};
use crate::storage::traits::{NewIndex, Table, Transaction};
use smallvec::SmallVec;

/// A table change of the transaction; the changes are undone in reverse order
#[derive(Debug, Clone)]
enum TableChange {
    /// The creation of a table, found by it whatever its name
    Created(u64),
    /// A dropped table's name, schema and creation, which a restore gives
    /// back, and whether this transaction created it, so a restore is logged
    /// with the creating record
    Dropped {
        name: String,
        schema: Box<Schema>,
        creation: u64,
        created_here: bool,
    },
}

/// State captured when a savepoint is created.
#[derive(Debug, Clone, Copy)]
struct SavepointState {
    /// Timestamp for rolling back DML changes
    timestamp: i64,
    /// Number of table changes made before the savepoint
    table_changes: usize,
}

/// MVCC Transaction state
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransactionState {
    /// Transaction is active and can perform operations
    Active,
    /// Transaction is being committed (two-phase commit)
    Committing,
    /// Transaction has been committed
    Committed,
    /// Transaction has been rolled back
    RolledBack,
}

/// MVCC Transaction implementation
pub struct MvccTransaction {
    /// Transaction ID
    id: i64,
    /// Transaction state
    state: TransactionState,
    /// Tables accessed in this transaction
    tables: KeyMap<String, Box<dyn Table>>,
    /// Transaction-specific isolation level (if different from engine default)
    isolation_level: Option<IsolationLevel>,
    /// Reference to the transaction registry
    registry: Arc<TransactionRegistry>,
    /// Begin sequence number (for snapshot isolation)
    begin_seq: i64,
    /// Fast path cache for single table operations
    last_table_name: Option<String>,
    /// Engine reference for table operations (will be set by Engine)
    engine_operations: Option<Arc<dyn TransactionEngineOperations>>,
    /// Savepoints in creation order; the same name may appear more than once
    savepoints: Vec<(String, SavepointState)>,
    /// Tables created and dropped in this transaction, in order
    table_changes: Vec<TableChange>,
    /// The write gate the handles handed out admit through, made by the
    /// first of them
    gate: OnceLock<GateRef>,
    /// Set once the gate is made, so an executor-only transaction checks
    /// one flag rather than the gate
    handed_out: AtomicBool,
}

/// The refusal of a finish or savepoint rollback inside one of the
/// transaction's own statements, whose end its wait would never see
pub(crate) fn inside_own_statement() -> Error {
    Error::InvalidArgument(
        "a transaction cannot finish or roll back to a savepoint inside one of its own statements"
            .to_string(),
    )
}

/// A transaction's writes on a system-versioned table and its history target,
/// bound once the transaction has the versioning turn.
pub struct VersionedWrite {
    pub(crate) source: Arc<TxnTableStore>,
    pub(crate) column: usize,
    pub(crate) history_name: String,
}

/// Operations that require engine access
///
/// This trait allows the transaction to call back into the engine
/// without creating circular dependencies.
pub trait TransactionEngineOperations: Send + Sync {
    /// Whether the engine is still open; a closed one drops what it is handed
    fn is_open(&self) -> bool;

    /// Get a table by name, initializing transaction-local version store;
    /// a handle given a `gate` admits its statements through it, and one
    /// given a `view` reads through it. A read the transaction cannot write
    /// beside, as `table_use` says, initializes none when it holds none
    fn get_table_for_transaction(
        &self,
        txn_id: i64,
        table_name: &str,
        gate: Option<&GateRef>,
        view: Option<StatementView>,
        table_use: TableUse,
    ) -> Result<Box<dyn Table>>;

    /// Create a new table with `indexes`, reachable only once they are built,
    /// its WAL record committed with transaction `txn_id` or, under
    /// DDL_TXN_ID, on its own; `creation` is the table's creation, 0 for none
    fn create_table(
        &self,
        name: &str,
        schema: Schema,
        indexes: &[NewIndex],
        txn_id: i64,
        creation: u64,
    ) -> Result<Box<dyn Table>>;

    /// Drop a table for transaction `txn_id`, whose store over it goes with it
    fn drop_table(&self, txn_id: i64, name: &str) -> Result<()>;

    /// A creation no table has yet, for a table a transaction creates
    fn new_creation(&self) -> u64;

    /// The creation of the table named `name`, 0 for none or no table
    fn table_creation(&self, name: &str) -> u64;

    /// Drops the table made with `creation`, under whatever name it has
    /// now, and transaction `txn_id`'s store over it; none left is not an error
    fn drop_created(&self, txn_id: i64, creation: u64) -> Result<()>;

    /// The guard a DDL statement holds, so an undo of table changes runs
    /// as one: no other DDL lands between its catalog, store and log steps
    fn ddl_guard(&self) -> parking_lot::ReentrantMutexGuard<'_, ()>;

    /// List all tables
    fn list_tables(&self) -> Result<Vec<String>>;

    /// Rename a table
    fn rename_table(&self, old_name: &str, new_name: &str) -> Result<()>;

    /// Rollback table changes
    fn rollback_table(&self, txn_id: i64, table: &dyn Table);

    /// Record commit in WAL
    fn record_commit(&self, txn_id: i64) -> Result<()>;

    /// Record rollback in WAL
    fn record_rollback(&self, txn_id: i64) -> Result<()>;

    /// Check if transaction has any pending DML changes (without allocating)
    fn has_pending_dml_changes(&self, txn_id: i64) -> bool;

    fn versioned_writes(&self, _txn_id: i64) -> SmallVec<[VersionedWrite; 2]> {
        SmallVec::new()
    }

    fn bind_versioned_writes(
        &self,
        _txn_id: i64,
        _writes: &[VersionedWrite],
    ) -> Result<SmallVec<[Arc<VersionStore>; 2]>> {
        Ok(SmallVec::new())
    }

    fn stage_versioned_writes(
        &self,
        _txn_id: i64,
        _writes: &[VersionedWrite],
        _histories: &[Arc<VersionStore>],
        _stamp: chrono::DateTime<chrono::Utc>,
    ) -> Result<()> {
        Ok(())
    }

    /// Commit all tables for a transaction at once (includes WAL recording).
    ///
    /// Returns `(any_committed, optional_error)`:
    /// - `(false, None)`: no tables had changes, nothing to do
    /// - `(true, None)`: all tables committed successfully
    /// - `(true, Some(e))`: partial commit - some tables committed before error
    /// - `(false, Some(e))`: error before any table committed
    ///
    /// Callers MUST complete_commit if any_committed is true, even on error,
    /// to avoid orphaning already-committed rows.
    ///
    /// With `handed_out`, handles that may outlive the transaction keep
    /// its entry for the finish or rollback that follows.
    fn commit_all_tables(
        &self,
        txn_id: i64,
        handed_out: bool,
    ) -> (bool, Option<crate::core::Error>);

    /// Rollback all tables for a transaction at once
    /// This cleans up the transaction's entries in txn_version_stores;
    /// with `handed_out`, the rows and claims of its stores go now
    fn rollback_all_tables(&self, txn_id: i64, handed_out: bool);

    /// Lets the stores of a transaction with handles handed out go once its
    /// outcome is settled, with the claims of a table it did not write
    fn finish_all_tables(&self, txn_id: i64);

    /// Makes the transaction's pending cold tombstones visible under its
    /// commit sequence, once its commit marker is durable; a commit whose
    /// marker fails discards them instead, so the rows they name stay visible
    fn publish_pending_tombstones(&self, txn_id: i64, commit_seq: u64) {
        let _ = (txn_id, commit_seq);
    }

    /// Drops the transaction's pending cold tombstones after its commit
    /// marker failed
    fn discard_pending_tombstones(&self, txn_id: i64) {
        let _ = txn_id;
    }

    /// Lets go of the referenced keys the transaction holds, once its
    /// outcome is visible or undone
    fn release_keys(&self, txn_id: i64) {
        let _ = txn_id;
    }

    /// Ends the transaction's table creations, once its marker is written
    /// or its created tables are dropped
    fn end_table_creates(&self, txn_id: i64) {
        let _ = txn_id;
    }

    /// Marks every table the transaction writes as publishing, from before
    /// its index updates until the transaction is visible or undone
    fn begin_publish(&self, txn_id: i64, commit_seq: i64) -> super::version_store::PublishHold {
        let _ = (txn_id, commit_seq);
        super::version_store::PublishHold::default()
    }

    /// Waits while a table the transaction writes holds more hot bytes than
    /// its limit allows, so a seal can bring it back under. No fence is held.
    fn wait_for_hot_admission(&self, txn_id: i64) {
        let _ = txn_id;
    }

    /// Asks for a seal when a table the now visible commit wrote is at the
    /// hot row or byte limit
    fn request_seal_if_over(&self, hold: &super::version_store::PublishHold) {
        let _ = hold;
    }

    /// Discard later DML across all touched tables, including cold claims.
    fn rollback_dml_after(&self, txn_id: i64, timestamp: i64);

    /// An error unless every unique key the transaction's writes changed
    /// since its last statement ended is held by no other row it sees
    fn check_statement_keys(&self, txn_id: i64) -> Result<()>;

    /// Has the transaction judge its unique keys as it writes them
    fn track_keys(&self, txn_id: i64);

    /// Changes a column's definition as a DDL statement does: under the DDL
    /// guard, in every layer, with the table closed
    fn change_column_type(&self, change: &super::engine::ColumnTypeChange<'_>) -> Result<()> {
        let _ = change;
        Err(Error::NotSupported(
            "changing a column's definition needs the engine".to_string(),
        ))
    }

    /// Acquire the seal fence shared lock. Commits hold this to signal they
    /// are in-flight. The checkpoint micro-seal acquires the exclusive lock,
    /// waiting for all in-flight commits to complete before draining hot rows.
    /// Returns None for in-memory engines (no persistence, no seal fence needed).
    fn acquire_seal_fence(&self) -> Option<SealFenceGuard> {
        None
    }
}

/// RAII guard that holds a seal fence read lock. When dropped, the read lock
/// is released. The checkpoint micro-seal acquires the write lock, which
/// blocks until all SealFenceGuards are dropped.
pub struct SealFenceGuard {
    /// Keep the Arc alive so the lock outlives the guard.
    _lock: Arc<parking_lot::RwLock<()>>,
    /// Raw pointer to avoid lifetime issues with RwLockReadGuard.
    /// SAFETY: The Arc above keeps the RwLock alive.
    _raw: *const (),
}

// SAFETY: SealFenceGuard only holds an Arc (Send+Sync) and a raw read-lock
// that is released on drop. The guard is created and dropped on the same
// thread (the commit thread). The raw pointer is not dereferenced.
unsafe impl Send for SealFenceGuard {}
// SAFETY: a shared reference reaches only the Arc, which is Sync; no method
// reads through the raw pointer
unsafe impl Sync for SealFenceGuard {}

impl SealFenceGuard {
    pub fn new(lock: Arc<parking_lot::RwLock<()>>) -> Self {
        // Acquire the read lock via the raw API so we can control the lifetime.
        // parking_lot::RawRwLock::lock_shared is balanced by unlock_shared in Drop.
        use parking_lot::lock_api::RawRwLock;
        // SAFETY: lock_shared() is always safe to call. We balance it with
        // unlock_shared() in Drop. The Arc keeps the RwLock alive.
        unsafe { lock.raw().lock_shared() };
        Self {
            _raw: std::ptr::null(),
            _lock: lock,
        }
    }
}

impl Drop for SealFenceGuard {
    fn drop(&mut self) {
        use parking_lot::lock_api::RawRwLock;
        // SAFETY: We acquired lock_shared() in new(), this is the balancing release.
        unsafe { self._lock.raw().unlock_shared() };
    }
}

impl MvccTransaction {
    /// Creates a new MVCC transaction
    pub fn new(id: i64, begin_seq: i64, registry: Arc<TransactionRegistry>) -> Self {
        Self {
            id,
            state: TransactionState::Active,
            tables: KeyMap::default(),
            isolation_level: None,
            registry,
            begin_seq,
            last_table_name: None,
            engine_operations: None,
            savepoints: Vec::new(),
            table_changes: Vec::new(),
            gate: OnceLock::new(),
            handed_out: AtomicBool::new(false),
        }
    }

    /// Records the level the registry took for this transaction at its begin
    pub(crate) fn begun_at(&mut self, level: IsolationLevel) {
        self.isolation_level = Some(level);
    }

    /// Sets the engine operations callback
    pub fn set_engine_operations(&mut self, ops: Arc<dyn TransactionEngineOperations>) {
        self.engine_operations = Some(ops);
    }

    /// Returns the isolation level for this transaction
    pub fn get_isolation_level(&self) -> IsolationLevel {
        self.isolation_level
            .unwrap_or_else(|| self.registry.get_global_isolation_level())
    }

    /// The transaction is active and reads read committed: a snapshot reads
    /// at its own point, which a statement view cannot narrow
    fn check_view_allowed(&self) -> Result<()> {
        self.check_active()?;
        if self.get_isolation_level() == IsolationLevel::SnapshotIsolation {
            return Err(Error::NotSupported(
                "a statement view is for read committed transactions".into(),
            ));
        }
        Ok(())
    }

    /// Check if transaction is active
    fn check_active(&self) -> Result<()> {
        if self.state != TransactionState::Active {
            return Err(Error::TransactionClosed);
        }
        Ok(())
    }

    /// Get engine operations, returning error if not set
    fn get_engine_ops(&self) -> Result<&Arc<dyn TransactionEngineOperations>> {
        self.engine_operations
            .as_ref()
            .ok_or_else(|| Error::internal("engine operations not set"))
    }

    /// Clean up transaction resources
    fn cleanup(&mut self) {
        // Clear fast path cache
        self.last_table_name = None;

        // Clear tables
        self.tables.clear();

        // Clear DDL tracking
        self.table_changes.clear();

        // Remove transaction isolation level from registry
        self.registry.remove_transaction_isolation_level(self.id);

        // Its outcome is visible or undone by now
        if let Some(ops) = &self.engine_operations {
            ops.release_keys(self.id);
            // A dropped transaction ends them after its undo
            if self.state != TransactionState::Active {
                ops.end_table_creates(self.id);
            }
        }
    }

    /// The transaction's gate when this thread is inside one of its
    /// statements
    fn own_statement_gate(&self) -> Option<GateRef> {
        if !self.handed_out() {
            return None;
        }
        self.gate.get().filter(|gate| gate.held_here()).cloned()
    }

    /// Whether a handle was handed out, which may outlive the transaction
    fn handed_out(&self) -> bool {
        self.handed_out.load(Ordering::Relaxed)
    }

    /// Refused inside one of the transaction's own statements
    fn refuse_inside_own_statement(&self) -> Result<()> {
        if self.own_statement_gate().is_some() {
            return Err(inside_own_statement());
        }
        Ok(())
    }

    /// Admits no statement of the transaction from now on, then waits for
    /// those in flight to finish; refused inside one of its own statements
    #[inline(always)]
    fn close_writes(&self) -> Result<()> {
        if !self.handed_out() {
            return Ok(());
        }
        match self.gate.get() {
            Some(gate) => Self::close_gate(gate),
            None => Ok(()),
        }
    }

    #[inline(never)]
    fn close_gate(gate: &GateRef) -> Result<()> {
        if gate.held_here() {
            return Err(inside_own_statement());
        }
        gate.close();
        gate.wait_idle();
        Ok(())
    }

    /// Holds the transaction's new statements off while those in flight
    /// finish; the gate, to hold on to while the hold lasts
    fn hold_writes(&self) -> Option<GateRef> {
        self.gate.get().cloned()
    }

    /// Taken before the transaction leaves the registry when it has table
    /// changes to undo: it counts as active until the hold drops, so a wait
    /// for the active transactions (RESTORE) waits for the undo too
    fn hold_while_undoing(&self) -> Option<ReaderAdmission> {
        (!self.table_changes.is_empty()).then(|| self.registry.hold_active())
    }

    /// Undoes `changes` of transaction `txn_id`, last first; every change is
    /// undone, and the first that fails is the error. A table this
    /// transaction created is restored under its id, any other on its own
    fn undo_table_changes(
        ops: &dyn TransactionEngineOperations,
        txn_id: i64,
        changes: &[TableChange],
    ) -> Result<()> {
        let mut first_error = None;
        // Only with changes, so a rollback of rows alone takes no lock
        let _ddl = (!changes.is_empty()).then(|| ops.ddl_guard());
        for change in changes.iter().rev() {
            let undone = match change {
                TableChange::Created(creation) => ops.drop_created(txn_id, *creation),
                TableChange::Dropped {
                    name,
                    schema,
                    creation,
                    created_here,
                } => {
                    let logged_as = if *created_here { txn_id } else { DDL_TXN_ID };
                    ops.create_table(name, Schema::clone(schema), &[], logged_as, *creation)
                        .map(|_| ())
                }
            };
            if let Err(e) = undone {
                first_error.get_or_insert(e);
            }
        }
        first_error.map_or(Ok(()), Err)
    }

    /// The undo of a transaction whose caller gets no undo error: dropped
    /// while active, or failed in its commit with an error of its own
    fn undo_unreported(
        ops: &dyn TransactionEngineOperations,
        txn_id: i64,
        changes: &[TableChange],
    ) {
        if let Err(e) = Self::undo_table_changes(ops, txn_id, changes) {
            eprintln!("Warning: a transaction's table changes were not all undone: {e}");
        }
        ops.end_table_creates(txn_id);
    }

    /// Aborts a commit before any table began publishing.
    fn abort_unpublished_commit(&mut self, fence: Option<SealFenceGuard>) {
        let _undoing = self.hold_while_undoing();
        self.registry.abort_transaction(self.id);
        if let Some(ops) = &self.engine_operations {
            ops.rollback_all_tables(self.id, self.handed_out());
            drop(fence);
            Self::undo_unreported(ops.as_ref(), self.id, &self.table_changes);
        }
        self.state = TransactionState::RolledBack;
        self.cleanup();
    }

    #[inline(always)]
    fn wait_to_commit(&self) {
        // Before any fence or lock: the first commit allocates the log here.
        self.registry.prepare_commit_log();
        if let Some(ops) = &self.engine_operations {
            ops.wait_for_hot_admission(self.id);
        }
    }

    #[inline(always)]
    fn start_plain_commit(&self) -> (i64, Option<SealFenceGuard>) {
        self.wait_to_commit();
        let fence = self
            .engine_operations
            .as_ref()
            .and_then(|ops| ops.acquire_seal_fence());
        (self.registry.start_commit(self.id), fence)
    }

    #[inline(never)]
    fn start_commit_with_history<'a>(
        &mut self,
        registry: &'a TransactionRegistry,
    ) -> Result<(
        i64,
        Option<SealFenceGuard>,
        Option<parking_lot::FairMutexGuard<'a, ()>>,
    )> {
        let Some(ops) = &self.engine_operations else {
            let (seq, fence) = self.start_plain_commit();
            return Ok((seq, fence, None));
        };
        let versioned = ops.versioned_writes(self.id);
        if versioned.is_empty() {
            let (seq, fence) = self.start_plain_commit();
            return Ok((seq, fence, None));
        }
        if registry.ddl_serial().is_owned_by_current_thread() {
            self.abort_unpublished_commit(None);
            return Err(Error::NotSupported(
                "COMMIT writing a system-versioned table inside a function another DDL statement calls"
                    .to_string(),
            ));
        }
        self.wait_to_commit();
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::versioned_turn_next();
        let turn = registry.versioned_turn();
        let histories = match ops.bind_versioned_writes(self.id, &versioned) {
            Ok(histories) => histories,
            Err(error) => {
                self.abort_unpublished_commit(None);
                return Err(error);
            }
        };
        let fence = ops.acquire_seal_fence();
        let (seq, stamp) = registry.start_versioned_commit(self.id);
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::versioned_stamp_taken();
        let staged = ops.stage_versioned_writes(self.id, &versioned, &histories, stamp);
        #[cfg(feature = "test-failpoints")]
        let staged = staged.and_then(|()| crate::storage::failpoints::mvcc::versioned_staged());
        if let Err(error) = staged {
            self.abort_unpublished_commit(fence);
            return Err(error);
        }
        Ok((seq, fence, Some(turn)))
    }

    /// Check if this is a read-only transaction
    fn is_read_only(&self) -> bool {
        // Check for DDL changes
        if !self.table_changes.is_empty() {
            return false;
        }
        // Check for DML changes via engine operations
        if let Some(ops) = &self.engine_operations
            && ops.has_pending_dml_changes(self.id)
        {
            return false;
        }
        true
    }

    /// Creates a savepoint with the given name
    ///
    /// Records the current timestamp and DDL state so we can rollback to this point later.
    /// A name already in use starts a new, more recent savepoint of that name.
    pub fn create_savepoint(&mut self, name: &str) -> Result<()> {
        self.check_active()?;
        self.refuse_inside_own_statement()?;
        // Never in the middle of a statement, so a rollback to it keeps
        // or drops whole statements
        let gate = self.hold_writes();
        let _hold = gate.as_ref().map(|gate| gate.hold());
        let timestamp = crate::storage::mvcc::last_write_order();
        self.savepoints.push((
            name.to_string(),
            SavepointState {
                timestamp,
                table_changes: self.table_changes.len(),
            },
        ));
        Ok(())
    }

    /// Position of the most recent savepoint with this name
    fn savepoint_position(&self, name: &str) -> Result<usize> {
        self.savepoints
            .iter()
            .rposition(|(sp_name, _)| crate::common::names::eq_names(sp_name, name))
            .ok_or_else(|| Error::invalid_argument(format!("savepoint '{}' does not exist", name)))
    }

    /// Releases a savepoint, and every savepoint created after it, without rolling back
    ///
    /// The changes made after the savepoint remain intact.
    /// Returns an error if the savepoint doesn't exist.
    pub fn release_savepoint(&mut self, name: &str) -> Result<()> {
        self.check_active()?;
        let position = self.savepoint_position(name)?;
        self.savepoints.truncate(position);
        Ok(())
    }

    /// Rolls back to a savepoint, discarding all changes made after it
    ///
    /// All local DML changes with timestamps after the savepoint are discarded.
    /// DDL operations (CREATE/DROP TABLE) after the savepoint are also reversed.
    /// Savepoints created after it are removed; the savepoint itself stays.
    pub fn rollback_to_savepoint(&mut self, name: &str) -> Result<()> {
        self.check_active()?;
        self.refuse_inside_own_statement()?;
        let gate = self.hold_writes();
        let _hold = gate.as_ref().map(|gate| gate.hold());

        let position = self.savepoint_position(name)?;
        let sp_state = self.savepoints[position].1;

        if let Some(ops) = &self.engine_operations {
            ops.rollback_dml_after(self.id, sp_state.timestamp);
        }

        let after = self.table_changes.split_off(sp_state.table_changes);
        let undone = match &self.engine_operations {
            Some(ops) => Self::undo_table_changes(ops.as_ref(), self.id, &after),
            None => Ok(()),
        };

        self.savepoints.truncate(position + 1);

        undone
    }
}

impl Transaction for MvccTransaction {
    fn id(&self) -> i64 {
        self.id
    }

    fn commit(&mut self) -> Result<()> {
        self.check_active()?;
        if self
            .engine_operations
            .as_ref()
            .is_some_and(|ops| !ops.is_open())
        {
            return Err(Error::EngineNotOpen);
        }
        // Before anything reads the local changes or takes the seal fence,
        // which a statement in flight holds
        self.close_writes()?;

        // Update state to committing
        self.state = TransactionState::Committing;

        // Check if read-only: no DDL changes and no DML changes
        // Use has_pending_dml_changes() to avoid allocating Vec<Box<dyn Table>>
        let has_dml_changes = self
            .engine_operations
            .as_ref()
            .is_some_and(|ops| ops.has_pending_dml_changes(self.id));

        let is_read_only = self.table_changes.is_empty() && !has_dml_changes;

        // Two-phase commit protocol
        if !is_read_only {
            // Phase 1: Hold the seal fence and reserve publication.
            let versioned_registry;
            let (commit_seq, _seal_guard, turn) = if self.registry.versioned.load(Ordering::Acquire)
            {
                versioned_registry = Arc::clone(&self.registry);
                self.start_commit_with_history(&versioned_registry)?
            } else {
                let (seq, fence) = self.start_plain_commit();
                (seq, fence, None)
            };
            // Held until the transaction is visible or undone: readers that
            // trust an index's order stand down while it publishes
            let publish = self
                .engine_operations
                .as_ref()
                .map(|ops| ops.begin_publish(self.id, commit_seq));

            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::mvcc::commit_counted();

            // Phase 2: Commit all tables - apply local changes to global store
            // This now includes WAL recording internally (before each table commit)
            if let Some(ops) = &self.engine_operations {
                let (_, error) = ops.commit_all_tables(self.id, self.handed_out());
                if let Some(e) = error {
                    // A table that failed leaves the transaction unfinished, and
                    // nothing of it is visible yet: the tables that applied
                    // their versions and index updates take them back, the
                    // cold tombstones are dropped, and the transaction aborts
                    // as if no table had committed, its row claims released.
                    // The WAL records written so far carry no marker, so
                    // recovery drops them too.
                    if let Some(hold) = &publish {
                        hold.undo_publication();
                    }
                    ops.discard_pending_tombstones(self.id);
                    let _undoing = self.hold_while_undoing();
                    self.registry.abort_transaction(self.id);
                    ops.rollback_all_tables(self.id, self.handed_out());
                    self.state = TransactionState::RolledBack;
                    // Its table changes go as a rollback's do, outside the fence
                    drop((publish, _seal_guard));
                    Self::undo_unreported(ops.as_ref(), self.id, &self.table_changes);
                    self.cleanup();
                    return Err(e);
                }
            }

            // Phase 3: Record commit marker in WAL BEFORE making changes visible.
            // This ensures crash recovery sees the COMMIT marker even if we crash
            // before complete_commit(). WAL is only read during recovery, so writing
            // the marker before visibility doesn't affect normal operation.
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::mvcc::commit_marker_next();
            if let Some(ops) = &self.engine_operations {
                if let Err(e) = ops.record_commit(self.id) {
                    // WAL commit marker failed. Phase 2 data is in the version store
                    // but not yet visible (complete_commit hasn't run). Abort so GC
                    // can reclaim the orphaned entries and active_txn_count is correct.
                    // On recovery, WAL has no COMMIT marker → entries are discarded.
                    // The store and its indexes already describe the aborted
                    // rows: take that back
                    if let Some(hold) = &publish {
                        hold.undo_publication();
                    }
                    // The cold rows the commit deleted or replaced stay: their
                    // tombstones were held back for this marker
                    ops.discard_pending_tombstones(self.id);
                    let _undoing = self.hold_while_undoing();
                    self.registry.abort_transaction(self.id);
                    if self.handed_out() {
                        ops.finish_all_tables(self.id);
                    }
                    self.state = TransactionState::RolledBack;
                    // Its table changes go as a rollback's do, outside the fence
                    drop((publish, _seal_guard));
                    Self::undo_unreported(ops.as_ref(), self.id, &self.table_changes);
                    self.cleanup();
                    return Err(e);
                }
                // The marker is durable: the cold rows it deleted or replaced
                // go out of sight with the hot rows it made visible
                let commit_seq = self.registry.get_committing_sequence(self.id) as u64;
                ops.publish_pending_tombstones(self.id, commit_seq);
            }

            // Phase 4: Complete commit - make changes visible in registry
            #[cfg(feature = "test-failpoints")]
            crate::storage::failpoints::mvcc::commit_becoming_visible();
            self.registry.complete_commit(self.id);
            drop(turn);
            if let (Some(ops), Some(hold)) = (&self.engine_operations, &publish) {
                // Nothing of the commit will be taken back now
                hold.release_publication();
                ops.request_seal_if_over(hold);
            }
            if let (Some(ops), true) = (&self.engine_operations, self.handed_out()) {
                ops.finish_all_tables(self.id);
            }
        } else {
            // Read-only transaction - just mark as committed in registry
            self.registry.complete_commit(self.id);
            // Nothing to publish; drop the stores its reads opened, as a
            // rollback does
            if let Some(ops) = &self.engine_operations {
                ops.rollback_all_tables(self.id, self.handed_out());
            }
        }

        // Mark as committed
        self.state = TransactionState::Committed;
        self.cleanup();

        Ok(())
    }

    fn rollback(&mut self) -> Result<()> {
        self.check_active()?;
        self.close_writes()?;

        // Check if read-only before rolling back
        let is_read_only = self.is_read_only();

        // Mark transaction as aborted in registry
        let _undoing = self.hold_while_undoing();
        if is_read_only {
            self.registry.forget_transaction(self.id);
        } else {
            self.registry.abort_transaction(self.id);
        }
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::rollback_left_registry();

        // Every step of the rollback runs; a table change it could not undo is its error
        let undone = match &self.engine_operations {
            Some(ops) => Self::undo_table_changes(ops.as_ref(), self.id, &self.table_changes),
            None => Ok(()),
        };

        // Rollback all tables - discard local changes
        for table in self.tables.values_mut() {
            table.rollback();
        }

        // Notify engine of rollback (per-table callbacks)
        if let Some(ops) = &self.engine_operations {
            for table in self.tables.values() {
                ops.rollback_table(self.id, table.as_ref());
            }
            // The stores' rows and claims go now, once, whoever still holds
            // a store: a table's rollback leaves them to the transaction's end
            ops.rollback_all_tables(self.id, true);
        }

        // Record in WAL if not read-only
        if !is_read_only && let Some(ops) = &self.engine_operations {
            let _ = ops.record_rollback(self.id);
        }

        // Mark as rolled back
        self.state = TransactionState::RolledBack;
        self.cleanup();
        undone
    }

    fn create_savepoint(&mut self, name: &str) -> Result<()> {
        // Delegate to the inherent method
        MvccTransaction::create_savepoint(self, name)
    }

    fn release_savepoint(&mut self, name: &str) -> Result<()> {
        // Delegate to the inherent method
        MvccTransaction::release_savepoint(self, name)
    }

    fn rollback_to_savepoint(&mut self, name: &str) -> Result<()> {
        // Delegate to the inherent method
        MvccTransaction::rollback_to_savepoint(self, name)
    }

    fn set_isolation_level(&mut self, level: IsolationLevel) -> Result<()> {
        self.check_active()?;

        // Set transaction-specific isolation level
        self.isolation_level = Some(level);

        // Also set in registry
        self.registry
            .set_transaction_isolation_level(self.id, level);

        Ok(())
    }

    fn create_table(&mut self, name: &str, schema: Schema) -> Result<Box<dyn Table>> {
        self.create_table_with_indexes(name, schema, &[])
    }

    fn create_table_with_indexes(
        &mut self,
        name: &str,
        schema: Schema,
        indexes: &[NewIndex],
    ) -> Result<Box<dyn Table>> {
        self.check_active()?;
        // A new table only: a rollback restores a dropped one through the
        // engine operations directly, whatever name it was given before
        super::engine::check_new_table(&schema)?;

        let ops = self.get_engine_ops()?;
        let creation = ops.new_creation();
        let table = ops.create_table(name, schema, indexes, self.id, creation)?;
        self.table_changes.push(TableChange::Created(creation));

        Ok(table)
    }

    /// Drop a table within this transaction.
    ///
    /// # Warning
    /// DROP TABLE is NOT fully transactional. While the table structure can be
    /// recreated on rollback, the data CANNOT be recovered. This is similar to
    /// PostgreSQL's behavior where certain DDL operations are destructive.
    ///
    /// If you need to safely remove all data with rollback support, use
    /// `DELETE FROM table_name` instead.
    fn drop_table(&mut self, name: &str) -> Result<()> {
        self.check_active()?;

        // Held from the first look at the table until its drop is noted: what
        // a rollback restores is the very table that went
        let ops = Arc::clone(self.get_engine_ops()?);
        let _ddl = ops.ddl_guard();
        let table = ops.get_table_for_transaction(self.id, name, None, None, TableUse::Ddl)?;
        let schema = table.schema().clone();
        drop(table);
        let creation = ops.table_creation(name);
        let dropped = ops.drop_table(self.id, name);
        let name_lower = name.to_lowercase();
        // A drop that fails after the catalog lets go of the table still dropped it
        let gone = dropped.is_ok()
            || ops
                .list_tables()
                .is_ok_and(|tables| !tables.contains(&name_lower));
        if !gone {
            return dropped;
        }

        // Save schema for potential rollback (note: data cannot be recovered)
        let created_here = creation != 0
            && self
                .table_changes
                .iter()
                .any(|change| matches!(change, TableChange::Created(c) if *c == creation));
        self.table_changes.push(TableChange::Dropped {
            name: name_lower,
            schema: Box::new(schema),
            creation,
            created_here,
        });

        // Remove from cache
        self.tables.remove(name);

        // Clear fast path cache if needed
        if let Some(last_name) = &self.last_table_name
            && last_name == name
        {
            self.last_table_name = None;
        }

        dropped
    }

    fn get_table(&self, name: &str) -> Result<Box<dyn Table>> {
        self.check_active()?;

        // Note: Cached tables would require Clone on Table trait, which isn't object-safe.
        // For now, always get from engine (engine will handle caching internally).
        // The tables HashMap is used for tracking which tables were accessed for commit/rollback.

        // Get from engine
        let ops = self.get_engine_ops()?;
        let gate = self.gate.get_or_init(|| {
            self.handed_out.store(true, Ordering::Relaxed);
            TxnGate::open()
        });
        ops.get_table_for_transaction(self.id, name, Some(gate), None, TableUse::Write)
    }

    fn get_table_ungated(&self, name: &str, _access: StatementAccess) -> Result<Box<dyn Table>> {
        self.check_active()?;
        let ops = self.get_engine_ops()?;
        ops.get_table_for_transaction(self.id, name, None, None, TableUse::Write)
    }

    fn get_table_ungated_with_view(
        &self,
        name: &str,
        _access: StatementAccess,
        view: StatementView,
    ) -> Result<Box<dyn Table>> {
        self.check_view_allowed()?;
        let ops = self.get_engine_ops()?;
        ops.get_table_for_transaction(self.id, name, None, Some(view), TableUse::Write)
    }

    fn get_table_ungated_for(
        &self,
        name: &str,
        _access: StatementAccess,
        view: Option<StatementView>,
        table_use: TableUse,
    ) -> Result<Box<dyn Table>> {
        if view.is_some() {
            self.check_view_allowed()?;
        } else {
            self.check_active()?;
        }
        let ops = self.get_engine_ops()?;
        ops.get_table_for_transaction(self.id, name, None, view, table_use)
    }

    fn get_table_with_view(&self, name: &str, view: StatementView) -> Result<Box<dyn Table>> {
        self.check_view_allowed()?;
        let ops = self.get_engine_ops()?;
        let gate = self.gate.get_or_init(|| {
            self.handed_out.store(true, Ordering::Relaxed);
            TxnGate::open()
        });
        ops.get_table_for_transaction(self.id, name, Some(gate), Some(view), TableUse::Write)
    }

    fn list_tables(&self) -> Result<Vec<String>> {
        self.check_active()?;

        let ops = self.get_engine_ops()?;
        ops.list_tables()
    }

    fn rename_table(&mut self, old_name: &str, new_name: &str) -> Result<()> {
        self.check_active()?;
        super::engine::check_path_name(new_name, 0, "a table name")?;

        let ops = self.get_engine_ops()?;
        ops.rename_table(old_name, new_name)?;

        // Update cache if needed
        if let Some(table) = self.tables.remove(old_name) {
            self.tables.insert(new_name.to_string(), table);
        }

        // Update fast path cache
        if let Some(last_name) = &self.last_table_name
            && last_name == old_name
        {
            self.last_table_name = Some(new_name.to_string());
        }

        Ok(())
    }

    fn add_table_column(&mut self, table_name: &str, column: SchemaColumn) -> Result<()> {
        self.check_active()?;

        let mut table = self.get_table(table_name)?;
        table.create_column(&column.name, column.data_type, column.nullable)
    }

    fn drop_table_column(&mut self, table_name: &str, column_name: &str) -> Result<()> {
        self.check_active()?;

        let mut table = self.get_table(table_name)?;
        table.drop_column(column_name)
    }

    fn rename_table_column(
        &mut self,
        table_name: &str,
        old_name: &str,
        new_name: &str,
    ) -> Result<()> {
        self.check_active()?;

        let mut table = self.get_table(table_name)?;
        table.rename_column(old_name, new_name)
    }

    fn modify_table_column(&mut self, table_name: &str, column: SchemaColumn) -> Result<()> {
        self.check_active()?;

        let ops = self.engine_operations.as_ref().ok_or_else(|| {
            Error::NotSupported("changing a column's definition needs the engine".to_string())
        })?;
        ops.change_column_type(&super::engine::ColumnTypeChange {
            table: table_name,
            column: &column.name,
            data_type: column.data_type,
            nullable: column.nullable,
            vector_dimensions: column.vector_dimensions,
            default: None,
            check: None,
            judge: None,
        })
    }

    fn rows_at(
        &self,
        table_name: &str,
        point: &ReadPoint,
        deadline: crate::common::deadline::Deadline,
    ) -> Result<RowVec> {
        self.check_active()?;
        self.get_table(table_name)?.rows_at(point, None, deadline)
    }
}

impl std::fmt::Debug for MvccTransaction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MvccTransaction")
            .field("id", &self.id)
            .field("state", &self.state)
            .field("begin_seq", &self.begin_seq)
            .finish()
    }
}

// Ensure transaction is rolled back on drop if still active
impl Drop for MvccTransaction {
    fn drop(&mut self) {
        if self.state == TransactionState::Active {
            // Dropped from inside one of its own statements, it cannot wait
            // for that statement: the last statement out cleans up
            let own_gate = self.own_statement_gate();
            if own_gate.is_none() {
                // Not inside its own statement, so the close is not refused
                let _ = self.close_writes();
            }

            // Silent rollback on drop
            let undoing = self.hold_while_undoing();
            if self.is_read_only() {
                self.registry.forget_transaction(self.id);
            } else {
                self.registry.abort_transaction(self.id);
            }

            if let Some(ops) = &self.engine_operations {
                if let Some(gate) = own_gate {
                    let (ops, id) = (Arc::clone(ops), self.id);
                    let changes = std::mem::take(&mut self.table_changes);
                    gate.finish_after_statements(Box::new(move || {
                        Self::undo_unreported(ops.as_ref(), id, &changes);
                        drop(undoing);
                        ops.rollback_all_tables(id, true);
                        ops.release_keys(id);
                    }));
                } else {
                    Self::undo_unreported(ops.as_ref(), self.id, &self.table_changes);

                    // Clean up txn_version_stores to prevent memory leak
                    // This is critical for read-only transactions that call get_table()
                    // but are dropped without explicit commit/rollback
                    ops.rollback_all_tables(self.id, self.handed_out());
                }
            }

            self.cleanup();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_transaction_creation() {
        let registry = Arc::new(TransactionRegistry::new());
        let (txn_id, begin_seq) = registry.begin_transaction();
        let txn = MvccTransaction::new(txn_id, begin_seq, Arc::clone(&registry));

        assert_eq!(txn.id(), txn_id);
        assert_eq!(txn.begin_seq, begin_seq);
        assert_eq!(txn.state, TransactionState::Active);
    }

    #[test]
    fn test_transaction_state_transitions() {
        let registry = Arc::new(TransactionRegistry::new());
        let (txn_id, begin_seq) = registry.begin_transaction();
        let mut txn = MvccTransaction::new(txn_id, begin_seq, Arc::clone(&registry));

        assert_eq!(txn.state, TransactionState::Active);

        // Commit
        txn.commit().unwrap();
        assert_eq!(txn.state, TransactionState::Committed);
    }

    #[test]
    fn test_transaction_rollback() {
        let registry = Arc::new(TransactionRegistry::new());
        let (txn_id, begin_seq) = registry.begin_transaction();
        let mut txn = MvccTransaction::new(txn_id, begin_seq, Arc::clone(&registry));

        assert_eq!(txn.state, TransactionState::Active);

        // Rollback
        txn.rollback().unwrap();
        assert_eq!(txn.state, TransactionState::RolledBack);
    }

    #[test]
    fn test_transaction_isolation_level() {
        let registry = Arc::new(TransactionRegistry::new());
        let (txn_id, begin_seq) = registry.begin_transaction();
        let mut txn = MvccTransaction::new(txn_id, begin_seq, Arc::clone(&registry));

        // Default isolation level
        let default_level = txn.get_isolation_level();
        assert_eq!(default_level, IsolationLevel::ReadCommitted);

        // Set transaction-specific level
        txn.set_isolation_level(IsolationLevel::SnapshotIsolation)
            .unwrap();
        assert_eq!(txn.get_isolation_level(), IsolationLevel::SnapshotIsolation);
    }

    #[test]
    fn test_transaction_double_commit() {
        let registry = Arc::new(TransactionRegistry::new());
        let (txn_id, begin_seq) = registry.begin_transaction();
        let mut txn = MvccTransaction::new(txn_id, begin_seq, Arc::clone(&registry));

        // First commit should succeed
        txn.commit().unwrap();

        // Second commit should fail
        assert!(txn.commit().is_err());
    }

    #[test]
    fn test_transaction_commit_after_rollback() {
        let registry = Arc::new(TransactionRegistry::new());
        let (txn_id, begin_seq) = registry.begin_transaction();
        let mut txn = MvccTransaction::new(txn_id, begin_seq, Arc::clone(&registry));

        // Rollback first
        txn.rollback().unwrap();

        // Commit should fail
        assert!(txn.commit().is_err());
    }

    #[test]
    fn test_transaction_debug() {
        let registry = Arc::new(TransactionRegistry::new());
        let (txn_id, begin_seq) = registry.begin_transaction();
        let txn = MvccTransaction::new(txn_id, begin_seq, Arc::clone(&registry));

        let debug_str = format!("{:?}", txn);
        assert!(debug_str.contains("MvccTransaction"));
        assert!(debug_str.contains("Active"));
    }
}
