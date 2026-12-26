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

use crate::common::KeyMap;
use crate::core::{DataType, Error, Result, Row, RowVec, Value};
use crate::executor::context::ExecutionContext;
use crate::executor::result::ExecResult;
use crate::executor::Executor;
use crate::parser::ast::*;
use crate::storage::traits::result::ExecutorResult;
use crate::storage::traits::{Engine, QueryResult};

impl Executor {
    /// Execute BEGIN statement
    /// Note: Nested BEGIN is a no-op when a transaction is already active
    pub(crate) fn execute_begin(
        &self,
        stmt: &BeginStatement,
        _ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        use super::ActiveTransaction;

        let mut active_tx = self.active_transaction.lock();

        // If there's already an active transaction, treat as no-op
        if active_tx.is_some() {
            return Ok(Box::new(ExecResult::empty()));
        }

        // Start a new transaction, with isolation level if specified
        let transaction = if let Some(ref level) = stmt.isolation_level {
            let isolation = Self::parse_isolation_level(level)?;
            self.engine.begin_transaction_with_level(isolation)?
        } else {
            self.begin_transaction()?
        };
        // Each statement's unique keys are judged when it ends
        self.engine.track_keys(transaction.id());

        *active_tx = Some(ActiveTransaction {
            transaction,
            tables: KeyMap::default(),
        });

        Ok(Box::new(ExecResult::empty()))
    }

    /// Execute COMMIT statement
    pub(crate) fn execute_commit_stmt(
        &self,
        _stmt: &CommitStatement,
        _ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        let mut active_tx = self.active_transaction.lock();

        if let Some(mut tx_state) = active_tx.take() {
            // Commit the transaction - it will commit all tables via commit_all_tables()
            tx_state.transaction.commit()?;
            Ok(Box::new(ExecResult::empty()))
        } else {
            // No active transaction - this is a no-op (auto-commit mode)
            Ok(Box::new(ExecResult::empty()))
        }
    }

    /// Execute ROLLBACK statement
    pub(crate) fn execute_rollback_stmt(
        &self,
        stmt: &RollbackStatement,
        _ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        let mut active_tx = self.active_transaction.lock();

        // Check if this is a ROLLBACK TO SAVEPOINT
        if let Some(ref savepoint_name) = stmt.savepoint_name {
            if let Some(ref mut tx_state) = *active_tx {
                tx_state
                    .transaction
                    .rollback_to_savepoint(&savepoint_name.value)?;

                Ok(Box::new(ExecResult::empty()))
            } else {
                Err(Error::internal(
                    "ROLLBACK TO SAVEPOINT can only be used within a transaction",
                ))
            }
        } else {
            drop(active_tx);
            self.rollback_active()?;
            Ok(Box::new(ExecResult::empty()))
        }
    }

    /// Rolls back and ends the open transaction, its tables first; a no-op
    /// when none is open
    pub(crate) fn rollback_active(&self) -> Result<()> {
        let taken = self.active_transaction.lock().take();
        if let Some(mut tx_state) = taken {
            for (_name, mut table) in tx_state.tables.drain() {
                table.rollback();
            }
            tx_state.transaction.rollback()?;
        }
        Ok(())
    }

    /// The names `execute_set` takes, as its match arms spell them
    pub(super) const SET_NAMES: &[&str] = &["ISOLATION_LEVEL", "TRANSACTION_ISOLATION"];

    /// The names `execute_pragma` takes, as its match arms spell them
    pub(super) const PRAGMA_NAMES: &[&str] = &[
        "SNAPSHOT",
        "CHECKPOINT",
        "RESTORE",
        "DEDUP_SEGMENTS",
        "SNAPSHOT_INTERVAL",
        "CHECKPOINT_INTERVAL",
        "COMPACT_THRESHOLD",
        "TARGET_VOLUME_ROWS",
        "HOT_MAX_ROWS",
        "HOT_MAX_BYTES",
        "MEMORY_STATS",
        "SYNC_MODE",
        "WAL_FLUSH_TRIGGER",
        "KEEP_SNAPSHOTS",
        "HEAP_PROFILE",
        "QUERY_TIMEOUT",
        "GROUP_CACHE_MB",
        "INDEX_CACHE_MB",
        "INDEX_BUILD_MB",
        "INDEX_BACKFILL",
        "INDEX_READ_STATS",
        "INDEX_STATS",
        "GROUP_CACHE_STATS",
        "VOLUME_STATS",
        "VERIFY",
        "VACUUM",
    ];

    /// The error for a `kind` statement naming `name`, which is none of `names`
    fn unknown_setting(kind: &str, name: &str, names: &[&str]) -> Error {
        let known: Vec<String> = names.iter().map(|name| name.to_lowercase()).collect();
        Error::InvalidArgument(format!(
            "unknown {kind}: {name}. Known: {}",
            known.join(", ")
        ))
    }

    /// Execute SET statement
    pub(crate) fn execute_set(
        &self,
        stmt: &SetStatement,
        _ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        let name = stmt.name.value.to_uppercase();

        match name.as_str() {
            "ISOLATION_LEVEL" | "TRANSACTION_ISOLATION" => {
                // Extract the value as a string
                let level_str = match &stmt.value {
                    Expression::StringLiteral(lit) => lit.value.to_uppercase(),
                    Expression::Identifier(id) => id.value.to_uppercase(),
                    _ => {
                        return Err(Error::internal(
                            "SET isolation_level requires a string value (e.g., 'READ COMMITTED', 'SNAPSHOT')",
                        ));
                    }
                };

                let isolation = Self::parse_isolation_level(&level_str)?;

                // If there's an active transaction, set on the transaction
                let mut active_tx = self.active_transaction.lock();
                if let Some(ref mut tx_state) = *active_tx {
                    tx_state.transaction.set_isolation_level(isolation)?;
                } else {
                    self.store_isolation_level(isolation);
                }

                Ok(Box::new(ExecResult::empty()))
            }
            _ => Err(Self::unknown_setting(
                "SET",
                &stmt.name.value,
                Self::SET_NAMES,
            )),
        }
    }

    /// Parse an isolation level string into an IsolationLevel enum
    fn parse_isolation_level(level: &str) -> Result<crate::core::IsolationLevel> {
        use crate::core::IsolationLevel;
        match level {
            "READ COMMITTED" => Ok(IsolationLevel::ReadCommitted),
            "SNAPSHOT" | "SERIALIZABLE" | "REPEATABLE READ" => {
                Ok(IsolationLevel::SnapshotIsolation)
            }
            "READ UNCOMMITTED" => {
                // Treat as READ COMMITTED (closest supported level)
                Ok(IsolationLevel::ReadCommitted)
            }
            _ => Err(Error::internal(format!(
                "unsupported isolation level: '{}'. Supported: READ COMMITTED, SNAPSHOT, REPEATABLE READ, SERIALIZABLE",
                level
            ))),
        }
    }

    /// Execute PRAGMA statement
    pub(crate) fn execute_pragma(
        &self,
        stmt: &PragmaStatement,
        ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        let pragma_name = stmt.name.value.to_uppercase();

        match pragma_name.as_str() {
            "SNAPSHOT" => {
                // PRAGMA SNAPSHOT: Create a full backup snapshot of all tables.
                // Writes .bin files to snapshots/ directory. keep_snapshots limits retention.
                if stmt.value.is_some() {
                    return Err(Error::internal("PRAGMA SNAPSHOT does not accept values"));
                }

                {
                    let active_tx = self.active_transaction.lock();
                    if active_tx.is_some() {
                        return Err(Error::internal(
                            "PRAGMA SNAPSHOT cannot run inside a transaction. \
                             Commit or rollback first.",
                        ));
                    }
                }

                self.engine.create_snapshot()?;

                let columns = vec!["result".to_string()];
                let mut rows = RowVec::with_capacity(1);
                rows.push((
                    0,
                    Row::from_values(vec![Value::text("Snapshot created successfully")]),
                ));
                Ok(Box::new(ExecutorResult::new(columns, rows)))
            }
            "CHECKPOINT" => {
                // PRAGMA CHECKPOINT: Run the checkpoint cycle (seal hot to volumes,
                // persist manifests, compact, WAL truncate).
                if stmt.value.is_some() {
                    return Err(Error::internal("PRAGMA CHECKPOINT does not accept values"));
                }

                {
                    let active_tx = self.active_transaction.lock();
                    if active_tx.is_some() {
                        return Err(Error::internal(
                            "PRAGMA CHECKPOINT cannot run inside a transaction. \
                             Commit or rollback first.",
                        ));
                    }
                }

                self.engine.force_checkpoint_cycle()?;

                let columns = vec!["result".to_string()];
                let mut rows = RowVec::with_capacity(1);
                rows.push((
                    0,
                    Row::from_values(vec![Value::text("Checkpoint completed successfully")]),
                ));
                Ok(Box::new(ExecutorResult::new(columns, rows)))
            }
            "RESTORE" => {
                // PRAGMA RESTORE: Restore database from latest backup snapshot.
                // PRAGMA RESTORE = 'YYYYMMDD-HHMMSS.fff': Restore from specific snapshot.
                {
                    let active_tx = self.active_transaction.lock();
                    if active_tx.is_some() {
                        return Err(Error::internal(
                            "PRAGMA RESTORE cannot run inside a transaction. \
                             Commit or rollback first.",
                        ));
                    }
                }

                let timestamp = if let Some(ref value) = stmt.value {
                    Some(self.extract_pragma_string_value(value)?)
                } else {
                    None
                };

                let result_msg = self.engine.restore_snapshot(timestamp.as_deref())?;

                // Clear all query caches since all data has changed
                self.semantic_cache.clear();
                self.query_cache.clear();
                crate::executor::context::clear_block_answer_cache();

                let columns = vec!["result".to_string()];
                let mut rows = RowVec::with_capacity(1);
                rows.push((0, Row::from_values(vec![Value::text(&result_msg)])));
                Ok(Box::new(ExecutorResult::new(columns, rows)))
            }
            "DEDUP_SEGMENTS" => {
                let columns = vec!["message".to_string()];
                let mut rows = RowVec::with_capacity(1);
                rows.push((
                    0,
                    Row::from_values(vec![Value::text(
                        "Dedup segments is no longer needed (handled automatically)",
                    )]),
                ));
                Ok(Box::new(ExecutorResult::new(columns, rows)))
            }
            "SNAPSHOT_INTERVAL" | "CHECKPOINT_INTERVAL" => {
                let config = self.engine.config();
                let columns: Vec<String> = vec![pragma_name.to_lowercase().into()];

                if let Some(ref value) = stmt.value {
                    // Set mode: PRAGMA checkpoint_interval = 60
                    let new_value = self.extract_pragma_int_value(value)?;
                    if new_value < 0 {
                        return Err(Error::internal("checkpoint_interval must be non-negative"));
                    }
                    let mut new_config = config.clone();
                    new_config.persistence.checkpoint_interval = new_value as u32;
                    self.engine.update_engine_config(new_config)?;
                    let mut rows = RowVec::with_capacity(1);
                    rows.push((0, Row::from_values(vec![Value::Integer(new_value)])));
                    Ok(Box::new(ExecutorResult::new(columns, rows)))
                } else {
                    // Read mode: PRAGMA checkpoint_interval
                    let mut rows = RowVec::with_capacity(1);
                    rows.push((
                        0,
                        Row::from_values(vec![Value::Integer(
                            config.persistence.checkpoint_interval as i64,
                        )]),
                    ));
                    Ok(Box::new(ExecutorResult::new(columns, rows)))
                }
            }
            "COMPACT_THRESHOLD" => {
                let config = self.engine.config();
                let columns: Vec<String> = vec![pragma_name.to_lowercase().into()];

                if let Some(ref value) = stmt.value {
                    let new_value = self.extract_pragma_int_value(value)?;
                    if new_value < 0 {
                        return Err(Error::internal("compact_threshold must be non-negative"));
                    }
                    let mut new_config = config.clone();
                    new_config.persistence.compact_threshold = new_value as u32;
                    self.engine.update_engine_config(new_config)?;
                    let mut rows = RowVec::with_capacity(1);
                    rows.push((0, Row::from_values(vec![Value::Integer(new_value)])));
                    Ok(Box::new(ExecutorResult::new(columns, rows)))
                } else {
                    let mut rows = RowVec::with_capacity(1);
                    rows.push((
                        0,
                        Row::from_values(vec![Value::Integer(
                            config.persistence.compact_threshold as i64,
                        )]),
                    ));
                    Ok(Box::new(ExecutorResult::new(columns, rows)))
                }
            }
            "TARGET_VOLUME_ROWS" => {
                let config = self.engine.config();
                let columns: Vec<String> = vec![pragma_name.to_lowercase().into()];

                if let Some(ref value) = stmt.value {
                    let new_value = self.extract_pragma_int_value(value)?;
                    if new_value < 65536 {
                        return Err(Error::internal("target_volume_rows must be at least 65536"));
                    }
                    let mut new_config = config.clone();
                    new_config.persistence.target_volume_rows = new_value as usize;
                    self.engine.update_engine_config(new_config)?;
                    let mut rows = RowVec::with_capacity(1);
                    rows.push((0, Row::from_values(vec![Value::Integer(new_value)])));
                    Ok(Box::new(ExecutorResult::new(columns, rows)))
                } else {
                    let mut rows = RowVec::with_capacity(1);
                    rows.push((
                        0,
                        Row::from_values(vec![Value::Integer(
                            config.persistence.target_volume_rows as i64,
                        )]),
                    ));
                    Ok(Box::new(ExecutorResult::new(columns, rows)))
                }
            }
            "HOT_MAX_ROWS" | "HOT_MAX_BYTES" => {
                let config = self.engine.config();
                let columns: Vec<String> = vec![pragma_name.to_lowercase().into()];
                let is_rows = pragma_name == "HOT_MAX_ROWS";

                if let Some(ref value) = stmt.value {
                    let new_value = self.extract_pragma_int_value(value)?;
                    if new_value < 0 {
                        return Err(Error::internal(format!(
                            "{} must be non-negative",
                            pragma_name.to_lowercase()
                        )));
                    }
                    let mut new_config = config.clone();
                    if is_rows {
                        new_config.persistence.hot_max_rows = new_value as usize;
                    } else {
                        new_config.persistence.hot_max_bytes = new_value as usize;
                    }
                    self.engine.update_engine_config(new_config)?;
                    let mut rows = RowVec::with_capacity(1);
                    rows.push((0, Row::from_values(vec![Value::Integer(new_value)])));
                    Ok(Box::new(ExecutorResult::new(columns, rows)))
                } else {
                    let current = if is_rows {
                        config.persistence.hot_max_rows
                    } else {
                        config.persistence.hot_max_bytes
                    };
                    let mut rows = RowVec::with_capacity(1);
                    rows.push((0, Row::from_values(vec![Value::Integer(current as i64)])));
                    Ok(Box::new(ExecutorResult::new(columns, rows)))
                }
            }
            "MEMORY_STATS" => {
                if stmt.value.is_some() {
                    return Err(Error::internal(
                        "PRAGMA MEMORY_STATS does not accept values",
                    ));
                }

                let columns = vec![
                    "table_name".to_string(),
                    "hot_rows".to_string(),
                    "hot_bytes".to_string(),
                    "arena_slots".to_string(),
                    "arena_capacity_bytes".to_string(),
                    "chain_entries".to_string(),
                    "volume_bytes".to_string(),
                    "admission_waits".to_string(),
                ];

                let stats = self.engine.memory_stats();
                let mut rows = RowVec::with_capacity(stats.len());
                for (i, stat) in stats.into_iter().enumerate() {
                    rows.push((
                        i as i64,
                        Row::from_values(vec![
                            Value::text(&stat.table_name),
                            Value::Integer(stat.hot_rows as i64),
                            Value::Integer(stat.hot_bytes as i64),
                            Value::Integer(stat.arena_slots as i64),
                            Value::Integer(stat.arena_capacity_bytes as i64),
                            Value::Integer(stat.chain_entries as i64),
                            Value::Integer(stat.volume_bytes as i64),
                            Value::Integer(stat.admission_waits as i64),
                        ]),
                    ));
                }
                Ok(Box::new(ExecutorResult::new(columns, rows)))
            }
            "SYNC_MODE" => {
                let config = self.engine.config();
                let columns: Vec<String> = vec![pragma_name.to_lowercase().into()];

                if stmt.value.is_some() {
                    return Err(Error::NotSupported(
                        "sync_mode cannot be changed at runtime. Set it in the connection string: file:///path?sync_mode=none|normal|full".to_string(),
                    ));
                }
                let mut rows = RowVec::with_capacity(1);
                rows.push((
                    0,
                    Row::from_values(vec![Value::Integer(config.persistence.sync_mode as i64)]),
                ));
                Ok(Box::new(ExecutorResult::new(columns, rows)))
            }
            "WAL_FLUSH_TRIGGER" => {
                let config = self.engine.config();
                let columns: Vec<String> = vec![pragma_name.to_lowercase().into()];

                if stmt.value.is_some() {
                    return Err(Error::NotSupported(
                        "wal_flush_trigger cannot be changed at runtime. Set it in the connection string: file:///path?wal_flush_trigger=N".to_string(),
                    ));
                }
                let mut rows = RowVec::with_capacity(1);
                rows.push((
                    0,
                    Row::from_values(vec![Value::Integer(
                        config.persistence.wal_flush_trigger as i64,
                    )]),
                ));
                Ok(Box::new(ExecutorResult::new(columns, rows)))
            }
            "KEEP_SNAPSHOTS" => {
                let config = self.engine.config();
                let columns: Vec<String> = vec![pragma_name.to_lowercase().into()];

                if let Some(ref value) = stmt.value {
                    let new_value = self.extract_pragma_int_value(value)?;
                    if new_value < 0 {
                        return Err(Error::internal("keep_snapshots must be non-negative"));
                    }
                    let mut new_config = config.clone();
                    new_config.persistence.keep_snapshots = new_value as u32;
                    self.engine.update_engine_config(new_config)?;
                    let mut rows = RowVec::with_capacity(1);
                    rows.push((0, Row::from_values(vec![Value::Integer(new_value)])));
                    Ok(Box::new(ExecutorResult::new(columns, rows)))
                } else {
                    let mut rows = RowVec::with_capacity(1);
                    rows.push((
                        0,
                        Row::from_values(vec![Value::Integer(
                            config.persistence.keep_snapshots as i64,
                        )]),
                    ));
                    Ok(Box::new(ExecutorResult::new(columns, rows)))
                }
            }
            "HEAP_PROFILE" => {
                // Writes the heap profile, in gzipped pprof format, to the
                // file named; a build with the heap-profile feature only
                let Some(ref value) = stmt.value else {
                    return Err(Error::internal("PRAGMA HEAP_PROFILE needs a file path"));
                };
                let path = self.extract_pragma_string_value(value)?;
                let bytes = crate::heap_profile::write_heap_profile(&path)?;
                let mut rows = RowVec::with_capacity(1);
                rows.push((0, Row::from_values(vec![Value::Integer(bytes as i64)])));
                Ok(Box::new(ExecutorResult::new(
                    vec!["heap_profile_bytes".to_string()],
                    rows,
                )))
            }
            "QUERY_TIMEOUT" => {
                // This session's timeout in milliseconds for a statement whose
                // call sets none; zero runs them to their end
                if let Some(ref value) = stmt.value {
                    let negative = matches!(
                        value,
                        crate::parser::Expression::FloatLiteral(lit) if lit.value < 0.0
                    );
                    let timeout_ms = self.extract_pragma_int_value(value)?;
                    if negative || timeout_ms < 0 {
                        return Err(Error::invalid_argument(
                            "query_timeout must not be negative",
                        ));
                    }
                    self.set_query_timeout_ms(timeout_ms as u64);
                }
                let mut rows = RowVec::with_capacity(1);
                rows.push((
                    0,
                    Row::from_values(vec![Value::Integer(self.query_timeout_ms() as i64)]),
                ));
                Ok(Box::new(ExecutorResult::new(
                    vec!["query_timeout".to_string()],
                    rows,
                )))
            }
            "GROUP_CACHE_MB" => {
                // Budget of the decoded row-group column cache, in megabytes;
                // zero disables it
                use crate::storage::volume::group_cache::DECODED_GROUPS;
                let columns: Vec<String> = vec![pragma_name.to_lowercase().into()];
                if let Some(ref value) = stmt.value {
                    let mb = self.extract_pragma_int_value(value)?;
                    if mb < 0 {
                        return Err(Error::internal("group_cache_mb must not be negative"));
                    }
                    DECODED_GROUPS.set_budget_bytes((mb as usize).saturating_mul(1024 * 1024));
                }
                let mut rows = RowVec::with_capacity(1);
                rows.push((
                    0,
                    Row::from_values(vec![Value::Integer(
                        (DECODED_GROUPS.budget_bytes() / (1024 * 1024)) as i64,
                    )]),
                ));
                Ok(Box::new(ExecutorResult::new(columns, rows)))
            }
            "INDEX_CACHE_MB" | "INDEX_BUILD_MB" => {
                // Budgets of the secondary index side files, in megabytes:
                // the pages readers hold and cache, and the workspaces of
                // the builds in flight; a request over a budget is refused
                use crate::storage::volume::secondary::{INDEX_BUILDS, INDEX_PAGES};
                let columns: Vec<String> = vec![pragma_name.to_lowercase().into()];
                let pages = pragma_name == "INDEX_CACHE_MB";
                if let Some(ref value) = stmt.value {
                    let mb = self.extract_pragma_int_value(value)?;
                    if mb < 0 {
                        return Err(Error::internal(format!(
                            "{} must not be negative",
                            pragma_name.to_lowercase()
                        )));
                    }
                    let bytes = (mb as u64).saturating_mul(1024 * 1024);
                    if pages {
                        INDEX_PAGES.set_budget_bytes(bytes);
                    } else {
                        INDEX_BUILDS.set_budget_bytes(bytes);
                    }
                }
                let budget = if pages {
                    INDEX_PAGES.stats().budget_bytes
                } else {
                    INDEX_BUILDS.stats().budget_bytes
                };
                let mut rows = RowVec::with_capacity(1);
                rows.push((
                    0,
                    Row::from_values(vec![Value::Integer((budget / (1024 * 1024)) as i64)]),
                ));
                Ok(Box::new(ExecutorResult::new(columns, rows)))
            }
            "INDEX_BACKFILL" => {
                // PRAGMA INDEX_BACKFILL [= n]: builds side files for up to n
                // volumes the query path cannot serve, all of them by default
                let limit = match stmt.value {
                    Some(ref value) => {
                        let n = self.extract_pragma_int_value(value)?;
                        if n < 0 {
                            return Err(Error::internal("index_backfill must not be negative"));
                        }
                        n as usize
                    }
                    None => usize::MAX,
                };
                let report = self.engine.backfill_side_files(limit)?;
                let columns: Vec<String> = [
                    "examined",
                    "built",
                    "refused",
                    "discarded",
                    "failed",
                    "left",
                ]
                .iter()
                .map(|c| c.to_string())
                .collect();
                let mut rows = RowVec::with_capacity(1);
                rows.push((
                    0,
                    Row::from_values(vec![
                        Value::Integer(report.examined as i64),
                        Value::Integer(report.built as i64),
                        Value::Integer(report.refused as i64),
                        Value::Integer(report.discarded as i64),
                        Value::Integer(report.failed as i64),
                        Value::Integer(report.left as i64),
                    ]),
                ));
                Ok(Box::new(ExecutorResult::new(columns, rows)))
            }
            "INDEX_READ_STATS" => {
                // One row: what the reads through side files did since the
                // process started
                if stmt.value.is_some() {
                    return Err(Error::internal(
                        "PRAGMA INDEX_READ_STATS does not accept values",
                    ));
                }
                let snapshot = crate::storage::volume::secondary::READS.snapshot();
                let columns: Vec<String> =
                    snapshot.iter().map(|(name, _)| name.to_string()).collect();
                let mut rows = RowVec::with_capacity(1);
                rows.push((
                    0,
                    Row::from_values(
                        snapshot
                            .iter()
                            .map(|(_, value)| Value::Integer(*value as i64))
                            .collect(),
                    ),
                ));
                Ok(Box::new(ExecutorResult::new(columns, rows)))
            }
            "INDEX_STATS" => {
                // One row per ledger of the secondary index side files
                use crate::storage::volume::secondary::{
                    BUILDS_FAILED, INDEX_BUILDS, INDEX_DIRECTORIES, INDEX_PAGES, SIDES_DISCARDED,
                };
                if stmt.value.is_some() {
                    return Err(Error::internal("PRAGMA INDEX_STATS does not accept values"));
                }
                let columns = vec![
                    "ledger".to_string(),
                    "budget_bytes".to_string(),
                    "charged_bytes".to_string(),
                    "peak_bytes".to_string(),
                    "refused".to_string(),
                    "cached_pages".to_string(),
                    "loads".to_string(),
                    "hits".to_string(),
                    "evictions".to_string(),
                    "over_budget".to_string(),
                    "builds_failed".to_string(),
                    "sides_discarded".to_string(),
                ];
                let pages = INDEX_PAGES.stats();
                let builds = INDEX_BUILDS.stats();
                let directories = INDEX_DIRECTORIES.stats();
                let ledger = |name: &str,
                              budget: u64,
                              charged: usize,
                              peak: usize,
                              refused: u64,
                              rest: [i64; 7]| {
                    let mut values = vec![
                        Value::text(name),
                        Value::Integer(budget as i64),
                        Value::Integer(charged as i64),
                        Value::Integer(peak as i64),
                        Value::Integer(refused as i64),
                    ];
                    values.extend(rest.into_iter().map(Value::Integer));
                    Row::from_values(values)
                };
                let mut rows = RowVec::with_capacity(3);
                rows.push((
                    0,
                    ledger(
                        "index_cache",
                        pages.budget_bytes,
                        pages.charged_bytes,
                        pages.peak_bytes,
                        pages.refused,
                        [
                            pages.cached_pages as i64,
                            pages.loads as i64,
                            pages.hits as i64,
                            pages.evictions as i64,
                            pages.over_budget as i64,
                            0,
                            0,
                        ],
                    ),
                ));
                rows.push((
                    1,
                    ledger(
                        "index_builds",
                        builds.budget_bytes,
                        builds.charged_bytes,
                        builds.peak_bytes,
                        builds.refused,
                        [
                            0,
                            0,
                            0,
                            0,
                            0,
                            BUILDS_FAILED.load(std::sync::atomic::Ordering::Relaxed) as i64,
                            SIDES_DISCARDED.load(std::sync::atomic::Ordering::Relaxed) as i64,
                        ],
                    ),
                ));
                rows.push((
                    2,
                    ledger(
                        "index_directories",
                        directories.budget_bytes,
                        directories.charged_bytes,
                        directories.peak_bytes,
                        directories.refused,
                        [0; 7],
                    ),
                ));
                Ok(Box::new(ExecutorResult::new(columns, rows)))
            }
            "GROUP_CACHE_STATS" => {
                if stmt.value.is_some() {
                    return Err(Error::internal(
                        "PRAGMA GROUP_CACHE_STATS does not accept values",
                    ));
                }
                let stats = crate::storage::volume::group_cache::DECODED_GROUPS.stats();
                let columns = vec![
                    "budget_bytes".to_string(),
                    "bytes".to_string(),
                    "entries".to_string(),
                    "hits".to_string(),
                    "misses".to_string(),
                ];
                let mut rows = RowVec::with_capacity(1);
                rows.push((
                    0,
                    Row::from_values(vec![
                        Value::Integer(stats.budget_bytes as i64),
                        Value::Integer(stats.bytes as i64),
                        Value::Integer(stats.entries as i64),
                        Value::Integer(stats.hits as i64),
                        Value::Integer(stats.misses as i64),
                    ]),
                ));
                Ok(Box::new(ExecutorResult::new(columns, rows)))
            }
            "VOLUME_STATS" => {
                if stmt.value.is_some() {
                    return Err(Error::internal(
                        "PRAGMA VOLUME_STATS does not accept values",
                    ));
                }

                let columns = vec![
                    "table_name".to_string(),
                    "segment_id".to_string(),
                    "tier".to_string(),
                    "row_count".to_string(),
                    "memory_bytes".to_string(),
                    "idle_cycles".to_string(),
                    "tombstones".to_string(),
                ];

                let stats = self.engine.volume_stats();
                let mut rows = RowVec::with_capacity(stats.len());
                for (i, (table, seg_id, tier, row_count, mem, idle, ts)) in
                    stats.into_iter().enumerate()
                {
                    rows.push((
                        i as i64,
                        Row::from_values(vec![
                            Value::text(&table),
                            Value::Integer(seg_id as i64),
                            Value::text(tier),
                            Value::Integer(row_count as i64),
                            Value::Integer(mem as i64),
                            Value::Integer(idle as i64),
                            Value::Integer(ts as i64),
                        ]),
                    ));
                }
                Ok(Box::new(ExecutorResult::new(columns, rows)))
            }
            "VERIFY" => {
                if stmt.value.is_some() {
                    return Err(Error::internal("PRAGMA VERIFY does not accept values"));
                }
                use crate::storage::volume::io::VolumeCheck;
                let columns = vec![
                    "table_name".to_string(),
                    "segment_id".to_string(),
                    "status".to_string(),
                    "blocks".to_string(),
                    "detail".to_string(),
                ];
                let checks = self.engine.verify_volumes();
                let mut rows = RowVec::with_capacity(checks.len());
                for (i, (table, seg_id, check)) in checks.into_iter().enumerate() {
                    let (status, blocks, detail) = match check {
                        VolumeCheck::Verified { blocks } => ("ok", blocks as i64, None),
                        VolumeCheck::Damaged(why) => ("damaged", 0, Some(why)),
                        VolumeCheck::Unreadable(why) => ("unreadable", 0, Some(why)),
                        VolumeCheck::Failed(why) => ("failed", 0, Some(why)),
                    };
                    rows.push((
                        i as i64,
                        Row::from_values(vec![
                            Value::text(&table),
                            Value::Integer(seg_id as i64),
                            Value::text(status),
                            Value::Integer(blocks),
                            detail.map_or(Value::Null(DataType::Text), Value::text),
                        ]),
                    ));
                }
                Ok(Box::new(ExecutorResult::new(columns, rows)))
            }
            "VACUUM" => {
                if stmt.value.is_some() {
                    return Err(Error::internal("PRAGMA VACUUM does not accept values"));
                }
                // Delegate to the unified VACUUM implementation (no table filter)
                let vacuum_stmt = crate::parser::ast::VacuumStatement {
                    token: stmt.token.clone(),
                    table_name: None,
                };
                self.execute_vacuum(&vacuum_stmt, ctx)
            }
            _ => Err(Self::unknown_setting(
                "PRAGMA",
                &stmt.name.value,
                Self::PRAGMA_NAMES,
            )),
        }
    }

    /// Execute VACUUM statement — manual cleanup of deleted rows and index compaction
    ///
    /// VACUUM aggressively reclaims storage by removing deleted rows, pruning old
    /// version chains, and cleaning up stale transaction metadata. Unlike background
    /// cleanup (which uses a 5-minute retention), VACUUM uses zero retention so all
    /// historical versions not needed by active transactions are removed.
    ///
    /// Safety: `cleanup_deleted_rows` and `cleanup_old_previous_versions_with_retention`
    /// check active transaction visibility before removing any version, so concurrent
    /// readers are never disrupted. However, AS OF TIMESTAMP queries that reference
    /// timestamps before the VACUUM will no longer work — this is intentional.
    pub(crate) fn execute_vacuum(
        &self,
        stmt: &VacuumStatement,
        _ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        // VACUUM must not run inside an explicit transaction
        let active_tx = self.active_transaction.lock();
        if active_tx.is_some() {
            return Err(Error::internal(
                "VACUUM cannot be executed within an active transaction",
            ));
        }
        drop(active_tx);

        let retention = std::time::Duration::ZERO;
        let table_name = stmt.table_name.as_ref().map(|id| id.value_lower.as_str());

        let cleaned = self.engine.vacuum(table_name, retention)?;

        let columns = vec![
            "deleted_rows_cleaned".to_string(),
            "old_versions_cleaned".to_string(),
            "transactions_cleaned".to_string(),
        ];
        let mut rows = RowVec::with_capacity(1);
        rows.push((
            0,
            Row::from_values(vec![
                Value::Integer(cleaned.0 as i64),
                Value::Integer(cleaned.1 as i64),
                Value::Integer(cleaned.2 as i64),
            ]),
        ));
        Ok(Box::new(ExecutorResult::new(columns, rows)))
    }

    /// Extract integer value from PRAGMA value expression
    fn extract_pragma_int_value(&self, value: &crate::parser::Expression) -> Result<i64> {
        match value {
            crate::parser::Expression::IntegerLiteral(lit) => Ok(lit.value),
            crate::parser::Expression::FloatLiteral(lit) => Ok(lit.value as i64),
            _ => Err(Error::internal("PRAGMA value must be an integer")),
        }
    }

    fn extract_pragma_string_value(&self, value: &crate::parser::Expression) -> Result<String> {
        match value {
            crate::parser::Expression::StringLiteral(lit) => Ok(lit.value.to_string()),
            _ => Err(Error::internal(
                "PRAGMA value must be a quoted string, e.g. 'YYYYMMDD-HHMMSS.fff'",
            )),
        }
    }

    /// Execute SAVEPOINT statement
    pub(crate) fn execute_savepoint(
        &self,
        stmt: &SavepointStatement,
        _ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        let mut active_tx = self.active_transaction.lock();

        if let Some(ref mut tx_state) = *active_tx {
            // Create savepoint in the transaction
            tx_state
                .transaction
                .create_savepoint(&stmt.savepoint_name.value)?;
            Ok(Box::new(ExecResult::empty()))
        } else {
            // No active transaction - return error
            Err(Error::internal(
                "SAVEPOINT can only be used within a transaction (after BEGIN)",
            ))
        }
    }

    /// Execute RELEASE SAVEPOINT statement
    pub(crate) fn execute_release_savepoint(
        &self,
        stmt: &ReleaseSavepointStatement,
        _ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        let mut active_tx = self.active_transaction.lock();

        if let Some(ref mut tx_state) = *active_tx {
            tx_state
                .transaction
                .release_savepoint(&stmt.savepoint_name.value)?;
            Ok(Box::new(ExecResult::empty()))
        } else {
            Err(Error::internal(
                "RELEASE SAVEPOINT can only be used within a transaction (after BEGIN)",
            ))
        }
    }
}
