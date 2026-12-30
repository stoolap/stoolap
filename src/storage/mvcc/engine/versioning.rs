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

//! System versioning in the catalog: the statements that begin and end a
//! table's history, what the table and its history table refuse while it
//! lasts, and the stamp an open goes on from.

use super::catalog::{close_and_settle, new_table_store};
use super::indexes::index_metadata;
use super::*;
use crate::core::{history_base_name, history_table_name, SchemaColumn, VALID_FROM, VALID_TO};
use crate::storage::volume::manifest::SegmentManager;
use parking_lot::FairMutexGuard;

type Schemas = KeyMap<String, CompactArc<Schema>>;

/// A record of a schema change: its table, operation and data
type DdlRecord = (String, WALOperationType, Vec<u8>);

/// The table whose history table `name`, lower case, is: one of the name
/// before the suffix that is system-versioned
pub(super) fn history_base<'a>(schemas: &Schemas, name: &'a str) -> Option<&'a str> {
    history_base_name(name)
        .filter(|base| schemas.get(*base).is_some_and(|table| table.is_versioned()))
}

/// The error of `what` on history table `history`
pub(crate) fn history_refused(history: &str, what: &str) -> Error {
    let base = history_base_name(history).unwrap_or(history);
    Error::invalid_argument(format!(
        "{what} is refused on '{history}': it holds the history of system-versioned table \
         '{base}', which alone writes it"
    ))
}

/// The error of `what` on the system-versioned table `table`
pub(crate) fn versioned_refused(table: &str, what: &str) -> Error {
    Error::invalid_argument(format!(
        "{what} is refused on '{table}' while it is system-versioned; \
         ALTER TABLE {table} DROP SYSTEM VERSIONING first"
    ))
}

/// An error when `name`, lower case, is a history table
pub(super) fn refuse_on_history(schemas: &Schemas, name: &str, what: &str) -> Result<()> {
    match history_base(schemas, name) {
        Some(_) => Err(history_refused(name, what)),
        None => Ok(()),
    }
}

/// An error when `name`, lower case, is a history table or a table that
/// keeps one
pub(super) fn refuse_on_versioned(schemas: &Schemas, name: &str, what: &str) -> Result<()> {
    refuse_on_history(schemas, name, what)?;
    match schemas.get(name) {
        Some(table) if table.is_versioned() => Err(versioned_refused(&table.table_name, what)),
        _ => Ok(()),
    }
}

/// An error in a build whose commits write no history yet
fn check_supported() -> Result<()> {
    match cfg!(feature = "test-failpoints") {
        true => Ok(()),
        false => Err(Error::NotSupported(
            "SYSTEM VERSIONING is not supported yet".to_string(),
        )),
    }
}

/// The table that holds the history of `table`: its columns, none of them
/// constrained, and the time each row began and ended
fn history_schema(table: &Schema) -> Schema {
    let kept = table.visible_columns().map(|(at, column)| {
        let mut kept = SchemaColumn::new(at, &column.name, column.data_type, true, false);
        kept.vector_dimensions = column.vector_dimensions;
        kept
    });
    let mut columns: Vec<SchemaColumn> = kept.collect();
    for name in [VALID_FROM, VALID_TO] {
        let id = columns.len();
        columns.push(SchemaColumn::new(
            id,
            name,
            DataType::Timestamp,
            true,
            false,
        ));
    }
    Schema::new(history_table_name(&table.table_name), columns)
}

/// A table made whole, its files too, that no statement can reach yet
struct NewTable {
    schema: CompactArc<Schema>,
    store: Arc<VersionStore>,
    mgr: Option<Arc<SegmentManager>>,
}

/// The record that states table `schema` whole
fn schema_record(schema: &Schema, mgr: Option<&SegmentManager>) -> DdlRecord {
    let mut data = MVCCEngine::serialize_schema(schema);
    write_catalog_trailer(&mut data, mgr.and_then(|mgr| mgr.table_id()), None);
    (
        schema.table_name.clone(),
        WALOperationType::CreateTable,
        data,
    )
}

impl MVCCEngine {
    /// The turn a versioned commit holds, for a statement that begins, ends
    /// or changes the columns of a history. Taken before the DDL guard: a
    /// commit that holds the turn may wait for the guard, never the other
    /// way round
    pub(crate) fn versioning_turn(&self) -> Result<FairMutexGuard<'_, ()>> {
        self.registry
            .check_versioned_turn("DDL changing system versioning or its history")?;
        Ok(self.registry.versioned_turn())
    }

    /// Whether a table may be system-versioned; false costs a statement no
    /// look at a schema
    #[inline]
    pub(crate) fn has_versioned_tables(&self) -> bool {
        self.registry.versioned.load(Ordering::Acquire)
    }

    /// Whether `table_name` is system-versioned
    pub(crate) fn is_versioned_table(&self, table_name: &str) -> bool {
        self.has_versioned_tables()
            && (self.schemas.read())
                .get(to_lowercase_cow(table_name).as_ref())
                .is_some_and(|table| table.is_versioned())
    }

    /// An error when `table_name` is a history table; `what` is what the
    /// statement does to it
    pub(crate) fn refuse_history_change(&self, table_name: &str, what: &str) -> Result<()> {
        let name = to_lowercase_cow(table_name);
        // Every write asks once a table was versioned: most names answer alone
        if history_base_name(name.as_ref()).is_none() {
            return Ok(());
        }
        refuse_on_history(&self.schemas.read(), name.as_ref(), what)
    }

    /// An error when `table_name` is system-versioned and `column`, to be
    /// added to it, takes a name its history uses
    pub(crate) fn check_history_takes(&self, table_name: &str, column: &str) -> Result<()> {
        let taken = [VALID_FROM, VALID_TO].contains(&to_lowercase_cow(column).as_ref());
        match taken && self.is_versioned_table(table_name) {
            true => Err(Error::invalid_argument(format!(
                "ADD COLUMN '{column}' is refused on '{table_name}': it takes a name the \
                 table's history uses"
            ))),
            false => Ok(()),
        }
    }

    /// An error when `table_name` is system-versioned or a history table.
    /// The log's replay asks nothing: what it applies was taken when made
    pub(crate) fn refuse_versioned_change(&self, table_name: &str, what: &str) -> Result<()> {
        if self.should_skip_wal() {
            return Ok(());
        }
        let name = to_lowercase_cow(table_name);
        refuse_on_versioned(&self.schemas.read(), name.as_ref(), what)
    }

    /// Creates table `schema` with its history table, both or neither: they
    /// are logged under one marker and only then in reach of a statement.
    /// The caller holds the turn and the DDL guard
    pub(crate) fn create_versioned_table(
        &self,
        mut schema: Schema,
        indexes: &[NewIndex],
    ) -> Result<()> {
        check_supported()?;
        self.validate_schema(&schema)?;
        if self.schemas.read().contains_key(&schema.table_name_lower) {
            return Err(Error::TableAlreadyExists(schema.table_name_lower.clone()));
        }
        self.check_versionable(&schema)?;
        // Counts as an open transaction until the tables are in reach
        let mut tx = self.begin_transaction()?;
        let since = self.registry.take_stamp();
        schema.add_column(SchemaColumn::versioning(schema.columns.len(), since))?;
        let history = self.new_history(&schema)?;
        let table = match self.new_table(schema, indexes) {
            Ok(table) => table,
            Err(error) => {
                self.discard_table(&history);
                return Err(error);
            }
        };
        if let Err(error) = self.record_tables(tx.id(), &[&table, &history], None) {
            // A record that may have reached the log keeps its files: the
            // next open decides, and removes what no table names
            if !matches!(error, Error::WalOutcomeUnknown { .. }) {
                self.discard_table(&table);
                self.discard_table(&history);
            }
            return Err(error);
        }
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::versioning_recorded();
        self.publish_tables(vec![table, history]);
        tx.commit()
    }

    /// Begins the history of `table_name` for transaction `txn_id`: the rows
    /// it holds start at a stamp above every commit they came from. The
    /// table closes, the commits begun on it end, the stamp is taken, the
    /// history table and the new column are logged under one marker, then
    /// both are published. The caller holds the turn and the DDL guard
    pub(crate) fn add_system_versioning(&self, table_name: &str, txn_id: i64) -> Result<()> {
        check_supported()?;
        self.check_table_writable(table_name)?;
        let name = to_lowercase_cow(table_name);
        let store = self.get_version_store(name.as_ref())?;
        let current = store.schema();
        // As a RENAME may leave it; no history table is one of no name
        if name.is_empty() {
            return Err(Error::NotSupported(
                "SYSTEM VERSIONING on a table with an empty name; rename the table first"
                    .to_string(),
            ));
        }
        // A raw CREATE may give the two names apart; the history table is
        // named after the one and found by the other
        if current.table_name.to_lowercase() != *name || current.table_name_lower != *name {
            return Err(Error::NotSupported(format!(
                "SYSTEM VERSIONING on '{table_name}': its schema names it '{}'; rename the \
                 table first",
                current.table_name
            )));
        }
        self.check_versionable(&current)?;
        // A creation still to be undone would leave the history table alone
        if !self.creating_txns.lock().is_empty() {
            return Err(Error::NotSupported(format!(
                "ADD SYSTEM VERSIONING on '{table_name}' while an open transaction has created \
                 a table; try again once it ends"
            )));
        }
        let versioned = |since| {
            let mut schema = Schema::clone(&current);
            schema.add_column(SchemaColumn::versioning(schema.columns.len(), since))?;
            Ok::<_, Error>(schema)
        };
        // Whether the volumes map does not turn on the stamp, still to be taken
        let unstamped = versioned(chrono::Utc::now())?;
        self.check_column_change(table_name, &unstamped, ColumnEvent::Added(VALID_FROM))?;

        let mut change = self.begin_column_change(name.as_ref())?;
        let closed = close_and_settle(
            &self.version_stores,
            &self.segment_managers,
            &self.persistence,
            &self.registry,
            name.as_ref(),
        )?;
        if store.published_early_by_any() {
            return Err(Error::TableHasOpenTransactionRows {
                table: name.to_string(),
            });
        }
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::versioning_settled();
        let schema = CompactArc::new(versioned(self.registry.take_stamp())?);
        let mgr = self.segment_managers.read().get(name.as_ref()).cloned();
        let history = self.new_history(&schema)?;
        let restated = schema_record(&schema, mgr.as_deref());
        let lsn = match self.record_tables(txn_id, &[&history], Some(restated)) {
            Ok(lsn) => lsn,
            Err(error) => {
                if matches!(error, Error::WalOutcomeUnknown { .. }) {
                    // The records may replay: the table stays closed until
                    // the next open decides
                    change.mark_changed();
                    closed.keep_closed();
                } else {
                    self.discard_table(&history);
                }
                return Err(error);
            }
        };
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::versioning_recorded();
        change.mark_changed();
        // The history table comes in reach last: whoever finds it finds its
        // table versioned, and takes it for no ordinary one
        let published = self.publish_versioning(name.as_ref(), &store, schema, lsn);
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::versioning_published();
        self.publish_tables(vec![history]);
        if let Err(error) = published {
            closed.keep_closed();
            return Err(Error::internal(format!(
                "SYSTEM VERSIONING of table '{table_name}' is durable but could not complete: \
                 {error}; the table stays closed until the database reopens"
            )));
        }
        drop(closed);
        change.finish();
        Ok(())
    }

    /// Ends the history of `table_name`: the hidden column goes, and the
    /// history table stays as an ordinary table. The caller holds the turn
    /// and the DDL guard
    pub(crate) fn drop_system_versioning(&self, table_name: &str) -> Result<()> {
        let schema = self.get_table_schema(table_name)?;
        let Some((_, column)) = schema.versioning_column() else {
            return Err(Error::invalid_argument(format!(
                "table '{table_name}' is not system-versioned"
            )));
        };
        self.drop_column_logged(table_name, &column.name)?;
        let history = history_table_name(table_name);
        if let Some(store) = self.version_stores.read().get(&history) {
            store.set_managed_history(false);
        }
        self.ddl.changed(&[history.as_str()]);
        Ok(())
    }

    /// Applies the record at `lsn` that states a table the log already made
    /// with the hidden column it lacks: the rows and the schema take it. A
    /// table that has it, from this record or a copy, is left as it is
    pub(super) fn replay_versioning(&self, schema: Schema, lsn: u64) -> Result<()> {
        let name = schema.table_name_lower.clone();
        let store = self.get_version_store(&name)?;
        if store.schema().is_versioned() {
            return Ok(());
        }
        store.close_for_column_change();
        let published = self.publish_versioning(&name, &store, CompactArc::new(schema), Some(lsn));
        store.open_after_column_change();
        published
    }

    /// Gives the closed table `name` its hidden column, in `schema`: the hot
    /// rows, the schema and the volumes' mappings. `lsn` is the record's,
    /// which the manifest may hold already
    fn publish_versioning(
        &self,
        name: &str,
        store: &VersionStore,
        schema: CompactArc<Schema>,
        lsn: Option<u64>,
    ) -> Result<()> {
        self.registry.versioned.store(true, Ordering::Release);
        store.publish_columns(schema, None);
        self.refresh_schema_cache(name)?;
        let mgr = self.segment_managers.read().get(name).cloned();
        if let Some(mgr) = mgr.filter(|mgr| lsn.is_none_or(|lsn| lsn > mgr.ddl_recorded_lsn())) {
            let version = self.ddl.schema_epoch.load(Ordering::Acquire);
            mgr.record_column_add(VALID_FROM, version, lsn);
        }
        self.refresh_column_mappings(name)
    }

    /// An error unless `schema` can keep a history: it has the key a history
    /// row is matched by, and the names the history takes are free
    fn check_versionable(&self, schema: &Schema) -> Result<()> {
        let table = schema.table_name.as_str();
        if schema.is_versioned() {
            return Err(Error::invalid_argument(format!(
                "table '{table}' is already system-versioned"
            )));
        }
        let schemas = self.schemas.read();
        refuse_on_history(&schemas, &schema.table_name_lower, "SYSTEM VERSIONING")?;
        if schema.pk_column_index().is_none() || schema.primary_key_indices().len() != 1 {
            return Err(Error::NotSupported(format!(
                "SYSTEM VERSIONING on '{table}': it needs a PRIMARY KEY of one INTEGER column, \
                 which a history row is matched to its table by"
            )));
        }
        for name in [VALID_FROM, VALID_TO] {
            if schema.has_column(name) {
                return Err(Error::invalid_argument(format!(
                    "SYSTEM VERSIONING on '{table}': its column '{name}' takes a name the \
                     history uses"
                )));
            }
        }
        let history = history_table_name(table);
        let taken = match schemas.contains_key(&history) {
            true => "table",
            false if self.views.read().contains_key(&history) => "view",
            false => return Ok(()),
        };
        Err(Error::invalid_argument(format!(
            "SYSTEM VERSIONING on '{table}': a {taken} named '{history}' exists, the name its \
             history table takes"
        )))
    }

    /// The history table of `table`, indexed on its primary key's column
    fn new_history(&self, table: &Schema) -> Result<NewTable> {
        let schema = history_schema(table);
        check_new_table(&schema)?;
        let key = table
            .pk_column_index()
            .and_then(|at| table.columns.get(at))
            .ok_or_else(|| Error::internal("a versioned table without its key"))?;
        let index = NewIndex {
            name: format!("history_{}_{}", table.table_name, key.name),
            columns: vec![key.name.clone()],
            unique: false,
        };
        let history = self.new_table(schema, &[index])?;
        history.store.set_managed_history(true);
        Ok(history)
    }

    fn new_table(&self, schema: Schema, indexes: &[NewIndex]) -> Result<NewTable> {
        let store = new_table_store(&schema, &self.registry, indexes)?;
        let mgr = create_table_files(&self.persistence, &schema.table_name_lower)?;
        Ok(NewTable {
            schema: CompactArc::new(schema),
            store,
            mgr,
        })
    }

    /// Removes the files of a table that was never in reach
    fn discard_table(&self, table: &NewTable) {
        let name = &table.schema.table_name_lower;
        let removed = remove_dropped_table_files(&self.persistence, name, table.mgr.as_deref());
        if let Err(error) = removed {
            eprintln!("Warning: files of table '{name}', not created, remain: {error}");
        }
    }

    /// Logs `tables`, each with its indexes, then `restated`, under the one
    /// marker of transaction `txn_id`, and gives each index its record's
    /// LSN as its identity. The last record's LSN, None without a log
    fn record_tables(
        &self,
        txn_id: i64,
        tables: &[&NewTable],
        restated: Option<DdlRecord>,
    ) -> Result<Option<u64>> {
        let mut records = Vec::new();
        let mut indexes = Vec::new();
        for table in tables {
            let name = &table.schema.table_name;
            records.push(schema_record(&table.schema, table.mgr.as_deref()));
            table.store.for_each_index(|index, _| {
                if index.index_type() != crate::core::IndexType::PrimaryKey {
                    indexes.push((records.len(), &table.store, index.name().to_string()));
                    let data = index_metadata(&**index, name, None).serialize();
                    records.push((name.clone(), WALOperationType::CreateIndex, data));
                }
                Ok(())
            })?;
        }
        records.extend(restated);
        let lsns = match self.persistence.as_ref() {
            Some(pm) if pm.is_enabled() => pm.record_ddl_transaction(txn_id, records)?,
            _ => Vec::new(),
        };
        for (at, store, name) in indexes {
            let identity = lsns.get(at).copied();
            store.set_index_identity(&name, identity.unwrap_or_else(next_memory_index_identity));
        }
        Ok(lsns.last().copied())
    }

    /// Puts `tables` in reach of every statement at once
    fn publish_tables(&self, tables: Vec<NewTable>) {
        self.registry.versioned.store(true, Ordering::Release);
        let mut schemas = self.schemas.write();
        let mut stores = self.version_stores.write();
        let mut managers = self.segment_managers.write();
        let mut names = Vec::with_capacity(tables.len());
        for NewTable { schema, store, mgr } in tables {
            let name = schema.table_name_lower.clone();
            managers.extend(mgr.map(|mgr| (name.clone(), mgr)));
            stores.insert(name.clone(), store);
            schemas.insert(name.clone(), schema);
            names.push(name);
        }
        drop((stores, managers));
        for name in &names {
            self.ddl.changed_table(&schemas, name);
        }
    }

    /// Raises the time history opens at, and the time a commit stamp is
    /// above, to the largest stamp a system-versioned table or its history
    /// table holds: the clock may have been set back since it was taken.
    /// Called once the rows are loaded and the volumes mapped
    pub(super) fn resume_stamps(&self) {
        {
            let schemas = self.schemas.read();
            for (name, store) in self.version_stores.read().iter() {
                store.set_managed_history(history_base(&schemas, name).is_some());
            }
        }
        let versioned: Vec<CompactArc<Schema>> = (self.schemas.read().values())
            .filter(|schema| schema.is_versioned())
            .cloned()
            .collect();
        self.registry
            .versioned
            .store(!versioned.is_empty(), Ordering::Release);
        let mut largest = None;
        for schema in versioned {
            let history = history_table_name(&schema.table_name);
            largest = largest
                .max(schema.versioned_since())
                .max(self.largest_timestamp(&schema.table_name_lower, VALID_FROM))
                .max(self.largest_timestamp(&history, VALID_TO));
        }
        if let Some(stamp) = largest.and_then(|stamp| stamp.timestamp_nanos_opt()) {
            self.registry.resume_history_at(stamp);
        }
    }

    /// The largest time column `column` of table `name` holds, in a hot row
    /// or in a volume; one of a row deleted since counts too
    fn largest_timestamp(&self, name: &str, column: &str) -> Option<chrono::DateTime<chrono::Utc>> {
        let store = self.version_stores.read().get(name).cloned()?;
        let at = store.schema().get_column_index(column)?;
        let hot = store.largest_timestamp(at);
        let mgr = self.segment_managers.read().get(name).cloned();
        let volumes = mgr.map(|mgr| mgr.get_volumes_newest_first_lazy());
        let sealed = volumes.iter().flat_map(|volumes| volumes.iter());
        let sealed = sealed.filter_map(|(_, segment)| {
            let at = segment.mapping.volume_column(&segment.volume, column)?;
            match segment.volume.meta.zone_maps.get(at)?.max {
                Value::Timestamp(time) => Some(time),
                _ => None,
            }
        });
        hot.max(sealed.max())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A write to an ordinary table beside a system-versioned one asks for
    /// nothing a DDL statement may hold
    #[test]
    fn a_name_no_history_table_has_is_answered_without_the_catalog() {
        let engine = Arc::new(MVCCEngine::in_memory());
        let held = engine.schemas.write();
        let (send, answered) = std::sync::mpsc::channel();
        let asking = Arc::clone(&engine);
        let asked = std::thread::spawn(move || {
            for name in ["t", "History", "_history", "t_history_of"] {
                let answer = asking.refuse_history_change(name, "a write");
                send.send(answer.is_ok()).unwrap();
            }
        });
        for _ in 0..4 {
            let answer = answered.recv_timeout(std::time::Duration::from_secs(30));
            assert_eq!(answer, Ok(true));
        }
        drop(held);
        asked.join().unwrap();
    }
}
