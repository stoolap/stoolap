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

//! ALTER TABLE ADD COLUMN: the column goes to the end of the table, and of
//! its history table when it keeps one, both or neither.

use super::*;
use crate::core::{history_table_name, SchemaColumn};
use crate::storage::volume::manifest::ColumnSchemaChange;

/// A table that takes the column
struct Growing {
    name: String,
    column: SchemaColumn,
    /// The schema a refused addition puts back
    previous: CompactArc<Schema>,
    change: ColumnSchemaChange,
    /// Whether the table is closed, its schema holding the column
    closed: bool,
}

/// A column on its way into a table, and into its history table when it
/// keeps one. The tables are closed and their schemas hold the column; the
/// caller judges the rows, then records and publishes it, or refuses it
pub(crate) struct ColumnAddition<'a> {
    engine: &'a MVCCEngine,
    tables: SmallVec<[Growing; 1]>,
}

/// What the history table takes for `column` of its table: the same name,
/// type and value for the rows already there, constrained by nothing
fn history_column(column: &SchemaColumn, id: usize) -> SchemaColumn {
    let mut kept = SchemaColumn::new(id, &column.name, column.data_type, true, false);
    kept.vector_dimensions = column.vector_dimensions;
    kept.default_value = column.default_value.clone();
    kept
}

impl MVCCEngine {
    /// Closes `table_name` to add `column`, with its history table when it
    /// keeps one; nothing has changed when it fails. The caller holds the
    /// DDL guard, and before it the turn when the table is versioned
    pub(crate) fn begin_column_addition(
        &self,
        table_name: &str,
        column: SchemaColumn,
    ) -> Result<ColumnAddition<'_>> {
        let previous = self.get_table_schema(table_name)?;
        let history = match previous.is_versioned() {
            true => {
                let name = history_table_name(table_name);
                let schema = self.get_table_schema(&name)?;
                let column = history_column(&column, schema.columns.len());
                Some((name, column, schema))
            }
            false => None,
        };
        let mut addition = ColumnAddition {
            engine: self,
            tables: SmallVec::new(),
        };
        addition.take(table_name.to_string(), column, previous)?;
        if let Some((name, column, schema)) = history {
            addition.take(name, column, schema)?;
        }
        if let Err(error) = addition.close() {
            addition.refuse(&error)?;
            return Err(error);
        }
        Ok(addition)
    }

    /// Notes in `table_name`'s manifest that it holds the column change
    /// recorded at `lsn`
    pub(super) fn note_column_recorded(&self, table_name: &str, lsn: u64) {
        let name = to_lowercase_cow(table_name);
        if let Some(mgr) = self.segment_managers.read().get(name.as_ref()) {
            mgr.note_ddl_lsn(lsn);
        }
    }
}

impl ColumnAddition<'_> {
    /// Adds a table to the change once its volumes are known to map with
    /// the column
    fn take(
        &mut self,
        name: String,
        column: SchemaColumn,
        previous: CompactArc<Schema>,
    ) -> Result<()> {
        let change = self.engine.begin_column_change(&name)?;
        let mut added = Schema::clone(&previous);
        added.add_column(column.clone())?;
        let event = ColumnEvent::Added(&column.name);
        self.engine.check_column_change(&name, &added, event)?;
        self.tables.push(Growing {
            name,
            column,
            previous,
            change,
            closed: false,
        });
        Ok(())
    }

    /// The schemas take the column now; the rows follow once the change is
    /// recorded
    fn close(&mut self) -> Result<()> {
        for table in &mut self.tables {
            self.engine
                .add_column_schema(&table.name, table.column.clone())?;
            table.closed = true;
            table.change.mark_changed();
            self.engine.refresh_schema_cache(&table.name)?;
        }
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::add_column_published();
        // A check reads the rows already there with the column begun here,
        // not as a volume's column of the name
        for table in &self.tables {
            self.engine
                .note_column_added(&table.name, &table.column.name)?;
        }
        Ok(())
    }

    /// Logs the column: of one table as a record of its own, of a table and
    /// its history table as two under the marker of transaction `txn_id`
    pub(crate) fn record(&self, txn_id: i64) -> Result<()> {
        if let [table] = self.tables.as_slice() {
            let dimensions = table.column.vector_dimensions;
            return self.engine.record_alter_table_add_column(
                &table.name,
                &table.column,
                dimensions,
            );
        }
        let Some(log) = self
            .engine
            .persistence
            .as_ref()
            .as_ref()
            .filter(|log| log.is_enabled())
        else {
            return Ok(());
        };
        let records = self.tables.iter().map(|table| {
            let column = &table.column;
            let data = add_column_record(&table.name, column, column.vector_dimensions);
            (table.name.clone(), WALOperationType::AlterTable, data)
        });
        let lsns = log.record_ddl_transaction(txn_id, records.collect())?;
        for (table, lsn) in self.tables.iter().zip(lsns) {
            self.engine.note_column_recorded(&table.name, lsn);
        }
        #[cfg(feature = "test-failpoints")]
        crate::storage::failpoints::mvcc::versioning_recorded();
        Ok(())
    }

    /// The rows follow the recorded change, and the tables open
    pub(crate) fn publish(self) -> Result<()> {
        for table in self.tables {
            self.engine.lay_out_rows(&table.name)?;
            table.change.finish();
        }
        Ok(())
    }

    /// Takes the column back out of every table for `error`. A record that
    /// may have reached the log leaves the tables closed: the next open
    /// decides
    pub(crate) fn refuse(self, error: &Error) -> Result<()> {
        if matches!(error, Error::WalOutcomeUnknown { .. }) {
            return Ok(());
        }
        for table in self.tables {
            if table.closed {
                self.engine
                    .reopen_after_refused_add(&table.name, table.previous)?;
            }
            table.change.finish();
        }
        Ok(())
    }
}

/// The log record that adds `column` to `table_name`:
/// operation_type(1) + table_name_len(2) + table_name + column_name_len(2) +
/// column_name + data_type(1) + [IF Vector: vec_dims(2)] + nullable(1) +
/// default_expr_len(2) + default_expr + default_value_len(2) + default_value
/// + [IF a CHECK: check_len(4) + check]
pub(super) fn add_column_record(
    table_name: &str,
    column: &SchemaColumn,
    vector_dimensions: u16,
) -> Vec<u8> {
    let mut data = Vec::new();
    data.push(1u8); // Operation type: AddColumn = 1

    data.extend_from_slice(&(table_name.len() as u16).to_le_bytes());
    data.extend_from_slice(table_name.as_bytes());

    data.extend_from_slice(&(column.name.len() as u16).to_le_bytes());
    data.extend_from_slice(column.name.as_bytes());

    data.push(column.data_type.as_u8());
    if column.data_type == DataType::Vector {
        data.extend_from_slice(&vector_dimensions.to_le_bytes());
    }

    // Nullable, and that the manifest keeps where the column began
    data.push(u8::from(column.nullable) | 2);

    let default_expr = column.default_expr.as_deref().unwrap_or_default();
    data.extend_from_slice(&(default_expr.len() as u16).to_le_bytes());
    data.extend_from_slice(default_expr.as_bytes());

    // The default the existing rows took, last so a record without it
    // reads as before; replay reads its expression again only then
    let default_value = column
        .default_value
        .as_ref()
        .and_then(|value| super::persistence::serialize_value(value).ok())
        .unwrap_or_default();
    data.extend_from_slice(&(default_value.len() as u16).to_le_bytes());
    data.extend_from_slice(&default_value);

    // The column's CHECK, last and only when it has one, so a record
    // without it reads as before
    if let Some(check) = column.check_expr.as_deref() {
        data.extend_from_slice(&(check.len() as u32).to_le_bytes());
        data.extend_from_slice(check.as_bytes());
    }
    data
}
