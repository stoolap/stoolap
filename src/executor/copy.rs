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

//! COPY FROM Statement Execution
//!
//! Bulk imports data from CSV or JSON files, bypassing per-row SQL parsing
//! for significantly faster loading compared to individual INSERT statements.

use crate::common::deadline::{Deadline, DeadlineSite};
use crate::common::{CompactArc, SmartString};
use crate::core::integer::integer_from_text;
use crate::core::{DataType, Error, Result, Row, Schema, Value};
use crate::expr::vm::{ExecuteContext, ExprVM};
use crate::parser::ast::{CopyFormat, CopyStatement};
use crate::storage::mvcc::engine::{MVCCEngine, VolumeLoad};
use crate::storage::traits::transaction::StatementTable;
use crate::storage::traits::{QueryResult, Table};

use super::context::ExecutionContext;
use super::result::ExecResult;
use super::Executor;

/// Parse a CSV field directly into a Value for the target type.
/// Avoids the intermediate Value::text() + coerce_to_type() allocation path.
#[inline]
fn parse_field(field: &str, target_type: DataType, col_name: &str) -> Result<Value> {
    match target_type {
        DataType::Integer => integer_from_text(field)?
            .map(Value::Integer)
            .ok_or_else(|| {
                Error::Type(format!(
                    "cannot convert value '{}' to INTEGER for column '{}'",
                    field, col_name
                ))
            }),
        DataType::Float => field.parse::<f64>().map(Value::Float).map_err(|_| {
            Error::Type(format!(
                "cannot convert value '{}' to FLOAT for column '{}'",
                field, col_name
            ))
        }),
        DataType::Boolean => match crate::core::value::text_as_boolean(field) {
            Some(b) => Ok(Value::Boolean(b)),
            None => Err(Error::Type(format!(
                "cannot convert value '{}' to BOOLEAN for column '{}'",
                field, col_name
            ))),
        },
        DataType::Timestamp => crate::core::parse_timestamp(field)
            .map(Value::Timestamp)
            .map_err(|_| {
                Error::Type(format!(
                    "cannot convert value '{}' to TIMESTAMP for column '{}'",
                    field, col_name
                ))
            }),
        DataType::Text => {
            // SmartString::new takes &str: inlines <=15 bytes (0 allocs),
            // heap-allocates only for longer strings (1 alloc for Arc)
            Ok(Value::Text(SmartString::new(field)))
        }
        DataType::Json => {
            // Validate JSON before storing
            if serde_json::from_str::<serde_json::Value>(field).is_ok() {
                Ok(Value::json(field))
            } else {
                Err(Error::Type(format!(
                    "cannot convert value '{}' to JSON for column '{}'",
                    field, col_name
                )))
            }
        }
        _ => {
            // Fallback: go through Value::text + coerce for uncommon types (Vector, etc.)
            let text_val = Value::text(field);
            let coerced = text_val.coerce_to_type(target_type);
            if !text_val.is_null() && coerced.is_null() {
                return Err(Error::Type(format!(
                    "cannot convert value '{}' to {:?} for column '{}'",
                    field, target_type, col_name
                )));
            }
            Ok(coerced)
        }
    }
}

impl Executor {
    /// Execute a COPY FROM statement
    pub(crate) fn execute_copy(
        &self,
        stmt: &CopyStatement,
        ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        let table_name = &stmt.table_name.value_lower;

        // COPY is not allowed inside explicit transactions (like PRAGMA CHECKPOINT)
        {
            let active_tx = self.active_transaction.lock();
            if active_tx.is_some() {
                return Err(Error::InvalidArgument(
                    "COPY FROM cannot be used inside an explicit transaction".to_string(),
                ));
            }
        }

        self.engine.refuse_history_change(table_name, "COPY")?;

        // Create a standalone auto-commit transaction
        let mut tx = self.begin_transaction()?;
        let mut table = tx.get_statement_table(table_name)?;

        // Pre-compute schema information
        let schema = table.schema();

        let column_indices: Vec<usize>;
        let column_types: Vec<DataType>;
        let column_names: Vec<String>;
        let all_column_types: Vec<DataType> = schema.columns.iter().map(|c| c.data_type).collect();
        let all_vector_dims: Vec<u16> =
            schema.columns.iter().map(|c| c.vector_dimensions).collect();
        let defaults = CopyDefaults::of(schema);
        let check_programs = super::dml::compile_check_programs(schema)?;

        if stmt.columns.is_empty() {
            let visible = || schema.visible_columns();
            column_indices = visible().map(|(at, _)| at).collect();
            column_types = visible().map(|(_, c)| c.data_type).collect();
            column_names = visible().map(|(_, c)| c.name.clone()).collect();
        } else {
            let col_map = schema.column_index_map();
            column_indices = stmt
                .columns
                .iter()
                .map(|id| {
                    col_map
                        .get(id.value_lower.as_str())
                        .copied()
                        .ok_or_else(|| Error::ColumnNotFound(id.value.to_string()))
                })
                .collect::<Result<Vec<_>>>()?;
            for &at in &column_indices {
                schema.columns[at].refuse_hidden("COPY")?;
            }
            column_types = column_indices
                .iter()
                .map(|&idx| schema.columns[idx].data_type)
                .collect();
            column_names = column_indices
                .iter()
                .map(|&idx| schema.columns[idx].name.clone())
                .collect();
        }

        // Pre-compute FK info
        let fk_schema: Option<CompactArc<Schema>> = if !table.schema().foreign_keys.is_empty() {
            Some(table.schema_arc())
        } else {
            None
        };

        // Keys into this table whose parent is a later row of the file
        let mut pending = super::foreign_key::PendingParents::new(table_name);
        let mut sink = match self
            .engine
            .begin_volume_load(table_name, &table.schema_arc())?
        {
            Some(load) => CopySink::Gathering(load, Vec::new()),
            None => CopySink::Table,
        };
        let rows_affected = match stmt.format {
            CopyFormat::Csv => self.copy_from_csv(
                stmt,
                &mut table,
                &mut sink,
                &column_indices,
                &column_names,
                &all_column_types,
                &all_vector_dims,
                &defaults,
                &check_programs,
                (&fk_schema, &mut pending),
                ctx.deadline_of_call(),
            )?,
            CopyFormat::Json => self.copy_from_json(
                stmt,
                &mut table,
                &mut sink,
                &column_indices,
                &column_types,
                &column_names,
                &all_column_types,
                &all_vector_dims,
                &defaults,
                &check_programs,
                (&fk_schema, &mut pending),
                ctx.deadline_of_call(),
            )?,
        };
        let published = sink.finish(&mut table, &self.engine, ctx)?;
        pending.check(&self.engine, table.txn_id())?;

        // Invalidate caches and commit
        if rows_affected > 0 {
            self.semantic_cache.invalidate_table(table_name);
        }

        // A copy that outlasted its deadline commits nothing; volumes
        // published checked it last before their commit
        if !published {
            ctx.check_deadline()?;
        }
        tx.commit()?;

        Ok(Box::new(ExecResult::with_rows_affected(rows_affected)))
    }

    /// Import rows from a CSV file into `sink`
    #[allow(clippy::too_many_arguments)]
    fn copy_from_csv(
        &self,
        stmt: &CopyStatement,
        table: &mut Box<dyn Table>,
        sink: &mut CopySink,
        column_indices: &[usize],
        column_names: &[String],
        all_column_types: &[DataType],
        all_vector_dims: &[u16],
        defaults: &CopyDefaults,
        check_programs: &[super::dml::CompiledCheck],
        (fk_schema, pending): ParentChecks<'_, '_>,
        deadline: Deadline,
    ) -> Result<i64> {
        let file = std::fs::File::open(&stmt.file_path).map_err(|e| {
            Error::InvalidArgument(format!("cannot open file '{}': {}", stmt.file_path, e))
        })?;

        let mut reader = csv::ReaderBuilder::new()
            .has_headers(stmt.header)
            .delimiter(stmt.delimiter)
            .from_reader(std::io::BufReader::new(file));

        // If header is present and columns are not specified, try to map header names to columns
        let field_to_col: Option<Vec<usize>> = if stmt.header && stmt.columns.is_empty() {
            let headers = reader
                .headers()
                .map_err(|e| Error::InvalidArgument(format!("cannot read CSV headers: {}", e)))?;
            let col_map = {
                // Re-fetch schema column_index_map
                let schema = table.schema();
                let m = schema.column_index_map();
                m.clone()
            };
            let mut mapping = Vec::with_capacity(headers.len());
            for h in headers.iter() {
                let lower = h.to_lowercase();
                if let Some(&idx) = col_map.get(lower.as_str()) {
                    table.schema().columns[idx].refuse_hidden("COPY")?;
                    mapping.push(idx);
                } else {
                    return Err(Error::ColumnNotFound(h.to_string()));
                }
            }
            Some(mapping)
        } else {
            None
        };

        let null_str = stmt.null_string.as_deref().unwrap_or("");
        let mut rows_affected = 0i64;

        // Every row gives the same columns: the others take their defaults
        let mut given = vec![false; all_column_types.len()];
        for &col_idx in field_to_col.as_deref().unwrap_or(column_indices) {
            given[col_idx] = true;
        }

        let mut check_vm = ExprVM::new();
        let mut check_row = None;
        for result in reader.records() {
            deadline.charge(DeadlineSite::Copy, 1)?;
            let record = result.map_err(|e| {
                Error::InvalidArgument(format!(
                    "CSV parse error at row {}: {}",
                    rows_affected + 1,
                    e
                ))
            })?;

            let effective_indices = field_to_col.as_deref().unwrap_or(column_indices);

            if record.len() != effective_indices.len() {
                return Err(Error::InvalidArgument(format!(
                    "CSV row {} has {} fields but expected {}",
                    rows_affected + 1,
                    record.len(),
                    effective_indices.len()
                )));
            }

            let mut row_values = defaults.row(&mut check_vm, &given)?;

            // Parse CSV fields directly into target types (no intermediate Value::text allocation)
            for (i, field) in record.iter().enumerate() {
                let col_idx = effective_indices[i];

                if field == null_str {
                    row_values[col_idx] = Value::null(all_column_types[col_idx]);
                    continue;
                }

                let target_type = all_column_types[col_idx];
                let col_name = column_names.get(i).map(|s| s.as_str()).unwrap_or("?");
                let value = parse_field(field, target_type, col_name)?;
                validate_vector_dims(&value, target_type, all_vector_dims[col_idx], col_name)?;
                row_values[col_idx] = value;
            }

            // Validate CHECK constraints with the programs compiled once above
            for check in check_programs {
                super::dml::run_check_on_values(&mut check_vm, &mut check_row, check, &row_values)?;
            }

            let row = Row::from_values(row_values);

            // FK parent validation
            if let Some(fks) = fk_schema {
                super::foreign_key::check_inserted_parents(
                    &self.engine,
                    table.txn_id(),
                    fks,
                    &row,
                    pending,
                )?;
            }

            sink.put(table, row)?;
            rows_affected += 1;
        }

        Ok(rows_affected)
    }

    /// Import rows from a JSON file (JSON Lines or JSON array) into `sink`
    #[allow(clippy::too_many_arguments)]
    fn copy_from_json(
        &self,
        stmt: &CopyStatement,
        table: &mut Box<dyn Table>,
        sink: &mut CopySink,
        column_indices: &[usize],
        column_types: &[DataType],
        column_names: &[String],
        all_column_types: &[DataType],
        all_vector_dims: &[u16],
        defaults: &CopyDefaults,
        check_programs: &[super::dml::CompiledCheck],
        (fk_schema, pending): ParentChecks<'_, '_>,
        deadline: Deadline,
    ) -> Result<i64> {
        let null_str = stmt.null_string.as_deref();
        let use_columns = !stmt.columns.is_empty();

        // Pre-build lowercase column name map for case-insensitive JSON key matching
        let col_name_lower_map: Vec<(String, usize)> = if use_columns {
            stmt.columns
                .iter()
                .enumerate()
                .map(|(i, _)| (column_names[i].to_lowercase(), column_indices[i]))
                .collect()
        } else {
            let schema = table.schema();
            schema
                .columns
                .iter()
                .enumerate()
                .map(|(idx, c)| (c.name.to_lowercase(), idx))
                .collect()
        };

        // Stream JSON objects one at a time with O(object) memory.
        // For JSON arrays, we strip `[`, `]`, and `,` between objects so
        // StreamDeserializer sees a sequence of top-level values.
        // For JSON Lines, objects are already top-level.
        let file = std::fs::File::open(&stmt.file_path).map_err(|e| {
            Error::InvalidArgument(format!("cannot open file '{}': {}", stmt.file_path, e))
        })?;
        let reader = JsonArrayStripper::new(std::io::BufReader::new(file));
        let stream = serde_json::Deserializer::from_reader(reader).into_iter::<serde_json::Value>();

        let mut rows_affected = 0i64;
        let mut state = JsonRowState {
            given: vec![false; all_column_types.len()],
            vm: ExprVM::new(),
            check_row: None,
        };

        for (idx, result) in stream.enumerate() {
            deadline.charge(DeadlineSite::Copy, 1)?;
            let item = result.map_err(|e| {
                Error::InvalidArgument(format!("JSON parse error at object {}: {}", idx + 1, e))
            })?;

            let obj = item.as_object().ok_or_else(|| {
                Error::InvalidArgument(format!("JSON item {} is not an object", idx + 1))
            })?;
            let row = self.json_row(
                obj,
                table,
                defaults,
                &mut state,
                &col_name_lower_map,
                use_columns,
                column_types,
                all_column_types,
                all_vector_dims,
                null_str,
                check_programs,
                (fk_schema, &mut *pending),
            )?;
            sink.put(table, row)?;
            rows_affected += 1;
        }

        Ok(rows_affected)
    }

    /// The row a JSON object gives, its parents checked. Shared by array
    /// and lines paths.
    #[allow(clippy::too_many_arguments)]
    fn json_row(
        &self,
        obj: &serde_json::Map<String, serde_json::Value>,
        table: &mut Box<dyn Table>,
        defaults: &CopyDefaults,
        state: &mut JsonRowState,
        col_name_lower_map: &[(String, usize)],
        use_columns: bool,
        column_types: &[DataType],
        all_column_types: &[DataType],
        all_vector_dims: &[u16],
        null_str: Option<&str>,
        check_programs: &[super::dml::CompiledCheck],
        (fk_schema, pending): ParentChecks<'_, '_>,
    ) -> Result<Row> {
        let mut row_values = defaults.template.clone();
        let JsonRowState {
            given,
            vm: check_vm,
            check_row,
        } = state;
        given.fill(false);

        if use_columns {
            // Only import specified columns
            for (i, (lower_name, col_idx)) in col_name_lower_map.iter().enumerate() {
                let target_type = column_types[i];

                // Case-insensitive key lookup
                let json_val = find_json_key_ci(obj, lower_name);

                if let Some(v) = json_val {
                    let value = json_value_to_stoolap(v, target_type, lower_name, null_str)?;
                    validate_vector_dims(
                        &value,
                        target_type,
                        all_vector_dims[*col_idx],
                        lower_name,
                    )?;
                    row_values[*col_idx] = value;
                    given[*col_idx] = true;
                }
                // Missing key: keep default/null
            }
        } else {
            // Import all columns by matching JSON keys case-insensitively
            for (key, json_val) in obj {
                let lower_key = key.to_lowercase();
                // Find matching column
                if let Some(&(_, col_idx)) = col_name_lower_map
                    .iter()
                    .find(|(name, _)| *name == lower_key)
                {
                    table.schema().columns[col_idx].refuse_hidden("COPY")?;
                    let target_type = all_column_types[col_idx];
                    let value = json_value_to_stoolap(json_val, target_type, &lower_key, null_str)?;
                    validate_vector_dims(&value, target_type, all_vector_dims[col_idx], key)?;
                    row_values[col_idx] = value;
                    given[col_idx] = true;
                }
                // Unknown keys silently ignored
            }
        }

        defaults.fill(check_vm, given, &mut row_values)?;
        for check in check_programs {
            super::dml::run_check_on_values(check_vm, check_row, check, &row_values)?;
        }

        let row = Row::from_values(row_values);

        if let Some(fks) = fk_schema {
            super::foreign_key::check_inserted_parents(
                &self.engine,
                table.txn_id(),
                fks,
                &row,
                pending,
            )?;
        }

        Ok(row)
    }
}

/// Rows a COPY gathers before it writes volumes: fewer go into the table
const VOLUME_LOAD_ROWS: usize = 65_536;

/// Where a COPY's rows go: into the table; or gathered while their ids
/// rise past every id the table held, until enough of them write volumes
enum CopySink {
    Table,
    Gathering(VolumeLoad, Vec<(i64, Row)>),
    Volumes(VolumeLoad),
}

impl CopySink {
    /// Takes one row. A row whose id falls out of order sends the rows
    /// before it into the table, in the order they came and with the ids
    /// they were given, and itself and every row after it too
    fn put(&mut self, table: &mut Box<dyn Table>, mut row: Row) -> Result<()> {
        let (spilled, rising) = match self {
            CopySink::Table => return table.insert_discard(row).map(drop),
            CopySink::Volumes(load) => {
                let row_id = table.admit_loaded_row(&mut row)?;
                if load.accepts(row_id) {
                    return load.push(row_id, row);
                }
                (Some(row), false)
            }
            CopySink::Gathering(load, rows) => {
                let row_id = table.admit_loaded_row(&mut row)?;
                let rising = rows
                    .last()
                    .map_or(load.accepts(row_id), |&(last, _)| row_id > last);
                rows.push((row_id, row));
                if rising && rows.len() < VOLUME_LOAD_ROWS {
                    return Ok(());
                }
                (None, rising)
            }
        };
        match (std::mem::replace(self, CopySink::Table), spilled) {
            (CopySink::Gathering(mut load, rows), _) if rising => {
                for (row_id, row) in rows {
                    load.push(row_id, row)?;
                }
                *self = CopySink::Volumes(load);
            }
            (CopySink::Gathering(_, rows), _) => {
                for (_, row) in rows {
                    table.insert_discard(row)?;
                }
            }
            (CopySink::Volumes(load), Some(row)) => {
                load.drain(&mut |written| table.insert_discard(written).map(drop))?;
                table.insert_discard(row)?;
            }
            _ => {}
        }
        Ok(())
    }

    /// Ends the rows: those gathered go into the table; volumes are
    /// published, or go into the table when the publication refused them.
    /// True when volumes were published
    fn finish(
        &mut self,
        table: &mut Box<dyn Table>,
        engine: &MVCCEngine,
        ctx: &ExecutionContext,
    ) -> Result<bool> {
        match std::mem::replace(self, CopySink::Table) {
            CopySink::Table => Ok(false),
            CopySink::Gathering(_, rows) => {
                for (_, row) in rows {
                    table.insert_discard(row)?;
                }
                Ok(false)
            }
            CopySink::Volumes(load) => {
                match engine.publish_volume_load(load, &|| ctx.check_deadline())? {
                    None => Ok(true),
                    // Loaded through the table, charged as the rows were
                    // read; the clock read first, as the charges read it
                    // only once a beat
                    Some(load) => {
                        ctx.check_deadline()?;
                        let deadline = ctx.deadline_of_call();
                        load.drain(&mut |row| {
                            deadline.charge(DeadlineSite::Copy, 1)?;
                            table.insert_discard(row).map(drop)
                        })?;
                        Ok(false)
                    }
                }
            }
        }
    }
}

/// The table's foreign keys, and the keys into the table itself whose
/// parent a later row of the file may be
type ParentChecks<'a, 't> = (
    &'a Option<CompactArc<Schema>>,
    &'a mut super::foreign_key::PendingParents<'t>,
);

/// What a JSON COPY reuses from object to object: the columns an object
/// gives, and the VM and row its defaults and CHECKs run with
struct JsonRowState {
    given: Vec<bool>,
    vm: ExprVM,
    check_row: Option<Row>,
}

/// The defaults of a COPY's rows by the machinery INSERT runs: constants in
/// a template, any other default run for each row that takes it, its error
/// that row's
struct CopyDefaults {
    template: Vec<Value>,
    programs: Vec<super::dml::DefaultSlot>,
}

impl CopyDefaults {
    fn of(schema: &Schema) -> Self {
        let (template, programs) = super::dml::build_default_slots(schema);
        Self { template, programs }
    }

    /// A row holding the default of every column `given` leaves out
    fn row(&self, vm: &mut ExprVM, given: &[bool]) -> Result<Vec<Value>> {
        let mut row = self.template.clone();
        self.fill(vm, given, &mut row)?;
        Ok(row)
    }

    /// Runs the default of each column `given` leaves out of `row`
    fn fill(&self, vm: &mut ExprVM, given: &[bool], row: &mut [Value]) -> Result<()> {
        let empty = Row::new();
        let exec = ExecuteContext::new(&empty);
        for (i, slot) in self.programs.iter().enumerate() {
            if slot.is_some() && !given[i] {
                row[i] = super::dml::eval_default_slot(vm, &exec, slot, &self.template[i])?;
            }
        }
        Ok(())
    }
}

/// Whether VECTOR column `column` may hold `value`, by the column rule
/// `Value::check_vector_column`
#[inline]
fn validate_vector_dims(
    value: &Value,
    target_type: DataType,
    expected_dims: u16,
    column: &str,
) -> Result<()> {
    match target_type {
        DataType::Vector => value.check_vector_column(column, expected_dims, true),
        _ => Ok(()),
    }
}

/// Case-insensitive JSON key lookup using Unicode-aware lowercasing.
#[inline]
fn find_json_key_ci<'a>(
    obj: &'a serde_json::Map<String, serde_json::Value>,
    lower_name: &str,
) -> Option<&'a serde_json::Value> {
    // Fast path: try exact match first
    if let Some(v) = obj.get(lower_name) {
        return Some(v);
    }
    // Slow path: Unicode-aware case-insensitive scan
    for (k, v) in obj {
        if k.to_lowercase() == lower_name {
            return Some(v);
        }
    }
    None
}

/// Convert a serde_json::Value to a stoolap Value with type coercion.
/// Returns an error if a non-null value silently becomes null during coercion.
fn json_value_to_stoolap(
    v: &serde_json::Value,
    target_type: DataType,
    col_name: &str,
    null_str: Option<&str>,
) -> Result<Value> {
    let val = match v {
        serde_json::Value::Null => return Ok(Value::null(target_type)),
        serde_json::Value::Bool(b) => Value::Boolean(*b),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Value::Integer(i)
            } else if let Some(f) = n.as_f64() {
                Value::Float(f)
            } else {
                Value::text(n.to_string())
            }
        }
        serde_json::Value::String(s) => {
            if let Some(ns) = null_str
                && s == ns
            {
                return Ok(Value::null(target_type));
            }
            Value::text(s)
        }
        serde_json::Value::Object(_) | serde_json::Value::Array(_) => Value::text(v.to_string()),
    };

    let coerced = val.coerce_to_type(target_type);
    // P1 fix: detect silent coercion failure (non-null -> null)
    if !val.is_null() && coerced.is_null() {
        return Err(Error::Type(format!(
            "cannot convert value '{}' to {:?} for column '{}'",
            val, target_type, col_name
        )));
    }
    Ok(coerced)
}

/// A Read adapter that transforms a JSON array `[{...},{...}]` into a stream
/// of top-level objects `{...} {...}` by replacing `[`, `]`, and inter-element
/// commas with whitespace. For JSON Lines input (no leading `[`), bytes pass
/// through unchanged. This lets `serde_json::StreamDeserializer` yield one
/// object at a time with O(object) memory for both formats.
struct JsonArrayStripper<R> {
    inner: R,
    is_array: bool,
    /// Nesting depth inside JSON values. 0 = between top-level values.
    depth: u32,
    /// True while inside a JSON string literal (skip structural chars).
    in_string: bool,
    /// Previous byte was `\` inside a string (skip escaped quotes).
    escape: bool,
    /// Saved first non-whitespace byte for non-array input (needs replay).
    pending: Option<u8>,
}

impl<R: std::io::Read> JsonArrayStripper<R> {
    fn new(mut inner: R) -> Self {
        // Peek at first non-whitespace byte to detect array format
        let mut first = [0u8; 1];
        let (is_array, pending) = loop {
            match inner.read(&mut first) {
                Ok(1) if first[0].is_ascii_whitespace() => continue,
                Ok(1) if first[0] == b'[' => break (true, None), // `[` consumed, don't replay
                Ok(1) => break (false, Some(first[0])),          // save for replay
                _ => break (false, None),                        // empty file
            }
        };

        JsonArrayStripper {
            inner,
            is_array,
            depth: 0,
            in_string: false,
            escape: false,
            pending,
        }
    }
}

impl<R: std::io::Read> std::io::Read for JsonArrayStripper<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        // Replay the saved first byte if present
        if let Some(b) = self.pending.take() {
            buf[0] = b;
            if buf.len() == 1 {
                return Ok(1);
            }
            let n = self.inner.read(&mut buf[1..])?;
            let total = 1 + n;
            if self.is_array {
                self.strip_array_syntax(buf, total);
            }
            return Ok(total);
        }

        let n = self.inner.read(buf)?;
        if self.is_array {
            self.strip_array_syntax(buf, n);
        }
        Ok(n)
    }
}

impl<R> JsonArrayStripper<R> {
    /// Replace outer-array `[`, `]`, and inter-element `,` with spaces.
    /// Tracks nesting depth and string literals to avoid touching structural
    /// characters inside JSON values.
    fn strip_array_syntax(&mut self, buf: &mut [u8], len: usize) {
        for b in &mut buf[..len] {
            if self.in_string {
                if self.escape {
                    self.escape = false;
                } else if *b == b'\\' {
                    self.escape = true;
                } else if *b == b'"' {
                    self.in_string = false;
                }
                continue;
            }

            match *b {
                b'"' => {
                    self.in_string = true;
                }
                b'{' | b'[' => {
                    self.depth += 1;
                }
                b'}' | b']' => {
                    if self.depth > 0 {
                        self.depth -= 1;
                    } else {
                        // Closing `]` of the outer array
                        *b = b' ';
                    }
                }
                b',' if self.depth == 0 => {
                    // Comma between top-level array elements
                    *b = b' ';
                }
                _ => {}
            }
        }
    }
}
