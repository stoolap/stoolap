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

/// `len` bytes the schema keeps as `what`, refused when the file format
/// cannot write them whole
pub(crate) fn check_stored(len: usize, what: impl FnOnce() -> String) -> Result<()> {
    if len <= MAX_STORED_LEN {
        return Ok(());
    }
    Err(Error::invalid_argument(format!(
        "{} takes {len} bytes, more than the {MAX_STORED_LEN} a schema can store",
        what()
    )))
}

/// The most bytes one file or directory name may take on the file systems
/// the engine runs on
const MAX_PATH_COMPONENT: usize = 255;

/// The bytes `name` takes where it is written, as given or lowercased
fn name_len(name: &str) -> usize {
    name.len().max(name.to_lowercase().len())
}

/// `name`, kept as `what`, refused as [`check_stored`] refuses a text
pub(crate) fn check_stored_name(name: &str, what: &str) -> Result<()> {
    check_stored(name_len(name), || what.to_string())
}

/// `name`, which a file or directory of the database is named after with
/// `extra` bytes around it, refused as `what` unless it makes one path
/// component inside its directory
pub(crate) fn check_path_name(name: &str, extra: usize, what: &str) -> Result<()> {
    let len = name_len(name);
    if len + extra > MAX_PATH_COMPONENT {
        return Err(Error::invalid_argument(format!(
            "{what} takes {len} bytes, more than the {} a file name leaves it",
            MAX_PATH_COMPONENT - extra
        )));
    }
    if name == "." || name == ".." || name.contains(['/', '\\', '\0']) {
        return Err(Error::invalid_argument(format!(
            "{what} '{name}' cannot be . or .. or hold /, \\ or NUL, since it names a file"
        )));
    }
    Ok(())
}

/// The name `name` of an index of type `index_type`, refused unless the
/// files can hold it
pub(crate) fn check_index_name(name: &str, index_type: crate::core::IndexType) -> Result<()> {
    check_stored_name(name, "the index name")?;
    if index_type == crate::core::IndexType::Hnsw {
        check_path_name(name, HNSW_FILE_NAME_EXTRA, "an HNSW index name")?;
    }
    Ok(())
}

/// A new table's `schema`, refused unless the files can hold its name and
/// everything it keeps, and with a hidden column, which system versioning
/// alone adds, after this
pub(crate) fn check_new_table(schema: &Schema) -> Result<()> {
    check_path_name(&schema.table_name, 0, "a table name")?;
    for column in &schema.columns {
        column.refuse_hidden("CREATE TABLE")?;
    }
    check_stored_schema(schema)
}

/// The bit of a column's type byte that marks it hidden: a build that
/// keeps no history knows no such type, and refuses the record
const HIDDEN_TYPE: u8 = 0x80;

/// The byte `column`'s type is stored as
pub(crate) fn type_tag(column: &crate::core::SchemaColumn) -> u8 {
    column.data_type.as_u8() | if column.hidden { HIDDEN_TYPE } else { 0 }
}

/// The type byte of a stored column without its mark, and whether the
/// column is hidden
pub(crate) fn read_type_tag(tag: u8) -> (u8, bool) {
    (tag & !HIDDEN_TYPE, tag & HIDDEN_TYPE != 0)
}

/// Every name and text `schema` keeps, refused as [`check_stored`] refuses
/// one; a DEFAULT not computed yet counts as the value a reopen reads it as
pub(crate) fn check_stored_schema(schema: &Schema) -> Result<()> {
    use super::persistence::serialize_value;
    for col in &schema.columns {
        check_stored_name(&col.name, "a column name")?;
        crate::core::check_column_name(&col.name)?;
        if let Some(default) = &col.default_expr {
            check_stored(default.len(), || {
                format!("the DEFAULT of column {}", col.name)
            })?;
        }
        if let Some(check) = &col.check_expr {
            check_stored(check.len(), || format!("the CHECK of column {}", col.name))?;
        }
        let read_back = match (&col.default_value, &col.default_expr) {
            (Some(_), _) | (None, None) => None,
            (None, Some(expr)) => default_of_text(expr, &col.name, col.data_type, false),
        };
        if let Some(Ok(bytes)) = col
            .default_value
            .as_ref()
            .or(read_back.as_ref())
            .map(serialize_value)
        {
            check_stored(bytes.len(), || {
                format!("the DEFAULT value of column {}", col.name)
            })?;
        }
    }
    for fk in &schema.foreign_keys {
        check_stored_name(&fk.referenced_table, "a referenced table name")?;
        check_stored_name(&fk.referenced_column, "a referenced column name")?;
    }
    for check in &schema.table_checks {
        check_stored(check.len(), || "a table CHECK".to_string())?;
    }
    Ok(())
}

/// The table CHECK constraints a schema record ends with: a count, then
/// each one's length-prefixed text
pub(crate) fn write_table_checks(buf: &mut Vec<u8>, checks: &[String]) {
    buf.extend_from_slice(&(checks.len() as u16).to_le_bytes());
    for check in checks {
        buf.extend_from_slice(&(check.len() as u16).to_le_bytes());
        buf.extend_from_slice(check.as_bytes());
    }
}

/// `write_table_checks` read back from `data` at `pos`; none in a record
/// written before table CHECK constraints were kept
pub(crate) fn read_table_checks(data: &[u8], pos: &mut usize) -> Result<Vec<String>> {
    let mut checks = Vec::new();
    let Some(count) = data.get(*pos..*pos + 2) else {
        return Ok(checks);
    };
    let count = u16::from_le_bytes([count[0], count[1]]) as usize;
    *pos += 2;
    for _ in 0..count {
        let len = data
            .get(*pos..*pos + 2)
            .map(|len| u16::from_le_bytes([len[0], len[1]]) as usize)
            .ok_or_else(|| Error::internal("corrupted schema: truncated table CHECK"))?;
        *pos += 2;
        let text = data
            .get(*pos..*pos + len)
            .ok_or_else(|| Error::internal("corrupted schema: truncated table CHECK"))?;
        checks.push(
            String::from_utf8(text.to_vec())
                .map_err(|e| Error::internal(format!("invalid table CHECK: {}", e)))?,
        );
        *pos += len;
    }
    Ok(checks)
}

/// A DEFAULT value a schema record or a backup kept, in its column's type:
/// a build that replayed `TRUE` kept a BOOLEAN for a column of another type
pub(crate) fn stored_default(value: Value, data_type: DataType) -> Value {
    match value {
        Value::Boolean(_) if data_type != DataType::Boolean => value.coerce_to_type(data_type),
        value => value,
    }
}

/// The value a DEFAULT text kept without its value gives: a literal as its
/// build read it, else the text evaluated once as ADD COLUMN evaluates it,
/// unless its value depends on when it is evaluated
pub(super) fn default_of_text(
    expr: &str,
    column: &str,
    data_type: DataType,
    leap_seconds: bool,
) -> Option<Value> {
    try_parse_default_literal(expr, data_type, leap_seconds)
        .or_else(|| crate::expr::stored_default::default_of_stored_text(expr, column, data_type))
}

/// Try to parse a default expression as a simple literal value.
/// Handles integers, floats, booleans, strings, and NULL without requiring the full SQL parser.
/// Returns None for complex expressions (function calls, etc.) that can't be precomputed.
/// `leap_seconds` is `Value::coerce_to_type_logged`'s.
pub(super) fn try_parse_default_literal(
    expr: &str,
    data_type: DataType,
    leap_seconds: bool,
) -> Option<Value> {
    use crate::core::value::{parse_timestamp_keeping_leap, typed_literal_is_timestamp};
    let expr = expr.trim();

    // NULL
    if expr.eq_ignore_ascii_case("null") {
        return Some(Value::null(data_type));
    }

    // Boolean
    if expr.eq_ignore_ascii_case("true") {
        return Some(Value::Boolean(true).coerce_to_type(data_type));
    }
    if expr.eq_ignore_ascii_case("false") {
        return Some(Value::Boolean(false).coerce_to_type(data_type));
    }

    // A typed literal as a StringLiteral displays one, read as the executor reads it
    if let Some((keyword, quoted)) = expr.split_once(char::is_whitespace) {
        let quoted = quoted.trim_start();
        let typed = crate::core::value::TYPED_LITERAL_KEYWORDS
            .iter()
            .any(|k| keyword.eq_ignore_ascii_case(k));
        let text = quoted
            .strip_prefix('\'')
            .and_then(|rest| rest.strip_suffix('\''))
            .filter(|text| !text.contains('\''));
        if let (true, Some(text)) = (typed, text) {
            let value = match leap_seconds && typed_literal_is_timestamp(keyword) {
                true => parse_timestamp_keeping_leap(text)
                    .ok()
                    .map(Value::Timestamp),
                false => crate::core::value::typed_literal_timestamp(keyword, text),
            };
            let value = value.unwrap_or_else(|| Value::from(text));
            return Some(value.coerce_to_type_logged(data_type, leap_seconds));
        }
    }

    // String literal (single-quoted) — coerce to target data type so that
    // e.g. TIMESTAMP DEFAULT '2024-01-01' is restored as a Timestamp, not Text.
    if expr.len() >= 2 && expr.starts_with('\'') && expr.ends_with('\'') {
        let inner = &expr[1..expr.len() - 1];
        // Unescape doubled single quotes
        let unescaped = inner.replace("''", "'");
        let text_val = Value::from(unescaped.as_str());
        return Some(text_val.coerce_to_type_logged(data_type, leap_seconds));
    }

    // Integer — coerce to target type (e.g. FLOAT DEFAULT 42 should be Float(42.0))
    if let Ok(v) = expr.parse::<i64>() {
        return Some(Value::Integer(v).coerce_to_type(data_type));
    }

    // Float — coerce to target type
    if let Ok(v) = expr.parse::<f64>() {
        return Some(Value::Float(v).coerce_to_type(data_type));
    }

    // Complex expressions (NOW(), CURRENT_TIMESTAMP, etc.) cannot be recovered
    // from old WAL/snapshot formats — they require default_value persistence.
    None
}

impl MVCCEngine {
    /// Deserialize a schema from binary format (WAL format), with the table
    /// id its record carries, the id counter a checkpoint's catalog copy
    /// ends with, and whether it ends before the clustering key, as every
    /// record of a build from before that section does
    pub(super) fn deserialize_schema(
        &self,
        data: &[u8],
    ) -> Result<(
        Schema,
        Option<crate::storage::volume::manifest::TableId>,
        Option<i64>,
        bool,
    )> {
        use crate::core::SchemaColumn;

        if data.len() < 4 {
            return Err(Error::internal("schema data too short"));
        }

        let mut pos = 0;

        // Read table name length
        if pos + 2 > data.len() {
            return Err(Error::internal("invalid schema: missing table name length"));
        }
        let name_len = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
        pos += 2;

        if pos + name_len > data.len() {
            return Err(Error::internal("invalid schema: missing table name"));
        }
        let table_name = String::from_utf8(data[pos..pos + name_len].to_vec())
            .map_err(|e| Error::internal(format!("invalid table name: {}", e)))?;
        pos += name_len;

        // Read column count
        if pos + 2 > data.len() {
            return Err(Error::internal("invalid schema: missing column count"));
        }
        let column_count = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
        pos += 2;

        // Read columns
        let mut columns = Vec::with_capacity(column_count);
        for i in 0..column_count {
            // Column name length
            if pos + 2 > data.len() {
                return Err(Error::internal(
                    "invalid schema: missing column name length",
                ));
            }
            let col_name_len = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
            pos += 2;

            if pos + col_name_len > data.len() {
                return Err(Error::internal("invalid schema: missing column name"));
            }
            let col_name = String::from_utf8(data[pos..pos + col_name_len].to_vec())
                .map_err(|e| Error::internal(format!("invalid column name: {}", e)))?;
            pos += col_name_len;

            // Data type (1 byte, + 2 bytes dimension for Vector)
            if pos >= data.len() {
                return Err(Error::internal("invalid schema: missing data type"));
            }
            let (dt_tag, hidden) = read_type_tag(data[pos]);
            pos += 1;
            let data_type = DataType::from_u8(dt_tag)
                .ok_or_else(|| Error::internal("invalid schema: unknown data type"))?;
            let mut vector_dimensions: u16 = 0;
            if dt_tag == 7 {
                // Vector type: read 2 bytes for dimension
                if pos + 2 <= data.len() {
                    vector_dimensions = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap());
                    pos += 2;
                }
            }

            // Nullable (1 byte)
            if pos >= data.len() {
                return Err(Error::internal("invalid schema: missing nullable flag"));
            }
            let nullable = data[pos] != 0;
            pos += 1;

            // Primary key (1 byte)
            if pos >= data.len() {
                return Err(Error::internal("invalid schema: missing primary key flag"));
            }
            let primary_key = data[pos] != 0;
            pos += 1;

            // Auto-increment (1 byte) - optional for backwards compatibility
            let auto_increment = if pos < data.len() {
                let val = data[pos] != 0;
                pos += 1;
                val
            } else {
                false
            };

            // Default expression (length-prefixed string) - optional for backwards compatibility
            let default_expr = if pos + 2 <= data.len() {
                let expr_len = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
                pos += 2;
                if expr_len > 0 && pos + expr_len <= data.len() {
                    let expr = String::from_utf8(data[pos..pos + expr_len].to_vec())
                        .map_err(|e| Error::internal(format!("invalid default expr: {}", e)))?;
                    pos += expr_len;
                    Some(expr)
                } else {
                    None
                }
            } else {
                None
            };

            // Check expression (length-prefixed string) - optional for backwards compatibility
            let check_expr = if pos + 2 <= data.len() {
                let expr_len = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
                pos += 2;
                if expr_len > 0 && pos + expr_len <= data.len() {
                    let expr = String::from_utf8(data[pos..pos + expr_len].to_vec())
                        .map_err(|e| Error::internal(format!("invalid check expr: {}", e)))?;
                    pos += expr_len;
                    Some(expr)
                } else {
                    None
                }
            } else {
                None
            };

            let mut col = SchemaColumn::with_constraints(
                i,
                &col_name,
                data_type,
                nullable,
                primary_key,
                auto_increment,
                default_expr,
                check_expr,
            );
            col.vector_dimensions = vector_dimensions;
            col.hidden = hidden;
            columns.push(col);
        }

        // Foreign key constraints (optional for backwards compatibility)
        let mut foreign_keys = Vec::new();
        if pos + 2 <= data.len() {
            let fk_count = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
            pos += 2;
            for _ in 0..fk_count {
                // Once fk_count is declared, truncation mid-constraint is corruption
                if pos + 2 > data.len() {
                    return Err(Error::internal(
                        "corrupted schema: truncated foreign key constraint data",
                    ));
                }
                let col_idx = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
                pos += 2;

                if pos + 2 > data.len() {
                    return Err(Error::internal(
                        "corrupted schema: truncated foreign key constraint data",
                    ));
                }
                let col_name_len =
                    u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
                pos += 2;
                if pos + col_name_len > data.len() {
                    return Err(Error::internal(
                        "corrupted schema: truncated foreign key constraint data",
                    ));
                }
                let col_name = String::from_utf8(data[pos..pos + col_name_len].to_vec())
                    .map_err(|_| Error::internal("corrupted schema: invalid foreign key name"))?;
                pos += col_name_len;

                if pos + 2 > data.len() {
                    return Err(Error::internal(
                        "corrupted schema: truncated foreign key constraint data",
                    ));
                }
                let ref_table_len =
                    u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
                pos += 2;
                if pos + ref_table_len > data.len() {
                    return Err(Error::internal(
                        "corrupted schema: truncated foreign key constraint data",
                    ));
                }
                let ref_table = String::from_utf8(data[pos..pos + ref_table_len].to_vec())
                    .map_err(|_| Error::internal("corrupted schema: invalid foreign key name"))?;
                pos += ref_table_len;

                if pos + 2 > data.len() {
                    return Err(Error::internal(
                        "corrupted schema: truncated foreign key constraint data",
                    ));
                }
                let ref_col_len =
                    u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
                pos += 2;
                if pos + ref_col_len > data.len() {
                    return Err(Error::internal(
                        "corrupted schema: truncated foreign key constraint data",
                    ));
                }
                let ref_col = String::from_utf8(data[pos..pos + ref_col_len].to_vec())
                    .map_err(|_| Error::internal("corrupted schema: invalid foreign key name"))?;
                pos += ref_col_len;

                if pos + 2 > data.len() {
                    return Err(Error::internal(
                        "corrupted schema: truncated foreign key constraint data",
                    ));
                }
                let on_delete = crate::core::ForeignKeyAction::from_u8(data[pos])
                    .unwrap_or(crate::core::ForeignKeyAction::Restrict);
                pos += 1;
                let on_update = crate::core::ForeignKeyAction::from_u8(data[pos])
                    .unwrap_or(crate::core::ForeignKeyAction::Restrict);
                pos += 1;

                foreign_keys.push(crate::core::ForeignKeyConstraint {
                    column_index: col_idx,
                    column_name: col_name,
                    referenced_table: ref_table,
                    referenced_column: ref_col,
                    on_delete,
                    on_update,
                });
            }
        }

        // Default values section (after FK constraints, for backward compatibility).
        // Old WAL entries won't have this; populate_schema_defaults() fills from default_expr.
        if pos + 2 <= data.len() {
            let dv_count = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
            pos += 2;
            for i in 0..dv_count.min(columns.len()) {
                if pos + 2 > data.len() {
                    break;
                }
                let val_len = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
                pos += 2;
                if val_len > 0 && pos + val_len <= data.len() {
                    use super::persistence::deserialize_value;
                    columns[i].default_value = deserialize_value(&data[pos..pos + val_len])
                        .ok()
                        .map(|value| stored_default(value, columns[i].data_type));
                    pos += val_len;
                }
            }
        }

        // Clustering key (absent in schemas written before it existed)
        let older = pos + 2 > data.len();
        let mut cluster_key = Vec::new();
        if pos + 2 <= data.len() {
            let count = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
            pos += 2;
            for _ in 0..count {
                if pos + 2 > data.len() {
                    return Err(Error::internal(
                        "corrupted schema: truncated clustering key",
                    ));
                }
                let column = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
                pos += 2;
                if column >= columns.len() {
                    return Err(Error::internal(
                        "corrupted schema: clustering key names a column past the end",
                    ));
                }
                cluster_key.push(column);
            }
        }

        let table_checks = read_table_checks(data, &mut pos)?;
        let (table_id, auto_increment) = read_catalog_trailer(data.get(pos..).unwrap_or_default())?;

        let mut schema = Schema::with_foreign_keys(&table_name, columns, foreign_keys);
        schema.cluster_key = cluster_key;
        schema.table_checks = table_checks;
        schema.check_versioning()?;
        Ok((schema, table_id, auto_increment, older))
    }

    /// Serialize a schema to binary format for WAL
    pub fn serialize_schema(schema: &Schema) -> Vec<u8> {
        let mut buf = Vec::new();

        // Table name
        buf.extend_from_slice(&(schema.table_name.len() as u16).to_le_bytes());
        buf.extend_from_slice(schema.table_name.as_bytes());

        // Column count
        buf.extend_from_slice(&(schema.columns.len() as u16).to_le_bytes());

        // Columns
        for col in &schema.columns {
            // Column name
            buf.extend_from_slice(&(col.name.len() as u16).to_le_bytes());
            buf.extend_from_slice(col.name.as_bytes());

            // Data type (1 byte, + 2 bytes dimension for Vector)
            buf.push(type_tag(col));
            if col.data_type == DataType::Vector {
                buf.extend_from_slice(&col.vector_dimensions.to_le_bytes());
            }

            // Nullable (1 byte)
            buf.push(if col.nullable { 1 } else { 0 });

            // Primary key (1 byte)
            buf.push(if col.primary_key { 1 } else { 0 });

            // Auto-increment (1 byte)
            buf.push(if col.auto_increment { 1 } else { 0 });

            // Default expression (length-prefixed string, 0 length if None)
            if let Some(ref default_expr) = col.default_expr {
                buf.extend_from_slice(&(default_expr.len() as u16).to_le_bytes());
                buf.extend_from_slice(default_expr.as_bytes());
            } else {
                buf.extend_from_slice(&0u16.to_le_bytes());
            }

            // Check expression (length-prefixed string, 0 length if None)
            if let Some(ref check_expr) = col.check_expr {
                buf.extend_from_slice(&(check_expr.len() as u16).to_le_bytes());
                buf.extend_from_slice(check_expr.as_bytes());
            } else {
                buf.extend_from_slice(&0u16.to_le_bytes());
            }
        }

        // Foreign key constraints
        buf.extend_from_slice(&(schema.foreign_keys.len() as u16).to_le_bytes());
        for fk in &schema.foreign_keys {
            buf.extend_from_slice(&(fk.column_index as u16).to_le_bytes());
            buf.extend_from_slice(&(fk.column_name.len() as u16).to_le_bytes());
            buf.extend_from_slice(fk.column_name.as_bytes());
            buf.extend_from_slice(&(fk.referenced_table.len() as u16).to_le_bytes());
            buf.extend_from_slice(fk.referenced_table.as_bytes());
            buf.extend_from_slice(&(fk.referenced_column.len() as u16).to_le_bytes());
            buf.extend_from_slice(fk.referenced_column.as_bytes());
            buf.push(fk.on_delete.as_u8());
            buf.push(fk.on_update.as_u8());
        }

        // Default values section (after FK constraints for backward compatibility).
        // Old WAL readers stop after FKs; new readers detect this section by
        // checking if data remains.
        {
            use super::persistence::serialize_value;
            buf.extend_from_slice(&(schema.columns.len() as u16).to_le_bytes());
            for col in &schema.columns {
                if let Some(ref default_value) = col.default_value {
                    match serialize_value(default_value) {
                        Ok(val_bytes) => {
                            buf.extend_from_slice(&(val_bytes.len() as u16).to_le_bytes());
                            buf.extend_from_slice(&val_bytes);
                        }
                        _ => {
                            buf.extend_from_slice(&0u16.to_le_bytes());
                        }
                    }
                } else {
                    buf.extend_from_slice(&0u16.to_le_bytes());
                }
            }
        }

        // Clustering key (after the defaults; a reader without it stops there)
        buf.extend_from_slice(&(schema.cluster_key.len() as u16).to_le_bytes());
        for &column in &schema.cluster_key {
            buf.extend_from_slice(&(column as u16).to_le_bytes());
        }

        // Table CHECK constraints (after the clustering key; a reader without them stops there)
        write_table_checks(&mut buf, &schema.table_checks);

        buf
    }
}
