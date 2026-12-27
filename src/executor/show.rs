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

//! SHOW and DESCRIBE statement execution
//!
//! This module handles metadata query commands:
//! - SHOW TABLES
//! - SHOW VIEWS
//! - SHOW CREATE TABLE
//! - SHOW CREATE VIEW
//! - SHOW INDEXES
//! - DESCRIBE

use crate::common::KeySet;

use crate::common::SmartString;
use crate::core::row_vec::RowVec;
use crate::core::{DataType, Error, Result, Row, SchemaColumn, Value};
use crate::parser::ast::*;
use crate::parser::token::TokenType;
use crate::parser::Lexer;
use crate::storage::traits::transaction::{StatementTable, TableUse};
use crate::storage::traits::{Engine, QueryResult};

use super::context::ExecutionContext;
use super::Executor;
use crate::storage::traits::result::ExecutorResult;

impl Executor {
    /// Execute SHOW TABLES statement
    pub(crate) fn execute_show_tables(
        &self,
        _stmt: &ShowTablesStatement,
        _ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        let tx = self.begin_transaction()?;
        let tables = tx.list_tables()?;

        let columns = vec!["table_name".to_string()];
        let mut rows = RowVec::with_capacity(tables.len());
        for (i, name) in tables.into_iter().enumerate() {
            rows.push((
                i as i64,
                Row::from_values(vec![Value::Text(SmartString::from_string(name))]),
            ));
        }

        Ok(Box::new(ExecutorResult::new(columns, rows)))
    }

    /// Execute SHOW VIEWS statement
    pub(crate) fn execute_show_views(
        &self,
        _stmt: &ShowViewsStatement,
        _ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        let views = self.engine.list_views()?;

        let columns = vec!["view_name".to_string()];
        let mut rows = RowVec::with_capacity(views.len());
        for (i, name) in views.into_iter().enumerate() {
            rows.push((
                i as i64,
                Row::from_values(vec![Value::Text(SmartString::from_string(name))]),
            ));
        }

        Ok(Box::new(ExecutorResult::new(columns, rows)))
    }

    /// Execute SHOW CREATE TABLE statement
    pub(crate) fn execute_show_create_table(
        &self,
        stmt: &ShowCreateTableStatement,
        _ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        let table_name = &stmt.table_name.value;
        let tx = self.begin_transaction()?;
        let table = tx.get_read_table_at(table_name, None, TableUse::Metadata)?;
        let schema = table.schema();

        // A single-column unique index is its column's UNIQUE, a wider one a
        // table UNIQUE, a composite PRIMARY KEY among them, in name order
        let mut unique_columns: KeySet<String> = KeySet::default();
        let mut unique_keys: Vec<(String, Vec<String>)> = Vec::new();
        if let Ok(indexes) = self.engine.list_table_indexes(table_name) {
            for index_name in indexes.keys() {
                if let Some(index) = table.get_index(index_name) {
                    let col_names = index.column_names();
                    if !index.is_unique() {
                        continue;
                    }
                    match col_names {
                        [column] => {
                            unique_columns.insert(column.to_lowercase());
                        }
                        _ => unique_keys.push((index_name.clone(), names(col_names))),
                    }
                }
            }
        }
        unique_keys.sort_unstable();

        // Build CREATE TABLE statement
        let mut create_sql = format!("CREATE TABLE {} (", SqlName(table_name));
        let col_defs: Vec<String> = schema
            .visible_columns()
            .map(|(_, col)| {
                let mut def = format!("{} {}", ColumnDefinitionName(&col.name), column_type(col));
                if col.primary_key {
                    def.push_str(" PRIMARY KEY");
                    if col.auto_increment {
                        def.push_str(" AUTO_INCREMENT");
                    }
                } else {
                    // Check if this column has a UNIQUE constraint
                    if unique_columns.contains(&col.name_lower) {
                        def.push_str(" UNIQUE");
                    }
                    if !col.nullable {
                        def.push_str(" NOT NULL");
                    }
                }
                // Add DEFAULT if present
                if let Some(default_expr) = &col.default_expr {
                    def.push_str(&format!(" DEFAULT {}", default_expr));
                }
                // Add CHECK constraint if present
                if let Some(check) = &col.check_expr {
                    def.push_str(&format!(" {}", check_clause(check)));
                }
                def
            })
            .collect();
        create_sql.push_str(&col_defs.join(", "));
        for (_, columns) in &unique_keys {
            create_sql.push_str(&format!(", UNIQUE ({})", columns.join(", ")));
        }

        // Add foreign key constraints
        for fk in &schema.foreign_keys {
            create_sql.push_str(&format!(
                ", FOREIGN KEY ({}) REFERENCES {}({}) ON DELETE {} ON UPDATE {}",
                SqlName(&fk.column_name),
                SqlName(&fk.referenced_table),
                SqlName(&fk.referenced_column),
                fk.on_delete,
                fk.on_update
            ));
        }
        for check in &schema.table_checks {
            create_sql.push_str(&format!(", {}", check_clause(check)));
        }

        create_sql.push(')');
        if !schema.cluster_key.is_empty() {
            let key = schema
                .cluster_key
                .iter()
                .map(|&c| schema.columns[c].name.as_str());
            create_sql.push_str(&format!(" CLUSTER BY ({})", names(key).join(", ")));
        }
        if schema.is_versioned() {
            create_sql.push_str(" WITH SYSTEM VERSIONING");
        }

        let columns = vec!["Table".to_string(), "Create Table".to_string()];
        let mut rows = RowVec::with_capacity(1);
        rows.push((
            0,
            Row::from_values(vec![
                Value::Text(SmartString::new(table_name)),
                Value::Text(SmartString::from_string(create_sql)),
            ]),
        ));

        Ok(Box::new(ExecutorResult::new(columns, rows)))
    }

    /// Execute SHOW CREATE VIEW statement
    pub(crate) fn execute_show_create_view(
        &self,
        stmt: &ShowCreateViewStatement,
        _ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        let view_name = &stmt.view_name.value;

        // Get the view definition
        let view_def = self
            .engine
            .get_view(view_name)?
            .ok_or_else(|| Error::ViewNotFound(view_name.to_string()))?;

        // Build CREATE VIEW statement
        let create_sql = format!(
            "CREATE VIEW {} AS {}",
            SqlName(&view_def.original_name),
            view_def.query
        );

        let columns = vec!["View".to_string(), "Create View".to_string()];
        let mut rows = RowVec::with_capacity(1);
        rows.push((
            0,
            Row::from_values(vec![
                Value::Text(SmartString::new(&view_def.original_name)),
                Value::Text(SmartString::from_string(create_sql)),
            ]),
        ));

        Ok(Box::new(ExecutorResult::new(columns, rows)))
    }

    /// Execute SHOW INDEXES statement
    pub(crate) fn execute_show_indexes(
        &self,
        stmt: &ShowIndexesStatement,
        _ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        let table_name = &stmt.table_name.value;

        // Get a table reference to access indexes
        let tx = self.begin_transaction()?;
        let table = tx.get_read_table_at(table_name, None, TableUse::Metadata)?;

        // Get index info from version store through the table
        let index_names = {
            let indexes = self.engine.list_table_indexes(table_name)?;
            indexes.keys().cloned().collect::<Vec<_>>()
        };

        // Build rows with: table_name, index_name, column_name, index_type, is_unique, options
        let columns = vec![
            "table_name".to_string(),
            "index_name".to_string(),
            "column_name".to_string(),
            "index_type".to_string(),
            "is_unique".to_string(),
            "options".to_string(),
        ];

        let mut rows = RowVec::with_capacity(index_names.len());
        let mut row_id = 0i64;
        for index_name in index_names {
            // Try to get index details from the table's underlying storage
            if let Some(index) = table.get_index(&index_name) {
                let column_names = index.column_names();
                // Show all columns for multi-column indexes
                let column_name = if column_names.len() > 1 {
                    format!("({})", column_names.join(", "))
                } else {
                    column_names
                        .first()
                        .map(|s| s.to_string())
                        .unwrap_or_default()
                };
                let is_unique = index.is_unique();
                let index_type = index.index_type().as_str().to_uppercase();

                // Build options string for HNSW indexes
                let options = if index_type == "HNSW" {
                    let metric = match index.hnsw_distance_metric() {
                        Some(0) => "l2",
                        Some(1) => "cosine",
                        Some(2) => "ip",
                        _ => "cosine",
                    };
                    let m = index.hnsw_m().unwrap_or(16);
                    let ef = index.hnsw_ef_construction().unwrap_or(200);
                    let mut options = format!("metric={}, m={}, ef_construction={}", metric, m, ef);
                    if let Some(ef_search) = index.default_ef_search() {
                        options.push_str(&format!(", ef_search={}", ef_search));
                    }
                    options
                } else {
                    String::new()
                };

                rows.push((
                    row_id,
                    Row::from_values(vec![
                        Value::Text(SmartString::new(table_name)),
                        Value::Text(SmartString::new(&index_name)),
                        Value::Text(SmartString::from_string(column_name)),
                        Value::Text(SmartString::from_string(index_type)),
                        Value::Boolean(is_unique),
                        Value::Text(SmartString::from_string(options)),
                    ]),
                ));
                row_id += 1;
            }
        }

        Ok(Box::new(ExecutorResult::new(columns, rows)))
    }

    /// Execute DESCRIBE statement - shows table structure
    pub(crate) fn execute_describe(
        &self,
        stmt: &DescribeStatement,
        _ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        let table_name = &stmt.table_name.value;
        let tx = self.begin_transaction()?;
        let table = tx.get_read_table_at(table_name, None, TableUse::Metadata)?;
        let schema = table.schema();

        // Column headers: Field, Type, Null, Key, Default, Extra
        let columns = vec![
            "Field".to_string(),
            "Type".to_string(),
            "Null".to_string(),
            "Key".to_string(),
            "Default".to_string(),
            "Extra".to_string(),
        ];

        // Build unique/multi-column key sets from indexes (matching MySQL conventions)
        // Single-column UNIQUE -> UNI, composite UNIQUE first col -> MUL
        let mut unique_columns: KeySet<String> = KeySet::default();
        let mut mul_columns: KeySet<String> = KeySet::default();
        if let Ok(indexes) = self.engine.list_table_indexes(table_name) {
            for index_name in indexes.keys() {
                if let Some(index) = table.get_index(index_name) {
                    let col_names = index.column_names();
                    if index.is_unique() && col_names.len() == 1 {
                        unique_columns.insert(col_names[0].to_lowercase());
                    } else if col_names.len() > 1 {
                        // MySQL shows MUL for columns that are part of a composite index
                        for name in col_names {
                            mul_columns.insert(name.to_lowercase());
                        }
                    }
                }
            }
        }

        let mut rows = RowVec::with_capacity(schema.columns.len());
        for (i, col) in schema.visible_columns() {
            let type_str = column_type(col);

            // Determine nullability
            let null_str = if col.nullable { "YES" } else { "NO" };

            // Determine key type (MySQL convention: PRI > UNI > MUL)
            let key_str = if col.primary_key {
                "PRI"
            } else if unique_columns.contains(&col.name_lower) {
                "UNI"
            } else if schema.foreign_keys.iter().any(|fk| fk.column_index == i)
                || mul_columns.contains(&col.name_lower)
            {
                "MUL"
            } else {
                ""
            };

            // Get default value if any
            let default_str = col
                .default_expr
                .as_ref()
                .map(|v| v.to_string())
                .unwrap_or_default();

            // Extra: auto_increment, then the column's CHECK
            let extra = col.auto_increment.then(|| "auto_increment".to_string());
            let check = col.check_expr.as_deref().map(check_clause);
            let extra_str = extra
                .into_iter()
                .chain(check)
                .collect::<Vec<_>>()
                .join(", ");

            rows.push((
                i as i64,
                Row::from_values(vec![
                    Value::Text(SmartString::new(&col.name)),
                    Value::Text(SmartString::from_string(type_str)),
                    Value::Text(SmartString::new(null_str)),
                    Value::Text(SmartString::new(key_str)),
                    Value::Text(SmartString::from_string(default_str)),
                    Value::Text(SmartString::from_string(extra_str)),
                ]),
            ));
        }

        Ok(Box::new(ExecutorResult::new(columns, rows)))
    }
}

/// The type `col` was declared with, as CREATE TABLE reads it back: a
/// VECTOR with its dimension when it has one
fn column_type(col: &SchemaColumn) -> String {
    match col.data_type {
        DataType::Vector if col.vector_dimensions > 0 => {
            format!("VECTOR({})", col.vector_dimensions)
        }
        data_type => data_type.to_string(),
    }
}

/// A CHECK clause of `check`, parenthesized once: a stored condition that
/// one pair of parentheses already wraps is written as it is
fn check_clause(check: &str) -> String {
    if wrapped(check) {
        format!("CHECK {check}")
    } else {
        format!("CHECK ({check})")
    }
}

/// Whether `sql` opens with a parenthesis that closes at its very end, read
/// with the parser's own tokens so quoted text and names count no parenthesis
fn wrapped(sql: &str) -> bool {
    let mut lexer = Lexer::new(sql);
    let mut depth = 0usize;
    loop {
        let token = lexer.next_token();
        match (token.token_type, token.literal.as_str()) {
            (TokenType::Comment, _) => {}
            (TokenType::Punctuator, "(") => depth += 1,
            (TokenType::Punctuator, ")") if depth > 0 => {
                depth -= 1;
                if depth == 0 {
                    return lexer.next_token().token_type == TokenType::Eof;
                }
            }
            _ if depth == 0 => return false,
            (TokenType::Eof | TokenType::Error, _) => return false,
            _ => {}
        }
    }
}

/// Each of `columns` as a name CREATE TABLE reads back
fn names<S: AsRef<str>>(columns: impl IntoIterator<Item = S>) -> Vec<String> {
    columns
        .into_iter()
        .map(|column| SqlName(column.as_ref()).to_string())
        .collect()
}
