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

//! DDL Statement Execution
//!
//! This module implements execution of Data Definition Language (DDL) statements:
//! - CREATE TABLE
//! - DROP TABLE
//! - CREATE INDEX
//! - DROP INDEX
//! - ALTER TABLE
//! - CREATE VIEW
//! - DROP VIEW

use crate::common::names::eq_names;
use crate::core::{
    is_condition_type, not_a_condition, DataType, Error, ForeignKeyAction, ForeignKeyConstraint,
    Result, SchemaBuilder,
};
use crate::expr::compiler::{CompileContext, ExprCompiler};
use crate::expr::stored_default::evaluate_default_expr;
use crate::expr::vm::ExprVM;
use crate::parser::ast::*;
use crate::parser::reads::{is_aggregate_function, visit_column_refs_outside};
use crate::storage::mvcc::engine::ViewDefinition;
use crate::storage::traits::transaction::StatementTable;
use crate::storage::traits::{Engine, NewIndex, QueryResult};

/// The savepoint a statement that runs in parts takes before its first,
/// named so no written savepoint meets it
const STATEMENT_START: &str = "\u{0}statement";

/// Validate a foreign key reference and build a `ForeignKeyConstraint`.
///
/// Checks: parent table exists, referenced column exists and is PK/UNIQUE,
/// FK column exists in the schema being built. A key into the table being
/// created reads its columns from the builder and its UNIQUE columns from
/// `own_unique`.
#[allow(clippy::too_many_arguments)]
fn validate_fk_reference(
    engine: &dyn Engine,
    schema_builder: &SchemaBuilder,
    own_table_lower: &str,
    own_unique: &[&str],
    fk_col_name: &str,
    fk_col_display: &str,
    ref_table_lower: &str,
    ref_table_display: &str,
    ref_col_opt: Option<&str>,
    on_delete: ForeignKeyAction,
    on_update: ForeignKeyAction,
) -> Result<ForeignKeyConstraint> {
    let own = ref_table_lower == own_table_lower;
    // Validate parent table exists
    if !own && !engine.table_exists(ref_table_lower)? {
        return Err(Error::internal(format!(
            "foreign key on column '{}' references non-existent table '{}'",
            fk_col_display, ref_table_display
        )));
    }

    let parent_schema = match own {
        true => None,
        false => Some(engine.get_table_schema(ref_table_lower)?),
    };
    let own_column = |name: &str| {
        let columns = schema_builder.columns();
        schema_builder
            .column_index(name)
            .map(|at| (at, &columns[at]))
    };

    // Resolve referenced column (defaults to PK if not specified)
    let ref_col_name = if let Some(rc) = ref_col_opt {
        rc.to_string()
    } else {
        let pk = match &parent_schema {
            Some(schema) => schema
                .pk_column_index()
                .and_then(|idx| schema.columns.get(idx)),
            None => schema_builder.columns().iter().find(|c| c.primary_key),
        };
        pk.map(|c| c.name.to_lowercase()).ok_or_else(|| {
            Error::internal(format!(
                "table '{}' has no primary key for FK reference default",
                ref_table_display
            ))
        })?
    };

    // Validate referenced column exists and is PK or has unique index
    let referenced = match &parent_schema {
        Some(schema) => schema.find_column(&ref_col_name),
        None => own_column(&ref_col_name),
    };
    let (ref_col_idx, ref_col_def) = referenced.ok_or_else(|| {
        Error::internal(format!(
            "foreign key references non-existent column '{}' in table '{}'",
            ref_col_name, ref_table_display
        ))
    })?;

    if !ref_col_def.primary_key {
        let has_unique = match own {
            true => own_unique
                .iter()
                .any(|c| own_column(c).is_some_and(|(at, _)| at == ref_col_idx)),
            false => engine
                .get_all_indexes(ref_table_lower)
                .map(|indexes| {
                    indexes.iter().any(|idx| {
                        idx.is_unique()
                            && idx.column_ids().len() == 1
                            && idx.column_ids()[0] as usize == ref_col_idx
                    })
                })
                .unwrap_or(false),
        };

        if !has_unique {
            return Err(Error::internal(format!(
                "foreign key on '{}' references column '{}' in '{}' which is neither PRIMARY KEY nor UNIQUE",
                fk_col_display, ref_col_name, ref_table_display
            )));
        }
    }

    // Find FK column index in the schema being built
    let fk_col_idx = schema_builder.column_index(fk_col_name).ok_or_else(|| {
        Error::internal(format!(
            "foreign key column '{}' not found in table definition",
            fk_col_display
        ))
    })?;
    if own && fk_col_idx == ref_col_idx {
        return Err(Error::internal(format!(
            "foreign key column '{}' cannot reference itself",
            fk_col_display
        )));
    }

    // Reject SET NULL action on NOT NULL columns (would always fail at runtime)
    if (matches!(on_delete, ForeignKeyAction::SetNull)
        || matches!(on_update, ForeignKeyAction::SetNull))
        && !schema_builder.is_column_nullable(fk_col_idx)
    {
        return Err(Error::internal(format!(
            "foreign key column '{}' has ON {} SET NULL but is NOT NULL",
            fk_col_display,
            if matches!(on_delete, ForeignKeyAction::SetNull) {
                "DELETE"
            } else {
                "UPDATE"
            }
        )));
    }

    Ok(ForeignKeyConstraint {
        column_index: fk_col_idx,
        column_name: fk_col_name.to_string(),
        referenced_table: ref_table_lower.to_string(),
        referenced_column: ref_col_name,
        on_delete,
        on_update,
    })
}

/// An error for a column written with more than one CHECK or DEFAULT: a
/// column keeps one of each, and joining CHECKs by AND would judge a value
/// as AND does, not as CHECK does
fn refuse_repeated_constraints(column: &ColumnDefinition) -> Result<()> {
    let count =
        |of: fn(&ColumnConstraint) -> bool| column.constraints.iter().filter(|c| of(c)).count();
    if count(|c| matches!(c, ColumnConstraint::Check(_))) > 1 {
        return Err(Error::InvalidArgument(format!(
            "column {} takes one CHECK: join its conditions in one CHECK or write table CHECKs",
            column.name.value
        )));
    }
    if count(|c| matches!(c, ColumnConstraint::Default(_))) > 1 {
        return Err(Error::InvalidArgument(format!(
            "column {} takes one DEFAULT",
            column.name.value
        )));
    }
    Ok(())
}

/// An error for the first constraint of `column` that ALTER TABLE
/// `operation` cannot keep: refused, never accepted and ignored. ADD and
/// MODIFY COLUMN keep NOT NULL, DEFAULT and CHECK
fn refuse_unkept_constraints(column: &ColumnDefinition, operation: &str) -> Result<()> {
    refuse_repeated_constraints(column)?;
    let unkept = column.constraints.iter().find_map(|c| match c {
        ColumnConstraint::NotNull | ColumnConstraint::Default(_) | ColumnConstraint::Check(_) => {
            None
        }
        ColumnConstraint::Unique => Some("UNIQUE"),
        ColumnConstraint::PrimaryKey => Some("PRIMARY KEY"),
        ColumnConstraint::AutoIncrement => Some("AUTO_INCREMENT"),
        ColumnConstraint::References { .. } => Some("REFERENCES"),
    });
    match unkept {
        Some(constraint) => {
            let article = if constraint.starts_with('A') {
                "an"
            } else {
                "a"
            };
            Err(Error::InvalidArgument(format!(
                "ALTER TABLE {operation} does not take {article} {constraint} constraint"
            )))
        }
        None => Ok(()),
    }
}

/// An error when `check`, or an operand of its AND, OR, XOR or NOT, is a
/// column whose declared type, from `type_of`, a condition does not take
fn check_condition_columns(
    check: &Expression,
    type_of: &dyn Fn(&str) -> Option<DataType>,
) -> Result<()> {
    let column = match check {
        Expression::Infix(i)
            if matches!(
                i.op_type,
                InfixOperator::And | InfixOperator::Or | InfixOperator::Xor
            ) =>
        {
            check_condition_columns(&i.left, type_of)?;
            return check_condition_columns(&i.right, type_of);
        }
        Expression::Prefix(p) if p.op_type == PrefixOperator::Not => {
            return check_condition_columns(&p.right, type_of);
        }
        Expression::Identifier(id) => id.value.as_str(),
        Expression::QualifiedIdentifier(q) => q.name.value.as_str(),
        _ => return Ok(()),
    };
    match type_of(column) {
        Some(data_type) if !is_condition_type(data_type) => Err(not_a_condition(data_type)),
        _ => Ok(()),
    }
}

/// A DEFAULT or CHECK of `owner` is one value of one row: a subquery, an
/// aggregate or a window function in it is refused. A CHECK reads the row
/// through `columns`, and one naming a column the table lacks is refused too
fn constraint_expression(
    kind: &str,
    owner: &str,
    expr: &Expression,
    columns: Option<&[String]>,
) -> Result<()> {
    let aggregate = std::cell::Cell::new(false);
    let one_row = visit_column_refs_outside(
        expr,
        &|e| {
            let call =
                matches!(e, Expression::FunctionCall(f) if is_aggregate_function(&f.function));
            aggregate.set(aggregate.get() || call);
            call
        },
        &mut |_| {},
    );
    if !one_row || aggregate.get() {
        return Err(Error::invalid_argument(format!(
            "the {kind} of {owner} may not hold a subquery, an aggregate or a window function: {expr}"
        )));
    }
    if let Some(columns) = columns {
        ExprCompiler::new(&CompileContext::with_global_registry(columns))
            .compile(expr)
            .map_err(|e| {
                Error::invalid_argument(format!("the {kind} of {owner}: Compile error: {e}"))
            })?;
    }
    Ok(())
}

use super::context::ExecutionContext;
use super::query_cache::NestedPlan;
use super::result::ExecResult;
use super::Executor;

/// The name of the index a UNIQUE column of a new table gets
fn unique_index_name(table: &str, column: &str) -> String {
    format!("unique_{table}_{column}")
}

/// The name of the next table UNIQUE constraint's index of a new table, from
/// `*next` on: the first `unique_<table>_<n>` none of `taken` has, as a
/// UNIQUE column named like a number does
fn table_unique_index_name(table: &str, next: &mut usize, taken: &[NewIndex]) -> String {
    loop {
        let name = format!("unique_{table}_{next}");
        *next += 1;
        if !taken.iter().any(|index| eq_names(&index.name, &name)) {
            return name;
        }
    }
}

/// The name of the index a foreign key column of a new table gets
fn fk_index_name(table: &str, column: &str) -> String {
    format!("fk_{table}_{column}")
}

/// The name CREATE TABLE gave the index of a foreign key's lookups on
/// `column`, and the column's id, when a foreign key of `schema` reads it
fn fk_own_index_name(schema: &crate::core::Schema, column: &str) -> Option<(String, i32)> {
    let (index, col) = schema.find_column(column)?;
    schema
        .foreign_keys
        .iter()
        .any(|fk| fk.column_index == index)
        .then(|| (fk_index_name(&schema.table_name, &col.name), col.id as i32))
}

impl Executor {
    /// Execute a CREATE TABLE statement, its AS SELECT under the plan
    /// `plan` holds for it
    pub(crate) fn execute_create_table(
        &self,
        stmt: &CreateTableStatement,
        ctx: &ExecutionContext,
        plan: Option<&NestedPlan>,
    ) -> Result<Box<dyn QueryResult>> {
        let _turn = match stmt.system_versioning {
            true => Some(self.engine.versioning_turn()?),
            false => None,
        };
        let _ddl = self.engine.ddl_statement_guard()?;
        let table_name = &stmt.table_name.value;

        // Check if table already exists
        if self.engine.table_exists(table_name)? {
            if stmt.if_not_exists {
                return Ok(Box::new(ExecResult::empty()));
            }
            return Err(Error::TableAlreadyExists(table_name.to_string()));
        }

        // Check if a view with the same name exists
        if self.engine.view_exists(table_name)? {
            return Err(Error::internal(format!(
                "cannot create table '{}': a view with the same name exists",
                table_name
            )));
        }

        // Handle CREATE TABLE ... AS SELECT ...
        if let Some(ref select_stmt) = stmt.as_select {
            // Run as a parsed tree, the SELECT holds the plan its structure
            // keys, as a SELECT run alone does
            let tree_plan = match plan {
                Some(_) => None,
                None => self.query_cache.statement_plan(select_stmt),
            };
            return self.execute_create_table_as_select(
                table_name,
                select_stmt,
                stmt.if_not_exists,
                ctx,
                plan.and_then(NestedPlan::source).or(tree_plan.as_deref()),
            );
        }

        // Build schema from column definitions
        let mut schema_builder = SchemaBuilder::new(table_name.as_str());
        // The row a CHECK reads
        let column_names: Vec<String> = stmt
            .columns
            .iter()
            .map(|c| c.name.value.to_string())
            .collect();
        let declared_type = |name: &str| {
            let column = stmt
                .columns
                .iter()
                .find(|c| eq_names(&c.name.value, name))?;
            self.parse_data_type(&column.data_type).ok()
        };

        // Collect columns with UNIQUE constraints to create indexes after table creation
        let mut unique_columns: Vec<String> = Vec::new();

        // A table has one row identity: one PRIMARY KEY, on a column or the table
        let primary_keys = stmt
            .columns
            .iter()
            .flat_map(|c| &c.constraints)
            .filter(|c| matches!(c, ColumnConstraint::PrimaryKey))
            .count()
            + stmt
                .table_constraints
                .iter()
                .filter(|c| matches!(c, TableConstraint::PrimaryKey(_)))
                .count();
        if primary_keys > 1 {
            return Err(Error::Parse(format!(
                "table '{}' has more than one PRIMARY KEY",
                table_name
            )));
        }

        // PRIMARY KEY (col) at table level names the key column the way the
        // column's own constraint would
        let table_level_pk: Option<&str> = stmt.table_constraints.iter().find_map(|c| match c {
            TableConstraint::PrimaryKey(cols) if cols.len() == 1 => Some(cols[0].value.as_str()),
            _ => None,
        });
        // The columns of a composite PRIMARY KEY hold no NULL, or the
        // unique index that keeps the key would let (NULL, 1) in twice
        let composite_pk_columns: Vec<&str> = stmt
            .table_constraints
            .iter()
            .filter_map(|c| match c {
                TableConstraint::PrimaryKey(cols) if cols.len() > 1 => Some(cols),
                _ => None,
            })
            .flatten()
            .map(|c| c.value.as_str())
            .collect();

        for col_def in &stmt.columns {
            let col_name = &col_def.name.value;
            let data_type = self.parse_data_type(&col_def.data_type)?;
            let nullable = !col_def
                .constraints
                .iter()
                .any(|c| matches!(c, ColumnConstraint::NotNull))
                && !composite_pk_columns.iter().any(|pk| eq_names(pk, col_name));
            let is_primary_key = col_def
                .constraints
                .iter()
                .any(|c| matches!(c, ColumnConstraint::PrimaryKey))
                || table_level_pk.is_some_and(|pk| eq_names(pk, col_name));

            // Validate PRIMARY KEY type - only INTEGER is supported
            if is_primary_key && data_type != DataType::Integer {
                return Err(Error::Parse(format!(
                    "PRIMARY KEY column '{}' must be INTEGER type, got {:?}. Only INTEGER PRIMARY KEY is supported.",
                    col_name, data_type
                )));
            }

            let is_unique = col_def
                .constraints
                .iter()
                .any(|c| matches!(c, ColumnConstraint::Unique));

            let is_auto_increment = col_def
                .constraints
                .iter()
                .any(|c| matches!(c, ColumnConstraint::AutoIncrement));
            if is_auto_increment && !is_primary_key {
                return Err(Error::InvalidArgument(format!(
                    "AUTO_INCREMENT is allowed only on the INTEGER PRIMARY KEY, not on '{col_name}'"
                )));
            }

            // Extract DEFAULT expression
            refuse_repeated_constraints(col_def)?;
            let default_expr = col_def.constraints.iter().find_map(|c| {
                if let ColumnConstraint::Default(expr) = c {
                    Some(expr)
                } else {
                    None
                }
            });
            if let Some(expr) = default_expr {
                constraint_expression("DEFAULT", col_name, expr, None)?;
            }
            let default_expr = default_expr.map(|expr| format!("{}", expr));

            // Extract CHECK expression, which reads the row
            let check_expr = col_def.constraints.iter().find_map(|c| {
                if let ColumnConstraint::Check(expr) = c {
                    Some(expr)
                } else {
                    None
                }
            });
            if let Some(expr) = check_expr {
                constraint_expression("CHECK", col_name, expr, Some(&column_names))?;
                check_condition_columns(expr, &declared_type)?;
            }
            let check_expr = check_expr.map(|expr| format!("{}", expr));

            // Use add_with_constraints to include DEFAULT and CHECK
            schema_builder = schema_builder.add_with_constraints(
                col_name.as_str(),
                data_type,
                nullable && !is_primary_key,
                is_primary_key,
                is_auto_increment,
                default_expr,
                check_expr,
            );

            // Store vector dimension in SchemaColumn if this is a VECTOR type
            if data_type == DataType::Vector {
                let dim = crate::executor::utils::parse_vector_dimension(&col_def.data_type);
                if dim > 0 {
                    schema_builder = schema_builder.set_last_vector_dimensions(dim);
                }
            }

            // Track UNIQUE columns for index creation
            if is_unique && !is_primary_key {
                unique_columns.push(col_name.to_string());
            }
        }

        // The single columns kept UNIQUE, which a key into this table may name
        let table_lower = table_name.to_lowercase();
        let own_unique: Vec<&str> = unique_columns
            .iter()
            .map(String::as_str)
            .chain(stmt.table_constraints.iter().filter_map(|c| match c {
                TableConstraint::Unique(cols) if cols.len() == 1 => Some(cols[0].value.as_str()),
                _ => None,
            }))
            .collect();

        // Collect foreign key constraints from column-level REFERENCES
        for col_def in &stmt.columns {
            for constraint in &col_def.constraints {
                if let ColumnConstraint::References {
                    table: ref_table,
                    column: ref_col,
                    on_delete,
                    on_update,
                } = constraint
                {
                    let fk = validate_fk_reference(
                        &*self.engine,
                        &schema_builder,
                        &table_lower,
                        &own_unique,
                        col_def.name.value_lower.as_str(),
                        &col_def.name.value,
                        &ref_table.value_lower,
                        &ref_table.value,
                        ref_col.as_ref().map(|rc| rc.value_lower.as_str()),
                        *on_delete,
                        *on_update,
                    )?;
                    schema_builder = schema_builder.add_foreign_key(fk);
                }
            }
        }

        // Collect table-level UNIQUE and FOREIGN KEY constraints
        let mut table_unique_constraints: Vec<Vec<String>> = Vec::new();
        for constraint in &stmt.table_constraints {
            match constraint {
                TableConstraint::Unique(cols) => {
                    let col_names: Vec<String> = cols.iter().map(|c| c.value.to_string()).collect();
                    table_unique_constraints.push(col_names);
                }
                // A composite PRIMARY KEY is kept unique the way a composite
                // UNIQUE is; the row id stays the table's own
                TableConstraint::PrimaryKey(cols) if cols.len() > 1 => {
                    let col_names: Vec<String> = cols.iter().map(|c| c.value.to_string()).collect();
                    table_unique_constraints.push(col_names);
                }
                TableConstraint::ForeignKey(fk) => {
                    let fk_constraint = validate_fk_reference(
                        &*self.engine,
                        &schema_builder,
                        &table_lower,
                        &own_unique,
                        fk.column.value_lower.as_str(),
                        &fk.column.value,
                        &fk.ref_table.value_lower,
                        &fk.ref_table.value,
                        fk.ref_column.as_ref().map(|rc| rc.value_lower.as_str()),
                        fk.on_delete,
                        fk.on_update,
                    )?;
                    schema_builder = schema_builder.add_foreign_key(fk_constraint);
                }
                TableConstraint::Check(expr) => {
                    constraint_expression("CHECK", table_name, expr, Some(&column_names))?;
                    check_condition_columns(expr, &declared_type)?;
                    schema_builder = schema_builder.add_table_check(expr.to_string());
                }
                _ => {}
            }
        }

        // CLUSTER BY names columns of this table, in the order the sealed
        // rows are kept
        if !stmt.cluster_by.is_empty() {
            let mut key = Vec::with_capacity(stmt.cluster_by.len());
            for column in &stmt.cluster_by {
                let index = stmt
                    .columns
                    .iter()
                    .position(|c| eq_names(&c.name.value, &column.value))
                    .ok_or_else(|| Error::ColumnNotFound(column.value.to_string()))?;
                if key.contains(&index) {
                    return Err(Error::Parse(format!(
                        "CLUSTER BY names column '{}' twice",
                        column.value
                    )));
                }
                // The key orders rows, so every column of it must order
                let data_type = self.parse_data_type(&stmt.columns[index].data_type)?;
                if matches!(data_type, DataType::Json | DataType::Vector) {
                    return Err(Error::Parse(format!(
                        "CLUSTER BY column '{}' has type {:?}, which has no order",
                        column.value, data_type
                    )));
                }
                key.push(index);
            }
            schema_builder = schema_builder.cluster_by(key);
        }

        let schema = schema_builder.build();

        // Collect FK columns that need auto-created indexes (skip PK and UNIQUE columns),
        // one per column however many keys it carries
        let mut fk_index_columns: Vec<String> = Vec::new();
        for fk in &schema.foreign_keys {
            let col = &schema.columns[fk.column_index];
            // Skip if the column is already a PK (has PkIndex) or kept UNIQUE,
            // inline or by a table constraint, whose unique index serves the key
            if col.primary_key || fk_index_columns.contains(&col.name) {
                continue;
            }
            if own_unique.iter().any(|u| eq_names(u, &col.name)) {
                continue;
            }
            fk_index_columns.push(col.name.clone());
        }
        // The indexes the table is made with, built before it is reachable
        let mut indexes: Vec<NewIndex> = unique_columns
            .iter()
            .map(|c| NewIndex {
                name: unique_index_name(table_name, c),
                columns: vec![c.clone()],
                unique: true,
            })
            .collect();
        let mut next = 0;
        for columns in &table_unique_constraints {
            let name = table_unique_index_name(table_name, &mut next, &indexes);
            indexes.push(NewIndex {
                name,
                columns: columns.clone(),
                unique: true,
            });
        }
        indexes.extend(fk_index_columns.iter().map(|c| NewIndex {
            name: fk_index_name(table_name, c),
            columns: vec![c.clone()],
            unique: false,
        }));
        let mut active_tx = self.active_transaction.lock();
        match active_tx.as_mut() {
            // Its rollback would have to take back the table and its history
            Some(_) if stmt.system_versioning => {
                return Err(Error::NotSupported(
                    "CREATE TABLE ... WITH SYSTEM VERSIONING in an open transaction".to_string(),
                ));
            }
            None if stmt.system_versioning => {
                drop(active_tx);
                self.engine.create_versioned_table(schema, &indexes)?;
            }
            // The active transaction's rollback drops the table
            Some(tx_state) => {
                tx_state
                    .transaction
                    .create_table_with_indexes(table_name, schema, &indexes)?;
                self.engine.record_table_indexes(table_name, &indexes)?;
            }
            None => {
                drop(active_tx);
                self.engine.create_table_with_indexes(schema, &indexes)?;
            }
        }

        Ok(Box::new(ExecResult::empty()))
    }

    /// Execute CREATE TABLE ... AS SELECT ..., the SELECT under `plan`
    fn execute_create_table_as_select(
        &self,
        table_name: &str,
        select_stmt: &SelectStatement,
        _if_not_exists: bool,
        ctx: &ExecutionContext,
        plan: Option<&NestedPlan>,
    ) -> Result<Box<dyn QueryResult>> {
        use crate::core::Row;

        // Execute the SELECT query to get the result
        // Use execute_select for full query processing (DISTINCT, ORDER BY, etc.)
        let whole = super::query::CacheReadAhead::Whole;
        let mut result = self.execute_select_with_plan(select_stmt, ctx, None, plan, whole)?;
        let columns: Vec<String> = result.columns().to_vec();

        // Materialize the result to get the rows
        let mut rows: Vec<Row> = Vec::new();
        while result.next() {
            rows.push(result.take_row());
        }
        if let Some(err) = result.last_error() {
            return Err(err);
        }

        // Infer schema from the result columns and first row (if available)
        let mut schema_builder = SchemaBuilder::new(table_name);

        for (i, col_name) in columns.iter().enumerate() {
            // Infer data type from first row if available
            let data_type = if let Some(first_row) = rows.first() {
                if let Some(value) = first_row.get(i) {
                    Self::infer_data_type(value)
                } else {
                    DataType::Text // Default to TEXT
                }
            } else {
                DataType::Text // Default to TEXT for empty result
            };

            schema_builder = schema_builder.add_nullable(col_name, data_type);
        }

        let schema = schema_builder.build();

        let rows_count = rows.len();
        let mut active_tx = self.active_transaction.lock();
        match active_tx.as_mut() {
            // The active transaction's rollback drops the table and its rows,
            // and a failing row takes the statement back to before it
            Some(tx_state) => {
                let lower = table_name.to_lowercase();
                tx_state.transaction.create_savepoint(STATEMENT_START)?;
                let made = tx_state
                    .transaction
                    .create_table_with_indexes(table_name, schema, &[])
                    .and_then(|_| tx_state.transaction.get_statement_table(table_name))
                    .and_then(|table| {
                        let registered = tx_state.transaction.get_statement_table(table_name)?;
                        tx_state.tables.insert(lower.clone(), registered);
                        Ok(table)
                    });
                drop(active_tx);
                let filled = made.and_then(|mut table| {
                    rows.into_iter()
                        .try_for_each(|row| table.insert(row).map(drop))
                });
                let mut active_tx = self.active_transaction.lock();
                if let Some(tx_state) = active_tx.as_mut() {
                    if filled.is_err() {
                        tx_state.tables.remove(lower.as_str());
                        tx_state
                            .transaction
                            .rollback_to_savepoint(STATEMENT_START)?;
                    }
                    tx_state.transaction.release_savepoint(STATEMENT_START)?;
                }
                filled?;
            }
            // Created in a transaction of its own, which a failing row rolls back
            None => {
                drop(active_tx);
                let mut tx = self.begin_transaction()?;
                tx.create_table_with_indexes(table_name, schema, &[])?;
                let mut table = tx.get_statement_table(table_name)?;
                for row in rows {
                    table.insert(row)?;
                }
                drop(table);
                tx.commit()?;
            }
        }

        Ok(Box::new(ExecResult::with_rows_affected(rows_count as i64)))
    }

    /// Infer data type from a Value
    fn infer_data_type(value: &crate::core::Value) -> DataType {
        match value {
            crate::core::Value::Integer(_) => DataType::Integer,
            crate::core::Value::Float(_) => DataType::Float,
            crate::core::Value::Text(_) => DataType::Text,
            crate::core::Value::Boolean(_) => DataType::Boolean,
            crate::core::Value::Timestamp(_) => DataType::Timestamp,
            crate::core::Value::Extension(data) => data
                .first()
                .and_then(|&b| DataType::from_u8(b))
                .unwrap_or(DataType::Text),
            crate::core::Value::Null(_) => DataType::Text, // Default nulls to TEXT
        }
    }

    /// Execute a DROP TABLE statement
    pub(crate) fn execute_drop_table(
        &self,
        stmt: &DropTableStatement,
        _ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        let _ddl = self.engine.ddl_statement_guard()?;
        let table_name = &stmt.table_name.value;

        // Check if table exists
        if !self.engine.table_exists(table_name)? {
            if stmt.if_exists {
                return Ok(Box::new(ExecResult::empty()));
            }
            return Err(Error::TableNotFound(table_name.to_string()));
        }

        if !stmt.cascade {
            super::foreign_key::check_no_referencing_keys(&self.engine, table_name)?;
        }

        // Check if there's an active transaction
        let mut active_tx = self.active_transaction.lock();
        match active_tx.as_mut() {
            Some(tx_state) => {
                // WARNING: DROP TABLE within a transaction has limited rollback support.
                // On rollback, the table schema will be recreated but DATA WILL BE LOST.
                // This is because table data is immediately deleted and cannot be recovered.
                // For recoverable data deletion, use DELETE FROM instead.
                eprintln!(
                    "Warning: DROP TABLE '{}' within transaction - data cannot be recovered on rollback",
                    table_name
                );
                tx_state.transaction.drop_table(table_name)?;
            }
            None => {
                drop(active_tx);
                // No active transaction - use engine method directly (auto-committed with WAL)
                self.engine.drop_table_internal(table_name)?;
            }
        }

        Ok(Box::new(ExecResult::empty()))
    }

    /// Execute a CREATE INDEX statement
    pub(crate) fn execute_create_index(
        &self,
        stmt: &CreateIndexStatement,
        _ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        let _ddl = self.engine.ddl_statement_guard()?;
        let table_name = &stmt.table_name.value;
        let index_name = &stmt.index_name.value;

        // Check if table exists
        if !self.engine.table_exists(table_name)? {
            return Err(Error::TableNotFound(table_name.to_string()));
        }

        // Check if index already exists, under any spelling of its name
        if self
            .engine
            .get_version_store(table_name)?
            .resolve_index_name(index_name)?
            .is_some()
        {
            if stmt.if_not_exists {
                return Ok(Box::new(ExecResult::empty()));
            }
            return Err(Error::internal(format!(
                "index already exists: {}",
                index_name
            )));
        }

        // Determine index type
        let is_unique = stmt.is_unique;

        // Get table to validate columns exist
        let tx = self.begin_transaction()?;
        let table = tx.get_statement_table(table_name)?;
        let schema = table.schema();

        // Validate columns
        for col_id in &stmt.columns {
            let col_name = &col_id.value;
            let Some(&at) = schema.column_index_map().get(col_id.value_lower.as_str()) else {
                return Err(Error::ColumnNotFound(col_name.to_string()));
            };
            schema.columns[at].refuse_hidden("CREATE INDEX")?;
        }

        // Collect column names
        let column_names: Vec<String> = stmt.columns.iter().map(|c| c.value.to_string()).collect();
        let column_refs: Vec<&str> = column_names.iter().map(|s| s.as_str()).collect();

        // A unique index on a foreign key's column takes the place of the
        // non-unique index CREATE TABLE made for the key's lookups
        let replaces = match column_names.as_slice() {
            [column] if is_unique => fk_own_index_name(schema, column)
                .filter(|(name, column_id)| {
                    table.get_index(name).is_some_and(|index| {
                        !index.is_unique() && index.column_ids() == [*column_id]
                    })
                })
                .map(|(name, _)| name),
            _ => None,
        };

        // Check if IF NOT EXISTS should suppress errors:
        // 1. Index with same name already exists, OR
        // 2. An index already exists on the column(s) - this prevents errors like
        //    "cannot create non-unique index when unique already exists"
        if stmt.if_not_exists {
            // Check by name
            if table.get_index(index_name).is_some() {
                return Ok(Box::new(ExecResult::empty()));
            }
            // For single-column indexes, also check if column already has an index
            if column_names.len() == 1
                && replaces.is_none()
                && table.has_index_on_column(&column_names[0])
            {
                return Ok(Box::new(ExecResult::empty()));
            }
        }

        // Convert USING clause IndexMethod to core IndexType
        let requested_index_type = stmt.index_method.map(|method| match method {
            crate::parser::ast::IndexMethod::BTree => crate::core::IndexType::BTree,
            crate::parser::ast::IndexMethod::Hash => crate::core::IndexType::Hash,
            crate::parser::ast::IndexMethod::Bitmap => crate::core::IndexType::Bitmap,
            crate::parser::ast::IndexMethod::Hnsw => crate::core::IndexType::Hnsw,
        });

        // HNSW only supports single-column indexes — reject multi-column early
        if requested_index_type == Some(crate::core::IndexType::Hnsw) && column_names.len() > 1 {
            return Err(Error::invalid_argument(
                "HNSW index must be on a single vector column; multi-column HNSW indexes are not supported",
            ));
        }

        // Extract HNSW-specific options from WITH clause
        let mut hnsw_m: Option<u16> = None;
        let mut hnsw_ef_construction: Option<u16> = None;
        let mut hnsw_ef_search: Option<u16> = None;
        let mut hnsw_distance_metric: Option<u8> = None;
        let is_hnsw = requested_index_type == Some(crate::core::IndexType::Hnsw);
        for (key, value) in &stmt.options {
            match key.as_str() {
                "m" => {
                    let v = value.parse::<u16>().map_err(|_| {
                        Error::invalid_argument(format!(
                            "invalid value for HNSW option 'm': '{}' (expected integer >= 2)",
                            value
                        ))
                    })?;
                    if v < 2 {
                        return Err(Error::invalid_argument(format!(
                            "HNSW option 'm' must be >= 2, got {}",
                            v
                        )));
                    }
                    hnsw_m = Some(v);
                }
                "ef_construction" => {
                    hnsw_ef_construction = Some(value.parse::<u16>().map_err(|_| {
                        Error::invalid_argument(format!(
                            "invalid value for HNSW option 'ef_construction': '{}' (expected positive integer)",
                            value
                        ))
                    })?);
                }
                "ef_search" => {
                    hnsw_ef_search = Some(value.parse::<u16>().map_err(|_| {
                        Error::invalid_argument(format!(
                            "invalid value for HNSW option 'ef_search': '{}' (expected positive integer)",
                            value
                        ))
                    })?);
                }
                "metric" | "distance" => {
                    let metric =
                        crate::storage::index::HnswDistanceMetric::from_name(&value.to_lowercase())
                            .ok_or_else(|| {
                                Error::invalid_argument(format!(
                            "unknown HNSW distance metric '{}' (expected: l2, cosine, or ip)",
                            value
                        ))
                            })?;
                    hnsw_distance_metric = Some(metric.as_u8());
                }
                other if is_hnsw => {
                    return Err(Error::invalid_argument(format!(
                        "unknown HNSW index option '{}' (valid options: m, ef_construction, ef_search, metric)",
                        other
                    )));
                }
                _ => {}
            }
        }

        // Create the index (supports both single and multi-column)
        let has_hnsw_opts = hnsw_m.is_some()
            || hnsw_ef_construction.is_some()
            || hnsw_ef_search.is_some()
            || hnsw_distance_metric.is_some();
        if has_hnsw_opts && requested_index_type == Some(crate::core::IndexType::Hnsw) {
            // Auto-tune default M based on vector dimensions when not explicitly set
            if hnsw_m.is_none() {
                let dims = schema
                    .find_column(&column_names[0])
                    .map(|(_, col)| col.vector_dimensions as usize)
                    .unwrap_or(0);
                hnsw_m = Some(crate::storage::index::default_m_for_dims(dims) as u16);
            }
            // HNSW with custom params — use dedicated method
            table.create_hnsw_index(
                index_name,
                column_refs[0],
                is_unique,
                hnsw_m.unwrap() as usize,
                hnsw_ef_construction.unwrap_or(crate::storage::index::default_ef_construction(
                    hnsw_m.unwrap() as usize,
                ) as u16) as usize,
                hnsw_ef_search.unwrap_or(crate::storage::index::default_ef_search(
                    hnsw_m.unwrap() as usize
                ) as u16) as usize,
                crate::storage::index::HnswDistanceMetric::from_u8(
                    hnsw_distance_metric.unwrap_or(0),
                )
                .unwrap_or(crate::storage::index::HnswDistanceMetric::L2),
            )?;
        } else {
            // Standard index creation with optional type hint
            table.create_index_beside(
                index_name,
                &column_refs,
                is_unique,
                requested_index_type,
                replaces.as_deref(),
            )?;
        }

        // Get the created index to determine its actual type for WAL persistence
        let index_type = table
            .get_index(index_name)
            .map(|idx| idx.index_type())
            .unwrap_or(crate::core::IndexType::BTree);

        // Always read back the effective HNSW params from the created index so
        // the WAL persists the exact values used at runtime. This covers both the
        // no-WITH path (all params auto-tuned from dims) and partial-WITH paths
        // (e.g., WITH(metric='cosine') where ef_* are still auto-tuned).
        if index_type == crate::core::IndexType::Hnsw
            && let Some(idx) = table.get_index(index_name)
            && let Some(hnsw) = idx
                .as_any()
                .downcast_ref::<crate::storage::index::HnswIndex>()
        {
            let (m, efc, efs, met) = hnsw.params();
            hnsw_m = Some(m as u16);
            hnsw_ef_construction = Some(efc as u16);
            hnsw_ef_search = Some(efs as u16);
            hnsw_distance_metric = Some(met as u8);
        }

        // Record index creation to WAL for persistence.
        // If WAL write fails, rollback the in-memory index to prevent ghost state
        // where the index exists in memory but won't survive restart.
        if let Err(e) = self.engine.record_create_index(
            table_name,
            index_name,
            &column_names,
            is_unique,
            index_type,
            hnsw_m,
            hnsw_ef_construction,
            hnsw_ef_search,
            hnsw_distance_metric,
        ) {
            // Rollback: remove the index we just created
            let _ = table.drop_index(index_name);
            return Err(e);
        }
        // The replaced index goes once the new one is in the log, so a crash
        // between the two records replays both
        if let Some(replaced) = &replaces {
            self.drop_recorded_index(table_name, &*table, replaced)?;
        }
        self.engine.index_changed(table_name);

        Ok(Box::new(ExecResult::empty()))
    }

    /// Execute a DROP INDEX statement
    pub(crate) fn execute_drop_index(
        &self,
        stmt: &DropIndexStatement,
        _ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        let _ddl = self.engine.ddl_statement_guard()?;
        let index_name = &stmt.index_name.value;

        // Get table name if specified
        let table_name = match &stmt.table_name {
            Some(t) => t.value.to_string(),
            None => {
                return Err(Error::InvalidArgument(
                    "DROP INDEX requires table name".to_string(),
                ))
            }
        };

        // Check if table exists
        if !self.engine.table_exists(&table_name)? {
            if stmt.if_exists {
                return Ok(Box::new(ExecResult::empty()));
            }
            return Err(Error::TableNotFound(table_name));
        }

        // The index the name refers to, by its stored name
        let Some(index_name) = self
            .engine
            .get_version_store(&table_name)?
            .resolve_index_name(index_name)?
        else {
            if stmt.if_exists {
                return Ok(Box::new(ExecResult::empty()));
            }
            return Err(Error::IndexNotFound(index_name.to_string()));
        };
        self.engine.check_table_writable(&table_name)?;
        self.engine
            .refuse_history_change(&table_name, "DROP INDEX")?;

        // The table is opened before the drop is recorded: a refusal records nothing
        let tx = self.begin_transaction()?;
        let table = tx.get_ddl_table(&table_name)?;

        self.drop_recorded_index(&table_name, &*table, &index_name)?;

        Ok(Box::new(ExecResult::empty()))
    }

    /// Drops `index_name` of `table`: recorded first, so a crash cannot
    /// bring back an index memory no longer has, then the side files no
    /// index serves any more go
    fn drop_recorded_index(
        &self,
        table_name: &str,
        table: &dyn crate::storage::traits::Table,
        index_name: &str,
    ) -> Result<()> {
        self.engine.record_drop_index(table_name, index_name)?;
        table.drop_index(index_name)?;
        self.engine.discard_uncovered_side_files(table_name);
        self.engine.index_changed(table_name);
        Ok(())
    }

    /// An error when `column` takes the row identity's name and a view's
    /// text names it: an older build read the column there, and once the
    /// column is renamed or dropped the same text reads the row identity
    fn check_views_keep_reserved_reads(&self, column: &str) -> Result<()> {
        if crate::core::check_column_name(column).is_ok() {
            return Ok(());
        }
        for name in self.engine.list_views()? {
            let Some(view) = self.engine.get_view_lowercase(&name)? else {
                continue;
            };
            let mut lexer = crate::parser::Lexer::new(&view.query);
            loop {
                let token = lexer.next_token();
                match token.token_type {
                    crate::parser::TokenType::Eof | crate::parser::TokenType::Error => break,
                    crate::parser::TokenType::Identifier
                        if crate::core::check_column_name(&token.literal).is_err() =>
                    {
                        return Err(Error::invalid_argument(format!(
                            "view {} reads {}, which names the row identity once column \
                             {column} is renamed or dropped; drop or replace the view first",
                            view.original_name, token.literal
                        )));
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    /// An error when `stmt` changes a history table, or takes from a
    /// system-versioned one a name or a column its history goes by; the
    /// engine refuses the change of a column's type itself
    fn refuse_versioned_alter(&self, stmt: &AlterTableStatement) -> Result<()> {
        let table = &stmt.table_name.value;
        let what = match stmt.operation {
            AlterTableOperation::AddColumn => "ADD COLUMN",
            AlterTableOperation::DropColumn => "DROP COLUMN",
            AlterTableOperation::RenameColumn => "RENAME COLUMN",
            AlterTableOperation::RenameTable => "RENAME TABLE",
            _ => return self.engine.refuse_history_change(table, "ALTER TABLE"),
        };
        self.engine.refuse_versioned_change(table, what)
    }

    /// Execute an ALTER TABLE statement
    pub(crate) fn execute_alter_table(
        &self,
        stmt: &AlterTableStatement,
        _ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        let table_name = &stmt.table_name.value;

        // Check if table exists
        if !self.engine.table_exists(table_name)? {
            return Err(Error::TableNotFound(table_name.to_string()));
        }

        // One ALTER at a time, from its schema change to its WAL record, so
        // the log replays the changes in the order they were made
        #[cfg(feature = "test-failpoints")]
        crate::executor::failpoints::alter_ddl_guard_next();
        let _turn = match stmt.operation {
            AlterTableOperation::AddSystemVersioning
            | AlterTableOperation::DropSystemVersioning => Some(self.engine.versioning_turn()?),
            _ => None,
        };
        let _ddl = self.engine.ddl_statement_guard()?;
        self.refuse_versioned_alter(stmt)?;

        // Get the table for modifications
        let mut tx = self.begin_transaction()?;
        let mut table = tx.get_ddl_table(table_name)?;

        // Process the single ALTER TABLE operation
        match stmt.operation {
            AlterTableOperation::AddColumn => {
                if let Some(ref col_def) = stmt.column_def {
                    refuse_unkept_constraints(col_def, "ADD COLUMN")?;
                    let data_type = self.parse_data_type(&col_def.data_type)?;
                    let nullable = !col_def
                        .constraints
                        .iter()
                        .any(|c| matches!(c, ColumnConstraint::NotNull));

                    // Extract default expression if present
                    let default_expr = col_def.constraints.iter().find_map(|c| {
                        if let ColumnConstraint::Default(expr) = c {
                            Some(expr)
                        } else {
                            None
                        }
                    });
                    if let Some(expr) = default_expr {
                        constraint_expression("DEFAULT", &col_def.name.value, expr, None)?;
                    }
                    let default_expr = default_expr.map(|expr| expr.to_string());

                    // Pre-compute the default value for schema evolution (backfilling existing rows)
                    // The default_expr string is also stored for new INSERTs
                    let default_value = if let Some(ref expr_str) = default_expr {
                        let val = evaluate_default_expr(expr_str, &col_def.name.value, data_type)?;
                        if val.is_null() {
                            None
                        } else {
                            Some(val)
                        }
                    } else {
                        None
                    };
                    // The existing rows take the default: it must be storable
                    if let Some(crate::core::Value::Timestamp(t)) = &default_value {
                        crate::core::value::timestamp_in_range(*t)?;
                    }
                    let check_expr = col_def.constraints.iter().find_map(|c| match c {
                        ColumnConstraint::Check(expr) => Some(expr),
                        _ => None,
                    });

                    let mut change = self.engine.begin_column_change(table_name)?;
                    let previous_schema = self.engine.get_table_schema(table_name)?;
                    // The schema takes the column now; the rows follow once
                    // the change is recorded
                    let vector_dimensions = if data_type == DataType::Vector {
                        crate::executor::utils::parse_vector_dimension(&col_def.data_type)
                    } else {
                        0
                    };
                    let mut column = crate::core::SchemaColumn::with_default_value(
                        previous_schema.columns.len(),
                        col_def.name.value.as_str(),
                        data_type,
                        nullable,
                        false,
                        false,
                        default_expr.clone(),
                        default_value,
                        check_expr.map(|expr| expr.to_string()),
                    );
                    column.vector_dimensions = vector_dimensions;
                    // Refused before anything changes when a volume would not map
                    let mut added = crate::core::Schema::clone(&previous_schema);
                    added.add_column(column.clone())?;
                    // The CHECK reads the row with the column in it
                    let names: Vec<String> = added.columns.iter().map(|c| c.name.clone()).collect();
                    let check = match (check_expr, &column.check_expr) {
                        (Some(expr), Some(text)) => {
                            constraint_expression("CHECK", &column.name, expr, Some(&names))?;
                            let declared_type = |name: &str| {
                                let column = added.columns.iter().find(|c| eq_names(&c.name, name));
                                column.map(|c| c.data_type)
                            };
                            check_condition_columns(expr, &declared_type)?;
                            Some(super::dml::compile_check(
                                &added,
                                &names,
                                Some(&column.name),
                                text,
                            )?)
                        }
                        _ => None,
                    };
                    self.engine.check_column_change(
                        table_name,
                        &added,
                        crate::storage::mvcc::engine::ColumnEvent::Added(&column.name),
                    )?;
                    self.engine.add_column_schema(table_name, column.clone())?;
                    change.mark_changed();

                    // Refresh engine's schema cache from version store
                    // The table modified the version_store schema, but engine has a separate cache
                    self.engine.refresh_schema_cache(table_name)?;
                    #[cfg(feature = "test-failpoints")]
                    crate::executor::failpoints::add_column_published();
                    // The checks below read the rows already there with the
                    // column begun here, not as a volume's column of the name
                    if let Err(error) = self.engine.note_column_added(table_name, &column.name) {
                        self.engine
                            .reopen_after_refused_add(table_name, previous_schema)?;
                        change.finish();
                        return Err(error);
                    }

                    // A NOT NULL column with no default has no value for a row already there
                    if !nullable && column.default_value.is_none() {
                        let refused = match self.engine.added_column_finds_rows(table_name) {
                            Ok(true) => Err(Error::not_null_constraint(&column.name)),
                            Ok(false) => Ok(()),
                            Err(error) => Err(error),
                        };
                        if let Err(error) = refused {
                            self.engine
                                .reopen_after_refused_add(table_name, previous_schema)?;
                            change.finish();
                            return Err(error);
                        }
                    }

                    // Each row already there passes the CHECK, the column
                    // holding what the row takes for it
                    if let Some(check) = &check {
                        let filler = crate::storage::mvcc::table::absent_cell(&column);
                        let vm = std::cell::RefCell::new(ExprVM::new());
                        let judge = |row: &crate::core::Row| {
                            if row.len() == names.len() {
                                return super::dml::run_check(&mut vm.borrow_mut(), check, row);
                            }
                            let mut values: Vec<_> = row.iter().cloned().collect();
                            values.push(filler.clone());
                            let row = crate::core::Row::from_values(values);
                            super::dml::run_check(&mut vm.borrow_mut(), check, &row)
                        };
                        if let Err(error) = self.engine.judge_added_column_rows(table_name, &judge)
                        {
                            self.engine
                                .reopen_after_refused_add(table_name, previous_schema)?;
                            change.finish();
                            return Err(error);
                        }
                    }

                    // Record ALTER TABLE ADD COLUMN to WAL for persistence
                    if let Err(error) = self.engine.record_alter_table_add_column(
                        table_name,
                        &column,
                        vector_dimensions,
                    ) {
                        self.engine
                            .reopen_after_refused_add(table_name, previous_schema)?;
                        change.finish();
                        return Err(error);
                    }
                    // The rows follow the recorded change
                    self.engine.lay_out_rows(table_name)?;
                    change.finish();
                } else {
                    return Err(Error::InvalidArgument(
                        "ADD COLUMN requires column definition".to_string(),
                    ));
                }
            }
            AlterTableOperation::DropColumn => {
                if let Some(ref col_name) = stmt.column_name {
                    self.check_views_keep_reserved_reads(&col_name.value)?;
                    // A column another CHECK reads stays; its own CHECK goes with it
                    let schema = self.engine.get_table_schema(table_name)?;
                    if let Some(idx) = schema.get_column_index(&col_name.value) {
                        let own = schema.columns[idx].name.as_str();
                        let checks = super::dml::compile_check_programs(&schema)?;
                        if let Some(check) = checks.iter().find(|check| {
                            check.reads.contains(&idx) && check.column.as_deref() != Some(own)
                        }) {
                            let owner = check.column.as_deref().unwrap_or(table_name);
                            return Err(Error::invalid_argument(format!(
                                "cannot drop column {own}: the CHECK of {owner} reads it: {}",
                                check.text
                            )));
                        }
                        // A column another table's foreign key references stays
                        let referencing = super::foreign_key::find_referencing_fks(
                            &self.engine,
                            &schema.table_name_lower,
                        );
                        let lower = &schema.columns[idx].name_lower;
                        if let Some((child, fk)) = referencing
                            .iter()
                            .find(|(_, fk)| fk.referenced_column == *lower)
                        {
                            return Err(Error::invalid_argument(format!(
                                "cannot drop column {own}: the foreign key on {child}({}) references it",
                                fk.column_name
                            )));
                        }
                    }
                    self.engine
                        .drop_column_logged(table_name, &col_name.value)?;
                } else {
                    return Err(Error::InvalidArgument(
                        "DROP COLUMN requires column name".to_string(),
                    ));
                }
            }
            AlterTableOperation::RenameColumn => match (&stmt.column_name, &stmt.new_column_name) {
                (Some(old_name), Some(new_name)) => {
                    self.check_views_keep_reserved_reads(&old_name.value)?;
                    self.engine
                        .check_referrers_writable(table_name, &old_name.value)?;
                    let mut change = self.engine.begin_column_change(table_name)?;
                    let previous_schema = self.engine.get_table_schema(table_name)?;
                    // Refused before anything changes when a volume would not map
                    let mut renamed = crate::core::Schema::clone(&previous_schema);
                    renamed.rename_column(&old_name.value, new_name.value.as_str())?;
                    self.engine.check_column_change(
                        table_name,
                        &renamed,
                        crate::storage::mvcc::engine::ColumnEvent::Renamed(
                            &old_name.value,
                            &new_name.value,
                        ),
                    )?;
                    table.rename_column(&old_name.value, &new_name.value)?;
                    change.mark_changed();

                    // Refresh schema cache FIRST so invalidate_mappings sees the renamed schema
                    self.engine.refresh_schema_cache(table_name)?;

                    // Record ALTER TABLE RENAME COLUMN to WAL for persistence,
                    // before the manifest takes the rename with its log position
                    if let Err(error) = self.engine.record_alter_table_rename_column(
                        table_name,
                        &old_name.value,
                        &new_name.value,
                    ) {
                        self.engine
                            .restore_column_schema(table_name, previous_schema)?;
                        change.finish();
                        return Err(error);
                    }
                    if let Err(error) = self.engine.rename_index_column(
                        table_name,
                        &old_name.value,
                        &new_name.value,
                    ) {
                        change.finish();
                        return Err(error);
                    }
                    self.engine.rename_referenced_column(
                        table_name,
                        &old_name.value,
                        &new_name.value,
                    );

                    // Propagate rename alias to cold volumes
                    self.engine.propagate_column_alias(
                        table_name,
                        &new_name.value,
                        &old_name.value,
                    )?;
                    change.finish();
                }
                _ => {
                    return Err(Error::InvalidArgument(
                        "RENAME COLUMN requires old and new column names".to_string(),
                    ));
                }
            },
            AlterTableOperation::ModifyColumn => {
                if let Some(ref col_def) = stmt.column_def {
                    refuse_unkept_constraints(col_def, "MODIFY COLUMN")?;
                    let schema = self.engine.get_table_schema(table_name)?;
                    let (at, column) = schema
                        .find_column(&col_def.name.value)
                        .ok_or_else(|| Error::ColumnNotFound(col_def.name.value.to_string()))?;
                    let visible = schema.visible_columns();
                    let names: Vec<String> = visible.map(|(_, c)| c.name.clone()).collect();
                    let mut default = None;
                    let mut check = None;
                    for constraint in &col_def.constraints {
                        match constraint {
                            ColumnConstraint::Default(expr) if default.is_none() => {
                                constraint_expression("DEFAULT", &column.name, expr, None)?;
                                default = Some(expr.to_string());
                            }
                            ColumnConstraint::Check(expr) if check.is_none() => {
                                constraint_expression("CHECK", &column.name, expr, Some(&names))?;
                                // The modified column reads as its new type
                                let declared_type = |name: &str| {
                                    if eq_names(name, &col_def.name.value) {
                                        return self.parse_data_type(&col_def.data_type).ok();
                                    }
                                    let other =
                                        schema.columns.iter().find(|c| eq_names(&c.name, name));
                                    other.map(|c| c.data_type)
                                };
                                check_condition_columns(expr, &declared_type)?;
                                check = Some(expr.to_string());
                            }
                            _ => {}
                        }
                    }
                    let data_type = self.parse_data_type(&col_def.data_type)?;
                    let nullable = !col_def
                        .constraints
                        .iter()
                        .any(|c| matches!(c, ColumnConstraint::NotNull));
                    let vector_dimensions = if data_type == DataType::Vector {
                        crate::executor::utils::parse_vector_dimension(&col_def.data_type)
                    } else {
                        0
                    };
                    // Each row the table holds is judged by the CHECK the
                    // column takes and, its type changing, by every CHECK
                    // of the table that reads it
                    let retyped = data_type != column.data_type
                        || vector_dimensions != column.vector_dimensions;
                    let mut next = crate::core::Schema::clone(&schema);
                    if let Some(text) = &check {
                        next.columns[at].check_expr = Some(text.clone());
                    }
                    // A CHECK the table keeps that reads the column as a
                    // condition must take its new type
                    if retyped {
                        let new_type =
                            |name: &str| eq_names(name, &col_def.name.value).then_some(data_type);
                        let column_checks = next
                            .columns
                            .iter()
                            .filter_map(|c| Some((c.check_expr.as_deref()?, c.name.as_str())));
                        let table_checks = next
                            .table_checks
                            .iter()
                            .map(|t| (t.as_str(), table_name.as_str()));
                        for (text, owner) in column_checks.chain(table_checks) {
                            let expr =
                                crate::parser::parse_stored_expression(text, "CHECK", owner)?;
                            check_condition_columns(&expr, &new_type)?;
                        }
                    }
                    let mut judges = super::dml::compile_check_programs(&next)?;
                    judges.retain(|judged| {
                        let taken = check.is_some()
                            && judged.column.as_deref() == Some(column.name.as_str());
                        taken || (retyped && judged.reads.contains(&at))
                    });
                    let vm = std::cell::RefCell::new(ExprVM::new());
                    let judge = |row: &crate::core::Row| {
                        judges.iter().try_for_each(|judged| {
                            super::dml::run_check(&mut vm.borrow_mut(), judged, row)
                        })
                    };
                    self.engine.change_column_type(
                        &crate::storage::mvcc::engine::ColumnTypeChange {
                            table: table_name,
                            column: &col_def.name.value,
                            data_type,
                            nullable,
                            vector_dimensions,
                            default: default.as_deref(),
                            check: check.as_deref(),
                            judge: (!judges.is_empty()).then_some(&judge as _),
                        },
                    )?;
                } else {
                    return Err(Error::InvalidArgument(
                        "MODIFY COLUMN requires column definition".to_string(),
                    ));
                }
            }
            AlterTableOperation::DropColumnDefault | AlterTableOperation::DropColumnCheck => {
                let name = stmt.column_name.as_ref().ok_or_else(|| {
                    Error::InvalidArgument("ALTER COLUMN requires a column name".to_string())
                })?;
                let schema = self.engine.get_table_schema(table_name)?;
                let (_, column) = schema
                    .find_column(&name.value)
                    .ok_or_else(|| Error::ColumnNotFound(name.value.to_string()))?;
                let default = stmt.operation == AlterTableOperation::DropColumnDefault;
                // A column with none to drop is left as it is
                let held = match default {
                    true => column
                        .default_expr
                        .as_deref()
                        .is_some_and(|text| !text.eq_ignore_ascii_case("NULL")),
                    false => column.check_expr.is_some(),
                };
                if held {
                    self.engine.change_column_type(
                        &crate::storage::mvcc::engine::ColumnTypeChange {
                            table: table_name,
                            column: &column.name,
                            data_type: column.data_type,
                            nullable: column.nullable,
                            vector_dimensions: column.vector_dimensions,
                            default: default.then_some("NULL"),
                            check: (!default).then_some(""),
                            judge: None,
                        },
                    )?;
                }
            }
            AlterTableOperation::ClusterBy => {
                // The key names columns of this table; the schema checks that
                // each exists, appears once and has an order
                let key: Vec<usize> = {
                    let schema = table.schema();
                    stmt.cluster_by
                        .iter()
                        .map(|column| {
                            schema
                                .get_column_index(&column.value)
                                .ok_or_else(|| Error::ColumnNotFound(column.value.to_string()))
                        })
                        .collect::<Result<_>>()?
                };
                self.engine.set_cluster_key(table_name, key.clone())?;
                self.engine
                    .record_alter_table_cluster_by(table_name, &key)?;
            }
            AlterTableOperation::DropClusterBy => {
                self.engine.set_cluster_key(table_name, Vec::new())?;
                self.engine.record_alter_table_cluster_by(table_name, &[])?;
            }
            AlterTableOperation::AutoIncrement(next) => {
                if !table
                    .schema()
                    .columns
                    .iter()
                    .any(|column| column.auto_increment)
                {
                    return Err(Error::invalid_argument(format!(
                        "table '{}' has no AUTO_INCREMENT column",
                        table_name
                    )));
                }
                self.engine.set_auto_increment(table_name, next)?;
            }
            AlterTableOperation::AddSystemVersioning => {
                self.engine.add_system_versioning(table_name, tx.id())?;
            }
            AlterTableOperation::DropSystemVersioning => {
                self.engine.drop_system_versioning(table_name)?;
            }
            AlterTableOperation::RenameTable => {
                if let Some(ref new_name) = stmt.new_table_name {
                    if self.engine.view_exists(&new_name.value)? {
                        return Err(Error::internal(format!(
                            "cannot rename table '{}' to '{}': a view with the same name exists",
                            table_name, new_name.value
                        )));
                    }
                    tx.rename_table(table_name, &new_name.value)?;

                    // Record ALTER TABLE RENAME TO WAL for persistence
                    self.engine
                        .record_alter_table_rename(table_name, &new_name.value)?;
                } else {
                    return Err(Error::InvalidArgument(
                        "RENAME TABLE requires new table name".to_string(),
                    ));
                }
            }
        }

        tx.commit()?;

        Ok(Box::new(ExecResult::empty()))
    }

    /// Execute a CREATE VIEW statement
    pub(crate) fn execute_create_view(
        &self,
        stmt: &CreateViewStatement,
        ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        let view_name = &stmt.view_name.value;
        if stmt.if_not_exists && self.engine.get_view(view_name)?.is_some() {
            return Ok(Box::new(ExecResult::empty()));
        }
        let query_sql = stmt.query.to_string();
        // The view's columns are the ones its query names, its rows not fetched
        let view = ViewDefinition::new(view_name, query_sql);
        let mut result = self.execute_view_body(&view, ctx)?;
        let columns = result.columns().to_vec();
        result.close()?;
        // Two names alike as a reference resolves them, lowercase
        let lower: Vec<String> = columns.iter().map(|c| c.to_lowercase()).collect();
        for (i, column) in columns.iter().enumerate() {
            if lower[..i].contains(&lower[i]) {
                return Err(Error::invalid_argument(format!(
                    "column '{}' is named more than once in view '{}'",
                    column, view_name
                )));
            }
        }

        let _ddl = self.engine.ddl_statement_guard()?;

        // Check if a table with the same name exists
        if self.engine.table_exists(view_name)? {
            return Err(Error::TableAlreadyExists(view_name.to_string()));
        }

        // Create the view (engine handles if_not_exists logic)
        self.engine
            .create_view(view_name, view.query, Some(columns), stmt.if_not_exists)?;

        Ok(Box::new(ExecResult::empty()))
    }

    /// Execute a DROP VIEW statement
    pub(crate) fn execute_drop_view(
        &self,
        stmt: &DropViewStatement,
        _ctx: &ExecutionContext,
    ) -> Result<Box<dyn QueryResult>> {
        let _ddl = self.engine.ddl_statement_guard()?;
        let view_name = &stmt.view_name.value;

        // Drop the view (engine handles if_exists logic)
        self.engine.drop_view(view_name, stmt.if_exists)?;

        Ok(Box::new(ExecResult::empty()))
    }

    /// Parse a SQL data type string to DataType enum
    pub(crate) fn parse_data_type(&self, type_str: &str) -> Result<DataType> {
        let upper = type_str.to_uppercase();
        let base_type = upper.split('(').next().unwrap_or(&upper);

        match base_type {
            "INTEGER" | "INT" | "BIGINT" | "SMALLINT" | "TINYINT" => Ok(DataType::Integer),
            "FLOAT" | "DOUBLE" | "REAL" | "DECIMAL" | "NUMERIC" => Ok(DataType::Float),
            "TEXT" | "VARCHAR" | "CHAR" | "STRING" | "CLOB" => Ok(DataType::Text),
            "BOOLEAN" | "BOOL" => Ok(DataType::Boolean),
            // Date and time are all stored as Timestamp
            "TIMESTAMP" | "DATETIME" | "DATE" | "TIME" => Ok(DataType::Timestamp),
            "JSON" | "JSONB" => Ok(DataType::Json),
            // Binary data stored as Text (base64 encoded)
            "BLOB" | "BINARY" | "VARBINARY" => Ok(DataType::Text),
            "VECTOR" => Ok(DataType::Vector),
            _ => Err(Error::Type(format!("Unknown data type: {}", type_str))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::mvcc::engine::MVCCEngine;
    use std::sync::Arc;

    fn create_test_executor() -> Executor {
        let engine = MVCCEngine::in_memory();
        engine.open_engine().unwrap();
        Executor::new(Arc::new(engine))
    }

    /// The build that writes no history yet parses the statements and
    /// refuses the two that begin one
    #[cfg(not(feature = "test-failpoints"))]
    #[test]
    fn a_history_does_not_begin_before_it_is_written() {
        let executor = create_test_executor();
        executor
            .execute("CREATE TABLE t (id INTEGER PRIMARY KEY)")
            .unwrap();
        for sql in [
            "ALTER TABLE t ADD SYSTEM VERSIONING",
            "CREATE TABLE u (id INTEGER PRIMARY KEY) WITH SYSTEM VERSIONING",
        ] {
            match executor.execute(sql).map(|_| ()) {
                Err(Error::NotSupported(why)) => assert!(why.contains("not supported yet")),
                other => panic!("{sql}: {other:?}"),
            }
        }
        assert!(!executor.engine().table_exists("u").unwrap());
        assert!(!executor.engine().table_exists("t_history").unwrap());
    }

    /// A versioned commit holds the turn and may wait for the DDL guard, so
    /// a statement that waits for the turn holds no guard
    #[cfg(feature = "test-failpoints")]
    #[test]
    fn a_statement_that_waits_for_the_turn_holds_no_ddl_guard() {
        for (setup, sql) in [
            (
                "CREATE TABLE t (id INTEGER PRIMARY KEY)",
                "ALTER TABLE t ADD SYSTEM VERSIONING",
            ),
            (
                "CREATE TABLE t (id INTEGER PRIMARY KEY) WITH SYSTEM VERSIONING",
                "ALTER TABLE t DROP SYSTEM VERSIONING",
            ),
            (
                "CREATE TABLE u (id INTEGER PRIMARY KEY)",
                "CREATE TABLE t (id INTEGER PRIMARY KEY) WITH SYSTEM VERSIONING",
            ),
        ] {
            let executor = Arc::new(create_test_executor());
            executor.execute(setup).unwrap();
            let turn = executor.engine().versioning_turn().unwrap();
            let waiting = Arc::clone(&executor);
            let statement = std::thread::spawn(move || waiting.execute(sql).map(|_| ()));
            std::thread::sleep(std::time::Duration::from_millis(100));
            let (done, other) = std::sync::mpsc::channel();
            let beside = Arc::clone(&executor);
            let guard = std::thread::spawn(move || {
                let taken = beside.engine().ddl_statement_guard().map(|_| ());
                let _ = done.send(taken.is_ok());
            });
            let taken = other.recv_timeout(std::time::Duration::from_secs(5));
            assert!(!statement.is_finished(), "{sql} did not wait for the turn");
            drop(turn);
            statement.join().unwrap().unwrap();
            guard.join().unwrap();
            assert_eq!(taken, Ok(true), "{sql} held the guard");
        }
    }

    #[test]
    fn test_create_table() {
        let executor = create_test_executor();

        let result = executor
            .execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT NOT NULL)")
            .unwrap();
        assert_eq!(result.rows_affected(), 0);

        // Verify table exists
        assert!(executor.engine().table_exists("users").unwrap());
    }

    #[test]
    fn test_create_table_if_not_exists() {
        let executor = create_test_executor();

        executor
            .execute("CREATE TABLE users (id INTEGER PRIMARY KEY)")
            .unwrap();

        // Should not error with IF NOT EXISTS
        let result = executor
            .execute("CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY)")
            .unwrap();
        assert_eq!(result.rows_affected(), 0);
    }

    #[test]
    fn test_create_table_already_exists() {
        let executor = create_test_executor();

        executor
            .execute("CREATE TABLE users (id INTEGER PRIMARY KEY)")
            .unwrap();

        // Should error without IF NOT EXISTS
        let result = executor.execute("CREATE TABLE users (id INTEGER PRIMARY KEY)");
        assert!(result.is_err());
    }

    #[test]
    fn test_drop_table() {
        let executor = create_test_executor();

        executor
            .execute("CREATE TABLE users (id INTEGER PRIMARY KEY)")
            .unwrap();
        assert!(executor.engine().table_exists("users").unwrap());

        executor.execute("DROP TABLE users").unwrap();
        assert!(!executor.engine().table_exists("users").unwrap());
    }

    #[test]
    fn test_drop_table_if_exists() {
        let executor = create_test_executor();

        // Should not error with IF EXISTS
        let result = executor
            .execute("DROP TABLE IF EXISTS nonexistent")
            .unwrap();
        assert_eq!(result.rows_affected(), 0);
    }

    #[test]
    fn test_drop_table_not_found() {
        let executor = create_test_executor();

        let result = executor.execute("DROP TABLE nonexistent");
        assert!(result.is_err());
    }

    #[test]
    fn test_create_index() {
        let executor = create_test_executor();

        executor
            .execute("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT)")
            .unwrap();

        let result = executor
            .execute("CREATE INDEX idx_name ON users (name)")
            .unwrap();
        assert_eq!(result.rows_affected(), 0);
    }

    #[test]
    fn test_create_unique_index() {
        let executor = create_test_executor();

        executor
            .execute("CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT)")
            .unwrap();

        let result = executor
            .execute("CREATE UNIQUE INDEX idx_email ON users (email)")
            .unwrap();
        assert_eq!(result.rows_affected(), 0);
    }

    #[test]
    fn test_parse_data_type() {
        let executor = create_test_executor();

        assert_eq!(
            executor.parse_data_type("INTEGER").unwrap(),
            DataType::Integer
        );
        assert_eq!(executor.parse_data_type("INT").unwrap(), DataType::Integer);
        assert_eq!(
            executor.parse_data_type("BIGINT").unwrap(),
            DataType::Integer
        );
        assert_eq!(executor.parse_data_type("FLOAT").unwrap(), DataType::Float);
        assert_eq!(executor.parse_data_type("DOUBLE").unwrap(), DataType::Float);
        assert_eq!(executor.parse_data_type("TEXT").unwrap(), DataType::Text);
        assert_eq!(
            executor.parse_data_type("VARCHAR(255)").unwrap(),
            DataType::Text
        );
        assert_eq!(
            executor.parse_data_type("BOOLEAN").unwrap(),
            DataType::Boolean
        );
        assert_eq!(
            executor.parse_data_type("TIMESTAMP").unwrap(),
            DataType::Timestamp
        );
        assert_eq!(executor.parse_data_type("JSON").unwrap(), DataType::Json);
    }
}
