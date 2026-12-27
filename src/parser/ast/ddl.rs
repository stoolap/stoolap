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

//! CREATE, DROP and ALTER

use super::{Expression, Identifier, SelectStatement};
use crate::common::SmartString;
use crate::core::ForeignKeyAction;
use crate::parser::token::Token;
use std::fmt;

/// CREATE TABLE statement
#[derive(Debug, Clone, PartialEq)]
pub struct CreateTableStatement {
    pub token: Token,
    pub table_name: Identifier,
    pub if_not_exists: bool,
    pub columns: Vec<ColumnDefinition>,
    /// Table-level constraints (UNIQUE(cols), CHECK(expr), etc.)
    pub table_constraints: Vec<TableConstraint>,
    /// Optional SELECT statement for CREATE TABLE ... AS SELECT
    pub as_select: Option<Box<SelectStatement>>,
    /// Columns the sealed rows are ordered by (CLUSTER BY); empty when none
    pub cluster_by: Vec<Identifier>,
    /// WITH SYSTEM VERSIONING: the table keeps its rows' history
    pub system_versioning: bool,
}

impl fmt::Display for CreateTableStatement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut result = String::from("CREATE TABLE ");
        if self.if_not_exists {
            result.push_str("IF NOT EXISTS ");
        }
        if let Some(ref select) = self.as_select {
            result.push_str(&format!("{} AS {}", self.table_name, select));
            return write!(f, "{}", result);
        }
        result.push_str(&format!("{} (", self.table_name));
        let cols: Vec<String> = self.columns.iter().map(|c| c.to_string()).collect();
        result.push_str(&cols.join(", "));
        if !self.table_constraints.is_empty() {
            let constraints: Vec<String> = self
                .table_constraints
                .iter()
                .map(|c| c.to_string())
                .collect();
            result.push_str(", ");
            result.push_str(&constraints.join(", "));
        }
        result.push(')');
        if !self.cluster_by.is_empty() {
            let columns: Vec<String> = self.cluster_by.iter().map(|c| c.to_string()).collect();
            result.push_str(&format!(" CLUSTER BY ({})", columns.join(", ")));
        }
        if self.system_versioning {
            result.push_str(" WITH SYSTEM VERSIONING");
        }
        write!(f, "{}", result)
    }
}

/// Column definition
#[derive(Debug, Clone, PartialEq)]
pub struct ColumnDefinition {
    pub name: Identifier,
    pub data_type: SmartString,
    pub constraints: Vec<ColumnConstraint>,
}

impl fmt::Display for ColumnDefinition {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut result = format!("{} {}", self.name, self.data_type);
        for constraint in &self.constraints {
            result.push_str(&format!(" {}", constraint));
        }
        write!(f, "{}", result)
    }
}

/// Column constraint
#[derive(Debug, Clone, PartialEq)]
pub enum ColumnConstraint {
    NotNull,
    PrimaryKey,
    Unique,
    AutoIncrement,
    Default(Expression),
    Check(Expression),
    References {
        table: Identifier,
        column: Option<Identifier>,
        on_delete: ForeignKeyAction,
        on_update: ForeignKeyAction,
    },
}

impl fmt::Display for ColumnConstraint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ColumnConstraint::NotNull => write!(f, "NOT NULL"),
            ColumnConstraint::PrimaryKey => write!(f, "PRIMARY KEY"),
            ColumnConstraint::Unique => write!(f, "UNIQUE"),
            ColumnConstraint::AutoIncrement => write!(f, "AUTO_INCREMENT"),
            ColumnConstraint::Default(expr) => write!(f, "DEFAULT {}", expr),
            ColumnConstraint::Check(expr) => write!(f, "CHECK ({})", expr),
            ColumnConstraint::References {
                table,
                column,
                on_delete,
                on_update,
            } => {
                write!(f, "REFERENCES {}", table)?;
                if let Some(col) = column {
                    write!(f, "({})", col)?;
                }
                if *on_delete != ForeignKeyAction::Restrict {
                    write!(f, " ON DELETE {}", on_delete)?;
                }
                if *on_update != ForeignKeyAction::Restrict {
                    write!(f, " ON UPDATE {}", on_update)?;
                }
                Ok(())
            }
        }
    }
}

/// Table-level constraint (applied to the table rather than a single column)
#[derive(Debug, Clone, PartialEq)]
pub enum TableConstraint {
    /// UNIQUE(col1, col2, ...)
    Unique(Vec<Identifier>),
    /// CHECK(expression) - boxed to reduce enum size
    Check(Box<Expression>),
    /// PRIMARY KEY(col1, col2, ...) - composite primary key (not yet fully supported)
    PrimaryKey(Vec<Identifier>),
    /// FOREIGN KEY(col) REFERENCES table(col) ON DELETE ... ON UPDATE ...
    /// Boxed to reduce enum size (Identifier is large)
    ForeignKey(Box<ForeignKeyTableConstraint>),
}

/// Fields for a table-level FOREIGN KEY constraint (boxed to reduce TableConstraint enum size)
#[derive(Debug, Clone, PartialEq)]
pub struct ForeignKeyTableConstraint {
    pub column: Identifier,
    pub ref_table: Identifier,
    pub ref_column: Option<Identifier>,
    pub on_delete: ForeignKeyAction,
    pub on_update: ForeignKeyAction,
}

impl fmt::Display for TableConstraint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TableConstraint::Unique(cols) => {
                let col_names: Vec<&str> = cols.iter().map(|c| c.value.as_str()).collect();
                write!(f, "UNIQUE({})", col_names.join(", "))
            }
            TableConstraint::Check(expr) => write!(f, "CHECK({})", expr),
            TableConstraint::PrimaryKey(cols) => {
                let col_names: Vec<&str> = cols.iter().map(|c| c.value.as_str()).collect();
                write!(f, "PRIMARY KEY({})", col_names.join(", "))
            }
            TableConstraint::ForeignKey(fk) => {
                write!(f, "FOREIGN KEY({}) REFERENCES {}", fk.column, fk.ref_table)?;
                if let Some(ref col) = fk.ref_column {
                    write!(f, "({})", col)?;
                }
                if fk.on_delete != ForeignKeyAction::Restrict {
                    write!(f, " ON DELETE {}", fk.on_delete)?;
                }
                if fk.on_update != ForeignKeyAction::Restrict {
                    write!(f, " ON UPDATE {}", fk.on_update)?;
                }
                Ok(())
            }
        }
    }
}

/// Helper enum for parsing - either a column definition or a table constraint
#[derive(Debug, Clone, PartialEq)]
pub enum ColumnOrConstraint {
    Column(ColumnDefinition),
    Constraint(TableConstraint),
}

/// DROP TABLE statement
#[derive(Debug, Clone, PartialEq)]
pub struct DropTableStatement {
    pub token: Token,
    pub table_name: Identifier,
    pub if_exists: bool,
    /// CASCADE: the other tables' foreign keys into the table go with it
    pub cascade: bool,
}

impl fmt::Display for DropTableStatement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut result = String::from("DROP TABLE ");
        if self.if_exists {
            result.push_str("IF EXISTS ");
        }
        result.push_str(&self.table_name.to_string());
        if self.cascade {
            result.push_str(" CASCADE");
        }
        write!(f, "{}", result)
    }
}

/// ALTER TABLE operation type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlterTableOperation {
    AddColumn,
    DropColumn,
    RenameColumn,
    ModifyColumn,
    RenameTable,
    /// CLUSTER BY (cols): the order the sealed rows are kept in
    ClusterBy,
    /// DROP CLUSTER BY: the sealed rows return to row id order
    DropClusterBy,
    /// AUTO_INCREMENT = n: the next generated id is n
    AutoIncrement(i64),
    /// ALTER COLUMN name DROP DEFAULT: the column's default is NULL
    DropColumnDefault,
    /// ALTER COLUMN name DROP CHECK: the column has no CHECK of its own
    DropColumnCheck,
    /// ADD SYSTEM VERSIONING: the table keeps its rows' history from now on
    AddSystemVersioning,
    /// DROP SYSTEM VERSIONING: the history ends, its table stays
    DropSystemVersioning,
}

/// ALTER TABLE statement
#[derive(Debug, Clone, PartialEq)]
pub struct AlterTableStatement {
    pub token: Token,
    pub table_name: Identifier,
    pub operation: AlterTableOperation,
    pub column_def: Option<ColumnDefinition>,
    pub column_name: Option<Identifier>,
    pub new_column_name: Option<Identifier>,
    pub new_table_name: Option<Identifier>,
    /// Columns of a CLUSTER BY operation
    pub cluster_by: Vec<Identifier>,
}

impl fmt::Display for AlterTableStatement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut result = format!("ALTER TABLE {} ", self.table_name);
        match self.operation {
            AlterTableOperation::AddColumn => {
                if let Some(ref col) = self.column_def {
                    result.push_str(&format!("ADD COLUMN {}", col));
                }
            }
            AlterTableOperation::DropColumn => {
                if let Some(ref name) = self.column_name {
                    result.push_str(&format!("DROP COLUMN {}", name));
                }
            }
            AlterTableOperation::RenameColumn => {
                if let (Some(old), Some(new)) = (&self.column_name, &self.new_column_name) {
                    result.push_str(&format!("RENAME COLUMN {} TO {}", old, new));
                }
            }
            AlterTableOperation::ModifyColumn => {
                if let Some(ref col) = self.column_def {
                    result.push_str(&format!("MODIFY COLUMN {}", col));
                }
            }
            AlterTableOperation::DropColumnDefault => {
                if let Some(ref name) = self.column_name {
                    result.push_str(&format!("ALTER COLUMN {} DROP DEFAULT", name));
                }
            }
            AlterTableOperation::DropColumnCheck => {
                if let Some(ref name) = self.column_name {
                    result.push_str(&format!("ALTER COLUMN {} DROP CHECK", name));
                }
            }
            AlterTableOperation::RenameTable => {
                if let Some(ref name) = self.new_table_name {
                    result.push_str(&format!("RENAME TO {}", name));
                }
            }
            AlterTableOperation::ClusterBy => {
                let columns: Vec<String> = self.cluster_by.iter().map(|c| c.to_string()).collect();
                result.push_str(&format!("CLUSTER BY ({})", columns.join(", ")));
            }
            AlterTableOperation::DropClusterBy => result.push_str("DROP CLUSTER BY"),
            AlterTableOperation::AddSystemVersioning => result.push_str("ADD SYSTEM VERSIONING"),
            AlterTableOperation::DropSystemVersioning => result.push_str("DROP SYSTEM VERSIONING"),
            AlterTableOperation::AutoIncrement(next) => {
                result.push_str(&format!("AUTO_INCREMENT = {}", next))
            }
        }
        write!(f, "{}", result)
    }
}

/// Index type for USING clause
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IndexMethod {
    /// B-tree index (default for INTEGER, FLOAT, TIMESTAMP) - good for range queries
    BTree,
    /// Hash index (default for TEXT, JSON) - good for equality lookups
    Hash,
    /// Bitmap index (default for BOOLEAN) - good for low-cardinality columns
    Bitmap,
    /// HNSW index - approximate nearest neighbor search for vector columns
    Hnsw,
}

impl fmt::Display for IndexMethod {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IndexMethod::BTree => write!(f, "BTREE"),
            IndexMethod::Hash => write!(f, "HASH"),
            IndexMethod::Bitmap => write!(f, "BITMAP"),
            IndexMethod::Hnsw => write!(f, "HNSW"),
        }
    }
}

/// CREATE INDEX statement
#[derive(Debug, Clone, PartialEq)]
pub struct CreateIndexStatement {
    pub token: Token,
    pub index_name: Identifier,
    pub table_name: Identifier,
    pub columns: Vec<Identifier>,
    pub is_unique: bool,
    pub if_not_exists: bool,
    /// Optional index type from USING clause (None = auto-select based on column type)
    pub index_method: Option<IndexMethod>,
    /// Optional WITH clause for index parameters (e.g., HNSW m, ef_construction, ef_search, metric)
    pub options: Vec<(String, String)>,
}

impl fmt::Display for CreateIndexStatement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut result = String::from("CREATE ");
        if self.is_unique {
            result.push_str("UNIQUE ");
        }
        result.push_str("INDEX ");
        if self.if_not_exists {
            result.push_str("IF NOT EXISTS ");
        }
        result.push_str(&format!("{} ON {} (", self.index_name, self.table_name));
        let cols: Vec<String> = self.columns.iter().map(|c| c.to_string()).collect();
        result.push_str(&cols.join(", "));
        result.push(')');
        if let Some(method) = &self.index_method {
            result.push_str(&format!(" USING {}", method));
        }
        if !self.options.is_empty() {
            result.push_str(" WITH (");
            for (i, (key, val)) in self.options.iter().enumerate() {
                if i > 0 {
                    result.push_str(", ");
                }
                result.push_str(&format!("{} = {}", key, val));
            }
            result.push(')');
        }
        write!(f, "{}", result)
    }
}

/// DROP INDEX statement
#[derive(Debug, Clone, PartialEq)]
pub struct DropIndexStatement {
    pub token: Token,
    pub index_name: Identifier,
    pub table_name: Option<Identifier>,
    pub if_exists: bool,
}

impl fmt::Display for DropIndexStatement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut result = String::from("DROP INDEX ");
        if self.if_exists {
            result.push_str("IF EXISTS ");
        }
        result.push_str(&self.index_name.to_string());
        if let Some(ref table) = self.table_name {
            result.push_str(&format!(" ON {}", table));
        }
        write!(f, "{}", result)
    }
}

/// CREATE VIEW statement
#[derive(Debug, Clone, PartialEq)]
pub struct CreateViewStatement {
    pub token: Token,
    pub view_name: Identifier,
    pub query: Box<SelectStatement>,
    pub if_not_exists: bool,
}

impl fmt::Display for CreateViewStatement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut result = String::from("CREATE VIEW ");
        if self.if_not_exists {
            result.push_str("IF NOT EXISTS ");
        }
        result.push_str(&format!("{} AS {}", self.view_name, self.query));
        write!(f, "{}", result)
    }
}

/// DROP VIEW statement
#[derive(Debug, Clone, PartialEq)]
pub struct DropViewStatement {
    pub token: Token,
    pub view_name: Identifier,
    pub if_exists: bool,
}

impl fmt::Display for DropViewStatement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut result = String::from("DROP VIEW ");
        if self.if_exists {
            result.push_str("IF EXISTS ");
        }
        result.push_str(&self.view_name.to_string());
        write!(f, "{}", result)
    }
}
