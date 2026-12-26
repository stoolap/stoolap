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

//! Abstract Syntax Tree (AST) types for SQL parser
//!
//! This module defines the AST node types that represent parsed SQL statements
//! and expressions.

mod ddl;
mod dml;
mod expression;
mod functions;
mod literals;
mod operations;
mod select;
mod session;
mod tables;

pub use ddl::*;
pub use dml::*;
pub use expression::*;
pub use functions::*;
pub use literals::*;
pub use operations::*;
pub use select::*;
pub use session::*;
pub use tables::*;

use super::{expr_key, parser, token};
use crate::common::SmartString;
use std::fmt;

// ============================================================================
// Statements
// ============================================================================

/// Statement enum representing all statement types
#[derive(Debug, Clone, PartialEq)]
pub enum Statement {
    Select(SelectStatement),
    Insert(InsertStatement),
    Update(UpdateStatement),
    Delete(DeleteStatement),
    Truncate(TruncateStatement),
    CreateTable(CreateTableStatement),
    DropTable(DropTableStatement),
    /// Boxed to reduce enum size (776 bytes unboxed)
    AlterTable(Box<AlterTableStatement>),
    CreateIndex(CreateIndexStatement),
    DropIndex(DropIndexStatement),
    CreateView(CreateViewStatement),
    DropView(DropViewStatement),
    Begin(BeginStatement),
    Commit(CommitStatement),
    Rollback(RollbackStatement),
    Savepoint(SavepointStatement),
    ReleaseSavepoint(ReleaseSavepointStatement),
    /// Boxed to reduce enum size (424 bytes unboxed)
    Set(Box<SetStatement>),
    Pragma(PragmaStatement),
    ShowTables(ShowTablesStatement),
    ShowViews(ShowViewsStatement),
    ShowCreateTable(ShowCreateTableStatement),
    ShowCreateView(ShowCreateViewStatement),
    ShowIndexes(ShowIndexesStatement),
    Describe(DescribeStatement),
    Expression(ExpressionStatement),
    Explain(ExplainStatement),
    Analyze(AnalyzeStatement),
    Vacuum(VacuumStatement),
    Copy(CopyStatement),
}

impl Statement {
    /// The parameter slots the statement takes, as the parser counted them
    pub fn param_count(&self) -> usize {
        self.carried_param_count().unwrap_or(0)
    }

    /// [`Self::param_count`] for a statement that keeps its count, None for
    /// one that does not, such as a bare expression, SET or a column DEFAULT
    pub(crate) fn carried_param_count(&self) -> Option<usize> {
        match self {
            Statement::Select(s) => Some(s.param_count),
            Statement::Insert(s) => Some(s.param_count),
            Statement::Update(s) => Some(s.param_count),
            Statement::Delete(s) => Some(s.param_count),
            Statement::Explain(s) if s.analyze => s.statement.carried_param_count(),
            Statement::Explain(_) => Some(0),
            Statement::CreateTable(s) => s.as_select.as_ref().map(|s| s.param_count),
            _ => None,
        }
    }

    pub(crate) fn set_param_count(&mut self, count: usize) {
        match self {
            Statement::Select(s) => s.param_count = count,
            Statement::Insert(s) => s.param_count = count,
            Statement::Update(s) => s.param_count = count,
            Statement::Delete(s) => s.param_count = count,
            Statement::Explain(s) => s.statement.set_param_count(count),
            Statement::CreateTable(s) => {
                if let Some(select) = s.as_select.as_mut() {
                    select.param_count = count;
                }
            }
            _ => {}
        }
    }
}

impl fmt::Display for Statement {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Statement::Select(s) => write!(f, "{}", s),
            Statement::Insert(s) => write!(f, "{}", s),
            Statement::Update(s) => write!(f, "{}", s),
            Statement::Delete(s) => write!(f, "{}", s),
            Statement::Truncate(s) => write!(f, "{}", s),
            Statement::CreateTable(s) => write!(f, "{}", s),
            Statement::DropTable(s) => write!(f, "{}", s),
            Statement::AlterTable(s) => write!(f, "{}", s),
            Statement::CreateIndex(s) => write!(f, "{}", s),
            Statement::DropIndex(s) => write!(f, "{}", s),
            Statement::CreateView(s) => write!(f, "{}", s),
            Statement::DropView(s) => write!(f, "{}", s),
            Statement::Begin(s) => write!(f, "{}", s),
            Statement::Commit(s) => write!(f, "{}", s),
            Statement::Rollback(s) => write!(f, "{}", s),
            Statement::Savepoint(s) => write!(f, "{}", s),
            Statement::ReleaseSavepoint(s) => write!(f, "{}", s),
            Statement::Set(s) => write!(f, "{}", s),
            Statement::Pragma(s) => write!(f, "{}", s),
            Statement::ShowTables(s) => write!(f, "{}", s),
            Statement::ShowViews(s) => write!(f, "{}", s),
            Statement::ShowCreateTable(s) => write!(f, "{}", s),
            Statement::ShowCreateView(s) => write!(f, "{}", s),
            Statement::ShowIndexes(s) => write!(f, "{}", s),
            Statement::Describe(s) => write!(f, "{}", s),
            Statement::Expression(s) => write!(f, "{}", s),
            Statement::Explain(s) => write!(f, "{}", s),
            Statement::Analyze(s) => write!(f, "{}", s),
            Statement::Vacuum(s) => write!(f, "{}", s),
            Statement::Copy(s) => write!(f, "{}", s),
        }
    }
}

/// A statement's parameter slots: how many values it takes and, when its
/// parameters are `:name`, the name each slot is bound by, in slot order
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ParamSlots {
    pub count: usize,
    pub names: Option<std::sync::Arc<[SmartString]>>,
}

/// Program (collection of statements)
#[derive(Debug, Clone, PartialEq)]
pub struct Program {
    pub statements: Vec<Statement>,
    /// The parameter slots of each statement, by position
    pub params: smallvec::SmallVec<[ParamSlots; 1]>,
}

impl fmt::Display for Program {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for stmt in &self.statements {
            write!(f, "{};", stmt)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
