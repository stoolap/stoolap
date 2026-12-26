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

//! Statement parsing methods for the SQL Parser

mod copy;
mod ddl;
mod dml;
mod select;
mod session;
mod tables;
mod with;

use super::ast::*;
use super::parser::Parser;
use super::token::{Keyword, TokenType};
use super::{cte_reads, order_keys, parser, scope};

impl Parser<'_> {
    /// Parse a whole statement, with the parameter slot count it takes
    /// written on it; None when parsing it raised an error, as the statement
    /// may lack what the error skipped
    pub fn parse_statement(&mut self) -> Option<Statement> {
        let errors = self.error_count();
        let (stmt, _) = self.parse_statement_with_slots()?;
        (self.error_count() == errors).then_some(stmt)
    }

    /// [`Self::parse_statement`] and the slots the statement takes
    pub(crate) fn parse_statement_with_slots(&mut self) -> Option<(Statement, ParamSlots)> {
        let mut stmt = self.parse_statement_body()?;
        self.check_scopes(&stmt);
        let slots = self.take_param_slots(&stmt);
        stmt.set_param_count(slots.count);
        Some((stmt, slots))
    }

    /// Parse a statement, whole or inside another
    fn parse_statement_body(&mut self) -> Option<Statement> {
        if self.cur_token_is(TokenType::Eof) {
            return None;
        }

        if self.cur_token_is(TokenType::Keyword) {
            match self.cur_token.keyword {
                Some(Keyword::Select) => self.parse_select_statement().map(Statement::Select),
                Some(Keyword::With) => self.parse_with_statement(),
                Some(Keyword::Insert) => self.parse_insert_statement().map(Statement::Insert),
                Some(Keyword::Update) => self.parse_update_statement().map(Statement::Update),
                Some(Keyword::Delete) => self.parse_delete_statement().map(Statement::Delete),
                Some(Keyword::Truncate) => self.parse_truncate_statement().map(Statement::Truncate),
                Some(Keyword::Create) => self.parse_create_statement(),
                Some(Keyword::Drop) => self.parse_drop_statement(),
                Some(Keyword::Alter) => self
                    .parse_alter_statement()
                    .map(|s| Statement::AlterTable(Box::new(s))),
                Some(Keyword::Begin) => self.parse_begin_statement().map(Statement::Begin),
                Some(Keyword::Commit) => self.parse_commit_statement().map(Statement::Commit),
                Some(Keyword::Rollback) => self.parse_rollback_statement().map(Statement::Rollback),
                Some(Keyword::Savepoint) => {
                    self.parse_savepoint_statement().map(Statement::Savepoint)
                }
                Some(Keyword::Set) => self
                    .parse_set_statement()
                    .map(|s| Statement::Set(Box::new(s))),
                Some(Keyword::Pragma) => self.parse_pragma_statement().map(Statement::Pragma),
                Some(Keyword::Vacuum) => self.parse_vacuum_statement().map(Statement::Vacuum),
                Some(Keyword::Show) => self.parse_show_statement(),
                Some(Keyword::Describe | Keyword::Desc) => {
                    self.parse_describe_statement().map(Statement::Describe)
                }
                Some(Keyword::Explain) => self.parse_explain_statement().map(Statement::Explain),
                Some(Keyword::Analyze) => self.parse_analyze_statement().map(Statement::Analyze),
                Some(Keyword::Copy) => self.parse_copy_statement().map(Statement::Copy),
                _ => {
                    // Try to parse as expression statement
                    self.parse_expression_statement().map(Statement::Expression)
                }
            }
        } else if self.cur_token_is(TokenType::Identifier)
            && self.cur_token.literal.eq_ignore_ascii_case("RELEASE")
            && (self.peek_token_is_keyword(Keyword::Savepoint)
                || self.peek_token_is_identifier_like())
        {
            // RELEASE stays a plain identifier elsewhere, so `release` remains a column name
            self.parse_release_savepoint_statement()
                .map(Statement::ReleaseSavepoint)
        } else {
            // Try to parse as expression statement
            self.parse_expression_statement().map(Statement::Expression)
        }
    }

    /// Adds an error, and returns true, when `names`, the columns a statement
    /// writes, name one column more than once
    fn written_twice<'a>(&mut self, mut names: impl Iterator<Item = &'a str> + Clone) -> bool {
        while let Some(name) = names.next() {
            if self.written_again(names.clone(), name) {
                return true;
            }
        }
        false
    }

    /// Adds an error, and returns true, when `name` is among `written`, as
    /// column names resolve, without regard to case
    fn written_again<'a>(
        &mut self,
        mut written: impl Iterator<Item = &'a str>,
        name: &str,
    ) -> bool {
        if !written.any(|other| crate::common::names::eq_names(name, other)) {
            return false;
        }
        let name = name.to_lowercase();
        self.add_error(format!("column {name} is written more than once"));
        true
    }

    /// Parse value lists for INSERT
    fn parse_value_lists(&mut self) -> Option<Vec<Vec<Expression>>> {
        // Pre-allocate for common case (single row INSERT)
        let mut value_lists = Vec::with_capacity(1);

        // Expect (
        if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != "(" {
            self.add_error(format!("expected '(' at {}", self.cur_token.position));
            return None;
        }

        // Parse first value list
        let values = self.parse_expression_list();
        value_lists.push(values);

        // Expect )
        if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != ")" {
            self.add_error(format!("expected ')' at {}", self.cur_token.position));
            return None;
        }

        // Parse additional value lists
        while self.peek_token_is_punctuator(",") {
            self.next_token(); // consume comma

            if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != "(" {
                self.add_error(format!("expected '(' at {}", self.cur_token.position));
                return None;
            }

            let values = self.parse_expression_list();
            value_lists.push(values);

            if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != ")" {
                self.add_error(format!("expected ')' at {}", self.cur_token.position));
                return None;
            }
        }

        Some(value_lists)
    }

    /// Parse an identifier list (allows keywords as identifiers for CTE column aliases)
    pub fn parse_identifier_list(&mut self) -> Vec<Identifier> {
        let mut list = Vec::new();

        self.next_token();
        // Accept both identifiers and keywords as column names
        if self.cur_token_is(TokenType::Identifier) || self.cur_token_is(TokenType::Keyword) {
            list.push(self.cur_token_as_column_identifier());
        }

        while self.peek_token_is_punctuator(",") {
            self.next_token(); // consume comma
            self.next_token(); // move to identifier/keyword
                               // Accept both identifiers and keywords as column names
            if self.cur_token_is(TokenType::Identifier) || self.cur_token_is(TokenType::Keyword) {
                list.push(self.cur_token_as_column_identifier());
            } else {
                self.add_error(format!(
                    "expected Identifier, got {:?} at {}",
                    self.cur_token.token_type, self.cur_token.position
                ));
                return list;
            }
        }

        list
    }
}

#[cfg(test)]
mod tests;
