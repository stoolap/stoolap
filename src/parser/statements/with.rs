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

//! WITH: common table expressions and the statement they lead

use crate::parser::ast::*;
use crate::parser::parser::Parser;
use crate::parser::token::{Keyword, TokenType};

impl Parser<'_> {
    /// Parse a WITH statement (CTE)
    pub(super) fn parse_with_statement(&mut self) -> Option<Statement> {
        let with_clause = self.parse_with_clause()?;

        // After WITH, expect SELECT or INSERT
        self.next_token();
        if self.cur_token_is_keyword(Keyword::Select) {
            let mut select = self.parse_select_statement()?;
            select.with = Some(with_clause);
            Some(Statement::Select(select))
        } else if self.cur_token_is_keyword(Keyword::Insert) {
            // WITH ... INSERT INTO ... SELECT
            let mut insert = self.parse_insert_statement()?;
            // The INSERT must use SELECT (not VALUES) for CTE to make sense
            if let Some(ref mut select) = insert.select {
                select.with = Some(with_clause);
            } else {
                self.add_error(
                    "WITH clause requires INSERT ... SELECT, not INSERT ... VALUES".to_string(),
                );
                return None;
            }
            Some(Statement::Insert(insert))
        } else if self.cur_token_is_keyword(Keyword::Update) {
            let mut update = self.parse_update_statement()?;
            update.with = Some(with_clause);
            Some(Statement::Update(update))
        } else if self.cur_token_is_keyword(Keyword::Delete) {
            let mut delete = self.parse_delete_statement()?;
            delete.with = Some(with_clause);
            Some(Statement::Delete(delete))
        } else {
            self.add_error(format!(
                "expected SELECT, INSERT, UPDATE or DELETE after WITH clause at {}",
                self.cur_token.position
            ));
            None
        }
    }

    /// A query where a subquery or a derived table stands: a SELECT, after
    /// an optional WITH whose CTEs it and the queries inside it read
    pub(crate) fn parse_query(&mut self) -> Option<SelectStatement> {
        if !self.cur_token_is_keyword(Keyword::With) {
            return self.parse_select_statement();
        }
        let with_clause = self.parse_with_clause()?;
        self.next_token();
        if !self.cur_token_is_keyword(Keyword::Select) {
            self.add_error(format!(
                "expected SELECT after WITH clause at {}",
                self.cur_token.position
            ));
            return None;
        }
        let mut select = self.parse_select_statement()?;
        select.with = Some(with_clause);
        Some(select)
    }

    /// Parse a WITH clause
    pub(super) fn parse_with_clause(&mut self) -> Option<WithClause> {
        let token = self.cur_token.clone();
        let mut is_recursive = false;

        // Check for RECURSIVE
        if self.peek_token_is_keyword(Keyword::Recursive) {
            self.next_token();
            is_recursive = true;
        }

        let mut ctes = Vec::new();

        // Parse first CTE
        self.next_token();
        if let Some(cte) = self.parse_common_table_expression(is_recursive) {
            ctes.push(cte);
        }

        // Parse additional CTEs
        while self.peek_token_is_punctuator(",") {
            self.next_token(); // consume comma
            self.next_token(); // move to CTE name
            if let Some(cte) = self.parse_common_table_expression(is_recursive) {
                ctes.push(cte);
            }
        }

        Some(WithClause {
            token,
            ctes,
            is_recursive,
        })
    }

    /// Parse a Common Table Expression
    fn parse_common_table_expression(
        &mut self,
        is_recursive: bool,
    ) -> Option<CommonTableExpression> {
        // Accept both identifiers and keywords as CTE names (context-dependent identifiers)
        // Keywords like FIRST, LAST, VALUE, etc. are valid CTE names in SQL
        if !self.cur_token_is(TokenType::Identifier) && !self.cur_token_is(TokenType::Keyword) {
            self.add_error(format!("expected CTE name at {}", self.cur_token.position));
            return None;
        }

        let token = self.cur_token.clone();
        let name = Identifier::new(token.clone(), self.cur_token.literal.clone());

        // Optional column list
        let mut column_names = Vec::new();
        if self.peek_token_is_punctuator("(") {
            self.next_token(); // consume (
            column_names = self.parse_identifier_list();
            if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != ")" {
                self.add_error(format!(
                    "expected ')' after column list at {}",
                    self.cur_token.position
                ));
                return None;
            }
        }

        // Expect AS
        if !self.expect_keyword(Keyword::As) {
            return None;
        }

        // Expect (
        if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != "(" {
            self.add_error(format!(
                "expected '(' after AS at {}",
                self.cur_token.position
            ));
            return None;
        }

        // Parse the CTE query
        self.next_token();
        if !self.cur_token_is_keyword(Keyword::Select) {
            self.add_error(format!(
                "expected SELECT in CTE at {}",
                self.cur_token.position
            ));
            return None;
        }

        // A CTE body sits inside the statement that carries the WITH
        self.statement_depth += 1;
        let query = self.parse_select_parts();
        self.statement_depth -= 1;
        let query = query?;
        // Under WITH RECURSIVE, a body that does not read its own name is an ordinary CTE
        let is_recursive =
            is_recursive && super::cte_reads::statement_reads_cte(&query, &name.value);
        let query = match is_recursive {
            true => query,
            false => super::order_keys::set_operation_ordered(query),
        };

        // Expect )
        if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != ")" {
            self.add_error(format!(
                "expected ')' after CTE query at {}",
                self.cur_token.position
            ));
            return None;
        }

        Some(CommonTableExpression {
            token,
            name,
            column_names,
            query: Box::new(query),
            is_recursive,
        })
    }
}
