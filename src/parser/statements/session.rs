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

//! Transactions, SET, PRAGMA, VACUUM, ANALYZE, SHOW, DESCRIBE, EXPLAIN and
//! bare expressions

use crate::common::SmartString;
use crate::parser::ast::*;
use crate::parser::parser::Parser;
use crate::parser::precedence::Precedence;
use crate::parser::token::{Keyword, TokenType};

impl Parser<'_> {
    /// Parse a VACUUM statement
    /// VACUUM [table_name]
    pub(super) fn parse_vacuum_statement(&mut self) -> Option<VacuumStatement> {
        let token = self.cur_token.clone();

        // Optional table name
        let table_name = if self.peek_token_is_identifier_like() {
            self.next_token();
            Some(Identifier::new(
                self.cur_token.clone(),
                self.cur_token.literal.clone(),
            ))
        } else {
            None
        };

        Some(VacuumStatement { token, table_name })
    }

    /// Parse a BEGIN statement
    pub(super) fn parse_begin_statement(&mut self) -> Option<BeginStatement> {
        let token = self.cur_token.clone();

        // Check for optional TRANSACTION keyword
        if self.peek_token_is_keyword(Keyword::Transaction) {
            self.next_token();
        }

        // Check for ISOLATION LEVEL
        let isolation_level = if self.peek_token_is_keyword(Keyword::Isolation) {
            self.next_token();
            if !self.expect_keyword(Keyword::Level) {
                return None;
            }
            self.next_token();

            let level = self.cur_token.literal.to_uppercase();
            let isolation = match level.as_str() {
                "SNAPSHOT" | "SERIALIZABLE" => level,
                "REPEATABLE" => {
                    if self.peek_token_is_keyword(Keyword::Read) {
                        self.next_token();
                    }
                    SmartString::const_new("REPEATABLE READ")
                }
                "READ" => {
                    if self.peek_token_is_keyword(Keyword::Uncommitted) {
                        self.next_token();
                        SmartString::const_new("READ UNCOMMITTED")
                    } else if self.peek_token_is_keyword(Keyword::Committed) {
                        self.next_token();
                        SmartString::const_new("READ COMMITTED")
                    } else {
                        self.add_error(format!(
                            "expected UNCOMMITTED or COMMITTED after READ at {}",
                            self.cur_token.position
                        ));
                        return None;
                    }
                }
                _ => {
                    self.add_error(format!(
                        "invalid isolation level: {} at {}",
                        level, self.cur_token.position
                    ));
                    return None;
                }
            };
            Some(isolation)
        } else {
            None
        };

        Some(BeginStatement {
            token,
            isolation_level,
        })
    }

    /// Parse a COMMIT statement
    pub(super) fn parse_commit_statement(&mut self) -> Option<CommitStatement> {
        let token = self.cur_token.clone();

        // Check for optional TRANSACTION keyword
        if self.peek_token_is_keyword(Keyword::Transaction) {
            self.next_token();
        }

        Some(CommitStatement { token })
    }

    /// Parse a ROLLBACK statement
    pub(super) fn parse_rollback_statement(&mut self) -> Option<RollbackStatement> {
        let token = self.cur_token.clone();

        // Check for optional TRANSACTION keyword
        if self.peek_token_is_keyword(Keyword::Transaction) {
            self.next_token();
        }

        // Check for TO SAVEPOINT clause
        let savepoint_name = if self.peek_token_is_keyword(Keyword::To) {
            self.next_token();
            if self.peek_token_is_keyword(Keyword::Savepoint) {
                self.next_token();
            }
            if !self.expect_peek_identifier_like() {
                return None;
            }
            Some(Identifier::new(
                self.cur_token.clone(),
                self.cur_token.literal.clone(),
            ))
        } else {
            None
        };

        Some(RollbackStatement {
            token,
            savepoint_name,
        })
    }

    /// Parse a SAVEPOINT statement
    pub(super) fn parse_savepoint_statement(&mut self) -> Option<SavepointStatement> {
        let token = self.cur_token.clone();

        if !self.expect_peek_identifier_like() {
            return None;
        }

        let savepoint_name =
            Identifier::new(self.cur_token.clone(), self.cur_token.literal.clone());

        Some(SavepointStatement {
            token,
            savepoint_name,
        })
    }

    /// Parse a RELEASE SAVEPOINT statement
    pub(super) fn parse_release_savepoint_statement(
        &mut self,
    ) -> Option<ReleaseSavepointStatement> {
        let token = self.cur_token.clone();

        // Optional SAVEPOINT keyword
        if self.peek_token_is_keyword(Keyword::Savepoint) {
            self.next_token();
        }

        if !self.expect_peek_identifier_like() {
            return None;
        }

        let savepoint_name =
            Identifier::new(self.cur_token.clone(), self.cur_token.literal.clone());

        Some(ReleaseSavepointStatement {
            token,
            savepoint_name,
        })
    }

    /// Parse a SET statement
    pub(super) fn parse_set_statement(&mut self) -> Option<SetStatement> {
        let token = self.cur_token.clone();

        self.next_token();
        if !self.cur_token_is(TokenType::Identifier) {
            self.add_error(format!(
                "expected variable name at {}",
                self.cur_token.position
            ));
            return None;
        }

        let name = Identifier::new(self.cur_token.clone(), self.cur_token.literal.clone());

        self.next_token();
        // Expect '=' or 'TO'
        let is_equals = self.cur_token_is(TokenType::Operator) && self.cur_token.literal == "=";
        if !is_equals && !self.cur_token_is_keyword(Keyword::To) {
            self.add_error(format!(
                "expected '=' or 'TO' after variable name at {}",
                self.cur_token.position
            ));
            return None;
        }

        self.next_token();
        let value = self.parse_expression(Precedence::Lowest)?;

        Some(SetStatement { token, name, value })
    }

    /// Parse a PRAGMA statement
    pub(super) fn parse_pragma_statement(&mut self) -> Option<PragmaStatement> {
        let token = self.cur_token.clone();

        self.next_token();
        // Accept both identifiers and keywords as pragma names (e.g., PRAGMA vacuum)
        if !self.cur_token_is(TokenType::Identifier) && !self.cur_token_is(TokenType::Keyword) {
            self.add_error(format!(
                "expected pragma name at {}",
                self.cur_token.position
            ));
            return None;
        }

        let name = Identifier::new(self.cur_token.clone(), self.cur_token.literal.clone());

        // Check for optional value
        let value = if self.peek_token_is_operator("=") {
            self.next_token();
            self.next_token();
            Some(self.parse_expression(Precedence::Lowest)?)
        } else {
            None
        };

        Some(PragmaStatement { token, name, value })
    }

    /// Parse a SHOW statement
    pub(super) fn parse_show_statement(&mut self) -> Option<Statement> {
        let token = self.cur_token.clone();

        if self.peek_token_is_keyword(Keyword::Tables) {
            self.next_token();
            Some(Statement::ShowTables(ShowTablesStatement { token }))
        } else if self.peek_token_is_keyword(Keyword::Views) {
            self.next_token();
            Some(Statement::ShowViews(ShowViewsStatement { token }))
        } else if self.peek_token_is_keyword(Keyword::Create) {
            self.next_token();
            // Check for TABLE or VIEW
            if self.peek_token_is_keyword(Keyword::Table) {
                self.next_token();
                if !self.expect_peek_identifier_like() {
                    return None;
                }
                let table_name =
                    Identifier::new(self.cur_token.clone(), self.cur_token.literal.clone());
                Some(Statement::ShowCreateTable(ShowCreateTableStatement {
                    token,
                    table_name,
                }))
            } else if self.peek_token_is_keyword(Keyword::View) {
                self.next_token();
                if !self.expect_peek_identifier_like() {
                    return None;
                }
                let view_name =
                    Identifier::new(self.cur_token.clone(), self.cur_token.literal.clone());
                Some(Statement::ShowCreateView(ShowCreateViewStatement {
                    token,
                    view_name,
                }))
            } else {
                self.add_error(format!(
                    "expected TABLE or VIEW after SHOW CREATE at {}",
                    self.cur_token.position
                ));
                None
            }
        } else if self.peek_token_is_keyword(Keyword::Indexes)
            || self.peek_token_is_keyword(Keyword::Index)
        {
            self.next_token();
            if !self.expect_keyword(Keyword::From) {
                return None;
            }
            if !self.expect_peek_identifier_like() {
                return None;
            }
            let table_name =
                Identifier::new(self.cur_token.clone(), self.cur_token.literal.clone());
            Some(Statement::ShowIndexes(ShowIndexesStatement {
                token,
                table_name,
            }))
        } else {
            self.add_error(format!(
                "unsupported SHOW statement at {}",
                self.cur_token.position
            ));
            None
        }
    }

    /// Parse a DESCRIBE statement
    pub(super) fn parse_describe_statement(&mut self) -> Option<DescribeStatement> {
        let token = self.cur_token.clone();

        // Move past DESCRIBE/DESC keyword
        self.next_token();

        // Optional TABLE keyword (DESCRIBE TABLE t or just DESCRIBE t)
        if self.cur_token_is(TokenType::Keyword) && self.cur_token.literal.to_uppercase() == "TABLE"
        {
            self.next_token();
        }

        // Expect table name
        if !self.cur_token_is(TokenType::Identifier) && !self.cur_token_is(TokenType::Keyword) {
            self.add_error(format!(
                "expected table name after DESCRIBE at {}",
                self.cur_token.position
            ));
            return None;
        }

        let table_name = Identifier::new(self.cur_token.clone(), self.cur_token.literal.clone());

        Some(DescribeStatement { token, table_name })
    }

    /// Parse an EXPLAIN statement
    pub(super) fn parse_explain_statement(&mut self) -> Option<ExplainStatement> {
        let token = self.cur_token.clone();

        // Check for ANALYZE option
        let analyze = if self.peek_token_is_keyword(Keyword::Analyze) {
            self.next_token();
            true
        } else {
            false
        };

        // Move to the statement to explain
        self.next_token();

        // Parse the inner statement (SELECT, INSERT, UPDATE, DELETE)
        let statement = self.parse_statement_body()?;

        Some(ExplainStatement {
            token,
            statement: Box::new(statement),
            analyze,
        })
    }

    /// Parse an ANALYZE statement
    /// Syntax: ANALYZE [table_name]
    pub(super) fn parse_analyze_statement(&mut self) -> Option<AnalyzeStatement> {
        let token = self.cur_token.clone();

        // ANALYZE TABLE table_name syntax
        if self.peek_token_is_keyword(Keyword::Table) {
            self.next_token();
        }

        // Optional table name
        let table_name = if self.peek_token_is(TokenType::Identifier)
            || self.peek_token_is(TokenType::Keyword)
        {
            self.next_token();
            Some(self.cur_token.literal.clone())
        } else {
            None
        };

        Some(AnalyzeStatement { token, table_name })
    }

    /// Parse an expression statement
    pub(super) fn parse_expression_statement(&mut self) -> Option<ExpressionStatement> {
        let token = self.cur_token.clone();
        let expression = self.parse_expression(Precedence::Lowest)?;

        Some(ExpressionStatement { token, expression })
    }
}
