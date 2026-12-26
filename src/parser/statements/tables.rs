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

//! The FROM clause: tables, joins, subqueries, VALUES and function sources

use crate::common::SmartString;
use crate::parser::ast::*;
use crate::parser::parser::Parser;
use crate::parser::precedence::Precedence;
use crate::parser::token::{Keyword, Token, TokenType};

/// Keywords that cannot be used as implicit table aliases in FROM clauses.
/// Shared by SimpleTableSource, FunctionTableSource, and ValuesTableSource parsing.
const RESERVED_ALIAS_KEYWORDS: &[&str] = &[
    "JOIN",
    "LEFT",
    "RIGHT",
    "INNER",
    "OUTER",
    "CROSS",
    "FULL",
    "NATURAL",
    "ON",
    "USING",
    "WHERE",
    "GROUP",
    "HAVING",
    "ORDER",
    "LIMIT",
    "OFFSET",
    "FETCH",
    "WINDOW",
    "FOR",
    "INTO",
    "UNION",
    "INTERSECT",
    "EXCEPT",
];

/// Check if a token's uppercase literal is a reserved alias keyword.
fn is_reserved_alias_keyword(upper: &str) -> bool {
    RESERVED_ALIAS_KEYWORDS
        .iter()
        .any(|&kw| kw.eq_ignore_ascii_case(upper))
}

impl Parser<'_> {
    /// Parse a table expression (for FROM clause)
    pub(super) fn parse_table_expression(&mut self) -> Option<Expression> {
        let left = self.parse_simple_table_expression()?;
        self.parse_join_table_expression(left)
    }

    /// Parse a simple table expression (table name, subquery, VALUES, or CTE reference)
    fn parse_simple_table_expression(&mut self) -> Option<Expression> {
        // Check for subquery or VALUES
        if self.cur_token_is_punctuator("(") {
            self.next_token();
            if self.cur_token_is_keyword(Keyword::Select)
                || self.cur_token_is_keyword(Keyword::With)
            {
                let subquery = self.parse_query()?;

                if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != ")" {
                    self.add_error(format!(
                        "expected ')' after subquery at {}",
                        self.cur_token.position
                    ));
                    return None;
                }

                let mut alias = None;
                if self.peek_token_is_keyword(Keyword::As) {
                    self.next_token();
                    self.next_token();
                    alias = Some(Identifier::new(
                        self.cur_token.clone(),
                        self.cur_token.literal.clone(),
                    ));
                } else if self.peek_token_is(TokenType::Identifier) {
                    self.next_token();
                    alias = Some(Identifier::new(
                        self.cur_token.clone(),
                        self.cur_token.literal.clone(),
                    ));
                }

                return Some(Expression::SubquerySource(Box::new(SubqueryTableSource {
                    token: self.cur_token.clone(),
                    subquery: Box::new(subquery),
                    alias,
                    keeps_names: false,
                })));
            } else if self.cur_token_is_keyword(Keyword::Values) {
                // Parse VALUES clause as table source
                return self.parse_values_table_source();
            }
        }

        // Parse table name - accept both identifiers and keywords (for CTE references like 'first')
        if !self.cur_token_is(TokenType::Identifier) && !self.cur_token_is(TokenType::Keyword) {
            self.add_error(format!(
                "expected table name at {}",
                self.cur_token.position
            ));
            return None;
        }

        let token = self.cur_token.clone();
        let name = Identifier::new(token.clone(), self.cur_token.literal.clone());

        // Check for table-valued function: identifier followed by '('
        if self.peek_token_is_punctuator("(") {
            return self.parse_function_table_source(token, name);
        }

        // Check for AS OF clause (temporal queries)
        let as_of = if self.peek_token_is_keyword(Keyword::As) {
            self.next_token(); // consume AS
            if self.peek_token_is_keyword(Keyword::Of) {
                self.next_token(); // consume OF
                self.next_token(); // move to TRANSACTION or TIMESTAMP

                let as_of_type = self.cur_token.literal.to_uppercase();
                if as_of_type != "TRANSACTION" && as_of_type != "TIMESTAMP" {
                    self.add_error(format!(
                        "expected TRANSACTION or TIMESTAMP after AS OF at {}",
                        self.cur_token.position
                    ));
                    return None;
                }

                self.next_token();
                let value = self.parse_expression(Precedence::Lowest)?;

                Some(AsOfClause {
                    token: self.cur_token.clone(),
                    as_of_type,
                    value: Box::new(value),
                })
            } else {
                // This is an alias starting with AS
                None
            }
        } else {
            None
        };

        // Check for alias (can occur after AS OF or after table name)
        let mut alias = None;
        if self.peek_token_is_keyword(Keyword::As) {
            self.next_token(); // consume AS
            if !self.expect_peek_identifier_like() {
                return None;
            }
            alias = Some(Identifier::new(
                self.cur_token.clone(),
                self.cur_token.literal.clone(),
            ));
        } else if self.cur_token_is_keyword(Keyword::As) && self.peek_token_is_identifier_like() {
            // The AS OF check above consumed a lone AS; after an explicit AS
            // any non-reserved keyword is the alias
            self.next_token();
            alias = Some(Identifier::new(
                self.cur_token.clone(),
                self.cur_token.literal.clone(),
            ));
        } else if self.peek_token_is(TokenType::Identifier) {
            // Check if this might be a join keyword or clause keyword
            let peek_upper = self.peek_token.literal.to_uppercase();
            if !is_reserved_alias_keyword(&peek_upper) {
                self.next_token();
                alias = Some(Identifier::new(
                    self.cur_token.clone(),
                    self.cur_token.literal.clone(),
                ));
            }
        }

        Some(Expression::TableSource(Box::new(SimpleTableSource {
            token,
            name,
            alias,
            as_of,
        })))
    }

    /// Parse a JOIN table expression
    fn parse_join_table_expression(&mut self, mut left: Expression) -> Option<Expression> {
        loop {
            // Check for JOIN keywords
            let join_type = if self.peek_token_is_keyword(Keyword::Join) {
                self.next_token();
                SmartString::const_new("INNER")
            } else if self.peek_token_is_keyword(Keyword::Inner) {
                self.next_token();
                if !self.expect_keyword(Keyword::Join) {
                    return None;
                }
                SmartString::const_new("INNER")
            } else if self.peek_token_is_keyword(Keyword::Left) {
                self.next_token();
                if self.peek_token_is_keyword(Keyword::Outer) {
                    self.next_token();
                }
                if !self.expect_keyword(Keyword::Join) {
                    return None;
                }
                SmartString::const_new("LEFT")
            } else if self.peek_token_is_keyword(Keyword::Right) {
                self.next_token();
                if self.peek_token_is_keyword(Keyword::Outer) {
                    self.next_token();
                }
                if !self.expect_keyword(Keyword::Join) {
                    return None;
                }
                SmartString::const_new("RIGHT")
            } else if self.peek_token_is_keyword(Keyword::Full) {
                self.next_token();
                if self.peek_token_is_keyword(Keyword::Outer) {
                    self.next_token();
                }
                if !self.expect_keyword(Keyword::Join) {
                    return None;
                }
                SmartString::const_new("FULL")
            } else if self.peek_token_is_keyword(Keyword::Cross) {
                self.next_token();
                if !self.expect_keyword(Keyword::Join) {
                    return None;
                }
                SmartString::const_new("CROSS")
            } else if self.peek_token_is_keyword(Keyword::Natural) {
                self.next_token();
                let natural_type = if self.peek_token_is_keyword(Keyword::Left) {
                    self.next_token();
                    if self.peek_token_is_keyword(Keyword::Outer) {
                        self.next_token();
                    }
                    "NATURAL LEFT"
                } else if self.peek_token_is_keyword(Keyword::Right) {
                    self.next_token();
                    if self.peek_token_is_keyword(Keyword::Outer) {
                        self.next_token();
                    }
                    "NATURAL RIGHT"
                } else if self.peek_token_is_keyword(Keyword::Full) {
                    self.next_token();
                    if self.peek_token_is_keyword(Keyword::Outer) {
                        self.next_token();
                    }
                    "NATURAL FULL"
                } else {
                    if self.peek_token_is_keyword(Keyword::Inner) {
                        self.next_token();
                    }
                    "NATURAL"
                };
                if !self.expect_keyword(Keyword::Join) {
                    return None;
                }
                SmartString::const_new(natural_type)
            } else if self.peek_token_is_punctuator(",") {
                // Implicit CROSS JOIN with comma syntax: FROM t1, t2
                self.next_token(); // consume comma
                SmartString::const_new("CROSS")
            } else {
                // No more joins
                break;
            };

            let token = self.cur_token.clone();
            self.next_token();
            let right = self.parse_simple_table_expression()?;

            // Parse ON or USING clause (not for CROSS JOIN or NATURAL JOIN)
            let mut condition = None;
            let mut using_columns = Vec::new();

            if !join_type.starts_with("CROSS") && !join_type.starts_with("NATURAL") {
                if self.peek_token_is_keyword(Keyword::On) {
                    self.next_token(); // consume ON
                    self.next_token();
                    condition = Some(Box::new(self.parse_condition()?));
                } else if self.peek_token_is_keyword(Keyword::Using) {
                    self.next_token(); // consume USING
                    if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != "(" {
                        self.add_error(format!(
                            "expected '(' after USING at {}",
                            self.cur_token.position
                        ));
                        return None;
                    }
                    using_columns = self.parse_identifier_list();
                    if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != ")" {
                        self.add_error(format!(
                            "expected ')' after USING columns at {}",
                            self.cur_token.position
                        ));
                        return None;
                    }
                }
            }

            if let Some(repeated) = super::scope::repeated_from_name(&left, &right) {
                self.add_error(format!(
                    "table or alias '{}' is named more than once in FROM",
                    repeated.value
                ));
                return None;
            }

            left = Expression::JoinSource(Box::new(JoinTableSource {
                token,
                left: Box::new(left),
                join_type,
                right: Box::new(right),
                condition,
                using_columns,
            }));
        }

        Some(left)
    }

    /// Parse VALUES clause as a table source (e.g., (VALUES (1, 'a'), (2, 'b')) AS t(col1, col2))
    fn parse_values_table_source(&mut self) -> Option<Expression> {
        let token = self.cur_token.clone(); // VALUES token

        // Parse value lists - we're already on VALUES, call parse_value_lists which expects (
        let rows = self.parse_value_lists()?;

        // Expect ) to close the outer parenthesis
        if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != ")" {
            self.add_error(format!(
                "expected ')' after VALUES at {}",
                self.cur_token.position
            ));
            return None;
        }

        // Parse optional alias
        let mut alias = None;
        let mut column_aliases = Vec::new();

        if self.peek_token_is_keyword(Keyword::As) {
            self.next_token(); // consume AS
            if !self.expect_peek_identifier_like() {
                self.add_error(format!(
                    "expected alias after AS at {}",
                    self.cur_token.position
                ));
                return None;
            }
            alias = Some(Identifier::new(
                self.cur_token.clone(),
                self.cur_token.literal.clone(),
            ));

            // Parse optional column aliases: AS t(col1, col2)
            if self.peek_token_is_punctuator("(") {
                self.next_token(); // consume (
                column_aliases = self.parse_identifier_list();
                if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != ")" {
                    self.add_error(format!(
                        "expected ')' after column aliases at {}",
                        self.cur_token.position
                    ));
                    return None;
                }
            }
        } else if self.peek_token_is(TokenType::Identifier) {
            // Implicit alias without AS
            self.next_token();
            alias = Some(Identifier::new(
                self.cur_token.clone(),
                self.cur_token.literal.clone(),
            ));

            // Parse optional column aliases
            if self.peek_token_is_punctuator("(") {
                self.next_token(); // consume (
                column_aliases = self.parse_identifier_list();
                if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != ")" {
                    self.add_error(format!(
                        "expected ')' after column aliases at {}",
                        self.cur_token.position
                    ));
                    return None;
                }
            }
        }

        Some(Expression::ValuesSource(Box::new(ValuesTableSource {
            token,
            rows,
            alias,
            column_aliases,
        })))
    }

    /// Parse a function table source (table-valued function in FROM clause)
    /// e.g., generate_series(1, 10) AS gs(value)
    fn parse_function_table_source(
        &mut self,
        token: Token,
        name: Identifier,
    ) -> Option<Expression> {
        self.next_token(); // consume '('
        self.next_token(); // advance to first arg or ')'

        let mut arguments = Vec::new();
        let no_arguments = self.cur_token_is_punctuator(")");

        // Parse arguments (comma-separated expressions)
        if !no_arguments {
            if let Some(arg) = self.parse_expression(Precedence::Lowest) {
                arguments.push(arg);
            }
            while self.peek_token_is_punctuator(",") {
                self.next_token(); // consume ','
                self.next_token(); // move to next arg
                match self.parse_expression(Precedence::Lowest) {
                    Some(arg) => {
                        arguments.push(arg);
                    }
                    _ => {
                        self.add_error(format!(
                            "expected expression after ',' at {}",
                            self.cur_token.position
                        ));
                        return None;
                    }
                }
            }
        }

        // Expect closing ')' - with no arguments cur_token is already it; otherwise
        // it is the peek token, as the last argument may itself end in ')'
        if !no_arguments
            && (!self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != ")")
        {
            self.add_error(format!(
                "expected ')' after function arguments at {}",
                self.cur_token.position
            ));
            return None;
        }

        // Parse optional alias and column aliases (same pattern as VALUES table source)
        let mut alias = None;
        let mut column_aliases = Vec::new();

        if self.peek_token_is_keyword(Keyword::As) {
            self.next_token(); // consume AS
            if !self.expect_peek_identifier_like() {
                self.add_error(format!(
                    "expected alias after AS at {}",
                    self.cur_token.position
                ));
                return None;
            }
            alias = Some(Identifier::new(
                self.cur_token.clone(),
                self.cur_token.literal.clone(),
            ));

            // Parse optional column aliases: AS gs(value)
            if self.peek_token_is_punctuator("(") {
                self.next_token(); // consume (
                column_aliases = self.parse_identifier_list();
                if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != ")" {
                    self.add_error(format!(
                        "expected ')' after column aliases at {}",
                        self.cur_token.position
                    ));
                    return None;
                }
            }
        } else if self.peek_token_is(TokenType::Identifier) {
            // Implicit alias without AS keyword
            let peek_upper = self.peek_token.literal.to_uppercase();
            if !is_reserved_alias_keyword(&peek_upper) {
                self.next_token();
                alias = Some(Identifier::new(
                    self.cur_token.clone(),
                    self.cur_token.literal.clone(),
                ));

                // Parse optional column aliases
                if self.peek_token_is_punctuator("(") {
                    self.next_token(); // consume (
                    column_aliases = self.parse_identifier_list();
                    if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != ")" {
                        self.add_error(format!(
                            "expected ')' after column aliases at {}",
                            self.cur_token.position
                        ));
                        return None;
                    }
                }
            }
        }

        Some(Expression::FunctionTableSource(Box::new(
            FunctionTableSource {
                token,
                function: name,
                arguments,
                alias,
                column_aliases,
            },
        )))
    }
}
