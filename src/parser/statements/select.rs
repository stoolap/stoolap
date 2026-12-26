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

//! SELECT: its clauses, set operations and select list

use crate::parser::ast::*;
use crate::parser::parser::{Parser, MAX_STATEMENT_DEPTH};
use crate::parser::precedence::Precedence;
use crate::parser::token::{Keyword, TokenType};

impl Parser<'_> {
    /// Parse a SELECT statement
    pub fn parse_select_statement(&mut self) -> Option<SelectStatement> {
        let stmt = self.parse_select_parts()?;
        Some(super::order_keys::set_operation_ordered(stmt))
    }

    /// A SELECT statement as written: a recursive CTE's body keeps its set
    /// operation at the top, where the recursive run reads its members. One
    /// nested past [`MAX_STATEMENT_DEPTH`] is refused before any later stage
    /// recurses that deep
    pub(super) fn parse_select_parts(&mut self) -> Option<SelectStatement> {
        if self.limited && self.statement_depth >= MAX_STATEMENT_DEPTH {
            self.add_error(format!(
                "statement nested too deeply: more than {MAX_STATEMENT_DEPTH} SELECTs inside one another"
            ));
            return None;
        }
        self.statement_depth += 1;
        let stmt = self.parse_select_written();
        self.statement_depth -= 1;
        stmt
    }

    /// [`Self::parse_select_parts`] within the depth it allows
    fn parse_select_written(&mut self) -> Option<SelectStatement> {
        let token = self.cur_token.clone();

        let mut stmt = SelectStatement {
            param_count: 0,
            token,
            distinct: false,
            distinct_on: vec![],
            columns: Vec::new(),
            with: None,
            table_expr: None,
            where_clause: None,
            group_by: GroupByClause::default(),
            having: None,
            window_defs: Vec::new(),
            order_by: Vec::new(),
            limit: None,
            offset: None,
            set_operations: Vec::new(),
            prepared: None,
        };

        // Check for DISTINCT / DISTINCT ON (expr, ...)
        if self.peek_token_is_keyword(Keyword::Distinct) {
            self.next_token();
            stmt.distinct = true;
            self.scope_checked = true;
            self.parse_distinct_on(&mut stmt);
        }

        // Parse column list
        self.next_token();
        stmt.columns = self.parse_select_columns();

        // Parse FROM clause
        if self.peek_token_is_keyword(Keyword::From) {
            self.next_token(); // consume FROM
            self.next_token(); // move to table expression
            stmt.table_expr = Some(Box::new(self.parse_table_expression()?));
        }

        // Parse WHERE clause
        if self.peek_token_is_keyword(Keyword::Where) {
            self.next_token(); // consume WHERE
            self.current_clause = "WHERE";
            self.next_token();
            stmt.where_clause = Some(Box::new(self.parse_condition()?));
        }

        // Parse GROUP BY clause
        if self.peek_token_is_keyword(Keyword::Group) {
            self.next_token(); // consume GROUP
            if !self.expect_keyword(Keyword::By) {
                return None;
            }
            self.current_clause = "GROUP BY";
            stmt.group_by = self.parse_group_by_clause();
        }

        // Parse HAVING clause
        if self.peek_token_is_keyword(Keyword::Having) {
            self.next_token(); // consume HAVING
            self.current_clause = "HAVING";
            self.next_token();
            stmt.having = Some(Box::new(self.parse_condition()?));
        }

        // Parse WINDOW clause (named window definitions)
        if self.peek_token_is_keyword(Keyword::Window) {
            self.next_token(); // consume WINDOW
            self.current_clause = "WINDOW";
            stmt.window_defs = self.parse_window_definitions();
        }

        // Parse UNION, INTERSECT, EXCEPT set operations
        while self.peek_token_is_keyword(Keyword::Union)
            || self.peek_token_is_keyword(Keyword::Intersect)
            || self.peek_token_is_keyword(Keyword::Except)
        {
            match self.parse_set_operation() {
                Some(set_op) => {
                    stmt.set_operations.push(set_op);
                }
                _ => {
                    break;
                }
            }
        }

        // Parse ORDER BY clause (applies to entire compound query)
        if self.peek_token_is_keyword(Keyword::Order) {
            self.next_token(); // consume ORDER
            if !self.expect_keyword(Keyword::By) {
                return None;
            }
            self.current_clause = "ORDER BY";
            stmt.order_by = self.parse_order_by_expressions();
        }

        // Parse LIMIT clause
        if self.peek_token_is_keyword(Keyword::Limit) {
            self.next_token(); // consume LIMIT
            self.current_clause = "LIMIT";
            self.next_token();
            stmt.limit = Some(Box::new(self.parse_expression(Precedence::Lowest)?));
        }

        // Parse OFFSET clause
        if self.peek_token_is_keyword(Keyword::Offset) {
            self.next_token(); // consume OFFSET
            self.current_clause = "OFFSET";
            self.next_token();
            stmt.offset = Some(Box::new(self.parse_expression(Precedence::Lowest)?));

            // Optional ROWS/ROW keyword after OFFSET value
            if self.peek_token_is_keyword(Keyword::Rows) || self.peek_token_is_keyword(Keyword::Row)
            {
                self.next_token();
            }
        }

        // Parse FETCH FIRST/NEXT n ROWS ONLY clause (alternative to LIMIT)
        if self.peek_token_is_keyword(Keyword::Fetch) {
            self.next_token(); // consume FETCH

            // FIRST or NEXT (both are equivalent)
            if !self.peek_token_is_keyword(Keyword::First)
                && !self.peek_token_is_keyword(Keyword::Next)
            {
                self.add_error(format!(
                    "expected FIRST or NEXT after FETCH at {}",
                    self.peek_token.position
                ));
                return None;
            }
            self.next_token(); // consume FIRST/NEXT

            self.current_clause = "FETCH";
            self.next_token();
            stmt.limit = Some(Box::new(self.parse_expression(Precedence::Lowest)?));

            // Optional ROWS/ROW keyword
            if self.peek_token_is_keyword(Keyword::Rows) || self.peek_token_is_keyword(Keyword::Row)
            {
                self.next_token();
            }

            // Optional ONLY keyword
            if self.peek_token_is_keyword(Keyword::Only) {
                self.next_token();
            }
        }

        self.current_clause = "";
        Some(stmt)
    }

    /// Parse a set operation (UNION, INTERSECT, EXCEPT)
    /// Handles SQL standard precedence: INTERSECT binds tighter than UNION and
    /// EXCEPT, which bind equally and apply left to right
    fn parse_set_operation(&mut self) -> Option<SetOperation> {
        self.next_token(); // consume UNION/INTERSECT/EXCEPT

        let keyword = self.cur_token.keyword;
        let is_union = keyword == Some(Keyword::Union);
        let binds_looser = keyword != Some(Keyword::Intersect);
        let operation = if is_union {
            if self.peek_token_is_keyword(Keyword::All) {
                self.next_token();
                SetOperationType::UnionAll
            } else {
                SetOperationType::Union
            }
        } else if keyword == Some(Keyword::Intersect) {
            if self.peek_token_is_keyword(Keyword::All) {
                self.next_token();
                SetOperationType::IntersectAll
            } else {
                SetOperationType::Intersect
            }
        } else if keyword == Some(Keyword::Except) {
            if self.peek_token_is_keyword(Keyword::All) {
                self.next_token();
                SetOperationType::ExceptAll
            } else {
                SetOperationType::Except
            }
        } else {
            return None;
        };

        // Expect SELECT
        if !self.expect_keyword(Keyword::Select) {
            return None;
        }

        // Parse the right side SELECT
        let mut right = self.parse_simple_select()?;

        // After UNION or EXCEPT, the right side consumes the INTERSECT
        // operations that follow, because INTERSECT has higher precedence
        if binds_looser {
            while self.peek_token_is_keyword(Keyword::Intersect) {
                match self.parse_set_operation() {
                    Some(set_op) => {
                        right.set_operations.push(set_op);
                    }
                    _ => {
                        break;
                    }
                }
            }
        }

        Some(SetOperation {
            operation,
            right: Box::new(right),
        })
    }

    /// Parse a simple SELECT (without set operations, used for right side of UNION etc)
    fn parse_simple_select(&mut self) -> Option<SelectStatement> {
        let token = self.cur_token.clone();

        let mut stmt = SelectStatement {
            param_count: 0,
            token,
            distinct: false,
            distinct_on: vec![],
            columns: Vec::new(),
            with: None,
            table_expr: None,
            where_clause: None,
            group_by: GroupByClause::default(),
            having: None,
            window_defs: Vec::new(),
            order_by: Vec::new(),
            limit: None,
            offset: None,
            set_operations: Vec::new(),
            prepared: None,
        };

        // Check for DISTINCT / DISTINCT ON (expr, ...)
        if self.peek_token_is_keyword(Keyword::Distinct) {
            self.next_token();
            stmt.distinct = true;
            self.scope_checked = true;
            self.parse_distinct_on(&mut stmt);
        }

        // Parse column list
        self.next_token();
        stmt.columns = self.parse_select_columns();

        // Parse FROM clause
        if self.peek_token_is_keyword(Keyword::From) {
            self.next_token(); // consume FROM
            self.next_token(); // move to table expression
            stmt.table_expr = Some(Box::new(self.parse_table_expression()?));
        }

        // Parse WHERE clause
        if self.peek_token_is_keyword(Keyword::Where) {
            self.next_token(); // consume WHERE
            self.current_clause = "WHERE";
            self.next_token();
            stmt.where_clause = Some(Box::new(self.parse_condition()?));
        }

        // Parse GROUP BY clause
        if self.peek_token_is_keyword(Keyword::Group) {
            self.next_token(); // consume GROUP
            if !self.expect_keyword(Keyword::By) {
                return None;
            }
            self.current_clause = "GROUP BY";
            stmt.group_by = self.parse_group_by_clause();
        }

        // Parse HAVING clause
        if self.peek_token_is_keyword(Keyword::Having) {
            self.next_token(); // consume HAVING
            self.current_clause = "HAVING";
            self.next_token();
            stmt.having = Some(Box::new(self.parse_condition()?));
        }

        self.current_clause = "";
        Some(stmt)
    }

    /// Parse SELECT columns
    pub(super) fn parse_select_columns(&mut self) -> Vec<Expression> {
        let mut columns = Vec::new();

        // Parse first column
        if let Some(col) = self.parse_select_column() {
            columns.push(col);
        }

        // Parse additional columns
        while self.peek_token_is_punctuator(",") {
            self.next_token(); // consume comma
            self.next_token(); // move to next column
            if let Some(col) = self.parse_select_column() {
                columns.push(col);
            }
        }

        columns
    }

    /// Parse a single SELECT column
    fn parse_select_column(&mut self) -> Option<Expression> {
        // Check for * (all columns)
        if self.cur_token_is(TokenType::Operator) && self.cur_token.literal == "*" {
            return Some(Expression::Star(StarExpression {
                token: self.cur_token.clone(),
            }));
        }

        // Parse expression
        let expr = self.parse_expression(Precedence::Lowest)?;

        // Check for alias with AS keyword
        if self.peek_token_is_keyword(Keyword::As) {
            self.next_token(); // consume AS
                               // Allow both identifiers and keywords as aliases (e.g., AS level, AS type)
            if !self.peek_token_is(TokenType::Identifier) && !self.peek_token_is(TokenType::Keyword)
            {
                self.peek_error(TokenType::Identifier);
                return None;
            }
            self.next_token();
            return Some(Expression::Aliased(AliasedExpression {
                token: self.cur_token.clone(),
                expression: Box::new(expr),
                alias: self.cur_token_as_column_identifier(),
            }));
        }

        // Check for implicit alias (identifier without AS)
        // Must be an identifier that's not a reserved keyword like FROM, WHERE, etc.
        if self.peek_token_is(TokenType::Identifier) {
            let alias_candidate = self.peek_token.literal.to_uppercase();
            // List of keywords that cannot be implicit aliases (they end the column list or start clauses)
            let reserved = [
                "FROM",
                "WHERE",
                "GROUP",
                "HAVING",
                "ORDER",
                "LIMIT",
                "OFFSET",
                "UNION",
                "INTERSECT",
                "EXCEPT",
                "INTO",
                "FOR",
                "WINDOW",
                "FETCH",
                "ON",
                "USING",
                "NATURAL",
                "LEFT",
                "RIGHT",
                "INNER",
                "OUTER",
                "CROSS",
                "FULL",
                "JOIN",
            ];
            if !reserved.contains(&alias_candidate.as_str()) {
                self.next_token();
                return Some(Expression::Aliased(AliasedExpression {
                    token: self.cur_token.clone(),
                    expression: Box::new(expr),
                    alias: Identifier::new(self.cur_token.clone(), self.cur_token.literal.clone()),
                }));
            }
        }

        Some(expr)
    }

    /// Parse DISTINCT ON (expr1, expr2, ...) if present after DISTINCT keyword.
    fn parse_distinct_on(&mut self, stmt: &mut SelectStatement) {
        if self.peek_token_is_keyword(Keyword::On) {
            self.next_token(); // consume ON
            if self.peek_token_is_punctuator("(") {
                self.next_token(); // consume (
                stmt.distinct_on = self.parse_distinct_on_columns();
                if !self.peek_token_is_punctuator(")") {
                    self.add_error(format!(
                        "expected ')' after DISTINCT ON columns at {}",
                        self.peek_token.position
                    ));
                    return;
                }
                self.next_token(); // consume )
            } else {
                self.add_error(format!(
                    "expected '(' after DISTINCT ON at {}",
                    self.peek_token.position
                ));
            }
        }
    }

    /// Parse comma-separated expression list inside DISTINCT ON (...)
    fn parse_distinct_on_columns(&mut self) -> Vec<Expression> {
        let mut exprs = Vec::new();
        self.next_token();
        if let Some(expr) = self.parse_expression(Precedence::Lowest) {
            exprs.push(expr);
        }
        while self.peek_token_is_punctuator(",") {
            self.next_token(); // consume comma
            self.next_token(); // move to next expression
            if let Some(expr) = self.parse_expression(Precedence::Lowest) {
                exprs.push(expr);
            }
        }
        exprs
    }
}
