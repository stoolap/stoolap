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

use crate::common::KeyMap;
use crate::common::SmartString;
use crate::core::ForeignKeyAction;

use super::ast::*;
use super::parser::{Parser, MAX_STATEMENT_DEPTH};
use super::precedence::Precedence;
use super::token::{Keyword, Token, TokenType};

/// Parsed conflict clause (ON DUPLICATE KEY UPDATE or ON CONFLICT)
#[derive(Default)]
struct ConflictClause {
    on_duplicate: bool,
    update_columns: Vec<Identifier>,
    update_expressions: Vec<Expression>,
    update_where: Option<Box<Expression>>,
    do_nothing: bool,
    conflict_target: Vec<Identifier>,
}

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

    /// Parse a SELECT statement
    pub fn parse_select_statement(&mut self) -> Option<SelectStatement> {
        let stmt = self.parse_select_parts()?;
        Some(crate::executor::prepared_select::set_operation_ordered(
            stmt,
        ))
    }

    /// A SELECT statement as written: a recursive CTE's body keeps its set
    /// operation at the top, where the recursive run reads its members. One
    /// nested past [`MAX_STATEMENT_DEPTH`] is refused before any later stage
    /// recurses that deep
    fn parse_select_parts(&mut self) -> Option<SelectStatement> {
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
    fn parse_select_columns(&mut self) -> Vec<Expression> {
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

    /// Parse a table expression (for FROM clause)
    fn parse_table_expression(&mut self) -> Option<Expression> {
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

    /// Parse a WITH statement (CTE)
    fn parse_with_statement(&mut self) -> Option<Statement> {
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
    fn parse_with_clause(&mut self) -> Option<WithClause> {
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
            is_recursive && crate::executor::cte::statement_reads_cte(&query, &name.value);
        let query = match is_recursive {
            true => query,
            false => crate::executor::prepared_select::set_operation_ordered(query),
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

    /// Parse an INSERT statement
    fn parse_insert_statement(&mut self) -> Option<InsertStatement> {
        let token = self.cur_token.clone();

        // Expect INTO
        if !self.expect_keyword(Keyword::Into) {
            return None;
        }

        // Parse table name
        if !self.expect_peek_identifier_like() {
            return None;
        }
        let table_name = Identifier::new(self.cur_token.clone(), self.cur_token.literal.clone());

        // Parse optional column list
        let mut columns = Vec::new();
        if self.peek_token_is_punctuator("(") {
            self.next_token(); // consume (
            columns = self.parse_identifier_list();
            if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != ")" {
                self.add_error(format!("expected ')' at {}", self.cur_token.position));
                return None;
            }
            if self.written_twice(columns.iter().map(|c| c.value.as_str())) {
                return None;
            }
        }

        // Check if next is VALUES, SELECT, or WITH (CTE)
        if self.peek_token_is_keyword(Keyword::Select) {
            // INSERT INTO ... SELECT
            self.next_token(); // consume SELECT (we're now on SELECT)
            let select_stmt = self.parse_select_statement()?;

            // Check for ON DUPLICATE KEY UPDATE or ON CONFLICT
            let conflict = self.parse_conflict_clause();

            // Parse optional RETURNING clause
            let returning = self.parse_returning_clause();

            return Some(InsertStatement {
                param_count: 0,
                token,
                table_name,
                columns,
                values: Vec::new(),
                select: Some(Box::new(select_stmt)),
                on_duplicate: conflict.on_duplicate,
                update_columns: conflict.update_columns,
                update_expressions: conflict.update_expressions,
                update_where: conflict.update_where,
                do_nothing: conflict.do_nothing,
                conflict_target: conflict.conflict_target,
                returning,
            });
        }

        if self.peek_token_is_keyword(Keyword::With) {
            // INSERT INTO ... WITH ... SELECT
            self.next_token(); // consume WITH
            let with_clause = self.parse_with_clause()?;

            // Expect SELECT after WITH clause
            if !self.expect_keyword(Keyword::Select) {
                return None;
            }

            // Parse the SELECT statement
            let mut select_stmt = self.parse_select_statement()?;

            // Attach the WITH clause to the SELECT
            select_stmt.with = Some(with_clause);

            // Check for ON DUPLICATE KEY UPDATE or ON CONFLICT
            let conflict = self.parse_conflict_clause();

            // Parse optional RETURNING clause
            let returning = self.parse_returning_clause();

            return Some(InsertStatement {
                param_count: 0,
                token,
                table_name,
                columns,
                values: Vec::new(),
                select: Some(Box::new(select_stmt)),
                on_duplicate: conflict.on_duplicate,
                update_columns: conflict.update_columns,
                update_expressions: conflict.update_expressions,
                update_where: conflict.update_where,
                do_nothing: conflict.do_nothing,
                conflict_target: conflict.conflict_target,
                returning,
            });
        }

        // Expect VALUES
        if !self.expect_keyword(Keyword::Values) {
            return None;
        }

        // Parse value lists
        let values = self.parse_value_lists()?;

        // Check for ON DUPLICATE KEY UPDATE or ON CONFLICT
        let conflict = self.parse_conflict_clause();

        // Parse optional RETURNING clause
        let returning = self.parse_returning_clause();

        Some(InsertStatement {
            param_count: 0,
            token,
            table_name,
            columns,
            values,
            select: None,
            on_duplicate: conflict.on_duplicate,
            update_columns: conflict.update_columns,
            update_expressions: conflict.update_expressions,
            update_where: conflict.update_where,
            do_nothing: conflict.do_nothing,
            conflict_target: conflict.conflict_target,
            returning,
        })
    }

    /// Parse conflict clause: ON DUPLICATE KEY UPDATE (MySQL) or ON CONFLICT (PostgreSQL)
    /// Returns ConflictClause with all parsed fields.
    fn parse_conflict_clause(&mut self) -> ConflictClause {
        if !self.peek_token_is_keyword(Keyword::On) {
            return ConflictClause::default();
        }
        self.next_token(); // consume ON

        // Determine MySQL vs PostgreSQL style
        if self.peek_token_is_keyword(Keyword::Duplicate) {
            // MySQL: ON DUPLICATE KEY UPDATE ...
            self.next_token(); // consume DUPLICATE
            if !self.expect_keyword(Keyword::Key) {
                return ConflictClause::default();
            }
            if !self.expect_keyword(Keyword::Update) {
                return ConflictClause::default();
            }
            let (update_columns, update_expressions) = self.parse_update_assignments();
            ConflictClause {
                on_duplicate: true,
                update_columns,
                update_expressions,
                ..Default::default()
            }
        } else if self.peek_token_is_keyword(Keyword::Conflict) {
            // PostgreSQL: ON CONFLICT [(columns)] DO UPDATE SET ... | DO NOTHING
            self.next_token(); // consume CONFLICT

            // Optional conflict target: (col1, col2, ...)
            let conflict_target = if self.peek_token_is_punctuator("(") {
                self.next_token(); // consume (
                let cols = self.parse_identifier_list();
                if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != ")" {
                    self.add_error(format!(
                        "expected ')' after conflict target at {}",
                        self.cur_token.position
                    ));
                    return ConflictClause::default();
                }
                cols
            } else {
                Vec::new()
            };

            // Expect DO
            if !self.expect_keyword(Keyword::Do) {
                return ConflictClause::default();
            }

            // DO NOTHING or DO UPDATE SET
            if self.peek_token_is_keyword(Keyword::Nothing) {
                self.next_token(); // consume NOTHING
                ConflictClause {
                    do_nothing: true,
                    conflict_target,
                    ..Default::default()
                }
            } else if self.peek_token_is_keyword(Keyword::Update) {
                self.next_token(); // consume UPDATE
                if !self.expect_keyword(Keyword::Set) {
                    return ConflictClause::default();
                }
                let (update_columns, update_expressions) = self.parse_update_assignments();
                // DO UPDATE ... WHERE: the row is updated only where this holds
                let update_where = if self.peek_token_is_keyword(Keyword::Where) {
                    self.next_token(); // consume WHERE
                    self.current_clause = "WHERE";
                    self.next_token();
                    match self.parse_condition() {
                        Some(expr) => Some(Box::new(expr)),
                        None => return ConflictClause::default(),
                    }
                } else {
                    None
                };
                ConflictClause {
                    on_duplicate: true,
                    update_columns,
                    update_expressions,
                    update_where,
                    conflict_target,
                    do_nothing: false,
                }
            } else {
                self.add_error(format!(
                    "expected NOTHING or UPDATE after DO, got {}",
                    Self::format_token_for_error(&self.peek_token)
                ));
                ConflictClause::default()
            }
        } else {
            self.add_error(format!(
                "expected DUPLICATE or CONFLICT after ON, got {}",
                Self::format_token_for_error(&self.peek_token)
            ));
            ConflictClause::default()
        }
    }

    /// Parse column = expression assignment list (used by both MySQL and PostgreSQL upsert)
    fn parse_update_assignments(&mut self) -> (Vec<Identifier>, Vec<Expression>) {
        let mut update_columns = Vec::new();
        let mut update_expressions = Vec::new();

        loop {
            // Accept both identifiers and keywords as column names (e.g., level, key, order)
            if !self.peek_token_is(TokenType::Identifier) && !self.peek_token_is(TokenType::Keyword)
            {
                self.add_error(format!(
                    "expected column name, got {}",
                    Self::format_token_for_error(&self.peek_token)
                ));
                return (update_columns, update_expressions);
            }
            self.next_token();
            update_columns.push(self.cur_token_as_column_identifier());

            if !self.expect_peek(TokenType::Operator) || self.cur_token.literal != "=" {
                self.add_error(format!("expected '=' at {}", self.cur_token.position));
                return (update_columns, update_expressions);
            }

            self.next_token();
            match self.parse_expression(Precedence::Lowest) {
                Some(expr) => {
                    update_expressions.push(expr);
                }
                _ => {
                    return (update_columns, update_expressions);
                }
            }

            if !self.peek_token_is_punctuator(",") {
                break;
            }
            self.next_token(); // consume comma
        }

        self.written_twice(update_columns.iter().map(|c| c.value.as_str()));
        (update_columns, update_expressions)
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

    /// Parse RETURNING clause for INSERT/UPDATE/DELETE statements
    fn parse_returning_clause(&mut self) -> Vec<Expression> {
        if !self.peek_token_is_keyword(Keyword::Returning) {
            return Vec::new();
        }

        self.next_token(); // consume RETURNING
        self.next_token(); // move to the first item

        // The items of a SELECT list: each may take an alias
        self.parse_select_columns()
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

    /// Parse an UPDATE statement
    fn parse_update_statement(&mut self) -> Option<UpdateStatement> {
        let token = self.cur_token.clone();

        // Parse table name
        if !self.expect_peek_identifier_like() {
            return None;
        }
        let table_name = Identifier::new(self.cur_token.clone(), self.cur_token.literal.clone());

        // Expect SET
        if !self.expect_keyword(Keyword::Set) {
            return None;
        }

        // Parse column-value pairs
        let mut updates = KeyMap::default();
        loop {
            // Accept both identifiers and keywords as column names (e.g., level, key, order)
            if !self.peek_token_is(TokenType::Identifier) && !self.peek_token_is(TokenType::Keyword)
            {
                self.add_error(format!(
                    "expected column name in SET clause, got {}",
                    Self::format_token_for_error(&self.peek_token)
                ));
                return None;
            }
            self.next_token();
            let column_name = self.cur_token_as_column_identifier();
            let column_name = column_name.value;
            if self.written_again(updates.keys().map(SmartString::as_str), &column_name) {
                return None;
            }

            if !self.expect_peek(TokenType::Operator) || self.cur_token.literal != "=" {
                self.add_error(format!("expected '=' at {}", self.cur_token.position));
                return None;
            }

            self.next_token();
            let value_expr = self.parse_expression(Precedence::Lowest)?;
            updates.insert(column_name, value_expr);

            if !self.peek_token_is_punctuator(",") {
                break;
            }
            self.next_token(); // consume comma
        }

        // Parse WHERE clause
        let where_clause = if self.peek_token_is_keyword(Keyword::Where) {
            self.next_token(); // consume WHERE
            self.current_clause = "WHERE";
            self.next_token();
            Some(Box::new(self.parse_condition()?))
        } else {
            None
        };

        self.current_clause = "";

        // Parse optional RETURNING clause
        let returning = self.parse_returning_clause();

        Some(UpdateStatement {
            param_count: 0,
            token,
            table_name,
            updates,
            where_clause,
            returning,
            with: None,
        })
    }

    /// Parse a DELETE statement
    /// DELETE FROM table [AS alias] [WHERE condition] [RETURNING ...]
    fn parse_delete_statement(&mut self) -> Option<DeleteStatement> {
        let token = self.cur_token.clone();

        // Expect FROM
        if !self.expect_keyword(Keyword::From) {
            return None;
        }

        // Parse table name
        if !self.peek_token_is_identifier_like() {
            self.add_error(format!(
                "expected table name after DELETE FROM, got {}",
                Self::format_token_for_error(&self.peek_token)
            ));
            return None;
        }
        self.next_token();
        let table_name = Identifier::new(self.cur_token.clone(), self.cur_token.literal.clone());

        // Parse optional alias (AS alias or just alias)
        let alias = if self.peek_token_is_keyword(Keyword::As) {
            self.next_token(); // consume AS
            if !self.expect_peek_identifier_like() {
                return None;
            }
            Some(Identifier::new(
                self.cur_token.clone(),
                self.cur_token.literal.clone(),
            ))
        } else if self.peek_token_is(TokenType::Identifier)
            && !self.peek_token_is_keyword(Keyword::Where)
            && !self.peek_token_is_keyword(Keyword::Returning)
        {
            // Alias without AS keyword (e.g., DELETE FROM users u WHERE ...)
            self.next_token();
            Some(Identifier::new(
                self.cur_token.clone(),
                self.cur_token.literal.clone(),
            ))
        } else {
            None
        };

        // Parse WHERE clause
        let where_clause = if self.peek_token_is_keyword(Keyword::Where) {
            self.next_token(); // consume WHERE
            self.current_clause = "WHERE";
            self.next_token();
            Some(Box::new(self.parse_condition()?))
        } else {
            None
        };

        self.current_clause = "";

        // Parse optional RETURNING clause
        let returning = self.parse_returning_clause();

        Some(DeleteStatement {
            param_count: 0,
            token,
            table_name,
            alias,
            where_clause,
            returning,
            with: None,
        })
    }

    /// Parse a TRUNCATE statement
    /// TRUNCATE TABLE table_name or TRUNCATE table_name
    fn parse_truncate_statement(&mut self) -> Option<TruncateStatement> {
        let token = self.cur_token.clone();

        // Optional TABLE keyword
        if self.peek_token_is_keyword(Keyword::Table) {
            self.next_token(); // consume TABLE
        }

        // Parse table name
        if !self.expect_peek_identifier_like() {
            return None;
        }
        let table_name = Identifier::new(self.cur_token.clone(), self.cur_token.literal.clone());

        Some(TruncateStatement { token, table_name })
    }

    /// Parse a VACUUM statement
    /// VACUUM [table_name]
    fn parse_vacuum_statement(&mut self) -> Option<VacuumStatement> {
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

    /// Parse a CREATE statement
    fn parse_create_statement(&mut self) -> Option<Statement> {
        if self.peek_token_is_keyword(Keyword::Table) {
            self.next_token();
            self.parse_create_table_statement()
                .map(Statement::CreateTable)
        } else if self.peek_token_is_keyword(Keyword::Unique) {
            self.next_token();
            if !self.expect_keyword(Keyword::Index) {
                return None;
            }
            self.parse_create_index_statement(true)
                .map(Statement::CreateIndex)
        } else if self.peek_token_is_keyword(Keyword::Index) {
            self.next_token();
            self.parse_create_index_statement(false)
                .map(Statement::CreateIndex)
        } else if self.peek_token_is_keyword(Keyword::View) {
            self.next_token();
            self.parse_create_view_statement()
                .map(Statement::CreateView)
        } else {
            self.add_error(format!(
                "expected TABLE, INDEX, or VIEW after CREATE at {}",
                self.cur_token.position
            ));
            None
        }
    }

    /// Parse a CREATE TABLE statement
    fn parse_create_table_statement(&mut self) -> Option<CreateTableStatement> {
        let token = self.cur_token.clone();

        // Check for IF NOT EXISTS
        let if_not_exists = if self.peek_token_is_keyword(Keyword::If) {
            self.next_token();
            if !self.expect_keyword(Keyword::Not) {
                return None;
            }
            if !self.expect_keyword(Keyword::Exists) {
                return None;
            }
            true
        } else {
            false
        };

        // Parse table name (allow non-reserved keywords like COPY as table names)
        if !self.expect_peek_identifier_like() {
            return None;
        }
        let table_name = Identifier::new(self.cur_token.clone(), self.cur_token.literal.clone());

        // Check for AS SELECT (CREATE TABLE ... AS SELECT ...)
        if self.peek_token_is_keyword(Keyword::As) {
            self.next_token(); // consume AS
            if !self.expect_keyword(Keyword::Select) {
                return None;
            }
            let select_stmt = self.parse_select_statement()?;
            return Some(CreateTableStatement {
                token,
                table_name,
                if_not_exists,
                columns: Vec::new(),
                table_constraints: Vec::new(),
                as_select: Some(Box::new(select_stmt)),
                cluster_by: Vec::new(),
            });
        }

        // Expect (
        if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != "(" {
            self.add_error(format!("expected '(' at {}", self.cur_token.position));
            return None;
        }

        // Parse column definitions and table-level constraints
        let (columns, table_constraints) = self.parse_column_definitions_and_constraints();

        // Expect )
        if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != ")" {
            self.add_error(format!("expected ')' at {}", self.cur_token.position));
            return None;
        }

        // Optional CLUSTER BY (col, ...); CLUSTER is not a reserved word
        let cluster_by = if self.peek_token.literal.eq_ignore_ascii_case("CLUSTER") {
            self.next_token();
            if !self.peek_token_is_keyword(Keyword::By) {
                self.add_error(format!("expected BY at {}", self.peek_token.position));
                return None;
            }
            self.next_token();
            if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != "(" {
                self.add_error(format!("expected '(' at {}", self.cur_token.position));
                return None;
            }
            let columns = self.parse_identifier_list();
            if columns.is_empty() {
                self.add_error(format!(
                    "expected a column in CLUSTER BY at {}",
                    self.cur_token.position
                ));
                return None;
            }
            if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != ")" {
                self.add_error(format!("expected ')' at {}", self.cur_token.position));
                return None;
            }
            columns
        } else {
            Vec::new()
        };

        Some(CreateTableStatement {
            token,
            table_name,
            if_not_exists,
            columns,
            table_constraints,
            as_select: None,
            cluster_by,
        })
    }

    /// Parse column definitions and table-level constraints
    fn parse_column_definitions_and_constraints(
        &mut self,
    ) -> (Vec<ColumnDefinition>, Vec<TableConstraint>) {
        let mut columns = Vec::new();
        let mut table_constraints = Vec::new();

        self.next_token();

        // First item could be a column or a table constraint
        if let Some(item) = self.parse_column_or_constraint() {
            match item {
                ColumnOrConstraint::Column(col) => columns.push(col),
                ColumnOrConstraint::Constraint(tc) => table_constraints.push(tc),
            }
        }

        while self.peek_token_is_punctuator(",") {
            self.next_token(); // consume comma
            self.next_token();
            if let Some(item) = self.parse_column_or_constraint() {
                match item {
                    ColumnOrConstraint::Column(col) => columns.push(col),
                    ColumnOrConstraint::Constraint(tc) => table_constraints.push(tc),
                }
            }
        }

        (columns, table_constraints)
    }

    /// Parse either a column definition or a table-level constraint
    fn parse_column_or_constraint(&mut self) -> Option<ColumnOrConstraint> {
        // An item opening with no constraint keyword is a column definition
        if !self
            .cur_token
            .keyword
            .is_some_and(super::parser::opens_table_constraint)
        {
            return self
                .parse_column_definition()
                .map(ColumnOrConstraint::Column);
        }
        // Check if this is a table-level constraint (UNIQUE, CHECK, PRIMARY KEY)
        if self.cur_token_is_keyword(Keyword::Unique) {
            // UNIQUE(col1, col2, ...)
            if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != "(" {
                return None;
            }
            let columns = self.parse_constraint_column_list()?;
            if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != ")" {
                return None;
            }
            return Some(ColumnOrConstraint::Constraint(TableConstraint::Unique(
                columns,
            )));
        }

        if self.cur_token_is_keyword(Keyword::Check) {
            // CHECK(expression)
            if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != "(" {
                return None;
            }
            self.next_token();
            let expr = self.parse_condition()?;
            if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != ")" {
                return None;
            }
            return Some(ColumnOrConstraint::Constraint(TableConstraint::Check(
                Box::new(expr),
            )));
        }

        if self.cur_token_is_keyword(Keyword::Primary) {
            // PRIMARY KEY(col1, col2, ...)
            if !self.expect_keyword(Keyword::Key) {
                return None;
            }
            if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != "(" {
                return None;
            }
            let columns = self.parse_constraint_column_list()?;
            if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != ")" {
                return None;
            }
            return Some(ColumnOrConstraint::Constraint(TableConstraint::PrimaryKey(
                columns,
            )));
        }

        if self.cur_token_is_keyword(Keyword::Foreign) {
            // FOREIGN KEY(col) REFERENCES parent(col) [ON DELETE ...] [ON UPDATE ...]
            if !self.expect_keyword(Keyword::Key) {
                return None;
            }
            if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != "(" {
                return None;
            }
            // Parse single FK column
            if !self.expect_peek_identifier_like() {
                return None;
            }
            let fk_column = Identifier::new(self.cur_token.clone(), self.cur_token.literal.clone());
            if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != ")" {
                return None;
            }
            // Expect REFERENCES
            if !self.expect_keyword(Keyword::References) {
                return None;
            }
            if !self.expect_peek_identifier_like() {
                return None;
            }
            let ref_table = Identifier::new(self.cur_token.clone(), self.cur_token.literal.clone());
            let ref_column = if self.peek_token_is_punctuator("(") {
                self.next_token();
                if !self.expect_peek_identifier_like() {
                    return None;
                }
                let col = Identifier::new(self.cur_token.clone(), self.cur_token.literal.clone());
                if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != ")" {
                    return None;
                }
                Some(col)
            } else {
                None
            };
            let (on_delete, on_update) = self.parse_fk_actions();
            return Some(ColumnOrConstraint::Constraint(TableConstraint::ForeignKey(
                Box::new(ForeignKeyTableConstraint {
                    column: fk_column,
                    ref_table,
                    ref_column,
                    on_delete,
                    on_update,
                }),
            )));
        }

        // Otherwise, parse as a column definition
        self.parse_column_definition()
            .map(ColumnOrConstraint::Column)
    }

    /// Parse a comma-separated list of column identifiers (for UNIQUE(col1, col2) etc.)
    fn parse_constraint_column_list(&mut self) -> Option<Vec<Identifier>> {
        let mut identifiers = Vec::new();

        self.next_token();
        if !self.cur_token_is_identifier_like() {
            self.add_error(format!(
                "expected column name at {}",
                self.cur_token.position
            ));
            return None;
        }
        identifiers.push(self.cur_token_as_column_identifier());

        while self.peek_token_is_punctuator(",") {
            self.next_token(); // consume comma
            self.next_token();
            if !self.cur_token_is_identifier_like() {
                self.add_error(format!(
                    "expected column name at {}",
                    self.cur_token.position
                ));
                return None;
            }
            identifiers.push(self.cur_token_as_column_identifier());
        }

        Some(identifiers)
    }

    /// Parse ON DELETE / ON UPDATE foreign key actions.
    /// Returns (on_delete, on_update) with Restrict as default.
    fn parse_fk_actions(&mut self) -> (ForeignKeyAction, ForeignKeyAction) {
        let mut on_delete = ForeignKeyAction::Restrict;
        let mut on_update = ForeignKeyAction::Restrict;

        // Parse up to two clauses (ON DELETE and/or ON UPDATE in any order)
        for _ in 0..2 {
            if !self.peek_token_is_keyword(Keyword::On) {
                break;
            }
            self.next_token(); // consume ON
            self.next_token(); // move to DELETE or UPDATE
            let upper = self.cur_token.literal.to_uppercase();
            match upper.as_str() {
                "DELETE" => {
                    self.next_token(); // move to action
                    on_delete = self.parse_fk_action_value();
                }
                "UPDATE" => {
                    self.next_token(); // move to action
                    on_update = self.parse_fk_action_value();
                }
                _ => break,
            }
        }

        (on_delete, on_update)
    }

    /// Parse a single FK action value: RESTRICT | CASCADE | SET NULL | NO ACTION
    fn parse_fk_action_value(&mut self) -> ForeignKeyAction {
        let upper = self.cur_token.literal.to_uppercase();
        match upper.as_str() {
            "RESTRICT" => ForeignKeyAction::Restrict,
            "CASCADE" => ForeignKeyAction::Cascade,
            "SET" => {
                // SET NULL — validate the next token is actually "NULL"
                self.next_token();
                if self.cur_token.literal.to_uppercase() != "NULL" {
                    self.add_error(format!(
                        "expected NULL after SET in foreign key action, got '{}'",
                        self.cur_token.literal
                    ));
                }
                ForeignKeyAction::SetNull
            }
            "NO" => {
                // NO ACTION — validate the next token is actually "ACTION"
                self.next_token();
                if self.cur_token.literal.to_uppercase() != "ACTION" {
                    self.add_error(format!(
                        "expected ACTION after NO in foreign key action, got '{}'",
                        self.cur_token.literal
                    ));
                }
                ForeignKeyAction::NoAction
            }
            _ => ForeignKeyAction::Restrict,
        }
    }

    /// Parse a single column definition
    fn parse_column_definition(&mut self) -> Option<ColumnDefinition> {
        // Allow both identifiers and non-reserved keywords as column names
        if !self.cur_token_is_identifier_like() {
            // Check if it's a reserved keyword and give a better error message
            if self.cur_token.token_type == TokenType::Keyword
                && Self::is_reserved_keyword(&self.cur_token)
            {
                self.add_error(format!(
                    "'{}' is a reserved keyword and cannot be used as a column name. Use double quotes to escape it: \"{}\"",
                    self.cur_token.literal.to_uppercase(),
                    self.cur_token.literal
                ));
            } else {
                self.add_error(format!(
                    "expected column name at {}",
                    self.cur_token.position
                ));
            }
            return None;
        }

        let name = self.cur_token_as_column_identifier();

        // Parse data type
        if !self.expect_peek(TokenType::Keyword) {
            return None;
        }
        let data_type = self.cur_token.literal.to_uppercase();

        // Handle DECIMAL(precision, scale) and NUMERIC(precision, scale) syntax
        // We parse and ignore the precision/scale, mapping to FLOAT internally
        if (data_type == "DECIMAL" || data_type == "NUMERIC") && self.peek_token_is_punctuator("(")
        {
            self.next_token(); // consume (
                               // Skip precision
            if self.peek_token.token_type == TokenType::Integer {
                self.next_token();
            }
            // Skip comma and scale if present
            if self.peek_token_is_punctuator(",") {
                self.next_token(); // consume ,
                if self.peek_token.token_type == TokenType::Integer {
                    self.next_token(); // consume scale
                }
            }
            // Consume closing )
            if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != ")" {
                self.add_error("expected ) after DECIMAL precision/scale".to_string());
                return None;
            }
        }

        // Handle VECTOR(dimension) syntax — rewrite data_type to "VECTOR(N)" for DataType::FromStr
        let data_type = if data_type == "VECTOR" && self.peek_token_is_punctuator("(") {
            self.next_token(); // consume (
            if self.peek_token.token_type != TokenType::Integer {
                self.add_error(
                    "VECTOR requires a positive integer dimension, e.g. VECTOR(384)".to_string(),
                );
                return None;
            }
            self.next_token(); // consume dimension number
            let dim_str = &self.cur_token.literal;
            let dim: u16 = match dim_str.parse::<u16>() {
                Ok(d) if d > 0 => d,
                _ => {
                    self.add_error(format!(
                        "VECTOR dimension must be between 1 and 65535, got '{}'",
                        dim_str
                    ));
                    return None;
                }
            };
            // Consume closing )
            if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != ")" {
                self.add_error("expected ) after VECTOR dimension".to_string());
                return None;
            }
            SmartString::from_string(format!("VECTOR({})", dim))
        } else {
            data_type
        };

        // Parse constraints
        let mut constraints = Vec::new();
        // NULL and NOT NULL as written, which may not both stand
        let (mut null, mut not_null) = (false, false);
        while self.peek_token_is(TokenType::Keyword) {
            let constraint_keyword = self.peek_token.literal.to_uppercase();
            match constraint_keyword.as_str() {
                "PRIMARY" => {
                    self.next_token(); // consume PRIMARY
                    if !self.expect_keyword(Keyword::Key) {
                        return None;
                    }
                    constraints.push(ColumnConstraint::PrimaryKey);
                }
                "NOT" => {
                    self.next_token(); // consume NOT
                    if !self.expect_keyword(Keyword::Null) {
                        return None;
                    }
                    not_null = true;
                    constraints.push(ColumnConstraint::NotNull);
                }
                "NULL" => {
                    self.next_token();
                    null = true;
                }
                "UNIQUE" => {
                    self.next_token();
                    constraints.push(ColumnConstraint::Unique);
                }
                "DEFAULT" => {
                    self.next_token(); // consume DEFAULT
                    self.next_token();
                    // The value ends before AND and OR, and on NOT NULL, the
                    // column's own; a value using AND or OR is written in parentheses
                    let outer = self.column_default.replace(self.expression_depth + 1);
                    let expr = self.parse_expression(Precedence::And);
                    self.column_default = outer;
                    let then_not_null = std::mem::take(&mut self.default_not_null);
                    constraints.push(ColumnConstraint::Default(expr?));
                    if then_not_null {
                        not_null = true;
                        constraints.push(ColumnConstraint::NotNull);
                    }
                }
                "CHECK" => {
                    self.next_token(); // consume CHECK
                    if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != "(" {
                        return None;
                    }
                    self.next_token();
                    let expr = self.parse_condition()?;
                    if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != ")" {
                        return None;
                    }
                    constraints.push(ColumnConstraint::Check(expr));
                }
                "REFERENCES" => {
                    self.next_token(); // consume REFERENCES
                    if !self.expect_peek_identifier_like() {
                        return None;
                    }
                    let ref_table =
                        Identifier::new(self.cur_token.clone(), self.cur_token.literal.clone());
                    let ref_column = if self.peek_token_is_punctuator("(") {
                        self.next_token();
                        if !self.expect_peek_identifier_like() {
                            return None;
                        }
                        let col =
                            Identifier::new(self.cur_token.clone(), self.cur_token.literal.clone());
                        if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != ")"
                        {
                            return None;
                        }
                        Some(col)
                    } else {
                        None
                    };
                    let (on_delete, on_update) = self.parse_fk_actions();
                    constraints.push(ColumnConstraint::References {
                        table: ref_table,
                        column: ref_column,
                        on_delete,
                        on_update,
                    });
                }
                "AUTO_INCREMENT" | "AUTOINCREMENT" => {
                    constraints.push(ColumnConstraint::AutoIncrement);
                    self.next_token();
                }
                _ => break,
            }
        }
        if null && not_null {
            self.add_error(format!(
                "conflicting NULL and NOT NULL for column '{}'",
                name.value
            ));
            return None;
        }

        Some(ColumnDefinition {
            name,
            data_type,
            constraints,
        })
    }

    /// Parse a CREATE INDEX statement
    fn parse_create_index_statement(&mut self, is_unique: bool) -> Option<CreateIndexStatement> {
        let token = self.cur_token.clone();

        // Check for IF NOT EXISTS
        let if_not_exists = if self.peek_token_is_keyword(Keyword::If) {
            self.next_token();
            if !self.expect_keyword(Keyword::Not) {
                return None;
            }
            if !self.expect_keyword(Keyword::Exists) {
                return None;
            }
            true
        } else {
            false
        };

        // Parse index name
        if !self.peek_token_is_identifier_like() {
            self.add_error(format!(
                "expected index name after CREATE INDEX, got {}",
                Self::format_token_for_error(&self.peek_token)
            ));
            return None;
        }
        self.next_token();
        let index_name = Identifier::new(self.cur_token.clone(), self.cur_token.literal.clone());

        // Expect ON
        if !self.expect_keyword(Keyword::On) {
            return None;
        }

        // Parse table name
        if !self.expect_peek_identifier_like() {
            return None;
        }
        let table_name = Identifier::new(self.cur_token.clone(), self.cur_token.literal.clone());

        // Expect (
        if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != "(" {
            self.add_error(format!("expected '(' at {}", self.cur_token.position));
            return None;
        }

        // Parse column list
        let columns = self.parse_identifier_list();

        // Expect )
        if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != ")" {
            self.add_error(format!("expected ')' at {}", self.cur_token.position));
            return None;
        }

        // Parse optional USING clause
        let index_method = if self.peek_token_is_keyword(Keyword::Using) {
            self.next_token(); // consume USING
            self.next_token(); // move to method name

            let method_name = self.cur_token.literal.to_uppercase();
            match method_name.as_str() {
                "BTREE" | "B_TREE" => Some(IndexMethod::BTree),
                "HASH" => Some(IndexMethod::Hash),
                "BITMAP" => Some(IndexMethod::Bitmap),
                "HNSW" => Some(IndexMethod::Hnsw),
                _ => {
                    self.add_error(format!(
                        "unknown index method '{}'. Supported methods: BTREE, HASH, BITMAP, HNSW",
                        self.cur_token.literal
                    ));
                    return None;
                }
            }
        } else {
            None
        };

        // Parse optional WITH clause: WITH (key = value, ...)
        let options = if self.peek_token_is_keyword(Keyword::With) {
            self.next_token(); // consume WITH
            if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != "(" {
                self.add_error(format!(
                    "expected '(' after WITH at {}",
                    self.cur_token.position
                ));
                return None;
            }
            let mut opts = Vec::new();
            loop {
                // Parse key
                if !self.expect_peek_identifier_like() {
                    return None;
                }
                let key = self.cur_token.literal.to_lowercase().to_string();

                // Parse = (tokenized as Operator, not Punctuator)
                if !self.expect_peek(TokenType::Operator) || self.cur_token.literal != "=" {
                    self.add_error(format!(
                        "expected '=' after option name at {}",
                        self.cur_token.position
                    ));
                    return None;
                }

                // Parse value (integer, string literal, or identifier)
                self.next_token();
                let value = match self.cur_token.token_type {
                    TokenType::Integer => self.cur_token.literal.to_string(),
                    TokenType::String => {
                        // Strip surrounding quotes from string literals
                        let lit = &self.cur_token.literal;
                        if lit.len() >= 2
                            && (lit.starts_with('\'') || lit.starts_with('"'))
                            && lit.ends_with(lit.chars().next().unwrap())
                        {
                            lit[1..lit.len() - 1].to_string()
                        } else {
                            lit.to_string()
                        }
                    }
                    TokenType::Identifier => self.cur_token.literal.to_lowercase().to_string(),
                    TokenType::Keyword => self.cur_token.literal.to_lowercase().to_string(),
                    _ => {
                        self.add_error(format!(
                            "expected value for option '{}' at {}",
                            key, self.cur_token.position
                        ));
                        return None;
                    }
                };

                opts.push((key, value));

                // Check for comma or closing paren
                if self.peek_token_is(TokenType::Punctuator) && self.peek_token.literal == "," {
                    self.next_token(); // consume comma
                } else {
                    break;
                }
            }
            if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != ")" {
                self.add_error(format!("expected ')' at {}", self.cur_token.position));
                return None;
            }
            opts
        } else {
            Vec::new()
        };

        Some(CreateIndexStatement {
            token,
            index_name,
            table_name,
            columns,
            is_unique,
            if_not_exists,
            index_method,
            options,
        })
    }

    /// Parse a CREATE VIEW statement
    fn parse_create_view_statement(&mut self) -> Option<CreateViewStatement> {
        let token = self.cur_token.clone();

        // Check for IF NOT EXISTS
        let if_not_exists = if self.peek_token_is_keyword(Keyword::If) {
            self.next_token();
            if !self.expect_keyword(Keyword::Not) {
                return None;
            }
            if !self.expect_keyword(Keyword::Exists) {
                return None;
            }
            true
        } else {
            false
        };

        // Parse view name
        if !self.expect_peek_identifier_like() {
            return None;
        }
        let view_name = Identifier::new(self.cur_token.clone(), self.cur_token.literal.clone());

        // Expect AS
        if !self.expect_keyword(Keyword::As) {
            return None;
        }

        // Expect SELECT or WITH (for CTEs)
        self.next_token();
        let query = if self.cur_token_is_keyword(Keyword::Select) {
            self.parse_select_statement()?
        } else if self.cur_token_is_keyword(Keyword::With) {
            // Parse CTE and attach to SELECT
            let with_clause = self.parse_with_clause()?;
            self.next_token();
            if !self.cur_token_is_keyword(Keyword::Select) {
                self.add_error(format!(
                    "expected SELECT after WITH clause in CREATE VIEW at {}",
                    self.cur_token.position
                ));
                return None;
            }
            let mut select = self.parse_select_statement()?;
            select.with = Some(with_clause);
            select
        } else {
            self.add_error(format!(
                "expected SELECT or WITH after AS in CREATE VIEW at {}",
                self.cur_token.position
            ));
            return None;
        };

        Some(CreateViewStatement {
            token,
            view_name,
            query: Box::new(query),
            if_not_exists,
        })
    }

    /// Parse a DROP statement
    fn parse_drop_statement(&mut self) -> Option<Statement> {
        if self.peek_token_is_keyword(Keyword::Table) {
            self.next_token();
            self.parse_drop_table_statement().map(Statement::DropTable)
        } else if self.peek_token_is_keyword(Keyword::Index) {
            self.next_token();
            self.parse_drop_index_statement().map(Statement::DropIndex)
        } else if self.peek_token_is_keyword(Keyword::View) {
            self.next_token();
            self.parse_drop_view_statement().map(Statement::DropView)
        } else {
            self.add_error(format!(
                "expected TABLE, INDEX, or VIEW after DROP at {}",
                self.cur_token.position
            ));
            None
        }
    }

    /// Parse a DROP TABLE statement
    fn parse_drop_table_statement(&mut self) -> Option<DropTableStatement> {
        let token = self.cur_token.clone();

        // Check for IF EXISTS
        let if_exists = if self.peek_token_is_keyword(Keyword::If) {
            self.next_token();
            if !self.expect_keyword(Keyword::Exists) {
                return None;
            }
            true
        } else {
            false
        };

        // Parse table name
        if !self.expect_peek_identifier_like() {
            return None;
        }
        let table_name = Identifier::new(self.cur_token.clone(), self.cur_token.literal.clone());

        let cascade = self.peek_token_is_keyword(Keyword::Cascade);
        if cascade {
            self.next_token();
        }

        Some(DropTableStatement {
            token,
            table_name,
            if_exists,
            cascade,
        })
    }

    /// Parse a DROP INDEX statement
    fn parse_drop_index_statement(&mut self) -> Option<DropIndexStatement> {
        let token = self.cur_token.clone();

        // Check for IF EXISTS
        let if_exists = if self.peek_token_is_keyword(Keyword::If) {
            self.next_token();
            if !self.expect_keyword(Keyword::Exists) {
                return None;
            }
            true
        } else {
            false
        };

        // Parse index name
        if !self.expect_peek_identifier_like() {
            return None;
        }
        let index_name = Identifier::new(self.cur_token.clone(), self.cur_token.literal.clone());

        // Check for optional ON clause
        let table_name = if self.peek_token_is_keyword(Keyword::On) {
            self.next_token();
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

        Some(DropIndexStatement {
            token,
            index_name,
            table_name,
            if_exists,
        })
    }

    /// Parse a DROP VIEW statement
    fn parse_drop_view_statement(&mut self) -> Option<DropViewStatement> {
        let token = self.cur_token.clone();

        // Check for IF EXISTS
        let if_exists = if self.peek_token_is_keyword(Keyword::If) {
            self.next_token();
            if !self.expect_keyword(Keyword::Exists) {
                return None;
            }
            true
        } else {
            false
        };

        // Parse view name
        if !self.expect_peek_identifier_like() {
            return None;
        }
        let view_name = Identifier::new(self.cur_token.clone(), self.cur_token.literal.clone());

        Some(DropViewStatement {
            token,
            view_name,
            if_exists,
        })
    }

    /// Parse an ALTER statement
    fn parse_alter_statement(&mut self) -> Option<AlterTableStatement> {
        let token = self.cur_token.clone();

        // Expect TABLE
        if !self.expect_keyword(Keyword::Table) {
            return None;
        }

        // Parse table name
        if !self.expect_peek_identifier_like() {
            return None;
        }
        let table_name = Identifier::new(self.cur_token.clone(), self.cur_token.literal.clone());

        // Parse operation; CLUSTER is not a reserved word, so it arrives as
        // an identifier
        if !self.peek_token_is(TokenType::Keyword)
            && !self.peek_token.literal.eq_ignore_ascii_case("CLUSTER")
        {
            self.add_error(
                "expected ALTER action (ADD, DROP, RENAME, MODIFY, ALTER COLUMN, CLUSTER BY, AUTO_INCREMENT) after table name"
                    .to_string(),
            );
            return None;
        }
        self.next_token();

        let operation_keyword = self.cur_token.literal.to_uppercase();
        let mut cluster_by = Vec::new();
        let (operation, column_def, column_name, new_column_name, new_table_name) =
            match operation_keyword.as_str() {
                "CLUSTER" => {
                    // CLUSTER BY (col, ...)
                    if !self.peek_token_is_keyword(Keyword::By) {
                        self.add_error(format!("expected BY at {}", self.peek_token.position));
                        return None;
                    }
                    self.next_token();
                    if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != "(" {
                        self.add_error(format!("expected '(' at {}", self.cur_token.position));
                        return None;
                    }
                    cluster_by = self.parse_identifier_list();
                    if cluster_by.is_empty() {
                        self.add_error(format!(
                            "expected a column in CLUSTER BY at {}",
                            self.cur_token.position
                        ));
                        return None;
                    }
                    if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != ")" {
                        self.add_error(format!("expected ')' at {}", self.cur_token.position));
                        return None;
                    }
                    (AlterTableOperation::ClusterBy, None, None, None, None)
                }
                "ADD" => {
                    // Check for optional COLUMN keyword
                    if self.peek_token_is_keyword(Keyword::Column) {
                        self.next_token();
                    }
                    self.next_token();
                    let col_def = self.parse_column_definition()?;
                    (
                        AlterTableOperation::AddColumn,
                        Some(col_def),
                        None,
                        None,
                        None,
                    )
                }
                "DROP" => {
                    // Check for optional COLUMN keyword
                    let column_keyword = self.peek_token_is_keyword(Keyword::Column);
                    if column_keyword {
                        self.next_token();
                    }
                    if !self.expect_peek_identifier_like() {
                        return None;
                    }
                    // DROP CLUSTER BY; without BY, CLUSTER names a column
                    if !column_keyword
                        && self.cur_token.literal.eq_ignore_ascii_case("CLUSTER")
                        && self.peek_token_is_keyword(Keyword::By)
                    {
                        self.next_token();
                        (AlterTableOperation::DropClusterBy, None, None, None, None)
                    } else {
                        let col_name =
                            Identifier::new(self.cur_token.clone(), self.cur_token.literal.clone());
                        (
                            AlterTableOperation::DropColumn,
                            None,
                            Some(col_name),
                            None,
                            None,
                        )
                    }
                }
                "RENAME" => {
                    if !self.expect_peek(TokenType::Keyword) {
                        return None;
                    }
                    let rename_keyword = self.cur_token.literal.to_uppercase();
                    if rename_keyword == "COLUMN" {
                        if !self.expect_peek_identifier_like() {
                            return None;
                        }
                        let col_name =
                            Identifier::new(self.cur_token.clone(), self.cur_token.literal.clone());
                        if !self.expect_keyword(Keyword::To) {
                            return None;
                        }
                        if !self.expect_peek_identifier_like() {
                            return None;
                        }
                        let new_col_name =
                            Identifier::new(self.cur_token.clone(), self.cur_token.literal.clone());
                        (
                            AlterTableOperation::RenameColumn,
                            None,
                            Some(col_name),
                            Some(new_col_name),
                            None,
                        )
                    } else if rename_keyword == "TO" {
                        if !self.expect_peek_identifier_like() {
                            return None;
                        }
                        let new_tbl_name =
                            Identifier::new(self.cur_token.clone(), self.cur_token.literal.clone());
                        (
                            AlterTableOperation::RenameTable,
                            None,
                            None,
                            None,
                            Some(new_tbl_name),
                        )
                    } else {
                        self.add_error(format!(
                            "expected COLUMN or TO after RENAME at {}",
                            self.cur_token.position
                        ));
                        return None;
                    }
                }
                "MODIFY" => {
                    // Check for optional COLUMN keyword
                    if self.peek_token_is_keyword(Keyword::Column) {
                        self.next_token();
                    }
                    self.next_token();
                    let col_def = self.parse_column_definition()?;
                    (
                        AlterTableOperation::ModifyColumn,
                        Some(col_def),
                        None,
                        None,
                        None,
                    )
                }
                "ALTER" => {
                    // ALTER [COLUMN] name DROP DEFAULT | DROP CHECK
                    if self.peek_token_is_keyword(Keyword::Column) {
                        self.next_token();
                    }
                    if !self.expect_peek_identifier_like() {
                        return None;
                    }
                    let col_name =
                        Identifier::new(self.cur_token.clone(), self.cur_token.literal.clone());
                    self.next_token();
                    if !self.cur_token.literal.eq_ignore_ascii_case("DROP") {
                        self.add_error(format!(
                            "expected DROP DEFAULT or DROP CHECK after ALTER COLUMN {} at {}",
                            col_name, self.cur_token.position
                        ));
                        return None;
                    }
                    self.next_token();
                    let operation = match self.cur_token.literal.to_uppercase().as_str() {
                        "DEFAULT" => AlterTableOperation::DropColumnDefault,
                        "CHECK" => AlterTableOperation::DropColumnCheck,
                        _ => {
                            self.add_error(format!(
                                "expected DEFAULT or CHECK after DROP at {}",
                                self.cur_token.position
                            ));
                            return None;
                        }
                    };
                    (operation, None, Some(col_name), None, None)
                }
                "AUTO_INCREMENT" | "AUTOINCREMENT" => {
                    if self.peek_token_is_operator("=") {
                        self.next_token();
                    }
                    if self.peek_token.token_type != TokenType::Integer {
                        self.add_error(format!(
                            "expected a positive integer after AUTO_INCREMENT at {}",
                            self.peek_token.position
                        ));
                        return None;
                    }
                    self.next_token();
                    let next = match self.cur_token.literal.parse::<i64>() {
                        Ok(next) if next > 0 => next,
                        _ => {
                            self.add_error(format!(
                                "AUTO_INCREMENT must be between 1 and {}, got {}",
                                i64::MAX,
                                self.cur_token.literal
                            ));
                            return None;
                        }
                    };
                    (
                        AlterTableOperation::AutoIncrement(next),
                        None,
                        None,
                        None,
                        None,
                    )
                }
                _ => {
                    self.add_error(format!(
                        "expected ADD, DROP, RENAME, MODIFY, ALTER COLUMN, CLUSTER BY or AUTO_INCREMENT at {}",
                        self.cur_token.position
                    ));
                    return None;
                }
            };

        Some(AlterTableStatement {
            token,
            table_name,
            operation,
            column_def,
            column_name,
            new_column_name,
            new_table_name,
            cluster_by,
        })
    }

    /// Parse a BEGIN statement
    fn parse_begin_statement(&mut self) -> Option<BeginStatement> {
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
    fn parse_commit_statement(&mut self) -> Option<CommitStatement> {
        let token = self.cur_token.clone();

        // Check for optional TRANSACTION keyword
        if self.peek_token_is_keyword(Keyword::Transaction) {
            self.next_token();
        }

        Some(CommitStatement { token })
    }

    /// Parse a ROLLBACK statement
    fn parse_rollback_statement(&mut self) -> Option<RollbackStatement> {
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
    fn parse_savepoint_statement(&mut self) -> Option<SavepointStatement> {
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
    fn parse_release_savepoint_statement(&mut self) -> Option<ReleaseSavepointStatement> {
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
    fn parse_set_statement(&mut self) -> Option<SetStatement> {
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
    fn parse_pragma_statement(&mut self) -> Option<PragmaStatement> {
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
    fn parse_show_statement(&mut self) -> Option<Statement> {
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
    fn parse_describe_statement(&mut self) -> Option<DescribeStatement> {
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
    fn parse_explain_statement(&mut self) -> Option<ExplainStatement> {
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
    fn parse_analyze_statement(&mut self) -> Option<AnalyzeStatement> {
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
    fn parse_expression_statement(&mut self) -> Option<ExpressionStatement> {
        let token = self.cur_token.clone();
        let expression = self.parse_expression(Precedence::Lowest)?;

        Some(ExpressionStatement { token, expression })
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

    /// Parse a COPY statement
    /// COPY table [(columns)] FROM 'file_path' [WITH (FORMAT CSV|JSON [, HEADER true|false] [, DELIMITER 'c'] [, NULL 'str'])]
    fn parse_copy_statement(&mut self) -> Option<CopyStatement> {
        let token = self.cur_token.clone();

        // Parse table name
        self.next_token();
        if !self.cur_token_is(TokenType::Identifier) && !self.cur_token_is(TokenType::Keyword) {
            self.add_error(format!(
                "expected table name after COPY, got {:?} at {}",
                self.cur_token.token_type, self.cur_token.position
            ));
            return None;
        }
        let table_name = Identifier::new(self.cur_token.clone(), self.cur_token.literal.clone());

        // Parse optional column list
        let mut columns = Vec::new();
        if self.peek_token_is_punctuator("(") {
            self.next_token(); // consume (
            columns = self.parse_identifier_list();
            if !self.expect_peek(TokenType::Punctuator) || self.cur_token.literal != ")" {
                self.add_error(format!("expected ')' at {}", self.cur_token.position));
                return None;
            }
            if self.written_twice(columns.iter().map(|c| c.value.as_str())) {
                return None;
            }
        }

        // Expect FROM keyword
        if !self.expect_keyword(Keyword::From) {
            return None;
        }

        // Parse file path (string literal)
        self.next_token();
        if !self.cur_token_is(TokenType::String) {
            self.add_error(format!(
                "expected file path string after FROM, got {:?} at {}",
                self.cur_token.token_type, self.cur_token.position
            ));
            return None;
        }
        let file_path = {
            let lit = &self.cur_token.literal;
            if lit.len() >= 2
                && (lit.starts_with('\'') || lit.starts_with('"'))
                && lit.ends_with(lit.chars().next().unwrap())
            {
                lit[1..lit.len() - 1].to_string()
            } else {
                lit.to_string()
            }
        };

        // Default options
        let mut format = None;
        let mut header = true;
        let mut delimiter = b',';
        let mut null_string = None;

        // Parse optional WITH (options)
        if self.peek_token_is_keyword(Keyword::With) {
            self.next_token(); // consume WITH

            if !self.peek_token_is_punctuator("(") {
                self.add_error(format!(
                    "expected '(' after WITH at {}",
                    self.peek_token.position
                ));
                return None;
            }
            self.next_token(); // consume (

            // Parse key-value options
            loop {
                self.next_token();
                if self.cur_token_is(TokenType::Punctuator) && self.cur_token.literal == ")" {
                    break;
                }

                let key = self.cur_token.literal.to_uppercase();
                match key.as_str() {
                    "FORMAT" => {
                        self.next_token();
                        let fmt_str = self.cur_token.literal.to_uppercase();
                        match fmt_str.as_str() {
                            "CSV" => format = Some(CopyFormat::Csv),
                            "JSON" => format = Some(CopyFormat::Json),
                            _ => {
                                self.add_error(format!(
                                    "unsupported COPY format '{}', expected CSV or JSON",
                                    fmt_str
                                ));
                                return None;
                            }
                        }
                    }
                    "HEADER" => {
                        self.next_token();
                        let val = self.cur_token.literal.to_uppercase();
                        header = val == "TRUE" || val == "ON" || val == "1";
                    }
                    "DELIMITER" => {
                        self.next_token();
                        let delim_str = &self.cur_token.literal;
                        // Strip quotes if present
                        let raw = if delim_str.len() >= 2
                            && (delim_str.starts_with('\'') || delim_str.starts_with('"'))
                        {
                            &delim_str[1..delim_str.len() - 1]
                        } else {
                            delim_str.as_str()
                        };
                        if raw.len() != 1 {
                            self.add_error(format!(
                                "DELIMITER must be a single character, got '{}'",
                                raw
                            ));
                            return None;
                        }
                        delimiter = raw.as_bytes()[0];
                    }
                    "NULL" => {
                        self.next_token();
                        let ns = &self.cur_token.literal;
                        null_string = Some(
                            if ns.len() >= 2
                                && (ns.starts_with('\'') || ns.starts_with('"'))
                                && ns.ends_with(ns.chars().next().unwrap())
                            {
                                ns[1..ns.len() - 1].to_string()
                            } else {
                                ns.to_string()
                            },
                        );
                    }
                    _ => {
                        self.add_error(format!("unknown COPY option '{}'", key));
                        return None;
                    }
                }

                // Expect comma or closing paren
                if self.peek_token_is_punctuator(",") {
                    self.next_token(); // consume comma
                } else if self.peek_token_is_punctuator(")") {
                    self.next_token(); // consume )
                    break;
                } else if !self.peek_token_is(TokenType::Eof) {
                    self.add_error(format!(
                        "expected ',' or ')' after COPY option, got {:?} at {}",
                        self.peek_token.token_type, self.peek_token.position
                    ));
                    return None;
                }
            }
        }

        // FORMAT is required
        let format = match format {
            Some(f) => f,
            None => {
                // Default to CSV if no WITH clause
                CopyFormat::Csv
            }
        };

        Some(CopyStatement {
            token,
            table_name,
            columns,
            file_path,
            format,
            header,
            delimiter,
            null_string,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_stmt(input: &str) -> Option<Statement> {
        let mut parser = Parser::new(input);
        parser.parse_statement()
    }

    #[test]
    fn test_parse_simple_select() {
        let stmt = parse_stmt("SELECT * FROM users").unwrap();
        match stmt {
            Statement::Select(select) => {
                assert_eq!(select.columns.len(), 1);
                assert!(matches!(select.columns[0], Expression::Star(_)));
            }
            _ => panic!("expected SelectStatement"),
        }
    }

    #[test]
    fn test_parse_select_with_where() {
        let stmt = parse_stmt("SELECT id, name FROM users WHERE id = 1").unwrap();
        match stmt {
            Statement::Select(select) => {
                assert_eq!(select.columns.len(), 2);
                assert!(select.where_clause.is_some());
            }
            _ => panic!("expected SelectStatement"),
        }
    }

    #[test]
    fn test_parse_count_star_with_filter_in_select() {
        let stmt = parse_stmt("SELECT COUNT(*) FILTER (WHERE category = 'Z') FROM data").unwrap();
        match stmt {
            Statement::Select(select) => {
                assert_eq!(select.columns.len(), 1);
                match &select.columns[0] {
                    Expression::FunctionCall(fc) => {
                        assert_eq!(fc.function.to_uppercase(), "COUNT");
                        assert!(
                            fc.filter.is_some(),
                            "FILTER clause should be parsed for COUNT(*) in SELECT"
                        );
                    }
                    _ => panic!("expected FunctionCall for COUNT(*)"),
                }
            }
            _ => panic!("expected SelectStatement"),
        }
    }

    #[test]
    fn test_parse_select_with_join() {
        let stmt =
            parse_stmt("SELECT u.id FROM users u LEFT JOIN orders o ON u.id = o.user_id").unwrap();
        match stmt {
            Statement::Select(select) => {
                assert!(select.table_expr.is_some());
                match select.table_expr.as_ref().unwrap().as_ref() {
                    Expression::JoinSource(_) => {}
                    _ => panic!("expected JoinSource"),
                }
            }
            _ => panic!("expected SelectStatement"),
        }
    }

    #[test]
    fn test_parse_insert() {
        let stmt = parse_stmt("INSERT INTO users (id, name) VALUES (1, 'Alice')").unwrap();
        match stmt {
            Statement::Insert(insert) => {
                assert_eq!(insert.table_name.value, "users");
                assert_eq!(insert.columns.len(), 2);
                assert_eq!(insert.values.len(), 1);
            }
            _ => panic!("expected InsertStatement"),
        }
    }

    #[test]
    fn test_parse_update() {
        let stmt = parse_stmt("UPDATE users SET name = 'Bob' WHERE id = 1").unwrap();
        match stmt {
            Statement::Update(update) => {
                assert_eq!(update.table_name.value, "users");
                assert_eq!(update.updates.len(), 1);
                assert!(update.where_clause.is_some());
            }
            _ => panic!("expected UpdateStatement"),
        }
    }

    #[test]
    fn test_parse_delete() {
        let stmt = parse_stmt("DELETE FROM users WHERE id = 1").unwrap();
        match stmt {
            Statement::Delete(delete) => {
                assert_eq!(delete.table_name.value, "users");
                assert!(delete.where_clause.is_some());
            }
            _ => panic!("expected DeleteStatement"),
        }
    }

    #[test]
    fn test_parse_create_table() {
        let stmt =
            parse_stmt("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT NOT NULL)").unwrap();
        match stmt {
            Statement::CreateTable(create) => {
                assert_eq!(create.table_name.value, "users");
                assert_eq!(create.columns.len(), 2);
            }
            _ => panic!("expected CreateTableStatement"),
        }
    }

    #[test]
    fn test_parse_drop_table() {
        let stmt = parse_stmt("DROP TABLE IF EXISTS users").unwrap();
        match stmt {
            Statement::DropTable(drop) => {
                assert_eq!(drop.table_name.value, "users");
                assert!(drop.if_exists);
            }
            _ => panic!("expected DropTableStatement"),
        }
    }

    #[test]
    fn test_parse_begin_commit() {
        let stmt = parse_stmt("BEGIN TRANSACTION").unwrap();
        match stmt {
            Statement::Begin(_) => {}
            _ => panic!("expected BeginStatement"),
        }

        let stmt = parse_stmt("COMMIT").unwrap();
        match stmt {
            Statement::Commit(_) => {}
            _ => panic!("expected CommitStatement"),
        }
    }

    #[test]
    fn test_parse_with_cte() {
        let stmt = parse_stmt("WITH temp AS (SELECT * FROM users) SELECT * FROM temp").unwrap();
        match stmt {
            Statement::Select(select) => {
                assert!(select.with.is_some());
                let with = select.with.as_ref().unwrap();
                assert_eq!(with.ctes.len(), 1);
                assert_eq!(with.ctes[0].name.value, "temp");
            }
            _ => panic!("expected SelectStatement"),
        }
    }

    #[test]
    fn test_parse_fetch_first() {
        // FETCH FIRST n ROWS ONLY
        let stmt = parse_stmt("SELECT * FROM users FETCH FIRST 10 ROWS ONLY").unwrap();
        match stmt {
            Statement::Select(select) => {
                assert!(select.limit.is_some());
            }
            _ => panic!("expected SelectStatement"),
        }

        // FETCH FIRST n ROW ONLY (singular)
        let stmt = parse_stmt("SELECT * FROM users FETCH FIRST 1 ROW ONLY").unwrap();
        match stmt {
            Statement::Select(select) => {
                assert!(select.limit.is_some());
            }
            _ => panic!("expected SelectStatement"),
        }

        // FETCH NEXT n ROWS ONLY
        let stmt = parse_stmt("SELECT * FROM users FETCH NEXT 5 ROWS ONLY").unwrap();
        match stmt {
            Statement::Select(select) => {
                assert!(select.limit.is_some());
            }
            _ => panic!("expected SelectStatement"),
        }

        // OFFSET with FETCH
        let stmt =
            parse_stmt("SELECT * FROM users OFFSET 10 ROWS FETCH FIRST 5 ROWS ONLY").unwrap();
        match stmt {
            Statement::Select(select) => {
                assert!(select.limit.is_some());
                assert!(select.offset.is_some());
            }
            _ => panic!("expected SelectStatement"),
        }
    }

    #[test]
    fn a_set_operation_prints_as_text_that_parses_to_the_same_statement() {
        let select = |sql: &str| match parse_stmt(sql) {
            Some(Statement::Select(select)) => select,
            other => panic!("{sql} parsed as {other:?}"),
        };
        let shape = |s: &SelectStatement| {
            let operations: Vec<_> = s
                .set_operations
                .iter()
                .map(|op| op.operation.clone())
                .collect();
            (
                operations,
                s.order_by.len(),
                s.limit.is_some(),
                s.offset.is_some(),
            )
        };
        for sql in [
            "SELECT a FROM t UNION SELECT x FROM u ORDER BY 1",
            "SELECT a FROM t UNION ALL SELECT x FROM u ORDER BY 1 DESC LIMIT 2",
            "SELECT a FROM t INTERSECT SELECT x FROM u LIMIT 2 OFFSET 1",
            "SELECT a FROM t EXCEPT SELECT x FROM u OFFSET 1",
            "SELECT a FROM t UNION SELECT x FROM u FETCH FIRST 2 ROWS ONLY",
            "SELECT a FROM t UNION SELECT x FROM u INTERSECT SELECT a FROM t ORDER BY 1 LIMIT 3",
            "SELECT a FROM t INTERSECT SELECT x FROM u EXCEPT SELECT a FROM t ORDER BY a",
            "WITH c AS (SELECT a FROM t) SELECT a FROM c UNION SELECT x FROM u ORDER BY 1",
            "SELECT * FROM (SELECT a FROM t UNION SELECT x FROM u ORDER BY 1 LIMIT 2) AS s",
        ] {
            let first = select(sql);
            let printed = first.to_string();
            let again = select(&printed);
            assert_eq!(again.to_string(), printed, "{sql}");
            assert_eq!(shape(&again), shape(&first), "{sql} printed as {printed}");
        }
    }
}
