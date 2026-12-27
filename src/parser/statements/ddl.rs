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

use crate::common::SmartString;
use crate::core::ForeignKeyAction;
use crate::parser::ast::*;
use crate::parser::parser::Parser;
use crate::parser::precedence::Precedence;
use crate::parser::token::{Keyword, TokenType};

impl Parser<'_> {
    /// Parse a CREATE statement
    pub(super) fn parse_create_statement(&mut self) -> Option<Statement> {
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
        let versioned = self.parse_with_system_versioning()?;
        if self.peek_token_is_keyword(Keyword::As) {
            self.next_token(); // consume AS
            if !self.expect_keyword(Keyword::Select) {
                return None;
            }
            let select_stmt = self.parse_select_statement()?;
            // The table a SELECT makes has no key a history is kept by
            if versioned || self.parse_with_system_versioning()? {
                self.add_error(format!(
                    "CREATE TABLE ... AS SELECT takes no WITH SYSTEM VERSIONING at {}; create \
                     the table WITH SYSTEM VERSIONING first, then INSERT INTO it the SELECT",
                    self.cur_token.position
                ));
                return None;
            }
            return Some(CreateTableStatement {
                token,
                table_name,
                if_not_exists,
                columns: Vec::new(),
                table_constraints: Vec::new(),
                as_select: Some(Box::new(select_stmt)),
                cluster_by: Vec::new(),
                system_versioning: false,
            });
        }

        if versioned {
            self.add_error(format!(
                "WITH SYSTEM VERSIONING follows the column list, at {}",
                self.cur_token.position
            ));
            return None;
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
        let system_versioning = self.parse_with_system_versioning()?;

        Some(CreateTableStatement {
            token,
            table_name,
            if_not_exists,
            columns,
            table_constraints,
            as_select: None,
            cluster_by,
            system_versioning,
        })
    }

    /// Parses an optional WITH SYSTEM VERSIONING, whether it is there; None
    /// is an error. SYSTEM and VERSIONING are not reserved words
    fn parse_with_system_versioning(&mut self) -> Option<bool> {
        if !self.peek_token_is_keyword(Keyword::With) {
            return Some(false);
        }
        self.next_token();
        for word in ["SYSTEM", "VERSIONING"] {
            if !self.peek_token.literal.eq_ignore_ascii_case(word) {
                self.add_error(format!("expected {word} at {}", self.peek_token.position));
                return None;
            }
            self.next_token();
        }
        Some(true)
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
    pub(super) fn parse_drop_statement(&mut self) -> Option<Statement> {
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

    /// Whether the current word is SYSTEM and VERSIONING follows it; alone,
    /// SYSTEM names a column
    fn at_system_versioning(&self) -> bool {
        self.cur_token.literal.eq_ignore_ascii_case("SYSTEM")
            && self.peek_token.literal.eq_ignore_ascii_case("VERSIONING")
    }

    /// Parse an ALTER statement
    pub(super) fn parse_alter_statement(&mut self) -> Option<AlterTableStatement> {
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
                    let column_keyword = self.peek_token_is_keyword(Keyword::Column);
                    if column_keyword {
                        self.next_token();
                    }
                    self.next_token();
                    if !column_keyword && self.at_system_versioning() {
                        self.next_token();
                        (
                            AlterTableOperation::AddSystemVersioning,
                            None,
                            None,
                            None,
                            None,
                        )
                    } else {
                        let col_def = self.parse_column_definition()?;
                        (
                            AlterTableOperation::AddColumn,
                            Some(col_def),
                            None,
                            None,
                            None,
                        )
                    }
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
                    } else if !column_keyword && self.at_system_versioning() {
                        self.next_token();
                        (
                            AlterTableOperation::DropSystemVersioning,
                            None,
                            None,
                            None,
                            None,
                        )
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
}
