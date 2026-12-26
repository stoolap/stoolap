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

//! Names, literal values and parameters

use crate::common::SmartString;
use crate::parser::token::{Position, Token, TokenType};
use std::fmt;

// ============================================================================
// Expression Types
// ============================================================================

/// Identifier (column name, table name, etc.)
#[derive(Debug, Clone, PartialEq)]
pub struct Identifier {
    pub value: SmartString,
    /// Pre-computed lowercase value for fast case-insensitive lookups
    pub value_lower: SmartString,
    pub position: Position,
    /// Whether the name was written double-quoted
    pub quoted: bool,
}

/// A column the prepared builder bound a name to: the column at `index` of
/// the row its program reads, and its name, which a message shows
#[derive(Debug, Clone, PartialEq)]
pub struct ColumnRef {
    pub index: u32,
    pub name: Identifier,
}

impl Identifier {
    /// Create a new identifier with pre-computed lowercase value.
    /// Keywords are uppercased by the lexer for parsing; when used as identifiers
    /// (column names, aliases, table names), fold to lowercase like PostgreSQL.
    #[inline]
    pub fn new(token: Token, value: impl Into<SmartString>) -> Self {
        let value = value.into();
        if token.token_type == TokenType::Keyword {
            // Keywords are uppercased by the lexer; fold to lowercase like PostgreSQL.
            // value and value_lower are identical, so avoid double lowercasing.
            let lowered = value.to_lowercase();
            Self {
                value_lower: lowered.clone(),
                value: lowered,
                position: token.position,
                quoted: token.quoted,
            }
        } else {
            let value_lower = value.to_lowercase();
            // Quoting does not change the name of the row identity
            let quoted = token.quoted && !crate::core::is_rowid_name(&value_lower);
            Self {
                value,
                value_lower,
                position: token.position,
                quoted,
            }
        }
    }
}

impl fmt::Display for Identifier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        SqlName(&self.value).fmt(f)
    }
}

/// A name as the lexer reads it back as one name: quoted, its quotes
/// doubled, when it holds a character a bare name cannot or spells a
/// keyword the parser reserves
pub struct SqlName<'a>(pub &'a str);

impl fmt::Display for SqlName<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut chars = self.0.chars();
        let bare = chars.next().is_some_and(|c| c.is_alphabetic() || c == '_')
            && chars.all(|c| c.is_alphanumeric() || c == '_' || c == '$')
            && !super::token::lookup_keyword(self.0).is_some_and(super::parser::is_reserved);
        if bare {
            f.write_str(self.0)
        } else {
            write!(f, "\"{}\"", self.0.replace('"', "\"\""))
        }
    }
}

/// A column definition's name as CREATE TABLE reads it back: a [`SqlName`],
/// quoted too when it spells a keyword that opens a table constraint there
pub struct ColumnDefinitionName<'a>(pub &'a str);

impl fmt::Display for ColumnDefinitionName<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match super::token::lookup_keyword(self.0)
            .is_some_and(super::parser::opens_table_constraint)
        {
            true => write!(f, "\"{}\"", self.0.replace('"', "\"\"")),
            false => SqlName(self.0).fmt(f),
        }
    }
}

/// Qualified identifier (table.column)
#[derive(Debug, Clone, PartialEq)]
pub struct QualifiedIdentifier {
    pub qualifier: Identifier,
    pub name: Identifier,
}

impl fmt::Display for QualifiedIdentifier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.qualifier, self.name)
    }
}

/// Integer literal
#[derive(Debug, Clone, PartialEq)]
pub struct IntegerLiteral {
    pub token: Token,
    pub value: i64,
}

impl fmt::Display for IntegerLiteral {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.value)
    }
}

/// Float literal
#[derive(Debug, Clone, PartialEq)]
pub struct FloatLiteral {
    pub token: Token,
    pub value: f64,
}

impl fmt::Display for FloatLiteral {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.token.literal)
    }
}

/// String literal
#[derive(Debug, Clone, PartialEq)]
pub struct StringLiteral {
    pub token: Token,
    pub value: SmartString,
    /// Optional type hint (DATE, TIME, JSON, etc.)
    pub type_hint: Option<SmartString>,
}

impl fmt::Display for StringLiteral {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // A typed literal is written back with its keyword, so it parses as one
        // again; the parser reads its text without backslash escapes
        match self.type_hint.as_deref() {
            Some(hint)
                if crate::core::value::TYPED_LITERAL_KEYWORDS
                    .iter()
                    .any(|keyword| hint.eq_ignore_ascii_case(keyword)) =>
            {
                write!(f, "{} ", hint)?;
                write_quoted(f, &self.value, false)
            }
            _ => write_quoted(f, &self.value, true),
        }
    }
}

/// `text` as a quoted string the parser reads back as `text`. A `decoded`
/// text, a plain literal's, has a quote and a backslash doubled; a typed
/// literal's keeps the lexer's escapes, a backslash with the character after
/// it, so only a quote of its own is doubled
pub(super) fn write_quoted(f: &mut fmt::Formatter<'_>, text: &str, decoded: bool) -> fmt::Result {
    use fmt::Write;
    f.write_char('\'')?;
    if !text.contains(['\'', '\\']) {
        f.write_str(text)?;
        return f.write_char('\'');
    }
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' if !decoded => {
                f.write_char(c)?;
                if let Some(escaped) = chars.next() {
                    f.write_char(escaped)?;
                }
            }
            '\'' | '\\' => {
                f.write_char(c)?;
                f.write_char(c)?;
            }
            c => f.write_char(c)?,
        }
    }
    f.write_char('\'')
}

/// Boolean literal
#[derive(Debug, Clone, PartialEq)]
pub struct BooleanLiteral {
    pub token: Token,
    pub value: bool,
}

impl fmt::Display for BooleanLiteral {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", if self.value { "TRUE" } else { "FALSE" })
    }
}

/// NULL literal
#[derive(Debug, Clone, PartialEq)]
pub struct NullLiteral {
    pub token: Token,
}

impl fmt::Display for NullLiteral {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "NULL")
    }
}

/// INTERVAL literal
#[derive(Debug, Clone, PartialEq)]
pub struct IntervalLiteral {
    pub token: Token,
    pub value: SmartString,
    pub quantity: i64,
    pub unit: SmartString,
}

impl fmt::Display for IntervalLiteral {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "INTERVAL '{}'", self.value)
    }
}

/// Parameter ($1, ?)
#[derive(Debug, Clone, PartialEq)]
pub struct Parameter {
    pub token: Token,
    pub name: SmartString,
    pub index: usize,
}

impl fmt::Display for Parameter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.name.is_empty() {
            write!(f, "?")
        } else {
            write!(f, "{}", self.name)
        }
    }
}
