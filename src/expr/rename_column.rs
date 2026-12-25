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

//! A schema's column rename, which rewrites the CHECK texts that read it

use crate::core::{Error, Result, Schema};

impl Schema {
    /// Rename a column
    pub fn rename_column(&mut self, old_name: &str, new_name: impl Into<String>) -> Result<()> {
        let new_name = new_name.into();

        // Check new name doesn't exist
        if self.has_column(&new_name) {
            return Err(Error::DuplicateColumn);
        }

        let idx = self
            .get_column_index(old_name)
            .ok_or_else(|| Error::ColumnNotFound(old_name.to_string()))?;

        // Every CHECK reads the row by name: each name bound to the column
        // follows it, and every name must bind as before once renamed
        use crate::expr::compiler::CompileContext;
        use crate::parser::expr_key::ExprKey;
        let before: Vec<String> = self.columns.iter().map(|c| c.name.clone()).collect();
        let mut after = before.clone();
        after[idx] = new_name.clone();
        let (old_binding, new_binding) = (
            CompileContext::with_global_registry(&before),
            CompileContext::with_global_registry(&after),
        );
        let bound = |binding: &CompileContext, expr: &crate::parser::ast::Expression| {
            let mut columns = Vec::new();
            crate::parser::reads::visit_column_refs(expr, &mut |e| {
                columns.push(binding.reference(e).and_then(|r| r.row_column()));
            });
            columns
        };
        let renamed = |text: &String| -> Result<Option<String>> {
            let parse = crate::parser::parse_stored_expression;
            let mut expr = parse(text, "CHECK", &self.table_name)?;
            let reads = bound(&old_binding, &expr);
            let binds = |e: &crate::parser::ast::Expression| {
                old_binding.reference(e).and_then(|r| r.row_column()) == Some(idx as u16)
            };
            expr.rename_references(&binds, &new_name);
            let rewritten = expr.to_string();
            // The stored text must read back as the same tree, binding as before
            let same = parse(&rewritten, "CHECK", &self.table_name).is_ok_and(|reread| {
                ExprKey::of(&reread) == ExprKey::of(&expr) && bound(&new_binding, &reread) == reads
            });
            if !same {
                return Err(Error::invalid_argument(format!(
                    "cannot rename {old_name} to {new_name}: the CHECK {text} would not read back as written"
                )));
            }
            Ok((rewritten != *text).then_some(rewritten))
        };
        let columns = self
            .columns
            .iter()
            .map(|c| c.check_expr.as_ref().map(renamed).transpose())
            .collect::<Result<Vec<_>>>()?;
        let table = self
            .table_checks
            .iter()
            .map(&renamed)
            .collect::<Result<Vec<_>>>()?;
        for (column, check) in self.columns.iter_mut().zip(columns) {
            if let Some(check) = check.flatten() {
                column.check_expr = Some(check);
            }
        }
        for (stored, check) in self.table_checks.iter_mut().zip(table) {
            if let Some(check) = check {
                *stored = check;
            }
        }

        self.columns[idx].name_lower = new_name.to_lowercase();
        for fk in self
            .foreign_keys
            .iter_mut()
            .filter(|fk| fk.column_index == idx)
        {
            fk.column_name = self.columns[idx].name_lower.clone();
        }
        self.columns[idx].name = new_name;
        self.mark_updated();
        self.rebuild_caches();
        Ok(())
    }
}
