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

//! A comparison of arithmetic over columns of one row, such as `c * a > 100`,
//! run by the program and the VM the statement's own path compiles it to

use std::any::Any;
use std::cell::RefCell;
use std::sync::Arc;

use super::{find_column_index, resolve_alias, Expression};
use crate::common::{KeyMap, SmartString};
use crate::core::condition::condition_truth;
use crate::core::{Error, Result, Row, Schema, Value};
use crate::executor::expression::{ArgumentProgram, ArgumentRun};

thread_local! {
    /// The VM and row a thread runs computed conditions with
    static RUN: RefCell<ArgumentRun> = RefCell::new(ArgumentRun::default());
}

/// A condition over `names`, the columns its program reads in order
#[derive(Debug, Clone)]
pub struct ComputedConditionExpr {
    program: Arc<ArgumentProgram>,
    names: Vec<SmartString>,
    /// The columns' places in the row, once prepared
    indices: Option<Vec<usize>>,
}

impl ComputedConditionExpr {
    pub fn new(program: Arc<ArgumentProgram>, names: Vec<SmartString>) -> Self {
        Self {
            program,
            names,
            indices: None,
        }
    }

    /// The columns the program reads, in the order of its cells
    pub fn names(&self) -> &[SmartString] {
        &self.names
    }

    /// The condition's value over `cells`, one per column it reads in
    /// order: true, false, or None when it is UNKNOWN
    pub fn answer_cells<'c>(
        &self,
        cells: impl IntoIterator<Item = &'c Value>,
    ) -> Result<Option<bool>> {
        // A program calling a function that runs a condition again on this
        // thread gets a fresh run
        let value = RUN.with(|run| match run.try_borrow_mut() {
            Ok(mut run) => run.evaluate_cells(&self.program, cells),
            Err(_) => ArgumentRun::default().evaluate_cells(&self.program, cells),
        })?;
        Ok(condition_truth(&value)?)
    }

    /// The answer for `row`: None when it is UNKNOWN
    pub(crate) fn truth(&self, row: &Row) -> Result<Option<bool>> {
        let Some(indices) = &self.indices else {
            return Err(Error::internal(
                "computed condition read before its columns",
            ));
        };
        if indices.iter().any(|&at| row.get(at).is_none()) {
            return Ok(None);
        }
        self.answer_cells(indices.iter().filter_map(|&at| row.get(at)))
    }
}

impl Expression for ComputedConditionExpr {
    fn evaluate(&self, row: &Row) -> Result<bool> {
        Ok(self.truth(row)?.unwrap_or(false))
    }

    fn evaluate_fast(&self, row: &Row) -> bool {
        self.truth(row).ok().flatten().unwrap_or(false)
    }

    fn can_fail(&self) -> bool {
        true
    }

    fn with_aliases(&self, aliases: &KeyMap<String, String>) -> Box<dyn Expression> {
        let names = (self.names.iter())
            .map(|name| SmartString::from(resolve_alias(name, aliases)))
            .collect();
        Box::new(Self::new(Arc::clone(&self.program), names))
    }

    fn prepare_for_schema(&mut self, schema: &Schema) {
        if self.indices.is_none() {
            self.indices = (self.names.iter())
                .map(|name| find_column_index(schema, name))
                .collect();
        }
    }

    fn is_prepared(&self) -> bool {
        self.indices.is_some()
    }

    fn collect_column_indices(&self, out: &mut Vec<usize>) -> bool {
        match &self.indices {
            Some(indices) => {
                out.extend(indices);
                true
            }
            None => false,
        }
    }

    fn computed_condition(&self) -> Option<&ComputedConditionExpr> {
        Some(self)
    }

    fn clone_box(&self) -> Box<dyn Expression> {
        Box::new(self.clone())
    }

    fn is_unknown_due_to_null(&self, row: &Row) -> bool {
        matches!(self.truth(row), Ok(None))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{DataType, SchemaBuilder};
    use crate::parser::ast::Statement;

    /// A condition asked while this thread's run is taken, as by a function
    /// its program calls, answers with a fresh run
    #[test]
    fn a_condition_asked_inside_another_s_run_answers() {
        let schema = SchemaBuilder::new("t")
            .add_primary_key("id", DataType::Integer)
            .add("a", DataType::Integer)
            .add("b", DataType::Integer)
            .build();
        let Ok(mut statements) = crate::parser::parse_sql("SELECT 1 FROM t WHERE a * b > 6") else {
            panic!("parses");
        };
        let Some(Statement::Select(select)) = statements.pop() else {
            panic!("a SELECT");
        };
        let filter = select.where_clause.expect("a WHERE");
        let (pushed, _) =
            crate::executor::pushdown::try_pushdown_computed(&filter, &schema, None, None);
        let pushed = pushed.expect("pushed");
        let condition = pushed.computed_condition().expect("computed");
        let cells = [Value::integer(2), Value::integer(4)];
        let answer = RUN.with(|run| {
            let _taken = run.borrow_mut();
            condition.answer_cells(&cells)
        });
        assert_eq!(answer.ok(), Some(Some(true)));
    }
}
