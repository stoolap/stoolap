// Copyright 2026 Stoolap Contributors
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

use crate::common::deadline::{Deadline, DeadlineSite};
use crate::common::CompactArc;
use crate::core::{Result, Row};
use crate::executor::context::ExecutionContext;
use crate::executor::expression::RowFilter;
use crate::executor::operator::{Operator, QueryResultOperator, RowRef};
use crate::executor::result::FilteredResult;
use crate::expr::vm::ExprVM;
use crate::storage::traits::QueryResult;

use super::{Bound, PreparedRunner};

/// Rows of one join side, either independent of the join or asking its run
/// a WHERE test before handing each row on to the join
pub(crate) enum SideRows<'a> {
    Plain(Box<dyn QueryResult>),
    Filtered(Box<FilteredSide<'a>>),
}

impl<'a> SideRows<'a> {
    pub(super) fn filtered(
        input: Box<dyn QueryResult>,
        run: &'a PreparedRunner<'a>,
        bound: Bound,
        ctx: &ExecutionContext,
    ) -> Self {
        if !bound.asks_the_run() && run.failed_slots.is_none() {
            let mut filter = RowFilter::from_program(bound.program).with_context(ctx);
            if run.base.len() > ctx.params().len() {
                filter = filter.with_params(CompactArc::new(run.base.clone()));
            }
            return Self::Plain(Box::new(FilteredResult::from_filter(input, filter)));
        }
        Self::Filtered(Box::new(FilteredSide {
            input,
            run,
            bound,
            vm: ExprVM::new(),
            deadline: ctx.deadline_of_call(),
        }))
    }

    pub(crate) fn columns(&self) -> &[String] {
        match self {
            Self::Plain(rows) => rows.columns(),
            Self::Filtered(rows) => rows.input.columns(),
        }
    }

    pub(crate) fn estimated_count(&self) -> Option<usize> {
        match self {
            Self::Plain(rows) => rows.estimated_count(),
            Self::Filtered(_) => None,
        }
    }

    pub(crate) fn next_row(&mut self) -> Result<Option<Row>> {
        match self {
            Self::Plain(rows) => match rows.next() {
                true => Ok(Some(rows.take_row())),
                false => rows.last_error().map_or(Ok(None), Err),
            },
            Self::Filtered(rows) => rows.next_row(),
        }
    }

    pub(crate) fn operator(self, width: usize) -> Box<dyn Operator + 'a> {
        match self {
            Self::Plain(rows) => Box::new(QueryResultOperator::new(rows, width)),
            Self::Filtered(rows) => {
                debug_assert_eq!(rows.width(), width);
                rows
            }
        }
    }
}

pub(crate) struct FilteredSide<'a> {
    input: Box<dyn QueryResult>,
    run: &'a PreparedRunner<'a>,
    bound: Bound,
    vm: ExprVM,
    deadline: Deadline,
}

impl FilteredSide<'_> {
    pub(crate) fn next_row(&mut self) -> Result<Option<Row>> {
        while self.input.next() {
            self.deadline.charge(DeadlineSite::Scan, 1)?;
            if self
                .run
                .bound_matches(&mut self.vm, &mut self.bound, self.input.row())?
            {
                return Ok(Some(self.input.take_row()));
            }
        }
        if let Some(error) = self.input.last_error() {
            return Err(error);
        }
        self.deadline.check()?;
        Ok(None)
    }
}

impl Operator for FilteredSide<'_> {
    fn open(&mut self) -> Result<()> {
        Ok(())
    }

    fn next(&mut self) -> Result<Option<RowRef>> {
        self.next_row().map(|row| row.map(RowRef::Owned))
    }

    fn close(&mut self) -> Result<()> {
        self.input.close()
    }

    fn width(&self) -> usize {
        self.input.columns().len()
    }
}
