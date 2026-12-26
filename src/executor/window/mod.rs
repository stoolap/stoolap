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

//! Window Function Execution
//!
//! This module implements window function execution for SQL queries.
//!
//! Supports:
//! - ROW_NUMBER() - Sequential row numbering
//! - RANK() - Ranking with gaps
//! - DENSE_RANK() - Ranking without gaps
//! - NTILE(n) - Divides rows into n groups
//! - LEAD(col, offset, default) - Access next row's value
//! - LAG(col, offset, default) - Access previous row's value
//!
//! Window clauses:
//! - OVER () - Entire result set as one partition
//! - OVER (PARTITION BY col) - Partition by column values
//! - OVER (ORDER BY col) - Order within partition

mod aggregate;
mod arguments;
mod compute;
mod frame;
mod order;
mod partition;
mod plan;
mod programs;
mod run;
#[cfg(test)]
mod tests;

use crate::common::KeyMap;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use smallvec::SmallVec;
use std::cmp::Ordering;
use std::sync::{Arc, OnceLock};

use crate::common::deadline::DeadlineSite;
use crate::common::{CompactVec, SmartString, StringMap};
use crate::core::integer::integer_from;
use crate::core::row_vec::RowVec;
use crate::core::value::NULL_VALUE;
use crate::core::ROWID_SLOT;
use crate::core::{condition_truth, Error, Result, Row, Value};

use crate::expr::subquery::has_subqueries;
use crate::functions::registry::{global_registry, FunctionRegistry};
use crate::functions::{Volatility, WindowFunction};
use crate::parser::ast::*;
use crate::storage::traits::{QueryResult, Table};

use super::aggregation::{aggregate_extra_args, compile_over_slots, run_context, slot_params};
use super::context::ExecutionContext;
use super::expression::{evaluate_once, execute_once};
use super::query::{
    bound_sort_inputs, order_by_inputs, refuse_ambiguous_inputs, ColumnSource, OutputLayout,
};
use super::result::ColumnarResult;
use super::utils::{
    build_column_index_map, for_each_qualified_star_column, get_table_alias_from_expr, item_name,
    qualified_index,
};
use super::volatility::{expression_volatility, read_once, FRAME_OFFSET};
use super::{aggregation, query, row_count, volatility, Executor};
use crate::expr::calls::derived_aggregate_column_name;
use crate::expr::compiler::literal_value;
use crate::expr::once::{held_once, held_or_compile, HeldOnce};
use crate::expr::program::{Program, SharedProgram};
use crate::expr::vm::{ExprVM, SubqueryExecutor};
use crate::parser::expr_key::ExprKey;
use crate::parser::text::qualified;
use crate::storage::traits::result::ExecutorResult;
use arguments::{count_argument, window_count, ArgPrograms, CallArgs, ConstArg, ValueInput};
use frame::{Frame, PartitionFrames};
use order::ColumnarOrderByValues;
pub(crate) use order::WindowPreSortedState;
use partition::SharedSortedPartitions;
pub(crate) use partition::WindowPreGroupedState;
pub(crate) use plan::WindowPlan;
use plan::{OrderByKey, OverClauseKey, SelectItemSource, WindowFunctionInfo};
pub(crate) use programs::HeldWindow;
use programs::{
    base_column, held_program, held_programs, row_program, HeldProgram, ItemPrograms, PlanPrograms,
    RowPrograms, WindowPrograms,
};
pub(crate) use run::{WindowOutput, WindowRows};
