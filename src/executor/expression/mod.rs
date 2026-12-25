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

//! The expression layer's programs run with a statement's parameters and
//! transaction, and the paths the layer's types had before it

mod bound_program;
mod join_filter;
mod once;
mod row_filter;

pub use crate::expr::argument::{ArgumentProgram, ArgumentRun, ExpressionBatch};
pub(crate) use crate::expr::compiler::literal_value;
pub(crate) use crate::expr::compiler::parameter_slot;
pub(crate) use crate::expr::compiler::Reference;
pub use crate::expr::compiler::{CompileContext, CompileError, ExprCompiler};
pub(crate) use crate::expr::once::{compile_once, held_once, held_or_compile, HeldOnce};
pub(crate) use crate::expr::ops::more_than_one_row;
pub use crate::expr::ops::{CompareOp, Op, QuantifiedMembers, RowComparison, RowMembers, RowTest};
pub(crate) use crate::expr::program::known_params;
pub use crate::expr::program::{Program, SharedProgram};
pub(crate) use crate::expr::vm::{concat_values, run_params};
pub use crate::expr::vm::{ExecuteContext, ExprVM, SubqueryExecutor};
pub(crate) use join_filter::pair_passes;
pub use join_filter::JoinFilter;
pub(crate) use once::{
    evaluate_once, evaluate_once_in, execute_context, execute_once,
    try_eval_constant_expr_with_context,
};
pub use row_filter::RowFilter;
