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

//! Shared utility functions for the executor module.
//!
//! This module provides common utilities used across the executor:
//! - Token creation for internal AST construction
//! - Value-to-Expression conversion
//! - Row combination for JOIN operations
//! - Value hashing and comparison
//! - Column index map building

mod columns;
mod form;
mod join;
mod syntax;
#[cfg(test)]
mod tests;
mod values;

pub(crate) use crate::common::names::{eq_folded, eq_names};
pub use crate::expr::calls::derived_aggregate_column_name;
pub(crate) use crate::expr::calls::modifier_outside_aggregate;
pub use crate::expr::constant::{
    extract_literal_value, string_literal_value, string_to_datatype, value_to_expression,
};
pub use crate::parser::comparison::{expressions_equivalent, flip_operator, infix_to_operator};
pub use crate::parser::order_keys::order_by_names_an_alias;
pub use crate::parser::reads::{expression_contains_aggregate, is_aggregate_function};
pub(crate) use crate::parser::reads::{visit_column_refs, visit_column_refs_outside};
pub use crate::parser::text::{
    dummy_token, expression_to_string, item_spelled_name, qualified, split_qualified, QUALIFIER_SEP,
};

use super::{expression, Executor};
pub use columns::{
    bare_name, build_column_index_map, column_name_of, extract_base_column_name,
    extract_column_name, extract_column_name_with_qualifier, find_column_index, find_sole_column,
    shown_name,
};
pub(crate) use columns::{
    by_qualifier, eq_folded_qualified, for_each_qualified_star_column, needed_columns,
    qualified_index, qualified_key_index,
};
pub(crate) use form::{statement_form_error, where_without_aggregates};
pub use join::{
    column_kinds, compute_join_projection, extract_join_keys_and_residual,
    extract_join_keys_and_residual_keeping, key_kinds, substitute_filter_column,
    JoinProjectionIndices,
};
pub(crate) use join::{
    index_join_residual, join_keys, may_key_on_expressions, probes_by_equality, takes_join_key,
    KeyPair,
};
pub use syntax::{
    add_table_qualifier, collect_table_qualifiers, collect_unqualified_columns,
    combine_predicates_with_and, expression_has_parameters, extract_and_conditions,
    flatten_and_predicates, function_call_to_string, get_table_alias_from_expr, item_name,
    named_as_written, strip_table_qualifier,
};
pub(crate) use syntax::{expr_names_rowid, names_rowid, qualified_reference, rowids_respelled};
#[cfg(test)]
pub use values::compare_values;
pub(crate) use values::default_read;
pub use values::{hash_row, parse_vector_dimension, rows_equal, values_equal};
