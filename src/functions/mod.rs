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

//! SQL Function System
//!
//! This module provides the function system for Stoolap SQL, including:
//!
//! - [`AggregateFunction`] - Aggregate functions (COUNT, SUM, AVG, MIN, MAX, etc.)
//! - [`ScalarFunction`] - Scalar functions (UPPER, LOWER, ABS, ROUND, etc.)
//! - [`WindowFunction`] - Window functions (ROW_NUMBER, RANK, etc.)
//! - [`FunctionRegistry`] - Registry for function lookup and validation

pub mod aggregate;
#[cfg(any(test, feature = "test-failpoints"))]
pub(crate) mod failpoints;
pub mod registry;
pub mod scalar;
pub mod tvf;
pub mod window;

use crate::core::{Error, Result, Value};

/// Function type classification
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FunctionType {
    /// Aggregate function (operates on multiple rows)
    Aggregate,
    /// Scalar function (operates on a single row)
    Scalar,
    /// Window function (operates over a window of rows)
    Window,
}

/// Data type for function signatures
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FunctionDataType {
    /// Any type
    Any,
    /// Integer type
    Integer,
    /// Float type
    Float,
    /// String type
    String,
    /// Boolean type
    Boolean,
    /// Timestamp type
    Timestamp,
    /// Date type
    Date,
    /// Time type
    Time,
    /// DateTime type (alias for Timestamp)
    DateTime,
    /// JSON type
    Json,
    /// Unknown type
    Unknown,
}

/// Function signature information
#[derive(Debug, Clone)]
pub struct FunctionSignature {
    /// Return type
    pub return_type: FunctionDataType,
    /// Argument types
    pub argument_types: Vec<FunctionDataType>,
    /// Minimum number of arguments
    pub min_args: usize,
    /// Maximum number of arguments
    pub max_args: usize,
    /// Whether the function is variadic
    pub is_variadic: bool,
}

impl FunctionSignature {
    /// Create a new function signature
    pub fn new(
        return_type: FunctionDataType,
        argument_types: Vec<FunctionDataType>,
        min_args: usize,
        max_args: usize,
    ) -> Self {
        Self {
            return_type,
            argument_types,
            min_args,
            max_args,
            is_variadic: false,
        }
    }

    /// Create a variadic function signature
    pub fn variadic(return_type: FunctionDataType, arg_type: FunctionDataType) -> Self {
        Self {
            return_type,
            argument_types: vec![arg_type],
            min_args: 1,
            max_args: usize::MAX,
            is_variadic: true,
        }
    }

    /// Validate argument count
    pub fn validate_arg_count(&self, count: usize) -> Result<()> {
        if count < self.min_args {
            return Err(Error::invalid_argument(format!(
                "expected at least {} arguments, got {}",
                self.min_args, count
            )));
        }
        if count > self.max_args {
            return Err(Error::invalid_argument(format!(
                "expected at most {} arguments, got {}",
                self.max_args, count
            )));
        }
        Ok(())
    }
}

/// How often a call may answer differently for the same arguments, least
/// first: an expression is as volatile as its most volatile part
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Volatility {
    /// The same answer every time: may be folded once and cached across statements
    Fixed,
    /// One answer per statement (the clocks): may be evaluated once per
    /// statement, never folded into a program or cached across statements
    PerStatement,
    /// A new answer per call (RANDOM, SLEEP): evaluated every time it is reached
    PerCall,
}

/// Function information
#[derive(Debug, Clone)]
pub struct FunctionInfo {
    /// Function name
    pub name: String,
    /// Function type
    pub function_type: FunctionType,
    /// Description
    pub description: String,
    /// Signature
    pub signature: FunctionSignature,
    /// How often a call may answer differently; `Fixed` unless marked
    pub volatility: Volatility,
}

impl FunctionInfo {
    /// Create a new function info
    pub fn new(
        name: impl Into<String>,
        function_type: FunctionType,
        description: impl Into<String>,
        signature: FunctionSignature,
    ) -> Self {
        Self {
            name: name.into(),
            function_type,
            description: description.into(),
            signature,
            volatility: Volatility::Fixed,
        }
    }

    /// Mark this function as answering anew on every call
    pub fn non_deterministic(mut self) -> Self {
        self.volatility = Volatility::PerCall;
        self
    }

    /// Mark this function as answering once per statement
    pub fn per_statement(mut self) -> Self {
        self.volatility = Volatility::PerStatement;
        self
    }

    /// Get the function name
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Get the function type
    pub fn function_type(&self) -> FunctionType {
        self.function_type
    }

    /// Get the description
    pub fn description(&self) -> &str {
        &self.description
    }

    /// Get the signature
    pub fn signature(&self) -> &FunctionSignature {
        &self.signature
    }
}

/// Trait for aggregate functions
/// One ORDER BY key of an aggregate that orders its own input
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AggregateOrder {
    /// true for ASC, false for DESC
    pub ascending: bool,
    /// None takes the SQL default: NULLS LAST for ASC, NULLS FIRST for DESC
    pub nulls_first: Option<bool>,
}

pub trait AggregateFunction: Send + Sync {
    /// Get the function name
    fn name(&self) -> &str;

    /// Get function information
    fn info(&self) -> FunctionInfo;

    /// Configure the function with additional arguments
    ///
    /// This is called once before accumulation with any extra arguments
    /// beyond the main column. For example, STRING_AGG(name, ', ') would
    /// receive &[Value::Text(", ")] as the options.
    ///
    /// Default implementation ignores options.
    fn configure(&mut self, _options: &[Value]) {
        // Default: ignore options
    }

    /// Configure ORDER BY for ordered-set aggregates like ARRAY_AGG, STRING_AGG
    ///
    /// One key per sort expression, in order.
    /// Default implementation ignores ordering.
    fn set_order_by(&mut self, _keys: Vec<AggregateOrder>) {
        // Default: ignore ordering
    }

    /// Accumulate a value into the aggregate. DISTINCT is not the
    /// function's concern: `AggregateState` admits each value once
    fn accumulate(&mut self, value: &Value);

    /// Accumulate a value with sort keys for ordered aggregates
    ///
    /// The `sort_keys` are the evaluated ORDER BY expressions for this row.
    /// Default implementation falls back to regular accumulate, ignoring sort keys.
    fn accumulate_with_sort_key(&mut self, value: &Value, sort_keys: Vec<Value>) {
        // Default: ignore sort keys, use regular accumulate
        let _ = sort_keys;
        self.accumulate(value);
    }

    /// Accumulate a value with the call's arguments after the first as its
    /// row reads them, and its sort keys when the call orders its input.
    /// Default implementation ignores the arguments.
    fn accumulate_with_args(
        &mut self,
        value: &Value,
        args: &[Value],
        sort_keys: Option<Vec<Value>>,
    ) {
        let _ = args;
        match sort_keys {
            Some(sort_keys) => self.accumulate_with_sort_key(value, sort_keys),
            None => self.accumulate(value),
        }
    }

    /// Check if this aggregate supports ORDER BY clause
    ///
    /// If true, the executor will call accumulate_with_sort_key instead of accumulate.
    fn supports_order_by(&self) -> bool {
        false
    }

    /// Whether DISTINCT leaves the result as it is, so every value is
    /// accumulated: true for a function that picks one of its values
    fn ignores_distinct(&self) -> bool {
        false
    }

    /// Asks a function that orders its input to apply DISTINCT itself,
    /// after its order, so a value stays at its first place in it; true
    /// when it does, and every value is then accumulated
    fn distinct_in_order(&mut self) -> bool {
        false
    }

    /// Get the final result, or the error the arithmetic raises, as SUM
    /// does when its INTEGER sum leaves the INTEGER range
    fn result(&self) -> Result<Value>;

    /// Reset the aggregate state
    fn reset(&mut self);

    /// Clone the function into a new instance
    fn clone_box(&self) -> Box<dyn AggregateFunction>;
}

/// Function pointer type for single-argument native functions (no dynamic dispatch)
/// Uses in-place mutation to avoid allocation overhead.
pub type NativeFn1 = fn(&mut Value);

/// Trait for scalar functions
pub trait ScalarFunction: Send + Sync {
    /// Get the function name
    fn name(&self) -> &str;

    /// Get function information
    fn info(&self) -> FunctionInfo;

    /// Evaluate the function with the given arguments
    fn evaluate(&self, args: &[Value]) -> Result<Value>;

    /// Clone the function into a new instance
    fn clone_box(&self) -> Box<dyn ScalarFunction>;

    /// Optional: Return a direct function pointer for single-arg functions.
    /// When Some, compiler emits direct call (no dynamic dispatch).
    /// Default is None (uses evaluate() with dynamic dispatch).
    fn native_fn1(&self) -> Option<NativeFn1> {
        None
    }

    /// Whether every argument is read as a VECTOR, a TEXT writing one
    /// included, so a TEXT known before the rows is read once
    fn reads_vectors(&self) -> bool {
        false
    }
}

/// Trait for window functions
pub trait WindowFunction: Send + Sync {
    /// Get the function name
    fn name(&self) -> &str;

    /// Get function information
    fn info(&self) -> FunctionInfo;

    /// Process the window function
    ///
    /// # Arguments
    /// * `partition` - The partition of values
    /// * `order_by` - The ordering keys
    /// * `current_row` - The current row index (0-based)
    fn process(&self, partition: &[Value], order_by: &[Value], current_row: usize)
        -> Result<Value>;

    /// Clone the function into a new instance
    fn clone_box(&self) -> Box<dyn WindowFunction>;
}

// Re-export main types
pub use aggregate::{
    AvgFunction, CountFunction, FirstFunction, LastFunction, MaxFunction, MinFunction, SumFunction,
};
pub use registry::{global_registry, FunctionRegistry};
pub use scalar::{
    AbsFunction, CastFunction, CeilingFunction, CoalesceFunction, CollateFunction, ConcatFunction,
    DateTruncFunction, FloorFunction, IfNullFunction, LengthFunction, LowerFunction, NowFunction,
    NullIfFunction, RoundFunction, SubstringFunction, TimeTruncFunction, UpperFunction,
    VersionFunction,
};
pub use window::{
    DenseRankFunction, LagFunction, LeadFunction, NtileFunction, RankFunction, RowNumberFunction,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_function_signature_validation() {
        let sig =
            FunctionSignature::new(FunctionDataType::Integer, vec![FunctionDataType::Any], 1, 1);
        assert!(sig.validate_arg_count(1).is_ok());
        assert!(sig.validate_arg_count(0).is_err());
        assert!(sig.validate_arg_count(2).is_err());
    }

    #[test]
    fn test_variadic_signature() {
        let sig = FunctionSignature::variadic(FunctionDataType::String, FunctionDataType::Any);
        assert!(sig.is_variadic);
        assert!(sig.validate_arg_count(1).is_ok());
        assert!(sig.validate_arg_count(10).is_ok());
        assert!(sig.validate_arg_count(0).is_err());
    }

    #[test]
    fn test_function_info() {
        let info = FunctionInfo::new(
            "TEST",
            FunctionType::Scalar,
            "Test function",
            FunctionSignature::new(FunctionDataType::Integer, vec![], 0, 0),
        );
        assert_eq!(info.name, "TEST");
        assert_eq!(info.function_type, FunctionType::Scalar);
    }
}
