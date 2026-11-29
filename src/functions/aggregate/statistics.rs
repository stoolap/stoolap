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

//! Statistical aggregate functions: STDDEV, VARIANCE, MEDIAN

use crate::core::numeric::NotANumber;
use crate::core::{Result, Value};
use crate::functions::{
    AggregateFunction, FunctionDataType, FunctionInfo, FunctionSignature, FunctionType,
};

/// The numbers a statistical aggregate took, NULL skipped, and the first
/// value it met that is not a number
#[derive(Default)]
struct Numbers {
    values: Vec<f64>,
    refused: NotANumber,
}

impl Numbers {
    fn push(&mut self, value: &Value) {
        match value {
            Value::Integer(i) => self.values.push(*i as f64),
            Value::Float(f) => self.values.push(*f),
            Value::Null(_) => {}
            _ => self.refused.note(value),
        }
    }

    /// The numbers, or the error of `function` when a value was not one
    fn read(&self, function: &str) -> Result<&[f64]> {
        self.refused.check(function)?;
        Ok(&self.values)
    }

    fn clear(&mut self) {
        *self = Numbers::default();
    }
}

// ============================================================================
// STDDEV_POP - Population Standard Deviation
// ============================================================================

/// STDDEV_POP aggregate function (Population Standard Deviation)
///
/// Computes the population standard deviation of all non-NULL values.
/// Formula: sqrt(sum((x - mean)^2) / N)
#[derive(Default)]
pub struct StddevPopFunction {
    values: Numbers,
}

impl AggregateFunction for StddevPopFunction {
    fn name(&self) -> &str {
        "STDDEV_POP"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "STDDEV_POP",
            FunctionType::Aggregate,
            "Returns the population standard deviation of non-NULL values",
            FunctionSignature::new(FunctionDataType::Float, vec![FunctionDataType::Any], 1, 1),
        )
    }

    fn accumulate(&mut self, value: &Value) {
        self.values.push(value);
    }

    fn result(&self) -> Result<Value> {
        let values = self.values.read("STDDEV_POP")?;
        if values.is_empty() {
            return Ok(Value::null_unknown());
        }

        let n = values.len() as f64;
        let mean = values.iter().sum::<f64>() / n;
        let variance = values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
        Ok(Value::Float(variance.sqrt()))
    }

    fn reset(&mut self) {
        self.values.clear();
    }

    fn clone_box(&self) -> Box<dyn AggregateFunction> {
        Box::new(StddevPopFunction::default())
    }
}

/// STDDEV aggregate function (alias for STDDEV_SAMP, as in PostgreSQL and DuckDB)
#[derive(Default)]
pub struct StddevFunction {
    inner: StddevSampFunction,
}

impl AggregateFunction for StddevFunction {
    fn name(&self) -> &str {
        "STDDEV"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "STDDEV",
            FunctionType::Aggregate,
            "Returns the sample standard deviation (alias for STDDEV_SAMP)",
            FunctionSignature::new(FunctionDataType::Float, vec![FunctionDataType::Any], 1, 1),
        )
    }

    fn accumulate(&mut self, value: &Value) {
        self.inner.accumulate(value);
    }

    fn result(&self) -> Result<Value> {
        self.inner.result_as("STDDEV")
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    fn clone_box(&self) -> Box<dyn AggregateFunction> {
        Box::new(StddevFunction::default())
    }
}

// ============================================================================
// STDDEV_SAMP - Sample Standard Deviation
// ============================================================================

/// STDDEV_SAMP aggregate function (Sample Standard Deviation)
///
/// Computes the sample standard deviation of all non-NULL values.
/// Formula: sqrt(sum((x - mean)^2) / (N - 1))
/// Uses Bessel's correction (N-1 instead of N).
#[derive(Default)]
pub struct StddevSampFunction {
    values: Numbers,
}

impl StddevSampFunction {
    /// The result, a value that is not a number an error of `function`
    fn result_as(&self, function: &str) -> Result<Value> {
        let values = self.values.read(function)?;
        // Sample stddev requires at least 2 values
        if values.len() < 2 {
            return Ok(Value::null_unknown());
        }

        let n = values.len() as f64;
        let mean = values.iter().sum::<f64>() / n;
        let variance = values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
        Ok(Value::Float(variance.sqrt()))
    }
}

impl AggregateFunction for StddevSampFunction {
    fn name(&self) -> &str {
        "STDDEV_SAMP"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "STDDEV_SAMP",
            FunctionType::Aggregate,
            "Returns the sample standard deviation of non-NULL values",
            FunctionSignature::new(FunctionDataType::Float, vec![FunctionDataType::Any], 1, 1),
        )
    }

    fn accumulate(&mut self, value: &Value) {
        self.values.push(value);
    }

    fn result(&self) -> Result<Value> {
        self.result_as("STDDEV_SAMP")
    }

    fn reset(&mut self) {
        self.values.clear();
    }

    fn clone_box(&self) -> Box<dyn AggregateFunction> {
        Box::new(StddevSampFunction::default())
    }
}

// ============================================================================
// VAR_POP - Population Variance
// ============================================================================

/// VAR_POP aggregate function (Population Variance)
///
/// Computes the population variance of all non-NULL values.
/// Formula: sum((x - mean)^2) / N
#[derive(Default)]
pub struct VarPopFunction {
    values: Numbers,
}

impl AggregateFunction for VarPopFunction {
    fn name(&self) -> &str {
        "VAR_POP"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "VAR_POP",
            FunctionType::Aggregate,
            "Returns the population variance of non-NULL values",
            FunctionSignature::new(FunctionDataType::Float, vec![FunctionDataType::Any], 1, 1),
        )
    }

    fn accumulate(&mut self, value: &Value) {
        self.values.push(value);
    }

    fn result(&self) -> Result<Value> {
        let values = self.values.read("VAR_POP")?;
        if values.is_empty() {
            return Ok(Value::null_unknown());
        }

        let n = values.len() as f64;
        let mean = values.iter().sum::<f64>() / n;
        let variance = values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
        Ok(Value::Float(variance))
    }

    fn reset(&mut self) {
        self.values.clear();
    }

    fn clone_box(&self) -> Box<dyn AggregateFunction> {
        Box::new(VarPopFunction::default())
    }
}

/// VARIANCE aggregate function (alias for VAR_SAMP, as in PostgreSQL and DuckDB)
#[derive(Default)]
pub struct VarianceFunction {
    inner: VarSampFunction,
}

impl AggregateFunction for VarianceFunction {
    fn name(&self) -> &str {
        "VARIANCE"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "VARIANCE",
            FunctionType::Aggregate,
            "Returns the sample variance (alias for VAR_SAMP)",
            FunctionSignature::new(FunctionDataType::Float, vec![FunctionDataType::Any], 1, 1),
        )
    }

    fn accumulate(&mut self, value: &Value) {
        self.inner.accumulate(value);
    }

    fn result(&self) -> Result<Value> {
        self.inner.result_as("VARIANCE")
    }

    fn reset(&mut self) {
        self.inner.reset();
    }

    fn clone_box(&self) -> Box<dyn AggregateFunction> {
        Box::new(VarianceFunction::default())
    }
}

// ============================================================================
// VAR_SAMP - Sample Variance
// ============================================================================

/// VAR_SAMP aggregate function (Sample Variance)
///
/// Computes the sample variance of all non-NULL values.
/// Formula: sum((x - mean)^2) / (N - 1)
/// Uses Bessel's correction (N-1 instead of N).
#[derive(Default)]
pub struct VarSampFunction {
    values: Numbers,
}

impl VarSampFunction {
    /// The result, a value that is not a number an error of `function`
    fn result_as(&self, function: &str) -> Result<Value> {
        let values = self.values.read(function)?;
        // Sample variance requires at least 2 values
        if values.len() < 2 {
            return Ok(Value::null_unknown());
        }

        let n = values.len() as f64;
        let mean = values.iter().sum::<f64>() / n;
        let variance = values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
        Ok(Value::Float(variance))
    }
}

impl AggregateFunction for VarSampFunction {
    fn name(&self) -> &str {
        "VAR_SAMP"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "VAR_SAMP",
            FunctionType::Aggregate,
            "Returns the sample variance of non-NULL values",
            FunctionSignature::new(FunctionDataType::Float, vec![FunctionDataType::Any], 1, 1),
        )
    }

    fn accumulate(&mut self, value: &Value) {
        self.values.push(value);
    }

    fn result(&self) -> Result<Value> {
        self.result_as("VAR_SAMP")
    }

    fn reset(&mut self) {
        self.values.clear();
    }

    fn clone_box(&self) -> Box<dyn AggregateFunction> {
        Box::new(VarSampFunction::default())
    }
}

// ============================================================================
// MEDIAN
// ============================================================================

/// MEDIAN aggregate function
///
/// Returns the median (middle value) of all non-NULL values.
/// For even number of values, returns the average of the two middle values.
#[derive(Default)]
pub struct MedianFunction {
    values: Numbers,
}

impl AggregateFunction for MedianFunction {
    fn name(&self) -> &str {
        "MEDIAN"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "MEDIAN",
            FunctionType::Aggregate,
            "Returns the median (middle value) of non-NULL values",
            FunctionSignature::new(FunctionDataType::Float, vec![FunctionDataType::Any], 1, 1),
        )
    }

    fn accumulate(&mut self, value: &Value) {
        self.values.push(value);
    }

    fn result(&self) -> Result<Value> {
        let values = self.values.read("MEDIAN")?;
        if values.is_empty() {
            return Ok(Value::null_unknown());
        }

        let mut sorted = values.to_vec();
        sorted.sort_by(|a, b| crate::core::value::compare_floats(*a, *b));

        let n = sorted.len();
        let median = if n.is_multiple_of(2) {
            // Even: average of two middle values
            (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
        } else {
            // Odd: middle value
            sorted[n / 2]
        };

        Ok(Value::Float(median))
    }

    fn reset(&mut self) {
        self.values.clear();
    }

    fn clone_box(&self) -> Box<dyn AggregateFunction> {
        Box::new(MedianFunction::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // STDDEV_POP tests
    #[test]
    fn test_stddev_pop_basic() {
        let mut stddev = StddevPopFunction::default();
        // Values: 2, 4, 4, 4, 5, 5, 7, 9
        // Mean = 5, Variance = 4, StdDev = 2
        for v in [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0] {
            stddev.accumulate(&Value::Float(v));
        }
        let result = stddev.result().unwrap();
        if let Value::Float(f) = result {
            assert!((f - 2.0).abs() < 0.0001);
        } else {
            panic!("Expected float result");
        }
    }

    #[test]
    fn test_stddev_pop_single_value() {
        let mut stddev = StddevPopFunction::default();
        stddev.accumulate(&Value::Float(5.0));
        // Single value has stddev = 0
        assert_eq!(stddev.result().unwrap(), Value::Float(0.0));
    }

    #[test]
    fn test_stddev_pop_empty() {
        let stddev = StddevPopFunction::default();
        assert!(stddev.result().unwrap().is_null());
    }

    #[test]
    fn test_stddev_alias() {
        // STDDEV is the sample standard deviation (alias for STDDEV_SAMP)
        let mut stddev = StddevFunction::default();
        for v in [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0] {
            stddev.accumulate(&Value::Float(v));
        }
        let result = stddev.result().unwrap();
        if let Value::Float(f) = result {
            assert!((f - 2.138).abs() < 0.01);
        } else {
            panic!("Expected float result");
        }
    }

    // STDDEV_SAMP tests
    #[test]
    fn test_stddev_samp_basic() {
        let mut stddev = StddevSampFunction::default();
        // Values: 2, 4, 4, 4, 5, 5, 7, 9 (n=8)
        // Mean = 5, Sample Variance = 32/7 ≈ 4.571, Sample StdDev ≈ 2.138
        for v in [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0] {
            stddev.accumulate(&Value::Float(v));
        }
        let result = stddev.result().unwrap();
        if let Value::Float(f) = result {
            assert!((f - 2.138).abs() < 0.01);
        } else {
            panic!("Expected float result");
        }
    }

    #[test]
    fn test_stddev_samp_single_value() {
        let mut stddev = StddevSampFunction::default();
        stddev.accumulate(&Value::Float(5.0));
        // Sample stddev requires at least 2 values
        assert!(stddev.result().unwrap().is_null());
    }

    // VAR_POP tests
    #[test]
    fn test_var_pop_basic() {
        let mut var = VarPopFunction::default();
        // Values: 2, 4, 4, 4, 5, 5, 7, 9
        // Mean = 5, Variance = 4
        for v in [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0] {
            var.accumulate(&Value::Float(v));
        }
        let result = var.result().unwrap();
        if let Value::Float(f) = result {
            assert!((f - 4.0).abs() < 0.0001);
        } else {
            panic!("Expected float result");
        }
    }

    #[test]
    fn test_variance_alias() {
        // VARIANCE is the sample variance (alias for VAR_SAMP)
        let mut var = VarianceFunction::default();
        for v in [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0] {
            var.accumulate(&Value::Float(v));
        }
        let result = var.result().unwrap();
        if let Value::Float(f) = result {
            assert!((f - 4.571).abs() < 0.01);
        } else {
            panic!("Expected float result");
        }
    }

    // VAR_SAMP tests
    #[test]
    fn test_var_samp_basic() {
        let mut var = VarSampFunction::default();
        // Values: 2, 4, 4, 4, 5, 5, 7, 9 (n=8)
        // Mean = 5, Sample Variance = 32/7 ≈ 4.571
        for v in [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0] {
            var.accumulate(&Value::Float(v));
        }
        let result = var.result().unwrap();
        if let Value::Float(f) = result {
            assert!((f - 4.571).abs() < 0.01);
        } else {
            panic!("Expected float result");
        }
    }

    #[test]
    fn test_var_samp_single_value() {
        let mut var = VarSampFunction::default();
        var.accumulate(&Value::Float(5.0));
        // Sample variance requires at least 2 values
        assert!(var.result().unwrap().is_null());
    }

    // MEDIAN tests
    #[test]
    fn test_median_odd_count() {
        let mut median = MedianFunction::default();
        // Values: 1, 3, 5, 7, 9 -> median = 5
        for v in [1.0, 3.0, 5.0, 7.0, 9.0] {
            median.accumulate(&Value::Float(v));
        }
        assert_eq!(median.result().unwrap(), Value::Float(5.0));
    }

    #[test]
    fn test_median_even_count() {
        let mut median = MedianFunction::default();
        // Values: 1, 3, 5, 7 -> median = (3+5)/2 = 4
        for v in [1.0, 3.0, 5.0, 7.0] {
            median.accumulate(&Value::Float(v));
        }
        assert_eq!(median.result().unwrap(), Value::Float(4.0));
    }

    #[test]
    fn test_median_unsorted_input() {
        let mut median = MedianFunction::default();
        // Values: 9, 1, 7, 3, 5 -> sorted: 1, 3, 5, 7, 9 -> median = 5
        for v in [9.0, 1.0, 7.0, 3.0, 5.0] {
            median.accumulate(&Value::Float(v));
        }
        assert_eq!(median.result().unwrap(), Value::Float(5.0));
    }

    #[test]
    fn test_median_single_value() {
        let mut median = MedianFunction::default();
        median.accumulate(&Value::Float(42.0));
        assert_eq!(median.result().unwrap(), Value::Float(42.0));
    }

    #[test]
    fn test_median_empty() {
        let median = MedianFunction::default();
        assert!(median.result().unwrap().is_null());
    }

    #[test]
    fn test_median_with_integers() {
        let mut median = MedianFunction::default();
        for v in [1, 2, 3, 4, 5] {
            median.accumulate(&Value::Integer(v));
        }
        assert_eq!(median.result().unwrap(), Value::Float(3.0));
    }

    #[test]
    fn test_median_ignores_null() {
        let mut median = MedianFunction::default();
        median.accumulate(&Value::Float(1.0));
        median.accumulate(&Value::null_unknown());
        median.accumulate(&Value::Float(3.0));
        median.accumulate(&Value::null_unknown());
        median.accumulate(&Value::Float(5.0));
        assert_eq!(median.result().unwrap(), Value::Float(3.0));
    }

    #[test]
    fn test_median_distinct() {
        let mut median = super::super::AggregateState::new(
            Box::new(MedianFunction::default()),
            true,
            &[],
            vec![],
        );
        median.accumulate(&Value::Float(1.0));
        median.accumulate(&Value::Float(3.0));
        median.accumulate(&Value::Float(3.0)); // duplicate
        median.accumulate(&Value::Float(5.0));
        // Distinct values: 1, 3, 5 -> median = 3
        assert_eq!(median.result().unwrap(), Value::Float(3.0));
    }

    // Test with NULL handling
    #[test]
    fn test_statistics_ignore_nulls() {
        let mut stddev = StddevPopFunction::default();
        stddev.accumulate(&Value::Float(2.0));
        stddev.accumulate(&Value::null_unknown());
        stddev.accumulate(&Value::Float(4.0));
        stddev.accumulate(&Value::null_unknown());
        stddev.accumulate(&Value::Float(6.0));
        // Mean = 4, Variance = ((2-4)^2 + (4-4)^2 + (6-4)^2) / 3 = 8/3
        let result = stddev.result().unwrap();
        if let Value::Float(f) = result {
            let expected = (8.0_f64 / 3.0).sqrt();
            assert!((f - expected).abs() < 0.0001);
        } else {
            panic!("Expected float result");
        }
    }

    // Test distinct
    #[test]
    fn test_stddev_distinct() {
        let mut stddev = super::super::AggregateState::new(
            Box::new(StddevPopFunction::default()),
            true,
            &[],
            vec![],
        );
        stddev.accumulate(&Value::Float(2.0));
        stddev.accumulate(&Value::Float(4.0));
        stddev.accumulate(&Value::Float(2.0)); // duplicate
        stddev.accumulate(&Value::Float(6.0));
        // Distinct values: 2, 4, 6 -> Mean = 4
        let result = stddev.result().unwrap();
        if let Value::Float(f) = result {
            let expected = (8.0_f64 / 3.0).sqrt();
            assert!((f - expected).abs() < 0.0001);
        } else {
            panic!("Expected float result");
        }
    }

    // Test reset
    #[test]
    fn test_stddev_reset() {
        let mut stddev = StddevPopFunction::default();
        stddev.accumulate(&Value::Float(2.0));
        stddev.accumulate(&Value::Float(4.0));
        stddev.reset();
        assert!(stddev.result().unwrap().is_null());
    }

    #[test]
    fn test_median_reset() {
        let mut median = MedianFunction::default();
        median.accumulate(&Value::Float(1.0));
        median.accumulate(&Value::Float(2.0));
        median.reset();
        assert!(median.result().unwrap().is_null());
    }
}
