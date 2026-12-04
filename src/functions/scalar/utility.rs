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

//! Utility scalar functions

use chrono::Utc;

use crate::core::{DataType, Error, Result, Value};
use crate::functions::{
    FunctionDataType, FunctionInfo, FunctionSignature, FunctionType, ScalarFunction,
};
use crate::validate_arg_count;

// ============================================================================
// COALESCE
// ============================================================================

/// COALESCE function - returns the first non-null value in a list
#[derive(Default)]
pub struct CoalesceFunction;

impl ScalarFunction for CoalesceFunction {
    fn name(&self) -> &str {
        "COALESCE"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "COALESCE",
            FunctionType::Scalar,
            "Returns the first non-null value in a list",
            FunctionSignature::variadic(FunctionDataType::Any, FunctionDataType::Any),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        if args.is_empty() {
            return Err(Error::invalid_argument(
                "COALESCE requires at least 1 argument",
            ));
        }

        // Return the first non-null value
        for arg in args {
            if !arg.is_null() {
                return Ok(arg.clone());
            }
        }

        // If all arguments are null, return null
        Ok(Value::null_unknown())
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(CoalesceFunction)
    }
}

// ============================================================================
// NOW
// ============================================================================

/// NOW function - returns the current date and time
#[derive(Default)]
pub struct NowFunction;

impl ScalarFunction for NowFunction {
    fn name(&self) -> &str {
        "NOW"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "NOW",
            FunctionType::Scalar,
            "Returns the current date and time",
            FunctionSignature::new(FunctionDataType::DateTime, vec![], 0, 0),
        )
        .per_statement()
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        if !args.is_empty() {
            return Err(Error::invalid_argument(format!(
                "NOW takes no arguments, got {}",
                args.len()
            )));
        }

        Ok(Value::Timestamp(Utc::now()))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(NowFunction)
    }
}

// ============================================================================
// NULLIF
// ============================================================================

/// NULLIF function - returns NULL if the two arguments are equal
#[derive(Default)]
pub struct NullIfFunction;

impl ScalarFunction for NullIfFunction {
    fn name(&self) -> &str {
        "NULLIF"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "NULLIF",
            FunctionType::Scalar,
            "Returns NULL if the two arguments are equal, otherwise returns the first argument",
            FunctionSignature::new(
                FunctionDataType::Any,
                vec![FunctionDataType::Any, FunctionDataType::Any],
                2,
                2,
            ),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "NULLIF", 2);

        // If both are equal, return NULL
        if crate::core::predicate::sql_eq(&args[0], &args[1]) == Some(true) {
            return Ok(Value::null_unknown());
        }

        // Otherwise return the first argument
        Ok(args[0].clone())
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(NullIfFunction)
    }
}

// ============================================================================
// IFNULL / NVL
// ============================================================================

/// IFNULL function - returns the first argument if it is not NULL, otherwise returns the second
#[derive(Default)]
pub struct IfNullFunction;

impl ScalarFunction for IfNullFunction {
    fn name(&self) -> &str {
        "IFNULL"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "IFNULL",
            FunctionType::Scalar,
            "Returns the first argument if it is not NULL, otherwise returns the second argument",
            FunctionSignature::new(
                FunctionDataType::Any,
                vec![FunctionDataType::Any, FunctionDataType::Any],
                2,
                2,
            ),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "IFNULL", 2);

        // If first argument is not NULL, return it
        if !args[0].is_null() {
            return Ok(args[0].clone());
        }

        // Otherwise return the second argument
        Ok(args[1].clone())
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(IfNullFunction)
    }
}

// ============================================================================
// GREATEST
// ============================================================================

/// The position of the value GREATEST (`beyond` Greater) or LEAST (Less)
/// answers: the first non-NULL value that no other orders beyond, by
/// `Value`'s order; None when every value is NULL
pub(crate) fn extreme_position<V: std::borrow::Borrow<Value>>(
    values: &[V],
    beyond: std::cmp::Ordering,
) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (i, value) in values.iter().enumerate() {
        let value = value.borrow();
        if value.is_null() {
            continue;
        }
        match best {
            Some(b) if value.cmp(values[b].borrow()) != beyond => {}
            _ => best = Some(i),
        }
    }
    best
}

/// GREATEST function - returns the greatest value from a list of values
#[derive(Default)]
pub struct GreatestFunction;

impl ScalarFunction for GreatestFunction {
    fn name(&self) -> &str {
        "GREATEST"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "GREATEST",
            FunctionType::Scalar,
            "Returns the greatest value from a list of values",
            FunctionSignature::variadic(FunctionDataType::Any, FunctionDataType::Any),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        if args.is_empty() {
            return Err(Error::invalid_argument(
                "GREATEST requires at least 1 argument",
            ));
        }

        Ok(extreme_position(args, std::cmp::Ordering::Greater)
            .map_or_else(Value::null_unknown, |i| args[i].clone()))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(GreatestFunction)
    }
}

// ============================================================================
// LEAST
// ============================================================================

/// LEAST function - returns the smallest value from a list of values
#[derive(Default)]
pub struct LeastFunction;

impl ScalarFunction for LeastFunction {
    fn name(&self) -> &str {
        "LEAST"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "LEAST",
            FunctionType::Scalar,
            "Returns the smallest value from a list of values",
            FunctionSignature::variadic(FunctionDataType::Any, FunctionDataType::Any),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        if args.is_empty() {
            return Err(Error::invalid_argument(
                "LEAST requires at least 1 argument",
            ));
        }

        Ok(extreme_position(args, std::cmp::Ordering::Less)
            .map_or_else(Value::null_unknown, |i| args[i].clone()))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(LeastFunction)
    }
}

// ============================================================================
// IIF
// ============================================================================

/// IIF function - inline if (shorthand for CASE WHEN condition THEN true_value ELSE false_value END)
#[derive(Default)]
pub struct IifFunction;

impl ScalarFunction for IifFunction {
    fn name(&self) -> &str {
        "IIF"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "IIF",
            FunctionType::Scalar,
            "Returns true_value if condition is true, otherwise returns false_value",
            FunctionSignature::new(
                FunctionDataType::Any,
                vec![
                    FunctionDataType::Boolean,
                    FunctionDataType::Any,
                    FunctionDataType::Any,
                ],
                3,
                3,
            ),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "IIF", 3);

        let condition = &args[0];
        let true_value = &args[1];
        let false_value = &args[2];

        if crate::core::condition_truth(condition)? == Some(true) {
            Ok(true_value.clone())
        } else {
            Ok(false_value.clone())
        }
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(IifFunction)
    }
}

// ============================================================================
// JSON_EXTRACT
// ============================================================================

/// JSON_EXTRACT function - extracts a value from a JSON string using a path
#[derive(Default)]
pub struct JsonExtractFunction;

impl ScalarFunction for JsonExtractFunction {
    fn name(&self) -> &str {
        "JSON_EXTRACT"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "JSON_EXTRACT",
            FunctionType::Scalar,
            "Extracts a value from JSON using a path expression",
            FunctionSignature::new(
                FunctionDataType::Any,
                vec![FunctionDataType::Any, FunctionDataType::String],
                2,
                2,
            ),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "JSON_EXTRACT", 2);

        // Handle NULL input
        if args[0].is_null() {
            return Ok(Value::null_unknown());
        }

        // Get JSON string
        let json_str = match &args[0] {
            Value::Extension(data) if data.first() == Some(&(DataType::Json as u8)) => {
                std::str::from_utf8(&data[1..]).unwrap_or("").to_string()
            }
            Value::Text(s) => s.to_string(),
            _ => {
                return Err(Error::invalid_argument(
                    "JSON_EXTRACT first argument must be JSON or TEXT",
                ))
            }
        };

        // Get path
        let path = match &args[1] {
            Value::Text(s) => s.to_string(),
            Value::Null(_) => return Ok(Value::null_unknown()),
            _ => {
                return Err(Error::invalid_argument(
                    "JSON_EXTRACT second argument must be a path string",
                ))
            }
        };

        // Parse JSON
        let json_value: serde_json::Value = match serde_json::from_str(&json_str) {
            Ok(v) => v,
            Err(_) => return Ok(Value::null_unknown()),
        };

        // Extract value using path
        let result = extract_json_path(&json_value, &path);

        match result {
            Some(v) => json_to_value(v),
            None => Ok(Value::null_unknown()),
        }
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(JsonExtractFunction)
    }
}

/// One step of a JSON path: an object member or an array element
#[derive(Clone, Copy)]
pub(crate) enum JsonPathStep<'a> {
    Key(&'a str),
    Index(usize),
}

/// The steps of a path like "$.name", "$.user.email", "$.items[0]" or
/// "$[1][0]", read from the path as they are asked for; the leading "$" is
/// optional. A `None` step is where the path stops parsing, and ends it
struct JsonPath<'a> {
    parts: Option<std::str::Split<'a, char>>,
    /// The part's indexes not yet read
    indexes: &'a str,
}

/// The steps of `path`
fn json_path(path: &str) -> JsonPath<'_> {
    let path = path
        .strip_prefix("$.")
        .unwrap_or(path.strip_prefix("$").unwrap_or(path));
    JsonPath {
        parts: (!path.is_empty()).then(|| path.split('.')),
        indexes: "",
    }
}

impl<'a> JsonPath<'a> {
    fn index(&mut self) -> Option<JsonPathStep<'a>> {
        let close = self.indexes.find(']')?;
        let index = self.indexes.strip_prefix('[')?[..close - 1].parse().ok()?;
        self.indexes = &self.indexes[close + 1..];
        Some(JsonPathStep::Index(index))
    }
}

impl<'a> Iterator for JsonPath<'a> {
    type Item = Option<JsonPathStep<'a>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.indexes.is_empty() {
            let part = self.parts.as_mut()?.next()?;
            let (key, indexes) = part.split_at(part.find('[').unwrap_or(part.len()));
            self.indexes = indexes;
            if !key.is_empty() {
                return Some(Some(JsonPathStep::Key(key)));
            }
            if indexes.is_empty() {
                self.parts = None;
                return Some(None);
            }
        }
        let step = self.index();
        if step.is_none() {
            (self.parts, self.indexes) = (None, "");
        }
        Some(step)
    }
}

/// The steps of `path`, None when it does not parse
pub(crate) fn parse_json_path(path: &str) -> Option<Vec<JsonPathStep<'_>>> {
    json_path(path).collect()
}

/// Extract a value from JSON using a path; None when the path does not
/// parse or names nothing in the value
fn extract_json_path<'a>(
    value: &'a serde_json::Value,
    path: &str,
) -> Option<&'a serde_json::Value> {
    let mut current = value;
    for step in json_path(path) {
        current = match step? {
            JsonPathStep::Key(key) => current.get(key)?,
            JsonPathStep::Index(index) => current.get(index)?,
        };
    }
    Some(current)
}

/// The name JSON_TYPE gives a value's kind
pub(crate) fn json_type_name(value: &serde_json::Value) -> &'static str {
    match value {
        serde_json::Value::Null => "null",
        serde_json::Value::Bool(_) => "boolean",
        serde_json::Value::Number(_) => "number",
        serde_json::Value::String(_) => "string",
        serde_json::Value::Array(_) => "array",
        serde_json::Value::Object(_) => "object",
    }
}

/// Convert a serde_json::Value to a stoolap Value
fn json_to_value(json: &serde_json::Value) -> Result<Value> {
    match json {
        serde_json::Value::Null => Ok(Value::null_unknown()),
        serde_json::Value::Bool(b) => Ok(Value::Boolean(*b)),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(Value::Integer(i))
            } else if let Some(f) = n.as_f64() {
                Ok(Value::Float(f))
            } else {
                Ok(Value::text(n.to_string()))
            }
        }
        serde_json::Value::String(s) => Ok(Value::text(s)),
        // For arrays and objects, return as JSON string
        _ => Ok(Value::json(json.to_string())),
    }
}

// ============================================================================
// JSON_ARRAY_LENGTH
// ============================================================================

/// JSON_ARRAY_LENGTH function - returns the length of a JSON array
#[derive(Default)]
pub struct JsonArrayLengthFunction;

impl ScalarFunction for JsonArrayLengthFunction {
    fn name(&self) -> &str {
        "JSON_ARRAY_LENGTH"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "JSON_ARRAY_LENGTH",
            FunctionType::Scalar,
            "Returns the number of elements in a JSON array",
            FunctionSignature::new(
                FunctionDataType::Integer,
                vec![FunctionDataType::Any],
                1,
                2, // Optional path argument
            ),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "JSON_ARRAY_LENGTH", 1, 2);

        // Handle NULL input
        if args[0].is_null() {
            return Ok(Value::null_unknown());
        }

        // Get JSON string
        let json_str = match &args[0] {
            Value::Extension(data) if data.first() == Some(&(DataType::Json as u8)) => {
                std::str::from_utf8(&data[1..]).unwrap_or("").to_string()
            }
            Value::Text(s) => s.to_string(),
            _ => {
                return Err(Error::invalid_argument(
                    "JSON_ARRAY_LENGTH first argument must be JSON or TEXT",
                ))
            }
        };

        // Parse JSON
        let json_value: serde_json::Value = match serde_json::from_str(&json_str) {
            Ok(v) => v,
            Err(_) => return Ok(Value::null_unknown()),
        };

        // If path is provided, extract from that path first
        let target = if args.len() == 2 {
            if args[1].is_null() {
                return Ok(Value::null_unknown());
            }
            let path = match &args[1] {
                Value::Text(s) => s.to_string(),
                _ => {
                    return Err(Error::invalid_argument(
                        "JSON_ARRAY_LENGTH second argument must be a path string",
                    ))
                }
            };
            match extract_json_path(&json_value, &path) {
                Some(v) => v.clone(),
                None => return Ok(Value::null_unknown()),
            }
        } else {
            json_value
        };

        // Return length if it's an array, NULL otherwise
        match target {
            serde_json::Value::Array(arr) => Ok(Value::Integer(arr.len() as i64)),
            _ => Ok(Value::null_unknown()),
        }
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(JsonArrayLengthFunction)
    }
}

// ============================================================================
// JSON_ARRAY
// ============================================================================

/// JSON_ARRAY function - creates a JSON array from the provided values
/// JSON_ARRAY(1, 2, 3) returns '[1, 2, 3]'
/// JSON_ARRAY('a', 'b') returns '["a", "b"]'
#[derive(Default)]
pub struct JsonArrayFunction;

impl ScalarFunction for JsonArrayFunction {
    fn name(&self) -> &str {
        "JSON_ARRAY"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "JSON_ARRAY",
            FunctionType::Scalar,
            "Creates a JSON array from the provided values",
            FunctionSignature::new(
                FunctionDataType::Json,
                vec![], // Variadic - accepts any number of arguments
                0,
                255, // Arbitrary max
            ),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        // Convert all arguments to JSON values
        let json_values: Vec<serde_json::Value> = args.iter().map(value_to_json).collect();

        let json_array = serde_json::Value::Array(json_values);
        Ok(Value::json(json_array.to_string()))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(JsonArrayFunction)
    }
}

// ============================================================================
// JSON_OBJECT
// ============================================================================

/// JSON_OBJECT function - creates a JSON object from key-value pairs
/// JSON_OBJECT('name', 'Alice', 'age', 30) returns '{"name": "Alice", "age": 30}'
#[derive(Default)]
pub struct JsonObjectFunction;

impl ScalarFunction for JsonObjectFunction {
    fn name(&self) -> &str {
        "JSON_OBJECT"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "JSON_OBJECT",
            FunctionType::Scalar,
            "Creates a JSON object from key-value pairs",
            FunctionSignature::new(
                FunctionDataType::Json,
                vec![], // Variadic - accepts pairs of arguments
                0,
                255, // Arbitrary max
            ),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        // Must have even number of arguments (key-value pairs)
        if !args.len().is_multiple_of(2) {
            return Err(Error::invalid_argument(
                "JSON_OBJECT requires an even number of arguments (key-value pairs)",
            ));
        }

        let mut map = serde_json::Map::new();

        for i in (0..args.len()).step_by(2) {
            // Key must be a string
            let key = match &args[i] {
                Value::Text(s) => s.to_string(),
                Value::Null(_) => {
                    return Err(Error::invalid_argument("JSON_OBJECT key cannot be NULL"))
                }
                _ => args[i].to_string(),
            };

            // Convert value to JSON
            let value = value_to_json(&args[i + 1]);
            map.insert(key, value);
        }

        let json_object = serde_json::Value::Object(map);
        Ok(Value::json(json_object.to_string()))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(JsonObjectFunction)
    }
}

/// Helper function to convert a Value to serde_json::Value
fn value_to_json(v: &Value) -> serde_json::Value {
    match v {
        Value::Null(_) => serde_json::Value::Null,
        Value::Boolean(b) => serde_json::Value::Bool(*b),
        Value::Integer(i) => serde_json::Value::Number((*i).into()),
        Value::Float(f) => serde_json::Number::from_f64(*f)
            .map(serde_json::Value::Number)
            .unwrap_or(serde_json::Value::Null),
        Value::Text(s) => serde_json::Value::String(s.to_string()),
        Value::Extension(data) if data.first() == Some(&(DataType::Json as u8)) => {
            // Parse the JSON string to get a proper JSON value
            let s = std::str::from_utf8(&data[1..]).unwrap_or("");
            serde_json::from_str(s).unwrap_or(serde_json::Value::String(s.to_string()))
        }
        Value::Timestamp(t) => serde_json::Value::String(t.to_rfc3339()),
        Value::Extension(_) => serde_json::Value::Null,
    }
}

// ============================================================================
// JSON_TYPE
// ============================================================================

/// JSON_TYPE function - returns the type of a JSON value
/// Supports both JSON_TYPE(json) and JSON_TYPE(json, path) forms
#[derive(Default)]
pub struct JsonTypeFunction;

impl ScalarFunction for JsonTypeFunction {
    fn name(&self) -> &str {
        "JSON_TYPE"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "JSON_TYPE",
            FunctionType::Scalar,
            "Returns the type of a JSON value (object, array, string, number, boolean, null). Optional second argument specifies a path.",
            FunctionSignature::new(FunctionDataType::String, vec![FunctionDataType::Any, FunctionDataType::String], 1, 2),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        if args.is_empty() || args.len() > 2 {
            return Err(Error::invalid_argument(
                "JSON_TYPE requires 1 or 2 arguments",
            ));
        }

        if args[0].is_null() {
            return Ok(Value::null_unknown());
        }

        // Get JSON string
        let json_str = match &args[0] {
            Value::Extension(data) if data.first() == Some(&(DataType::Json as u8)) => {
                std::str::from_utf8(&data[1..]).unwrap_or("").to_string()
            }
            Value::Text(s) => s.to_string(),
            _ => {
                return Err(Error::invalid_argument(
                    "JSON_TYPE first argument must be JSON or TEXT",
                ))
            }
        };

        // Parse JSON
        let json_value: serde_json::Value = match serde_json::from_str(&json_str) {
            Ok(v) => v,
            Err(_) => return Ok(Value::null_unknown()),
        };

        // If path is provided, extract the value at that path first
        let target_value = if args.len() == 2 {
            if args[1].is_null() {
                return Ok(Value::null_unknown());
            }
            let path = match &args[1] {
                Value::Text(s) => s.to_string(),
                _ => {
                    return Err(Error::invalid_argument(
                        "JSON_TYPE second argument must be a path string",
                    ))
                }
            };
            match extract_json_path(&json_value, &path) {
                Some(v) => v.clone(),
                None => return Ok(Value::null_unknown()),
            }
        } else {
            json_value
        };

        Ok(Value::text(json_type_name(&target_value)))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(JsonTypeFunction)
    }
}

// ============================================================================
// JSON_TYPEOF (alias for JSON_TYPE - PostgreSQL style)
// ============================================================================

/// JSON_TYPEOF function - alias for JSON_TYPE (PostgreSQL compatibility)
#[derive(Default)]
pub struct JsonTypeOfFunction;

impl ScalarFunction for JsonTypeOfFunction {
    fn name(&self) -> &str {
        "JSON_TYPEOF"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "JSON_TYPEOF",
            FunctionType::Scalar,
            "Returns the type of a JSON value (PostgreSQL-style alias for JSON_TYPE). Optional second argument specifies a path.",
            FunctionSignature::new(FunctionDataType::String, vec![FunctionDataType::Any, FunctionDataType::String], 1, 2),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        // Delegate to JSON_TYPE implementation
        JsonTypeFunction.evaluate(args)
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(JsonTypeOfFunction)
    }
}

// ============================================================================
// JSON_VALID
// ============================================================================

/// JSON_VALID function - checks if a string is valid JSON
#[derive(Default)]
pub struct JsonValidFunction;

impl ScalarFunction for JsonValidFunction {
    fn name(&self) -> &str {
        "JSON_VALID"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "JSON_VALID",
            FunctionType::Scalar,
            "Returns 1 if the argument is valid JSON, 0 otherwise",
            FunctionSignature::new(FunctionDataType::Integer, vec![FunctionDataType::Any], 1, 1),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "JSON_VALID", 1);

        if args[0].is_null() {
            return Ok(Value::null_unknown());
        }

        // Get string to validate — always parse, even for tagged JSON values
        let json_str = match &args[0] {
            Value::Extension(data) if data.first() == Some(&(DataType::Json as u8)) => {
                match std::str::from_utf8(&data[1..]) {
                    Ok(s) => s.to_string(),
                    Err(_) => return Ok(Value::Integer(0)),
                }
            }
            Value::Text(s) => s.to_string(),
            _ => return Ok(Value::Integer(0)), // Non-string types are not valid JSON strings
        };

        // Try to parse as JSON
        let is_valid = serde_json::from_str::<serde_json::Value>(&json_str).is_ok();
        Ok(Value::Integer(if is_valid { 1 } else { 0 }))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(JsonValidFunction)
    }
}

// ============================================================================
// JSON_KEYS
// ============================================================================

/// JSON_KEYS function - returns the keys of a JSON object as a JSON array
#[derive(Default)]
pub struct JsonKeysFunction;

impl ScalarFunction for JsonKeysFunction {
    fn name(&self) -> &str {
        "JSON_KEYS"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "JSON_KEYS",
            FunctionType::Scalar,
            "Returns the keys of a JSON object as a JSON array",
            FunctionSignature::new(FunctionDataType::Json, vec![FunctionDataType::Any], 1, 1),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "JSON_KEYS", 1);

        if args[0].is_null() {
            return Ok(Value::null_unknown());
        }

        // Get JSON string
        let json_str = match &args[0] {
            Value::Extension(data) if data.first() == Some(&(DataType::Json as u8)) => {
                std::str::from_utf8(&data[1..]).unwrap_or("").to_string()
            }
            Value::Text(s) => s.to_string(),
            _ => {
                return Err(Error::invalid_argument(
                    "JSON_KEYS argument must be JSON or TEXT",
                ))
            }
        };

        // Parse JSON
        let json_value: serde_json::Value = match serde_json::from_str(&json_str) {
            Ok(v) => v,
            Err(_) => return Ok(Value::null_unknown()),
        };

        // Extract keys if it's an object
        match json_value {
            serde_json::Value::Object(map) => {
                let keys: Vec<serde_json::Value> = map
                    .keys()
                    .map(|k| serde_json::Value::String(k.clone()))
                    .collect();
                let keys_array = serde_json::Value::Array(keys);
                Ok(Value::json(keys_array.to_string()))
            }
            _ => Ok(Value::null_unknown()), // Not an object, return NULL
        }
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(JsonKeysFunction)
    }
}

// ============================================================================
// JSON_SET / JSON_INSERT / JSON_REPLACE / JSON_REMOVE
// ============================================================================

#[derive(Clone, Copy, PartialEq)]
enum JsonEdit {
    /// Replace a present value or create a missing one
    Set,
    /// Create a missing value only
    Insert,
    /// Replace a present value only
    Replace,
    /// Remove a present value
    Remove,
}

/// Apply `edit` to the paths of `args[1..]` in the document `args[0]`, in
/// order; each path but JSON_REMOVE's is followed by its value. A path whose
/// parent is missing or of another kind changes nothing.
fn edit_json(name: &str, edit: JsonEdit, args: &[Value]) -> Result<Value> {
    let step = if edit == JsonEdit::Remove { 1 } else { 2 };
    if args.len() < 1 + step || !(args.len() - 1).is_multiple_of(step) {
        return Err(Error::invalid_argument(if step == 1 {
            format!("{} requires a document and at least one path", name)
        } else {
            format!(
                "{} requires a document and one or more path, value pairs",
                name
            )
        }));
    }
    if args[0].is_null() || args[1..].iter().step_by(step).any(Value::is_null) {
        return Ok(Value::null_unknown());
    }

    let text = match &args[0] {
        Value::Extension(data) if data.first() == Some(&(DataType::Json as u8)) => {
            std::str::from_utf8(&data[1..]).unwrap_or("")
        }
        Value::Text(s) => s.as_str(),
        _ => {
            return Err(Error::invalid_argument(format!(
                "{} first argument must be JSON or TEXT",
                name
            )))
        }
    };
    let mut doc: serde_json::Value = serde_json::from_str(text).map_err(|_| {
        Error::invalid_argument(format!("{} first argument is not valid JSON", name))
    })?;

    for pair in args[1..].chunks(step) {
        let Value::Text(path) = &pair[0] else {
            return Err(Error::invalid_argument(format!(
                "{} path must be a string",
                name
            )));
        };
        let steps = parse_json_path(path)
            .ok_or_else(|| Error::invalid_argument(format!("{} invalid path '{}'", name, path)))?;
        let value = pair.get(1).map(value_to_json);

        let Some((last, parents)) = steps.split_last() else {
            match edit {
                JsonEdit::Set | JsonEdit::Replace => doc = value.unwrap_or_default(),
                JsonEdit::Insert => {}
                JsonEdit::Remove => {
                    return Err(Error::invalid_argument(format!(
                        "{} cannot remove the whole document",
                        name
                    )))
                }
            }
            continue;
        };
        let mut parent = Some(&mut doc);
        for step in parents {
            parent = parent.and_then(|v| match step {
                JsonPathStep::Key(key) => v.get_mut(*key),
                JsonPathStep::Index(index) => v.get_mut(*index),
            });
        }
        match (parent, last) {
            (Some(serde_json::Value::Object(map)), JsonPathStep::Key(key)) => {
                match (edit, map.get_mut(*key)) {
                    (JsonEdit::Set | JsonEdit::Replace, Some(slot)) => {
                        *slot = value.unwrap_or_default()
                    }
                    (JsonEdit::Set | JsonEdit::Insert, None) => {
                        map.insert(key.to_string(), value.unwrap_or_default());
                    }
                    (JsonEdit::Remove, Some(_)) => {
                        map.remove(*key);
                    }
                    _ => {}
                }
            }
            (Some(serde_json::Value::Array(items)), JsonPathStep::Index(index)) => {
                let index = *index;
                match edit {
                    JsonEdit::Set | JsonEdit::Replace if index < items.len() => {
                        items[index] = value.unwrap_or_default()
                    }
                    JsonEdit::Set | JsonEdit::Insert if index == items.len() => {
                        items.push(value.unwrap_or_default())
                    }
                    JsonEdit::Remove if index < items.len() => {
                        items.remove(index);
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    Ok(Value::json(doc.to_string()))
}

macro_rules! json_edit_function {
    ($ty:ident, $name:literal, $edit:expr, $min:literal, $description:literal) => {
        #[doc = $description]
        #[derive(Default)]
        pub struct $ty;

        impl ScalarFunction for $ty {
            fn name(&self) -> &str {
                $name
            }

            fn info(&self) -> FunctionInfo {
                FunctionInfo::new(
                    $name,
                    FunctionType::Scalar,
                    $description,
                    FunctionSignature::new(FunctionDataType::Json, vec![], $min, 255),
                )
            }

            fn evaluate(&self, args: &[Value]) -> Result<Value> {
                edit_json($name, $edit, args)
            }

            fn clone_box(&self) -> Box<dyn ScalarFunction> {
                Box::new($ty)
            }
        }
    };
}

json_edit_function!(
    JsonSetFunction,
    "JSON_SET",
    JsonEdit::Set,
    3,
    "Sets values at JSON paths, replacing or creating them"
);
json_edit_function!(
    JsonInsertFunction,
    "JSON_INSERT",
    JsonEdit::Insert,
    3,
    "Inserts values at JSON paths that are missing"
);
json_edit_function!(
    JsonReplaceFunction,
    "JSON_REPLACE",
    JsonEdit::Replace,
    3,
    "Replaces values at JSON paths that are present"
);
json_edit_function!(
    JsonRemoveFunction,
    "JSON_REMOVE",
    JsonEdit::Remove,
    2,
    "Removes the values at JSON paths"
);

// ============================================================================
// SLEEP
// ============================================================================

/// SLEEP function - pauses execution for a specified number of seconds
/// Returns 0 on success. Useful for testing and debugging.
#[derive(Default)]
pub struct SleepFunction;

impl ScalarFunction for SleepFunction {
    fn name(&self) -> &str {
        "SLEEP"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "SLEEP",
            FunctionType::Scalar,
            "Pauses execution for a specified number of seconds",
            FunctionSignature::new(FunctionDataType::Integer, vec![FunctionDataType::Any], 1, 1),
        )
        .non_deterministic()
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "SLEEP", 1);

        #[cfg(target_arch = "wasm32")]
        {
            let _ = &args[0];
            Err(Error::internal("SLEEP is not supported in WASM mode"))
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            if args[0].is_null() {
                return Ok(Value::null_unknown());
            }

            // Get seconds to sleep (can be fractional)
            let seconds = match &args[0] {
                Value::Integer(i) => *i as f64,
                Value::Float(f) => *f,
                _ => return Err(Error::invalid_argument("SLEEP argument must be a number")),
            };

            if seconds < 0.0 {
                return Err(Error::invalid_argument("SLEEP duration cannot be negative"));
            }

            // Limit to reasonable duration (max 300 seconds = 5 minutes)
            let seconds = seconds.min(300.0);

            // Sleep for the specified duration
            std::thread::sleep(std::time::Duration::from_secs_f64(seconds));

            Ok(Value::Integer(0))
        }
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(SleepFunction)
    }
}

// ============================================================================
// TYPEOF
// ============================================================================

/// TYPEOF function - returns the data type name of a value
#[derive(Default)]
pub struct TypeOfFunction;

impl ScalarFunction for TypeOfFunction {
    fn name(&self) -> &str {
        "TYPEOF"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "TYPEOF",
            FunctionType::Scalar,
            "Returns the data type name of a value",
            FunctionSignature::new(FunctionDataType::String, vec![FunctionDataType::Any], 1, 1),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "TYPEOF", 1);

        let type_name = match &args[0] {
            Value::Null(_) => "NULL",
            Value::Integer(_) => "INTEGER",
            Value::Float(_) => "FLOAT",
            Value::Text(_) => "TEXT",
            Value::Boolean(_) => "BOOLEAN",
            Value::Timestamp(_) => "TIMESTAMP",
            Value::Extension(data) if data.first() == Some(&(DataType::Json as u8)) => "JSON",
            Value::Extension(data) if data.first() == Some(&(DataType::Vector as u8)) => "VECTOR",
            Value::Extension(_) => "EXTENSION",
        };

        Ok(Value::text(type_name))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(TypeOfFunction)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_coalesce_first_non_null() {
        let f = CoalesceFunction;
        assert_eq!(
            f.evaluate(&[
                Value::null_unknown(),
                Value::null_unknown(),
                Value::Integer(42),
                Value::Integer(100)
            ])
            .unwrap(),
            Value::Integer(42)
        );
    }

    #[test]
    fn test_coalesce_first_arg_not_null() {
        let f = CoalesceFunction;
        assert_eq!(
            f.evaluate(&[Value::text("hello"), Value::null_unknown()])
                .unwrap(),
            Value::text("hello")
        );
    }

    #[test]
    fn test_coalesce_all_null() {
        let f = CoalesceFunction;
        assert!(f
            .evaluate(&[
                Value::null_unknown(),
                Value::null_unknown(),
                Value::null_unknown()
            ])
            .unwrap()
            .is_null());
    }

    #[test]
    fn test_coalesce_single_value() {
        let f = CoalesceFunction;
        assert_eq!(
            f.evaluate(&[Value::Integer(42)]).unwrap(),
            Value::Integer(42)
        );
        assert!(f.evaluate(&[Value::null_unknown()]).unwrap().is_null());
    }

    #[test]
    fn test_coalesce_empty_error() {
        let f = CoalesceFunction;
        assert!(f.evaluate(&[]).is_err());
    }

    #[test]
    fn test_now_returns_timestamp() {
        let f = NowFunction;
        let result = f.evaluate(&[]).unwrap();
        assert!(matches!(result, Value::Timestamp(_)));
    }

    #[test]
    fn test_now_no_args() {
        let f = NowFunction;
        assert!(f.evaluate(&[Value::Integer(1)]).is_err());
    }

    #[test]
    fn test_nullif_equal() {
        let f = NullIfFunction;
        assert!(f
            .evaluate(&[Value::Integer(42), Value::Integer(42)])
            .unwrap()
            .is_null());
        assert!(f
            .evaluate(&[Value::text("hello"), Value::text("hello")])
            .unwrap()
            .is_null());
    }

    #[test]
    fn test_nullif_not_equal() {
        let f = NullIfFunction;
        assert_eq!(
            f.evaluate(&[Value::Integer(42), Value::Integer(100)])
                .unwrap(),
            Value::Integer(42)
        );
        assert_eq!(
            f.evaluate(&[Value::text("hello"), Value::text("world")])
                .unwrap(),
            Value::text("hello")
        );
    }

    #[test]
    fn test_nullif_follows_the_predicate_comparison() {
        let f = NullIfFunction;
        assert!(f
            .evaluate(&[Value::Integer(1), Value::text("1")])
            .unwrap()
            .is_null());
        assert!(f
            .evaluate(&[Value::Boolean(true), Value::text("yes")])
            .unwrap()
            .is_null());
        assert_eq!(
            f.evaluate(&[Value::Boolean(true), Value::Integer(1)])
                .unwrap(),
            Value::Boolean(true)
        );
    }

    #[test]
    fn test_nullif_with_null() {
        let f = NullIfFunction;
        // NULL == NULL in SQL comparisons for NULLIF
        assert!(f
            .evaluate(&[Value::null_unknown(), Value::null_unknown()])
            .unwrap()
            .is_null());
        assert_eq!(
            f.evaluate(&[Value::Integer(42), Value::null_unknown()])
                .unwrap(),
            Value::Integer(42)
        );
        assert!(f
            .evaluate(&[Value::null_unknown(), Value::Integer(42)])
            .unwrap()
            .is_null());
    }

    #[test]
    fn test_ifnull_first_not_null() {
        let f = IfNullFunction;
        assert_eq!(
            f.evaluate(&[Value::Integer(42), Value::Integer(100)])
                .unwrap(),
            Value::Integer(42)
        );
    }

    #[test]
    fn test_ifnull_first_null() {
        let f = IfNullFunction;
        assert_eq!(
            f.evaluate(&[Value::null_unknown(), Value::Integer(100)])
                .unwrap(),
            Value::Integer(100)
        );
    }

    #[test]
    fn test_ifnull_both_null() {
        let f = IfNullFunction;
        assert!(f
            .evaluate(&[Value::null_unknown(), Value::null_unknown()])
            .unwrap()
            .is_null());
    }

    #[test]
    fn test_ifnull_wrong_arg_count() {
        let f = IfNullFunction;
        assert!(f.evaluate(&[Value::Integer(1)]).is_err());
        assert!(f
            .evaluate(&[Value::Integer(1), Value::Integer(2), Value::Integer(3)])
            .is_err());
    }

    // ========================================================================
    // GREATEST tests
    // ========================================================================

    #[test]
    fn test_greatest_integers() {
        let f = GreatestFunction;
        assert_eq!(
            f.evaluate(&[Value::Integer(1), Value::Integer(5), Value::Integer(3)])
                .unwrap(),
            Value::Integer(5)
        );
    }

    #[test]
    fn test_greatest_floats() {
        let f = GreatestFunction;
        assert_eq!(
            f.evaluate(&[Value::Float(1.5), Value::Float(2.5), Value::Float(0.5)])
                .unwrap(),
            Value::Float(2.5)
        );
    }

    #[test]
    fn test_greatest_strings() {
        let f = GreatestFunction;
        assert_eq!(
            f.evaluate(&[
                Value::text("apple"),
                Value::text("banana"),
                Value::text("cherry")
            ])
            .unwrap(),
            Value::text("cherry")
        );
    }

    #[test]
    fn test_greatest_with_null() {
        let f = GreatestFunction;
        assert_eq!(
            f.evaluate(&[Value::Integer(1), Value::null_unknown(), Value::Integer(3)])
                .unwrap(),
            Value::Integer(3)
        );
        assert!(f
            .evaluate(&[Value::null_unknown(), Value::null_unknown()])
            .unwrap()
            .is_null());
    }

    #[test]
    fn test_greatest_single_value() {
        let f = GreatestFunction;
        assert_eq!(
            f.evaluate(&[Value::Integer(42)]).unwrap(),
            Value::Integer(42)
        );
    }

    #[test]
    fn test_greatest_empty_error() {
        let f = GreatestFunction;
        assert!(f.evaluate(&[]).is_err());
    }

    // ========================================================================
    // LEAST tests
    // ========================================================================

    #[test]
    fn test_least_integers() {
        let f = LeastFunction;
        assert_eq!(
            f.evaluate(&[Value::Integer(1), Value::Integer(5), Value::Integer(3)])
                .unwrap(),
            Value::Integer(1)
        );
    }

    #[test]
    fn test_least_floats() {
        let f = LeastFunction;
        assert_eq!(
            f.evaluate(&[Value::Float(1.5), Value::Float(2.5), Value::Float(0.5)])
                .unwrap(),
            Value::Float(0.5)
        );
    }

    #[test]
    fn test_least_strings() {
        let f = LeastFunction;
        assert_eq!(
            f.evaluate(&[
                Value::text("apple"),
                Value::text("banana"),
                Value::text("cherry")
            ])
            .unwrap(),
            Value::text("apple")
        );
    }

    #[test]
    fn test_least_with_null() {
        let f = LeastFunction;
        assert_eq!(
            f.evaluate(&[Value::Integer(1), Value::null_unknown(), Value::Integer(3)])
                .unwrap(),
            Value::Integer(1)
        );
        assert!(f
            .evaluate(&[Value::null_unknown(), Value::null_unknown()])
            .unwrap()
            .is_null());
    }

    #[test]
    fn test_least_single_value() {
        let f = LeastFunction;
        assert_eq!(
            f.evaluate(&[Value::Integer(42)]).unwrap(),
            Value::Integer(42)
        );
    }

    #[test]
    fn test_least_empty_error() {
        let f = LeastFunction;
        assert!(f.evaluate(&[]).is_err());
    }

    // ========================================================================
    // IIF tests
    // ========================================================================

    #[test]
    fn test_iif_true_condition() {
        let f = IifFunction;
        assert_eq!(
            f.evaluate(&[Value::Integer(1), Value::text("yes"), Value::text("no")])
                .unwrap(),
            Value::text("yes")
        );
    }

    #[test]
    fn test_iif_false_condition() {
        let f = IifFunction;
        assert_eq!(
            f.evaluate(&[Value::Integer(0), Value::text("yes"), Value::text("no")])
                .unwrap(),
            Value::text("no")
        );
    }

    #[test]
    fn test_iif_null_condition() {
        let f = IifFunction;
        assert_eq!(
            f.evaluate(&[Value::null_unknown(), Value::text("yes"), Value::text("no")])
                .unwrap(),
            Value::text("no")
        );
    }

    #[test]
    fn test_iif_with_numbers() {
        let f = IifFunction;
        assert_eq!(
            f.evaluate(&[Value::Integer(1), Value::Integer(100), Value::Integer(200)])
                .unwrap(),
            Value::Integer(100)
        );
    }

    #[test]
    fn test_iif_wrong_arg_count() {
        let f = IifFunction;
        assert!(f.evaluate(&[Value::Integer(1), Value::Integer(2)]).is_err());
        assert!(f
            .evaluate(&[
                Value::Integer(1),
                Value::Integer(2),
                Value::Integer(3),
                Value::Integer(4)
            ])
            .is_err());
    }

    // ========================================================================
    // JSON_EXTRACT tests
    // ========================================================================

    #[test]
    fn test_json_extract_simple() {
        let f = JsonExtractFunction;
        let json = Value::json(r#"{"name": "Alice", "age": 30}"#.to_owned());

        // Extract string
        assert_eq!(
            f.evaluate(&[json.clone(), Value::text("$.name")]).unwrap(),
            Value::text("Alice")
        );

        // Extract number
        assert_eq!(
            f.evaluate(&[json.clone(), Value::text("$.age")]).unwrap(),
            Value::Integer(30)
        );
    }

    #[test]
    fn test_json_extract_nested() {
        let f = JsonExtractFunction;
        let json = Value::json(r#"{"user": {"name": "Bob"}}"#.to_owned());

        assert_eq!(
            f.evaluate(&[json, Value::text("$.user.name")]).unwrap(),
            Value::text("Bob")
        );
    }

    #[test]
    fn test_json_extract_array() {
        let f = JsonExtractFunction;
        let json = Value::json(r#"{"items": [1, 2, 3]}"#.to_owned());

        assert_eq!(
            f.evaluate(&[json.clone(), Value::text("$.items[0]")])
                .unwrap(),
            Value::Integer(1)
        );

        assert_eq!(
            f.evaluate(&[json, Value::text("$.items[2]")]).unwrap(),
            Value::Integer(3)
        );
    }

    #[test]
    fn test_json_extract_missing_path() {
        let f = JsonExtractFunction;
        let json = Value::json(r#"{"name": "Alice"}"#.to_owned());

        assert!(f
            .evaluate(&[json, Value::text("$.missing")])
            .unwrap()
            .is_null());
    }

    // ========================================================================
    // TYPEOF tests
    // ========================================================================

    #[test]
    fn test_typeof_integer() {
        let f = TypeOfFunction;
        assert_eq!(
            f.evaluate(&[Value::Integer(123)]).unwrap(),
            Value::text("INTEGER")
        );
    }

    #[test]
    fn test_typeof_float() {
        let f = TypeOfFunction;
        assert_eq!(
            f.evaluate(&[Value::Float(3.5)]).unwrap(),
            Value::text("FLOAT")
        );
    }

    #[test]
    fn test_typeof_text() {
        let f = TypeOfFunction;
        assert_eq!(
            f.evaluate(&[Value::text("hello")]).unwrap(),
            Value::text("TEXT")
        );
    }

    #[test]
    fn test_typeof_boolean() {
        let f = TypeOfFunction;
        assert_eq!(
            f.evaluate(&[Value::Boolean(true)]).unwrap(),
            Value::text("BOOLEAN")
        );
    }

    #[test]
    fn test_typeof_null() {
        let f = TypeOfFunction;
        assert_eq!(
            f.evaluate(&[Value::null_unknown()]).unwrap(),
            Value::text("NULL")
        );
    }

    #[test]
    fn test_typeof_json() {
        let f = TypeOfFunction;
        assert_eq!(
            f.evaluate(&[Value::json("{}".to_owned())]).unwrap(),
            Value::text("JSON")
        );
    }
}
