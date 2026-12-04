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

//! String scalar functions

use crate::common::SmartString;
use crate::core::{Error, Result, Value};
use crate::functions::{
    FunctionDataType, FunctionInfo, FunctionSignature, FunctionType, NativeFn1, ScalarFunction,
};
use crate::validate_arg_count;

use super::{value_to_i64, value_to_string};

/// The most bytes a function may build a string of from a count or a
/// length (REPEAT, LPAD, RPAD) or by multiplying its input (REPLACE)
const MAX_BUILT_BYTES: usize = 10 * 1024 * 1024;

/// An error when `function` would build `bytes` bytes, asked before the
/// result or the pad's characters are allocated
fn check_built_size(function: &str, bytes: usize) -> Result<()> {
    if bytes > MAX_BUILT_BYTES {
        return Err(Error::invalid_argument(format!(
            "{function} would produce {bytes} bytes, exceeding maximum of {MAX_BUILT_BYTES} bytes"
        )));
    }
    Ok(())
}

/// The bytes of the first `chars` characters of `s`, all of it when shorter
fn prefix_bytes(s: &str, chars: usize) -> usize {
    s.char_indices().nth(chars).map_or(s.len(), |(at, _)| at)
}

/// The bytes of `count` characters of `pad` repeated, read without allocating:
/// the padding a length asks for
fn pad_bytes(pad: &str, count: usize) -> usize {
    let pad_chars = pad.chars().count();
    if pad_chars == 0 {
        return 0;
    }
    (count / pad_chars)
        .saturating_mul(pad.len())
        .saturating_add(prefix_bytes(pad, count % pad_chars))
}

// ============================================================================
// UPPER
// ============================================================================

/// UPPER function - converts a string to uppercase
#[derive(Default)]
pub struct UpperFunction;

impl UpperFunction {
    /// Native implementation with in-place mutation
    /// Uses fast ASCII path when possible, falls back to Unicode for non-ASCII
    #[inline]
    fn native(v: &mut Value) {
        match v {
            Value::Text(s) => {
                if s.is_ascii() {
                    s.make_ascii_uppercase();
                } else {
                    *v = Value::Text(s.to_uppercase());
                }
            }
            Value::Null(_) => {}
            _ => {
                let str_val = v.to_string();
                *v = Value::Text(SmartString::from_string(str_val.to_uppercase()));
            }
        }
    }

    /// For evaluate() - returns a new value
    /// Uses fast ASCII path when possible, falls back to Unicode for non-ASCII
    fn evaluate_impl(arg: &Value) -> Value {
        match arg {
            Value::Text(s) => {
                if s.is_ascii() {
                    let mut result = s.clone();
                    result.make_ascii_uppercase();
                    Value::Text(result)
                } else {
                    Value::Text(s.to_uppercase())
                }
            }
            Value::Null(_) => Value::null_unknown(),
            other => Value::Text(SmartString::from_string(other.to_string().to_uppercase())),
        }
    }
}

impl ScalarFunction for UpperFunction {
    fn name(&self) -> &str {
        "UPPER"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "UPPER",
            FunctionType::Scalar,
            "Converts a string to uppercase",
            FunctionSignature::new(FunctionDataType::String, vec![FunctionDataType::Any], 1, 1),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "UPPER", 1);
        Ok(Self::evaluate_impl(&args[0]))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(UpperFunction)
    }

    fn native_fn1(&self) -> Option<NativeFn1> {
        Some(Self::native)
    }
}

// ============================================================================
// LOWER
// ============================================================================

/// LOWER function - converts a string to lowercase
#[derive(Default)]
pub struct LowerFunction;

impl LowerFunction {
    /// Native implementation with in-place mutation
    /// Uses fast ASCII path when possible, falls back to Unicode for non-ASCII
    #[inline]
    fn native(v: &mut Value) {
        match v {
            Value::Text(s) => {
                if s.is_ascii() {
                    s.make_ascii_lowercase();
                } else {
                    *v = Value::Text(s.to_lowercase());
                }
            }
            Value::Null(_) => {}
            _ => {
                let str_val = v.to_string();
                *v = Value::Text(SmartString::from_string(str_val.to_lowercase()));
            }
        }
    }

    /// For evaluate() - returns a new value
    /// Uses fast ASCII path when possible, falls back to Unicode for non-ASCII
    fn evaluate_impl(arg: &Value) -> Value {
        match arg {
            Value::Text(s) => {
                if s.is_ascii() {
                    let mut result = s.clone();
                    result.make_ascii_lowercase();
                    Value::Text(result)
                } else {
                    Value::Text(s.to_lowercase())
                }
            }
            Value::Null(_) => Value::null_unknown(),
            other => Value::Text(SmartString::from_string(other.to_string().to_lowercase())),
        }
    }
}

impl ScalarFunction for LowerFunction {
    fn name(&self) -> &str {
        "LOWER"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "LOWER",
            FunctionType::Scalar,
            "Converts a string to lowercase",
            FunctionSignature::new(FunctionDataType::String, vec![FunctionDataType::Any], 1, 1),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "LOWER", 1);
        Ok(Self::evaluate_impl(&args[0]))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(LowerFunction)
    }

    fn native_fn1(&self) -> Option<NativeFn1> {
        Some(Self::native)
    }
}

// ============================================================================
// LENGTH
// ============================================================================

/// LENGTH function - returns the length of a string
#[derive(Default)]
pub struct LengthFunction;

impl LengthFunction {
    /// Native implementation with in-place mutation
    /// Returns character count (not byte count) for Unicode correctness
    #[inline]
    fn native(v: &mut Value) {
        let result = match v {
            Value::Text(s) => {
                // Fast path for ASCII - byte length equals char count
                let len = if s.is_ascii() {
                    s.len() as i64
                } else {
                    s.chars().count() as i64
                };
                Some(Value::Integer(len))
            }
            Value::Null(_) => None,
            _ => {
                let len = v.to_string().chars().count() as i64;
                Some(Value::Integer(len))
            }
        };
        if let Some(new_val) = result {
            *v = new_val;
        }
    }

    /// For evaluate() - returns a new value
    fn evaluate_impl(arg: &Value) -> Value {
        match arg {
            Value::Text(s) => {
                let len = if s.is_ascii() {
                    s.len() as i64
                } else {
                    s.chars().count() as i64
                };
                Value::Integer(len)
            }
            Value::Null(_) => Value::null_unknown(),
            other => Value::Integer(other.to_string().chars().count() as i64),
        }
    }
}

impl ScalarFunction for LengthFunction {
    fn name(&self) -> &str {
        "LENGTH"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "LENGTH",
            FunctionType::Scalar,
            "Returns the length of a string",
            FunctionSignature::new(FunctionDataType::Integer, vec![FunctionDataType::Any], 1, 1),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "LENGTH", 1);
        Ok(Self::evaluate_impl(&args[0]))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(LengthFunction)
    }

    fn native_fn1(&self) -> Option<NativeFn1> {
        Some(Self::native)
    }
}

// ============================================================================
// CONCAT
// ============================================================================

/// CONCAT function - concatenates multiple strings
#[derive(Default)]
pub struct ConcatFunction;

impl ScalarFunction for ConcatFunction {
    fn name(&self) -> &str {
        "CONCAT"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "CONCAT",
            FunctionType::Scalar,
            "Concatenates multiple strings",
            FunctionSignature::variadic(FunctionDataType::String, FunctionDataType::Any),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        if args.is_empty() {
            return Err(Error::invalid_argument(
                "CONCAT requires at least 1 argument",
            ));
        }

        let mut result = String::new();
        for arg in args {
            if !arg.is_null() {
                result.push_str(&value_to_string(arg));
            }
        }

        Ok(Value::Text(SmartString::from_string(result)))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(ConcatFunction)
    }
}

// ============================================================================
// SUBSTRING
// ============================================================================

/// SUBSTRING function - extracts a substring
#[derive(Default)]
pub struct SubstringFunction;

impl ScalarFunction for SubstringFunction {
    fn name(&self) -> &str {
        "SUBSTRING"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "SUBSTRING",
            FunctionType::Scalar,
            "Extracts a substring from a string",
            FunctionSignature::new(
                FunctionDataType::String,
                vec![
                    FunctionDataType::Any,
                    FunctionDataType::Integer,
                    FunctionDataType::Integer,
                ],
                2, // SUBSTRING(str, start) or SUBSTRING(str, start, length)
                3,
            ),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "SUBSTRING", 2, 3);

        if args.iter().any(Value::is_null) {
            return Ok(Value::null_unknown());
        }

        let s = value_to_string(&args[0]);
        let chars: Vec<char> = s.chars().collect();

        // SQL SUBSTRING counts from one. A start below one names a
        // position before the string, and a negative one counts back from
        // the end, so the window it opens may reach in from either side
        let start = value_to_i64(&args[1]).ok_or_else(|| {
            Error::invalid_argument("SUBSTRING start position must be an integer")
        })?;
        let len = chars.len() as i64;
        let start = if start < 0 {
            len.saturating_add(start).saturating_add(1)
        } else {
            start
        };

        // The window runs from the start for a length, or back from it for
        // a negative one, and only the part inside the string is returned
        let (from, to) = if args.len() == 3 {
            let length = value_to_i64(&args[2])
                .ok_or_else(|| Error::invalid_argument("SUBSTRING length must be an integer"))?;
            // A length near the limits runs past either end of the string,
            // which the clamp below turns into that end
            if length < 0 {
                (start.saturating_add(length), start)
            } else {
                (start, start.saturating_add(length))
            }
        } else {
            (start, len + 1)
        };
        let from = from.max(1);
        let to = to.min(len + 1);
        if to <= from {
            return Ok(Value::Text(SmartString::from("")));
        }

        let result: String = chars[(from - 1) as usize..(to - 1) as usize]
            .iter()
            .collect();

        Ok(Value::Text(SmartString::from_string(result)))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(SubstringFunction)
    }
}

// ============================================================================
// SUBSTR (alias for SUBSTRING)
// ============================================================================

/// SUBSTR function - alias for SUBSTRING for compatibility
#[derive(Default)]
pub struct SubstrFunction;

impl ScalarFunction for SubstrFunction {
    fn name(&self) -> &str {
        "SUBSTR"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "SUBSTR",
            FunctionType::Scalar,
            "Extracts a substring from a string (alias for SUBSTRING)",
            FunctionSignature::new(
                FunctionDataType::String,
                vec![
                    FunctionDataType::Any,
                    FunctionDataType::Integer,
                    FunctionDataType::Integer,
                ],
                2,
                3,
            ),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        // Delegate to SUBSTRING implementation
        SubstringFunction.evaluate(args)
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(SubstrFunction)
    }
}

// ============================================================================
// TRIM
// ============================================================================

/// TRIM function - removes leading and trailing whitespace from a string
#[derive(Default)]
pub struct TrimFunction;

impl ScalarFunction for TrimFunction {
    fn name(&self) -> &str {
        "TRIM"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "TRIM",
            FunctionType::Scalar,
            "Removes leading and trailing whitespace, or the given characters, from a string",
            FunctionSignature::new(
                FunctionDataType::String,
                vec![FunctionDataType::Any, FunctionDataType::String],
                1,
                2,
            ),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "TRIM", 1, 2);

        if args[0].is_null() || args.get(1).is_some_and(Value::is_null) {
            return Ok(Value::null_unknown());
        }

        let s = value_to_string(&args[0]);
        Ok(Value::Text(SmartString::from(match args.get(1) {
            Some(chars) => {
                let chars = value_to_string(chars);
                s.trim_matches(|c| chars.contains(c))
            }
            None => s.trim(),
        })))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(TrimFunction)
    }
}

// ============================================================================
// LTRIM
// ============================================================================

/// LTRIM function - removes leading whitespace from a string
#[derive(Default)]
pub struct LtrimFunction;

impl ScalarFunction for LtrimFunction {
    fn name(&self) -> &str {
        "LTRIM"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "LTRIM",
            FunctionType::Scalar,
            "Removes leading whitespace, or the given characters, from a string",
            FunctionSignature::new(
                FunctionDataType::String,
                vec![FunctionDataType::Any, FunctionDataType::String],
                1,
                2,
            ),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "LTRIM", 1, 2);

        if args[0].is_null() || args.get(1).is_some_and(Value::is_null) {
            return Ok(Value::null_unknown());
        }

        let s = value_to_string(&args[0]);
        Ok(Value::Text(SmartString::from(match args.get(1) {
            Some(chars) => {
                let chars = value_to_string(chars);
                s.trim_start_matches(|c| chars.contains(c))
            }
            None => s.trim_start(),
        })))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(LtrimFunction)
    }
}

// ============================================================================
// RTRIM
// ============================================================================

/// RTRIM function - removes trailing whitespace from a string
#[derive(Default)]
pub struct RtrimFunction;

impl ScalarFunction for RtrimFunction {
    fn name(&self) -> &str {
        "RTRIM"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "RTRIM",
            FunctionType::Scalar,
            "Removes trailing whitespace, or the given characters, from a string",
            FunctionSignature::new(
                FunctionDataType::String,
                vec![FunctionDataType::Any, FunctionDataType::String],
                1,
                2,
            ),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "RTRIM", 1, 2);

        if args[0].is_null() || args.get(1).is_some_and(Value::is_null) {
            return Ok(Value::null_unknown());
        }

        let s = value_to_string(&args[0]);
        Ok(Value::Text(SmartString::from(match args.get(1) {
            Some(chars) => {
                let chars = value_to_string(chars);
                s.trim_end_matches(|c| chars.contains(c))
            }
            None => s.trim_end(),
        })))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(RtrimFunction)
    }
}

// ============================================================================
// REPLACE
// ============================================================================

/// REPLACE function - replaces all occurrences of a substring with another substring
#[derive(Default)]
pub struct ReplaceFunction;

impl ScalarFunction for ReplaceFunction {
    fn name(&self) -> &str {
        "REPLACE"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "REPLACE",
            FunctionType::Scalar,
            "Replaces all occurrences of a substring with another substring",
            FunctionSignature::new(
                FunctionDataType::String,
                vec![
                    FunctionDataType::Any,
                    FunctionDataType::Any,
                    FunctionDataType::Any,
                ],
                3,
                3,
            ),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "REPLACE", 3);

        // SQL standard: any NULL argument returns NULL
        if args[0].is_null() || args[1].is_null() || args[2].is_null() {
            return Ok(Value::null_unknown());
        }

        let s = value_to_string(&args[0]);
        let from = value_to_string(&args[1]);
        let to = value_to_string(&args[2]);

        // There is nothing to find in a string that holds no characters,
        // so the subject is returned as it stands
        if from.is_empty() {
            check_built_size("REPLACE", s.len())?;
            return Ok(Value::Text(SmartString::from_string(s)));
        }
        // The matches are counted only when the subject's own size does not
        // settle the result's
        let result_bytes = if to.len() > from.len() || s.len() > MAX_BUILT_BYTES {
            let matches = s.matches(from.as_str()).count();
            if to.len() >= from.len() {
                s.len()
                    .saturating_add(matches.saturating_mul(to.len() - from.len()))
            } else {
                s.len() - matches * (from.len() - to.len())
            }
        } else {
            s.len()
        };
        check_built_size("REPLACE", result_bytes)?;

        Ok(Value::Text(SmartString::from_string(s.replace(&from, &to))))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(ReplaceFunction)
    }
}

// ============================================================================
// REGEXP_REPLACE
// ============================================================================

/// The bytes of `parts` together, held at `usize::MAX` rather than wrapped,
/// so a size past a 32-bit target's range still reads as past the limit
fn sum_bytes(parts: impl IntoIterator<Item = usize>) -> usize {
    parts.into_iter().fold(0, usize::saturating_add)
}

/// `s` with the matches of `re` replaced, every one or the first. Each piece
/// is sized before it is written, so a result that would pass the limit is
/// refused before it is allocated
fn regexp_replace(re: &regex::Regex, s: &str, replacement: &str, every: bool) -> Result<String> {
    use regex_automata::util::interpolate;

    // Room for `bytes` more, reserved at once so a match's pieces grow the
    // result once
    let fits = |result: &mut String, bytes: usize| {
        check_built_size("REGEXP_REPLACE", result.len().saturating_add(bytes))?;
        result.reserve(bytes);
        Ok::<(), Error>(())
    };
    let group_index = |name: &str| re.capture_names().position(|n| n == Some(name));
    let mut result = String::with_capacity(s.len().min(MAX_BUILT_BYTES));
    let mut last = 0;
    if replacement.contains('$') {
        // The replacement's own text and the groups it names are the same
        // for every match, so they are read once to size each match's text
        let mut groups = Vec::new();
        let literal_bytes = {
            let mut literals = String::with_capacity(replacement.len());
            interpolate::string(
                replacement,
                |group, _| groups.push(group),
                group_index,
                &mut literals,
            );
            literals.len()
        };
        for caps in re.captures_iter(s) {
            let Some(whole) = caps.get(0) else {
                continue;
            };
            let prefix = &s[last..whole.start()];
            let group_bytes = groups
                .iter()
                .map(|&group| caps.get(group).map_or(0, |m| m.len()));
            let bytes = sum_bytes([prefix.len(), literal_bytes].into_iter().chain(group_bytes));
            fits(&mut result, bytes)?;
            result.push_str(prefix);
            interpolate::string(
                replacement,
                |group, dst| dst.push_str(caps.get(group).map_or("", |m| m.as_str())),
                group_index,
                &mut result,
            );
            last = whole.end();
            if !every {
                break;
            }
        }
    } else {
        // A replacement naming no group needs only where each match is,
        // which the regex finds faster than its groups
        for found in re.find_iter(s) {
            let prefix = &s[last..found.start()];
            fits(&mut result, sum_bytes([prefix.len(), replacement.len()]))?;
            result.push_str(prefix);
            result.push_str(replacement);
            last = found.end();
            if !every {
                break;
            }
        }
    }
    fits(&mut result, s.len() - last)?;
    result.push_str(&s[last..]);
    Ok(result)
}

/// REGEXP_REPLACE function - replaces the matches of a regular expression,
/// every match unless a flags argument without `g` asks for the first
#[derive(Default)]
pub struct RegexpReplaceFunction;

impl ScalarFunction for RegexpReplaceFunction {
    fn name(&self) -> &str {
        "REGEXP_REPLACE"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "REGEXP_REPLACE",
            FunctionType::Scalar,
            "Replaces the matches of a regular expression; flags: i case-insensitive, g every match",
            FunctionSignature::new(
                FunctionDataType::String,
                vec![
                    FunctionDataType::Any,
                    FunctionDataType::Any,
                    FunctionDataType::Any,
                    FunctionDataType::Any,
                ],
                3,
                4,
            ),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "REGEXP_REPLACE", 3, 4);

        if args.iter().any(Value::is_null) {
            return Ok(Value::null_unknown());
        }

        let s = value_to_string(&args[0]);
        let pattern = value_to_string(&args[1]);
        let replacement = value_to_string(&args[2]);

        let (mut every, mut case_insensitive) = (true, false);
        if let Some(flags) = args.get(3) {
            every = false;
            for flag in value_to_string(flags).chars() {
                match flag {
                    'g' => every = true,
                    'i' => case_insensitive = true,
                    other => {
                        return Err(Error::invalid_argument(format!(
                            "REGEXP_REPLACE flag '{other}' is not one of 'i' and 'g'"
                        )));
                    }
                }
            }
        }

        let source = match case_insensitive {
            true => std::borrow::Cow::Owned(format!("(?i){pattern}")),
            false => std::borrow::Cow::Borrowed(pattern.as_str()),
        };
        let result = crate::core::pattern::with_cached_regex(&source, |re| {
            regexp_replace(re, &s, &replacement, every)
        })
        .map_err(|e| {
            Error::invalid_argument(format!("Invalid regular expression '{pattern}': {e}"))
        })??;

        Ok(Value::Text(SmartString::from_string(result)))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(RegexpReplaceFunction)
    }
}

// ============================================================================
// REVERSE
// ============================================================================

/// REVERSE function - reverses a string
#[derive(Default)]
pub struct ReverseFunction;

impl ScalarFunction for ReverseFunction {
    fn name(&self) -> &str {
        "REVERSE"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "REVERSE",
            FunctionType::Scalar,
            "Reverses a string",
            FunctionSignature::new(FunctionDataType::String, vec![FunctionDataType::Any], 1, 1),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "REVERSE", 1);

        if args[0].is_null() {
            return Ok(Value::null_unknown());
        }

        let s = value_to_string(&args[0]);
        let reversed: String = s.chars().rev().collect();
        Ok(Value::Text(SmartString::from_string(reversed)))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(ReverseFunction)
    }
}

// ============================================================================
// LEFT
// ============================================================================

/// LEFT function - returns the leftmost n characters from a string
#[derive(Default)]
pub struct LeftFunction;

impl ScalarFunction for LeftFunction {
    fn name(&self) -> &str {
        "LEFT"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "LEFT",
            FunctionType::Scalar,
            "Returns the leftmost n characters from a string",
            FunctionSignature::new(
                FunctionDataType::String,
                vec![FunctionDataType::Any, FunctionDataType::Integer],
                2,
                2,
            ),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "LEFT", 2);

        // SQL standard: any NULL argument returns NULL
        if args[0].is_null() || args[1].is_null() {
            return Ok(Value::null_unknown());
        }

        let s = value_to_string(&args[0]);
        let n = value_to_i64(&args[1])
            .ok_or_else(|| Error::invalid_argument("LEFT length must be an integer"))?;

        if n < 0 {
            return Ok(Value::Text(SmartString::from("")));
        }

        let result: String = s.chars().take(n as usize).collect();
        Ok(Value::Text(SmartString::from_string(result)))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(LeftFunction)
    }
}

// ============================================================================
// RIGHT
// ============================================================================

/// RIGHT function - returns the rightmost n characters from a string
#[derive(Default)]
pub struct RightFunction;

impl ScalarFunction for RightFunction {
    fn name(&self) -> &str {
        "RIGHT"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "RIGHT",
            FunctionType::Scalar,
            "Returns the rightmost n characters from a string",
            FunctionSignature::new(
                FunctionDataType::String,
                vec![FunctionDataType::Any, FunctionDataType::Integer],
                2,
                2,
            ),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "RIGHT", 2);

        // SQL standard: any NULL argument returns NULL
        if args[0].is_null() || args[1].is_null() {
            return Ok(Value::null_unknown());
        }

        let s = value_to_string(&args[0]);
        let n = value_to_i64(&args[1])
            .ok_or_else(|| Error::invalid_argument("RIGHT length must be an integer"))?;

        if n < 0 {
            return Ok(Value::Text(SmartString::from("")));
        }

        let chars: Vec<char> = s.chars().collect();
        let len = chars.len();
        let start = len.saturating_sub(n as usize);
        let result: String = chars[start..].iter().collect();
        Ok(Value::Text(SmartString::from_string(result)))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(RightFunction)
    }
}

// ============================================================================
// REPEAT
// ============================================================================

/// REPEAT function - repeats a string n times
#[derive(Default)]
pub struct RepeatFunction;

impl ScalarFunction for RepeatFunction {
    fn name(&self) -> &str {
        "REPEAT"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "REPEAT",
            FunctionType::Scalar,
            "Repeats a string n times",
            FunctionSignature::new(
                FunctionDataType::String,
                vec![FunctionDataType::Any, FunctionDataType::Integer],
                2,
                2,
            ),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "REPEAT", 2);

        // SQL standard: any NULL argument returns NULL
        if args[0].is_null() || args[1].is_null() {
            return Ok(Value::null_unknown());
        }

        let s = value_to_string(&args[0]);
        let n = value_to_i64(&args[1])
            .ok_or_else(|| Error::invalid_argument("REPEAT count must be an integer"))?;

        if n < 0 {
            return Ok(Value::Text(SmartString::from("")));
        }

        check_built_size("REPEAT", s.len().saturating_mul(n as usize))?;

        let result = s.repeat(n as usize);
        Ok(Value::Text(SmartString::from_string(result)))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(RepeatFunction)
    }
}

// ============================================================================
// SPLIT_PART
// ============================================================================

/// SPLIT_PART function - splits a string by delimiter and returns the nth part (1-indexed)
#[derive(Default)]
pub struct SplitPartFunction;

impl ScalarFunction for SplitPartFunction {
    fn name(&self) -> &str {
        "SPLIT_PART"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "SPLIT_PART",
            FunctionType::Scalar,
            "Splits a string by delimiter and returns the nth part (1-indexed)",
            FunctionSignature::new(
                FunctionDataType::String,
                vec![
                    FunctionDataType::Any,
                    FunctionDataType::Any,
                    FunctionDataType::Integer,
                ],
                3,
                3,
            ),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "SPLIT_PART", 3);

        // SQL standard: any NULL argument returns NULL
        if args[0].is_null() || args[1].is_null() || args[2].is_null() {
            return Ok(Value::null_unknown());
        }

        let s = value_to_string(&args[0]);
        let delimiter = value_to_string(&args[1]);
        let n = value_to_i64(&args[2])
            .ok_or_else(|| Error::invalid_argument("SPLIT_PART position must be an integer"))?;

        if n <= 0 {
            return Err(Error::invalid_argument(
                "SPLIT_PART position must be positive",
            ));
        }

        // An empty delimiter leaves the string whole, where str::split
        // would cut it between every character
        let parts: Vec<&str> = if delimiter.is_empty() {
            vec![s.as_str()]
        } else {
            s.split(&delimiter).collect()
        };
        let idx = (n - 1) as usize;

        if idx >= parts.len() {
            return Ok(Value::Text(SmartString::from("")));
        }

        Ok(Value::Text(SmartString::from(parts[idx])))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(SplitPartFunction)
    }
}

// ============================================================================
// POSITION / INSTR
// ============================================================================

/// POSITION function - returns the position of the first occurrence of a substring (1-indexed)
#[derive(Default)]
pub struct PositionFunction;

impl ScalarFunction for PositionFunction {
    fn name(&self) -> &str {
        "POSITION"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "POSITION",
            FunctionType::Scalar,
            "Returns the position of the first occurrence of a substring (1-indexed, 0 if not found)",
            FunctionSignature::new(
                FunctionDataType::Integer,
                vec![FunctionDataType::Any, FunctionDataType::Any],
                2,
                2,
            ),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "POSITION", 2);

        if args[0].is_null() || args[1].is_null() {
            return Ok(Value::null_unknown());
        }

        let substring = value_to_string(&args[0]);
        let s = value_to_string(&args[1]);

        // Find position (1-indexed), return 0 if not found
        match s.find(&substring) {
            Some(pos) => {
                // Convert byte position to char position (1-indexed)
                let char_pos = s[..pos].chars().count() + 1;
                Ok(Value::Integer(char_pos as i64))
            }
            None => Ok(Value::Integer(0)),
        }
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(PositionFunction)
    }
}

/// INSTR function - alias for POSITION with arguments reversed (string, substring)
#[derive(Default)]
pub struct InstrFunction;

impl ScalarFunction for InstrFunction {
    fn name(&self) -> &str {
        "INSTR"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "INSTR",
            FunctionType::Scalar,
            "Returns the position of the first occurrence of a substring (1-indexed, 0 if not found)",
            FunctionSignature::new(
                FunctionDataType::Integer,
                vec![FunctionDataType::Any, FunctionDataType::Any],
                2,
                2,
            ),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "INSTR", 2);

        if args[0].is_null() || args[1].is_null() {
            return Ok(Value::null_unknown());
        }

        let s = value_to_string(&args[0]);
        let substring = value_to_string(&args[1]);

        // Find position (1-indexed), return 0 if not found
        match s.find(&substring) {
            Some(pos) => {
                // Convert byte position to char position (1-indexed)
                let char_pos = s[..pos].chars().count() + 1;
                Ok(Value::Integer(char_pos as i64))
            }
            None => Ok(Value::Integer(0)),
        }
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(InstrFunction)
    }
}

// ============================================================================
// LOCATE
// ============================================================================

/// LOCATE function - returns the position of a substring in a string
/// LOCATE(substring, string [, start_position])
/// MySQL-compatible function with substring first, then string
#[derive(Default)]
pub struct LocateFunction;

impl ScalarFunction for LocateFunction {
    fn name(&self) -> &str {
        "LOCATE"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "LOCATE",
            FunctionType::Scalar,
            "Returns the position of the first occurrence of a substring (1-indexed, 0 if not found)",
            FunctionSignature::new(
                FunctionDataType::Integer,
                vec![
                    FunctionDataType::Any,
                    FunctionDataType::Any,
                    FunctionDataType::Integer,
                ],
                2,
                3,
            ),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "LOCATE", 2, 3);

        if args[0].is_null() || args[1].is_null() {
            return Ok(Value::null_unknown());
        }

        let substring = value_to_string(&args[0]);
        let s = value_to_string(&args[1]);

        // Handle optional start position (1-indexed)
        let start_pos = if args.len() == 3 {
            if args[2].is_null() {
                return Ok(Value::null_unknown());
            }
            let pos = match value_to_i64(&args[2]) {
                Some(p) => p,
                None => {
                    return Err(Error::invalid_argument(
                        "LOCATE start position must be an integer",
                    ))
                }
            };
            if pos < 1 {
                1usize
            } else {
                pos as usize
            }
        } else {
            1
        };

        // Convert start_pos from 1-indexed character position to byte offset
        if start_pos > 1 {
            // Find the byte offset for the character position
            let char_offset = start_pos - 1;
            let byte_offset: usize = s.chars().take(char_offset).map(|c| c.len_utf8()).sum();

            if byte_offset >= s.len() {
                return Ok(Value::Integer(0));
            }

            // Search in the substring starting from byte_offset
            match s[byte_offset..].find(&substring) {
                Some(pos) => {
                    // Convert byte position to char position, add the offset
                    let char_pos = s[byte_offset..byte_offset + pos].chars().count() + start_pos;
                    Ok(Value::Integer(char_pos as i64))
                }
                None => Ok(Value::Integer(0)),
            }
        } else {
            // Search from the beginning
            match s.find(&substring) {
                Some(pos) => {
                    // Convert byte position to char position (1-indexed)
                    let char_pos = s[..pos].chars().count() + 1;
                    Ok(Value::Integer(char_pos as i64))
                }
                None => Ok(Value::Integer(0)),
            }
        }
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(LocateFunction)
    }
}

// ============================================================================
// LPAD
// ============================================================================

/// LPAD function - left-pads a string to a specified length
#[derive(Default)]
pub struct LpadFunction;

impl ScalarFunction for LpadFunction {
    fn name(&self) -> &str {
        "LPAD"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "LPAD",
            FunctionType::Scalar,
            "Left-pads a string to a specified length",
            FunctionSignature::new(
                FunctionDataType::String,
                vec![
                    FunctionDataType::Any,
                    FunctionDataType::Integer,
                    FunctionDataType::Any,
                ],
                2,
                3,
            ),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "LPAD", 2, 3);

        // SQL standard: NULL in required args returns NULL
        if args[0].is_null() || args[1].is_null() {
            return Ok(Value::null_unknown());
        }
        // Third argument (pad string) being NULL also returns NULL
        if args.len() == 3 && args[2].is_null() {
            return Ok(Value::null_unknown());
        }

        let s = value_to_string(&args[0]);
        let len = value_to_i64(&args[1])
            .ok_or_else(|| Error::invalid_argument("LPAD length must be an integer"))?;

        if len < 0 {
            return Ok(Value::Text(SmartString::from("")));
        }

        let target_len = len as usize;
        let pad_str = if args.len() == 3 {
            value_to_string(&args[2])
        } else {
            " ".to_string()
        };

        let current_len = s.chars().count();
        if current_len >= target_len {
            let kept = prefix_bytes(&s, target_len);
            check_built_size("LPAD", kept)?;
            return Ok(Value::Text(SmartString::from(&s[..kept])));
        }

        let pad_needed = target_len - current_len;
        let padding = pad_bytes(&pad_str, pad_needed);
        check_built_size("LPAD", s.len().saturating_add(padding))?;
        let pad_chars: Vec<char> = pad_str.chars().collect();
        let mut result = String::with_capacity(s.len() + padding);

        // Build padding
        if !pad_chars.is_empty() {
            for pad_idx in 0..pad_needed {
                result.push(pad_chars[pad_idx % pad_chars.len()]);
            }
        }

        result.push_str(&s);
        Ok(Value::Text(SmartString::from_string(result)))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(LpadFunction)
    }
}

// ============================================================================
// RPAD
// ============================================================================

/// RPAD function - right-pads a string to a specified length
#[derive(Default)]
pub struct RpadFunction;

impl ScalarFunction for RpadFunction {
    fn name(&self) -> &str {
        "RPAD"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "RPAD",
            FunctionType::Scalar,
            "Right-pads a string to a specified length",
            FunctionSignature::new(
                FunctionDataType::String,
                vec![
                    FunctionDataType::Any,
                    FunctionDataType::Integer,
                    FunctionDataType::Any,
                ],
                2,
                3,
            ),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "RPAD", 2, 3);

        // SQL standard: NULL in required args returns NULL
        if args[0].is_null() || args[1].is_null() {
            return Ok(Value::null_unknown());
        }
        // Third argument (pad string) being NULL also returns NULL
        if args.len() == 3 && args[2].is_null() {
            return Ok(Value::null_unknown());
        }

        let s = value_to_string(&args[0]);
        let len = value_to_i64(&args[1])
            .ok_or_else(|| Error::invalid_argument("RPAD length must be an integer"))?;

        if len < 0 {
            return Ok(Value::Text(SmartString::from("")));
        }

        let target_len = len as usize;
        let pad_str = if args.len() == 3 {
            value_to_string(&args[2])
        } else {
            " ".to_string()
        };

        let current_len = s.chars().count();
        if current_len >= target_len {
            let kept = prefix_bytes(&s, target_len);
            check_built_size("RPAD", kept)?;
            return Ok(Value::Text(SmartString::from(&s[..kept])));
        }

        let pad_needed = target_len - current_len;
        let padding = pad_bytes(&pad_str, pad_needed);
        check_built_size("RPAD", s.len().saturating_add(padding))?;
        let pad_chars: Vec<char> = pad_str.chars().collect();
        // Pre-allocate with capacity to avoid reallocations
        let mut result = String::with_capacity(s.len() + padding);
        result.push_str(&s);

        // Build padding
        if !pad_chars.is_empty() {
            for pad_idx in 0..pad_needed {
                result.push(pad_chars[pad_idx % pad_chars.len()]);
            }
        }

        Ok(Value::Text(SmartString::from_string(result)))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(RpadFunction)
    }
}

// ============================================================================
// CHAR - Convert ASCII code to character
// ============================================================================

/// CHAR function - returns the character for an ASCII code
#[derive(Default)]
pub struct CharFunction;

impl ScalarFunction for CharFunction {
    fn name(&self) -> &str {
        "CHAR"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "CHAR",
            FunctionType::Scalar,
            "Returns the character for an ASCII code",
            FunctionSignature::new(
                FunctionDataType::String,
                vec![FunctionDataType::Integer],
                1,
                1,
            ),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "CHAR", 1);

        if args[0].is_null() {
            return Ok(Value::null_unknown());
        }

        let code = match &args[0] {
            Value::Integer(n) => *n,
            Value::Float(f) => crate::core::integer::integer_from_float(*f)?,
            _ => {
                return Err(Error::invalid_argument("CHAR requires an integer argument"));
            }
        };

        // Convert ASCII/Unicode code point to character
        if !(0..=0x10FFFF).contains(&code) {
            return Ok(Value::null_unknown());
        }

        match char::from_u32(code as u32) {
            Some(c) => Ok(Value::Text(SmartString::from_string(c.to_string()))),
            None => Ok(Value::null_unknown()),
        }
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(CharFunction)
    }
}

// ============================================================================
// CHAR_LENGTH / CHARACTER_LENGTH
// ============================================================================

/// CHAR_LENGTH function - returns the number of characters in a string (alias for LENGTH)
#[derive(Default)]
pub struct CharLengthFunction;

impl ScalarFunction for CharLengthFunction {
    fn name(&self) -> &str {
        "CHAR_LENGTH"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "CHAR_LENGTH",
            FunctionType::Scalar,
            "Returns the number of characters in a string",
            FunctionSignature::new(FunctionDataType::Integer, vec![FunctionDataType::Any], 1, 1),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "CHAR_LENGTH", 1);

        if args[0].is_null() {
            return Ok(Value::null_unknown());
        }

        let s = value_to_string(&args[0]);
        Ok(Value::Integer(s.chars().count() as i64))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(CharLengthFunction)
    }
}

// ============================================================================
// CONCAT_WS - Concatenate With Separator
// ============================================================================

/// CONCAT_WS function - concatenates strings with a separator
#[derive(Default)]
pub struct ConcatWsFunction;

impl ScalarFunction for ConcatWsFunction {
    fn name(&self) -> &str {
        "CONCAT_WS"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "CONCAT_WS",
            FunctionType::Scalar,
            "Concatenates strings with a separator (first argument is separator)",
            FunctionSignature::variadic(FunctionDataType::String, FunctionDataType::Any),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        if args.len() < 2 {
            return Err(Error::invalid_argument(
                "CONCAT_WS requires at least 2 arguments (separator and at least one string)",
            ));
        }

        // First argument is the separator - if NULL, return NULL
        if args[0].is_null() {
            return Ok(Value::null_unknown());
        }

        let separator = value_to_string(&args[0]);

        // Collect non-NULL values
        let parts: Vec<String> = args[1..]
            .iter()
            .filter(|arg| !arg.is_null())
            .map(value_to_string)
            .collect();

        Ok(Value::Text(SmartString::from_string(
            parts.join(&separator),
        )))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(ConcatWsFunction)
    }
}

// ============================================================================
// STRPOS - String Position (PostgreSQL style)
// ============================================================================

/// STRPOS function - returns the position of a substring in a string (1-indexed)
/// This is the PostgreSQL-style function: STRPOS(string, substring)
#[derive(Default)]
pub struct StrposFunction;

impl ScalarFunction for StrposFunction {
    fn name(&self) -> &str {
        "STRPOS"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "STRPOS",
            FunctionType::Scalar,
            "Returns the position of a substring in a string (1-indexed, 0 if not found)",
            FunctionSignature::new(
                FunctionDataType::Integer,
                vec![FunctionDataType::Any, FunctionDataType::Any],
                2,
                2,
            ),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "STRPOS", 2);

        if args[0].is_null() || args[1].is_null() {
            return Ok(Value::null_unknown());
        }

        let s = value_to_string(&args[0]);
        let substring = value_to_string(&args[1]);

        // Find position (1-indexed), return 0 if not found
        match s.find(&substring) {
            Some(pos) => {
                // Convert byte position to char position (1-indexed)
                let char_pos = s[..pos].chars().count() + 1;
                Ok(Value::Integer(char_pos as i64))
            }
            None => Ok(Value::Integer(0)),
        }
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(StrposFunction)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sum_bytes_holds_at_the_maximum() {
        assert_eq!(sum_bytes([1, 2, 3]), 6);
        assert_eq!(sum_bytes([usize::MAX - 1, 1]), usize::MAX);
        assert_eq!(sum_bytes([usize::MAX, 1, usize::MAX]), usize::MAX);
        assert_eq!(
            sum_bytes(std::iter::repeat_n(usize::MAX / 2, 3)),
            usize::MAX
        );
        assert!(check_built_size("REGEXP_REPLACE", sum_bytes([usize::MAX, 1])).is_err());
    }

    #[test]
    fn test_upper() {
        let f = UpperFunction;
        assert_eq!(
            f.evaluate(&[Value::text("hello")]).unwrap(),
            Value::text("HELLO")
        );
        assert_eq!(
            f.evaluate(&[Value::text("HeLLo WoRLd")]).unwrap(),
            Value::text("HELLO WORLD")
        );
        assert!(f.evaluate(&[Value::null_unknown()]).unwrap().is_null());
    }

    #[test]
    fn test_lower() {
        let f = LowerFunction;
        assert_eq!(
            f.evaluate(&[Value::text("HELLO")]).unwrap(),
            Value::text("hello")
        );
        assert_eq!(
            f.evaluate(&[Value::text("HeLLo WoRLd")]).unwrap(),
            Value::text("hello world")
        );
        assert!(f.evaluate(&[Value::null_unknown()]).unwrap().is_null());
    }

    #[test]
    fn test_length() {
        let f = LengthFunction;
        assert_eq!(
            f.evaluate(&[Value::text("hello")]).unwrap(),
            Value::Integer(5)
        );
        assert_eq!(f.evaluate(&[Value::text("")]).unwrap(), Value::Integer(0));
        assert!(f.evaluate(&[Value::null_unknown()]).unwrap().is_null());
        // Unicode characters
        assert_eq!(
            f.evaluate(&[Value::text("héllo")]).unwrap(),
            Value::Integer(5)
        );
    }

    #[test]
    fn test_concat() {
        let f = ConcatFunction;
        assert_eq!(
            f.evaluate(&[Value::text("hello"), Value::text(" "), Value::text("world")])
                .unwrap(),
            Value::text("hello world")
        );
        // NULL values are ignored
        assert_eq!(
            f.evaluate(&[
                Value::text("hello"),
                Value::null_unknown(),
                Value::text("world")
            ])
            .unwrap(),
            Value::text("helloworld")
        );
        // Mixed types
        assert_eq!(
            f.evaluate(&[Value::text("count: "), Value::Integer(42)])
                .unwrap(),
            Value::text("count: 42")
        );
    }

    #[test]
    fn test_substring() {
        let f = SubstringFunction;
        // Basic extraction
        assert_eq!(
            f.evaluate(&[
                Value::text("hello world"),
                Value::Integer(1),
                Value::Integer(5)
            ])
            .unwrap(),
            Value::text("hello")
        );
        // From middle
        assert_eq!(
            f.evaluate(&[
                Value::text("hello world"),
                Value::Integer(7),
                Value::Integer(5)
            ])
            .unwrap(),
            Value::text("world")
        );
        // Without length (to end)
        assert_eq!(
            f.evaluate(&[Value::text("hello world"), Value::Integer(7)])
                .unwrap(),
            Value::text("world")
        );
        // Start beyond string length
        assert_eq!(
            f.evaluate(&[Value::text("hello"), Value::Integer(100), Value::Integer(5)])
                .unwrap(),
            Value::text("")
        );
        // NULL input
        assert!(f
            .evaluate(&[Value::null_unknown(), Value::Integer(1), Value::Integer(5)])
            .unwrap()
            .is_null());
    }
}

// ============================================================================
// STARTS_WITH
// ============================================================================

/// STARTS_WITH function - checks if a string starts with a prefix
#[derive(Default)]
pub struct StartsWithFunction;

impl ScalarFunction for StartsWithFunction {
    fn name(&self) -> &str {
        "STARTS_WITH"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "STARTS_WITH",
            FunctionType::Scalar,
            "Returns true if string starts with prefix",
            FunctionSignature::new(
                FunctionDataType::Boolean,
                vec![FunctionDataType::String, FunctionDataType::String],
                2,
                2,
            ),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "STARTS_WITH", 2);

        if args[0].is_null() || args[1].is_null() {
            return Ok(Value::null_unknown());
        }

        let s = value_to_string(&args[0]);
        let prefix = value_to_string(&args[1]);
        Ok(Value::Boolean(s.starts_with(prefix.as_str())))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(StartsWithFunction)
    }
}

// ============================================================================
// ENDS_WITH
// ============================================================================

/// ENDS_WITH function - checks if a string ends with a suffix
#[derive(Default)]
pub struct EndsWithFunction;

impl ScalarFunction for EndsWithFunction {
    fn name(&self) -> &str {
        "ENDS_WITH"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "ENDS_WITH",
            FunctionType::Scalar,
            "Returns true if string ends with suffix",
            FunctionSignature::new(
                FunctionDataType::Boolean,
                vec![FunctionDataType::String, FunctionDataType::String],
                2,
                2,
            ),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "ENDS_WITH", 2);

        if args[0].is_null() || args[1].is_null() {
            return Ok(Value::null_unknown());
        }

        let s = value_to_string(&args[0]);
        let suffix = value_to_string(&args[1]);
        Ok(Value::Boolean(s.ends_with(suffix.as_str())))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(EndsWithFunction)
    }
}

// ============================================================================
// CONTAINS
// ============================================================================

/// CONTAINS function - checks if a string contains a substring
#[derive(Default)]
pub struct ContainsFunction;

impl ScalarFunction for ContainsFunction {
    fn name(&self) -> &str {
        "CONTAINS"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo::new(
            "CONTAINS",
            FunctionType::Scalar,
            "Returns true if string contains substring",
            FunctionSignature::new(
                FunctionDataType::Boolean,
                vec![FunctionDataType::String, FunctionDataType::String],
                2,
                2,
            ),
        )
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        validate_arg_count!(args, "CONTAINS", 2);

        if args[0].is_null() || args[1].is_null() {
            return Ok(Value::null_unknown());
        }

        let s = value_to_string(&args[0]);
        let substr = value_to_string(&args[1]);
        Ok(Value::Boolean(s.contains(substr.as_str())))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(ContainsFunction)
    }
}
