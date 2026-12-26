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

use std::cmp::Ordering;

use crate::core::{DataType, Row, Value};
use crate::executor::operators::index_nested_loop::ColumnSource;
use crate::expr::constant::{extract_literal_value, string_to_datatype, value_to_expression};
use crate::parser::ast::{
    BooleanLiteral, Expression, FloatLiteral, FunctionCall, Identifier, InfixExpression,
    IntegerLiteral, NullLiteral, QualifiedIdentifier, StringLiteral,
};
use crate::parser::comparison::expressions_equivalent;
use crate::parser::reads::expression_contains_aggregate;
use crate::parser::text::{dummy_token, expression_to_string, qualified as qualified_name};
use crate::parser::token::{Position, TokenType};

use super::join::create_column_identifier;
use super::*;

fn ident(name: &str) -> Expression {
    Expression::Identifier(Identifier {
        value: name.into(),
        value_lower: name.to_lowercase().into(),
        position: Position::default(),
        quoted: false,
    })
}

fn qualified(qualifier: &str, name: &str) -> Expression {
    let (Expression::Identifier(q), Expression::Identifier(n)) = (ident(qualifier), ident(name))
    else {
        unreachable!()
    };
    Expression::QualifiedIdentifier(QualifiedIdentifier {
        qualifier: q,
        name: n,
    })
}

/// Column names fold case the Unicode way, and when two columns share
/// a name the later one wins, as the column index map always did.
#[test]
fn test_join_projection_folds_unicode_and_prefers_the_later_duplicate() {
    let outer = vec![qualified_name("u", "ÄNAME"), qualified_name("u", "x")];
    let inner = vec![qualified_name("o", "x"), "x".to_string()];

    let proj = compute_join_projection(&[qualified("u", "äname")], &outer, &inner)
        .expect("Unicode-folded name must resolve");
    assert!(matches!(proj.columns[0], ColumnSource::Outer(0)));

    // bare `x`: exact matches only the unqualified inner column
    let proj = compute_join_projection(&[ident("x")], &outer, &inner).unwrap();
    assert!(matches!(proj.columns[0], ColumnSource::Inner(1)));

    // `s.x` is not a full name; the bare fallback finds the exact `x`
    let proj = compute_join_projection(&[qualified("s", "x")], &outer, &inner).unwrap();
    assert!(matches!(proj.columns[0], ColumnSource::Inner(1)));
    // without an exact `x`, two columns qualifying `x` are ambiguous
    let two = vec![qualified_name("u", "x"), qualified_name("o", "x")];
    assert!(compute_join_projection(&[ident("x")], &two, &[]).is_none());

    // duplicate full names: the later one wins
    let dup = vec!["v".to_string(), "v".to_string()];
    let proj = compute_join_projection(&[ident("v")], &dup, &[]).unwrap();
    assert!(matches!(proj.columns[0], ColumnSource::Outer(1)));
}

/// A quoted alias may contain a dot; `"a.b".x` must match the column
/// `x` of `a.b` and not fall back to a bare `x` elsewhere.
#[test]
fn test_join_projection_keeps_dots_inside_a_qualifier() {
    let outer = vec!["x".to_string()];
    let inner = vec![qualified_name("a.b", "id"), qualified_name("a.b", "x")];
    let proj = compute_join_projection(&[qualified("a.b", "x")], &outer, &inner).unwrap();
    assert!(matches!(proj.columns[0], ColumnSource::Inner(1)));

    let unicode = vec![qualified_name("Ä.b", "x")];
    let proj = compute_join_projection(&[qualified("ä.b", "x")], &unicode, &[]).unwrap();
    assert!(matches!(proj.columns[0], ColumnSource::Outer(0)));
}

// ============================================================================
// Token Creation Tests
// ============================================================================

#[test]
fn test_dummy_token_integer() {
    let token = dummy_token("42", TokenType::Integer);
    assert_eq!(token.literal, "42");
    assert_eq!(token.token_type, TokenType::Integer);
}

#[test]
fn test_dummy_token_string() {
    let token = dummy_token("hello", TokenType::String);
    assert_eq!(token.literal, "hello");
    assert_eq!(token.token_type, TokenType::String);
}

// ============================================================================
// Value to Expression Tests
// ============================================================================

#[test]
fn test_value_to_expression_integer() {
    let expr = value_to_expression(&Value::Integer(42));
    match expr {
        Expression::IntegerLiteral(lit) => assert_eq!(lit.value, 42),
        _ => panic!("Expected IntegerLiteral"),
    }
}

#[test]
fn test_value_to_expression_float() {
    let expr = value_to_expression(&Value::Float(3.5));
    match expr {
        Expression::FloatLiteral(lit) => assert!((lit.value - 3.5).abs() < f64::EPSILON),
        _ => panic!("Expected FloatLiteral"),
    }
}

#[test]
fn test_value_to_expression_text() {
    let expr = value_to_expression(&Value::Text("hello".into()));
    match expr {
        Expression::StringLiteral(lit) => assert_eq!(lit.value, "hello"),
        _ => panic!("Expected StringLiteral"),
    }
}

#[test]
fn test_value_to_expression_boolean() {
    let expr_true = value_to_expression(&Value::Boolean(true));
    match expr_true {
        Expression::BooleanLiteral(lit) => assert!(lit.value),
        _ => panic!("Expected BooleanLiteral"),
    }

    let expr_false = value_to_expression(&Value::Boolean(false));
    match expr_false {
        Expression::BooleanLiteral(lit) => assert!(!lit.value),
        _ => panic!("Expected BooleanLiteral"),
    }
}

#[test]
fn test_value_to_expression_null() {
    let expr = value_to_expression(&Value::Null(DataType::Integer));
    match expr {
        Expression::NullLiteral(_) => {}
        _ => panic!("Expected NullLiteral"),
    }
}

// ============================================================================
// Column Index Map Tests
// ============================================================================

#[test]
fn test_build_column_index_map() {
    let columns = vec!["ID".to_string(), "Name".to_string(), "Age".to_string()];
    let map = build_column_index_map(&columns);

    assert_eq!(map.get("id"), Some(&0));
    assert_eq!(map.get("name"), Some(&1));
    assert_eq!(map.get("age"), Some(&2));
    assert_eq!(map.get("unknown"), None);
}

#[test]
fn test_build_column_index_map_base_names() {
    let column = qualified_name;
    let columns = vec![
        column("T", "Val"),
        column("t", "ID"),
        column("u", "id"),
        column("U", "Name"),
        "name".to_string(),
    ];
    let map = build_column_index_map(&columns);

    assert_eq!(map.get(column("t", "val").as_str()), Some(&0));
    assert_eq!(map.get("val"), Some(&0), "a base one table has");
    assert_eq!(map.get("id"), None, "a base two tables have");
    assert_eq!(map.get("name"), Some(&4), "a column's own name wins");
}

#[test]
fn test_build_column_index_map_empty() {
    let columns: Vec<String> = vec![];
    let map = build_column_index_map(&columns);
    assert!(map.is_empty());
}

// ============================================================================
// Hashing Tests
// ============================================================================

#[test]
fn test_hash_row() {
    let row1 = Row::from(vec![Value::Integer(1), Value::Text("a".into())]);
    let row2 = Row::from(vec![Value::Integer(1), Value::Text("a".into())]);
    let row3 = Row::from(vec![Value::Integer(2), Value::Text("a".into())]);

    assert_eq!(hash_row(&row1), hash_row(&row2));
    assert_ne!(hash_row(&row1), hash_row(&row3));
}

// ============================================================================
// Value Comparison Tests
// ============================================================================

#[test]
fn test_values_equal_integers() {
    assert!(values_equal(&Value::Integer(42), &Value::Integer(42)));
    assert!(!values_equal(&Value::Integer(42), &Value::Integer(43)));
}

#[test]
fn test_values_equal_floats() {
    assert!(values_equal(&Value::Float(3.5), &Value::Float(3.5)));
    assert!(!values_equal(&Value::Float(3.5), &Value::Float(3.6)));
}

#[test]
fn test_values_equal_text() {
    assert!(values_equal(
        &Value::Text("hello".into()),
        &Value::Text("hello".into())
    ));
    assert!(!values_equal(
        &Value::Text("hello".into()),
        &Value::Text("world".into())
    ));
}

#[test]
fn test_values_equal_null() {
    // NULL != NULL in SQL
    assert!(!values_equal(
        &Value::Null(DataType::Integer),
        &Value::Null(DataType::Integer)
    ));
}

#[test]
fn test_values_equal_cross_type_numeric() {
    assert!(values_equal(&Value::Integer(42), &Value::Float(42.0)));
    assert!(values_equal(&Value::Float(42.0), &Value::Integer(42)));
}

#[test]
fn test_compare_values_integers() {
    assert_eq!(
        compare_values(&Value::Integer(1), &Value::Integer(2)),
        Ordering::Less
    );
    assert_eq!(
        compare_values(&Value::Integer(2), &Value::Integer(1)),
        Ordering::Greater
    );
    assert_eq!(
        compare_values(&Value::Integer(1), &Value::Integer(1)),
        Ordering::Equal
    );
}

#[test]
fn test_compare_values_text() {
    assert_eq!(
        compare_values(&Value::Text("a".into()), &Value::Text("b".into())),
        Ordering::Less
    );
    assert_eq!(
        compare_values(&Value::Text("b".into()), &Value::Text("a".into())),
        Ordering::Greater
    );
}

#[test]
fn test_compare_values_null_last() {
    // NULL sorts last
    assert_eq!(
        compare_values(&Value::Null(DataType::Integer), &Value::Integer(1)),
        Ordering::Greater
    );
    assert_eq!(
        compare_values(&Value::Integer(1), &Value::Null(DataType::Integer)),
        Ordering::Less
    );
}

// ============================================================================
// Row Equality Tests
// ============================================================================

#[test]
fn test_rows_equal() {
    let row1 = Row::from(vec![Value::Integer(1), Value::Text("a".into())]);
    let row2 = Row::from(vec![Value::Integer(1), Value::Text("a".into())]);
    let row3 = Row::from(vec![Value::Integer(2), Value::Text("a".into())]);

    assert!(rows_equal(&row1, &row2));
    assert!(!rows_equal(&row1, &row3));
}

#[test]
fn test_rows_equal_different_lengths() {
    let row1 = Row::from(vec![Value::Integer(1)]);
    let row2 = Row::from(vec![Value::Integer(1), Value::Integer(2)]);

    assert!(!rows_equal(&row1, &row2));
}

// ============================================================================
// Column Name Extraction Tests
// ============================================================================

#[test]
fn test_extract_column_name_identifier() {
    let expr = Expression::Identifier(Identifier::new(
        dummy_token("name", TokenType::Identifier),
        "name".to_string(),
    ));
    assert_eq!(extract_column_name(&expr), Some("name".to_string()));
}

#[test]
fn test_extract_column_name_qualified() {
    let expr = Expression::QualifiedIdentifier(QualifiedIdentifier {
        qualifier: Identifier::new(dummy_token("t", TokenType::Identifier), "t".to_string()),
        name: Identifier::new(dummy_token("col", TokenType::Identifier), "col".to_string()),
    });
    assert_eq!(extract_column_name(&expr), Some("col".to_string()));
}

#[test]
fn test_extract_column_name_literal() {
    let expr = Expression::IntegerLiteral(IntegerLiteral {
        token: dummy_token("42", TokenType::Integer),
        value: 42,
    });
    assert_eq!(extract_column_name(&expr), None);
}

// ============================================================================
// Literal Value Extraction Tests
// ============================================================================

#[test]
fn test_extract_literal_value_integer() {
    let expr = Expression::IntegerLiteral(IntegerLiteral {
        token: dummy_token("42", TokenType::Integer),
        value: 42,
    });
    assert_eq!(extract_literal_value(&expr), Some(Value::Integer(42)));
}

#[test]
fn test_extract_literal_value_float() {
    let expr = Expression::FloatLiteral(FloatLiteral {
        token: dummy_token("3.5", TokenType::Float),
        value: 3.5,
    });
    match extract_literal_value(&expr) {
        Some(Value::Float(f)) => assert!((f - 3.5).abs() < f64::EPSILON),
        _ => panic!("Expected Float"),
    }
}

#[test]
fn test_extract_literal_value_string() {
    let expr = Expression::StringLiteral(StringLiteral {
        token: dummy_token("'hello'", TokenType::String),
        value: "hello".into(),
        type_hint: None,
    });
    assert_eq!(
        extract_literal_value(&expr),
        Some(Value::Text("hello".into()))
    );
}

#[test]
fn test_extract_literal_value_boolean() {
    let expr = Expression::BooleanLiteral(BooleanLiteral {
        token: dummy_token("TRUE", TokenType::Keyword),
        value: true,
    });
    assert_eq!(extract_literal_value(&expr), Some(Value::Boolean(true)));
}

#[test]
fn test_extract_literal_value_null() {
    let expr = Expression::NullLiteral(NullLiteral {
        token: dummy_token("NULL", TokenType::Keyword),
    });
    match extract_literal_value(&expr) {
        Some(Value::Null(_)) => {}
        _ => panic!("Expected Null"),
    }
}

// ============================================================================
// Base Column Name Tests
// ============================================================================

#[test]
fn test_extract_base_column_name_simple() {
    assert_eq!(extract_base_column_name("column"), "column");
    assert_eq!(extract_base_column_name("COLUMN"), "column");
}

#[test]
fn test_extract_base_column_name_qualified() {
    assert_eq!(
        extract_base_column_name(&qualified_name("table", "column")),
        "column"
    );
    assert_eq!(
        extract_base_column_name(&qualified_name("TABLE", "COLUMN")),
        "column"
    );
}

#[test]
fn test_extract_base_column_name_keeps_the_dots_of_a_name() {
    assert_eq!(extract_base_column_name("a.b.c"), "a.b.c");
    assert_eq!(
        extract_base_column_name(&qualified_name("a.b", "c.d")),
        "c.d"
    );
}

// ============================================================================
// Find Column Index Tests
// ============================================================================

#[test]
fn test_find_column_index_exact_match() {
    let columns = vec!["id".to_string(), "name".to_string(), "age".to_string()];
    assert_eq!(
        find_column_index(&(None, "id".to_string()), &columns),
        Some(0)
    );
    assert_eq!(
        find_column_index(&(None, "name".to_string()), &columns),
        Some(1)
    );
}

#[test]
fn test_find_column_index_qualified_match() {
    let columns = vec![qualified_name("t", "id"), qualified_name("t", "name")];
    assert_eq!(
        find_column_index(&(Some("t".to_string()), "id".to_string()), &columns),
        Some(0)
    );
}

#[test]
fn test_find_column_index_suffix_match() {
    let columns = vec![qualified_name("t1", "id"), qualified_name("t1", "name")];
    // Without qualifier, can match suffix
    assert_eq!(
        find_column_index(&(None, "id".to_string()), &columns),
        Some(0)
    );
}

#[test]
fn test_find_column_index_not_found() {
    let columns = vec!["id".to_string(), "name".to_string()];
    assert_eq!(
        find_column_index(&(None, "unknown".to_string()), &columns),
        None
    );
}

// ============================================================================
// Expression Contains Aggregate Tests
// ============================================================================

#[test]
fn test_expression_contains_aggregate_count() {
    let expr = Expression::FunctionCall(Box::new(FunctionCall {
        token: dummy_token("COUNT", TokenType::Identifier),
        function: "COUNT".into(),
        arguments: vec![Expression::Identifier(Identifier::new(
            dummy_token("*", TokenType::Operator),
            "*".to_string(),
        ))],
        is_distinct: false,
        order_by: vec![],
        filter: None,
    }));
    assert!(expression_contains_aggregate(&expr));
}

#[test]
fn test_expression_contains_aggregate_non_aggregate() {
    let expr = Expression::FunctionCall(Box::new(FunctionCall {
        token: dummy_token("UPPER", TokenType::Identifier),
        function: "UPPER".into(),
        arguments: vec![Expression::Identifier(Identifier::new(
            dummy_token("name", TokenType::Identifier),
            "name".to_string(),
        ))],
        is_distinct: false,
        order_by: vec![],
        filter: None,
    }));
    assert!(!expression_contains_aggregate(&expr));
}

#[test]
fn test_expression_contains_aggregate_identifier() {
    let expr = Expression::Identifier(Identifier::new(
        dummy_token("col", TokenType::Identifier),
        "col".to_string(),
    ));
    assert!(!expression_contains_aggregate(&expr));
}

// ============================================================================
// Extract Column Name With Qualifier Tests
// ============================================================================

#[test]
fn test_extract_column_name_with_qualifier_simple() {
    let expr = Expression::Identifier(Identifier::new(
        dummy_token("col", TokenType::Identifier),
        "col".to_string(),
    ));
    assert_eq!(
        extract_column_name_with_qualifier(&expr),
        Some((None, "col".to_string()))
    );
}

#[test]
fn test_extract_column_name_with_qualifier_qualified() {
    let expr = Expression::QualifiedIdentifier(QualifiedIdentifier {
        qualifier: Identifier::new(dummy_token("t", TokenType::Identifier), "t".to_string()),
        name: Identifier::new(dummy_token("col", TokenType::Identifier), "col".to_string()),
    });
    let result = extract_column_name_with_qualifier(&expr);
    assert!(result.is_some());
    let (qual, name) = result.unwrap();
    assert_eq!(qual, Some("t".to_string()));
    assert_eq!(name, "col");
}

// ============================================================================
// String to DataType Tests
// ============================================================================

#[test]
fn test_string_to_datatype() {
    assert_eq!(string_to_datatype("INTEGER"), DataType::Integer);
    assert_eq!(string_to_datatype("int"), DataType::Integer);
    assert_eq!(string_to_datatype("BIGINT"), DataType::Integer);
    assert_eq!(string_to_datatype("FLOAT"), DataType::Float);
    assert_eq!(string_to_datatype("DOUBLE"), DataType::Float);
    assert_eq!(string_to_datatype("TEXT"), DataType::Text);
    assert_eq!(string_to_datatype("VARCHAR"), DataType::Text);
    assert_eq!(string_to_datatype("BOOLEAN"), DataType::Boolean);
    assert_eq!(string_to_datatype("TIMESTAMP"), DataType::Timestamp);
    assert_eq!(string_to_datatype("JSON"), DataType::Json);
    assert_eq!(string_to_datatype("unknown"), DataType::Text);
}

// ============================================================================
// Create Column Identifier Tests
// ============================================================================

#[test]
fn test_create_column_identifier_simple() {
    let expr = create_column_identifier("col");
    match expr {
        Expression::Identifier(id) => assert_eq!(id.value, "col"),
        _ => panic!("Expected Identifier"),
    }
}

#[test]
fn test_create_column_identifier_qualified() {
    let expr = create_column_identifier(&qualified_name("t", "col"));
    match expr {
        Expression::QualifiedIdentifier(qid) => {
            assert_eq!(qid.qualifier.value, "t");
            assert_eq!(qid.name.value, "col");
        }
        _ => panic!("Expected QualifiedIdentifier"),
    }
}

// ============================================================================
// Expression Has Parameters Tests
// ============================================================================

#[test]
fn test_expression_has_parameters_true() {
    use crate::parser::ast::Parameter;
    let expr = Expression::Parameter(Parameter {
        token: dummy_token("$1", TokenType::Parameter),
        name: "$1".into(),
        index: 1,
    });
    assert!(expression_has_parameters(&expr));
}

#[test]
fn test_expression_has_parameters_false() {
    let expr = Expression::Identifier(Identifier::new(
        dummy_token("col", TokenType::Identifier),
        "col".to_string(),
    ));
    assert!(!expression_has_parameters(&expr));
}

#[test]
fn test_expression_has_parameters_infix() {
    use crate::parser::ast::Parameter;
    let left = Expression::Identifier(Identifier::new(
        dummy_token("col", TokenType::Identifier),
        "col".to_string(),
    ));
    let right = Expression::Parameter(Parameter {
        token: dummy_token("$1", TokenType::Parameter),
        name: "$1".into(),
        index: 1,
    });
    let expr = Expression::Infix(InfixExpression::new(
        dummy_token("=", TokenType::Operator),
        Box::new(left),
        "=",
        Box::new(right),
    ));
    assert!(expression_has_parameters(&expr));
}

// ============================================================================
// Expressions Equivalent Tests
// ============================================================================

#[test]
fn test_expressions_equivalent_identifiers() {
    let a = Expression::Identifier(Identifier::new(
        dummy_token("col", TokenType::Identifier),
        "col".to_string(),
    ));
    let b = Expression::Identifier(Identifier::new(
        dummy_token("COL", TokenType::Identifier),
        "COL".to_string(),
    ));
    assert!(expressions_equivalent(&a, &b));
}

#[test]
fn test_expressions_equivalent_integers() {
    let a = Expression::IntegerLiteral(IntegerLiteral {
        token: dummy_token("42", TokenType::Integer),
        value: 42,
    });
    let b = Expression::IntegerLiteral(IntegerLiteral {
        token: dummy_token("42", TokenType::Integer),
        value: 42,
    });
    assert!(expressions_equivalent(&a, &b));
}

#[test]
fn test_expressions_equivalent_different() {
    let a = Expression::IntegerLiteral(IntegerLiteral {
        token: dummy_token("42", TokenType::Integer),
        value: 42,
    });
    let b = Expression::IntegerLiteral(IntegerLiteral {
        token: dummy_token("43", TokenType::Integer),
        value: 43,
    });
    assert!(!expressions_equivalent(&a, &b));
}

// ============================================================================
// Flatten AND Predicates Tests
// ============================================================================

#[test]
fn test_flatten_and_predicates_single() {
    let expr = Expression::Identifier(Identifier::new(
        dummy_token("col", TokenType::Identifier),
        "col".to_string(),
    ));
    let result = flatten_and_predicates(&expr);
    assert_eq!(result.len(), 1);
}

#[test]
fn test_flatten_and_predicates_multiple() {
    let a = Expression::Identifier(Identifier::new(
        dummy_token("a", TokenType::Identifier),
        "a".to_string(),
    ));
    let b = Expression::Identifier(Identifier::new(
        dummy_token("b", TokenType::Identifier),
        "b".to_string(),
    ));
    let expr = Expression::Infix(InfixExpression::new(
        dummy_token("AND", TokenType::Keyword),
        Box::new(a),
        "AND".to_string(),
        Box::new(b),
    ));
    let result = flatten_and_predicates(&expr);
    assert_eq!(result.len(), 2);
}

// ============================================================================
// Combine Predicates With AND Tests
// ============================================================================

#[test]
fn test_combine_predicates_empty() {
    let result = combine_predicates_with_and(vec![]);
    assert!(result.is_none());
}

#[test]
fn test_combine_predicates_single() {
    let expr = Expression::Identifier(Identifier::new(
        dummy_token("col", TokenType::Identifier),
        "col".to_string(),
    ));
    let result = combine_predicates_with_and(vec![expr.clone()]);
    assert!(result.is_some());
}

#[test]
fn test_combine_predicates_multiple() {
    let a = Expression::Identifier(Identifier::new(
        dummy_token("a", TokenType::Identifier),
        "a".to_string(),
    ));
    let b = Expression::Identifier(Identifier::new(
        dummy_token("b", TokenType::Identifier),
        "b".to_string(),
    ));
    let result = combine_predicates_with_and(vec![a, b]);
    assert!(result.is_some());
    if let Some(Expression::Infix(infix)) = result {
        assert_eq!(infix.operator.to_uppercase(), "AND");
    } else {
        panic!("Expected Infix expression");
    }
}

// ============================================================================
// Extract AND Conditions Tests
// ============================================================================

#[test]
fn test_extract_and_conditions_single() {
    let expr = Expression::Identifier(Identifier::new(
        dummy_token("col", TokenType::Identifier),
        "col".to_string(),
    ));
    let result = extract_and_conditions(&expr);
    assert_eq!(result.len(), 1);
}

// ============================================================================
// Collect Table Qualifiers Tests
// ============================================================================

#[test]
fn test_collect_table_qualifiers_empty() {
    let expr = Expression::Identifier(Identifier::new(
        dummy_token("col", TokenType::Identifier),
        "col".to_string(),
    ));
    let result = collect_table_qualifiers(&expr);
    assert!(result.is_empty());
}

#[test]
fn test_collect_table_qualifiers_qualified() {
    let expr = Expression::QualifiedIdentifier(QualifiedIdentifier {
        qualifier: Identifier::new(dummy_token("t", TokenType::Identifier), "t".to_string()),
        name: Identifier::new(dummy_token("col", TokenType::Identifier), "col".to_string()),
    });
    let result = collect_table_qualifiers(&expr);
    assert_eq!(result.len(), 1);
    assert!(result.contains("t"));
}

// ============================================================================
// Strip Table Qualifier Tests
// ============================================================================

#[test]
fn test_strip_table_qualifier_qualified() {
    let expr = Expression::QualifiedIdentifier(QualifiedIdentifier {
        qualifier: Identifier::new(dummy_token("t", TokenType::Identifier), "t".to_string()),
        name: Identifier::new(dummy_token("col", TokenType::Identifier), "col".to_string()),
    });
    let result = strip_table_qualifier(&expr, "t");
    match result {
        Expression::Identifier(id) => assert_eq!(id.value, "col"),
        _ => panic!("Expected Identifier"),
    }
}

#[test]
fn test_strip_table_qualifier_unqualified() {
    let expr = Expression::Identifier(Identifier::new(
        dummy_token("col", TokenType::Identifier),
        "col".to_string(),
    ));
    let result = strip_table_qualifier(&expr, "t");
    match result {
        Expression::Identifier(id) => assert_eq!(id.value, "col"),
        _ => panic!("Expected Identifier"),
    }
}

// ============================================================================
// Add Table Qualifier Tests
// ============================================================================

#[test]
fn test_add_table_qualifier_simple() {
    let expr = Expression::Identifier(Identifier::new(
        dummy_token("col", TokenType::Identifier),
        "col".to_string(),
    ));
    let result = add_table_qualifier(&expr, "t");
    match result {
        Expression::QualifiedIdentifier(qi) => {
            assert_eq!(qi.qualifier.value, "t");
            assert_eq!(qi.name.value, "col");
        }
        _ => panic!("Expected QualifiedIdentifier"),
    }
}

// ============================================================================
// Expression To String Tests
// ============================================================================

#[test]
fn test_expression_to_string_identifier() {
    let expr = Expression::Identifier(Identifier::new(
        dummy_token("col", TokenType::Identifier),
        "col".to_string(),
    ));
    let result = expression_to_string(&expr);
    assert_eq!(result, "col");
}

#[test]
fn test_expression_to_string_qualified() {
    let expr = Expression::QualifiedIdentifier(QualifiedIdentifier {
        qualifier: Identifier::new(dummy_token("t", TokenType::Identifier), "t".to_string()),
        name: Identifier::new(dummy_token("col", TokenType::Identifier), "col".to_string()),
    });
    let result = expression_to_string(&expr);
    assert_eq!(result, "t.col");
}

#[test]
fn test_expression_to_string_literal() {
    let expr = Expression::IntegerLiteral(IntegerLiteral {
        token: dummy_token("42", TokenType::Integer),
        value: 42,
    });
    let result = expression_to_string(&expr);
    assert_eq!(result, "42");
}
