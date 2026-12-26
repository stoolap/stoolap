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

use super::*;

fn parse_stmt(input: &str) -> Option<Statement> {
    let mut parser = Parser::new(input);
    parser.parse_statement()
}

#[test]
fn test_parse_simple_select() {
    let stmt = parse_stmt("SELECT * FROM users").unwrap();
    match stmt {
        Statement::Select(select) => {
            assert_eq!(select.columns.len(), 1);
            assert!(matches!(select.columns[0], Expression::Star(_)));
        }
        _ => panic!("expected SelectStatement"),
    }
}

#[test]
fn test_parse_select_with_where() {
    let stmt = parse_stmt("SELECT id, name FROM users WHERE id = 1").unwrap();
    match stmt {
        Statement::Select(select) => {
            assert_eq!(select.columns.len(), 2);
            assert!(select.where_clause.is_some());
        }
        _ => panic!("expected SelectStatement"),
    }
}

#[test]
fn test_parse_count_star_with_filter_in_select() {
    let stmt = parse_stmt("SELECT COUNT(*) FILTER (WHERE category = 'Z') FROM data").unwrap();
    match stmt {
        Statement::Select(select) => {
            assert_eq!(select.columns.len(), 1);
            match &select.columns[0] {
                Expression::FunctionCall(fc) => {
                    assert_eq!(fc.function.to_uppercase(), "COUNT");
                    assert!(
                        fc.filter.is_some(),
                        "FILTER clause should be parsed for COUNT(*) in SELECT"
                    );
                }
                _ => panic!("expected FunctionCall for COUNT(*)"),
            }
        }
        _ => panic!("expected SelectStatement"),
    }
}

#[test]
fn test_parse_select_with_join() {
    let stmt =
        parse_stmt("SELECT u.id FROM users u LEFT JOIN orders o ON u.id = o.user_id").unwrap();
    match stmt {
        Statement::Select(select) => {
            assert!(select.table_expr.is_some());
            match select.table_expr.as_ref().unwrap().as_ref() {
                Expression::JoinSource(_) => {}
                _ => panic!("expected JoinSource"),
            }
        }
        _ => panic!("expected SelectStatement"),
    }
}

#[test]
fn test_parse_insert() {
    let stmt = parse_stmt("INSERT INTO users (id, name) VALUES (1, 'Alice')").unwrap();
    match stmt {
        Statement::Insert(insert) => {
            assert_eq!(insert.table_name.value, "users");
            assert_eq!(insert.columns.len(), 2);
            assert_eq!(insert.values.len(), 1);
        }
        _ => panic!("expected InsertStatement"),
    }
}

#[test]
fn test_parse_update() {
    let stmt = parse_stmt("UPDATE users SET name = 'Bob' WHERE id = 1").unwrap();
    match stmt {
        Statement::Update(update) => {
            assert_eq!(update.table_name.value, "users");
            assert_eq!(update.updates.len(), 1);
            assert!(update.where_clause.is_some());
        }
        _ => panic!("expected UpdateStatement"),
    }
}

#[test]
fn test_parse_delete() {
    let stmt = parse_stmt("DELETE FROM users WHERE id = 1").unwrap();
    match stmt {
        Statement::Delete(delete) => {
            assert_eq!(delete.table_name.value, "users");
            assert!(delete.where_clause.is_some());
        }
        _ => panic!("expected DeleteStatement"),
    }
}

#[test]
fn test_parse_create_table() {
    let stmt =
        parse_stmt("CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT NOT NULL)").unwrap();
    match stmt {
        Statement::CreateTable(create) => {
            assert_eq!(create.table_name.value, "users");
            assert_eq!(create.columns.len(), 2);
        }
        _ => panic!("expected CreateTableStatement"),
    }
}

#[test]
fn test_parse_drop_table() {
    let stmt = parse_stmt("DROP TABLE IF EXISTS users").unwrap();
    match stmt {
        Statement::DropTable(drop) => {
            assert_eq!(drop.table_name.value, "users");
            assert!(drop.if_exists);
        }
        _ => panic!("expected DropTableStatement"),
    }
}

#[test]
fn test_parse_begin_commit() {
    let stmt = parse_stmt("BEGIN TRANSACTION").unwrap();
    match stmt {
        Statement::Begin(_) => {}
        _ => panic!("expected BeginStatement"),
    }

    let stmt = parse_stmt("COMMIT").unwrap();
    match stmt {
        Statement::Commit(_) => {}
        _ => panic!("expected CommitStatement"),
    }
}

#[test]
fn test_parse_with_cte() {
    let stmt = parse_stmt("WITH temp AS (SELECT * FROM users) SELECT * FROM temp").unwrap();
    match stmt {
        Statement::Select(select) => {
            assert!(select.with.is_some());
            let with = select.with.as_ref().unwrap();
            assert_eq!(with.ctes.len(), 1);
            assert_eq!(with.ctes[0].name.value, "temp");
        }
        _ => panic!("expected SelectStatement"),
    }
}

#[test]
fn test_parse_fetch_first() {
    // FETCH FIRST n ROWS ONLY
    let stmt = parse_stmt("SELECT * FROM users FETCH FIRST 10 ROWS ONLY").unwrap();
    match stmt {
        Statement::Select(select) => {
            assert!(select.limit.is_some());
        }
        _ => panic!("expected SelectStatement"),
    }

    // FETCH FIRST n ROW ONLY (singular)
    let stmt = parse_stmt("SELECT * FROM users FETCH FIRST 1 ROW ONLY").unwrap();
    match stmt {
        Statement::Select(select) => {
            assert!(select.limit.is_some());
        }
        _ => panic!("expected SelectStatement"),
    }

    // FETCH NEXT n ROWS ONLY
    let stmt = parse_stmt("SELECT * FROM users FETCH NEXT 5 ROWS ONLY").unwrap();
    match stmt {
        Statement::Select(select) => {
            assert!(select.limit.is_some());
        }
        _ => panic!("expected SelectStatement"),
    }

    // OFFSET with FETCH
    let stmt = parse_stmt("SELECT * FROM users OFFSET 10 ROWS FETCH FIRST 5 ROWS ONLY").unwrap();
    match stmt {
        Statement::Select(select) => {
            assert!(select.limit.is_some());
            assert!(select.offset.is_some());
        }
        _ => panic!("expected SelectStatement"),
    }
}

#[test]
fn a_set_operation_prints_as_text_that_parses_to_the_same_statement() {
    let select = |sql: &str| match parse_stmt(sql) {
        Some(Statement::Select(select)) => select,
        other => panic!("{sql} parsed as {other:?}"),
    };
    let shape = |s: &SelectStatement| {
        let operations: Vec<_> = s
            .set_operations
            .iter()
            .map(|op| op.operation.clone())
            .collect();
        (
            operations,
            s.order_by.len(),
            s.limit.is_some(),
            s.offset.is_some(),
        )
    };
    for sql in [
        "SELECT a FROM t UNION SELECT x FROM u ORDER BY 1",
        "SELECT a FROM t UNION ALL SELECT x FROM u ORDER BY 1 DESC LIMIT 2",
        "SELECT a FROM t INTERSECT SELECT x FROM u LIMIT 2 OFFSET 1",
        "SELECT a FROM t EXCEPT SELECT x FROM u OFFSET 1",
        "SELECT a FROM t UNION SELECT x FROM u FETCH FIRST 2 ROWS ONLY",
        "SELECT a FROM t UNION SELECT x FROM u INTERSECT SELECT a FROM t ORDER BY 1 LIMIT 3",
        "SELECT a FROM t INTERSECT SELECT x FROM u EXCEPT SELECT a FROM t ORDER BY a",
        "WITH c AS (SELECT a FROM t) SELECT a FROM c UNION SELECT x FROM u ORDER BY 1",
        "SELECT * FROM (SELECT a FROM t UNION SELECT x FROM u ORDER BY 1 LIMIT 2) AS s",
    ] {
        let first = select(sql);
        let printed = first.to_string();
        let again = select(&printed);
        assert_eq!(again.to_string(), printed, "{sql}");
        assert_eq!(shape(&again), shape(&first), "{sql} printed as {printed}");
    }
}
