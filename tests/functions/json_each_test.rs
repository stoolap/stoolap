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

//! JSON_EACH, the table-valued function

use stoolap::{Database, Params};

/// Each row's key, value and type, as text
fn rows(db: &Database, sql: &str, params: impl Params) -> Vec<[Option<String>; 3]> {
    db.query(sql, params)
        .unwrap_or_else(|e| panic!("{sql}: {e}"))
        .map(|row| {
            let row = row.unwrap();
            [0, 1, 2].map(|i| row.get::<Option<String>>(i).unwrap())
        })
        .collect()
}

fn row(key: Option<&str>, value: &str, kind: &str) -> [Option<String>; 3] {
    [
        key.map(str::to_string),
        Some(value.to_string()),
        Some(kind.to_string()),
    ]
}

#[test]
fn json_each_gives_a_row_per_element_or_member() {
    let db = Database::open("memory://json_each_rows").unwrap();
    let sql = r#"SELECT "key", value, type FROM JSON_EACH($1)"#;

    assert_eq!(
        rows(&db, sql, (r#"[1, "a", null, [2], {"b": true}]"#,)),
        vec![
            row(Some("0"), "1", "number"),
            row(Some("1"), r#""a""#, "string"),
            row(Some("2"), "null", "null"),
            row(Some("3"), "[2]", "array"),
            row(Some("4"), r#"{"b":true}"#, "object"),
        ]
    );
    assert_eq!(
        rows(&db, sql, (r#"{"y": 2.5, "x": false}"#,)),
        vec![
            row(Some("x"), "false", "boolean"),
            row(Some("y"), "2.5", "number"),
        ]
    );
    assert_eq!(rows(&db, sql, ("7",)), vec![row(None, "7", "number")]);
    assert_eq!(rows(&db, sql, ("[]",)), Vec::<[Option<String>; 3]>::new());
    assert!(rows(&db, sql, (None::<String>,)).is_empty());
}

#[test]
fn json_each_reads_at_a_path() {
    let db = Database::open("memory://json_each_path").unwrap();
    let doc = r#"'{"a": {"b": [10, 20]}, "c": 1}'"#;
    let at = |path: &str| {
        rows(
            &db,
            &format!("SELECT * FROM JSON_EACH({doc}, '{path}')"),
            (),
        )
    };

    assert_eq!(
        at("$.a.b"),
        vec![
            row(Some("0"), "10", "number"),
            row(Some("1"), "20", "number")
        ]
    );
    assert_eq!(at("$.a.b[1]"), vec![row(None, "20", "number")]);
    assert_eq!(at("$.c"), vec![row(None, "1", "number")]);
    assert!(at("$.missing").is_empty());
    assert!(at("$.a.b[2]").is_empty());
    assert!(rows(&db, &format!("SELECT * FROM JSON_EACH({doc}, NULL)"), ()).is_empty());
}

#[test]
fn json_each_refuses_bad_documents_paths_and_arguments() {
    let db = Database::open("memory://json_each_errors").unwrap();
    for (sql, expected) in [
        ("SELECT * FROM JSON_EACH('[1')", "not valid JSON"),
        ("SELECT * FROM JSON_EACH('[1]', '$[')", "invalid path '$['"),
        ("SELECT * FROM JSON_EACH('[1]', 1)", "path must be a string"),
        ("SELECT * FROM JSON_EACH(1)", "must be JSON or TEXT"),
        ("SELECT * FROM JSON_EACH()", "1 or 2 arguments"),
        ("SELECT * FROM JSON_EACH('[1]', '$', 1)", "1 or 2 arguments"),
    ] {
        let message = match db.query(sql, ()) {
            Ok(mut r) => match r.next() {
                Some(Err(e)) => e.to_string(),
                other => panic!("{sql}: expected an error, got {:?}", other.is_some()),
            },
            Err(e) => e.to_string(),
        };
        assert!(message.contains(expected), "{sql}: {message}");
    }
}

#[test]
fn json_each_joins_filters_and_aliases() {
    let db = Database::open("memory://json_each_join").unwrap();
    db.execute(
        "CREATE TABLE tags (id INTEGER PRIMARY KEY, name TEXT, weight INTEGER)",
        (),
    )
    .unwrap();
    db.execute(
        "INSERT INTO tags VALUES (1, 'a', 1), (2, 'b', 2), (3, 'c', 3)",
        (),
    )
    .unwrap();

    let total: i64 = db
        .query_one(
            "SELECT SUM(t.weight) FROM JSON_EACH($1) AS j \
             JOIN tags t ON t.name = j.value ->> 0",
            (r#"[["a"], ["c"], ["z"]]"#,),
        )
        .unwrap();
    assert_eq!(total, 4);

    let picked: Vec<[Option<String>; 3]> = rows(
        &db,
        "SELECT k, v, t FROM JSON_EACH('{\"p\": 1, \"q\": \"s\", \"r\": 2}') AS j(k, v, t) \
         WHERE t = 'number' ORDER BY k DESC LIMIT 1",
        (),
    );
    assert_eq!(picked, vec![row(Some("r"), "2", "number")]);

    let set: String = db
        .query_one(
            "SELECT JSON_SET('{}', '$.n', COUNT(*)) FROM JSON_EACH('[1, 2, 3]')",
            (),
        )
        .unwrap();
    assert_eq!(set, r#"{"n":3}"#);
}
