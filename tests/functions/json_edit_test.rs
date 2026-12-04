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

//! JSON_SET, JSON_INSERT, JSON_REPLACE and JSON_REMOVE

use stoolap::Database;

fn one(db: &Database, sql: &str) -> Option<String> {
    db.query_one(sql, ())
        .unwrap_or_else(|e| panic!("{sql}: {e}"))
}

fn error(db: &Database, sql: &str) -> String {
    match db.query_one::<Option<String>, _>(sql, ()) {
        Ok(v) => panic!("{sql}: expected an error, got {v:?}"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn json_set_replaces_creates_and_appends() {
    let db = Database::open("memory://json_set_paths").unwrap();
    let cases = [
        (r#"JSON_SET('{"a":1}', '$.a', 2)"#, r#"{"a":2}"#),
        (r#"JSON_SET('{"a":1}', '$.b', 'x')"#, r#"{"a":1,"b":"x"}"#),
        ("JSON_SET('[1,2]', '$[2]', 3)", "[1,2,3]"),
        ("JSON_SET('[1,2]', '$[0]', 3)", "[3,2]"),
        ("JSON_SET('[1,2]', '$[5]', 3)", "[1,2]"),
        (
            r#"JSON_SET('{"a":{"b":[1,[2,3]]}}', '$.a.b[1][0]', 9)"#,
            r#"{"a":{"b":[1,[9,3]]}}"#,
        ),
        (r#"JSON_SET('{"a":1}', '$.x.y', 1)"#, r#"{"a":1}"#),
        (r#"JSON_SET('{"a":1}', '$[0]', 1)"#, r#"{"a":1}"#),
        (r#"JSON_SET('{"a":[]}', '$.a.b', 1)"#, r#"{"a":[]}"#),
        ("JSON_SET('{}', '$.a', 1, '$.b', 2)", r#"{"a":1,"b":2}"#),
        (
            "JSON_SET('{}', '$.a', JSON_ARRAY(), '$.a[0]', 1)",
            r#"{"a":[1]}"#,
        ),
        (r#"JSON_SET('{"a":1}', '$', 5)"#, "5"),
        (r#"JSON_SET('{"a":1}', 'a', 5)"#, r#"{"a":5}"#),
    ];
    for (sql, expected) in cases {
        let got = one(&db, &format!("SELECT {sql}"));
        assert_eq!(got.as_deref(), Some(expected), "{sql}");
    }
}

#[test]
fn json_set_maps_each_sql_type() {
    let db = Database::open("memory://json_set_types").unwrap();
    let cases = [
        ("42", "42"),
        ("1.5", "1.5"),
        ("'text'", r#""text""#),
        (r#"'{"k":1}'"#, r#""{\"k\":1}""#),
        ("TRUE", "true"),
        ("FALSE", "false"),
        ("NULL", "null"),
        ("JSON_ARRAY(1, 'b')", r#"[1,"b"]"#),
        (r#"CAST('{"k":1}' AS JSON)"#, r#"{"k":1}"#),
    ];
    for (value, expected) in cases {
        let sql = format!("SELECT JSON_SET('{{}}', '$.v', {value})");
        let got = one(&db, &sql);
        assert_eq!(got, Some(format!(r#"{{"v":{expected}}}"#)), "{sql}");
    }
}

#[test]
fn json_insert_replace_and_remove() {
    let db = Database::open("memory://json_insert_replace_remove").unwrap();
    let cases = [
        (r#"JSON_INSERT('{"a":1}', '$.a', 2)"#, r#"{"a":1}"#),
        (r#"JSON_INSERT('{"a":1}', '$.b', 2)"#, r#"{"a":1,"b":2}"#),
        ("JSON_INSERT('[1]', '$[0]', 2)", "[1]"),
        ("JSON_INSERT('[1]', '$[1]', 2)", "[1,2]"),
        (r#"JSON_INSERT('{"a":1}', '$', 2)"#, r#"{"a":1}"#),
        (r#"JSON_REPLACE('{"a":1}', '$.a', 2)"#, r#"{"a":2}"#),
        (r#"JSON_REPLACE('{"a":1}', '$.b', 2)"#, r#"{"a":1}"#),
        ("JSON_REPLACE('[1]', '$[0]', 2)", "[2]"),
        ("JSON_REPLACE('[1]', '$[1]', 2)", "[1]"),
        (r#"JSON_REPLACE('{"a":1}', '$', 2)"#, "2"),
        (r#"JSON_REMOVE('{"a":1,"b":2}', '$.a')"#, r#"{"b":2}"#),
        (r#"JSON_REMOVE('{"a":1}', '$.b')"#, r#"{"a":1}"#),
        ("JSON_REMOVE('[1,2,3]', '$[1]')", "[1,3]"),
        ("JSON_REMOVE('[1,2,3]', '$[3]')", "[1,2,3]"),
        ("JSON_REMOVE('[1,2,3]', '$[0]', '$[0]')", "[3]"),
        (
            r#"JSON_REMOVE('{"a":{"b":1,"c":2}}', '$.a.b')"#,
            r#"{"a":{"c":2}}"#,
        ),
    ];
    for (sql, expected) in cases {
        let got = one(&db, &format!("SELECT {sql}"));
        assert_eq!(got.as_deref(), Some(expected), "{sql}");
    }
}

#[test]
fn json_edits_give_null_for_a_null_document_or_path() {
    let db = Database::open("memory://json_edit_nulls").unwrap();
    for sql in [
        "JSON_SET(NULL, '$.a', 1)",
        "JSON_SET('{}', NULL, 1)",
        "JSON_SET('{}', '$.a', 1, NULL, 2)",
        "JSON_INSERT(NULL, '$.a', 1)",
        "JSON_REPLACE('{}', NULL, 1)",
        "JSON_REMOVE(NULL, '$.a')",
        "JSON_REMOVE('{}', '$.a', NULL)",
    ] {
        assert_eq!(one(&db, &format!("SELECT {sql}")), None, "{sql}");
    }
}

#[test]
fn json_edits_refuse_bad_documents_paths_and_arguments() {
    let db = Database::open("memory://json_edit_errors").unwrap();
    let cases = [
        ("JSON_SET('{a', '$.a', 1)", "not valid JSON"),
        ("JSON_SET('{}', '$.a[', 1)", "invalid path '$.a['"),
        ("JSON_SET('{}', '$.a[x]', 1)", "invalid path '$.a[x]'"),
        ("JSON_SET('{}', '$..a', 1)", "invalid path '$..a'"),
        ("JSON_SET('{}', '$.a[0]b', 1)", "invalid path '$.a[0]b'"),
        ("JSON_SET('{}', 1, 1)", "path must be a string"),
        ("JSON_SET(1, '$.a', 1)", "must be JSON or TEXT"),
        ("JSON_SET('{}', '$.a', 1, '$.b')", "path, value pairs"),
        ("JSON_REMOVE('{}', '$')", "cannot remove the whole document"),
        ("JSON_REMOVE('{}', '$.a[')", "invalid path '$.a['"),
    ];
    for (sql, expected) in cases {
        let message = error(&db, &format!("SELECT {sql}"));
        assert!(message.contains(expected), "{sql}: {message}");
    }
}

#[test]
fn json_set_updates_a_column_with_parameters() {
    let db = Database::open("memory://json_set_column").unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, doc JSON)", ())
        .unwrap();
    db.execute(
        r#"INSERT INTO t VALUES (1, '{"n":1,"tags":["a"]}'), (2, '{"n":2,"tags":[]}'), (3, NULL)"#,
        (),
    )
    .unwrap();

    db.execute(
        "UPDATE t SET doc = JSON_SET(doc, $1, $2, '$.tags[0]', 'z')",
        ("$.n", 10),
    )
    .unwrap();
    db.execute(
        "UPDATE t SET doc = JSON_REMOVE(doc, $1) WHERE id = 2",
        ("$.n",),
    )
    .unwrap();

    let rows: Vec<(i64, Option<String>)> = db
        .query("SELECT id, doc FROM t ORDER BY id", ())
        .unwrap()
        .map(|row| {
            let row = row.unwrap();
            (row.get(0).unwrap(), row.get(1).unwrap())
        })
        .collect();
    assert_eq!(
        rows,
        vec![
            (1, Some(r#"{"n":10,"tags":["z"]}"#.to_string())),
            (2, Some(r#"{"tags":["z"]}"#.to_string())),
            (3, None),
        ]
    );
    let n: i64 = db
        .query_one("SELECT JSON_EXTRACT(doc, '$.n') FROM t WHERE id = 1", ())
        .unwrap();
    assert_eq!(n, 10);
}

#[test]
fn json_extract_reads_through_the_same_paths() {
    let db = Database::open("memory://json_extract_shared_paths").unwrap();
    let doc = r#"'{"a":[[1,2],[3,4]],"b":{"c":5}}'"#;
    let cases = [
        ("$.a[1][0]", Some("3")),
        ("$.b.c", Some("5")),
        ("b.c", Some("5")),
        ("$.a[1]", Some("[3,4]")),
        ("$.a[0]x", None),
        ("$.a[", None),
        ("$..b", None),
    ];
    for (path, expected) in cases {
        let sql = format!("SELECT CAST(JSON_EXTRACT({doc}, '{path}') AS TEXT)");
        assert_eq!(one(&db, &sql).as_deref(), expected, "{sql}");
    }
}
