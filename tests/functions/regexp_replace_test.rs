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

use stoolap::Database;

/// The one value `sql` returns as text, None for NULL, or its error
fn one(db: &Database, sql: &str) -> Result<Option<String>, String> {
    let mut rows = db.query(sql, ()).map_err(|e| e.to_string())?;
    let row = rows.next().expect("one row").map_err(|e| e.to_string())?;
    row.get::<Option<String>>(0).map_err(|e| e.to_string())
}

#[test]
fn test_regexp_replace_answers() {
    let db = Database::open("memory://regexp_replace_answers").unwrap();
    for (sql, want) in [
        ("SELECT REGEXP_REPLACE('a1b22c333', '[0-9]+', '#')", "a#b#c#"),
        ("SELECT REGEXP_REPLACE('a1b22c333', '[0-9]+', '#', 'g')", "a#b#c#"),
        ("SELECT REGEXP_REPLACE('a1b22c333', '[0-9]+', '#', '')", "a#b22c333"),
        ("SELECT REGEXP_REPLACE('Hello hello', 'hello', 'bye')", "Hello bye"),
        ("SELECT REGEXP_REPLACE('Hello hello', 'hello', 'bye', 'i')", "bye hello"),
        ("SELECT REGEXP_REPLACE('Hello hello', 'hello', 'bye', 'gi')", "bye bye"),
        (
            "SELECT REGEXP_REPLACE('2024-03-15', '(\\d+)-(\\d+)-(\\d+)', '${3}.${2}.$1')",
            "15.03.2024",
        ),
        (
            "SELECT REGEXP_REPLACE('john smith', '(?P<first>\\w+) (?P<last>\\w+)', '$last, $first')",
            "smith, john",
        ),
        ("SELECT REGEXP_REPLACE('price 5', '\\d', '$$')", "price $"),
        ("SELECT REGEXP_REPLACE('abc', 'x', 'y')", "abc"),
        ("SELECT REGEXP_REPLACE('', '^', 'x')", "x"),
        ("SELECT REGEXP_REPLACE(12345, '3', '-')", "12-45"),
    ] {
        assert_eq!(one(&db, sql), Ok(Some(want.to_string())), "{sql}");
    }
}

#[test]
fn test_regexp_replace_null_in_any_argument_is_null() {
    let db = Database::open("memory://regexp_replace_nulls").unwrap();
    for sql in [
        "SELECT REGEXP_REPLACE(NULL, 'a', 'b')",
        "SELECT REGEXP_REPLACE('a', NULL, 'b')",
        "SELECT REGEXP_REPLACE('a', 'a', NULL)",
        "SELECT REGEXP_REPLACE('a', 'a', 'b', NULL)",
    ] {
        assert_eq!(one(&db, sql), Ok(None), "{sql}");
    }
}

#[test]
fn test_regexp_replace_refusals() {
    let db = Database::open("memory://regexp_replace_refusals").unwrap();
    for (sql, names) in [
        ("SELECT REGEXP_REPLACE('abc', '(b', 'x')", "'(b'"),
        ("SELECT REGEXP_REPLACE('abc', 'b', 'x', 'q')", "'q'"),
        ("SELECT REGEXP_REPLACE('abc', 'b')", "REGEXP_REPLACE"),
        (
            "SELECT REGEXP_REPLACE(REPEAT('a', 1000), 'a', REPEAT('b', 20000))",
            "exceeding maximum",
        ),
    ] {
        let got = one(&db, sql);
        assert!(
            got.as_ref().is_err_and(|e| e.contains(names)),
            "{sql}: {got:?}"
        );
    }
}

#[test]
fn test_regexp_replace_pattern_from_a_column() {
    let db = Database::open("memory://regexp_replace_column").unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, s TEXT, p TEXT, r TEXT)",
        (),
    )
    .unwrap();
    db.execute(
        "INSERT INTO t VALUES (1, 'a1b2', '[0-9]', '#'), (2, 'a1b2', '[a-z]', '_'), \
         (3, 'x-y', '-', '+'), (4, 'a1b2', '[0-9]', '$0$0'), (5, 'q', NULL, 'z')",
        (),
    )
    .unwrap();
    let rows = db
        .query("SELECT REGEXP_REPLACE(s, p, r) FROM t ORDER BY id", ())
        .unwrap();
    let got: Vec<Option<String>> = rows
        .map(|row| row.unwrap().get::<Option<String>>(0).unwrap())
        .collect();
    let want: Vec<Option<String>> = vec![
        Some("a#b#".into()),
        Some("_1_2".into()),
        Some("x+y".into()),
        Some("a11b22".into()),
        None,
    ];
    assert_eq!(got, want);

    db.execute("INSERT INTO t VALUES (6, 'a', '[', 'z')", ())
        .unwrap();
    let got = db
        .query("SELECT REGEXP_REPLACE(s, p, r) FROM t ORDER BY id", ())
        .and_then(|rows| rows.collect::<Result<Vec<_>, _>>());
    assert!(
        got.as_ref()
            .is_err_and(|e| e.to_string().contains("Invalid regular expression '['")),
        "{:?}",
        got.err()
    );
}

#[test]
fn test_regexp_replace_prepared_with_parameters() {
    let db = Database::open("memory://regexp_replace_prepared").unwrap();
    let prepared = db.prepare("SELECT REGEXP_REPLACE($1, $2, $3, $4)").unwrap();
    for (args, want) in [
        (("aXbXc", "x", "-", "gi"), "a-b-c"),
        (("aXbXc", "X", "-", ""), "a-bXc"),
        (("k=v", "(\\w)=(\\w)", "$2=$1", "g"), "v=k"),
    ] {
        let mut rows = prepared.query(args).unwrap();
        let row = rows.next().expect("one row").unwrap();
        assert_eq!(row.get::<String>(0).unwrap(), want, "{args:?}");
    }
}
