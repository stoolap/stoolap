// Copyright 2026 Stoolap Contributors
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

//! A NULL is stored as a NULL of its column's type, whichever write put it
//! there, so a group whose key is NULL shows the same NULL on every path,
//! whichever row the path reads first

use stoolap::core::{DataType, Value};
use stoolap::Database;

use crate::oracle;

/// Each row's values, a NULL with its type
fn typed(db: &Database, sql: &str) -> Result<Vec<String>, String> {
    let rows = db.query(sql, ()).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for row in rows {
        let row = row.map_err(|e| e.to_string())?;
        let cells = (0..row.len()).map(|i| format!("{:?}", row.get_value(i).unwrap()));
        out.push(cells.collect::<Vec<_>>().join("|"));
    }
    out.sort();
    Ok(out)
}

const RECORDED: oracle::Answers = answers!("null_key_type");

/// A NULL written by an explicit NULL, then sealed in the file context, and
/// one written by a column the INSERT leaves out
#[test]
fn a_null_group_key_has_its_column_s_type_on_every_path() {
    let mut wrong = Vec::new();
    for context in ["memory", "file"] {
        let dir = tempfile::tempdir().unwrap();
        let dsn = match context {
            "memory" => "memory://null_key_type".to_string(),
            _ => format!("file://{}?checkpoint_interval=0", dir.path().display()),
        };
        let db = Database::open(&dsn).unwrap();
        for sql in [
            "CREATE TABLE t (k INTEGER, n INTEGER, s TEXT)",
            "INSERT INTO t VALUES (1, NULL, NULL)",
        ] {
            db.execute(sql, ()).unwrap();
        }
        if context == "file" {
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        }
        db.execute("INSERT INTO t(k) VALUES (1)", ()).unwrap();
        db.execute("INSERT INTO t(k) VALUES (2)", ()).unwrap();
        for sql in [
            "SELECT n, COUNT(*) FROM t GROUP BY n",
            "SELECT n, k, COUNT(*) FROM t GROUP BY n, k",
            "SELECT s, COUNT(*) FROM t GROUP BY s",
            "SELECT DISTINCT n FROM t",
        ] {
            let got = typed(&db, sql);
            let confirm = || {
                let twin = match sql.find(" GROUP BY") {
                    Some(at) => format!("{} WHERE RANDOM() >= 0{}", &sql[..at], &sql[at..]),
                    None => format!("{sql} WHERE RANDOM() >= 0"),
                };
                typed(&db, &twin)
            };
            let key = format!("{context}: {sql}");
            if let Some(error) = oracle::check_confirmed(&RECORDED, &key, &got, confirm) {
                wrong.push(error);
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Every write that leaves a NULL in a column stores the column's NULL
#[test]
fn each_write_stores_a_null_of_its_column_s_type() {
    let db = Database::open("memory://null_key_type_writes").unwrap();
    for sql in [
        "CREATE TABLE w (id INTEGER PRIMARY KEY, n INTEGER, s TEXT DEFAULT NULL, f FLOAT)",
        // A column the INSERT leaves out
        "INSERT INTO w(id) VALUES (1)",
        "INSERT INTO w(id) SELECT 2",
        // A NULL of another type
        "INSERT INTO w VALUES (3, CAST(NULL AS TEXT), CAST(NULL AS INTEGER), NULL)",
        "INSERT INTO w VALUES (4, 1, 'a', 1.0)",
        "UPDATE w SET n = NULL, s = NULL, f = NULL WHERE id = 4",
        "INSERT INTO w VALUES (5, 1, 'a', 1.0)",
        "INSERT INTO w VALUES (5, 2, 'b', 2.0) ON CONFLICT (id) DO UPDATE \
         SET n = NULL, s = CAST(NULL AS INTEGER), f = NULL",
        "INSERT INTO w VALUES (7, 1, 'a', 1.0)",
        "UPDATE w SET n = DEFAULT, s = DEFAULT, f = DEFAULT WHERE id = 7",
    ] {
        db.execute(sql, ()).unwrap();
    }
    // A column COPY leaves out
    let dir = tempfile::tempdir().unwrap();
    let csv = dir.path().join("w.csv");
    std::fs::write(&csv, "id\n8\n").unwrap();
    db.execute(&format!("COPY w (id) FROM '{}'", csv.display()), ())
        .unwrap();
    // NULLs COPY reads: an empty CSV field, the NULL text, a JSON null
    let empty = dir.path().join("empty.csv");
    std::fs::write(&empty, "id,n,s,f\n9,,,\n").unwrap();
    db.execute(&format!("COPY w FROM '{}'", empty.display()), ())
        .unwrap();
    let marked = dir.path().join("marked.csv");
    std::fs::write(&marked, "id,n,s,f\n10,NA,NA,NA\n").unwrap();
    db.execute(
        &format!(
            "COPY w FROM '{}' WITH (FORMAT CSV, NULL 'NA')",
            marked.display()
        ),
        (),
    )
    .unwrap();
    let json = dir.path().join("w.json");
    std::fs::write(
        &json,
        "{\"id\": 11, \"n\": null, \"s\": null, \"f\": null}\n\
         {\"id\": 12, \"n\": \"NA\", \"s\": \"NA\", \"f\": \"NA\"}\n",
    )
    .unwrap();
    db.execute(
        &format!(
            "COPY w FROM '{}' WITH (FORMAT JSON, NULL 'NA')",
            json.display()
        ),
        (),
    )
    .unwrap();
    // A row the API hands the table with untyped NULLs
    db.execute(
        "INSERT INTO w VALUES (13, $1, $2, $3)",
        (
            Value::null_unknown(),
            Value::null_unknown(),
            Value::null_unknown(),
        ),
    )
    .unwrap();
    db.execute(
        "INSERT INTO w VALUES ($1, $2, $3, $4)",
        (
            6,
            Value::null_unknown(),
            Value::null_unknown(),
            Value::null_unknown(),
        ),
    )
    .unwrap();
    let want = [DataType::Integer, DataType::Text, DataType::Float];
    let rows = db
        .query("SELECT id, n, s, f FROM w ORDER BY id", ())
        .unwrap();
    let mut seen = 0;
    for row in rows {
        let row = row.unwrap();
        let id = row.get::<i64>(0).unwrap();
        for (at, ty) in want.iter().enumerate() {
            let value = row.get_value(at + 1).unwrap();
            assert!(
                matches!(value, Value::Null(of) if of == ty),
                "row {id}, column {}: {value:?}",
                at + 1
            );
        }
        seen += 1;
    }
    assert_eq!(seen, 13);
}
