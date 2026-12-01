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

//! A DEFAULT its column's type cannot read is an error for the row that
//! takes it, never a NULL: a literal or an expression, taken by an INSERT
//! that leaves the column out or names DEFAULT, by UPDATE SET DEFAULT, or
//! by the rows a column is added to.

use stoolap::core::Value;
use stoolap::Database;

/// The default of column `v` in table `name`, and a value the type reads
const UNREAD: [(&str, &str, &str); 4] = [
    ("literal", "TIMESTAMP DEFAULT 'banana'", "'2024-01-01'"),
    ("number", "INTEGER DEFAULT 'banana'", "5"),
    (
        "built",
        "TIMESTAMP DEFAULT ('ban' || 'ana')",
        "'2024-01-01'",
    ),
    // 10000-01-01 00:00:00, past the years a TIMESTAMP is read in
    (
        "leap",
        "TIMESTAMP DEFAULT '9999-12-31 23:59:60'",
        "'2024-01-01'",
    ),
];

fn open(name: &str, sealed: bool, dir: &tempfile::TempDir) -> Database {
    let db = match sealed {
        false => Database::open(&format!("memory://{name}")).unwrap(),
        true => Database::open(&format!("file://{}/{name}", dir.path().display())).unwrap(),
    };
    for (table, column, given) in UNREAD {
        for sql in [
            format!("CREATE TABLE {table} (id INTEGER PRIMARY KEY, v {column}, w INTEGER)"),
            format!("INSERT INTO {table} VALUES (1, {given}, 0)"),
        ] {
            db.execute(&sql, ())
                .unwrap_or_else(|e| panic!("{sql}: {e}"));
        }
    }
    for sql in [
        "CREATE TABLE read (id INTEGER PRIMARY KEY, ts TIMESTAMP DEFAULT '2024-01-02', \
         n INTEGER DEFAULT NULL, f FLOAT DEFAULT 3, s TEXT DEFAULT 7)",
        "INSERT INTO read (id) VALUES (1)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    if sealed {
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    db
}

/// Every row's values as text, or the error
fn rows(db: &Database, sql: &str, prepared: bool) -> Result<Vec<String>, String> {
    let rows = match prepared {
        false => db.query(sql, ()),
        true => db.prepare(sql).and_then(|stmt| stmt.query(())),
    };
    let mut out = Vec::new();
    for row in rows.map_err(|e| e.to_string())? {
        let row = row.map_err(|e| e.to_string())?;
        let cells: Vec<String> = (0..row.len())
            .map(|i| match row.get_value(i) {
                Some(Value::Timestamp(ts)) => ts.to_rfc3339(),
                Some(value) => value.to_string(),
                None => "missing".into(),
            })
            .collect();
        out.push(cells.join(" "));
    }
    Ok(out)
}

#[test]
fn a_default_its_column_cannot_read_is_an_error_for_the_row_that_takes_it() {
    let dir = tempfile::tempdir().unwrap();
    let mut wrong = Vec::new();
    for (sealed, prepared) in [(false, false), (false, true), (true, false), (true, true)] {
        let db = open(
            &format!("default_conversion_{sealed}_{prepared}"),
            sealed,
            &dir,
        );
        let state = format!("sealed {sealed}, prepared {prepared}");
        for (table, _, given) in UNREAD {
            let before = rows(&db, &format!("SELECT * FROM {table}"), false).unwrap();
            for sql in [
                format!("INSERT INTO {table} (id, w) VALUES (2, 1)"),
                format!("INSERT INTO {table} VALUES (2, DEFAULT, 1)"),
                format!("INSERT INTO {table} (id, w) SELECT 2, 1"),
                format!("INSERT INTO {table} (id, w) VALUES (2, 1) RETURNING v"),
                format!("UPDATE {table} SET v = DEFAULT WHERE id = 1"),
                format!(
                    "INSERT INTO {table} (id, w) VALUES (1, 5) \
                     ON CONFLICT (id) DO UPDATE SET w = 7"
                ),
            ] {
                match rows(&db, &sql, prepared) {
                    Err(e) if e.contains("cannot convert value") => {}
                    other => wrong.push(format!("{state}: {sql} gave {other:?}")),
                }
                let after = rows(&db, &format!("SELECT * FROM {table}"), false).unwrap();
                if after != before {
                    wrong.push(format!("{state}: {sql} left {after:?}, was {before:?}"));
                }
            }
            // A row that does not take the default is written
            for sql in [
                format!("INSERT INTO {table} VALUES (3, {given}, 1)"),
                format!("UPDATE {table} SET w = 9 WHERE id = 1"),
            ] {
                if let Err(e) = rows(&db, &sql, prepared) {
                    wrong.push(format!("{state}: {sql} gave {e}"));
                }
            }
        }
        // The rows a column is added to take its default at once
        for sql in [
            "ALTER TABLE read ADD COLUMN d TIMESTAMP DEFAULT 'banana'",
            "ALTER TABLE read ADD COLUMN d INTEGER DEFAULT 'banana'",
            "ALTER TABLE read ADD COLUMN d TIMESTAMP DEFAULT '9999-12-31 23:59:60'",
        ] {
            match rows(&db, sql, prepared) {
                Err(e) if e.contains("cannot convert value") => {}
                other => wrong.push(format!("{state}: {sql} gave {other:?}")),
            }
        }
        // A default the type reads, a NULL one included, is taken as before
        let read = rows(&db, "SELECT ts, n, f, s FROM read", prepared);
        if read.as_deref() != Ok(&["2024-01-02T00:00:00+00:00 NULL 3 7".to_string()]) {
            wrong.push(format!("{state}: the read defaults gave {read:?}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
