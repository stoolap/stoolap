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

//! A grouping that fails on more than one group raises the error of the
//! group the statement's rows give first, whether the table groups the rows
//! or the scan does

use stoolap::Database;

use crate::oracle;

fn rows(db: &Database, sql: &str) -> Result<Vec<String>, String> {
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

const RECORDED: oracle::Answers = answers!("group_error_order");

/// The first group in the rows' order is sealed, the other one hot and
/// first in the index's order
#[test]
fn a_failing_group_raises_the_error_of_the_first_group_read() {
    let mut wrong = Vec::new();
    for context in ["memory", "file"] {
        let dir = tempfile::tempdir().unwrap();
        let dsn = match context {
            "memory" => "memory://group_error_order".to_string(),
            _ => format!("file://{}?checkpoint_interval=0", dir.path().display()),
        };
        let db = Database::open(&dsn).unwrap();
        for sql in [
            "CREATE TABLE t (k INTEGER, v INTEGER)",
            "CREATE TABLE s (k INTEGER, v INTEGER)",
            "CREATE INDEX s_k ON s(k)",
            "INSERT INTO t VALUES (9223372036854775807, 9223372036854775807), \
             (9223372036854775807, 1)",
            "INSERT INTO s VALUES (9223372036854775807, 9223372036854775807), \
             (9223372036854775807, 1)",
            "PRAGMA CHECKPOINT",
            "INSERT INTO t VALUES (9223372036854775806, 9223372036854775807), \
             (9223372036854775806, 2)",
            "INSERT INTO s VALUES (9223372036854775806, 9223372036854775807), \
             (9223372036854775806, 2)",
        ] {
            db.execute(sql, ()).unwrap();
        }
        for sql in [
            "SELECT k, MAX(k) FROM t GROUP BY k HAVING MAX(k) * 2 > 0",
            "SELECT k, SUM(v) FROM t GROUP BY k",
            "SELECT k, COUNT(*) FROM s GROUP BY k HAVING k * 2 > 0",
            "SELECT k, COUNT(*) FROM s GROUP BY k HAVING k * 2 > 0 LIMIT 5",
            "SELECT k, SUM(v) FROM s GROUP BY k LIMIT 5",
        ] {
            let got = rows(&db, sql);
            let confirm = || {
                let at = sql.find(" GROUP BY").unwrap();
                rows(
                    &db,
                    &format!("{} WHERE RANDOM() >= 0{}", &sql[..at], &sql[at..]),
                )
            };
            let key = format!("{context}: {sql}");
            if let Some(error) = oracle::check_confirmed(&RECORDED, &key, &got, confirm) {
                wrong.push(error);
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
