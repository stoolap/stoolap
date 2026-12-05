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

//! A chain of RIGHT JOINs with USING merges each key into the next table's:
//! a SELECT item naming a table's own key reads that table's column, NULL on
//! a row the table has no part in, not the merged column the chain reads

use crate::oracle;

use stoolap::Database;

/// a: k 2, 4; b: k 1, 2, 4, 5; d: k 2, 3, 4, 6; e: k 2, 3, 7
fn fill(db: &Database) {
    for sql in [
        "CREATE TABLE a (k INTEGER PRIMARY KEY, x INTEGER)",
        "CREATE TABLE b (k INTEGER PRIMARY KEY, y INTEGER)",
        "CREATE TABLE d (k INTEGER PRIMARY KEY, z INTEGER)",
        "CREATE TABLE e (k INTEGER PRIMARY KEY, w INTEGER)",
        "INSERT INTO a VALUES (2, 20), (4, 40)",
        "INSERT INTO b VALUES (1, 1), (2, 2), (4, 4), (5, 5)",
        "INSERT INTO d VALUES (2, 1), (3, 1), (4, 0), (6, 1)",
        "INSERT INTO e VALUES (2, 7), (3, 7), (7, 7)",
    ] {
        db.execute(sql, ()).unwrap();
    }
}

/// The column names, then each row
fn rows(db: &Database, sql: &str, params: bool) -> Result<Vec<String>, String> {
    let result = match params {
        true => db.query(sql, (1,)),
        false => db.query(sql, ()),
    }
    .map_err(|e| e.to_string())?;
    let mut out = vec![result.columns().join("|")];
    for row in result {
        let row = row.map_err(|e| e.to_string())?;
        out.push(
            (0..row.len())
                .map(|i| format!("{:?}", row.get_value(i).unwrap()))
                .collect::<Vec<_>>()
                .join("|"),
        );
    }
    Ok(out)
}

fn databases(dir: &tempfile::TempDir, name: &str) -> [(&'static str, Database); 2] {
    let hot = Database::open(&format!("memory://{name}")).unwrap();
    fill(&hot);
    let sealed = Database::open(&format!("file://{}", dir.path().display())).unwrap();
    fill(&sealed);
    sealed.execute("PRAGMA CHECKPOINT", ()).unwrap();
    [("hot", hot), ("sealed", sealed)]
}

const RECORDED: oracle::Answers = answers!("right_join_using_chain");

const THREE: &str = "a RIGHT JOIN b USING (k) RIGHT JOIN d USING (k)";
const THREE_ON: &str = "a RIGHT JOIN b ON b.k = a.k RIGHT JOIN d ON d.k = b.k";
const FOUR: &str = "a RIGHT JOIN b USING (k) RIGHT JOIN d USING (k) RIGHT JOIN e USING (k)";
const FOUR_ON: &str =
    "a RIGHT JOIN b ON b.k = a.k RIGHT JOIN d ON d.k = b.k RIGHT JOIN e ON e.k = d.k";

/// Each statement over a USING chain and the same over the ON chain, the
/// merged `k` written as the last table's key it reads
const CASES: &[(&str, &str, &str, &str)] = &[
    ("b.k, b.y, d.k", "b.k, b.y, d.k", "", "ORDER BY d.k"),
    (
        "b.k AS bk, a.k AS ak, d.k",
        "b.k AS bk, a.k AS ak, d.k",
        "",
        "ORDER BY d.k",
    ),
    ("a.k, b.k, d.k, k", "a.k, b.k, d.k, d.k", "", "ORDER BY d.k"),
    ("b.k", "b.k", "WHERE d.z = $1", "ORDER BY d.k"),
    ("b.k, d.k", "b.k, d.k", "", "ORDER BY d.k LIMIT 2"),
    ("b.*, d.k", "b.*, d.k", "", "ORDER BY d.k"),
    (
        "b.k, COUNT(*)",
        "b.k, COUNT(*)",
        "",
        "GROUP BY b.k ORDER BY b.k",
    ),
    (
        "b.k, ROW_NUMBER() OVER (ORDER BY d.k) AS n",
        "b.k, ROW_NUMBER() OVER (ORDER BY d.k) AS n",
        "",
        "ORDER BY d.k",
    ),
];

#[test]
fn a_table_s_own_key_after_two_right_joins_using_reads_that_table() {
    let dir = tempfile::tempdir().unwrap();
    for (_, db) in databases(&dir, "right_join_using_chain_own_key") {
        let sql = format!("SELECT b.k, b.y, d.k FROM {THREE} ORDER BY d.k");
        assert_eq!(
            rows(&db, &sql, false).unwrap(),
            [
                "k|y|k",
                "Integer(2)|Integer(2)|Integer(2)",
                "Null(Null)|Null(Null)|Integer(3)",
                "Integer(4)|Integer(4)|Integer(4)",
                "Null(Null)|Null(Null)|Integer(6)",
            ]
        );
    }
}

#[test]
fn a_right_join_using_chain_answers_as_the_on_chain() {
    let dir = tempfile::tempdir().unwrap();
    let mut wrong = Vec::new();
    for (context, db) in databases(&dir, "right_join_using_chain_on_twin") {
        let chains = [(THREE, THREE_ON, "d.k"), (FOUR, FOUR_ON, "e.k")];
        for (using, on, last) in chains {
            for (items, on_items, filter, tail) in CASES {
                // The four-table chain's merged `k` reads e's key
                let on_items = match last {
                    "e.k" => on_items.replace("d.k, d.k", "d.k, e.k"),
                    _ => on_items.to_string(),
                };
                let tail = tail.replace("d.k", last);
                let rest = [*filter, &tail].join(" ");
                let rest = rest.trim_start();
                let sql = format!("SELECT {items} FROM {using} {rest}");
                let twin = format!("SELECT {on_items} FROM {on} {rest}");
                let params = !filter.is_empty();
                let answer = rows(&db, &sql, params);
                wrong.extend(
                    oracle::check_confirmed(&RECORDED, &sql, &answer, || rows(&db, &twin, params))
                        .map(|why| format!("{context}: {why}")),
                );
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}
