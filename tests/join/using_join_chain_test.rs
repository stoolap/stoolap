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

//! A chain of joins with USING merges each key into the next merge: a name
//! qualified by a table reads that table's column, NULL on a row the table
//! has no part in, in the SELECT list, ORDER BY and DISTINCT ON alike, and
//! the bare name reads the chain's merged column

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

const RECORDED: oracle::Answers = answers!("using_join_chain");

const RIGHT: &str = "a RIGHT JOIN b USING (k) RIGHT JOIN d USING (k)";

/// Each chain, the same chain joined ON its merges' equalities, and the
/// merged `k` written over the ON chain; every chain's merged `k` is
/// unique, so sorting by it last orders every row
const CHAINS: &[(&str, &str, &str)] = &[
    (
        RIGHT,
        "a RIGHT JOIN b ON b.k = a.k RIGHT JOIN d ON d.k = b.k",
        "d.k",
    ),
    (
        "a RIGHT JOIN b USING (k) RIGHT JOIN d USING (k) RIGHT JOIN e USING (k)",
        "a RIGHT JOIN b ON b.k = a.k RIGHT JOIN d ON d.k = b.k RIGHT JOIN e ON e.k = d.k",
        "e.k",
    ),
    (
        "d LEFT JOIN b USING (k) LEFT JOIN a USING (k)",
        "d LEFT JOIN b ON b.k = d.k LEFT JOIN a ON a.k = d.k",
        "d.k",
    ),
    (
        "a FULL JOIN b USING (k) FULL JOIN d USING (k)",
        "a FULL JOIN b ON b.k = a.k FULL JOIN d ON d.k = COALESCE(a.k, b.k)",
        "COALESCE(a.k, b.k, d.k)",
    ),
];

/// Each statement's SELECT list, WHERE and tail, `@k` the merged `k`
const CASES: &[(&str, &str, &str)] = &[
    ("b.k, b.y, d.k", "", "ORDER BY @k"),
    ("a.k, b.k, d.k, @k AS k", "", "ORDER BY @k"),
    ("b.k AS bk, a.k AS ak, d.k", "", "ORDER BY @k"),
    ("b.k", "WHERE d.z = $1", "ORDER BY @k"),
    ("b.k, d.k", "", "ORDER BY @k LIMIT 2"),
    ("b.*, d.k", "", "ORDER BY @k"),
    // Keys the SELECT list leaves out
    ("b.k AS bk, a.k AS ak", "", "ORDER BY d.k, @k"),
    ("b.k, a.k", "", "ORDER BY d.k, @k"),
    ("d.z", "", "ORDER BY b.k, d.z"),
    ("d.k", "", "ORDER BY a.k DESC, @k"),
    ("d.z", "", "ORDER BY b.k, d.z LIMIT 3"),
    ("DISTINCT ON (b.k) d.z", "", "ORDER BY b.k, d.z"),
    ("b.k, COUNT(*)", "", "GROUP BY b.k ORDER BY b.k"),
    (
        "b.k, ROW_NUMBER() OVER (ORDER BY @k) AS n",
        "",
        "ORDER BY @k",
    ),
];

#[test]
fn a_table_s_own_key_after_two_right_joins_using_reads_that_table() {
    let dir = tempfile::tempdir().unwrap();
    for (_, db) in databases(&dir, "using_join_chain_own_key") {
        let sql = format!("SELECT b.k, b.y, d.k FROM {RIGHT} ORDER BY d.k");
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
        let sql = format!("SELECT b.k AS bk, a.k AS ak FROM {RIGHT} ORDER BY d.k");
        assert_eq!(
            rows(&db, &sql, false).unwrap(),
            [
                "bk|ak",
                "Integer(2)|Integer(2)",
                "Null(Null)|Null(Null)",
                "Integer(4)|Integer(4)",
                "Null(Null)|Null(Null)",
            ]
        );
    }
}

#[test]
fn a_using_join_chain_answers_as_the_on_chain() {
    let dir = tempfile::tempdir().unwrap();
    let mut wrong = Vec::new();
    for (context, db) in databases(&dir, "using_join_chain_on_twin") {
        for (using, on, merged) in CHAINS {
            for (items, filter, tail) in CASES {
                let rest = [*filter, tail].join(" ");
                let rest = rest.trim_start();
                let sql = format!("SELECT {items} FROM {using} {rest}").replace("@k", "k");
                let twin = format!("SELECT {items} FROM {on} {rest}").replace("@k", merged);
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
