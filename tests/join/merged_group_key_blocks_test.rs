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

//! The column a USING or NATURAL join merges and the table's column it reads
//! are two columns to a GROUP BY, and a subquery elsewhere in the statement
//! changes neither which names it accepts nor the order of its rows.

use stoolap::Database;

/// Each join, with the table whose column the merged `k` reads
const JOINS: [(&str, &str); 7] = [
    ("m NATURAL JOIN q", "m"),
    ("m JOIN q USING (k)", "m"),
    ("m NATURAL LEFT JOIN q", "m"),
    ("m LEFT JOIN q USING (k)", "m"),
    ("m RIGHT JOIN q USING (k)", "q"),
    ("m FULL JOIN q USING (k)", "m"),
    ("m JOIN q USING (k) JOIN r USING (k)", "m"),
];

type Rows = Result<Vec<Vec<Option<i64>>>, String>;

fn setup(name: &str) -> Database {
    let db = Database::open(&format!("memory://{name}")).unwrap();
    for sql in [
        "CREATE TABLE m (id INTEGER PRIMARY KEY, k INTEGER)",
        "CREATE TABLE q (qid INTEGER PRIMARY KEY, k INTEGER)",
        "CREATE TABLE r (rid INTEGER PRIMARY KEY, k INTEGER)",
        "INSERT INTO m VALUES (1, 2), (2, 1), (3, 1), (4, 7), (5, NULL)",
        "INSERT INTO q VALUES (1, 1), (2, 2), (3, 9)",
        "INSERT INTO r VALUES (1, 1), (2, 2)",
        "CREATE TABLE o (oid INTEGER PRIMARY KEY)",
        "INSERT INTO o VALUES (1), (2)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    db
}

/// The first two columns of each row `sql` returns, or its error
fn run(db: &Database, sql: &str) -> Rows {
    let rows = db.query(sql, ()).map_err(|e| e.to_string())?;
    rows.map(|row| {
        let row = row.map_err(|e| e.to_string())?;
        (0..2)
            .map(|at| row.get::<Option<i64>>(at).map_err(|e| e.to_string()))
            .collect()
    })
    .collect()
}

/// The statement without a subquery, then with one in its SELECT list, in
/// its ORDER BY and in both
fn forms(item: &str, from: &str, group: &str, key: &str) -> [String; 4] {
    let sql = |list: &str, last: &str| {
        format!("SELECT {item} AS g, COUNT(*) AS c{list} FROM {from} GROUP BY {group} ORDER BY {key}{last}")
    };
    let (list, last) = (", (SELECT 0) AS z", " + (SELECT 0)");
    [sql("", ""), sql(list, ""), sql("", last), sql(list, last)]
}

#[test]
fn an_ungrouped_merged_column_is_refused_beside_a_subquery() {
    let db = setup("merged_group_key_refused");
    for (from, table) in JOINS {
        let of = format!("{table}.k");
        for (item, group, key, missing) in [
            (&*of, &*of, "k + 0", "k"),
            ("k", &of, "COUNT(*)", "k"),
            ("k", "k", &format!("{of} + 0"), &of),
            (&of, "k", "COUNT(*)", &of),
        ] {
            for sql in forms(item, from, group, key) {
                let error = run(&db, &sql).expect_err(&sql);
                let wanted = format!("Column '{missing}' not found");
                assert!(error.contains(&wanted), "{sql}\n  got  {error}");
            }
        }
    }
}

#[test]
fn a_subquery_reading_the_ungrouped_name_is_refused() {
    let db = setup("merged_group_key_correlated");
    let from = "m JOIN q USING (k)";
    for (item, group, read) in [("m.k", "m.k", "k"), ("k", "k", "m.k")] {
        let read_of = |read: &str| {
            format!(
                "SELECT {item}, (SELECT COUNT(*) FROM o WHERE oid = {read}) \
                 FROM {from} GROUP BY {group} ORDER BY 1"
            )
        };
        let error = run(&db, &read_of(read)).expect_err(read);
        assert!(error.contains(&format!("Column '{read}' not found")));
        let grouped = run(&db, &read_of(group)).unwrap();
        assert_eq!(grouped, [[Some(1), Some(1)], [Some(2), Some(1)]]);
    }
}

#[test]
fn a_grouped_name_answers_alike_with_and_without_a_subquery() {
    let db = setup("merged_group_key_grouped");
    for (from, table) in JOINS {
        let of = format!("{table}.k");
        for (item, group, key) in [
            ("k", "k", "k"),
            (&*of, &*of, &*of),
            ("k", &format!("k, {of}"), &format!("{of}, k")),
            (&of, &format!("{of}, k"), "k"),
        ] {
            let [plain, blocks @ ..] = forms(item, from, group, key);
            let wanted = run(&db, &plain).expect(&plain);
            assert!(!wanted.is_empty(), "{plain}");
            for sql in blocks {
                assert_eq!(run(&db, &sql).as_ref(), Ok(&wanted), "{sql}");
            }
        }
    }
}

/// A ROLLUP over both columns rolls up one of them on some rows, which a
/// key sorts by the column it names
#[test]
fn a_rollup_over_both_columns_sorts_by_the_one_named() {
    let db = setup("merged_group_key_rollup");
    let rollup = |list: &str, last: &str| {
        format!(
            "SELECT k, COUNT(*){list} FROM m JOIN q USING (k) GROUP BY ROLLUP(k, m.k) \
             ORDER BY m.k{last}, COUNT(*)"
        )
    };
    // The rows that roll `m.k` up come last, by their counts
    let wanted = [
        [Some(1), Some(2)],
        [Some(2), Some(1)],
        [Some(2), Some(1)],
        [Some(1), Some(2)],
        [None, Some(3)],
    ];
    for sql in [
        rollup("", ""),
        rollup(", (SELECT 0) AS z", ""),
        rollup("", " + (SELECT 0)"),
    ] {
        assert_eq!(run(&db, &sql).expect(&sql), wanted, "{sql}");
    }
}
