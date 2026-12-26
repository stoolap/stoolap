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

use stoolap::{Database, Value};
use tempfile::TempDir;

type Row = [Option<i64>; 2];

/// Both sides' keys 1 and 2, which `m` holds twice and once
const INNER: &[Row] = &[[Some(1), Some(2)], [Some(2), Some(1)]];
/// And what `m` alone has
const LEFT: &[Row] = &[
    [Some(1), Some(2)],
    [Some(2), Some(1)],
    [Some(7), Some(1)],
    [None, Some(1)],
];
/// And what `q` alone has
const RIGHT: &[Row] = &[[Some(1), Some(2)], [Some(2), Some(1)], [Some(9), Some(1)]];

/// Each join, with the table whose column the merged `k` reads and the rows
/// of a count by either
const JOINS: [(&str, &str, &[Row]); 6] = [
    ("m NATURAL JOIN q", "m", INNER),
    ("m JOIN q USING (k)", "m", INNER),
    ("m NATURAL LEFT JOIN q", "m", LEFT),
    ("m LEFT JOIN q USING (k)", "m", LEFT),
    ("m RIGHT JOIN q USING (k)", "q", RIGHT),
    ("m JOIN q USING (k) JOIN r USING (k)", "m", INNER),
];

const FULL: &str = "m FULL JOIN q USING (k)";

/// The tables in memory, and sealed in a file
fn setup(name: &str) -> [(Database, TempDir); 2] {
    let open = |dsn: &str, dir: TempDir, seal: bool| {
        let db = Database::open(dsn).unwrap();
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
        if seal {
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        }
        (db, dir)
    };
    let dir = tempfile::tempdir().unwrap();
    let sealed = format!(
        "file://{}?sync_mode=none&checkpoint_on_close=off&checkpoint_interval=0",
        dir.path().display()
    );
    let hot = format!("memory://{name}");
    [
        open(&hot, tempfile::tempdir().unwrap(), false),
        open(&sealed, dir, true),
    ]
}

/// The first two columns of each row the prepared `sql` returns, or its error
fn run(db: &Database, sql: &str, params: Vec<Value>) -> Result<Vec<Row>, String> {
    let statement = db.prepare(sql).map_err(|e| e.to_string())?;
    let rows = statement.query(params).map_err(|e| e.to_string())?;
    rows.map(|row| {
        let row = row.map_err(|e| e.to_string())?;
        let value = |at| row.get::<Option<i64>>(at).map_err(|e| e.to_string());
        Ok([value(0)?, value(1)?])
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
    let joins = JOINS.iter().map(|&(from, table, _)| (from, table));
    for (db, _dir) in &setup("merged_group_key_refused") {
        for (from, table) in joins.clone().chain([(FULL, "m")]) {
            let of = format!("{table}.k");
            for (item, group, key, missing) in [
                (&*of, &*of, "k + 0", "k"),
                ("k", &of, "COUNT(*)", "k"),
                ("k", "k", &format!("{of} + 0"), &of),
                (&of, "k", "COUNT(*)", &of),
            ] {
                for sql in forms(item, from, group, key) {
                    let error = run(db, &sql, vec![]).expect_err(&sql);
                    let wanted = format!("Column '{missing}' not found");
                    assert!(error.contains(&wanted), "{sql}\n  got  {error}");
                }
            }
        }
    }
}

/// Every clause over the groups reads the grouped name alone; a WHERE reads
/// the rows, which have both
#[test]
fn each_clause_over_the_groups_refuses_the_ungrouped_name() {
    let one = [[Some(1), Some(2)]];
    let clauses: [(&str, &str, &str, &[Row]); 5] = [
        ("{g}", "", "HAVING {n} < $1", &one),
        ("{g}", "", "HAVING CASE WHEN {n} < $1 THEN TRUE END", &one),
        (
            "CASE WHEN {n} < $1 THEN 5 END",
            "",
            "ORDER BY 1",
            &[[Some(5), Some(2)], [None, Some(1)]],
        ),
        (
            "{g}",
            "",
            "ORDER BY {n} * (1 - $1)",
            &[[Some(2), Some(1)], [Some(1), Some(2)]],
        ),
        ("{g}", "WHERE {n} < $1", "", &one),
    ];
    for (db, _dir) in &setup("merged_group_key_clauses") {
        for (grouped, other) in [("m.k", "k"), ("k", "m.k")] {
            for (item, where_, last, wanted) in clauses {
                let sql = |name: &str| {
                    format!(
                        "SELECT {item}, COUNT(*), (SELECT 0) FROM m JOIN q USING (k) {where_} \
                         GROUP BY {{g}} {last}"
                    )
                    .replace("{g}", grouped)
                    .replace("{n}", name)
                };
                let two = || vec![Value::Integer(2)];
                assert_eq!(
                    run(db, &sql(grouped), two()).as_deref(),
                    Ok(wanted),
                    "{}",
                    sql(grouped)
                );
                let got = run(db, &sql(other), two());
                if where_.is_empty() {
                    let error = got.expect_err(&sql(other));
                    let missing = format!("Column '{other}' not found");
                    assert!(error.contains(&missing), "{}: {error}", sql(other));
                } else {
                    assert_eq!(got.as_deref(), Ok(wanted), "{}", sql(other));
                }
            }
        }
    }
}

#[test]
fn a_subquery_reading_the_ungrouped_name_is_refused() {
    for (db, _dir) in &setup("merged_group_key_correlated") {
        for (item, group, read) in [("m.k", "m.k", "k"), ("k", "k", "m.k")] {
            let read_of = |read: &str| {
                format!(
                    "SELECT {item}, (SELECT COUNT(*) FROM o WHERE oid = {read}) \
                     FROM m JOIN q USING (k) GROUP BY {group} ORDER BY 1"
                )
            };
            let error = run(db, &read_of(read), vec![]).expect_err(read);
            assert!(error.contains(&format!("Column '{read}' not found")));
            let grouped = run(db, &read_of(group), vec![]).unwrap();
            assert_eq!(grouped, [[Some(1), Some(1)], [Some(2), Some(1)]]);
        }
    }
}

#[test]
fn a_grouped_name_answers_alike_with_and_without_a_subquery() {
    // Of a full join `m.k` is NULL on `q`'s own row, whose merged `k` is 9
    let merged: &[Row] = &[
        [Some(1), Some(2)],
        [Some(2), Some(1)],
        [Some(7), Some(1)],
        [Some(9), Some(1)],
        [None, Some(1)],
    ];
    let table: &[Row] = &[
        [Some(1), Some(2)],
        [Some(2), Some(1)],
        [Some(7), Some(1)],
        [None, Some(2)],
    ];
    let table_by_both: &[Row] = &[
        [Some(1), Some(2)],
        [Some(2), Some(1)],
        [Some(7), Some(1)],
        [None, Some(1)],
        [None, Some(1)],
    ];
    let full = (FULL, "m", [merged, table, merged, table_by_both]);
    let joins = JOINS.map(|(from, table, rows)| (from, table, [rows; 4]));
    for (db, _dir) in &setup("merged_group_key_grouped") {
        for (from, table, wanted) in joins.into_iter().chain([full]) {
            let of = format!("{table}.k");
            let shapes = [
                ("k", "k", "k"),
                (&*of, &*of, &*of),
                ("k", &format!("k, {of}"), &format!("{of}, k")),
                (&of, &format!("{of}, k"), "k"),
            ];
            for ((item, group, key), wanted) in shapes.into_iter().zip(wanted) {
                for sql in forms(item, from, group, key) {
                    assert_eq!(run(db, &sql, vec![]).as_deref(), Ok(wanted), "{sql}");
                }
            }
        }
    }
}

/// A ROLLUP over both columns rolls up one of them on some rows, which a
/// key sorts by the column it names
#[test]
fn a_rollup_over_both_columns_sorts_by_the_one_named() {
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
    for (db, _dir) in &setup("merged_group_key_rollup") {
        for sql in [
            rollup("", ""),
            rollup(", (SELECT 0) AS z", ""),
            rollup("", " + (SELECT 0)"),
        ] {
            assert_eq!(run(db, &sql, vec![]).expect(&sql), wanted, "{sql}");
        }
    }
}

#[test]
fn an_inner_join_keeps_the_type_of_the_other_sides_key() {
    for (db, _dir) in &setup("merged_group_key_other_type") {
        db.execute("CREATE TABLE f (fid INTEGER PRIMARY KEY, k FLOAT)", ())
            .unwrap();
        db.execute("INSERT INTO f VALUES (1, 1.0), (2, 2.0)", ())
            .unwrap();
        for scalar in ["", ", (SELECT 0)"] {
            let sql = format!(
                "SELECT k, f.k, COUNT(*){scalar} FROM m JOIN f USING (k) GROUP BY k, f.k ORDER BY k"
            );
            let rows = db.prepare(&sql).unwrap().query(()).unwrap();
            let got: Vec<_> = rows
                .map(|row| {
                    let row = row.unwrap();
                    (row.get::<Value>(0).unwrap(), row.get::<Value>(1).unwrap())
                })
                .collect();
            assert!(
                matches!(
                    got.as_slice(),
                    [
                        (Value::Integer(1), Value::Float(1.0)),
                        (Value::Integer(2), Value::Float(2.0))
                    ]
                ),
                "{sql}: {got:?}"
            );
        }
    }
}

#[test]
fn correlated_blocks_read_both_names_before_and_after_grouping() {
    let sql = "SELECT SUM((SELECT k + m.k)), (SELECT k + m.k) \
               FROM m JOIN q USING (k) WHERE m.k > $1 \
               GROUP BY k, m.k HAVING k + m.k > 0 ORDER BY k";
    for (db, _dir) in &setup("merged_group_key_correlated_both") {
        assert_eq!(
            run(db, sql, vec![Value::Integer(0)]).unwrap(),
            [[Some(4), Some(2)], [Some(4), Some(4)]]
        );
    }
}

#[test]
fn windows_keep_the_rollup_slots_of_both_names_separate() {
    let wanted = [
        [Some(1), Some(1)],
        [Some(2), Some(2)],
        [Some(1), Some(3)],
        [Some(2), Some(3)],
        [None, Some(3)],
    ];
    for (db, _dir) in &setup("merged_group_key_rollup_window") {
        for scalar in ["", ", (SELECT 0)"] {
            let sql = format!(
                "SELECT k, RANK() OVER (ORDER BY GROUPING(m.k), m.k){scalar} \
                 FROM m JOIN q USING (k) GROUP BY ROLLUP(k, m.k) \
                 ORDER BY GROUPING(k), GROUPING(m.k), k, m.k"
            );
            assert_eq!(run(db, &sql, vec![]).unwrap(), wanted, "{sql}");
        }
    }
}
