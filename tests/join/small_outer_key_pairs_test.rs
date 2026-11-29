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

//! A small outer side narrows the inner table by every column equality of
//! the ON, whatever their order, and the join answers as before

use stoolap::Database;

const ROWS: i64 = 140_000;

/// The ids of `t` the outer side `s` names, each matching one row of `t`
/// by k and ts, all in `t`'s second row group
fn outer_ids() -> Vec<i64> {
    (0..30).map(|j| 70_000 + j * 67).collect()
}

/// `t`: k = 'k' || id % 100, ts = id / 100 (ascending), v = id, over three
/// row groups; `s`: the rows of `outer_ids`, with a FLOAT copy of ts and a
/// row whose k is NULL
fn tables(dir: &tempfile::TempDir, seal: bool) -> Database {
    let db = Database::open(&format!(
        "file://{}?sync_mode=none&checkpoint_on_close=off&checkpoint_interval=0",
        dir.path().display()
    ))
    .unwrap();
    let ids: Vec<String> = outer_ids().iter().map(|id| id.to_string()).collect();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, k TEXT NOT NULL, ts INTEGER NOT NULL, \
         v INTEGER NOT NULL, UNIQUE (k, ts))"
            .to_string(),
        format!(
            "INSERT INTO t SELECT value, 'k' || CAST(value % 100 AS TEXT), value / 100, value \
             FROM generate_series(1, {ROWS})"
        ),
        "CREATE TABLE s (id INTEGER PRIMARY KEY, k TEXT, ts INTEGER, tsf FLOAT)".to_string(),
        format!(
            "INSERT INTO s SELECT id, 'k' || CAST(id % 100 AS TEXT), id / 100, \
             CAST(id / 100 AS FLOAT) FROM t WHERE id IN ({})",
            ids.join(", ")
        ),
        "INSERT INTO s VALUES (1, NULL, 700, 700.0)".to_string(),
    ] {
        db.execute(&sql, ()).unwrap();
    }
    if seal {
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    db
}

/// The count and the sum of `t.v` the join of `sides` answers
fn answer(db: &Database, sides: &str, on: &str) -> (i64, i64) {
    let sql = format!("SELECT COUNT(*), SUM(t.v) FROM {sides} ON {on}");
    let row = db.query(&sql, ()).unwrap().next().unwrap().unwrap();
    (row.get(0).unwrap(), row.get(1).unwrap_or(0))
}

/// The keys in either order, and after an equality of two inner columns
const ORDERS: [&str; 3] = [
    "t.k = s.k AND t.ts = s.ts",
    "t.ts = s.ts AND t.k = s.k",
    "t.id = t.v AND t.k = s.k AND t.ts = s.ts",
];

/// The inner table on the right, and on the left
const BOTH_SIDES: [&str; 2] = ["s JOIN t", "t JOIN s"];

#[test]
fn every_key_pair_answers_as_the_rows_it_names() {
    let want = (30, outer_ids().iter().sum::<i64>());
    for seal in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let db = tables(&dir, seal);
        for on in ORDERS.into_iter().chain([
            // A FLOAT key narrows no INTEGER column; the k pair still does
            "t.k = s.k AND t.ts = s.tsf",
            "t.ts = s.tsf AND t.k = s.k",
            // One inner column bound twice
            "t.ts = s.ts AND t.ts = s.ts AND t.k = s.k",
            // An equality of two inner columns is no key pair
            "t.k = s.k AND t.id = t.v AND t.ts = s.ts",
        ]) {
            for sides in BOTH_SIDES {
                assert_eq!(answer(&db, sides, on), want, "seal={seal}: {sides} ON {on}");
            }
        }
    }
}

#[cfg(feature = "test-failpoints")]
#[test]
fn any_order_of_the_keys_leaves_the_last_inner_group_unread() {
    use stoolap::test_failpoints::take_group_column_decodes;
    let mut wrong = Vec::new();
    for (sides, on) in BOTH_SIDES.iter().flat_map(|s| ORDERS.map(|o| (*s, o))) {
        // Its own database: decoded groups are shared across statements
        let dir = tempfile::tempdir().unwrap();
        let db = tables(&dir, true);
        take_group_column_decodes();
        assert_eq!(answer(&db, sides, on).0, 30, "{sides} ON {on}");
        let decodes = take_group_column_decodes();
        if decodes.iter().any(|&(_, group)| group == 2) {
            wrong.push(format!("{sides} ON {on}: {decodes:?}"));
        }
    }
    assert!(
        wrong.is_empty(),
        "a row group the keys name no row of was read:\n{}",
        wrong.join("\n")
    );
}

/// `a`, `b` and `c` holding `rows`, which a USING (k) join merges; `w`'s
/// match_k = id % 50 and bucket = id % 1000, with one more row of bucket 7
/// and match_k 2
fn using_tables(dir: &tempfile::TempDir, seal: bool, rows: &[&str]) -> Database {
    let db = Database::open(&format!(
        "file://{}?sync_mode=none&checkpoint_on_close=off&checkpoint_interval=0",
        dir.path().display()
    ))
    .unwrap();
    let tables = [
        "CREATE TABLE a (id INTEGER PRIMARY KEY, k INTEGER)".to_string(),
        "CREATE TABLE b (id INTEGER PRIMARY KEY, k INTEGER, bucket INTEGER)".to_string(),
        "CREATE TABLE c (id INTEGER PRIMARY KEY, k INTEGER, bucket INTEGER)".to_string(),
        "CREATE TABLE w (id INTEGER PRIMARY KEY, bucket INTEGER, match_k INTEGER)".to_string(),
        format!(
            "INSERT INTO w SELECT value, value % 1000, value % 50 FROM generate_series(1, {ROWS})"
        ),
        "INSERT INTO w VALUES (300000, 7, 2)".to_string(),
    ];
    for sql in tables
        .iter()
        .map(String::as_str)
        .chain(rows.iter().copied())
    {
        db.execute(sql, ()).unwrap();
    }
    if seal {
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    db
}

#[test]
fn a_key_named_after_a_using_merge_narrows_by_the_value_the_join_reads() {
    // id % 50 meets a key of 1 or 2 2,800 times, and the extra row meets 2
    let one = ROWS / 50;
    let two = ROWS / 50 + 1;
    // A FULL join's bare k is the merge: 1 from a, 2 from b
    let full = [
        "INSERT INTO a VALUES (1, 1)",
        "INSERT INTO b VALUES (1, 2, 7)",
    ];
    // A RIGHT join's bare k is b's: 2 and 1
    let right = [
        "INSERT INTO a VALUES (1, 1)",
        "INSERT INTO b VALUES (1, 2, 7), (2, 1, 7)",
    ];
    // The merge holds 1 alone; c.k is 2
    let cross = [
        "INSERT INTO a VALUES (1, 1)",
        "INSERT INTO b VALUES (1, 1, 7)",
        "INSERT INTO c VALUES (1, 2, 7)",
    ];
    let full_join = "a FULL JOIN b USING (k) JOIN w";
    let right_join = "a RIGHT JOIN b USING (k) JOIN w";
    let left_join = "a LEFT JOIN b USING (k) JOIN w";
    let cross_join = "a FULL JOIN b USING (k) CROSS JOIN c JOIN w";
    // w.id 1 and 2 hold bucket = match_k; the key reads w's primary key
    let by_id = "w.bucket = w.match_k AND w.id = k";
    let cases: [(&[&str], &str, &str, i64); 15] = [
        (&full, full_join, "w.id = k", 2),
        (&full, full_join, by_id, 2),
        (&right, right_join, "w.id = k", 2),
        (&right, right_join, by_id, 2),
        (&right, right_join, "w.id = k AND w.bucket = w.match_k", 2),
        // A LEFT join's bare k is a's: 1
        (&right, left_join, by_id, 1),
        (&full, full_join, "w.match_k = k", one + two),
        (&full, full_join, "w.bucket = b.bucket AND w.match_k = k", 1),
        (&full, full_join, "w.match_k = k AND w.bucket = b.bucket", 1),
        (&right, right_join, "w.match_k = k", one + two),
        (
            &right,
            right_join,
            "w.bucket = b.bucket AND w.match_k = k",
            1,
        ),
        (
            &right,
            right_join,
            "w.match_k = k AND w.bucket = b.bucket",
            1,
        ),
        (&cross, cross_join, "w.match_k = c.k", two),
        (
            &cross,
            cross_join,
            "w.bucket = c.bucket AND w.match_k = c.k",
            1,
        ),
        (
            &cross,
            cross_join,
            "w.match_k = c.k AND w.bucket = c.bucket",
            1,
        ),
    ];
    let mut wrong = Vec::new();
    for seal in [true, false] {
        for (rows, sides, on, want) in cases {
            let dir = tempfile::tempdir().unwrap();
            let db = using_tables(&dir, seal, rows);
            let sql = format!("SELECT COUNT(*) FROM {sides} ON {on}");
            let row = db.query(&sql, ()).unwrap().next().unwrap().unwrap();
            let got: i64 = row.get(0).unwrap();
            if got != want {
                wrong.push(format!("seal={seal}: {sql}: {got}, want {want}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_key_no_one_column_carries_runs_the_hash_join_once() {
    use stoolap::test_failpoints::join_side_runs;
    let right = [
        "INSERT INTO a VALUES (1, 1)",
        "INSERT INTO b VALUES (1, 2, 7), (2, 1, 7)",
    ];
    let sides = "a RIGHT JOIN b USING (k) JOIN w";
    let mut wrong = Vec::new();
    for seal in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let db = using_tables(&dir, seal, &right);
        let runs = |on: &str| {
            let sql = format!("SELECT COUNT(*) FROM {sides} ON {on}");
            let before = join_side_runs();
            let row = db.query(&sql, ()).unwrap().next().unwrap().unwrap();
            let got: i64 = row.get(0).unwrap();
            (got, join_side_runs() - before)
        };
        // An expression key never probes: the hash join reads each side once
        let (_, hash) = runs("w.id + 0 = k");
        for on in ["w.id = k", "w.bucket = w.match_k AND w.id = k"] {
            let (got, ran) = runs(on);
            if (got, ran) != (2, hash) {
                wrong.push(format!(
                    "seal={seal}: ON {on}: {got} rows, {ran} side runs, want 2 and {hash}"
                ));
            }
            let plan: Vec<String> = db
                .query(&format!("EXPLAIN SELECT COUNT(*) FROM {sides} ON {on}"), ())
                .unwrap()
                .map(|row| row.unwrap().get::<String>(0).unwrap())
                .collect();
            if plan.iter().any(|line| line.contains("Index Nested Loop")) {
                wrong.push(format!(
                    "seal={seal}: ON {on}: EXPLAIN shows an index join:\n{}",
                    plan.join("\n")
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_key_one_derived_source_names_keeps_the_index_join() {
    use stoolap::test_failpoints::hot_scan_step_rows;
    let db = Database::open("memory://small_outer_key_pairs_derived_source").unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)", ())
        .unwrap();
    db.execute(
        "INSERT INTO t SELECT value, value * 10 FROM generate_series(1, 2000)",
        (),
    )
    .unwrap();
    for sql in [
        "SELECT k, m, t.v FROM (SELECT 1 AS k) JOIN (SELECT 1 AS m) ON k = m JOIN t ON t.id = k",
        // Read twice, the CTE is not inlined and EXPLAIN names its columns
        "WITH c AS (SELECT 1 AS k) SELECT k, m, t.v FROM c JOIN (SELECT 1 AS m) ON k = m \
         JOIN t ON t.id = k WHERE k IN (SELECT k FROM c)",
    ] {
        let plan: Vec<String> = db
            .query(&format!("EXPLAIN {sql}"), ())
            .unwrap()
            .map(|row| row.unwrap().get::<String>(0).unwrap())
            .collect();
        assert!(
            plan.iter()
                .any(|line| line.contains("Index Nested Loop (PK)")),
            "{sql}\n{}",
            plan.join("\n")
        );
        let before = hot_scan_step_rows();
        let rows: Vec<(i64, i64, i64)> = db
            .query(sql, ())
            .unwrap()
            .map(|row| {
                let row = row.unwrap();
                (
                    row.get(0).unwrap(),
                    row.get(1).unwrap(),
                    row.get(2).unwrap(),
                )
            })
            .collect();
        assert_eq!(rows, [(1, 1, 10)], "{sql}");
        assert_eq!(hot_scan_step_rows() - before, 0, "{sql} scanned t");
    }
}
