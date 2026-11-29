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

/// `a` and `b` meet by `USING (k)` in a FULL join, so a bare `k` reads the
/// merged value; `w`'s match_k = id % 50 and bucket = id % 1000, with one
/// more row of bucket 7 and match_k 2, which only `b`'s row meets
fn using_tables(dir: &tempfile::TempDir, seal: bool) -> Database {
    let db = Database::open(&format!(
        "file://{}?sync_mode=none&checkpoint_on_close=off&checkpoint_interval=0",
        dir.path().display()
    ))
    .unwrap();
    for sql in [
        "CREATE TABLE a (id INTEGER PRIMARY KEY, k INTEGER)".to_string(),
        "CREATE TABLE b (id INTEGER PRIMARY KEY, k INTEGER, bucket INTEGER)".to_string(),
        "CREATE TABLE w (id INTEGER PRIMARY KEY, bucket INTEGER, match_k INTEGER)".to_string(),
        "INSERT INTO a VALUES (1, 1)".to_string(),
        "INSERT INTO b VALUES (1, 2, 7)".to_string(),
        format!(
            "INSERT INTO w SELECT value, value % 1000, value % 50 FROM generate_series(1, {ROWS})"
        ),
        "INSERT INTO w VALUES (300000, 7, 2)".to_string(),
    ] {
        db.execute(&sql, ()).unwrap();
    }
    if seal {
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    db
}

#[test]
fn a_using_column_narrows_by_the_value_the_join_reads() {
    // k is 1 from a and 2 from b: id % 50 meets each 2,800 times, and the
    // extra row meets 2
    let either = 2 * (ROWS / 50) + 1;
    for seal in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let db = using_tables(&dir, seal);
        for (on, want) in [
            ("w.match_k = k", either),
            ("w.bucket = b.bucket AND w.match_k = k", 1),
            ("w.match_k = k AND w.bucket = b.bucket", 1),
        ] {
            let sql = format!("SELECT COUNT(*) FROM a FULL JOIN b USING (k) JOIN w ON {on}");
            let got: i64 = db
                .query(&sql, ())
                .unwrap()
                .next()
                .unwrap()
                .unwrap()
                .get(0)
                .unwrap();
            assert_eq!(got, want, "seal={seal}: {sql}");
        }
    }
}
