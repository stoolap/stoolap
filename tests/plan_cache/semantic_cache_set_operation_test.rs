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

use stoolap::Database;

fn ints(db: &Database, sql: &str) -> Vec<i64> {
    db.query(sql, ())
        .unwrap()
        .map(|row| row.unwrap().get(0).unwrap())
        .collect()
}

#[test]
fn a_distinct_set_branch_does_not_cache_its_deduplicated_rows() {
    let mut wrong_counts = Vec::new();
    for size in [100, 110_000] {
        let db = Database::open(&format!("memory://semantic_distinct_set_branch_{size}")).unwrap();
        db.execute("CREATE TABLE t (v INTEGER)", ()).unwrap();
        db.execute(
            &format!("INSERT INTO t SELECT value % 2 FROM generate_series(1, {size})"),
            (),
        )
        .unwrap();

        for (operation, expected) in [
            ("UNION SELECT 2", &[1, 2][..]),
            ("INTERSECT SELECT 1", &[1][..]),
            ("EXCEPT SELECT 2", &[1][..]),
        ] {
            db.clear_semantic_cache().unwrap();
            let mut actual = ints(&db, &format!("SELECT * FROM t WHERE v = 1 {operation}"));
            actual.sort_unstable();
            assert_eq!(actual, expected, "{operation} over {size} rows");

            let count = db
                .query("SELECT * FROM t WHERE v = 1", ())
                .unwrap()
                .map(|row| {
                    assert_eq!(row.unwrap().get::<i64>(0).unwrap(), 1);
                    1
                })
                .sum::<i64>();
            if count != size / 2 {
                wrong_counts.push(format!(
                    "{operation} over {size}: {count}, expected {}",
                    size / 2
                ));
            }
        }
    }
    assert!(wrong_counts.is_empty(), "{}", wrong_counts.join("\n"));
}

#[test]
fn a_limited_union_all_does_not_read_ahead_on_a_right_branch_miss() {
    let mut errors = Vec::new();
    for file in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let db = if file {
            Database::open(&format!("file://{}", dir.path().display())).unwrap()
        } else {
            Database::open("memory://semantic_limited_union_all_miss").unwrap()
        };
        db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, note TEXT)", ())
            .unwrap();
        db.execute(
            "INSERT INTO t SELECT value, CASE WHEN value = 300 THEN 'bad' \
             ELSE CAST(value AS TEXT) END FROM generate_series(1, 110000)",
            (),
        )
        .unwrap();
        if file {
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        }

        let rows = db
            .query(
                "SELECT * FROM t WHERE id = 1 UNION ALL \
                 SELECT * FROM t WHERE CAST(note AS INTEGER) <= 1000 LIMIT 2",
                (),
            )
            .and_then(|rows| {
                rows.map(|row| row?.get::<i64>(0))
                    .collect::<stoolap::Result<Vec<_>>>()
            });
        match rows {
            Ok(rows) => assert_eq!(rows, [1, 1], "file {file}"),
            Err(error) => errors.push(format!("file {file}: {error}")),
        }
    }
    assert!(errors.is_empty(), "{}", errors.join("\n"));
}

#[test]
fn a_limited_union_all_can_use_a_cached_right_branch() {
    let db = Database::open("memory://semantic_limited_union_all_hit").unwrap();
    db.execute("CREATE TABLE t (v INTEGER)", ()).unwrap();
    db.execute("INSERT INTO t VALUES (1), (2), (3)", ())
        .unwrap();

    let hits = || db.semantic_cache_stats().unwrap().hits;
    let read = "SELECT * FROM t WHERE v > 1";
    assert_eq!(ints(&db, read), [2, 3]);
    let before = hits();
    assert_eq!(
        ints(&db, &format!("SELECT 1 UNION ALL {read} LIMIT 2")),
        [1, 2]
    );
    assert_eq!(hits(), before + 1);
}

#[test]
fn a_full_read_inside_a_limited_union_all_right_branch_can_still_cache() {
    let db = Database::open("memory://semantic_limited_union_all_nested_read").unwrap();
    db.execute("CREATE TABLE t (v INTEGER)", ()).unwrap();
    db.execute("INSERT INTO t VALUES (1), (2), (3)", ())
        .unwrap();

    let hits = || db.semantic_cache_stats().unwrap().hits;
    let read = "SELECT * FROM t WHERE v > 1 OFFSET 0";
    assert_eq!(
        ints(
            &db,
            &format!("SELECT 1 UNION ALL SELECT SUM(v) FROM ({read}) d LIMIT 2")
        ),
        [1, 5]
    );
    let before = hits();
    assert_eq!(ints(&db, read), [2, 3]);
    assert_eq!(hits(), before + 1);
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_limited_union_all_does_not_advance_a_narrowed_hit_past_its_last_row() {
    use stoolap::executor::DeadlineSite;
    use stoolap::test_failpoints::{
        count_deadline_charges, deadline_charges, keep_deadlines, FailpointGuard,
    };

    let _guard = FailpointGuard::new();
    let db = Database::open("memory://semantic_limited_union_all_narrowed").unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, note TEXT)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1, '1'), (2, 'bad')", ())
        .unwrap();
    assert_eq!(ints(&db, "SELECT * FROM t WHERE id >= 1"), [1, 2]);

    let before = db.semantic_cache_stats().unwrap().subsumption_hits;
    count_deadline_charges(DeadlineSite::Result);
    let result = db.query_with_timeout(
        "SELECT 0, '0' UNION ALL SELECT * FROM t \
         WHERE id >= 1 AND CAST(note AS INTEGER) = 1 LIMIT 2",
        (),
        60_000,
    );
    let charges = deadline_charges();
    keep_deadlines();
    let rows: Vec<i64> = result
        .unwrap()
        .map(|row| row.unwrap().get(0).unwrap())
        .collect();
    assert_eq!(rows, [0, 1]);
    assert_eq!(
        db.semantic_cache_stats().unwrap().subsumption_hits,
        before + 1
    );
    assert_eq!(charges, 1, "only the first row is judged by the hit");
}
