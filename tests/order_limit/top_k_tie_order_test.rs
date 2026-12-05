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

//! Rows whose ORDER BY keys tie come in row id order, the oldest first, in
//! either direction: an ORDER BY with a LIMIT answers the first rows of the
//! same ORDER BY without one, whether the rows are hot or sealed

use stoolap::Database;

/// `s(id, w, u)` over ids 1..=2000, `w` NULL on every third id and else
/// `id % 2`, `u` = `id % 7`, with an index on `w` and one on `u`: in
/// memory, hot in a file database, sealed in one, or sealed with the ids
/// from 1801 hot
fn table(state: &str, dir: &std::path::Path) -> Database {
    let dsn = match state {
        "memory" => format!("memory://top_k_tie_order_{}", dir.display()),
        _ => format!(
            "file://{}?checkpoint_interval=3600&checkpoint_on_close=off",
            dir.display()
        ),
    };
    let db = Database::open(&dsn).unwrap();
    db.execute(
        "CREATE TABLE s (id INTEGER PRIMARY KEY, w INTEGER, u INTEGER)",
        (),
    )
    .unwrap();
    db.execute("CREATE INDEX sw ON s(w)", ()).unwrap();
    db.execute("CREATE INDEX su ON s(u)", ()).unwrap();
    let insert = |from: i64, to: i64| {
        let sql = "INSERT INTO s SELECT value, \
                   CASE WHEN value % 3 = 0 THEN NULL ELSE value % 2 END, value % 7 \
                   FROM generate_series($1, $2)";
        db.execute(sql, (from, to)).unwrap();
    };
    match state {
        "sealed" => {
            insert(1, 2000);
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        }
        "sealed and hot" => {
            insert(1, 1800);
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
            insert(1801, 2000);
        }
        _ => insert(1, 2000),
    }
    db
}

fn ids(db: &Database, sql: &str) -> Vec<i64> {
    db.query(sql, ())
        .unwrap()
        .map(|row| row.unwrap().get::<i64>(0).unwrap())
        .collect()
}

#[test]
fn tied_keys_come_oldest_first_whether_the_rows_are_hot_or_sealed() {
    let orders = [
        ("w", "w + 0, id"),
        ("w DESC", "w + 0 DESC, id"),
        ("w NULLS LAST", "w + 0 NULLS LAST, id"),
        ("w DESC NULLS LAST", "w + 0 DESC NULLS LAST, id"),
    ];
    for state in ["memory", "hot", "sealed", "sealed and hot"] {
        let dir = tempfile::tempdir().unwrap();
        let db = table(state, dir.path());
        for filter in ["", "WHERE u = 3 ", "WHERE w >= 0 "] {
            for (order, twin) in orders {
                for limit in [3, 700] {
                    let sql = format!("SELECT id FROM s {filter}ORDER BY {order} LIMIT {limit}");
                    let expected =
                        format!("SELECT id FROM s {filter}ORDER BY {twin} LIMIT {limit}");
                    assert_eq!(ids(&db, &sql), ids(&db, &expected), "{state}: {sql}");
                }
            }
        }
    }
}

/// A sealed volume sorted on `k`, four runs of 5,000 rows: a DESC top-k
/// reads the run of the heap's worst key from the run's first row, the
/// oldest, and stops at the first row the heap refuses
#[cfg(feature = "test-failpoints")]
#[test]
fn a_sorted_volume_reads_the_tied_run_from_its_oldest_row() {
    use stoolap::test_failpoints::top_k_cold_rows;
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!(
        "file://{}?checkpoint_interval=3600&checkpoint_on_close=off",
        dir.path().display()
    );
    let db = Database::open(&dsn).unwrap();
    db.execute("CREATE TABLE v (id INTEGER PRIMARY KEY, k INTEGER)", ())
        .unwrap();
    db.execute(
        "INSERT INTO v SELECT value, (value - 1) / 5000 FROM generate_series(1, 20000)",
        (),
    )
    .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    for filter in ["", "WHERE id % 3 = 0 "] {
        for limit in ["3", "5003", "4 OFFSET 4998"] {
            let sql = format!("SELECT id FROM v {filter}ORDER BY k DESC LIMIT {limit}");
            let twin = format!("SELECT id FROM v {filter}ORDER BY k + 0 DESC, id LIMIT {limit}");
            let before = top_k_cold_rows();
            let got = ids(&db, &sql);
            let built = top_k_cold_rows() - before;
            assert_eq!(got, ids(&db, &twin), "{sql}");
            if limit == "3" {
                assert!(built <= 16, "{sql}: built {built} sealed rows");
            }
        }
    }
}

#[test]
fn tied_keys_of_an_index_prefix_walk_come_oldest_first() {
    for state in ["memory", "hot", "sealed", "sealed and hot"] {
        let dir = tempfile::tempdir().unwrap();
        let db = table(state, dir.path());
        db.execute("CREATE INDEX suw ON s(u, w)", ()).unwrap();
        for (order, twin) in [
            ("w DESC", "w + 0 DESC, id"),
            ("w DESC NULLS LAST", "w + 0 DESC NULLS LAST, id"),
            ("w", "w + 0, id"),
        ] {
            for limit in [3, 200] {
                let sql = format!("SELECT id FROM s WHERE u = 3 ORDER BY {order} LIMIT {limit}");
                let expected =
                    format!("SELECT id FROM s WHERE u = 3 ORDER BY {twin} LIMIT {limit}");
                assert_eq!(ids(&db, &sql), ids(&db, &expected), "{state}: {sql}");
            }
        }
    }
}
