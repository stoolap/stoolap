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

//! A hash join asks the rest of its ON of each pair its keys match before
//! the pair's row is made

use stoolap::Database;

/// a and b: ids 1 to 12,000, k = id % 1000, ts = id; a key meets 12 rows
/// of the other side, and b.ts = a.ts + 1000 is the one pair of them within
/// 1,500 after a.ts
fn open(name: &str) -> Database {
    let db = Database::open(&format!("memory://{name}")).unwrap();
    for sql in [
        "CREATE TABLE a (id INTEGER PRIMARY KEY, k INTEGER, ts INTEGER)",
        "CREATE TABLE b (id INTEGER PRIMARY KEY, k INTEGER, ts INTEGER)",
        "INSERT INTO a SELECT value, value % 1000, value FROM generate_series(1, 12000)",
        "INSERT INTO b SELECT value, value % 1000, value FROM generate_series(1, 12000)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    db
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_parallel_hash_join_makes_only_the_pairs_its_residual_passes() {
    use stoolap::test_failpoints::parallel_join_rows;
    let db = open("residual_pair_parallel_rows");
    let on = "ON b.k = a.k AND b.ts > a.ts AND b.ts < a.ts + 1500";
    for (sql, want) in [
        (format!("SELECT a.id, b.id FROM a JOIN b {on}"), 11_000),
        (format!("SELECT COUNT(*) FROM a JOIN b {on}"), 1),
    ] {
        let made = parallel_join_rows();
        let rows = db.query(&sql, ()).unwrap().count();
        let made = parallel_join_rows() - made;
        assert_eq!(rows, want, "{sql}");
        assert!(made > 0, "{sql} runs as a parallel hash join");
        assert_eq!(made, 11_000, "{sql} makes the rows of its matches only");
    }
}

#[cfg(all(feature = "test-failpoints", feature = "parallel"))]
#[test]
fn only_a_residual_asking_a_subquery_probes_on_one_thread() {
    use stoolap::test_failpoints::parallel_probes;
    let db = open("residual_pair_parallel_probes");
    let on = "ON b.k = a.k AND b.ts > a.ts AND b.ts < a.ts + 1500";
    for (sql, rows, across) in [
        (
            "SELECT a.id, b.id, (SELECT MAX(ts) FROM a) FROM a JOIN b ON b.k = a.k".to_string(),
            144_000,
            true,
        ),
        (
            format!("SELECT a.id, b.id, (SELECT MAX(ts) FROM a) FROM a JOIN b {on}"),
            11_000,
            true,
        ),
        (
            format!(
                "SELECT a.id, b.id FROM a JOIN b {on} \
                 AND EXISTS (SELECT 1 FROM a c WHERE c.id = b.id - a.id)"
            ),
            11_000,
            false,
        ),
    ] {
        let probes = parallel_probes();
        assert_eq!(db.query(&sql, ()).unwrap().count(), rows, "{sql}");
        assert_eq!(
            parallel_probes() > probes,
            across,
            "{sql} probes across threads"
        );
    }
}

#[test]
fn a_residual_asked_of_each_pair_answers_as_its_condition() {
    let db = open("residual_pair_answers");
    let count = |sql: &str| -> Result<i64, String> {
        let mut rows = db.query(sql, ()).map_err(|e| e.to_string())?;
        let row = rows.next().unwrap().map_err(|e| e.to_string())?;
        Ok(row.get(0).unwrap())
    };
    let on = "ON b.k = a.k AND b.ts > a.ts AND b.ts < a.ts + 1500";
    for (sql, want) in [
        (format!("SELECT COUNT(*) FROM a JOIN b {on}"), Ok(11_000)),
        (
            format!("SELECT COUNT(*) FROM (SELECT a.id FROM a JOIN b {on}) j"),
            Ok(11_000),
        ),
        (
            format!("SELECT COUNT(*) FROM a LEFT JOIN b {on}"),
            Ok(12_000),
        ),
        (
            format!("SELECT COUNT(a.id) FROM a RIGHT JOIN b {on}"),
            Ok(11_000),
        ),
        (
            format!("SELECT COUNT(*) FROM a JOIN b {on} AND b.ts < (SELECT MAX(ts) FROM a)"),
            Ok(10_999),
        ),
        (
            "SELECT COUNT(*) FROM a JOIN b ON b.k = a.k \
             AND CAST(CASE WHEN a.id = 5 THEN 'x' ELSE '1' END AS INTEGER) < b.ts"
                .to_string(),
            Err("cannot cast TEXT 'x' to INTEGER".to_string()),
        ),
    ] {
        let got = count(&sql);
        match (&got, &want) {
            (Err(got), Err(want)) => assert!(got.contains(want.as_str()), "{sql}: {got}"),
            _ => assert_eq!(got, want, "{sql}"),
        }
    }
    let stmt = db
        .prepare("SELECT COUNT(*) FROM a JOIN b ON b.k = a.k AND b.ts > a.ts AND b.ts < a.ts + $1")
        .unwrap();
    for (within, want) in [(1500, 11_000i64), (500, 0), (2500, 21_000)] {
        let got: i64 = stmt
            .query((within,))
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .get(0)
            .unwrap();
        assert_eq!(got, want, "within {within}");
    }
}
