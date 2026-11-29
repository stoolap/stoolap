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

//! An ON equality whose one side reads only the left input and whose other
//! side reads only the right one is a hash key, a plain column or not

use stoolap::Database;

/// a: (1, 1, '2'), (2, 2, 'x'), (3, NULL, '4'), (4, 0, '0');
/// b: (1, 2, '2'), (2, 4, 'x'), (3, 6, NULL), (4, NULL, '4')
fn open(name: &str) -> Database {
    let db = Database::open(&format!("memory://{name}")).unwrap();
    for sql in [
        "CREATE TABLE a (id INTEGER PRIMARY KEY, x INTEGER, s TEXT)",
        "CREATE TABLE b (id INTEGER PRIMARY KEY, y INTEGER, t TEXT)",
        "INSERT INTO a VALUES (1, 1, '2'), (2, 2, 'x'), (3, NULL, '4'), (4, 0, '0')",
        "INSERT INTO b VALUES (1, 2, '2'), (2, 4, 'x'), (3, 6, NULL), (4, NULL, '4')",
    ] {
        db.execute(sql, ()).unwrap();
    }
    db
}

/// Each row of `sql` as its columns' integers, None for a NULL, or the error
fn pairs(db: &Database, sql: &str) -> Result<Vec<Vec<Option<i64>>>, String> {
    let rows = db.query(sql, ()).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for row in rows {
        let row = row.map_err(|e| e.to_string())?;
        out.push(
            (0..row.len())
                .map(|i| row.get::<Option<i64>>(i).unwrap())
                .collect(),
        );
    }
    Ok(out)
}

/// The lines of `EXPLAIN ANALYZE sql`
fn analyzed(db: &Database, sql: &str) -> Vec<String> {
    db.query(&format!("EXPLAIN ANALYZE {sql}"), ())
        .unwrap()
        .map(|row| row.unwrap().get::<String>(0).unwrap())
        .collect()
}

fn rows(want: &[&[Option<i64>]]) -> Vec<Vec<Option<i64>>> {
    want.iter().map(|row| row.to_vec()).collect()
}

#[test]
fn a_key_computed_on_one_side_runs_as_a_hash_join() {
    let db = open("expression_key_hash");
    let sql = "SELECT a.id, b.id FROM a JOIN b ON b.y = a.x * 2 ORDER BY a.id";
    let plan = analyzed(&db, sql);
    assert!(
        plan.iter().any(|line| line.contains("Hash Join")),
        "the plan names the hash join: {plan:?}"
    );
    assert!(
        plan.iter()
            .any(|line| line.starts_with("Paths:") && line.contains("join.hash")),
        "the run takes the hash join: {plan:?}"
    );
    let want = rows(&[&[Some(1), Some(1)], &[Some(2), Some(2)]]);
    assert_eq!(pairs(&db, sql), Ok(want));
}

#[test]
fn expression_keys_answer_as_written_in_every_join_type() {
    let db = open("expression_key_types");
    let (one, two) = ([Some(1), Some(1)], [Some(2), Some(2)]);
    let cases: [(&str, Vec<Vec<Option<i64>>>); 5] = [
        (
            "SELECT a.id, b.id FROM a JOIN b ON b.y + 0 = a.x + a.x ORDER BY a.id",
            rows(&[&one, &two]),
        ),
        (
            "SELECT a.id, b.id FROM a LEFT JOIN b ON b.y = a.x * 2 ORDER BY a.id",
            rows(&[&one, &two, &[Some(3), None], &[Some(4), None]]),
        ),
        (
            "SELECT a.id, b.id FROM a RIGHT JOIN b ON b.y = a.x * 2 ORDER BY b.id",
            rows(&[&one, &two, &[None, Some(3)], &[None, Some(4)]]),
        ),
        (
            "SELECT a.id, b.id FROM a FULL JOIN b ON b.y = a.x * 2 ORDER BY a.id, b.id",
            rows(&[
                &one,
                &two,
                &[Some(3), None],
                &[Some(4), None],
                &[None, Some(3)],
                &[None, Some(4)],
            ]),
        ),
        (
            "SELECT a.id, b.id FROM a JOIN b ON b.y = a.x * 2 AND b.id <= a.id + 1 ORDER BY a.id",
            rows(&[&one, &two]),
        ),
    ];
    for (sql, want) in cases {
        assert_eq!(pairs(&db, sql), Ok(want), "{sql}");
    }
}

#[test]
fn a_computed_key_meets_other_types_as_the_comparison_reads_them() {
    let db = open("expression_key_kinds");
    let cases: [(&str, Vec<Vec<Option<i64>>>); 3] = [
        (
            "SELECT a.id, b.id FROM a JOIN b ON b.y = a.x * 2.0 ORDER BY a.id",
            rows(&[&[Some(1), Some(1)], &[Some(2), Some(2)]]),
        ),
        (
            "SELECT a.id, b.id FROM a JOIN b ON b.t = a.x * 2 ORDER BY a.id",
            rows(&[&[Some(1), Some(1)], &[Some(2), Some(4)]]),
        ),
        (
            "SELECT a.id, b.id FROM a JOIN b ON b.t = CAST(a.x * 2 AS TEXT) ORDER BY a.id",
            rows(&[&[Some(1), Some(1)], &[Some(2), Some(4)]]),
        ),
    ];
    for (sql, want) in cases {
        assert_eq!(pairs(&db, sql), Ok(want), "{sql}");
    }
}

#[test]
fn a_key_that_fails_on_a_row_answers_as_the_rest_of_the_condition_would() {
    let db = open("expression_key_fails");
    let failing = "type error: cannot cast TEXT 'x' to INTEGER";
    for sql in [
        "SELECT a.id, b.id FROM a JOIN b ON b.y = CAST(a.s AS INTEGER)",
        "SELECT a.id, b.id FROM a JOIN b ON b.y = CAST(a.s AS INTEGER) AND b.id = a.id",
    ] {
        assert_eq!(pairs(&db, sql), Err(failing.to_string()), "{sql}");
    }
    let sql =
        "SELECT a.id, b.id FROM a JOIN b ON b.y = CAST(a.s AS INTEGER) WHERE a.id <> 2 ORDER BY a.id";
    let want = rows(&[&[Some(1), Some(1)], &[Some(3), Some(2)]]);
    assert_eq!(pairs(&db, sql), Ok(want), "{sql}");
}

#[test]
fn a_key_drawn_per_row_stays_in_the_condition() {
    let db = open("expression_key_volatile");
    let sql = "SELECT a.id, b.id FROM a JOIN b ON b.y = a.x * 2 + RANDOM() * 0 ORDER BY a.id";
    let plan = analyzed(&db, sql);
    assert!(
        plan.iter()
            .any(|line| line.starts_with("Paths:") && line.contains("join.nested_loop")),
        "no key, so a nested loop: {plan:?}"
    );
    let want = rows(&[&[Some(1), Some(1)], &[Some(2), Some(2)]]);
    assert_eq!(pairs(&db, sql), Ok(want));
}

#[test]
fn a_prepared_key_reads_each_execution_s_parameter() {
    let db = open("expression_key_prepared");
    let stmt = db
        .prepare("SELECT a.id, b.id FROM a JOIN b ON b.y = a.x * $1 ORDER BY a.id")
        .unwrap();
    for (factor, want) in [
        (2, vec![(1, 1), (2, 2)]),
        (3, vec![(2, 3)]),
        (2, vec![(1, 1), (2, 2)]),
    ] {
        let got: Vec<(i64, i64)> = stmt
            .query((factor,))
            .unwrap()
            .map(|row| {
                let row = row.unwrap();
                (row.get(0).unwrap(), row.get(1).unwrap())
            })
            .collect();
        assert_eq!(got, want, "factor {factor}");
    }
}

#[test]
fn a_large_build_side_matches_by_a_computed_key_across_threads() {
    let db = Database::open("memory://expression_key_parallel").unwrap();
    for sql in [
        "CREATE TABLE c (id INTEGER PRIMARY KEY, u INTEGER)",
        "CREATE TABLE d (id INTEGER PRIMARY KEY, u INTEGER)",
        "INSERT INTO c SELECT value, value FROM generate_series(1, 12000)",
        "INSERT INTO d SELECT value, value FROM generate_series(1, 12000)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    for sql in [
        "SELECT COUNT(*), SUM(c.id), SUM(d.id) FROM c JOIN d ON d.u = c.u - 1",
        "SELECT COUNT(*), SUM(c.id), SUM(d.id) FROM c JOIN d ON d.u + 1 = c.u * 1",
    ] {
        // c.id 2..12000 meets d.id 1..11999
        let want = rows(&[&[Some(11_999), Some(72_005_999), Some(71_994_000)]]);
        assert_eq!(pairs(&db, sql), Ok(want), "{sql}");
    }
}

#[test]
fn a_sealed_side_matches_by_a_computed_key() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}/expression_key_sealed", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    for sql in [
        "CREATE TABLE a (id INTEGER PRIMARY KEY, x INTEGER, s TEXT)",
        "CREATE TABLE b (id INTEGER PRIMARY KEY, y INTEGER, t TEXT)",
        "INSERT INTO a VALUES (1, 1, '2'), (2, 2, 'x'), (3, NULL, '4'), (4, 0, '0')",
        "INSERT INTO b VALUES (1, 2, '2'), (2, 4, 'x'), (3, 6, NULL), (4, NULL, '4')",
        "PRAGMA CHECKPOINT",
    ] {
        db.execute(sql, ()).unwrap();
    }
    drop(db);
    let db = Database::open(&dsn).unwrap();
    let sql = "SELECT a.id, b.id FROM a LEFT JOIN b ON b.y = a.x * 2 ORDER BY a.id";
    let want = rows(&[
        &[Some(1), Some(1)],
        &[Some(2), Some(2)],
        &[Some(3), None],
        &[Some(4), None],
    ]);
    assert_eq!(pairs(&db, sql), Ok(want));
}

/// A statement's rows as their columns' integers
type Rows = Vec<Vec<Option<i64>>>;

/// `pairs`, in order
fn sorted(db: &Database, sql: &str) -> Result<Rows, String> {
    pairs(db, sql).map(|mut found| {
        found.sort();
        found
    })
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_key_computed_on_the_built_side_keys_a_limit_hash_join() {
    use stoolap::test_failpoints::{
        limit_hash_keys, limit_hash_left_builds, streaming_joins_streamed,
    };
    let db = open("expression_key_limit_keys");
    let (one, two) = ([Some(1), Some(1)], [Some(2), Some(2)]);
    let cases: [(&str, usize, Rows); 4] = [
        (
            "SELECT a.id, b.id FROM a JOIN b ON b.y = a.x * 2 WHERE a.id <= 2 LIMIT 10",
            1,
            rows(&[&one, &two]),
        ),
        (
            "SELECT a.id, b.id FROM a JOIN b ON b.y = a.x * 2 AND b.t = a.s \
             WHERE a.id <= 2 LIMIT 10",
            1,
            rows(&[&one, &two]),
        ),
        (
            "SELECT a.id, b.id FROM a JOIN b ON b.y * 1 = a.x * 2 WHERE a.id <= 2 LIMIT 10",
            0,
            rows(&[&one, &two]),
        ),
        (
            "SELECT a.id, b.id FROM a JOIN b ON b.t = a.x * 2 WHERE a.id <= 2 LIMIT 10",
            0,
            rows(&[&one, &[Some(2), Some(4)]]),
        ),
    ];
    for (sql, keys, want) in cases {
        let (streamed, left, keyed) = (
            streaming_joins_streamed(),
            limit_hash_left_builds(),
            limit_hash_keys(),
        );
        assert_eq!(sorted(&db, sql), Ok(want), "{sql}");
        assert_eq!(streaming_joins_streamed() - streamed, 1, "{sql} streams");
        assert_eq!(limit_hash_left_builds() - left, 1, "{sql} builds on a");
        assert_eq!(limit_hash_keys() - keyed, keys, "{sql} keys");
    }
}

#[test]
fn a_limit_join_on_a_computed_key_answers_as_its_condition() {
    let db = open("expression_key_limit_answers");
    let failing = "type error: cannot cast TEXT 'x' to INTEGER";
    let cases: [(&str, Result<Rows, String>); 3] = [
        (
            "SELECT a.id, v.id FROM a JOIN (SELECT id, y FROM b) v ON v.y = a.x * 2 \
             WHERE a.id <= 2 LIMIT 10",
            Ok(rows(&[&[Some(1), Some(1)], &[Some(2), Some(2)]])),
        ),
        (
            "SELECT a.id, b.id FROM a JOIN b ON b.y = CAST(a.s AS INTEGER) \
             WHERE a.id <= 2 LIMIT 10",
            Err(failing.to_string()),
        ),
        (
            "SELECT a.id, b.id FROM a JOIN b ON b.y = CAST(a.s AS INTEGER) \
             WHERE a.id IN (1, 3) LIMIT 10",
            Ok(rows(&[&[Some(1), Some(1)], &[Some(3), Some(2)]])),
        ),
    ];
    for (sql, want) in cases {
        assert_eq!(sorted(&db, sql), want, "{sql}");
    }
    let stmt = db
        .prepare("SELECT a.id, b.id FROM a JOIN b ON b.y = a.x * $1 WHERE a.id <= 2 LIMIT 10")
        .unwrap();
    for (factor, want) in [
        (2, vec![(1, 1), (2, 2)]),
        (3, vec![(2, 3)]),
        (2, vec![(1, 1), (2, 2)]),
    ] {
        let mut got: Vec<(i64, i64)> = stmt
            .query((factor,))
            .unwrap()
            .map(|row| {
                let row = row.unwrap();
                (row.get(0).unwrap(), row.get(1).unwrap())
            })
            .collect();
        got.sort();
        assert_eq!(got, want, "factor {factor}");
    }
}

mod limit_column_key {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use stoolap::core::{Result, Value};
    use stoolap::functions::registry::global_registry;
    use stoolap::functions::{
        FunctionDataType, FunctionInfo, FunctionSignature, FunctionType, ScalarFunction,
    };
    use stoolap::Database;

    static CALLS: AtomicUsize = AtomicUsize::new(0);

    /// Returns its argument and counts its calls
    #[derive(Default)]
    struct LimitKeyCalls;

    impl ScalarFunction for LimitKeyCalls {
        fn name(&self) -> &str {
            "LIMIT_KEY_CALLS"
        }
        fn info(&self) -> FunctionInfo {
            FunctionInfo::new(
                "LIMIT_KEY_CALLS",
                FunctionType::Scalar,
                "test counter",
                FunctionSignature::new(
                    FunctionDataType::Integer,
                    vec![FunctionDataType::Any],
                    1,
                    1,
                ),
            )
        }
        fn evaluate(&self, args: &[Value]) -> Result<Value> {
            CALLS.fetch_add(1, Ordering::Relaxed);
            Ok(args[0].clone())
        }
        fn clone_box(&self) -> Box<dyn ScalarFunction> {
            Box::new(LimitKeyCalls)
        }
    }

    #[test]
    fn a_limit_join_with_a_column_key_computes_its_expression_per_pair_it_reads() {
        global_registry()
            .register_scalar::<LimitKeyCalls>()
            .unwrap();
        let db = Database::open("memory://expression_key_limit_column_key").unwrap();
        for sql in [
            "CREATE TABLE l (id INTEGER PRIMARY KEY, k INTEGER, x INTEGER)",
            "INSERT INTO l SELECT g.value, g.value, g.value FROM generate_series(1, 300) g",
            "CREATE TABLE r (id INTEGER PRIMARY KEY, k INTEGER, y INTEGER)",
            "INSERT INTO r SELECT g.value, g.value, g.value FROM generate_series(1, 3000) g",
        ] {
            db.execute(sql, ()).unwrap();
        }
        let before = CALLS.load(Ordering::Relaxed);
        let rows = db
            .query(
                "SELECT l.id, r.id FROM l JOIN r ON l.k = r.k AND r.y = LIMIT_KEY_CALLS(l.x) \
                 LIMIT 1",
                (),
            )
            .unwrap()
            .count();
        let calls = CALLS.load(Ordering::Relaxed) - before;
        assert_eq!(rows, 1);
        assert!(calls <= 2, "{calls} calls for one row read under LIMIT 1");
    }
}
