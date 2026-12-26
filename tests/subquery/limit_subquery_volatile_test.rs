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

//! Evaluation order around LIMIT, OFFSET and subqueries.

use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Mutex, MutexGuard, Once};

use stoolap::core::{Result, Value};
use stoolap::functions::scalar::SleepFunction;
use stoolap::functions::{global_registry, FunctionInfo, ScalarFunction};
use stoolap::Database;

pub(crate) static CALLS: AtomicI64 = AtomicI64::new(0);
static SERIAL: Mutex<()> = Mutex::new(());
static REGISTER: Once = Once::new();

pub(crate) fn counter() -> MutexGuard<'static, ()> {
    let guard = SERIAL.lock().unwrap_or_else(|error| error.into_inner());
    REGISTER.call_once(|| global_registry().register_scalar::<NextCount>().unwrap());
    CALLS.store(0, Ordering::Relaxed);
    guard
}

#[derive(Default)]
struct NextCount;

impl ScalarFunction for NextCount {
    fn name(&self) -> &str {
        "NEXT_COUNT"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo {
            name: "NEXT_COUNT".into(),
            ..SleepFunction.info()
        }
    }

    fn evaluate(&self, _args: &[Value]) -> Result<Value> {
        Ok(Value::Integer(CALLS.fetch_add(1, Ordering::Relaxed) + 1))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(Self)
    }
}

#[test]
fn a_limit_and_an_offset_spelled_alike_keep_their_own_counts() {
    let _guard = counter();
    let db = Database::open("memory://limit_subquery_volatile").unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1), (2), (3), (4)", ())
        .unwrap();
    let ids: Vec<i64> = db
        .query(
            "SELECT id, COUNT(*) + (SELECT 0) FROM t GROUP BY id ORDER BY id \
             LIMIT (SELECT NEXT_COUNT()) OFFSET (SELECT NEXT_COUNT())",
            (),
        )
        .unwrap()
        .map(|row| row.unwrap().get(0).unwrap())
        .collect();
    assert_eq!(CALLS.load(Ordering::Relaxed), 2, "each count read once");
    assert_eq!(ids, [3], "LIMIT 1 OFFSET 2");
}

fn short_circuit(dsn: &str, sealed: bool, offset: &str, want: &[i64]) {
    let _guard = counter();
    let db = Database::open(dsn).unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1), (2)",
        "INSERT INTO u VALUES (1)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    if sealed {
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    let member = "id IN (SELECT NEXT_COUNT() + 1000 FROM u)";
    for predicate in [
        format!("NEXT_COUNT() <= 2 OR {member}"),
        format!("NOT (NEXT_COUNT() > 2 AND {member})"),
        format!("CASE WHEN NEXT_COUNT() <= 2 THEN TRUE ELSE {member} END"),
        format!("COALESCE(NEXT_COUNT() <= 2, {member})"),
    ] {
        CALLS.store(0, Ordering::Relaxed);
        let sql = format!("SELECT id FROM t WHERE {predicate}{offset}");
        let ids: Vec<i64> = db
            .query(&sql, ())
            .unwrap()
            .map(|row| row.unwrap().get(0).unwrap())
            .collect();
        assert_eq!(ids, want, "{sql}");
        assert_eq!(CALLS.load(Ordering::Relaxed), 2, "{sql}");
    }
}

#[test]
fn a_short_circuited_member_subquery_does_not_run_with_offset() {
    let dir = tempfile::tempdir().unwrap();
    let sealed = format!(
        "file://{}?sync_mode=none&checkpoint_on_close=off&checkpoint_interval=0",
        dir.path().display()
    );
    short_circuit(
        "memory://member_short_circuit_offset",
        false,
        " OFFSET 1",
        &[2],
    );
    short_circuit(&sealed, true, " OFFSET 1", &[2]);
}

#[test]
fn distinct_limit_stops_before_an_unused_where_error() {
    let dir = tempfile::tempdir().unwrap();
    let sealed = format!("file://{}?sync_mode=none", dir.path().display());
    for (dsn, checkpoint) in [
        ("memory://distinct_limit_unused_error", false),
        (&sealed, true),
    ] {
        let db = Database::open(dsn).unwrap();
        for sql in [
            "CREATE TABLE t (id INTEGER PRIMARY KEY, note TEXT)",
            "CREATE TABLE u (id INTEGER PRIMARY KEY)",
            "INSERT INTO t VALUES (1, '1'), (2, '1'), (3, 'bad')",
            "INSERT INTO u VALUES (1)",
        ] {
            db.execute(sql, ()).unwrap();
        }
        if checkpoint {
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        }
        let ids: Vec<i64> = db
            .query(
                "SELECT DISTINCT id FROM t WHERE CAST(note AS INTEGER) = 1 \
                 OR id IN (SELECT id FROM u) LIMIT 1 OFFSET 1",
                (),
            )
            .unwrap()
            .map(|row| row.unwrap().get(0).unwrap())
            .collect();
        assert_eq!(ids, [2], "{dsn}");
    }
}

#[test]
fn offset_preserves_the_first_operand_before_the_quantified_set() {
    let _guard = counter();
    let dir = tempfile::tempdir().unwrap();
    let sealed = format!("file://{}?sync_mode=none", dir.path().display());
    for (dsn, checkpoint) in [
        ("memory://offset_members_operand_first", false),
        (&sealed, true),
    ] {
        let db = Database::open(dsn).unwrap();
        for sql in [
            "CREATE TABLE t (id INTEGER PRIMARY KEY)",
            "CREATE TABLE u (id INTEGER PRIMARY KEY)",
            "INSERT INTO t VALUES (1), (2)",
            "INSERT INTO u VALUES (1)",
        ] {
            db.execute(sql, ()).unwrap();
        }
        if checkpoint {
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        }
        CALLS.store(0, Ordering::Relaxed);
        let ids: Vec<i64> = db
            .query(
                "SELECT id FROM t WHERE NEXT_COUNT() > ALL (SELECT NEXT_COUNT() FROM u) OFFSET 1",
                (),
            )
            .unwrap()
            .map(|row| row.unwrap().get(0).unwrap())
            .collect();
        assert!(ids.is_empty(), "{dsn}: {ids:?}");
        assert_eq!(CALLS.load(Ordering::Relaxed), 3, "{dsn}");
    }
}

/// A memory database and one in a sealed file, each opened over `setup`
pub(crate) fn both(name: &str, setup: &[&str], dir: &tempfile::TempDir) -> [Database; 2] {
    let file = format!(
        "file://{}/{name}?sync_mode=none&checkpoint_on_close=off&checkpoint_interval=0",
        dir.path().display()
    );
    [format!("memory://{name}"), file].map(|dsn| {
        let db = Database::open(&dsn).unwrap();
        for sql in setup {
            db.execute(sql, ()).unwrap();
        }
        if dsn.starts_with("file") {
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        }
        db
    })
}

/// The first column of each row `sql` gives, or its error, with the calls
/// of the counter it made from zero
pub(crate) fn counted(
    db: &Database,
    sql: &str,
    params: Vec<Value>,
) -> (Result<Vec<Option<i64>>>, i64) {
    CALLS.store(0, Ordering::Relaxed);
    let rows = db
        .query(sql, params)
        .and_then(|rows| rows.map(|row| row?.get::<Option<i64>>(0)).collect());
    (rows, CALLS.load(Ordering::Relaxed))
}

#[test]
fn a_scalar_block_raises_its_row_error_for_every_offset_spelling() {
    let _guard = counter();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1), (2), (3)",
    ];
    for db in both("scalar_offset_spellings", &setup, &dir) {
        // The cut reads three candidates' WHERE, then the first kept row's projection.
        for (count, params) in [
            ("1", vec![]),
            ("$1", vec![Value::Integer(1)]),
            ("$1 + 0", vec![Value::Integer(1)]),
            ("0 + 1", vec![]),
        ] {
            let sql = format!(
                "SELECT (SELECT NEXT_COUNT() FROM t WHERE NEXT_COUNT() + id <= 6 OFFSET {count})"
            );
            let (rows, calls) = counted(&db, &sql, params);
            let error = rows.expect_err(&sql).to_string();
            assert!(error.contains("more than one row"), "{sql}: {error}");
            assert_eq!(calls, 4, "{sql}");
        }
    }
}

#[test]
fn a_volatile_count_is_read_once_before_any_where() {
    let _guard = counter();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE o (id INTEGER PRIMARY KEY)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY)",
        "INSERT INTO o VALUES (1)",
        "INSERT INTO u VALUES (1), (2), (3)",
    ];
    for db in both("volatile_count", &setup, &dir) {
        // The count takes the first call, so the first row's WHERE sees 2
        for sql in [
            "SELECT (SELECT u.id FROM u WHERE NEXT_COUNT() >= 2 LIMIT 1 OFFSET NEXT_COUNT() - 1)",
            "SELECT (SELECT u.id FROM u WHERE u.id >= o.id AND NEXT_COUNT() >= 2 \
             LIMIT 1 OFFSET NEXT_COUNT() - 1) FROM o",
        ] {
            let (rows, calls) = counted(&db, sql, vec![]);
            assert_eq!((rows.unwrap(), calls), (vec![Some(1)], 2), "{sql}");
        }
    }
}

#[test]
fn a_member_block_computes_volatile_members_as_the_test_takes_them() {
    let _guard = counter();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1), (2), (3)",
        "INSERT INTO u VALUES (1), (2), (3)",
    ];
    for db in both("volatile_members", &setup, &dir) {
        let sql = "SELECT id FROM t WHERE id IN \
                   (SELECT NEXT_COUNT() FROM u WHERE u.id >= t.id OFFSET $1)";
        let (rows, calls) = counted(&db, sql, vec![Value::Integer(1)]);
        // Each member is computed as the test takes it: 1 for t = 1, 2 for t = 2
        assert_eq!((rows.unwrap(), calls), (vec![Some(1), Some(2)], 2));
    }
}

#[test]
fn member_blocks_two_levels_out_compute_only_the_deciding_members() {
    let _guard = counter();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE o (id INTEGER PRIMARY KEY)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY)",
        "CREATE TABLE v (id INTEGER PRIMARY KEY)",
        "INSERT INTO o VALUES (1), (2)",
        "INSERT INTO u VALUES (1), (2), (3)",
        "INSERT INTO v VALUES (1)",
    ];
    for db in both("two_levels_volatile_members", &setup, &dir) {
        for (item, count, params) in [
            ("NEXT_COUNT()", "OFFSET 0", vec![]),
            ("NEXT_COUNT()", "OFFSET $1", vec![Value::Integer(0)]),
            ("NEXT_COUNT()", "OFFSET $1 + 0", vec![Value::Integer(0)]),
            ("NEXT_COUNT()", "", vec![]),
            (
                "(SELECT NEXT_COUNT() WHERE u.id + 0 > 0)",
                "OFFSET 0",
                vec![],
            ),
            (
                "(SELECT NEXT_COUNT() WHERE u.id + 0 > 0)",
                "OFFSET $1",
                vec![Value::Integer(0)],
            ),
            (
                "(SELECT NEXT_COUNT() WHERE u.id + 0 > 0)",
                "OFFSET $1 + 0",
                vec![Value::Integer(0)],
            ),
        ] {
            for (op, want) in [("IN", true), ("= ANY", true), ("<> ALL", false)] {
                let sql = format!(
                    "SELECT (SELECT o.id {op} (SELECT {item} FROM u \
                     WHERE u.id + 0 >= o.id {count}) FROM v) FROM o ORDER BY o.id"
                );
                CALLS.store(0, Ordering::Relaxed);
                let answers: Vec<Option<bool>> = db
                    .query(&sql, params.clone())
                    .unwrap_or_else(|e| panic!("{sql}: {e}"))
                    .map(|row| row.unwrap().get(0).unwrap())
                    .collect();
                assert_eq!(answers, [Some(want); 2], "{sql}");
                assert_eq!(CALLS.load(Ordering::Relaxed), 2, "{sql}");
            }
        }
    }
}

#[test]
fn volatile_members_two_levels_out_are_read_again_for_each_test() {
    let _guard = counter();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE o (id INTEGER PRIMARY KEY)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY)",
        "CREATE TABLE v (id INTEGER PRIMARY KEY)",
        "INSERT INTO o VALUES (1)",
        "INSERT INTO u VALUES (1), (2), (3)",
        "INSERT INTO v VALUES (1), (2)",
    ];
    for db in both("two_levels_repeated_member_tests", &setup, &dir) {
        for (tested, found, draws) in [("o.id", None, 4), ("o.id + 2 * (v.id - 1)", Some(2), 3)] {
            for (count, params) in [
                ("OFFSET 0", vec![]),
                ("OFFSET $1", vec![Value::Integer(0)]),
                ("OFFSET $1 + 0", vec![Value::Integer(0)]),
                ("", vec![]),
            ] {
                let sql = format!(
                    "SELECT (SELECT v.id FROM v WHERE CASE WHEN {tested} IN \
                     (SELECT NEXT_COUNT() FROM u WHERE u.id + 0 >= o.id {count}) \
                     THEN v.id = 2 ELSE FALSE END) FROM o"
                );
                let (rows, calls) = counted(&db, &sql, params);
                assert_eq!((rows.unwrap(), calls), (vec![found], draws), "{sql}");
            }
        }
    }
}

#[test]
fn volatile_scalar_and_exists_blocks_two_levels_out_are_read_for_each_row() {
    let _guard = counter();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE o (id INTEGER PRIMARY KEY)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY)",
        "CREATE TABLE v (id INTEGER PRIMARY KEY)",
        "INSERT INTO o VALUES (1)",
        "INSERT INTO u VALUES (1)",
        "INSERT INTO v VALUES (1), (2)",
    ];
    for db in both("two_levels_volatile_scalar_exists", &setup, &dir) {
        for (count, params) in [
            ("LIMIT 1", vec![]),
            ("LIMIT $1", vec![Value::Integer(1)]),
            ("LIMIT 1 + 0", vec![]),
            ("", vec![]),
        ] {
            let scalar = format!(
                "SELECT (SELECT v.id FROM v WHERE CASE WHEN (SELECT NEXT_COUNT() FROM u \
                 WHERE u.id + 0 = o.id {count}) = v.id THEN v.id = 2 ELSE FALSE END) FROM o"
            );
            let exists = format!(
                "SELECT (SELECT v.id FROM v WHERE CASE WHEN EXISTS (SELECT 1 FROM u \
                 WHERE u.id + 0 = o.id AND NEXT_COUNT() = 1 {count}) THEN FALSE \
                 ELSE v.id = 2 END) FROM o"
            );
            for sql in [scalar, exists] {
                let (rows, calls) = counted(&db, &sql, params.clone());
                assert_eq!((rows.unwrap(), calls), (vec![Some(2)], 2), "{sql}");
            }
        }
    }
}

#[test]
fn a_grouped_exists_draws_an_item_once_for_all_its_distinct_on_keys() {
    let _guard = counter();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE o (id INTEGER PRIMARY KEY)",
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "INSERT INTO o SELECT value FROM generate_series(1, 20)",
        "INSERT INTO t SELECT value FROM generate_series(1, 20)",
    ];
    for db in both("grouped_exists_drawn_keys", &setup, &dir) {
        for from in ["t", "generate_series(1, 20) AS t(id)"] {
            for (item, keys) in [
                ("RANDOM() < 0.5 AS r", "r"),
                ("RANDOM() < 0.5 AS r", "r, r IS TRUE"),
                ("RANDOM() < 0.5 AS r", "1, r IS TRUE"),
                ("RANDOM() < 0.5 AS r, COUNT(*)", "r IS TRUE, NOT r"),
                ("(SELECT RANDOM() < 0.5) AS r", "r, r IS TRUE"),
                ("RANDOM() < 0.5 AS r", "r IN (TRUE), r IN (FALSE)"),
                ("RANDOM() < 0.5 AS r", "t.id > 0 AND r, t.id > 0 AND NOT r"),
                (
                    "RANDOM() < 0.5 AS r",
                    "CASE WHEN t.id > 0 THEN r END, CASE WHEN t.id > 0 THEN r IS TRUE END",
                ),
                (
                    "RANDOM() + COUNT(*) * 0 < 0.5 AS r",
                    "COALESCE(NULL, r), COALESCE(NULL, NOT r)",
                ),
            ] {
                for (count, params, want) in [
                    ("OFFSET 2", vec![], 0),
                    ("OFFSET 2 + 0", vec![], 0),
                    ("OFFSET $1", vec![Value::Integer(2)], 0),
                    ("LIMIT 1 OFFSET 2", vec![], 0),
                    ("", vec![], 20),
                ] {
                    for filter in ["", "WHERE o.id > 0"] {
                        let sql = format!(
                            "SELECT COUNT(*) FROM o WHERE EXISTS (SELECT DISTINCT ON ({keys}) \
                             {item} FROM {from} {filter} GROUP BY t.id {count})"
                        );
                        let (rows, _) = counted(&db, &sql, params.clone());
                        assert_eq!(rows.unwrap(), [Some(want)], "{sql}");
                    }
                }
            }
        }
        // One draw for each of the 20 rows or groups
        for (item, keys, skipped) in [
            ("NEXT_COUNT()", "r, r + 0", 19),
            ("NEXT_COUNT() % 2 = 0", "r IN (TRUE), r IN (FALSE)", 1),
            (
                "NEXT_COUNT() % 2 = 0",
                "r NOT IN (TRUE, NULL), TRUE IN (r)",
                1,
            ),
            (
                "NEXT_COUNT() % 2",
                "r BETWEEN 0 AND 0, 1 BETWEEN r AND r",
                1,
            ),
            (
                "CAST(NEXT_COUNT() % 2 AS TEXT)",
                "r LIKE '0', '1' LIKE r, r GLOB '0'",
                1,
            ),
            // The program runs every operand of these on each row
            (
                "CAST(NEXT_COUNT() % 2 AS TEXT)",
                "'%a' LIKE '1%a' ESCAPE r, '%b' LIKE '1%b' ESCAPE r",
                1,
            ),
            (
                "CAST(NEXT_COUNT() % 2 AS TEXT)",
                "'%a' ILIKE '1%A' ESCAPE r, '%b' NOT ILIKE '1%B' ESCAPE r",
                1,
            ),
            (
                "CAST(NEXT_COUNT() % 2 AS TEXT)",
                "'0' GLOB r, r REGEXP '0', r RLIKE '1'",
                1,
            ),
            (
                "CAST(NEXT_COUNT() % 2 AS TEXT)",
                "'{\"0\": 3, \"1\": 4}' -> r, '{\"0\": 5, \"1\": 6}' ->> r",
                1,
            ),
            (
                "'{\"a\": ' || CAST(NEXT_COUNT() % 2 AS TEXT) || '}'",
                "r -> 'a', r ->> 'a'",
                1,
            ),
            (
                "'[' || CAST(NEXT_COUNT() % 2 AS TEXT) || ']'",
                "r <=> '[0]', '[1]' <=> r",
                1,
            ),
            (
                "NEXT_COUNT() % 2",
                "r IN (SELECT 1), r NOT IN (SELECT 0 UNION ALL SELECT 2)",
                1,
            ),
            (
                "NEXT_COUNT() % 2",
                "r = ANY (SELECT 1), r > ALL (SELECT 0)",
                1,
            ),
            (
                "NEXT_COUNT() % 2",
                "(r, 1) IN (SELECT 1, 1), (r, 1) = (SELECT 0, 1)",
                1,
            ),
        ] {
            for group in ["", "GROUP BY id"] {
                for (offset, want) in [(skipped, 1), (skipped + 1, 0)] {
                    let sql = format!(
                        "SELECT COUNT(*) WHERE EXISTS (SELECT DISTINCT ON ({keys}) {item} AS r \
                         FROM t {group} OFFSET {offset})"
                    );
                    let (rows, calls) = counted(&db, &sql, vec![]);
                    assert_eq!(rows.unwrap(), [Some(want)], "{sql}");
                    // A row past the OFFSET ends the read
                    match (want, group) {
                        (1, "") => assert!(calls <= 20, "{sql}: {calls} calls"),
                        _ => assert_eq!(calls, 20, "{sql}"),
                    }
                }
            }
        }
        // A member block without a FROM computes its item on every row too
        for (offset, want) in [(1, 1), (2, 0)] {
            let sql = format!(
                "SELECT COUNT(*) WHERE EXISTS (SELECT DISTINCT ON (1 IN (SELECT r), \
                 0 = ANY (SELECT r)) NEXT_COUNT() % 2 AS r FROM t OFFSET {offset})"
            );
            assert_eq!(counted(&db, &sql, vec![]).0.unwrap(), [Some(want)], "{sql}");
        }
    }
}

#[test]
fn a_key_that_may_skip_an_item_reads_what_its_group_drew() {
    let _guard = counter();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "INSERT INTO t SELECT value FROM generate_series(1, 20)",
    ];
    let reads = "CASE WHEN COUNT(*) > 0 THEN r END, CASE WHEN COUNT(*) > 0 THEN r + 0 END";
    for db in both("exists_grouped_draw", &setup, &dir) {
        // Each group drew its value once: 20 groups, or the 2 that RANDOM() < id % 2 makes
        for (item, group, groups) in [
            ("id * 10 + RANDOM()", "r", 20),
            ("id * 10 + RANDOM()", "1", 20),
            ("id * 10 + RANDOM()", "id * 10 + RANDOM()", 20),
            ("(id * 10 + RANDOM()) * 2", "id * 10 + RANDOM()", 20),
            ("id * 10 + RANDOM()", "ROLLUP(r)", 21),
            ("CAST(RANDOM() < id % 2 AS INTEGER)", "r", 2),
            ("CAST(RANDOM() < id % 2 AS INTEGER)", "RANDOM() < id % 2", 2),
        ] {
            for (offset, want) in [(groups - 1, true), (groups, false)] {
                let sql = format!(
                    "SELECT EXISTS (SELECT DISTINCT ON ({reads}) {item} AS r FROM t \
                     GROUP BY {group} OFFSET {offset})"
                );
                assert_eq!(db.query_one::<bool, _>(&sql, ()).unwrap(), want, "{sql}");
            }
        }
        // The groups' own calls, none for a key
        let sql = format!(
            "SELECT COUNT(*) WHERE EXISTS (SELECT DISTINCT ON ({reads}) id * 100 + NEXT_COUNT() \
             AS r FROM t GROUP BY r OFFSET 19)"
        );
        let (rows, calls) = counted(&db, &sql, vec![]);
        assert_eq!((rows.unwrap(), calls), (vec![Some(1)], 20), "{sql}");
        // A column no group holds stays an error
        let sql = format!(
            "SELECT EXISTS (SELECT DISTINCT ON ({reads}) id * 10 + RANDOM() AS r FROM t \
             GROUP BY id % 2)"
        );
        let error = db.query_one::<bool, _>(&sql, ()).unwrap_err().to_string();
        assert!(error.contains("Column 'id' not found"), "{sql}: {error}");
    }
}

#[test]
fn an_exists_groups_by_what_its_group_by_named_whatever_items_it_keeps() {
    let db = Database::open("memory://exists_group_names").unwrap();
    db.execute("CREATE TABLE t (k INTEGER)", ()).unwrap();
    db.execute("INSERT INTO t VALUES (1), (2), (2)", ())
        .unwrap();
    // Every value of an item is the same, so the counts 1 and 2 tell the rows apart
    let mut wrong = Vec::new();
    let mut check = |block: &str, rows: i64| {
        for (offset, want) in [(rows - 1, true), (rows, false)] {
            let written = format!("SELECT EXISTS ({block} OFFSET {offset})");
            let bound = format!("SELECT EXISTS ({block} OFFSET $1)");
            let prepared = db
                .prepare(&bound)
                .and_then(|statement| statement.query_one::<bool, _>((offset,)));
            for (sql, got) in [
                (written.clone(), db.query_one::<bool, _>(&written, ())),
                (bound, prepared),
            ] {
                if !matches!(got, Ok(got) if got == want) {
                    wrong.push(format!("{sql}\n  got {got:?}, want {want}"));
                }
            }
        }
    };
    for item in ["RANDOM() < 2.0", "TRUE"] {
        for (group, having, rows) in [
            ("g", "", 2),
            ("3", "", 2),
            ("t.k", "", 2),
            ("g", "HAVING g > 1", 1),
            ("3", "HAVING t.k > 1", 1),
        ] {
            for keys in ["1, 2", "k, n", "n, CASE WHEN n > 0 THEN g END, 1"] {
                check(
                    &format!(
                        "SELECT DISTINCT ON ({keys}) {item} AS k, COUNT(*) AS n, k AS g \
                         FROM t GROUP BY {group} {having}"
                    ),
                    rows,
                );
            }
        }
        // An item that is an integer groups every row together, by no position
        for (group, constant) in [("x", 5), ("x", 1), ("x", 2), ("1", 5), ("1", 2)] {
            check(
                &format!(
                    "SELECT DISTINCT ON (r) {constant} AS x, {item} AS r, COUNT(*) AS n \
                     FROM t GROUP BY {group}"
                ),
                1,
            );
            check(
                &format!("SELECT {constant} AS x, COUNT(*) AS n FROM t GROUP BY {group}"),
                1,
            );
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

#[test]
fn a_grouped_exists_answers_as_its_block_where_a_key_reads_an_alias_in_a_subquery() {
    let db = Database::open("memory://exists_nested_alias").unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1), (2)", ()).unwrap();
    let mut wrong = Vec::new();
    // Each key has one value over all the groups, whatever the item draws
    for item in ["RANDOM() < 0.5", "id < 5", "RANDOM() < 2"] {
        for key in [
            "r = (SELECT r)",
            "(SELECT r) IS NOT NULL",
            "r IS NOT NULL, (SELECT r) IS NOT NULL",
            "CASE WHEN COUNT(*) > 0 THEN r = (SELECT r) END",
            "r = (SELECT x.b FROM (SELECT r AS b) AS x)",
            "EXISTS (SELECT r)",
            "r, (SELECT r) IS NOT NULL",
            "r = r, EXISTS (SELECT 1 FROM t AS u WHERE u.id = 1 AND r = (SELECT r))",
        ] {
            for (list, group) in [
                ("", "GROUP BY id"),
                ("", "GROUP BY id HAVING COUNT(*) > 0"),
                (", id AS g", "GROUP BY g HAVING g > 0"),
                (", id AS g", "GROUP BY 2"),
                (", COUNT(*) AS n", "GROUP BY id ORDER BY n"),
                (", COUNT(*) AS n", ""),
                ("", "HAVING COUNT(*) > 0"),
            ] {
                // The one group of every row holds no id
                if item == "id < 5" && !group.contains("GROUP BY") {
                    continue;
                }
                // A bare `r` is one key for each value drawn
                if item == "RANDOM() < 0.5" && key.starts_with("r,") {
                    continue;
                }
                let block = format!("SELECT DISTINCT ON ({key}) {item} AS r{list} FROM t {group}");
                for (offset, want) in [(0, true), (1, false)] {
                    let plain = db
                        .query(&format!("{block} OFFSET {offset}"), ())
                        .and_then(|rows| rows.collect::<stoolap::Result<Vec<_>>>())
                        .map(|rows| !rows.is_empty());
                    let written = format!("SELECT EXISTS ({block} OFFSET {offset})");
                    let bound = format!("SELECT EXISTS ({block} OFFSET $1)");
                    let prepared = db
                        .prepare(&bound)
                        .and_then(|statement| statement.query_one::<bool, _>((offset,)));
                    for (sql, got) in [
                        (block.clone(), plain),
                        (written.clone(), db.query_one::<bool, _>(&written, ())),
                        (bound.clone(), db.query_one::<bool, _>(&bound, (offset,))),
                        (format!("prepared {bound}"), prepared),
                    ] {
                        if !matches!(got, Ok(got) if got == want) {
                            wrong.push(format!("{sql}, {offset}\n  got {got:?}, want {want}"));
                        }
                    }
                }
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

#[test]
fn a_grouped_exists_computes_an_unread_item_only_where_a_keys_subquery_reads_an_alias() {
    let db = Database::open("memory://exists_unread_item").unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1), (2)",
        "CREATE TABLE c (id INTEGER PRIMARY KEY, r INTEGER)",
        "INSERT INTO c VALUES (1, 7), (2, 7)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    for (item, error) in [
        (
            "CAST('x' || id AS INTEGER)",
            "cannot cast TEXT 'x1' to INTEGER",
        ),
        ("9223372036854775807 + id", "Integer overflow"),
    ] {
        for (key, read, from, computed) in [
            ("r = (SELECT r)", "id AS r", "t GROUP BY id", true),
            ("r, (SELECT r)", "id AS r", "t GROUP BY id", true),
            ("r", "id AS r", "t GROUP BY id", false),
            ("r = r", "id AS r", "t GROUP BY id", false),
            // The key reads the FROM's column, not the alias
            ("r + (SELECT r)", "id AS r", "c GROUP BY id, c.r", false),
            ("id = (SELECT id)", "-id AS id", "t GROUP BY t.id", false),
        ] {
            let block = format!("SELECT DISTINCT ON ({key}) {read}, {item} AS unread FROM {from}");
            let plain = db
                .query(&block, ())
                .and_then(|rows| rows.collect::<stoolap::Result<Vec<_>>>())
                .map(|rows| rows.len())
                .unwrap_err()
                .to_string();
            assert!(plain.contains(error), "{block}: {plain}");
            let sql = format!("SELECT EXISTS ({block})");
            match db.query_one::<bool, _>(&sql, ()) {
                Err(got) if computed => assert_eq!(got.to_string(), plain, "{sql}"),
                got => assert!(
                    !computed && got.as_ref().is_ok_and(|b| *b),
                    "{sql}: {got:?}"
                ),
            }
        }
    }
    // Both groups hold 7 in the column, and the alias has a value for each
    for (offset, want) in [(0, true), (1, false)] {
        let sql = format!(
            "SELECT EXISTS (SELECT DISTINCT ON (r + (SELECT r)) id AS r FROM c \
             GROUP BY id, c.r OFFSET {offset})"
        );
        assert_eq!(db.query_one::<bool, _>(&sql, ()).unwrap(), want, "{sql}");
    }
}

/// A known limit, stated in distinct-operations.md: keys that may skip an
/// item share its RANDOM(), not its subquery or an application's function
#[test]
fn a_function_in_an_item_runs_again_for_each_exists_key_that_may_skip_it() {
    let _guard = counter();
    let db = Database::open("memory://exists_skipped_function").unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)", ())
        .unwrap();
    db.execute("INSERT INTO t SELECT value FROM generate_series(1, 20)", ())
        .unwrap();
    // Two keys over 20 groups; a subquery that reads no column runs once for each key
    for (item, want) in [
        ("NEXT_COUNT()", 40),
        ("(SELECT NEXT_COUNT() + id * 0)", 40),
        ("(SELECT NEXT_COUNT())", 2),
    ] {
        let sql = format!(
            "SELECT COUNT(*) WHERE EXISTS (SELECT DISTINCT ON (CASE WHEN COUNT(*) > 0 THEN r END, \
             CASE WHEN COUNT(*) > 0 THEN r + 0 END) {item} AS r FROM t GROUP BY id OFFSET 20)"
        );
        let (rows, calls) = counted(&db, &sql, vec![]);
        assert_eq!((rows.unwrap(), calls), (vec![Some(0)], want), "{sql}");
    }
}

#[test]
fn a_draw_shared_by_keys_that_may_skip_its_item_keeps_the_items_error_there() {
    let db = Database::open("memory://exists_draw_shared_skipped").unwrap();
    for sql in [
        "CREATE TABLE u (id INTEGER PRIMARY KEY, s TEXT)",
        "INSERT INTO u SELECT value, CASE WHEN value % 2 = 0 THEN '1' ELSE 'bad' END \
         FROM generate_series(1, 40)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    // An odd row reads no CAST, which fails on it; an even one draws TRUE or FALSE for both keys
    for group in ["", "GROUP BY id, s"] {
        for (offset, want) in [(1, true), (3, false)] {
            let sql = format!(
                "SELECT EXISTS (SELECT DISTINCT ON (id % 2 = 1 OR r = 1, id % 2 = 1 OR r = 2) \
                 CAST(s AS INTEGER) + CAST(RANDOM() < 0.5 AS INTEGER) AS r \
                 FROM u {group} OFFSET {offset})"
            );
            let got: bool = db.query_one(&sql, ()).unwrap();
            assert_eq!(got, want, "{sql}");
        }
        // The program runs no ESCAPE but LIKE's
        for operator in ["GLOB", "NOT GLOB", "REGEXP", "NOT REGEXP", "RLIKE"] {
            let sql = format!(
                "SELECT EXISTS (SELECT DISTINCT ON ('a' {operator} 'a' ESCAPE r) \
                 CAST(s AS INTEGER) + RANDOM() AS r FROM u {group})"
            );
            assert!(db.query_one::<bool, _>(&sql, ()).unwrap(), "{sql}");
        }
        // A RANDOM call with an argument fails only on a row whose key reads it
        for (argument, error) in [
            ("1", "RANDOM requires no arguments, got 1"),
            ("CAST('bad' AS INTEGER)", "bad"),
        ] {
            let sql = |skipped: &str| {
                format!(
                    "SELECT EXISTS (SELECT DISTINCT ON ({skipped} OR r) \
                     RANDOM({argument}) < 0.5 AS r FROM u {group} OFFSET 1)"
                )
            };
            // Every row's key is TRUE: one row, which the OFFSET skips
            let skips = sql("id > 0");
            assert!(!db.query_one::<bool, _>(&skips, ()).unwrap(), "{skips}");
            let reads = sql("id < 0");
            let got = db.query_one::<bool, _>(&reads, ()).unwrap_err().to_string();
            assert!(got.contains(error), "{reads}: {got}");
        }
    }
}

#[test]
#[cfg(feature = "test-failpoints")]
fn a_deterministic_member_set_is_still_shared_by_the_parents_rows() {
    use stoolap::test_failpoints::in_subquery_runs;

    let _guard = counter();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE o (id INTEGER PRIMARY KEY)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY)",
        "CREATE TABLE v (id INTEGER PRIMARY KEY)",
        "INSERT INTO o VALUES (1), (2)",
        "INSERT INTO u VALUES (1), (2), (3)",
        "INSERT INTO v VALUES (1), (2)",
    ];
    for db in both("two_levels_shared_members", &setup, &dir) {
        for (item, runs, count) in [
            ("u.id", "once per row of", 2),
            ("NEXT_COUNT()", "per call", 4),
        ] {
            CALLS.store(0, Ordering::Relaxed);
            let before = in_subquery_runs();
            let lines: Vec<String> = db
                .query(
                    &format!(
                        "EXPLAIN ANALYZE SELECT (SELECT v.id FROM v WHERE CASE WHEN v.id IN \
                         (SELECT {item} FROM u WHERE u.id + 0 >= o.id OFFSET 0) \
                         THEN v.id = 2 ELSE FALSE END) FROM o"
                    ),
                    (),
                )
                .unwrap()
                .map(|row| row.unwrap().get(0).unwrap())
                .collect();
            assert!(
                lines
                    .iter()
                    .any(|line| line.contains(&format!("IN over u, {runs}"))),
                "{lines:?}"
            );
            assert_eq!(in_subquery_runs() - before, count, "{lines:?}");
        }
    }
}

#[test]
fn an_offset_read_drawing_per_call_reads_every_where_before_its_items() {
    let _guard = counter();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1), (2), (3)",
    ];
    for db in both("offset_draws_per_call", &setup, &dir) {
        // The WHERE draws 1, 2, 3 and passes every row; the two kept rows'
        // items draw 4 and 5
        let sql = "SELECT NEXT_COUNT() FROM t WHERE NEXT_COUNT() + id <= 6 OFFSET 1";
        let (rows, calls) = counted(&db, sql, vec![]);
        assert_eq!((rows.unwrap(), calls), (vec![Some(4), Some(5)], 5), "{sql}");
        let sql = "SELECT NEXT_COUNT() FROM \
                   (SELECT id FROM t WHERE NEXT_COUNT() + id <= 6) d OFFSET 1";
        let (rows, calls) = counted(&db, sql, vec![]);
        assert_eq!((rows.unwrap(), calls), (vec![Some(4), Some(5)], 5), "{sql}");
    }
}
