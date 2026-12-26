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

//! A block that reads a SELECT alias in several places prepares the
//! subqueries of the alias's item once, so nested blocks take a number of
//! blocks that grows with the levels, not with a power of them. An item that
//! draws a value still draws one for each read.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use stoolap::core::Row;
use stoolap::functions::global_registry;
use stoolap::functions::tvf::{HeldRows, TableValuedFunction, TvfRows};
use stoolap::{Database, Value};

use crate::limit_subquery_volatile_test::{counter, CALLS};

fn setup(name: &str) -> Database {
    let db = Database::open(&format!("memory://{name}")).unwrap();
    for sql in [
        "CREATE TABLE o (id INTEGER PRIMARY KEY, k INTEGER)",
        "INSERT INTO o VALUES (1, 1), (2, 2)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, k INTEGER)",
        "INSERT INTO u VALUES (1, 1), (2, 1), (3, 2)",
        "CREATE TABLE v (id INTEGER PRIMARY KEY, k INTEGER, x INTEGER)",
        "INSERT INTO v VALUES (1, 1, 10), (2, 1, 20), (3, 2, 30)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    db
}

/// The first column of each row, or the error
fn run(db: &Database, sql: &str, params: Vec<Value>) -> Result<Vec<Option<i64>>, String> {
    let rows = db.query(sql, params).map_err(|e| e.to_string())?;
    rows.map(|row| {
        let row = row.map_err(|e| e.to_string())?;
        row.get(0).map_err(|e| e.to_string())
    })
    .collect()
}

/// `item` read by the alias `r` in `level`, `depth` levels deep
fn nested(level: &str, item: &str, depth: usize) -> String {
    (0..depth).fold(item.to_string(), |inner, _| level.replace("{i}", &inner))
}

/// A level reading its alias in two sort keys
const TWO_KEYS: &str = "(SELECT {i} AS r FROM u ORDER BY r + 0, r + 1 LIMIT 1)";

/// Items whose value is 1, one for each kind of source, none drawing a value;
/// `c` is a CTE of the statement
const ITEMS_OF_ONE: [&str; 13] = [
    "(SELECT 1)",
    "(SELECT 1 FROM (SELECT 1 FROM (SELECT 1) s) d)",
    "(SELECT 1 FROM u CROSS JOIN generate_series(1, 1) g WHERE u.id = 1)",
    "(SELECT x FROM (SELECT id AS x FROM u WHERE id = 1) d)",
    "(SELECT x FROM (VALUES (1)) z(x))",
    "(SELECT value FROM generate_series(1, (SELECT 1)) g)",
    "(SELECT 1 UNION SELECT 1)",
    "(SELECT x FROM (SELECT 1 AS x UNION SELECT 1) d)",
    "(WITH w AS (SELECT 1 AS x) SELECT x FROM w)",
    "(SELECT n FROM c)",
    "(SELECT n FROM (SELECT n FROM c) d)",
    "(SELECT c.n FROM c JOIN u ON u.id = c.n)",
    "(SELECT COUNT(*) FROM u GROUP BY id ORDER BY id LIMIT 1)",
];

#[cfg(feature = "test-failpoints")]
#[test]
fn the_blocks_of_nested_alias_reads_grow_with_the_levels() {
    use stoolap::test_failpoints::blocks_bound;
    let db = setup("alias_read_blocks_bound");
    let drawing = "EXISTS (SELECT RANDOM() AS q FROM u ORDER BY q IS NULL LIMIT 1)";
    let sources = ITEMS_OF_ONE.map(|item| (TWO_KEYS, item));
    for (level, item) in sources.into_iter().chain([
        (
            "(SELECT {i} AS r FROM u ORDER BY r + 0 LIMIT 1)",
            "(SELECT 1)",
        ),
        (
            "(SELECT {i} AS r FROM u WHERE id = 1 AND r + 0 = 1)",
            "(SELECT 1)",
        ),
        (
            "(SELECT {i} AS r FROM u WHERE id = 1 AND r IN (1, 2) AND r + 1 = 2)",
            "(SELECT 1)",
        ),
        (
            "(SELECT DISTINCT ON (r + 0) {i} AS r FROM u ORDER BY r + 0)",
            "(SELECT 1)",
        ),
        (
            "(SELECT {i} AS r FROM u WHERE r = 1 GROUP BY r HAVING r = 1)",
            "(SELECT 1)",
        ),
        // The value it draws is one no block computes
        (
            "EXISTS (SELECT {i} AS r FROM u WHERE r IS NULL OR r IS TRUE)",
            drawing,
        ),
        (
            "EXISTS (SELECT {i} AS r FROM u WHERE r IS NOT NULL GROUP BY r)",
            drawing,
        ),
    ]) {
        let bound = |depth: usize| {
            let sql = format!(
                "WITH c AS (SELECT 1 AS n) SELECT CAST({} AS INTEGER)",
                nested(level, item, depth)
            );
            assert_eq!(run(&db, &sql, vec![]), Ok(vec![Some(1)]), "{sql}");
            // A run may prepare a level's statement again, an EXPLAIN does not
            let before = blocks_bound();
            db.query(&format!("EXPLAIN {sql}"), ()).unwrap();
            blocks_bound() - before
        };
        let (four, eight, twelve) = (bound(4), bound(8), bound(12));
        assert_eq!(
            twelve - eight,
            eight - four,
            "{item} in {level}: {four} blocks bound 4 deep, {eight} 8 deep, {twelve} 12 deep"
        );
    }
}

/// Before the item's blocks were shared this ran out of block ids
#[test]
fn ten_levels_of_two_sort_keys_answer() {
    let db = setup("alias_read_ten_levels");
    for item in ITEMS_OF_ONE {
        let levels = nested(TWO_KEYS, item, 10);
        let sql = format!("WITH c AS (SELECT 1 AS n) SELECT {levels}");
        assert_eq!(run(&db, &sql, vec![]), Ok(vec![Some(1)]), "{item}");
    }
}

/// An item's own CTE hides the view of its name
#[test]
fn an_item_reads_its_own_cte_before_a_view() {
    let db = setup("alias_read_hidden_view");
    db.execute("CREATE VIEW z AS SELECT 2 AS n", ()).unwrap();
    let item = "(WITH z AS (SELECT 1 AS n) SELECT n FROM z)";
    let sql = format!("SELECT {}", nested(TWO_KEYS, item, 2));
    assert_eq!(run(&db, &sql, vec![]), Ok(vec![Some(1)]));
}

/// One row `n` holding what `NEXT_COUNT()` gives
struct NextCountRows;

impl TableValuedFunction for NextCountRows {
    fn name(&self) -> &str {
        "NEXT_COUNT_ROWS"
    }

    fn column_names(&self) -> Vec<String> {
        vec!["n".into()]
    }

    fn generate(
        &self,
        _args: &[Value],
        _limit: Option<usize>,
    ) -> stoolap::core::Result<Box<dyn TvfRows>> {
        let count = CALLS.fetch_add(1, Ordering::Relaxed) + 1;
        let row = Row::from_values(vec![Value::Integer(count)]);
        Ok(Box::new(HeldRows::new(vec![row])))
    }
}

/// The WHERE's read draws first and the SELECT list's second, whatever holds
/// the call: the item, a block in it, or a source either reads. A CTE outside
/// the item draws once, before both
#[test]
fn each_read_of_an_item_that_draws_draws_its_own_value() {
    let _guard = counter();
    global_registry()
        .register_tvf("NEXT_COUNT_ROWS", Arc::new(|| Box::new(NextCountRows)))
        .unwrap();
    let db = setup("alias_read_draws");
    db.execute("CREATE VIEW drawn AS SELECT NEXT_COUNT() AS c", ())
        .unwrap();
    for item in [
        "(SELECT NEXT_COUNT())",
        "(SELECT NEXT_COUNT() + u.id * 0)",
        "(SELECT (SELECT NEXT_COUNT()))",
        "(SELECT c FROM (VALUES (NEXT_COUNT())) z(c))",
        "(SELECT c FROM (SELECT NEXT_COUNT() AS c) d)",
        "(SELECT c FROM (SELECT c FROM (SELECT NEXT_COUNT() AS c) s) d)",
        "(SELECT c FROM (SELECT NEXT_COUNT() AS c UNION ALL SELECT 0 WHERE FALSE) d)",
        "(SELECT NEXT_COUNT() UNION ALL SELECT 0 WHERE FALSE)",
        "(WITH c AS (SELECT NEXT_COUNT() AS n) SELECT n FROM c)",
        "(SELECT NEXT_COUNT() FROM o CROSS JOIN generate_series(1, 1) g WHERE o.id = 1)",
        "(SELECT c FROM drawn)",
        "(SELECT c FROM (SELECT c FROM drawn) d)",
        "(SELECT c FROM (SELECT (SELECT c FROM drawn) AS c) d)",
        "(SELECT d.c FROM drawn AS d JOIN o ON o.id = 1)",
        "(SELECT MAX(value) FROM generate_series(1, NEXT_COUNT()) g)",
        // An application's table function may draw its rows
        "(SELECT n FROM NEXT_COUNT_ROWS() g)",
        "(SELECT g.n FROM o CROSS JOIN NEXT_COUNT_ROWS() g WHERE o.id = 1)",
    ] {
        let first = run(&db, "SELECT NEXT_COUNT()", vec![]).unwrap()[0].unwrap();
        let sql = format!("SELECT (SELECT {item} AS r FROM u WHERE id = 1 AND r > 0)");
        assert_eq!(run(&db, &sql, vec![]), Ok(vec![Some(first + 2)]), "{sql}");
    }
    for item in [
        "(SELECT n FROM c)",
        "(SELECT n FROM (SELECT n FROM c) d)",
        "(SELECT c.n FROM c JOIN o ON o.id = 1)",
    ] {
        let first = run(&db, "SELECT NEXT_COUNT()", vec![]).unwrap()[0].unwrap();
        let sql = format!(
            "WITH c AS (SELECT NEXT_COUNT() AS n) \
             SELECT (SELECT {item} AS r FROM u WHERE id = 1 AND r > 0)"
        );
        assert_eq!(run(&db, &sql, vec![]), Ok(vec![Some(first + 1)]), "{sql}");
    }
}

#[test]
fn shared_blocks_answer_each_read_for_its_row() {
    let db = setup("alias_read_answers");
    let four = || vec![Value::Integer(4)];
    for (sql, params, wanted) in [
        // An item reading its own row, the query around it and the one beyond
        (
            "SELECT (SELECT (SELECT MAX(v.x) FROM v WHERE v.k = u.k AND v.k = o.k) AS r \
             FROM u WHERE r > 10 AND r < 40 ORDER BY r + 0 DESC, r + u.id LIMIT 1) \
             FROM o ORDER BY o.id",
            vec![],
            Ok(vec![Some(20), Some(30)]),
        ),
        (
            "SELECT (SELECT (SELECT (SELECT v.x + o.id + u.id FROM v WHERE v.id = w.id) AS r \
             FROM v AS w WHERE w.id = u.id AND r > 11) AS s FROM u WHERE s > 0 AND u.id > 1 \
             ORDER BY s + 0 DESC LIMIT 1) FROM o ORDER BY o.id",
            vec![],
            Ok(vec![Some(34), Some(35)]),
        ),
        (
            "SELECT (SELECT (SELECT COUNT(*) FROM v WHERE x > $1) AS r FROM u \
             WHERE id = 1 AND r = 3)",
            four(),
            Ok(vec![Some(3)]),
        ),
        // The WHERE's `k` is the column, the bare sort key's the item
        (
            "SELECT (SELECT (SELECT -SUM(v.x) FROM v WHERE v.k = u.k) AS k FROM u \
             WHERE k = 1 OR k = 2 ORDER BY k LIMIT 1)",
            vec![],
            Ok(vec![Some(-30)]),
        ),
        (
            "SELECT (SELECT (SELECT v.x / (v.x - 30) FROM v WHERE v.id = u.id) AS r FROM u \
             WHERE r IS NOT NULL ORDER BY r + 0 LIMIT 1)",
            vec![],
            Ok(vec![Some(-2)]),
        ),
        (
            "SELECT (SELECT (SELECT x FROM v WHERE v.k = u.k) AS r FROM u WHERE id = 1 AND r > 0)",
            vec![],
            Err("scalar subquery returned more than one row"),
        ),
        // One item asked for a row of two values, then of three
        (
            "SELECT COUNT(*) FROM o WHERE EXISTS (SELECT (SELECT k, x FROM v WHERE id = 1) AS r \
             FROM u WHERE (1, 10) = r AND (1, 10, 5) = r)",
            vec![],
            Err("a subquery selects 2 values where its place takes 3"),
        ),
    ] {
        match (run(&db, sql, params), wanted) {
            (Ok(got), Ok(wanted)) => assert_eq!(got, wanted, "{sql}"),
            (Err(got), Err(wanted)) => assert!(got.contains(wanted), "{sql}: {got}"),
            (got, wanted) => panic!("{sql}: got {got:?}, want {wanted:?}"),
        }
    }
}

/// An EXPLAIN lists the item's block once, and one written twice twice
#[test]
fn an_explain_lists_a_shared_block_once() {
    let db = setup("alias_read_explain");
    let blocks = |sql: &str| {
        let rows = db.query(&format!("EXPLAIN {sql}"), ()).unwrap();
        rows.filter(|row| {
            let line: String = row.as_ref().unwrap().get(0).unwrap();
            line.contains("over v, once per run")
        })
        .count()
    };
    let item = "(SELECT MAX(x) FROM v)";
    let alias = format!("SELECT (SELECT {item} AS r FROM u ORDER BY r + 0, r + 1 LIMIT 1)");
    assert_eq!(blocks(&alias), 1);
    let written = format!("SELECT (SELECT {item} FROM u WHERE {item} > 0 LIMIT 1)");
    assert_eq!(blocks(&written), 2);
}
