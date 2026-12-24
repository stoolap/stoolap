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

#![cfg(feature = "test-failpoints")]

use std::sync::{Mutex, MutexGuard};

use stoolap::test_failpoints::{prepared_exists_counts, prepared_scalar_runs, random_draws};
use stoolap::{Database, Params, Value};

use super::limit_subquery_volatile_test::{both, counted, counter};

// The counters are process-wide
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

fn setup(name: &str) -> Database {
    let db = Database::open(&format!("memory://{name}")).unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER)",
        "INSERT INTO t VALUES (1, 10), (2, 20), (3, 30), (4, NULL)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, k INTEGER, x INTEGER)",
        "INSERT INTO u VALUES (1, 1, 5), (2, 1, 9), (3, 1, NULL), (4, 2, 7), (5, 2, 3), \
         (6, 3, NULL), (7, 3, 4), (8, 3, 4)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    db
}

/// The column each row of `sql` gives at `i`
fn column<P: Params>(db: &Database, sql: &str, i: usize, params: P) -> Vec<Option<i64>> {
    db.query(sql, params)
        .unwrap()
        .map(|row| row.unwrap().get::<Option<i64>>(i).unwrap())
        .collect()
}

fn error(db: &Database, sql: &str) -> String {
    match db.query(sql, ()) {
        Err(e) => e.to_string(),
        Ok(rows) => rows
            .map(|row| row.map(|_| ()))
            .collect::<Result<Vec<()>, _>>()
            .expect_err("expected an error")
            .to_string(),
    }
}

fn prepared_line(db: &Database, sql: &str) -> String {
    db.query(&format!("EXPLAIN {sql}"), ())
        .unwrap()
        .map(|row| row.unwrap().get::<String>(0).unwrap())
        .find(|line| line.trim_start().starts_with("Prepared:"))
        .map(|line| line.trim().to_string())
        .unwrap_or_default()
}

fn scalar(block: &str) -> String {
    format!("SELECT id, ({block}) FROM t ORDER BY id")
}

#[test]
fn a_correlated_member_block_keeps_the_same_where_read_for_equal_offsets() {
    let _guard = serial();
    let dir = tempfile::tempdir().unwrap();
    let file = format!(
        "file://{}?sync_mode=none&checkpoint_on_close=off&checkpoint_interval=0",
        dir.path().display()
    );
    for dsn in ["memory://correlated_member_equal_offsets", &file] {
        let db = Database::open(dsn).unwrap();
        for sql in [
            "CREATE TABLE o (id INTEGER PRIMARY KEY)",
            "CREATE TABLE i (id INTEGER PRIMARY KEY, note TEXT)",
            "INSERT INTO o VALUES (2)",
            "INSERT INTO i VALUES (1, '2'), (2, '2'), (3, 'bad')",
        ] {
            db.execute(sql, ()).unwrap();
        }
        if dsn == file {
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        }
        for bad in [true, false] {
            if !bad {
                db.execute("UPDATE i SET note = '0' WHERE id = 3", ())
                    .unwrap();
                if dsn == file {
                    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
                }
            }
            for test in ["IN", "= ANY", "<= ALL"] {
                for offset in [1, 0] {
                    for (count, params) in [
                        (offset.to_string(), vec![]),
                        ("$1".to_string(), vec![Value::Integer(offset)]),
                        ("$1 + 0".to_string(), vec![Value::Integer(offset)]),
                    ] {
                        let sql = format!(
                            "SELECT o.id {test} (SELECT i.id FROM i \
                             WHERE CAST(i.note AS INTEGER) = o.id OFFSET {count}) FROM o"
                        );
                        let result: stoolap::core::Result<Vec<bool>> = db
                            .query(&sql, params)
                            .and_then(|rows| rows.map(|row| row?.get::<bool>(0)).collect());
                        if bad {
                            assert_eq!(
                                result.expect_err(&sql).to_string(),
                                "type error: cannot cast TEXT 'bad' to INTEGER",
                                "{sql}, offset {offset}"
                            );
                        } else {
                            assert_eq!(result.unwrap(), [test != "<= ALL" || offset == 1], "{sql}");
                        }
                    }
                }
            }
        }
    }
}

/// The one column of each row `sql` gives, or the error it raises
fn answer(db: &Database, sql: &str, params: Vec<Value>) -> Result<Vec<Option<bool>>, String> {
    db.query(sql, params)
        .and_then(|rows| rows.map(|row| row?.get::<Option<bool>>(0)).collect())
        .map_err(|e| e.to_string())
}

#[test]
fn volatile_aliases_do_not_run_keys_that_choose_no_rows() {
    let _guard = serial();
    let db = Database::open("memory://volatile_alias_unread_keys").unwrap();
    db.execute("CREATE TABLE u (id INTEGER PRIMARY KEY, s TEXT)", ())
        .unwrap();
    db.execute("INSERT INTO u VALUES (1, 'bad')", ()).unwrap();
    for draw in ["RANDOM() < 2", "(SELECT RANDOM() < 2)"] {
        for (alias, key) in [
            ("s", "CAST(s AS INTEGER)"),
            ("r", "CAST(r || s AS INTEGER)"),
        ] {
            for count in ["", "LIMIT 0", "LIMIT $1", "LIMIT 0 + 0", "LIMIT $1 + 0"] {
                let empty = !count.is_empty();
                let values = if count.contains('$') {
                    vec![Value::Integer(0)]
                } else {
                    vec![]
                };
                let block = format!("SELECT {draw} AS {alias} FROM u ORDER BY {key} {count}");
                for sql in [
                    format!("SELECT ({block}) IS NOT NULL"),
                    format!("SELECT TRUE IN ({block})"),
                ] {
                    assert_eq!(
                        answer(&db, &sql, values.clone()),
                        Ok(vec![Some(!empty)]),
                        "{sql}"
                    );
                }
                if empty {
                    let sql = format!("SELECT (SELECT DISTINCT ON ({key}) {draw} AS {alias} FROM u {count}) IS NULL");
                    assert_eq!(answer(&db, &sql, values), Ok(vec![Some(true)]), "{sql}");
                }
            }
        }
    }
}

#[test]
fn a_volatile_key_statement_skips_only_a_zero_limit_with_no_rows_to_skip() {
    let _guard = serial();
    let db = Database::open("memory://volatile_key_statement_zero_rows").unwrap();
    for sql in [
        "CREATE TABLE u (id INTEGER PRIMARY KEY, s TEXT)",
        "CREATE TABLE o (id INTEGER PRIMARY KEY, s TEXT)",
        "INSERT INTO u VALUES (1, 'bad')",
        "INSERT INTO o VALUES (1, 'outer bad')",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let block = "SELECT (SELECT RANDOM() < 2) AS r FROM u \
                 WHERE u.id = CAST(o.s AS INTEGER) ORDER BY CAST(r || u.s AS INTEGER)";
    let sql = format!("SELECT ({block} LIMIT $1) IS NULL FROM o");
    assert_eq!(
        answer(&db, &sql, vec![Value::Integer(0)]),
        Ok(vec![Some(true)])
    );
    assert_eq!(
        answer(&db, &sql, vec![Value::Integer(1)]),
        Err("type error: cannot cast TEXT 'outer bad' to INTEGER".into())
    );

    for block in [
        "SELECT (SELECT RANDOM() < 2) AS r FROM u ORDER BY CAST(r || s AS INTEGER) LIMIT 0 OFFSET 5",
        "SELECT (SELECT RANDOM() < 2) AS r FROM u ORDER BY CAST(r || s AS INTEGER) LIMIT (SELECT 0)",
        "SELECT (SELECT RANDOM() < 2) AS r FROM u ORDER BY CAST(r || (SELECT s) AS INTEGER) LIMIT 0",
        "SELECT (SELECT RANDOM() < 2) AS r FROM u GROUP BY id ORDER BY CAST(r || MIN(s) AS INTEGER) LIMIT 0",
        "SELECT ROW_NUMBER() OVER () + RANDOM() AS r FROM u ORDER BY CAST(r || s AS INTEGER) LIMIT 0",
        "SELECT (SELECT RANDOM() < 2) AS r FROM u CROSS JOIN o ORDER BY CAST(r || u.s AS INTEGER) LIMIT 0",
    ] {
        let sql = format!("SELECT ({block})");
        assert!(error(&db, &sql).contains("bad' to INTEGER"), "{sql}");
    }
    let missing = "SELECT (SELECT (SELECT RANDOM()) AS r FROM u \
                   ORDER BY CAST(r || missing AS INTEGER) LIMIT 0)";
    assert!(error(&db, missing).contains("column 'missing' not found"));
}

#[test]
fn a_volatile_key_statement_skipped_for_a_zero_limit_raises_its_compile_error() {
    let _guard = serial();
    let db = Database::open("memory://volatile_key_statement_compile_error").unwrap();
    for sql in [
        "CREATE TABLE u (id INTEGER PRIMARY KEY, s TEXT)",
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "CREATE TABLE e (id INTEGER PRIMARY KEY)",
        "INSERT INTO u VALUES (1, 'a'), (2, 'b')",
        "INSERT INTO t VALUES (1)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let unknown = "Function not found: NOSUCHFN";
    let aggregate = "aggregate function SUM is not allowed";
    // Each block with `{w}` for a further WHERE condition, `{c}` for its
    // count, whether an EXISTS keeps the place it is in, and its error
    let mut blocks = Vec::new();
    for item in ["RANDOM()", "(SELECT RANDOM())"] {
        blocks.extend([
            (format!("SELECT {item} AS r FROM u WHERE TRUE{{w}} ORDER BY nosuchfn(r) {{c}}"), false, unknown),
            (format!("SELECT {item} AS r FROM u WHERE nosuchfn(u.id) = 1{{w}} ORDER BY r + 0 {{c}}"), true, unknown),
            (format!("SELECT {item} AS r FROM u WHERE (SELECT nosuchfn(u.id)) = 1{{w}} ORDER BY r + 0 {{c}}"), true, unknown),
            (format!("SELECT DISTINCT ON (nosuchfn(r)) {item} AS r FROM u WHERE TRUE{{w}} {{c}}"), true, unknown),
            (format!("SELECT {item} AS r FROM u WHERE TRUE{{w}} ORDER BY SUM(r) {{c}}"), false, aggregate),
            (format!("SELECT DISTINCT ON (SUM(r)) {item} AS r FROM u WHERE TRUE{{w}} {{c}}"), true, aggregate),
        ]);
    }
    blocks.push((
        "SELECT RANDOM() + nosuchfn(1) AS r FROM u WHERE TRUE{w} ORDER BY r + 0 {c}".into(),
        false,
        unknown,
    ));
    let mut asked = 0;
    for (block, in_exists, message) in &blocks {
        for count in ["LIMIT 0", "LIMIT $1", "LIMIT 0 + 0", "LIMIT $1 + 0"] {
            let params = || match count.contains('$') {
                true => vec![Value::Integer(0)],
                false => vec![],
            };
            let own = block.replace("{w}", "").replace("{c}", count);
            let correlated = block
                .replace("{w}", " AND u.id >= t.id")
                .replace("{c}", count);
            let mut forms = vec![
                format!("SELECT ({own})"),
                format!("SELECT 5 IN ({own})"),
                format!("SELECT 5 = ANY ({own})"),
                format!("SELECT ({correlated}) FROM t"),
            ];
            if *in_exists {
                forms.push(format!("SELECT EXISTS ({own})"));
            }
            for sql in forms {
                asked += 1;
                let got = db
                    .query(&sql, params())
                    .and_then(|rows| rows.collect::<Result<Vec<_>, _>>())
                    .map(drop)
                    .map_err(|e| e.to_string());
                assert!(
                    got.as_ref().is_err_and(|e| e.contains(message)),
                    "{sql}: {got:?}"
                );
            }
        }
    }
    assert_eq!(asked, 240, "every case asked");

    // A block no outer row calls raises nothing, as its run would not; one
    // that reads no outer row runs once, also where no row reaches it
    let empty = "SELECT (SELECT RANDOM() AS r FROM u WHERE nosuchfn(u.id) >= e.id \
                 ORDER BY r + 0 LIMIT 0) FROM e";
    assert_eq!(db.query(empty, ()).unwrap().count(), 0);
    let unreached = "SELECT CASE WHEN FALSE THEN \
                     (SELECT RANDOM() AS r FROM u ORDER BY nosuchfn(r) LIMIT 0) END";
    assert!(error(&db, unreached).contains(unknown), "{unreached}");
    // A value is still not computed
    for block in [
        "SELECT RANDOM() AS r FROM u ORDER BY ABS(r, 1, 2) LIMIT 0",
        "SELECT RANDOM() AS r FROM u WHERE CAST(s AS INTEGER) = 1 ORDER BY r + 0 LIMIT 0",
    ] {
        let sql = format!("SELECT ({block}) IS NULL");
        assert_eq!(answer(&db, &sql, vec![]), Ok(vec![Some(true)]), "{sql}");
    }

    // One plan gives the error for each count its run skips, and its run's
    // own error for another
    let sql = "SELECT (SELECT RANDOM() AS r FROM u ORDER BY nosuchfn(r) LIMIT $1)";
    let stmt = db.prepare(sql).unwrap();
    for count in [0, 1, 0] {
        let got = stmt
            .query([Value::Integer(count)])
            .and_then(|rows| rows.collect::<Result<Vec<_>, _>>())
            .map(drop)
            .map_err(|e| e.to_string());
        assert!(
            got.as_ref().is_err_and(|e| e.contains(unknown)),
            "{count}: {got:?}"
        );
    }
}

#[test]
fn a_volatile_key_exists_checks_no_item_its_where_and_distinct_on_do_not_read() {
    let _guard = serial();
    let db = Database::open("memory://volatile_key_exists_unused_item").unwrap();
    for sql in [
        "CREATE TABLE u (id INTEGER PRIMARY KEY)",
        "INSERT INTO u VALUES (1), (2)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let exists = |keys: &str, count: &str| {
        format!("SELECT EXISTS (SELECT RANDOM() AS r, nosuchfn(id) AS q FROM u {keys} {count})")
    };
    for keys in ["ORDER BY r + 0, 2", "ORDER BY 2, r + 0"] {
        for (count, params) in [
            ("LIMIT $1", vec![Value::Integer(0)]),
            ("LIMIT $1", vec![Value::Integer(1)]),
            ("LIMIT 0", vec![]),
            ("LIMIT 0 + 0", vec![]),
        ] {
            let found = params.first() == Some(&Value::Integer(1));
            let sql = exists(keys, count);
            assert_eq!(answer(&db, &sql, params), Ok(vec![Some(found)]), "{sql}");
        }
    }
    let unknown = "Function not found: NOSUCHFN";
    for keys in [
        "ORDER BY r + 0, q",
        "DISTINCT ON (r + 0, 2)",
        "DISTINCT ON (r + 0, q)",
        "WHERE q = 1 ORDER BY r + 0",
    ] {
        let sql = match keys.strip_prefix("DISTINCT ON ") {
            Some(on) => format!(
                "SELECT EXISTS (SELECT DISTINCT ON {on} RANDOM() AS r, nosuchfn(id) AS q \
                 FROM u LIMIT 0)"
            ),
            None => exists(keys, "LIMIT 0"),
        };
        assert!(error(&db, &sql).contains(unknown), "{sql}");
    }
    let sql = "SELECT EXISTS (SELECT RANDOM() AS r, nosuchcol FROM u ORDER BY r + 0 LIMIT 0)";
    assert!(error(&db, sql).contains("nosuchcol"), "{sql}");
    // An item holding a subquery is checked where a key reads it
    let nested = "(SELECT nosuchfn(1))";
    for sql in [
        format!("SELECT (SELECT {nested} AS r FROM u ORDER BY r + 0 LIMIT 0)"),
        format!("SELECT EXISTS (SELECT DISTINCT ON (r + 0) {nested} AS r FROM u LIMIT 0)"),
    ] {
        assert!(error(&db, &sql).contains(unknown), "{sql}");
    }
}

#[test]
fn a_volatile_key_statement_binds_each_nested_block_once() {
    use stoolap::test_failpoints::blocks_bound;
    let _guard = serial();
    let db = Database::open("memory://volatile_key_nested_bound").unwrap();
    for sql in [
        "CREATE TABLE u (id INTEGER PRIMARY KEY)",
        "INSERT INTO u VALUES (1), (2)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    // `{i}` is the block one level in, `{c}` its count
    let levels = [
        "(SELECT {i} AS r FROM u ORDER BY r + 0 {c})",
        "(SELECT {i} AS r FROM u ORDER BY r + 0, r + 1 {c})",
        "(SELECT DISTINCT ON (r + 0) {i} AS r FROM u {c})",
    ];
    let tops = [
        "SELECT {i} IS NULL",
        "SELECT EXISTS (SELECT {i} AS r FROM u WHERE r + 0 IS NULL ORDER BY r + 0 {c})",
        "SELECT EXISTS (SELECT DISTINCT ON (r + 0) {i} AS r FROM u {c})",
    ];
    let bound = |level: &str, top: &str, depth: usize, count: &str| {
        let mut block = "RANDOM()".to_string();
        for _ in 0..depth {
            block = level.replace("{i}", &block).replace("{c}", count);
        }
        let sql = top.replace("{i}", &block).replace("{c}", count);
        let params = match count.contains('$') {
            true => vec![Value::Integer(0)],
            false => vec![],
        };
        let before = blocks_bound();
        answer(&db, &sql, params).unwrap_or_else(|e| panic!("{sql}: {e}"));
        blocks_bound() - before
    };
    for level in levels {
        for top in tops {
            for count in ["LIMIT $1", "LIMIT 0", "LIMIT 0 + 0", "LIMIT 1 + 0"] {
                let (four, eight) = (bound(level, top, 4, count), bound(level, top, 8, count));
                assert!(
                    eight <= 5 * four,
                    "{level} in {top} with {count}: {four} blocks bound 4 deep, {eight} 8 deep"
                );
            }
        }
    }
    // A block an EXISTS key its run drops reads binds once
    for count in ["LIMIT $1", "LIMIT 0", "LIMIT 0 + 0"] {
        for top in [
            "SELECT EXISTS (SELECT RANDOM() AS r FROM u ORDER BY r + {k} {c})",
            "SELECT EXISTS (SELECT RANDOM() AS r, {k} AS s FROM u ORDER BY r + 0, s + 0 {c})",
        ] {
            let keyed = |key: &str| bound("", &top.replace("{k}", key), 0, count);
            assert_eq!(keyed("(SELECT 1)"), keyed("id") + 1, "{top} {count}");
        }
    }
}

#[test]
fn keys_that_choose_no_row_bind_an_item_s_nested_blocks_once() {
    use stoolap::test_failpoints::blocks_bound;
    let _guard = serial();
    let db = Database::open("memory://unchosen_keys_nested_bound").unwrap();
    for sql in [
        "CREATE TABLE u (id INTEGER PRIMARY KEY)",
        "INSERT INTO u VALUES (1)",
        "CREATE TABLE v (k INTEGER)",
        "INSERT INTO v VALUES (1)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    // `{i}` is the block one level in
    let levels = [
        "EXISTS (SELECT {i} AS r FROM u ORDER BY r IS NULL, r IS TRUE, r IS FALSE LIMIT 1)",
        "EXISTS (SELECT {i} AS r FROM u ORDER BY r IS NULL, r IS TRUE, r IS FALSE)",
        "EXISTS (SELECT {i} AS r FROM u ORDER BY r IS NULL OR r IS TRUE OR r IS FALSE LIMIT 1)",
        "EXISTS (SELECT DISTINCT ON (r IS NULL, r IS TRUE, r) {i} AS r FROM u)",
        "(SELECT {i} AS r FROM u ORDER BY r IS NULL, r IS TRUE, r IS FALSE)",
        // The WHERE has bound the item, so its keys bind it no more
        "EXISTS (SELECT {i} AS r FROM u WHERE r IS NOT NULL ORDER BY r IS NULL, r IS TRUE)",
        "EXISTS (SELECT DISTINCT ON (r IS NULL, r) {i} AS r FROM u WHERE r IS NOT NULL)",
        // A join binds its clauses and its items for their errors only
        "EXISTS (SELECT {i} AS r FROM u CROSS JOIN v ORDER BY r IS NULL, r IS TRUE)",
        "EXISTS (SELECT {i} AS r FROM u CROSS JOIN v ORDER BY 1, r LIMIT 1)",
        "EXISTS (SELECT DISTINCT ON (r IS NULL, r) {i} AS r FROM u CROSS JOIN v)",
        "(SELECT {i} AS r FROM u CROSS JOIN v WHERE r IS NOT NULL ORDER BY r IS NULL)",
    ];
    for level in levels {
        // A volatile innermost item has every level run as a statement
        for inner in ["RANDOM()", "id + 1"] {
            let bound = |depth: usize| {
                let mut block = inner.to_string();
                for _ in 0..depth {
                    block = level.replace("{i}", &block);
                }
                let sql = format!("SELECT {block} IS NOT NULL");
                assert_eq!(answer(&db, &sql, vec![]), Ok(vec![Some(true)]), "{sql}");
                // A run prepares a level's statement again, an EXPLAIN does not
                let before = blocks_bound();
                db.query(&format!("EXPLAIN {sql}"), ()).unwrap();
                blocks_bound() - before
            };
            let (four, eight, twelve) = (bound(4), bound(8), bound(12));
            assert_eq!(
                twelve - eight,
                eight - four,
                "{level} over {inner}: {four} blocks bound 4 deep, {eight} 8 deep, {twelve} 12 deep"
            );
        }
    }
}

#[test]
fn a_key_that_chooses_no_row_still_fails_on_what_it_cannot_bind() {
    let _guard = serial();
    let db = Database::open("memory://unchosen_keys_errors").unwrap();
    for sql in [
        "CREATE TABLE u (id INTEGER PRIMARY KEY, s TEXT)",
        "INSERT INTO u VALUES (1, 'a')",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let column = "column 'nosuch' not found";
    let function = "Function not found: NOSUCHFN";
    let width = "selects 2 values where its place takes 1";
    for first in ["RANDOM()", "id + 1"] {
        for count in ["", "LIMIT 1"] {
            let block = |item: &str, keys: &str| {
                format!("EXISTS (SELECT {item} AS r FROM u ORDER BY {keys} {count})")
            };
            let good = block(first, "r IS NULL, r IS TRUE");
            for (item, keys, want) in [
                (first, "r IS NULL, nosuch", column),
                (first, "r IS NULL, nosuchfn(r)", function),
                (&*good, "r IS NULL, r IS TRUE, nosuch", column),
                (&*good, "r IS NULL, r IS TRUE, nosuchfn(r)", function),
                // A later read of an item keeps its width
                ("(SELECT 1, 2)", "(id, 2) = r, r IS NULL", width),
            ] {
                let bad = block(item, keys);
                // The block alone, and one level in, read by two keys
                for sql in [
                    format!("SELECT {bad}"),
                    format!("SELECT {}", block(&bad, "r IS NULL, r IS TRUE")),
                ] {
                    let got = error(&db, &sql);
                    assert!(got.contains(want), "{sql}: {got}");
                }
            }
            for keys in [
                "r IS NULL, r IS TRUE",
                "r IS NULL, s REGEXP CASE WHEN r IS NULL THEN '(' ELSE 'a' END",
            ] {
                let sql = format!("SELECT {}", block(&good, keys));
                assert_eq!(answer(&db, &sql, vec![]), Ok(vec![Some(true)]), "{sql}");
            }
        }
    }
    // The first of two keys that fail is the error
    for (keys, want) in [
        ("r IS NULL, nosuch", function),
        ("nosuch, r IS NULL", column),
    ] {
        let sql =
            format!("SELECT EXISTS (SELECT (SELECT nosuchfn(1)) AS r FROM u ORDER BY {keys})");
        let got = error(&db, &sql);
        assert!(got.contains(want), "{sql}: {got}");
    }
}

#[test]
fn a_clause_after_an_item_s_first_read_still_fails_on_what_it_cannot_bind() {
    let _guard = serial();
    let db = Database::open("memory://later_reads_errors").unwrap();
    for sql in [
        "CREATE TABLE u (id INTEGER PRIMARY KEY)",
        "INSERT INTO u VALUES (1)",
        "CREATE TABLE v (k INTEGER)",
        "INSERT INTO v VALUES (1)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let column = "column 'nosuch' not found";
    let function = "Function not found: NOSUCHFN";
    let other = "Function not found: OTHERFN";
    let width = "selects 2 values where its place takes 1";
    let good = "EXISTS (SELECT 1)";
    let bad = "(SELECT nosuchfn(1))";
    for from in ["u", "u CROSS JOIN v"] {
        for (item, clauses, want) in [
            (good, "WHERE r IS TRUE ORDER BY r IS NULL, nosuch", column),
            (
                good,
                "WHERE r IS TRUE ORDER BY r IS NULL, nosuchfn(r)",
                function,
            ),
            ("(SELECT 1, 2)", "WHERE (id, 2) = r ORDER BY r + 0", width),
            // The first of two that fail is the error
            (bad, "WHERE r = 1 ORDER BY otherfn(1), r IS NULL", function),
            (bad, "ORDER BY r IS NULL, otherfn(1)", function),
        ] {
            let sql = format!("SELECT EXISTS (SELECT {item} AS r FROM {from} {clauses})");
            let got = error(&db, &sql);
            assert!(got.contains(want), "{sql}: {got}");
        }
        for clauses in [
            "WHERE r IS TRUE ORDER BY r IS NULL, r IS TRUE",
            "ORDER BY r IS NULL, r IS TRUE",
        ] {
            let sql = format!("SELECT EXISTS (SELECT {good} AS r FROM {from} {clauses})");
            assert_eq!(answer(&db, &sql, vec![]), Ok(vec![Some(true)]), "{sql}");
        }
    }
    // A join binds an item no clause reads, one read before keeps its width, and
    // its keys fail in the order written
    for (item, order, want) in [
        (bad, "", function),
        (bad, "ORDER BY otherfn(1), r IS NULL", other),
        ("(SELECT 1, 2)", "ORDER BY (id, 2) = r", width),
    ] {
        let sql = format!("SELECT EXISTS (SELECT {item} AS r FROM u CROSS JOIN v {order})");
        let got = error(&db, &sql);
        assert!(got.contains(want), "{sql}: {got}");
    }
}

#[test]
fn an_item_read_twice_in_one_comparison_keeps_its_first_error() {
    let _guard = serial();
    let db = Database::open("memory://two_reads_first_error").unwrap();
    for sql in [
        "CREATE TABLE u (id INTEGER PRIMARY KEY)",
        "INSERT INTO u VALUES (1)",
        "CREATE TABLE v (k INTEGER)",
        "INSERT INTO v VALUES (1)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let function = "Function not found: NOSUCHFN";
    let other = "Function not found: OTHERFN";
    let bad = "(SELECT nosuchfn(1))";
    let sum = "(SELECT nosuchfn(1)) + 1";
    for (item, read, want) in [
        // A row binds before the block it is compared with, on either side
        (bad, "r = (r, 2)", function),
        (bad, "r IS DISTINCT FROM (2, r)", function),
        (bad, "(r, 2) = r", function),
        (bad, "id = 1 AND NOT r < (r, 2)", function),
        (bad, "r = (o, r)", other),
        // Any other expression binds left to right
        (sum, "r = (o, r)", function),
        (bad, "r = o + r", function),
        (bad, "r IN (o, r)", function),
        (bad, "r BETWEEN o AND r", function),
        (bad, "CASE r WHEN o THEN r END = 1", function),
        (bad, "r = ANY (SELECT otherfn(1)) AND r = 1", function),
        (bad, "r IN (SELECT otherfn(1)) AND r = 1", function),
    ] {
        for from in ["u", "u CROSS JOIN v"] {
            let select = format!("{item} AS r, (SELECT otherfn(1)) AS o FROM {from}");
            for block in [
                format!("SELECT {select} WHERE {read}"),
                format!("SELECT {select} ORDER BY {read}"),
                format!("SELECT DISTINCT ON ({read}) {select}"),
            ] {
                let sql = format!("SELECT EXISTS ({block})");
                let got = error(&db, &sql);
                assert!(got.contains(want), "{sql}: {got}");
            }
        }
    }
}

#[test]
fn a_where_over_a_volatile_key_reads_a_subquery_item_as_no_constant() {
    let _guard = serial();
    let db = Database::open("memory://volatile_key_item_no_constant").unwrap();
    for sql in [
        "CREATE TABLE u (id INTEGER PRIMARY KEY, s TEXT)",
        "INSERT INTO u VALUES (1, 'a')",
        "CREATE TABLE p (a INTEGER)",
        "INSERT INTO p VALUES (1)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let run = |item: &str, pattern: &str, count: &str| {
        let sql = format!(
            "SELECT EXISTS (SELECT RANDOM() AS q, {item} AS r FROM u \
             WHERE s REGEXP CASE WHEN {pattern} END ORDER BY q + 0 {count})"
        );
        answer(&db, &sql, vec![])
    };
    // '(' is no pattern: an error only where a row that runs gives it
    for (item, given, not_given) in [
        ("EXISTS (SELECT 1)", "r", "r IS NULL"),
        ("(SELECT 1)", "r = 1", "r IS NULL"),
    ] {
        for (pattern, good) in [
            (format!("{given} THEN 'a' ELSE '('"), true),
            (format!("{not_given} THEN '(' ELSE 'a'"), true),
            (format!("{given} THEN '(' ELSE 'a'"), false),
        ] {
            assert_eq!(
                run(item, &pattern, "LIMIT 0"),
                Ok(vec![Some(false)]),
                "{item} {pattern}"
            );
            let one = run(item, &pattern, "LIMIT 1");
            match good {
                true => assert_eq!(one, Ok(vec![Some(true)]), "{item} {pattern}"),
                false => {
                    let error = one.expect_err(&pattern);
                    assert!(
                        error.contains("Invalid regular expression '('"),
                        "{item} {pattern}: {error}"
                    );
                }
            }
        }
    }
    let unread = "r IS NULL THEN '(' ELSE 'a'";
    for item in [
        "EXISTS (SELECT RANDOM() AS q FROM p ORDER BY q IS NULL LIMIT 1)",
        "EXISTS (SELECT a FROM p WHERE p.a = u.id)",
    ] {
        assert_eq!(
            run(item, unread, "LIMIT 0"),
            Ok(vec![Some(false)]),
            "{item}"
        );
    }
    // The item's own error, not one of the pattern
    let failing = "EXISTS (SELECT RANDOM() AS q FROM p ORDER BY q + nosuchfn(1) LIMIT 1)";
    let error = run(failing, unread, "LIMIT 0").expect_err(failing);
    assert!(error.contains("Function not found: NOSUCHFN"), "{error}");
}

#[test]
fn keys_that_select_rows_read_the_bound_volatile_alias() {
    let _guard = serial();
    let db = Database::open("memory://volatile_key_selects_rows").unwrap();
    db.execute("CREATE TABLE u (id INTEGER PRIMARY KEY, s TEXT)", ())
        .unwrap();
    db.execute("INSERT INTO u VALUES (1, 'z'), (2, 'a')", ())
        .unwrap();
    let _counter = counter();
    for (alias, key) in [("s", "s"), ("r", "r + 0")] {
        for limit in ["1", "0 + 1"] {
            let sql = format!(
                "SELECT (SELECT (SELECT NEXT_COUNT() WHERE u.id > 0) AS {alias} \
                               FROM u ORDER BY {key} DESC LIMIT {limit})"
            );
            let (rows, calls) = counted(&db, &sql, vec![]);
            assert_eq!(rows.unwrap(), [Some(2)], "{sql}");
            assert_eq!(calls, 2, "{sql}");
        }
    }
}

#[test]
fn equal_count_spellings_compute_members_as_the_test_takes_them() {
    let _guard = serial();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE o (id INTEGER PRIMARY KEY)",
        "CREATE TABLE i (id INTEGER PRIMARY KEY, note TEXT)",
        "INSERT INTO o VALUES (1)",
        "INSERT INTO i VALUES (1, '1'), (2, 'bad')",
    ];
    for db in both("member_count_spellings", &setup, &dir) {
        for (test, want) in [("IN", true), ("= ANY", true), ("<> ALL", false)] {
            for (count, params) in [
                ("OFFSET 0", vec![]),
                ("OFFSET 1 - 1", vec![]),
                ("OFFSET $1", vec![Value::Integer(0)]),
                ("OFFSET $1 + 0", vec![Value::Integer(0)]),
                ("LIMIT $1", vec![Value::Integer(5)]),
            ] {
                let sql = format!(
                    "SELECT o.id {test} (SELECT CAST(i.note AS INTEGER) FROM i \
                     WHERE i.id + 0 >= o.id {count}) FROM o"
                );
                assert_eq!(answer(&db, &sql, params), Ok(vec![Some(want)]), "{sql}");
            }
        }
    }
}

#[test]
fn a_member_block_run_as_a_statement_collects_past_a_positive_offset() {
    let _guard = serial();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE o (id INTEGER PRIMARY KEY)",
        "CREATE TABLE i (id INTEGER PRIMARY KEY, note TEXT)",
        "INSERT INTO o VALUES (2)",
        "INSERT INTO i VALUES (1, '2'), (2, '2'), (3, 'bad')",
    ];
    let cast = Err("type error: cannot cast TEXT 'bad' to INTEGER".to_string());
    for db in both("member_statement_offset", &setup, &dir) {
        let block = |head: &str, count: &str| {
            format!(
                "SELECT o.id IN (SELECT {head} FROM i \
                 WHERE CAST(i.note AS INTEGER) = o.id {count}) FROM o"
            )
        };
        // A count holding a subquery reads the WHERE of every candidate,
        // as the parameter's spelling does
        let sql = block("i.id", "OFFSET (SELECT 1)");
        assert_eq!(answer(&db, &sql, vec![]), cast, "{sql}");
        let sql = block("i.id", "OFFSET $1");
        assert_eq!(answer(&db, &sql, vec![Value::Integer(1)]), cast, "{sql}");
        // With no row to skip it flows, and the deciding member ends it
        let sql = block("i.id", "OFFSET (SELECT 0)");
        assert_eq!(answer(&db, &sql, vec![]), Ok(vec![Some(true)]), "{sql}");
        // A DISTINCT block, an EXISTS and a derived table read as before an
        // OFFSET flowed
        let sql = block("DISTINCT i.id", "OFFSET 1");
        assert_eq!(answer(&db, &sql, vec![]), cast, "{sql}");
        let sql = "SELECT EXISTS (SELECT i.id FROM i \
                   WHERE CAST(i.note AS INTEGER) = o.id OFFSET (SELECT 1)) FROM o";
        assert_eq!(answer(&db, sql, vec![]), cast, "{sql}");
        for (count, want) in [
            ("OFFSET 1", cast.clone()),
            ("OFFSET 0", Ok(vec![Some(true)])),
        ] {
            let sql = format!(
                "SELECT o.id IN (SELECT d.id FROM (SELECT i.id, i.note, o.id AS w FROM i) d \
                 WHERE CAST(d.note AS INTEGER) = d.w {count}) FROM o"
            );
            assert_eq!(answer(&db, &sql, vec![]), want, "{sql}");
        }
        // A derived table holding the OFFSET reads every candidate's WHERE
        // before handing a row to the test
        let sql = "SELECT o.id IN (SELECT d.id FROM (SELECT i.id FROM i \
                   WHERE CAST(i.note AS INTEGER) = o.id OFFSET 1) d) FROM o";
        assert_eq!(answer(&db, sql, vec![]), cast, "{sql}");
    }
}

#[test]
fn an_unconditional_member_set_does_not_stop_streaming() {
    let _guard = serial();
    let db = Database::open("memory://unconditional_member_can_stream").unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, note TEXT)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1, '1'), (2, '1'), (3, 'bad')",
        "INSERT INTO u VALUES (1)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    for predicate in [
        "CAST(note AS INTEGER) IN (SELECT id FROM u)",
        "CAST(note AS INTEGER) IN (SELECT id FROM u) AND id > 0",
    ] {
        let sql = format!("SELECT id FROM t WHERE {predicate}");
        let mut rows = db.query(&sql, ()).unwrap();
        assert_eq!(rows.next().unwrap().unwrap().get::<i64>(0).unwrap(), 1);
        assert_eq!(rows.next().unwrap().unwrap().get::<i64>(0).unwrap(), 2);
        assert!(rows.next().unwrap().is_err(), "{sql}");
    }
}

#[test]
fn a_scalar_block_answers_from_the_rows_its_order_by_limit_and_offset_keep() {
    let _guard = serial();
    let db = setup("block_order_scalar");
    let n = None;
    for (block, want) in [
        (
            "SELECT x FROM u WHERE u.k = t.id ORDER BY x LIMIT 1",
            [Some(5), Some(3), Some(4), n],
        ),
        (
            "SELECT x FROM u WHERE u.k = t.id ORDER BY x DESC LIMIT 1",
            [n, Some(7), n, n],
        ),
        (
            "SELECT x FROM u WHERE u.k = t.id ORDER BY x DESC NULLS LAST LIMIT 1",
            [Some(9), Some(7), Some(4), n],
        ),
        (
            "SELECT x FROM u WHERE u.k = t.id ORDER BY x NULLS FIRST LIMIT 1",
            [n, Some(3), n, n],
        ),
        (
            "SELECT x FROM u WHERE u.k = t.id ORDER BY x LIMIT 1 OFFSET 1",
            [Some(9), Some(7), Some(4), n],
        ),
        (
            "SELECT x FROM u WHERE u.k = t.id ORDER BY x DESC LIMIT 1 OFFSET 2",
            [Some(5), n, Some(4), n],
        ),
        (
            "SELECT x FROM u WHERE u.k = t.id ORDER BY x OFFSET 2",
            [n, n, n, n],
        ),
        ("SELECT x FROM u WHERE u.k = t.id LIMIT 0", [n, n, n, n]),
        (
            "SELECT u.id FROM u WHERE u.k = t.id ORDER BY x, u.id DESC LIMIT 1",
            [Some(1), Some(5), Some(8), n],
        ),
        (
            "SELECT u.id FROM u WHERE u.k = t.id ORDER BY x LIMIT 1",
            [Some(1), Some(5), Some(7), n],
        ),
        // Rows 7 and 8 tie on x: they stay in the order read
        (
            "SELECT u.id FROM u WHERE u.k = t.id ORDER BY x LIMIT 1 OFFSET 1",
            [Some(2), Some(4), Some(8), n],
        ),
        (
            "SELECT x FROM u WHERE u.k = t.id ORDER BY ABS(x - t.a) LIMIT 1",
            [Some(9), Some(7), Some(4), n],
        ),
        (
            "SELECT x AS y FROM u WHERE u.k = t.id ORDER BY y DESC NULLS LAST LIMIT 1",
            [Some(9), Some(7), Some(4), n],
        ),
        (
            "SELECT x FROM u WHERE u.k = t.id ORDER BY 1 / (x - 9) LIMIT 1",
            [Some(5), Some(7), Some(4), n],
        ),
        (
            "SELECT u.x FROM u WHERE u.k = t.id \
             AND u.x > (SELECT MIN(x) FROM u AS w WHERE w.k = u.k) ORDER BY u.x LIMIT 1",
            [Some(9), Some(7), n, n],
        ),
        (
            "SELECT x FROM (VALUES (1, 5), (1, 2), (2, 8)) AS v(k, x) \
             WHERE v.k = t.id ORDER BY x LIMIT 1",
            [Some(2), Some(8), n, n],
        ),
    ] {
        let sql = scalar(block);
        assert_eq!(prepared_line(&db, &sql), "Prepared: yes", "{sql}");
        let runs = prepared_scalar_runs();
        assert_eq!(column(&db, &sql, 1, ()), want, "{sql}");
        // The nested MIN runs for each of the eight candidates too
        let per_call = if block.contains("AS w") { 12 } else { 4 };
        assert_eq!(
            prepared_scalar_runs() - runs,
            per_call,
            "{sql} runs once per row"
        );
    }
    let once = scalar("SELECT x FROM u WHERE u.k = 1 ORDER BY x DESC LIMIT 1");
    let runs = prepared_scalar_runs();
    assert_eq!(column(&db, &once, 1, ()), [n, n, n, n]);
    assert_eq!(
        prepared_scalar_runs() - runs,
        1,
        "an uncorrelated block runs once"
    );
    let params = scalar("SELECT x FROM u WHERE u.k = t.id ORDER BY x LIMIT $1 OFFSET $2");
    assert_eq!(
        column(&db, &params, 1, (1, 1)),
        [Some(9), Some(7), Some(4), n],
        "LIMIT and OFFSET as parameters"
    );
    let ordered = "SELECT id FROM t \
                   ORDER BY (SELECT x FROM u WHERE u.k = t.id ORDER BY x DESC NULLS LAST LIMIT 1), id";
    assert_eq!(prepared_line(&db, ordered), "Prepared: yes");
    assert_eq!(
        column(&db, ordered, 0, ()),
        [Some(3), Some(2), Some(1), Some(4)]
    );
}

#[test]
fn a_scalar_block_cut_to_more_than_one_row_or_by_a_bad_count_fails() {
    let _guard = serial();
    let db = setup("block_order_errors");
    for (block, want) in [
        (
            "SELECT x FROM u WHERE u.k = t.id ORDER BY x LIMIT 2",
            "scalar subquery returned more than one row",
        ),
        (
            "SELECT x FROM u WHERE u.k = 2 ORDER BY x LIMIT 2",
            "scalar subquery returned more than one row",
        ),
        (
            "SELECT x FROM u WHERE u.k = t.id ORDER BY x LIMIT -1",
            "LIMIT must be non-negative, got -1",
        ),
        (
            "SELECT x FROM u WHERE u.k = t.id ORDER BY x LIMIT 1 OFFSET -1",
            "OFFSET must be non-negative, got -1",
        ),
    ] {
        let sql = scalar(block);
        assert_eq!(prepared_line(&db, &sql), "Prepared: yes", "{sql}");
        let err = error(&db, &sql);
        assert!(err.contains(want), "{sql}: {err}");
    }
}

#[test]
fn exists_and_member_blocks_answer_from_the_rows_kept() {
    let _guard = serial();
    let db = setup("block_order_members");
    for (sql, want) in [
        (
            "SELECT id FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.k = t.id LIMIT 0) ORDER BY id",
            &[][..],
        ),
        (
            "SELECT id FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.k = t.id LIMIT 1 OFFSET 2) \
             ORDER BY id",
            &[1, 3],
        ),
        (
            "SELECT id FROM t WHERE NOT EXISTS (SELECT 1 FROM u WHERE u.k = t.id OFFSET 2) \
             ORDER BY id",
            &[2, 4],
        ),
        (
            "SELECT id FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.k = t.id ORDER BY x LIMIT 1) \
             ORDER BY id",
            &[1, 2, 3],
        ),
        (
            "SELECT id FROM t WHERE a / 10 IN (SELECT k FROM u ORDER BY x DESC LIMIT 2) ORDER BY id",
            &[1, 3],
        ),
        (
            "SELECT id FROM t WHERE a / 10 NOT IN (SELECT k FROM u ORDER BY x LIMIT 3) ORDER BY id",
            &[1],
        ),
        (
            "SELECT id FROM t WHERE a / 10 IN (SELECT k FROM u ORDER BY x NULLS FIRST, u.id LIMIT 2) \
             ORDER BY id",
            &[1, 3],
        ),
        (
            "SELECT id FROM t WHERE 5 IN (SELECT x FROM u WHERE u.k = t.id ORDER BY x LIMIT 1) \
             ORDER BY id",
            &[1],
        ),
        (
            "SELECT id FROM t WHERE 4 = ANY \
             (SELECT x FROM u WHERE u.k = t.id ORDER BY x DESC LIMIT 1 OFFSET 1) ORDER BY id",
            &[3],
        ),
        (
            "SELECT id FROM t WHERE a > ALL \
             (SELECT x FROM u WHERE u.k = t.id ORDER BY x DESC LIMIT 1) ORDER BY id",
            &[2, 4],
        ),
    ] {
        assert_eq!(prepared_line(&db, sql), "Prepared: yes", "{sql}");
        let want: Vec<_> = want.iter().map(|&id| Some(id)).collect();
        assert_eq!(column(&db, sql, 0, ()), want, "{sql}");
    }
    let sql = "SELECT id, EXISTS (SELECT 1 FROM u WHERE u.k = t.id LIMIT 1 OFFSET 1) FROM t \
               ORDER BY id";
    let probes = prepared_exists_counts().0;
    let found: Vec<bool> = db
        .query(sql, ())
        .unwrap()
        .map(|row| row.unwrap().get::<bool>(1).unwrap())
        .collect();
    assert_eq!(found, [true, true, true, false]);
    assert_eq!(prepared_exists_counts().0 - probes, 4, "one probe per row");
}

#[test]
fn a_cut_block_outside_the_family_says_why() {
    let _guard = serial();
    let db = setup("block_order_refused");
    // A grouped block with ORDER BY and LIMIT runs as a statement block
    let grouped = scalar("SELECT MAX(x) FROM u WHERE u.k = t.id ORDER BY 1 LIMIT 1");
    assert_eq!(prepared_line(&db, &grouped), "Prepared: yes", "{grouped}");
    let sql = scalar("SELECT x FROM u WHERE u.k = t.id ORDER BY 1 LIMIT 1");
    assert_eq!(prepared_line(&db, &sql), "Prepared: yes", "{sql}");
    // A count reads no column: the block's own run says so
    let sql = scalar("SELECT x FROM u WHERE u.k = t.id ORDER BY x LIMIT t.a");
    assert_eq!(prepared_line(&db, &sql), "Prepared: yes", "{sql}");
    assert!(error(&db, &sql).contains("Column 't.a' not found"), "{sql}");
}

#[test]
fn an_order_by_name_binds_as_the_general_path_binds_it() {
    let _guard = serial();
    let db = setup("block_order_binding");
    let n = None;
    for (block, want) in [
        // A bare alias sorts by the SELECT item, over the column it shadows
        (
            "SELECT -u.id AS id FROM u WHERE u.k = t.id ORDER BY id LIMIT 1",
            [Some(-3), Some(-5), Some(-8), n],
        ),
        // Inside an expression the column comes first
        (
            "SELECT -u.id AS id FROM u WHERE u.k = t.id ORDER BY id + 0 LIMIT 1",
            [Some(-1), Some(-4), Some(-6), n],
        ),
        (
            "SELECT -u.x AS k FROM u WHERE u.k = t.id ORDER BY k LIMIT 1",
            [Some(-9), Some(-7), Some(-4), n],
        ),
        (
            "SELECT -u.x AS y FROM u WHERE u.k = t.id ORDER BY -y LIMIT 1",
            [Some(-5), Some(-3), Some(-4), n],
        ),
        (
            "SELECT x * 2 FROM u WHERE u.k = t.id ORDER BY x * 2 DESC LIMIT 1",
            [n, Some(14), n, n],
        ),
    ] {
        let sql = scalar(block);
        assert_eq!(prepared_line(&db, &sql), "Prepared: yes", "{sql}");
        assert_eq!(column(&db, &sql, 1, ()), want, "{sql}");
    }
    let member = "SELECT id FROM t \
                  WHERE -5 IN (SELECT -u.id AS id FROM u WHERE u.k = t.id ORDER BY id LIMIT 1)";
    assert_eq!(column(&db, member, 0, ()), [Some(2)]);
    db.execute(
        "CREATE TABLE w (id INTEGER PRIMARY KEY, x INTEGER, \"w.x\" INTEGER)",
        (),
    )
    .unwrap();
    db.execute("INSERT INTO w VALUES (1, 10, 20), (2, 20, 10)", ())
        .unwrap();
    // The item as written is matched before its alias, which here names
    // the enclosing column too, is read inside the key
    let sql = "SELECT (SELECT ABS(u.x - a) AS a FROM u WHERE u.k = 1 \
               ORDER BY ABS(u.x - a) LIMIT 1) FROM t WHERE t.id = 1";
    assert_eq!(prepared_line(&db, sql), "Prepared: yes");
    assert_eq!(column(&db, sql, 0, ()), [Some(1)]);
    // A column named w.x is not the item w.x, though the two read alike
    for (key, want) in [("\"w.x\", x", 20), ("w.x", 10)] {
        let sql =
            format!("SELECT (SELECT w.x FROM w ORDER BY {key} LIMIT 1) FROM t WHERE t.id = 1");
        assert_eq!(prepared_line(&db, &sql), "Prepared: yes", "{sql}");
        assert_eq!(column(&db, &sql, 0, ()), [Some(want)], "{sql}");
    }
}

#[test]
fn a_key_that_is_the_select_item_answers_with_the_value_it_sorted() {
    let _guard = serial();
    let db = setup("block_order_item_value");
    let sql = "SELECT (SELECT RANDOM() AS r FROM u ORDER BY r LIMIT 1) FROM t";
    assert_eq!(prepared_line(&db, sql), "Prepared: yes");
    let draws = random_draws();
    let found = db.query(sql, ()).unwrap().collect::<Result<Vec<_>, _>>();
    assert_eq!(found.unwrap().len(), 4);
    assert_eq!(
        random_draws() - draws,
        8,
        "one run, one draw per inner row and none for the answer"
    );
    // The item's computation over the same columns, however they are spelled
    for key in ["RANDOM() + x", "RANDOM() + \"x\"", "random() + U.X"] {
        let sql = format!("SELECT (SELECT RANDOM() + x AS r FROM u ORDER BY {key} LIMIT 1) FROM t");
        assert_eq!(prepared_line(&db, &sql), "Prepared: yes", "{sql}");
        let draws = random_draws();
        let found = db.query(&sql, ()).unwrap().collect::<Result<Vec<_>, _>>();
        assert_eq!(found.unwrap().len(), 4);
        assert_eq!(
            random_draws() - draws,
            8,
            "{sql} sorts by the value it answers"
        );
    }
    // A key computed from a volatile alias runs as a statement block
    let statement = "SELECT (SELECT RANDOM() AS r FROM u ORDER BY r + 0 LIMIT 1) FROM t";
    assert_eq!(prepared_line(&db, statement), "Prepared: yes");
    let found = db
        .query(statement, ())
        .unwrap()
        .collect::<Result<Vec<_>, _>>();
    assert_eq!(found.unwrap().len(), 4);
}

#[test]
fn a_row_block_binds_its_order_by_names_as_a_value_block_does() {
    let _guard = serial();
    let db = setup("block_order_row_binding");
    for (item, key) in [
        ("-u.id AS id", "id"),
        ("-u.id AS id", "id + 0"),
        ("-u.x AS k", "k"),
        ("-u.x AS y", "-y"),
        ("x * 2", "x * 2 DESC"),
    ] {
        let value = format!("(SELECT {item} FROM u WHERE u.k = t.id ORDER BY {key} LIMIT 1)");
        for (row, block) in [
            (format!("({value}, 0)"), format!("{item}, 0")),
            (format!("(0, {value})"), format!("0, {item}")),
        ] {
            let block = format!("SELECT {block} FROM u WHERE u.k = t.id ORDER BY {key} LIMIT 1");
            for (sql, want) in [
                (
                    format!("SELECT id FROM t WHERE {row} IS NOT DISTINCT FROM ({block})"),
                    vec![Some(1), Some(2), Some(3)],
                ),
                (
                    format!("SELECT id FROM t WHERE {row} IN ({block})"),
                    column(
                        &db,
                        &format!("SELECT id FROM t WHERE {value} IS NOT NULL"),
                        0,
                        (),
                    ),
                ),
            ] {
                assert_eq!(prepared_line(&db, &sql), "Prepared: yes", "{sql}");
                assert_eq!(column(&db, &sql, 0, ()), want, "{sql}");
            }
        }
    }
}

#[test]
fn a_row_block_key_that_is_a_value_answers_with_the_value_it_sorted() {
    let _guard = serial();
    let db = setup("block_order_row_value");
    for sql in [
        "SELECT (0.5, 0) < (SELECT RANDOM() AS r, 0 FROM u ORDER BY r LIMIT 1) FROM t",
        "SELECT (0.5, 0) > ANY (SELECT 0 + RANDOM(), 0 FROM u ORDER BY 0 + RANDOM() LIMIT 1) \
         FROM t",
        "SELECT (0, 1) IN (SELECT ROUND(RANDOM()) AS r, id FROM u ORDER BY r, r, id LIMIT 1) \
         FROM t",
        "SELECT (0, 1) IN (SELECT 0 + RANDOM(), id FROM u \
         ORDER BY 0 + RANDOM(), 0 + RANDOM() DESC, id LIMIT 1) FROM t",
    ] {
        assert_eq!(prepared_line(&db, sql), "Prepared: yes", "{sql}");
        let draws = random_draws();
        let found = db.query(sql, ()).unwrap().collect::<Result<Vec<_>, _>>();
        assert_eq!(found.unwrap().len(), 4);
        assert_eq!(
            random_draws() - draws,
            8,
            "{sql}: one run, one draw per inner row and none for the answer"
        );
    }
    // A key computed from a volatile alias runs as a statement block
    let statement =
        "SELECT (0.5, 0) < (SELECT RANDOM() AS r, 0 FROM u ORDER BY r + 0 LIMIT 1) FROM t";
    assert_eq!(prepared_line(&db, statement), "Prepared: yes");
    let found = db
        .query(statement, ())
        .unwrap()
        .collect::<Result<Vec<_>, _>>();
    assert_eq!(found.unwrap().len(), 4);
}

#[test]
fn an_exists_reads_no_row_past_the_first_its_offset_leaves() {
    let _guard = serial();
    let db = setup("block_order_exists_stops");
    // Rows past the second raise an error, which no answer reaches
    let fails = "CASE WHEN u.id > 2 THEN ABS('a') ELSE 1 END = 1";
    for tail in ["OFFSET 1", "LIMIT 5 OFFSET 1"] {
        let sql = format!("SELECT id FROM t WHERE EXISTS (SELECT 1 FROM u WHERE {fails} {tail})");
        assert_eq!(prepared_line(&db, &sql), "Prepared: yes", "{sql}");
        assert_eq!(column(&db, &sql, 0, ()).len(), 4, "{sql}");
    }
    let sql = format!("SELECT id FROM t WHERE EXISTS (SELECT 1 FROM u WHERE {fails} OFFSET 2)");
    assert!(error(&db, &sql).contains("ABS"), "{sql}");
}

#[test]
fn a_deferred_nested_error_does_not_skip_the_cut_blocks_filter() {
    let _guard = serial();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, s TEXT)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1, 'bad')",
        "INSERT INTO u VALUES (1), (2)",
    ];
    for db in both("cut_checks_filter_with_deferred_error", &setup, &dir) {
        for inner_limit in ["LIMIT 0", "LIMIT 0 + 0", ""] {
            let nested = format!(
                "NOT EXISTS (SELECT 1 FROM u w WHERE w.id = CAST(t.s AS INTEGER) {inner_limit})"
            );
            let part = if inner_limit.is_empty() {
                format!("(v.id = 2 OR {nested})")
            } else {
                nested
            };
            let body = format!("SELECT v.id FROM u v WHERE v.id = 2 AND {part} ORDER BY v.id");
            let sql = format!("SELECT ({body} LIMIT 1) FROM t");
            assert_eq!(column(&db, &sql, 0, ()), [Some(2)], "{sql}");
            for (sql, want) in [
                (format!("SELECT EXISTS ({body} OFFSET 1) FROM t"), false),
                (format!("SELECT 2 IN ({body} LIMIT 1) FROM t"), true),
                (format!("SELECT 2 = ALL ({body} LIMIT 1) FROM t"), true),
            ] {
                assert_eq!(answer(&db, &sql, vec![]), Ok(vec![Some(want)]), "{sql}");
            }
        }
        let reached = "SELECT (SELECT v.id FROM u v WHERE v.id = 2 AND NOT EXISTS \
                       (SELECT 1 FROM u w WHERE w.id = CAST(t.s AS INTEGER)) LIMIT 1) FROM t";
        assert!(error(&db, reached).contains("bad"), "{reached}");
    }
}

#[test]
fn an_exists_shares_only_when_its_used_expressions_do_not_draw() {
    let _guard = serial();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE o (id INTEGER PRIMARY KEY)",
        "CREATE TABLE v (id INTEGER PRIMARY KEY)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY)",
        "INSERT INTO o VALUES (1), (2)",
        "INSERT INTO v VALUES (1), (2), (3)",
        "INSERT INTO u VALUES (10), (11)",
    ];
    for db in both("exists_shares_when_draw_is_unused", &setup, &dir) {
        for (item, condition, order, probes, draws) in [
            ("RANDOM()", "", "", 2, 0),
            ("1", "", " ORDER BY RANDOM()", 2, 0),
            ("RANDOM() AS r", "r < 2 AND ", "", 6, 12),
        ] {
            for limit in ["", " LIMIT 1"] {
                let sql = format!(
                    "SELECT (SELECT COUNT(*) FROM v WHERE EXISTS \
                     (SELECT {item} FROM u WHERE {condition}u.id + 0 < o.id{order}{limit})) \
                     FROM o ORDER BY o.id"
                );
                let before = (prepared_exists_counts().0, random_draws());
                assert_eq!(column(&db, &sql, 0, ()), [Some(0), Some(0)], "{sql}");
                assert_eq!(prepared_exists_counts().0 - before.0, probes, "{sql}");
                assert_eq!(random_draws() - before.1, draws, "{sql}");
            }
        }
        for (block, wanted, draws) in [
            (
                "SELECT RANDOM() AS r FROM u WHERE u.id + 0 > o.id GROUP BY r",
                3,
                12,
            ),
            (
                "SELECT COUNT(RANDOM()) AS r FROM u WHERE u.id + 0 > o.id HAVING r < 0",
                0,
                12,
            ),
        ] {
            let sql = format!("SELECT (SELECT COUNT(*) FROM v WHERE EXISTS ({block})) FROM o");
            let before = random_draws();
            assert_eq!(column(&db, &sql, 0, ()), [Some(wanted); 2], "{sql}");
            assert_eq!(random_draws() - before, draws, "{sql}");
        }
        for (item, limit, probes) in [
            ("DISTINCT ON (RANDOM()) 1", "", 2),
            ("DISTINCT ON (r) RANDOM() AS r", "", 2),
            ("DISTINCT ON (RANDOM()) 1", " LIMIT 1", 6),
        ] {
            let sql = format!(
                "SELECT (SELECT COUNT(*) FROM v WHERE EXISTS \
                 (SELECT {item} FROM u WHERE u.id + 0 < o.id{limit})) FROM o"
            );
            let before = (prepared_exists_counts().0, random_draws());
            assert_eq!(column(&db, &sql, 0, ()), [Some(0), Some(0)], "{sql}");
            assert_eq!(prepared_exists_counts().0 - before.0, probes, "{sql}");
            assert_eq!(random_draws() - before.1, 0, "{sql}");
        }
        // A table function's arguments are evaluated once for the statement
        let drawn = "generate_series(10, 11 + CAST(RANDOM() * 0 AS INTEGER)) s \
                     WHERE s.value + 0 < o.id";
        for (source, probes, draws) in [
            (drawn, 2, 1),
            ("json_each('[1, 2]') s WHERE s.key + 10 < o.id", 2, 0),
            (
                "generate_series(10, 11) s WHERE s.value + 0 < o.id + RANDOM()",
                6,
                12,
            ),
        ] {
            for limit in ["", " LIMIT 1"] {
                let sql = format!(
                    "SELECT (SELECT COUNT(*) FROM v WHERE EXISTS \
                     (SELECT 1 FROM {source}{limit})) FROM o"
                );
                let before = (prepared_exists_counts().0, random_draws());
                assert_eq!(column(&db, &sql, 0, ()), [Some(0), Some(0)], "{sql}");
                assert_eq!(prepared_exists_counts().0 - before.0, probes, "{sql}");
                assert_eq!(random_draws() - before.1, draws, "{sql}");
            }
        }
    }
}

#[test]
fn a_block_shares_its_answer_unless_what_a_call_computes_draws() {
    let _guard = serial();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE o (id INTEGER PRIMARY KEY)",
        "CREATE TABLE v (id INTEGER PRIMARY KEY)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY)",
        "INSERT INTO o VALUES (1), (2)",
        "INSERT INTO v VALUES (1), (2), (3)",
        "INSERT INTO u VALUES (10), (11)",
    ];
    let shared = "once per row of 1";
    let nested =
        |block: &str| format!("EXISTS (SELECT 1 FROM u WHERE u.id + 0 > o.id AND {block})");
    let one = "FROM u WHERE u.id - 9 = o.id";
    let all = "FROM u WHERE u.id + 0 > o.id";
    let zero = "CAST(RANDOM() * 0 AS INTEGER)";
    let series = format!("generate_series(10, 11 + {zero}) s");
    let cases = [
        // What draws is not computed
        (
            format!("EXISTS (SELECT DISTINCT ON (RANDOM()) 1 {all})"),
            shared,
            0,
        ),
        (
            format!("(SELECT u.id {one} ORDER BY RANDOM()) > 0"),
            shared,
            0,
        ),
        (
            format!("o.id + 9 IN (SELECT u.id {one} ORDER BY RANDOM())"),
            shared,
            0,
        ),
        (
            nested("EXISTS (SELECT RANDOM() FROM u w WHERE w.id >= u.id)"),
            shared,
            0,
        ),
        (
            nested("EXISTS (SELECT DISTINCT ON (RANDOM()) 1 FROM u w WHERE w.id >= u.id)"),
            shared,
            0,
        ),
        (
            nested("(SELECT w.id FROM u w WHERE w.id = u.id ORDER BY RANDOM()) > 0"),
            shared,
            0,
        ),
        // It is computed once for the statement
        (
            nested("EXISTS (SELECT 1 FROM u w WHERE RANDOM() < 2)"),
            shared,
            1,
        ),
        (
            "EXISTS (SELECT 1 FROM (SELECT RANDOM() AS r FROM u) d WHERE d.r < o.id + 1)".into(),
            shared,
            2,
        ),
        (
            "EXISTS (SELECT 1 FROM (VALUES (RANDOM())) AS d (r) WHERE d.r < o.id + 1)".into(),
            shared,
            1,
        ),
        (
            format!("(SELECT s.value FROM {series} WHERE s.value - 9 = o.id) > 0"),
            shared,
            1,
        ),
        (
            format!("o.id + 9 IN (SELECT s.value FROM {series} WHERE s.value + 0 > o.id)"),
            shared,
            1,
        ),
        (
            format!("(SELECT COUNT(*) FROM {series} WHERE s.value + 0 > o.id) > 0"),
            shared,
            1,
        ),
        (
            nested(&format!(
                "EXISTS (SELECT 1 FROM {series} WHERE s.value + 0 >= u.id)"
            )),
            shared,
            1,
        ),
        // A table function of the row draws nothing of its own
        (
            nested("EXISTS (SELECT 1 FROM json_each('[' || u.id || ']') s)"),
            shared,
            0,
        ),
        // It is computed for each call
        (
            format!("EXISTS (SELECT 1 FROM generate_series(1, o.id + 1 + {zero}) s)"),
            "over a statement, per call",
            6,
        ),
        (
            nested(&format!(
                "EXISTS (SELECT 1 FROM generate_series(1, u.id + {zero}) s)"
            )),
            "per call",
            6,
        ),
        (
            format!("EXISTS (SELECT DISTINCT ON (RANDOM()) 1 {all} OFFSET 1)"),
            "per call",
            12,
        ),
        // A bare alias key under a cut runs as a statement block, which stops
        // at the row that answers
        (
            format!("EXISTS (SELECT DISTINCT ON (r) RANDOM() AS r {all} LIMIT 1)"),
            "over a statement, per call",
            6,
        ),
        (
            format!("EXISTS (SELECT DISTINCT ON (r) RANDOM() AS r {all} LIMIT 1 OFFSET 1)"),
            "over a statement, per call",
            12,
        ),
        (
            format!("(SELECT u.id {all} ORDER BY RANDOM() LIMIT 1) > 0"),
            "per call",
            12,
        ),
        (
            format!("(SELECT DISTINCT ON (RANDOM()) u.id {one}) > 0"),
            "per call",
            6,
        ),
        (
            nested("EXISTS (SELECT 1 FROM u w WHERE w.id >= u.id AND RANDOM() < 2)"),
            "per call",
            6,
        ),
        (
            nested("(SELECT w.id FROM u w WHERE w.id = u.id ORDER BY RANDOM() LIMIT 1) > 0"),
            "per call",
            6,
        ),
    ];
    for db in both("block_shares_unless_it_draws", &setup, &dir) {
        for (block, runs, draws) in &cases {
            let sql = format!("SELECT (SELECT COUNT(*) FROM v WHERE {block}) FROM o");
            let plan = db.query(&format!("EXPLAIN {sql}"), ()).unwrap();
            let line = plan
                .map(|row| row.unwrap().get::<String>(0).unwrap())
                .find(|line| line.trim_start().starts_with("2: "));
            assert!(
                line.as_ref().is_some_and(|line| line.contains(runs)),
                "{sql}: {line:?}"
            );
            let before = random_draws();
            assert_eq!(column(&db, &sql, 0, ()), [Some(3), Some(3)], "{sql}");
            assert_eq!(random_draws() - before, *draws, "{sql}");
        }
    }
}

#[test]
fn an_exists_reads_the_outer_row_only_through_what_its_run_computes() {
    let _guard = serial();
    let _counter = counter();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY)",
        "CREATE TABLE v (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1), (2)",
        "INSERT INTO u VALUES (1)",
        "INSERT INTO v VALUES (1)",
    ];
    for db in both("exists_reads_what_it_runs", &setup, &dir) {
        for limit in ["1", "0 + 1", "(SELECT 1)"] {
            let r = "(SELECT RANDOM()) AS r";
            let once = "WHERE NEXT_COUNT() = 1";
            let joined = "FROM u JOIN v w ON w.id = u.id";
            let blocks = [
                // Only the ORDER BY it drops reads t
                format!("SELECT {r} FROM u {once} ORDER BY r + t.id LIMIT {limit}"),
                format!("SELECT {r} {joined} {once} ORDER BY r + t.id LIMIT {limit}"),
                // Only an item it does not compute reads t
                format!("SELECT DISTINCT ON (r) {r}, t.id FROM u {once} LIMIT {limit}"),
                // A nested block reads t through its parent
                format!(
                    "SELECT 1 FROM v WHERE EXISTS \
                     (SELECT {r} FROM u {once} ORDER BY r + t.id LIMIT {limit})"
                ),
            ];
            for block in blocks {
                let sql = format!("SELECT t.id FROM t WHERE EXISTS ({block}) ORDER BY t.id");
                let (rows, calls) = counted(&db, &sql, vec![]);
                assert_eq!(rows.unwrap(), [Some(1), Some(2)], "{sql}");
                assert_eq!(calls, 1, "{sql}");
            }
            // A run that reads t runs for each row
            for block in [
                format!("SELECT {r} FROM u WHERE u.id + 1 = t.id ORDER BY r LIMIT {limit}"),
                format!("SELECT {r} FROM u {once} AND t.id > 0 ORDER BY r LIMIT {limit}"),
            ] {
                let sql = format!("SELECT t.id FROM t WHERE EXISTS ({block}) ORDER BY t.id");
                let (rows, calls) = counted(&db, &sql, vec![]);
                let (wanted, calls_wanted) = match block.contains("NEXT_COUNT") {
                    true => (vec![Some(1)], 2),
                    false => (vec![Some(2)], 0),
                };
                assert_eq!(rows.unwrap(), wanted, "{sql}");
                assert_eq!(calls, calls_wanted, "{sql}");
            }
            // A name nothing binds fails though the run drops it
            for block in [
                format!("SELECT {r} FROM u ORDER BY r + missing LIMIT {limit}"),
                format!("SELECT {r} {joined} ORDER BY r + missing LIMIT {limit}"),
                format!("SELECT DISTINCT ON (r) {r}, missing FROM u LIMIT {limit}"),
            ] {
                let sql = format!("SELECT t.id FROM t WHERE EXISTS ({block})");
                let error = counted(&db, &sql, vec![]).0.unwrap_err().to_string();
                assert!(error.contains("missing"), "{sql}: {error}");
            }
        }
    }
}

#[test]
fn an_exists_without_counts_binds_its_distinct_keys_without_running_them() {
    let _guard = serial();
    let _counter = counter();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, s TEXT)",
        "INSERT INTO t SELECT value FROM generate_series(1, 60)",
        "INSERT INTO u VALUES (10, 'bad')",
    ];
    for db in both("exists_without_counts_distinct_keys", &setup, &dir) {
        for (keys, item) in [
            ("r", "(SELECT RANDOM() * 0 + t.id)"),
            ("r + 0", "(SELECT RANDOM() * 0 + t.id)"),
            ("CAST(r AS INTEGER)", "(SELECT RANDOM() * 0 + t.id)"),
            ("r, t.id", "(SELECT u.id + CAST(RANDOM() * 0 AS INTEGER))"),
        ] {
            let sql = format!(
                "SELECT COUNT(*) FROM t WHERE EXISTS (SELECT DISTINCT ON ({keys}) {item} AS r \
                 FROM u WHERE NEXT_COUNT() = 1)"
            );
            let (rows, calls) = counted(&db, &sql, vec![]);
            assert_eq!(rows.unwrap(), [Some(60)], "{sql}");
            assert_eq!(calls, 1, "{sql}");
        }
        let block = "SELECT DISTINCT ON (CAST(s || r AS INTEGER)) (SELECT RANDOM()) AS r FROM u";
        assert_eq!(
            answer(&db, &format!("SELECT EXISTS ({block})"), vec![]),
            Ok(vec![Some(true)])
        );
        for sql in [
            format!("SELECT EXISTS ({block} LIMIT 1)"),
            format!("SELECT EXISTS ({block} OFFSET 1)"),
            format!("SELECT ({block})"),
            format!("SELECT 1 IN ({block})"),
            format!("SELECT 1 = ANY ({block})"),
            format!("SELECT 1 = ALL ({block})"),
        ] {
            assert!(error(&db, &sql).contains("cannot cast TEXT 'bad"), "{sql}");
        }
        let sql = "SELECT EXISTS (SELECT DISTINCT ON (r + missing) (SELECT RANDOM()) AS r FROM u)";
        assert!(error(&db, sql).contains("column 'missing' not found"));
        for (key, alias) in [("r", "r"), ("r + 0", "r"), ("value", "value")] {
            let sql = format!(
                "SELECT COUNT(*) FROM t WHERE EXISTS (SELECT DISTINCT ON ({key}) RANDOM() AS {alias} \
                 FROM generate_series(1, 10000001) s WHERE s.value = t.id)"
            );
            assert_eq!(column(&db, &sql, 0, ()), [Some(60)], "{sql}");
        }
        let sql = "SELECT EXISTS (SELECT DISTINCT ON (CAST(r || 'bad' AS INTEGER)) \
                   (SELECT RANDOM()) AS r FROM generate_series(1, 2))";
        assert_eq!(answer(&db, sql, vec![]), Ok(vec![Some(true)]));
    }
}

#[test]
fn an_exists_distinct_on_key_over_a_drawing_item_draws_for_each_call() {
    let _guard = serial();
    let _counter = counter();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE o (id INTEGER PRIMARY KEY)",
        "CREATE TABLE v (id INTEGER PRIMARY KEY)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY)",
        "INSERT INTO o VALUES (1)",
        "INSERT INTO v VALUES (1), (2)",
        "INSERT INTO u VALUES (10), (11)",
    ];
    for db in both("exists_distinct_on_draws", &setup, &dir) {
        // The first call sees TRUE twice, the second TRUE then FALSE
        for key in ["r", "r IS TRUE"] {
            let sql = format!(
                "SELECT (SELECT COUNT(*) FROM v WHERE EXISTS \
                 (SELECT DISTINCT ON ({key}) (SELECT NEXT_COUNT() <= 3 WHERE u.id + 0 > 0) AS r \
                 FROM u WHERE u.id + 0 > o.id OFFSET 1)) FROM o"
            );
            let (rows, calls) = counted(&db, &sql, vec![]);
            assert_eq!(rows.unwrap(), [Some(1)], "{sql}");
            assert_eq!(calls, 4, "{sql}");
        }
    }
}

#[test]
fn distinct_on_keys_over_one_drawing_item_read_one_draw_of_a_row() {
    let _guard = serial();
    let _counter = counter();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE o (id INTEGER PRIMARY KEY)",
        "CREATE TABLE v (id INTEGER PRIMARY KEY)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY)",
        "INSERT INTO o VALUES (1)",
        "INSERT INTO v VALUES (1), (2)",
        "INSERT INTO u VALUES (10), (11)",
    ];
    let one = || vec![Value::Integer(1)];
    for db in both("distinct_on_one_draw", &setup, &dir) {
        // Each row draws once, so both keys read TRUE and its one group is
        // skipped: drawn per key, the second call's keys differ. A block
        // reading only the enclosing row draws once per call
        for (item, draws) in [
            ("(SELECT NEXT_COUNT() <= 6 WHERE u.id + 0 > 0) AS r", 4),
            ("(SELECT NEXT_COUNT() <= 6 WHERE o.id + 0 > 0) AS r", 2),
            ("NEXT_COUNT() <= 6 AS r", 4),
        ] {
            for keys in ["r, r IS TRUE", "{at}, r IS TRUE", "r IS TRUE, r"] {
                for (offset, params) in [
                    ("1", vec![]),
                    ("$1", one()),
                    ("$1 + 0", one()),
                    ("(SELECT 1)", vec![]),
                ] {
                    let from = "FROM u WHERE u.id + 0 > o.id";
                    // A joined block computes its unused items, as it always has
                    let joined = "FROM u JOIN o w ON w.id + 0 > 0 WHERE u.id + 0 > o.id";
                    let bad = "CAST('bad' AS INTEGER) AS z";
                    let mut blocks = Vec::new();
                    for (from, before, after, order) in [
                        (from, "", "", ""),
                        (from, "z, ", "", ""),
                        (from, "", ", z", ""),
                        (from, "", "", " ORDER BY CAST('bad' AS INTEGER)"),
                        (joined, "", "", ""),
                        (joined, "", "", " ORDER BY CAST('bad' AS INTEGER)"),
                    ] {
                        let at = if before.is_empty() { "1" } else { "2" };
                        let keys = keys.replace("{at}", at);
                        let before = before.replace('z', bad);
                        let after = after.replace('z', bad);
                        blocks.push(format!(
                            "EXISTS (SELECT DISTINCT ON ({keys}) {before}{item}{after} \
                             {from}{order} OFFSET {offset})"
                        ));
                    }
                    for from in [from, joined] {
                        let keys = keys.replace("{at}", "1");
                        blocks.push(format!(
                            "(SELECT DISTINCT ON ({keys}) {item} {from} OFFSET {offset}) \
                             IS NOT NULL"
                        ));
                    }
                    for block in blocks {
                        let sql = format!("SELECT (SELECT COUNT(*) FROM v WHERE {block}) FROM o");
                        let (rows, calls) = counted(&db, &sql, params.clone());
                        assert_eq!(rows.unwrap(), [Some(0)], "{sql}");
                        assert_eq!(calls, draws, "{sql}");
                    }
                }
            }
        }
        let block = |item: &str, order: &str| {
            format!(
                "SELECT (SELECT COUNT(*) FROM v WHERE EXISTS (SELECT DISTINCT ON (r, r IS NULL) \
                 {item} FROM u WHERE u.id + 0 > o.id{order} OFFSET 1)) FROM o"
            )
        };
        for (sql, wanted) in [
            (
                block("CAST('bad' AS INTEGER) + NEXT_COUNT() AS r", ""),
                "bad",
            ),
            (block("NEXT_COUNT() AS r, missing AS z", ""), "missing"),
            (block("NEXT_COUNT() AS r", " ORDER BY missing"), "missing"),
        ] {
            let error = counted(&db, &sql, vec![]).0.unwrap_err().to_string();
            assert!(error.contains(wanted), "{sql}: {error}");
        }
        // Of two items with one alias, a bare key reads the first, any other
        // key the last; the one no key reads is not computed
        for block in [
            "SELECT DISTINCT ON (r, r) RANDOM() < 2 AS r, CAST('bad' AS INTEGER) AS r",
            "SELECT DISTINCT ON (r IS TRUE) CAST('bad' AS INTEGER) AS r, RANDOM() < 2 AS r",
        ] {
            let sql = format!("SELECT EXISTS ({block} FROM u OFFSET 1) FROM o");
            assert_eq!(answer(&db, &sql, vec![]), Ok(vec![Some(false)]), "{sql}");
        }
    }
}

#[test]
fn an_exists_distinct_key_keeps_the_alias_bound_inside_its_subquery() {
    let _guard = serial();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE o (id INTEGER PRIMARY KEY)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY)",
        "CREATE TABLE shadow (r INTEGER PRIMARY KEY)",
        "INSERT INTO o VALUES (1)",
        "INSERT INTO u VALUES (10), (11)",
        "INSERT INTO shadow VALUES (1)",
    ];
    for db in both("distinct_subquery_alias", &setup, &dir) {
        for (offset, params) in [
            ("1", vec![]),
            ("$1", vec![Value::Integer(1)]),
            ("$1 + 0", vec![Value::Integer(1)]),
        ] {
            for (keys, item, source, expected) in [
                ("r, (SELECT r)", "u.id AS r", "u", true),
                ("r, (SELECT (SELECT r))", "u.id AS r", "u", true),
                (
                    "r, (SELECT r FROM shadow)",
                    "CAST('bad' AS INTEGER) AS r",
                    "u",
                    false,
                ),
                (
                    "r, (SELECT r)",
                    "CAST('bad' AS INTEGER) AS r",
                    "(SELECT id, 1 AS r FROM u) u",
                    false,
                ),
            ] {
                let sql = format!(
                    "SELECT EXISTS (SELECT DISTINCT ON ({keys}) RANDOM() < 2 AS r, {item} \
                     FROM {source} OFFSET {offset}) FROM o"
                );
                assert_eq!(
                    answer(&db, &sql, params.clone()),
                    Ok(vec![Some(expected)]),
                    "{sql}"
                );
            }
            for clause in ["WHERE (SELECT z) = 1", "ORDER BY (SELECT z)"] {
                let sql = format!(
                    "SELECT EXISTS (SELECT DISTINCT ON (r, (SELECT 1)) RANDOM() < 2 AS r, \
                     CAST('bad' AS INTEGER) AS z FROM u {clause} OFFSET {offset}) FROM o"
                );
                let error = answer(&db, &sql, params.clone()).unwrap_err();
                assert!(error.contains("column 'z' not found"), "{sql}: {error}");
            }
            let sql = format!(
                "SELECT EXISTS (SELECT DISTINCT ON (r, (SELECT r)) 1 AS r, u.id AS r \
                 FROM u OFFSET {offset}) FROM o"
            );
            let error = answer(&db, &sql, params).unwrap_err();
            assert!(error.contains("column 'r' not found"), "{sql}: {error}");
        }
    }
}

#[test]
fn an_exists_star_of_an_enclosing_table_binds_at_any_depth() {
    let _guard = serial();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER, b INTEGER)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1, 2, 3), (2, 4, 6)",
        "INSERT INTO u VALUES (1), (2)",
    ];
    let nested = "EXISTS (SELECT t.* FROM u v)";
    for db in both("exists_outer_star_depth", &setup, &dir) {
        for (block, wanted) in [
            (format!("SELECT {nested} FROM u"), true),
            (format!("SELECT {nested} FROM u LIMIT (SELECT 1)"), true),
            (format!("SELECT 1 FROM u WHERE {nested}"), true),
            (
                format!("SELECT 1 FROM u GROUP BY u.id HAVING {nested}"),
                true,
            ),
            (format!("SELECT 1 FROM u ORDER BY {nested} LIMIT 1"), true),
            (format!("SELECT DISTINCT {nested} FROM u LIMIT 1"), true),
            (
                format!("SELECT 1 FROM u CROSS JOIN u w WHERE {nested}"),
                true,
            ),
            (
                format!("SELECT 1 FROM (SELECT {nested} AS q FROM u) d"),
                true,
            ),
            ("SELECT t.* FROM u CROSS JOIN u w".into(), true),
            ("SELECT t.* FROM u LIMIT (SELECT 1)".into(), true),
            // The star is the same on each row of one run
            ("SELECT DISTINCT t.* FROM u OFFSET 1".into(), false),
            ("SELECT DISTINCT t.*, u.id FROM u OFFSET 1".into(), true),
            ("SELECT t.* FROM u ORDER BY 2 LIMIT 1".into(), true),
            // Its positions count the star's columns, not its FROM's
            ("SELECT t.* FROM u ORDER BY 3 LIMIT (SELECT 1)".into(), true),
            (
                "SELECT t.* FROM u CROSS JOIN u w ORDER BY 3 LIMIT 1".into(),
                true,
            ),
        ] {
            let sql = format!("SELECT EXISTS ({block}) FROM t");
            assert_eq!(
                answer(&db, &sql, vec![]),
                Ok(vec![Some(wanted); 2]),
                "{sql}"
            );
        }
        for (sql, name) in [
            (
                "SELECT EXISTS (SELECT t.* FROM u ORDER BY 4 LIMIT 1) FROM t",
                "4",
            ),
            (
                "SELECT EXISTS (SELECT t.* FROM u ORDER BY 4 LIMIT (SELECT 1)) FROM t",
                "4",
            ),
            (
                "SELECT EXISTS (SELECT t.* FROM u CROSS JOIN u w ORDER BY 4 LIMIT 1) FROM t",
                "4",
            ),
            (
                "SELECT EXISTS (SELECT 1 FROM u WHERE EXISTS (SELECT zz.* FROM u v)) FROM t",
                "zz",
            ),
            (
                "SELECT EXISTS (SELECT EXISTS (SELECT zz.* FROM u v) FROM u) FROM t",
                "zz",
            ),
            ("SELECT (SELECT t.* FROM u LIMIT 1) FROM t", "'t'"),
        ] {
            let found = answer(&db, sql, vec![]);
            assert!(
                matches!(&found, Err(message) if message.contains(name)),
                "{sql}: {found:?}"
            );
        }
    }
}

#[test]
fn a_join_filter_over_an_exists_star_stays_where_the_star_is_bound() {
    let _guard = serial();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE l (id INTEGER PRIMARY KEY, a INTEGER)",
        "CREATE TABLE r (id INTEGER PRIMARY KEY, b INTEGER)",
        "CREATE TABLE z (id INTEGER PRIMARY KEY)",
        "CREATE TABLE s (id INTEGER PRIMARY KEY)",
        "INSERT INTO l VALUES (1, 10), (2, 20), (3, 30)",
        "INSERT INTO r VALUES (1, 100), (2, 200)",
        "INSERT INTO z VALUES (1), (2), (3)",
        "INSERT INTO s VALUES (1)",
    ];
    let ids = |db: &Database, sql: &str| -> Result<Vec<i64>, String> {
        let rows = db.query(sql, ()).map_err(|e| e.to_string())?;
        rows.map(|row| row.and_then(|row| row.get::<i64>(0)))
            .collect::<Result<_, _>>()
            .map_err(|e| e.to_string())
    };
    let join = "l JOIN r ON l.id = r.id";
    let three = "l JOIN r ON l.id = r.id JOIN z ON z.id = l.id";
    for db in both("exists_star_join_side", &setup, &dir) {
        for tail in ["", " LIMIT 1", " LIMIT (SELECT 1)"] {
            let exists = |items: &str| format!("EXISTS (SELECT {items} FROM s{tail})");
            for (from, test, wanted) in [
                (join, exists("r.*"), vec![1, 2]),
                (join, exists("l.*"), vec![1, 2]),
                (join, exists("l.*, r.*"), vec![1, 2]),
                (join, exists("r.*, s.id"), vec![1, 2]),
                ("l LEFT JOIN r ON l.id = r.id", exists("r.*"), vec![1, 2, 3]),
                ("l LEFT JOIN r ON l.id = r.id", exists("l.*"), vec![1, 2, 3]),
                (three, exists("r.*"), vec![1, 2]),
                (three, exists("z.*"), vec![1, 2]),
                (three, exists("l.*, z.*"), vec![1, 2]),
                (
                    join,
                    format!("EXISTS (SELECT 1 FROM s WHERE {})", exists("r.*")),
                    vec![1, 2],
                ),
            ] {
                let sql = format!("SELECT l.id FROM {from} WHERE {test} ORDER BY l.id");
                assert_eq!(ids(&db, &sql), Ok(wanted), "{sql}");
            }
            let sql = format!("SELECT l.id FROM {join} WHERE {}", exists("q.*"));
            let found = ids(&db, &sql);
            assert!(
                matches!(&found, Err(message) if message.contains("'q'")),
                "{sql}: {found:?}"
            );
        }
    }
}

#[test]
fn a_grouped_exists_binds_the_names_of_its_items_nested_blocks() {
    let _guard = serial();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, x INTEGER)",
        "INSERT INTO t VALUES (1)",
        "INSERT INTO u VALUES (10, 1), (11, 2)",
    ];
    let missing = "EXISTS (SELECT 1 FROM u v WHERE v.missing = 1)";
    let reads_row = "EXISTS (SELECT 1 FROM u v WHERE v.id = u.x)";
    for db in both("grouped_exists_item_names", &setup, &dir) {
        for block in [
            format!("SELECT (SELECT {missing}) FROM u GROUP BY u.id"),
            format!("SELECT EXISTS (SELECT 1 FROM u w WHERE {missing}) FROM u GROUP BY u.id"),
            format!("SELECT {missing}, COUNT(*) FROM u"),
            format!("SELECT COUNT((SELECT {missing})) FROM u"),
            format!("SELECT (SELECT {missing}) FROM u GROUP BY (SELECT {missing})"),
        ] {
            let sql = format!("SELECT EXISTS ({block}) FROM t");
            let found = answer(&db, &sql, vec![]);
            assert!(
                matches!(&found, Err(message) if message.contains("missing")),
                "{sql}: {found:?}"
            );
        }
        // An aggregate's argument and a GROUP BY item read the rows
        for block in [
            format!("SELECT COUNT((SELECT {reads_row})) FROM u"),
            format!("SELECT (SELECT {reads_row}) FROM u GROUP BY (SELECT {reads_row})"),
            format!("SELECT (SELECT {reads_row}) FROM u GROUP BY u.x"),
        ] {
            let sql = format!("SELECT EXISTS ({block}) FROM t");
            assert_eq!(answer(&db, &sql, vec![]), Ok(vec![Some(true)]), "{sql}");
        }
    }
}

#[test]
fn an_exists_list_binds_names_without_compiling_nested_values() {
    let _guard = serial();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1, 2)",
        "INSERT INTO u VALUES (1)",
    ];
    for db in both("exists_list_names_only", &setup, &dir) {
        for (tail, params) in [
            ("", vec![]),
            ("LIMIT 1", vec![]),
            ("LIMIT $1", vec![Value::Integer(1)]),
            ("LIMIT $1 + 0", vec![Value::Integer(1)]),
            ("LIMIT (SELECT 1)", vec![]),
        ] {
            for item in ["(SELECT nosuchfn(u.id))", "(SELECT 1, 2)", "u.*"] {
                let sql = format!("SELECT EXISTS (SELECT {item} FROM u {tail}) FROM t");
                assert_eq!(
                    answer(&db, &sql, params.clone()),
                    Ok(vec![Some(true)]),
                    "{sql}"
                );
            }
            for (item, name) in [
                ("(SELECT u.missing)", "missing"),
                (
                    "(SELECT EXISTS (SELECT 1 FROM u v WHERE v.missing = 1))",
                    "missing",
                ),
                ("(SELECT 1 FROM nosuch)", "nosuch"),
                ("z.*", "'z'"),
            ] {
                let sql = format!("SELECT EXISTS (SELECT {item} FROM u {tail}) FROM t");
                let found = answer(&db, &sql, params.clone());
                assert!(
                    matches!(&found, Err(message) if message.contains(name)),
                    "{sql}: {found:?}"
                );
            }
        }
        for (tail, params, wanted) in [
            ("", vec![], true),
            ("LIMIT 0", vec![], false),
            ("LIMIT 1", vec![], true),
            ("ORDER BY 2 LIMIT 1", vec![], true),
            ("LIMIT $1", vec![Value::Integer(1)], true),
            ("LIMIT $1 + 0", vec![Value::Integer(0)], false),
        ] {
            let exists = format!("EXISTS (SELECT t.* FROM u {tail})");
            for sql in [
                format!("SELECT {exists} FROM t"),
                format!("SELECT (SELECT {exists} FROM u v LIMIT 1) FROM t"),
            ] {
                assert_eq!(
                    answer(&db, &sql, params.clone()),
                    Ok(vec![Some(wanted)]),
                    "{sql}"
                );
            }
        }
        let sql = "SELECT EXISTS (SELECT (SELECT $2) FROM u LIMIT $1) FROM t";
        assert!(answer(&db, sql, vec![Value::Integer(1)]).is_err());
        assert_eq!(
            answer(&db, sql, vec![Value::Integer(1), Value::Integer(42)]),
            Ok(vec![Some(true)])
        );
    }
}

#[test]
fn a_zero_limit_cut_skips_where_and_sort_for_every_count_spelling() {
    let _guard = serial();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, s TEXT)",
        "INSERT INTO t VALUES (1, 'bad')",
    ];
    for db in both("zero_limit_skips_filters_and_keys", &setup, &dir) {
        for (count, params) in [
            ("0", vec![]),
            ("$1", vec![Value::Integer(0)]),
            ("$1 + 0", vec![Value::Integer(0)]),
            ("(SELECT 0)", vec![]),
        ] {
            let query = |sql: &str| {
                db.query(sql, params.clone())
                    .and_then(|rows| rows.collect::<Result<Vec<_>, _>>())
            };
            // The block's own cut answers no row; a subquery count runs it
            // as a statement, which computes them
            for body in [
                "SELECT id FROM t WHERE id = CAST('bad' AS INTEGER) ORDER BY id",
                "SELECT id FROM t ORDER BY id = CAST('bad' AS INTEGER)",
                "SELECT id FROM t ORDER BY CAST(s AS INTEGER)",
                "SELECT id FROM t WHERE id = (SELECT CAST('bad' AS INTEGER)) ORDER BY id",
                "SELECT c FROM (VALUES (1)) x(c) WHERE c = CAST('bad' AS INTEGER) ORDER BY c",
                "SELECT c FROM (VALUES (1), (CAST('bad' AS INTEGER))) x(c)",
            ] {
                let sql = format!("SELECT ({body} LIMIT {count})");
                if count == "(SELECT 0)" {
                    assert!(
                        query(&sql).unwrap_err().to_string().contains("bad"),
                        "{sql}"
                    );
                } else {
                    assert_eq!(column(&db, &sql, 0, params.clone()), [None], "{sql}");
                }
            }
            // A block a statement runs computes them for every spelling
            for body in [
                "SELECT id FROM t ORDER BY (SELECT CAST('bad' AS INTEGER))",
                "SELECT t.id FROM t JOIN t u ON t.id = u.id WHERE CAST(t.s AS INTEGER) + u.id > 0 ORDER BY t.id",
                "SELECT t.id FROM t JOIN t u ON t.id = u.id ORDER BY CAST(t.s AS INTEGER)",
            ] {
                let sql = format!("SELECT ({body} LIMIT {count})");
                assert!(query(&sql).unwrap_err().to_string().contains("bad"), "{sql}");
            }
            let offset = format!("SELECT (SELECT id FROM t WHERE id = CAST('bad' AS INTEGER) LIMIT {count} OFFSET 1)");
            assert!(
                query(&offset).unwrap_err().to_string().contains("bad"),
                "{offset}"
            );
        }
        for sql in [
            "SELECT COUNT(*) FROM t WHERE CAST(s AS INTEGER) > 0 LIMIT 0",
            "SELECT id FROM t WHERE CAST(s AS INTEGER) > 0 UNION SELECT id FROM t LIMIT 0",
            "SELECT ROW_NUMBER() OVER () FROM t WHERE CAST(s AS INTEGER) > 0 LIMIT 0",
            "SELECT (SELECT CAST(s AS INTEGER) FROM t) FROM t LIMIT 0",
        ] {
            assert!(error(&db, sql).contains("bad"), "{sql}");
        }
    }
}

#[test]
fn a_count_reading_a_row_aggregate_or_window_still_fails() {
    let _guard = serial();
    let db = setup("block_count_is_statement_constant");
    for (sql, want) in [
        (
            "SELECT (SELECT id FROM u LIMIT id)",
            "Column 'id' not found",
        ),
        (
            "SELECT (SELECT id FROM u LIMIT t.id) FROM t",
            "Column 't.id' not found",
        ),
        (
            "SELECT (SELECT id FROM u LIMIT COUNT(*))",
            "COUNT is not allowed",
        ),
        (
            "SELECT (SELECT id FROM u LIMIT ROW_NUMBER() OVER ())",
            "ROW_NUMBER is allowed only",
        ),
    ] {
        let found = error(&db, sql);
        assert!(found.contains(want), "{sql}: {found}");
    }
}

#[test]
fn a_subquery_count_runs_its_block_as_a_statement() {
    let _guard = serial();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1), (2)",
        "INSERT INTO u VALUES (1), (2)",
    ];
    let series = "generate_series(1, 10000001)";
    for db in both("subquery_count_statement", &setup, &dir) {
        // The table function keeps the bound of its LIMIT
        let sql =
            format!("SELECT EXISTS (SELECT value FROM {series} ORDER BY value LIMIT (SELECT 1))");
        assert_eq!(answer(&db, &sql, vec![]), Ok(vec![Some(true)]), "{sql}");
        let sql = format!(
            "SELECT (SELECT value FROM {series} WHERE value = t.id LIMIT (SELECT 1)) FROM t ORDER BY id"
        );
        assert_eq!(column(&db, &sql, 0, ()), [Some(1), Some(2)], "{sql}");
        // An EXISTS still binds the SELECT list it does not compute
        let sql = "SELECT id FROM t WHERE EXISTS (SELECT u.missing FROM u LIMIT (SELECT 1))";
        let message = error(&db, sql);
        assert!(message.contains("missing"), "{sql}: {message}");
        // No row asked for, so no WHERE runs
        let sql = "SELECT (SELECT id FROM u WHERE id = CAST('bad' AS INTEGER) LIMIT (SELECT $1))";
        assert_eq!(column(&db, sql, 0, (0,)), [None], "{sql}");
    }
}

#[test]
fn a_table_function_block_generates_the_rows_its_limit_keeps() {
    let _guard = serial();
    let db = setup("block_order_function");
    let series = "generate_series(1, 10000001)";
    // A computed count, a volatile one too, keeps the rows generated bound
    let counts = [
        "LIMIT 1 OFFSET 2",
        "LIMIT 1 OFFSET 2 + 0",
        "LIMIT 1 + 0 OFFSET 2",
        "LIMIT 1 OFFSET CAST(RANDOM() * 0 AS INTEGER) + 2",
    ];
    for counts in counts {
        let sql = scalar(&format!("SELECT value FROM {series} {counts}"));
        assert_eq!(column(&db, &sql, 1, ()), [Some(3); 4], "{sql}");
    }
    for (sql, want) in [
        (
            scalar(&format!("SELECT value FROM {series} LIMIT 1 OFFSET 2")),
            [Some(3), Some(3), Some(3), Some(3)],
        ),
        (
            scalar(&format!("SELECT value + t.id FROM {series} LIMIT 1")),
            [Some(2), Some(3), Some(4), Some(5)],
        ),
    ] {
        assert_eq!(prepared_line(&db, &sql), "Prepared: yes", "{sql}");
        assert_eq!(column(&db, &sql, 1, ()), want, "{sql}");
    }
    let exists = format!("SELECT id FROM t WHERE EXISTS (SELECT value FROM {series} LIMIT 1)");
    assert_eq!(column(&db, &exists, 0, ()).len(), 4);
    let member = format!("SELECT id FROM t WHERE id + 2 IN (SELECT value FROM {series} LIMIT 3)");
    assert_eq!(column(&db, &member, 0, ()), [Some(1)]);
}

#[test]
fn a_table_function_cut_uses_its_counts_and_the_calls_range() {
    let _guard = serial();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, x INTEGER)",
        "INSERT INTO t VALUES (9999999, 9999999), (10000000, 10000000), (10000001, NULL)",
    ];
    let series = "generate_series(1, 10000001)";
    for db in both("cut_function_range", &setup, &dir) {
        for (count, params) in [
            ("1", vec![]),
            ("$1", vec![Value::Integer(1)]),
            ("$1 + 0", vec![Value::Integer(1)]),
            ("(SELECT 1)", vec![]),
        ] {
            let sql =
                format!("SELECT EXISTS (SELECT value FROM {series} ORDER BY value LIMIT {count})");
            assert_eq!(
                answer(&db, &sql, params.clone()),
                Ok(vec![Some(true)]),
                "{sql}"
            );
            for (filter, last) in [
                ("value = t.id", Some(10000001)),
                ("t.x <= s.value AND t.x IS NOT NULL", None),
                ("s.value BETWEEN t.x AND t.x + 1 AND t.x IS NOT NULL", None),
            ] {
                let sql = format!("SELECT (SELECT value FROM {series} s WHERE {filter} LIMIT {count}) FROM t ORDER BY id");
                assert_eq!(
                    column(&db, &sql, 0, params.clone()),
                    [Some(9999999), Some(10000000), last],
                    "{sql}"
                );
            }
            let sql = format!("SELECT x IN (SELECT value FROM {series} WHERE value = t.x AND t.x IS NOT NULL LIMIT {count}) FROM t ORDER BY id");
            assert_eq!(
                answer(&db, &sql, params.clone()),
                Ok(vec![Some(true), Some(true), Some(false)]),
                "{sql}"
            );
            let sql = format!(
                "SELECT EXISTS (SELECT value FROM {series} WHERE value % 7 = 3 LIMIT {count})"
            );
            assert!(
                answer(&db, &sql, params).unwrap_err().contains("10000000"),
                "{sql}"
            );
        }
    }
}

#[test]
fn a_table_function_block_without_a_limit_reads_each_calls_range() {
    use stoolap::test_failpoints::tvf_rows;
    let _guard = serial();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (7), (8)",
    ];
    let series = "generate_series(1, 10000001) s";
    for db in both("function_offset_range", &setup, &dir) {
        // An OFFSET alone still narrows the series to the call's row
        for (offset, params, kept) in [
            ("0", vec![], true),
            ("$1", vec![Value::Integer(0)], true),
            ("0 + 0", vec![], true),
            ("$1 + 0", vec![Value::Integer(0)], true),
            ("1", vec![], false),
            ("$1 + 0", vec![Value::Integer(1)], false),
        ] {
            let block = |order: &str| {
                format!("SELECT s.value FROM {series} WHERE s.value = t.id {order} OFFSET {offset}")
            };
            let want = match kept {
                true => vec![Some(7), Some(8)],
                false => vec![None, None],
            };
            for order in ["", "ORDER BY s.value"] {
                let sql = format!("SELECT ({}) FROM t ORDER BY id", block(order));
                assert_eq!(column(&db, &sql, 0, params.clone()), want, "{sql}");
            }
            for (test, all) in [("IN", false), ("= ANY", false), (">= ALL", true)] {
                let sql = format!("SELECT id {test} ({}) FROM t ORDER BY id", block(""));
                let want = Some(kept || all);
                assert_eq!(
                    answer(&db, &sql, params.clone()),
                    Ok(vec![want; 2]),
                    "{sql}"
                );
            }
        }
        // An ORDER BY over a volatile item, with no count, runs as a statement
        // that narrows the series
        let block = format!(
            "SELECT s.value + CAST(RANDOM() * 0 AS INTEGER) AS r FROM {series} \
             WHERE s.value = t.id ORDER BY r + 0"
        );
        let sql = format!("SELECT ({block}) FROM t ORDER BY id");
        assert_eq!(column(&db, &sql, 0, ()), [Some(7), Some(8)], "{sql}");
        for site in ["EXISTS", "id IN", "id = ANY", "id >= ALL"] {
            let sql = format!("SELECT {site} ({block}) FROM t ORDER BY id");
            assert_eq!(answer(&db, &sql, vec![]), Ok(vec![Some(true); 2]), "{sql}");
        }
        // So does one whose alias a column of the series also names
        let sql = format!(
            "SELECT (SELECT CAST(RANDOM() * 0 AS INTEGER) AS value FROM {series} \
             WHERE s.value = t.id ORDER BY value + 0) FROM t ORDER BY id"
        );
        assert_eq!(column(&db, &sql, 0, ()), [Some(0), Some(0)], "{sql}");
        // A draw inside the item's own subquery does not, so the key is not run
        let sql = "SELECT (SELECT (SELECT CAST(RANDOM() * 0 AS INTEGER)) AS r \
                   FROM generate_series(1, 1) s ORDER BY CAST(r || 'bad' AS INTEGER))";
        assert_eq!(column(&db, sql, 0, ()), [Some(0)], "{sql}");
        // Calls whose range leaves the series as written make each row once
        let sql = "SELECT (SELECT value FROM generate_series(1, 1000) s \
                   WHERE s.value % 500 = t.id OFFSET 1) FROM t ORDER BY id";
        let before = tvf_rows();
        assert_eq!(column(&db, sql, 0, ()), [Some(507), Some(508)], "{sql}");
        assert_eq!(tvf_rows() - before, 1000, "{sql}");
    }
}

#[test]
fn a_table_function_block_with_a_volatile_distinct_key_keeps_the_calls_range() {
    let _guard = serial();
    let db = setup("function_distinct_alias_range");
    let block = "SELECT DISTINCT ON (value + 0) s.value + CAST(RANDOM() * 0 AS INTEGER) AS value \
                 FROM generate_series(1, 10000001) s WHERE s.value = t.id";
    let sql = format!("SELECT ({block}) FROM t ORDER BY id");
    assert_eq!(
        column(&db, &sql, 0, ()),
        [Some(1), Some(2), Some(3), Some(4)],
        "{sql}"
    );
    for site in ["id IN", "id = ANY", "id = ALL"] {
        let sql = format!("SELECT {site} ({block}) FROM t ORDER BY id");
        assert_eq!(answer(&db, &sql, vec![]), Ok(vec![Some(true); 4]), "{sql}");
    }
}

#[test]
fn a_table_function_cut_checks_the_series_cap_before_exists_stops() {
    let _guard = serial();
    let db = setup("cut_function_exists_cap");
    for (tail, count) in [
        ("OFFSET", 1),
        ("ORDER BY value OFFSET", 0),
        ("LIMIT", 10000001),
        ("LIMIT 10000000 OFFSET", 1),
    ] {
        let literal = count.to_string();
        for (expr, params) in [
            (literal.as_str(), vec![]),
            ("$1", vec![Value::Integer(count)]),
            ("$1 + 0", vec![Value::Integer(count)]),
        ] {
            let sql = format!(
                "SELECT EXISTS (SELECT value FROM generate_series(1, 10000001) {tail} {expr})"
            );
            assert!(
                matches!(answer(&db, &sql, params), Err(message) if message.contains("10000000")),
                "{sql} must exceed the series cap"
            );
        }
    }
}

#[test]
fn a_table_function_cut_stops_generation_at_the_deciding_row() {
    use stoolap::test_failpoints::tvf_rows;
    let _guard = serial();
    let db = Database::open("memory://cut_function_stops_generation").unwrap();
    let sql = "SELECT EXISTS (SELECT value FROM generate_series(1, 5000000) \
               WHERE value % 7 = 3 LIMIT 1)";
    let before = tvf_rows();
    assert_eq!(answer(&db, sql, vec![]), Ok(vec![Some(true)]));
    assert_eq!(
        tvf_rows() - before,
        3,
        "only the two skipped rows and the match"
    );
}

#[test]
fn table_function_calls_without_a_range_make_each_row_once_per_run() {
    use stoolap::test_failpoints::tvf_rows;
    let _guard = serial();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, x INTEGER)",
        "INSERT INTO t SELECT value, value FROM generate_series(1, 200)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, x INTEGER)",
        "INSERT INTO u VALUES (1, 5), (2, 2), (3, 9), (4, 20), (5, 3)",
    ];
    let made = |db: &Database, sql: &str, params: Vec<Value>| {
        let before = tvf_rows();
        let rows = db
            .query(sql, params)
            .unwrap()
            .map(|row| row.unwrap().get::<Option<i64>>(0).unwrap())
            .collect::<Vec<_>>();
        (rows, tvf_rows() - before)
    };
    let found = |skip: i64| -> Vec<Option<i64>> {
        (1..=200)
            .map(|id| Some(if id % 50 == 0 { 50 } else { id % 50 } + skip))
            .collect()
    };
    for db in both("function_made_once", &setup, &dir) {
        // Each outer row reads deeper than the one before; the deepest reads 50
        for (count, params) in [("1", vec![]), ("$1", vec![Value::Integer(1)])] {
            for (offset, deepest) in [("", 50), (" OFFSET 1", 100)] {
                let sql = format!(
                    "SELECT (SELECT value FROM generate_series(1, 100000) s \
                     WHERE s.value % 50 = t.id % 50 LIMIT {count}{offset}) FROM t ORDER BY id"
                );
                let skip = if offset.is_empty() { 0 } else { 50 };
                assert_eq!(
                    made(&db, &sql, params.clone()),
                    (found(skip), deepest),
                    "{sql}"
                );
            }
        }
        // A deep call after a short one reads the rows made, then makes more;
        // one past the end ends the series, and a short call after it reads
        let sql = "SELECT (SELECT value FROM generate_series(1, 10) s \
                   WHERE s.value + 0 = u.x LIMIT 1) FROM u ORDER BY id";
        let want = vec![Some(5), Some(2), Some(9), None, Some(3)];
        assert_eq!(made(&db, sql, vec![]), (want, 10), "{sql}");
        // A short series is made only as deep as the deepest call reads
        let sql = "SELECT (SELECT value FROM generate_series(1, 100) s \
                   WHERE s.value + 0 = u.x LIMIT 1) FROM u ORDER BY id";
        let want = vec![Some(5), Some(2), Some(9), Some(20), Some(3)];
        assert_eq!(made(&db, sql, vec![]), (want, 20), "{sql}");
        let sql = "SELECT (SELECT value FROM generate_series(1, 0, 1) s \
                   WHERE s.value + 0 = u.x LIMIT 1) FROM u ORDER BY id";
        assert_eq!(made(&db, sql, vec![]), (vec![None; 5], 0), "{sql}");
    }
}

#[test]
fn table_function_calls_whose_comparison_narrows_nothing_share_their_rows() {
    use stoolap::test_failpoints::tvf_rows;
    let _guard = serial();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER, note TEXT)",
        "INSERT INTO t SELECT value, NULL, CAST(value AS TEXT) FROM generate_series(1, 200)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, x INTEGER, note TEXT)",
        "INSERT INTO u VALUES (1, NULL, '0'), (2, 90000, 'a'), (3, NULL, '7')",
        "CREATE TABLE v (id INTEGER PRIMARY KEY, x INTEGER, note TEXT)",
        "INSERT INTO v VALUES (1, 90000, 'a'), (2, NULL, '0'), (3, NULL, '7')",
        "CREATE TABLE w (id INTEGER PRIMARY KEY, x INTEGER)",
        "INSERT INTO w VALUES (1, 15000000), (2, 3)",
    ];
    let made = |db: &Database, sql: &str| {
        let before = tvf_rows();
        let rows = db
            .query(sql, ())
            .unwrap()
            .map(|row| row.unwrap().get::<Option<i64>>(0).unwrap())
            .collect::<Vec<_>>();
        (rows, tvf_rows() - before)
    };
    let block = |filter: &str| {
        format!(
            "SELECT (SELECT value FROM generate_series(1, 100000) s \
             WHERE {filter} LIMIT 1) FROM t ORDER BY id"
        )
    };
    for db in both("function_unnarrowed_shared", &setup, &dir) {
        // `<>`, a NULL and a text value give no range: every call reads the
        // rows of one stream
        let sql = "SELECT (SELECT value FROM generate_series(1, 100000) s \
                   WHERE s.value <> t.id ORDER BY s.value DESC LIMIT 1) FROM t ORDER BY id";
        assert_eq!(made(&db, sql), (vec![Some(100000); 200], 100000), "{sql}");
        let sql = block("s.value = t.n");
        assert_eq!(made(&db, &sql), (vec![None; 200], 100000), "{sql}");
        let sql = block("s.value = t.note");
        let want = (1..=200).map(Some).collect::<Vec<_>>();
        assert_eq!(made(&db, &sql), (want, 200), "{sql}");
        // A term of the row before reads the shared rows once it holds; one
        // that keeps no row makes none, and one that fails raises its error
        let sql = "SELECT (SELECT value FROM generate_series(1, 199999, 2) s \
                   WHERE t.id * 2 IS NOT NULL AND s.value = t.id * 2 LIMIT 1) FROM t ORDER BY id";
        assert_eq!(made(&db, sql), (vec![None; 200], 100000), "{sql}");
        for term in ["t.n IS NOT NULL", "t.n = 1"] {
            let sql = block(&format!("{term} AND s.value = t.id"));
            assert_eq!(made(&db, &sql), (vec![None; 200], 0), "{sql}");
        }
        let sql = block("CAST(t.note || 'x' AS INTEGER) > 0 AND s.value <> t.id");
        assert!(error(&db, &sql).contains("cannot cast"), "{sql}");
        // A call with a range, after a call without one or before, reads
        // its own narrowed stream; calls without one read the shared rows
        for (table, want) in [("u", [1, 90000, 7]), ("v", [90000, 1, 7])] {
            let sql = format!(
                "SELECT (SELECT value FROM generate_series(1, 100000) s \
                 WHERE s.value >= CASE WHEN {table}.x IS NULL THEN {table}.note \
                 ELSE {table}.x END LIMIT 1) FROM {table} ORDER BY id"
            );
            assert_eq!(made(&db, &sql), (want.map(Some).to_vec(), 8), "{sql}");
        }
        // Narrowed calls keep a series past the row cap within it; a call
        // without a range over it raises the cap's error
        let sql = "SELECT (SELECT value FROM generate_series(1, 20000000) s \
                   WHERE s.value = w.x LIMIT 1) FROM w ORDER BY id";
        assert_eq!(made(&db, sql), (vec![Some(15000000), Some(3)], 2), "{sql}");
        let sql = "SELECT (SELECT value FROM generate_series(1, 20000000) s \
                   WHERE s.value = u.x LIMIT 1) FROM u ORDER BY id";
        assert!(error(&db, sql).contains("more than 10000000 rows"), "{sql}");
    }
}

/// The integers 1 to 100,000 in `value`, with no narrowing of its own
struct WholeRows;

impl stoolap::functions::tvf::TableValuedFunction for WholeRows {
    fn name(&self) -> &str {
        "WHOLE_ROWS"
    }

    fn column_names(&self) -> Vec<String> {
        vec!["value".into()]
    }

    fn generate(
        &self,
        _args: &[stoolap::core::Value],
        _limit: Option<usize>,
    ) -> stoolap::core::Result<Box<dyn stoolap::functions::tvf::TvfRows>> {
        let rows = (1..=100_000)
            .map(|i| stoolap::core::Row::from_values(vec![Value::Integer(i)]))
            .collect();
        Ok(Box::new(stoolap::functions::tvf::HeldRows::new(rows)))
    }
}

#[test]
fn table_function_calls_whose_range_leaves_the_arguments_share_their_rows() {
    use stoolap::test_failpoints::tvf_rows;
    let _guard = serial();
    stoolap::functions::global_registry()
        .register_tvf("WHOLE_ROWS", std::sync::Arc::new(|| Box::new(WholeRows)))
        .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "INSERT INTO t SELECT value FROM generate_series(1, 200)",
    ];
    let made = |db: &Database, sql: &str| {
        let before = tvf_rows();
        let rows = db
            .query(sql, ())
            .unwrap()
            .map(|row| row.unwrap().get::<Option<i64>>(0).unwrap())
            .collect::<Vec<_>>();
        (rows, tvf_rows() - before)
    };
    let block = |series: &str, filter: &str| {
        format!("SELECT (SELECT value FROM {series} s WHERE {filter} LIMIT 1) FROM t ORDER BY id")
    };
    for db in both("function_range_shared", &setup, &dir) {
        // Each call's key gives a range the series cannot narrow to: every
        // call reads the rows of one stream
        for series in [
            "generate_series(1, 199999, 2)",
            "generate_series(199999, 1, -2)",
            "generate_series(0.5, 99999.5, 1.0)",
            "generate_series(TIMESTAMP '2000-01-01 00:00:00', \
             TIMESTAMP '2000-01-02 03:46:39', INTERVAL '1 second')",
            "WHOLE_ROWS()",
        ] {
            let sql = block(series, "s.value = t.id * 2 + 200000");
            assert_eq!(made(&db, &sql), (vec![None; 200], 100000), "{sql}");
        }
        // A range past an end leaves it where it is
        let sql = "SELECT (SELECT value FROM generate_series(1, 100000) s \
                   WHERE s.value >= t.id - 300 ORDER BY s.value DESC LIMIT 1) FROM t ORDER BY id";
        assert_eq!(made(&db, sql), (vec![Some(100000); 200], 100000), "{sql}");
        // A unit step narrows each call to its key
        let sql = block("generate_series(1, 100000)", "s.value = t.id * 2");
        let want = (1..=200).map(|id| Some(id * 2)).collect::<Vec<_>>();
        assert_eq!(made(&db, &sql), (want, 200), "{sql}");
    }
}

/// `value` 1 for an INTEGER argument and 1, 2 for a FLOAT one; the range
/// [1, 1] narrows the FLOAT 1.0 to the INTEGER 1
struct TypedRows;

impl stoolap::functions::tvf::TableValuedFunction for TypedRows {
    fn name(&self) -> &str {
        "TYPED_ROWS"
    }

    fn column_names(&self) -> Vec<String> {
        vec!["value".into()]
    }

    fn generate(
        &self,
        args: &[stoolap::core::Value],
        _limit: Option<usize>,
    ) -> stoolap::core::Result<Box<dyn stoolap::functions::tvf::TvfRows>> {
        let last = if matches!(args, [Value::Float(_)]) {
            2
        } else {
            1
        };
        let rows = (1..=last)
            .map(|i| stoolap::core::Row::from_values(vec![Value::Integer(i)]))
            .collect();
        Ok(Box::new(stoolap::functions::tvf::HeldRows::new(rows)))
    }

    fn narrow(&self, args: &mut Vec<Value>, low: i64, high: i64) {
        if (low, high) == (1, 1) && matches!(args.as_slice(), [Value::Float(f)] if *f == 1.0) {
            args[0] = Value::Integer(1);
        }
    }
}

#[test]
fn a_table_function_call_whose_range_changes_an_argument_type_makes_its_own_rows() {
    let _guard = serial();
    stoolap::functions::global_registry()
        .register_tvf("TYPED_ROWS", std::sync::Arc::new(|| Box::new(TypedRows)))
        .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1), (2)",
    ];
    // The narrowed 1 equals the written 1.0 in SQL, but its rows differ:
    // the call for 2 must not read the stream the call for 1 made
    let sql = "SELECT (SELECT value FROM TYPED_ROWS(1.0) s WHERE s.value = t.id LIMIT 1) \
               FROM t ORDER BY id";
    for db in both("function_range_typed", &setup, &dir) {
        assert_eq!(column(&db, sql, 0, ()), [Some(1), Some(2)], "{sql}");
    }
}

static DRAWN_ROWS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `value` 1 on every other call, no row on the calls between; narrowed as
/// `TypedRows` is
struct DrawRows;

impl stoolap::functions::tvf::TableValuedFunction for DrawRows {
    fn name(&self) -> &str {
        "DRAW_ROWS"
    }

    fn column_names(&self) -> Vec<String> {
        vec!["value".into()]
    }

    fn generate(
        &self,
        _args: &[stoolap::core::Value],
        _limit: Option<usize>,
    ) -> stoolap::core::Result<Box<dyn stoolap::functions::tvf::TvfRows>> {
        let call = DRAWN_ROWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let rows = call
            .is_multiple_of(2)
            .then(|| stoolap::core::Row::from_values(vec![Value::Integer(1)]))
            .into_iter()
            .collect();
        Ok(Box::new(stoolap::functions::tvf::HeldRows::new(rows)))
    }

    fn narrow(&self, args: &mut Vec<Value>, low: i64, high: i64) {
        stoolap::functions::tvf::TableValuedFunction::narrow(&TypedRows, args, low, high);
    }
}

#[test]
fn a_table_function_that_draws_answers_each_call_that_makes_its_own_rows() {
    let _guard = serial();
    stoolap::functions::global_registry()
        .register_tvf("DRAW_ROWS", std::sync::Arc::new(|| Box::new(DrawRows)))
        .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE o (id INTEGER PRIMARY KEY)",
        "CREATE TABLE v (id INTEGER PRIMARY KEY)",
        "INSERT INTO o VALUES (1)",
        "INSERT INTO v VALUES (1), (2), (3)",
    ];
    for db in both("function_draws_rows", &setup, &dir) {
        for (block, kept, calls) in [
            // The range narrows 1.0 to 1, so each call makes its rows
            ("s.value = o.id LIMIT 1", 2, 3),
            // The calls read the rows one of them made
            ("s.value + 0 = o.id LIMIT 1", 3, 1),
            ("s.value = o.id", 3, 1),
        ] {
            let sql = format!(
                "SELECT (SELECT COUNT(*) FROM v WHERE EXISTS \
                 (SELECT 1 FROM DRAW_ROWS(1.0) s WHERE {block})) FROM o"
            );
            DRAWN_ROWS.store(0, std::sync::atomic::Ordering::Relaxed);
            assert_eq!(column(&db, &sql, 0, ()), [Some(kept)], "{sql}");
            let made = DRAWN_ROWS.load(std::sync::atomic::Ordering::Relaxed);
            assert_eq!(made, calls, "{sql}");
        }
    }
}

/// A deterministic scalar holding a table function's name, one registered
/// before the table function and one after it
#[derive(Default)]
struct SameName<const AFTER: bool>;

impl<const AFTER: bool> stoolap::functions::ScalarFunction for SameName<AFTER> {
    fn name(&self) -> &str {
        match AFTER {
            true => "draw_rows_then_scalar",
            false => "scalar_then_draw_rows",
        }
    }

    fn info(&self) -> stoolap::functions::FunctionInfo {
        use stoolap::functions::{FunctionDataType, FunctionInfo, FunctionSignature, FunctionType};
        FunctionInfo::new(
            self.name(),
            FunctionType::Scalar,
            "always 7",
            FunctionSignature::new(FunctionDataType::Any, vec![FunctionDataType::Any], 1, 1),
        )
    }

    fn evaluate(&self, _args: &[Value]) -> stoolap::core::Result<Value> {
        Ok(Value::Integer(7))
    }

    fn clone_box(&self) -> Box<dyn stoolap::functions::ScalarFunction> {
        Box::new(SameName::<AFTER>)
    }
}

#[test]
fn a_scalar_of_a_table_functions_name_does_not_make_its_rows_shared() {
    use stoolap::functions::Volatility;

    let _guard = serial();
    let registry = stoolap::functions::global_registry();
    let draw_rows = |name| {
        registry
            .register_tvf(name, std::sync::Arc::new(|| Box::new(DrawRows)))
            .unwrap()
    };
    registry.register_scalar::<SameName<false>>().unwrap();
    draw_rows("SCALAR_THEN_DRAW_ROWS");
    draw_rows("DRAW_ROWS_THEN_SCALAR");
    registry.register_scalar::<SameName<true>>().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE o (id INTEGER PRIMARY KEY)",
        "CREATE TABLE v (id INTEGER PRIMARY KEY)",
        "INSERT INTO o VALUES (1)",
        "INSERT INTO v VALUES (1), (2), (3)",
    ];
    for db in both("function_scalar_name", &setup, &dir) {
        for name in [
            "SCALAR_THEN_DRAW_ROWS",
            "scalar_then_draw_rows",
            "DRAW_ROWS_THEN_SCALAR",
            "draw_rows_then_scalar",
        ] {
            let sql = format!(
                "SELECT (SELECT COUNT(*) FROM v WHERE EXISTS \
                 (SELECT 1 FROM {name}(1.0) s WHERE s.value = o.id LIMIT 1)) FROM o"
            );
            DRAWN_ROWS.store(0, std::sync::atomic::Ordering::Relaxed);
            assert_eq!(column(&db, &sql, 0, ()), [Some(2)], "{sql}");
            let made = DRAWN_ROWS.load(std::sync::atomic::Ordering::Relaxed);
            assert_eq!(made, 3, "{sql}");
            // Nor does the table function make the scalar's calls draw
            assert_eq!(registry.volatility(name), Volatility::Fixed, "{name}");
        }
    }
}

/// The integers 1 to 50 in `value`, then an error
struct FailingRows(i64);

impl stoolap::functions::tvf::TvfRows for FailingRows {
    fn next_into(&mut self, row: &mut stoolap::core::Row) -> stoolap::core::Result<bool> {
        self.0 += 1;
        if self.0 > 50 {
            return Err(stoolap::core::Error::invalid_argument("row 51 fails"));
        }
        *row = stoolap::core::Row::from_values(vec![Value::Integer(self.0)]);
        Ok(true)
    }
}

impl stoolap::functions::tvf::TableValuedFunction for FailingRows {
    fn name(&self) -> &str {
        "FAILING_ROWS"
    }

    fn column_names(&self) -> Vec<String> {
        vec!["value".into()]
    }

    fn generate(
        &self,
        _args: &[stoolap::core::Value],
        _limit: Option<usize>,
    ) -> stoolap::core::Result<Box<dyn stoolap::functions::tvf::TvfRows>> {
        Ok(Box::new(FailingRows(0)))
    }
}

#[test]
fn a_table_function_block_of_its_own_rows_keeps_their_order_and_errors() {
    use stoolap::executor::DeadlineSite;
    use stoolap::test_failpoints::{keep_deadlines, pass_deadline_at_here};

    let _guard = serial();
    stoolap::functions::global_registry()
        .register_tvf(
            "FAILING_ROWS",
            std::sync::Arc::new(|| Box::new(FailingRows(0))),
        )
        .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE t (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1), (2), (3), (4), (5)",
    ];
    for db in both("function_own_rows", &setup, &dir) {
        // A tie goes to the series' first: the third multiple of 3 down from each bound
        let sql = "SELECT (SELECT value FROM generate_series(100, 1, -1) s \
                   WHERE s.value < t.id * 20 ORDER BY s.value % 3 LIMIT 1 OFFSET 2) \
                   FROM t ORDER BY id";
        let want = [12, 33, 51, 72, 93].map(Some);
        assert_eq!(column(&db, sql, 0, ()), want, "{sql}");
        // An error or a deadline in mid-stream reaches the caller
        let sql = "SELECT t.id, (SELECT value FROM FAILING_ROWS() s \
                   ORDER BY s.value DESC LIMIT 1) FROM t ORDER BY id";
        assert!(error(&db, sql).contains("row 51 fails"), "{sql}");
        let sql = "SELECT t.id, (SELECT value FROM generate_series(1, 1000000) s \
                   ORDER BY s.value DESC LIMIT 1) FROM t ORDER BY id";
        pass_deadline_at_here(DeadlineSite::Tvf);
        let stopped = db.query_with_timeout(sql, (), 3_600_000).and_then(|rows| {
            rows.map(|row| row.map(|_| ()))
                .collect::<Result<Vec<_>, _>>()
        });
        keep_deadlines();
        assert!(
            matches!(stopped, Err(stoolap::Error::QueryCancelled)),
            "{sql}: {stopped:?}"
        );
    }
}

#[test]
fn a_failed_slot_raises_its_error_before_a_table_function_cut() {
    use stoolap::test_failpoints::tvf_rows;

    let _guard = serial();
    let db = Database::open("memory://cut_function_failed_slot").unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, note TEXT)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1, 'bad')", ()).unwrap();
    let before = tvf_rows();
    let sql = "SELECT (SELECT value FROM generate_series(1, 1000) \
               WHERE value = CAST(t.note AS INTEGER) LIMIT 1) FROM t";
    assert_eq!(
        error(&db, sql),
        "type error: cannot cast TEXT 'bad' to INTEGER"
    );
    assert_eq!(tvf_rows() - before, 0, "the failed bound is not used");
}

#[test]
fn a_table_function_cut_evaluates_its_arguments_at_first_need() {
    let _guard = serial();
    let db = setup("cut_function_arguments");
    let block = "SELECT value FROM generate_series(1, 10 + CAST(RANDOM() * 0 AS INTEGER)) \
                 WHERE value > t.id LIMIT 1";
    let before = random_draws();
    let skipped = format!("SELECT CASE WHEN t.id > 9 THEN ({block}) END FROM t ORDER BY id");
    assert_eq!(column(&db, &skipped, 0, ()), [None; 4]);
    assert_eq!(random_draws() - before, 0);
    assert_eq!(
        column(&db, &scalar(block), 1, ()),
        [Some(2), Some(3), Some(4), Some(5)]
    );
    assert_eq!(random_draws() - before, 1);
}

#[test]
fn the_deadline_stops_a_table_function_cut_while_it_generates_rows() {
    use stoolap::executor::DeadlineSite;
    use stoolap::test_failpoints::{keep_deadlines, pass_deadline_at_here, tvf_rows};
    use stoolap::{Error, ExecutionContext, Executor};

    let _guard = serial();
    let db = Database::open("memory://cut_function_deadline").unwrap();
    let executor = Executor::new(std::sync::Arc::clone(db.engine()));
    let mut ctx = ExecutionContext::new();
    ctx.set_timeout_ms(60_000);
    let sql = "SELECT EXISTS (SELECT value FROM generate_series(1, 5000000) \
               WHERE value % 9000 = 8999 LIMIT 1)";
    let before = tvf_rows();
    pass_deadline_at_here(DeadlineSite::Tvf);
    let stopped = executor
        .execute_with_context(sql, &ctx)
        .and_then(|mut rows| {
            while rows.next() {}
            rows.last_error().map_or(Ok(()), Err)
        });
    keep_deadlines();
    assert!(matches!(stopped, Err(Error::QueryCancelled)), "{stopped:?}");
    assert_eq!(tvf_rows() - before, 4095);
}

#[test]
fn an_order_by_that_chooses_no_row_is_still_bound() {
    let _guard = serial();
    let db = setup("block_order_unused");
    for (sql, want) in [
        (
            scalar("SELECT x FROM u WHERE u.id = 1 ORDER BY missing"),
            "missing",
        ),
        (
            scalar("SELECT x FROM u WHERE u.id = 1 ORDER BY u.missing"),
            "u.missing",
        ),
        (
            scalar("SELECT x FROM u WHERE u.id = 1 ORDER BY t.missing"),
            "t.missing",
        ),
        (
            scalar("SELECT x FROM u WHERE u.id = 1 ORDER BY nosuchfn(x)"),
            "NOSUCHFN",
        ),
        (
            "SELECT id FROM t WHERE EXISTS (SELECT 1 FROM u ORDER BY missing)".to_string(),
            "missing",
        ),
        (
            "SELECT id FROM t WHERE EXISTS (SELECT 1 FROM u ORDER BY missing LIMIT 1)".to_string(),
            "missing",
        ),
        (
            "SELECT id FROM t WHERE a / 10 IN (SELECT k FROM u ORDER BY missing)".to_string(),
            "missing",
        ),
    ] {
        assert_eq!(prepared_line(&db, &sql), "Prepared: yes", "{sql}");
        let err = error(&db, &sql);
        assert!(err.contains(want), "{sql}: {err}");
    }
    let sql = scalar("SELECT x FROM u WHERE u.id = 1 ORDER BY ABS(x - t.a)");
    assert_eq!(prepared_line(&db, &sql), "Prepared: yes");
    let runs = prepared_scalar_runs();
    assert_eq!(column(&db, &sql, 1, ()), [Some(5); 4]);
    assert_eq!(
        prepared_scalar_runs() - runs,
        1,
        "a key that chooses no row reads no outer value"
    );
    // A key holding a subquery runs as its statement does
    let sql = scalar("SELECT x FROM u WHERE u.id = 1 ORDER BY (SELECT 1)");
    assert_eq!(prepared_line(&db, &sql), "Prepared: yes");
    assert_eq!(column(&db, &sql, 1, ()), [Some(5); 4]);
}

#[test]
fn a_key_looked_at_only_takes_no_slot_of_its_own() {
    use stoolap::test_failpoints::prepared_slot_count;
    let _guard = serial();
    let db = setup("block_order_slots");
    let slots = |sql: &str| {
        assert_eq!(prepared_line(&db, sql), "Prepared: yes", "{sql}");
        column(&db, sql, 0, (1, 1, 1, 1, 1, 1, 1));
        prepared_slot_count()
    };
    // The key matched against the item first, and a key that chooses no row
    for tail in ["LIMIT $7", "LIMIT 1 OFFSET $7"] {
        let sql = |key: &str| format!("SELECT (SELECT x FROM u ORDER BY {key} {tail}) FROM t");
        assert_eq!(
            slots(&sql("ABS(x - t.a)")),
            slots(&sql("x")),
            "{tail}: matching the key with the item takes no slot of its own"
        );
    }
    let unused =
        |key: &str| format!("SELECT (SELECT x FROM u WHERE u.id = $7 ORDER BY {key}) FROM t");
    assert_eq!(
        slots(&unused("ABS(x - t.a)")),
        slots(&unused("x")),
        "a key that chooses no row reads no enclosing value"
    );
}

#[test]
fn a_block_in_a_key_that_chooses_no_row_is_not_kept_to_run() {
    use stoolap::test_failpoints::prepared_block_count;
    let _guard = serial();
    let db = setup("block_order_dropped_blocks");
    let blocks = |sql: &str| {
        assert_eq!(prepared_line(&db, sql), "Prepared: yes", "{sql}");
        column(&db, sql, 0, ());
        prepared_block_count()
    };
    for from in [
        "u WHERE u.id = t.id",
        "(SELECT x FROM u WHERE u.id = t.id) q",
    ] {
        let sql = |key: &str| {
            format!(
                "SELECT id FROM t WHERE EXISTS (SELECT (SELECT MAX(x) FROM u) AS k, x \
                 FROM {from} ORDER BY {key}) ORDER BY id"
            )
        };
        assert_eq!(blocks(&sql("k")), blocks(&sql("x")), "{from}");
    }
}

#[test]
fn a_grouped_distinct_on_block_keeps_a_group_whose_aggregate_is_null() {
    let _guard = serial();
    let db = Database::open("memory://block_order_limit_grouped_distinct_on_null").unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, x INTEGER, y INTEGER)",
        "INSERT INTO t VALUES (1, 1), (2, 2), (3, 3), (4, 0), (5, 1), (6, 2), (7, 3), (8, 0)",
        "INSERT INTO u VALUES (1, 1, 1), (2, 2, 2), (3, 0, 3), (4, 1, 4), (5, 2, 5), (6, 0, NULL)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    // Row 6's block has one group, whose MAX(y) is NULL: NOT IN over it is unknown
    let sql = "SELECT id FROM t WHERE a NOT IN (SELECT DISTINCT ON (x) MAX(y) FROM u \
               WHERE id = t.id GROUP BY x ORDER BY x) ORDER BY id";
    let ids: Vec<i64> = db
        .query(sql, ())
        .unwrap()
        .map(|row| row.unwrap().get::<i64>(0).unwrap())
        .collect();
    assert_eq!(ids, [4, 5, 7, 8], "{sql}");
}

#[test]
fn a_block_key_s_subquery_answers_whatever_it_reads() {
    let _guard = serial();
    let db = Database::open("memory://block_order_limit_unchosen_alias").unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, x INTEGER)",
        "CREATE TABLE v (id INTEGER PRIMARY KEY)",
        "INSERT INTO t VALUES (1, 1), (2, 2), (3, 7)",
        "INSERT INTO u VALUES (1, 1), (2, 2)",
        "INSERT INTO v VALUES (1), (2)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    for (sql, want) in [
        // The key reads the SELECT alias z inside its subquery
        (
            "SELECT id FROM t WHERE a IN (SELECT x AS z FROM u ORDER BY (SELECT z + u.x)) \
             ORDER BY id",
            vec![1, 2],
        ),
        (
            "SELECT id FROM t WHERE a IN (SELECT x AS z FROM u ORDER BY (SELECT z + u.x) DESC \
             LIMIT 1 + 0) ORDER BY id",
            vec![2],
        ),
        // The same key one statement deeper, in a block whose LIMIT runs a subquery
        (
            "SELECT id FROM t WHERE a IN (SELECT (SELECT x AS z FROM u \
             ORDER BY (SELECT z + u.x) DESC LIMIT (SELECT 1)) FROM v LIMIT (SELECT 1)) ORDER BY id",
            vec![2],
        ),
        // The same key inside a named window of a derived table
        (
            "SELECT id FROM t WHERE a IN (SELECT r FROM (SELECT RANK() OVER w AS r FROM v \
             WINDOW w AS (ORDER BY (SELECT x AS z FROM u ORDER BY (SELECT z + u.x) DESC \
             LIMIT (SELECT 1)))) d LIMIT (SELECT 1)) ORDER BY id",
            vec![1],
        ),
        // An EXISTS computes no key: u.id * 9223372036854775807 overflows for 2
        (
            "SELECT id FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.id = t.id AND u.id > 0 \
             GROUP BY u.id ORDER BY u.id * 9223372036854775807) ORDER BY id",
            vec![1, 2],
        ),
    ] {
        let ids: Vec<i64> = db
            .query(sql, ())
            .unwrap_or_else(|e| panic!("{sql}: {e}"))
            .map(|row| row.unwrap().get::<i64>(0).unwrap())
            .collect();
        assert_eq!(ids, want, "{sql}");
    }
    // A grouped EXISTS whose key holds a subquery runs as written: (SELECT id
    // FROM v) gives two rows
    let sql = "SELECT id FROM t WHERE EXISTS (SELECT 1 FROM u WHERE u.id = t.id AND u.id > 0 \
               GROUP BY u.id ORDER BY (SELECT id FROM v)) ORDER BY id";
    let got = db
        .query(sql, ())
        .and_then(|rows| rows.collect::<Result<Vec<_>, _>>());
    assert!(
        got.as_ref()
            .is_err_and(|e| e.to_string().contains("more than one row")),
        "{sql}: {:?}",
        got.map(|rows| rows.len())
    );
}

/// The same rows hot in memory and sealed into a volume
fn alias_tables(name: &str) -> [(Database, tempfile::TempDir); 2] {
    let open = |dsn: &str, dir: tempfile::TempDir, seal: bool| {
        let db = Database::open(dsn).unwrap();
        for sql in [
            "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER)",
            "CREATE TABLE u (id INTEGER PRIMARY KEY, x INTEGER)",
            "CREATE TABLE v (id INTEGER PRIMARY KEY, y INTEGER)",
            "INSERT INTO t VALUES (1, 1), (2, 2), (3, 7), (4, 0)",
            "INSERT INTO u VALUES (1, 1), (2, 2), (3, 2), (4, 5)",
            "INSERT INTO v VALUES (1, 1), (2, 3)",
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
    [
        open(
            &format!("memory://{name}"),
            tempfile::tempdir().unwrap(),
            false,
        ),
        open(&sealed, dir, true),
    ]
}

#[test]
fn a_block_s_select_alias_is_read_bare_inside_its_subqueries() {
    let _guard = serial();
    for (db, _dir) in alias_tables("block_order_limit_bare_alias") {
        let sql = "SELECT id FROM t WHERE a IN (SELECT SUM(x) OVER (ORDER BY id) AS z FROM u \
                   WHERE u.id <= t.id ORDER BY (SELECT z) DESC LIMIT 1) ORDER BY id";
        let ids: Vec<i64> = db
            .query(sql, ())
            .unwrap_or_else(|e| panic!("{sql}: {e}"))
            .map(|row| row.unwrap().get::<i64>(0).unwrap())
            .collect();
        assert_eq!(ids, [1], "{sql}");
    }
}

#[test]
fn a_qualified_name_reads_its_table_s_column_never_a_select_alias() {
    let _guard = serial();
    for (db, _dir) in alias_tables("block_order_limit_qualified_alias") {
        for sql in [
            "SELECT id FROM t WHERE a IN (SELECT MAX(x) AS z FROM u WHERE u.id <= t.id \
             HAVING (SELECT u.z) > 0 ORDER BY z LIMIT 1) ORDER BY id",
            "SELECT id FROM t WHERE a IN (SELECT MAX(x) AS z FROM u WHERE u.id <= t.id \
             GROUP BY ROLLUP (x) HAVING (SELECT u.z) > 0) ORDER BY id",
            "SELECT id FROM t WHERE a IN (SELECT x AS z FROM u \
             ORDER BY (SELECT DISTINCT ON (u.z) u.x) DESC LIMIT 1 + 0) ORDER BY id",
        ] {
            assert_eq!(error(&db, sql), "column 'u.z' not found", "{sql}");
        }
    }
}

#[test]
fn a_select_alias_is_read_ahead_of_a_column_farther_out() {
    let _guard = serial();
    let db = Database::open("memory://block_order_limit_alias_ahead").unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER, z INTEGER)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, x INTEGER)",
        "INSERT INTO t VALUES (1, 1, -1), (2, 2, -1)",
        "INSERT INTO u VALUES (1, 1), (2, 2)",
        "CREATE TABLE v (id INTEGER PRIMARY KEY, z INTEGER)",
        "CREATE TABLE w (id INTEGER PRIMARY KEY, z INTEGER)",
        "INSERT INTO v VALUES (1, 1)",
        "INSERT INTO w VALUES (1, 2)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    // The alias does not answer for a name two nearer sources have
    for sql in [
        "SELECT id FROM t WHERE a IN (SELECT MAX(x) AS z FROM u GROUP BY x \
         ORDER BY (SELECT z FROM v CROSS JOIN w)) ORDER BY id",
        "SELECT id FROM t WHERE a IN (SELECT MAX(x) AS z FROM u GROUP BY x \
         ORDER BY (SELECT z FROM v CROSS JOIN w) LIMIT 1 + 0) ORDER BY id",
    ] {
        assert_eq!(
            error(&db, sql),
            "invalid argument: column reference 'z' is ambiguous",
            "{sql}"
        );
    }
    for (sql, want) in [
        // z is the block's alias x, not t.z
        (
            "SELECT id FROM t WHERE a IN (SELECT x AS z FROM u \
             ORDER BY (SELECT z * u.x) DESC LIMIT 1 + 0) ORDER BY id",
            vec![2],
        ),
        (
            "SELECT id FROM t WHERE a IN (SELECT x AS z FROM u \
             ORDER BY (SELECT (SELECT z * u.x)) DESC LIMIT 1 + 0) ORDER BY id",
            vec![2],
        ),
        // Without the alias, z is t.z
        (
            "SELECT id FROM t WHERE a IN (SELECT x AS q FROM u \
             ORDER BY (SELECT z * u.x) DESC LIMIT 1 + 0) ORDER BY id",
            vec![1],
        ),
    ] {
        let ids: Vec<i64> = db
            .query(sql, ())
            .unwrap_or_else(|e| panic!("{sql}: {e}"))
            .map(|row| row.unwrap().get::<i64>(0).unwrap())
            .collect();
        assert_eq!(ids, want, "{sql}");
    }
}

/// The first column of each row `sql` gives, written out, or its error
fn written<P: Params>(db: &Database, sql: &str, params: P) -> Result<Vec<String>, String> {
    db.query(sql, params)
        .and_then(|rows| {
            rows.map(|row| row?.get::<Value>(0).map(|value| value.to_string()))
                .collect()
        })
        .map_err(|e| e.to_string())
}

const SPELLING_TABLES: [&str; 6] = [
    "CREATE TABLE t (id INTEGER PRIMARY KEY)",
    "CREATE TABLE u (id INTEGER PRIMARY KEY, note TEXT)",
    "CREATE TABLE v (id INTEGER PRIMARY KEY)",
    "INSERT INTO t VALUES (1), (2)",
    "INSERT INTO u VALUES (1, '1'), (2, '2'), (3, 'bad')",
    "INSERT INTO v VALUES (1)",
];

/// A count of `n` as a literal, a parameter, a computed parameter and a
/// subquery, with the parameters each reads
fn count_spellings(n: i64) -> [(String, Vec<Value>); 4] {
    [
        (n.to_string(), vec![]),
        ("$1".to_string(), vec![Value::Integer(n)]),
        ("$1 + 0".to_string(), vec![Value::Integer(n)]),
        (format!("(SELECT {n})"), vec![]),
    ]
}

#[test]
fn an_exists_resolves_the_names_of_the_list_it_does_not_compute() {
    let _guard = serial();
    let dir = tempfile::tempdir().unwrap();
    for db in both("exists_list_names", &SPELLING_TABLES, &dir) {
        let mut tails = vec![(String::new(), vec![])];
        tails.extend(
            count_spellings(1)
                .into_iter()
                .map(|(count, params)| (format!("LIMIT {count}"), params)),
        );
        for (tail, params) in tails {
            for sql in [
                format!("SELECT id FROM t WHERE EXISTS (SELECT u.missing FROM u {tail})"),
                format!(
                    "SELECT id FROM t WHERE EXISTS \
                     (SELECT u.missing FROM u WHERE u.id = t.id {tail})"
                ),
                format!(
                    "SELECT (SELECT EXISTS (SELECT u.missing FROM u WHERE u.id = t.id {tail}) \
                     FROM v) FROM t"
                ),
                format!(
                    "SELECT id FROM t WHERE EXISTS \
                     (SELECT 1 FROM v WHERE EXISTS (SELECT u.missing FROM u {tail}))"
                ),
                format!("UPDATE t SET id = id WHERE EXISTS (SELECT u.missing FROM u {tail})"),
                format!("DELETE FROM t WHERE EXISTS (SELECT u.missing FROM u {tail})"),
            ] {
                let message = match sql.starts_with("SELECT") {
                    true => written(&db, &sql, params.clone()).expect_err(&sql),
                    false => db
                        .execute(&sql, params.clone())
                        .expect_err(&sql)
                        .to_string(),
                };
                assert_eq!(message, "column 'u.missing' not found", "{sql}");
            }
            // The values are not computed, and an enclosing name makes no
            // block correlated
            let sql = format!(
                "SELECT id FROM t WHERE EXISTS \
                 (SELECT 1 / 0, nosuchfn(u.id), CAST('bad' AS INTEGER), t.id FROM u {tail})"
            );
            assert_eq!(
                written(&db, &sql, params.clone()),
                Ok(vec!["1".into(), "2".into()])
            );
            if params.is_empty() && !tail.contains("SELECT") {
                let plan = written(&db, &format!("EXPLAIN {sql}"), ()).unwrap();
                assert!(
                    plan.iter()
                        .any(|line| line.ends_with("EXISTS over u, once per run")),
                    "{sql}: {plan:?}"
                );
            }
        }
    }
}

#[test]
fn a_limit_of_zero_computes_nothing_of_the_where() {
    let _guard = serial();
    let dir = tempfile::tempdir().unwrap();
    let bad = "CAST('bad' AS INTEGER)";
    for db in both("limit_zero_where", &SPELLING_TABLES, &dir) {
        for (count, params) in count_spellings(0) {
            for (sql, want) in [
                (
                    format!("SELECT (SELECT id FROM u WHERE id = {bad} LIMIT {count})"),
                    vec!["NULL"],
                ),
                (
                    format!(
                        "SELECT id FROM t WHERE id IN \
                         (SELECT id FROM u WHERE id = {bad} LIMIT {count})"
                    ),
                    Vec::<&str>::new(),
                ),
                (
                    format!("SELECT EXISTS (SELECT id FROM u WHERE id = {bad} LIMIT {count})"),
                    vec!["false"],
                ),
                (
                    format!(
                        "SELECT (SELECT id FROM u WHERE id = t.id + {bad} LIMIT {count}) \
                         FROM t ORDER BY id"
                    ),
                    vec!["NULL", "NULL"],
                ),
                (
                    format!(
                        "SELECT (SELECT t.id IN (SELECT id FROM u \
                         WHERE id = t.id + {bad} LIMIT {count}) FROM v) FROM t ORDER BY id"
                    ),
                    vec!["false", "false"],
                ),
            ] {
                let want = want.into_iter().map(String::from).collect();
                assert_eq!(written(&db, &sql, params.clone()), Ok(want), "{sql}");
            }
            // An OFFSET past no row reads the WHERE, as a statement's does
            let sql = format!("SELECT (SELECT id FROM u WHERE id = {bad} LIMIT {count} OFFSET 1)");
            assert_eq!(
                written(&db, &sql, params.clone()),
                Err("type error: cannot cast TEXT 'bad' to INTEGER".into()),
                "{sql}"
            );
            // A bad OFFSET beside it is still the error
            let sql = format!("SELECT (SELECT id FROM u WHERE id = {bad} LIMIT {count} OFFSET -1)");
            assert_eq!(
                written(&db, &sql, params.clone()),
                Err("parse error: OFFSET must be non-negative, got -1".into()),
                "{sql}"
            );
        }
        // A row to read still reads the WHERE, and a bad count is its own error
        for (count, params) in count_spellings(1) {
            let sql = format!("SELECT (SELECT id FROM u WHERE id = {bad} LIMIT {count})");
            assert_eq!(
                written(&db, &sql, params),
                Err("type error: cannot cast TEXT 'bad' to INTEGER".into()),
                "{sql}"
            );
        }
        for (count, params) in count_spellings(-1) {
            let sql = format!("SELECT (SELECT id FROM u WHERE id = {bad} LIMIT {count})");
            assert_eq!(
                written(&db, &sql, params),
                Err("parse error: LIMIT must be non-negative, got -1".into()),
                "{sql}"
            );
        }
    }
}

#[test]
fn a_row_valued_alias_of_a_volatile_key_exists_keeps_its_width() {
    use stoolap::test_failpoints::blocks_bound;
    let _guard = serial();
    let db = Database::open("memory://volatile_key_row_alias").unwrap();
    for sql in [
        "CREATE TABLE u (id INTEGER PRIMARY KEY, s TEXT)",
        "INSERT INTO u VALUES (1, 'a')",
        "CREATE TABLE p (a INTEGER, b INTEGER)",
        "INSERT INTO p VALUES (1, 2)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let counts = [
        ("LIMIT 1", true),
        ("LIMIT 1 + 0", true),
        ("OFFSET 1", false),
        ("LIMIT 0", false),
        ("LIMIT $1", false),
        ("LIMIT 1 - 1", false),
    ];
    let params = |count: &str| match count.contains('$') {
        true => vec![Value::Integer(0)],
        false => vec![],
    };
    let shapes = [
        "SELECT EXISTS (SELECT RANDOM() AS r, {q} AS q FROM u WHERE {test} ORDER BY r + 0 {c})",
        "SELECT EXISTS (SELECT DISTINCT ON (r + 0, {test}) RANDOM() AS r, {q} AS q FROM u {c})",
    ];
    let items = [
        "(SELECT 1, 2)",
        "(SELECT * FROM p)",
        "(SELECT * FROM p WHERE RANDOM() < 2)",
        "(1, (SELECT 2))",
    ];
    for shape in shapes {
        for item in items {
            for (count, rows) in counts {
                let sql = shape
                    .replace("{q}", item)
                    .replace("{test}", "(u.id, 2) = q")
                    .replace("{c}", count);
                assert_eq!(
                    answer(&db, &sql, params(count)),
                    Ok(vec![Some(rows)]),
                    "{sql}"
                );
            }
        }
        // A block of the wrong width, or one that fails, is the error at any count
        for (item, test, want) in [
            (
                "(SELECT 1, 2)",
                "(u.id, 2, 3) = q",
                "selects 2 values where its place takes 3",
            ),
            (
                "(SELECT 1, 2)",
                "u.id = q",
                "selects 2 values where its place takes 1",
            ),
            (
                "(SELECT * FROM p)",
                "u.id = q",
                "selects 2 values where its place takes 1",
            ),
            (
                "(SELECT nosuchfn(1), 2)",
                "(u.id, 2) = q",
                "Function not found: NOSUCHFN",
            ),
        ] {
            for (count, _) in counts {
                let sql = shape
                    .replace("{q}", item)
                    .replace("{test}", test)
                    .replace("{c}", count);
                let got = answer(&db, &sql, params(count)).expect_err(&sql);
                assert!(got.contains(want), "{sql}: {got}");
            }
        }
    }
    // A WHERE reading each level's row-valued alias twice binds its blocks linearly in the depth
    for item in ["(SELECT {i}, 2)", "({i}, 2)"] {
        let level = "EXISTS (SELECT RANDOM() AS r, {q} AS q FROM u \
                     WHERE q = (TRUE, 2) OR q = (FALSE, 2) ORDER BY r + 0 {c})"
            .replace("{q}", item);
        for count in ["LIMIT 0", "LIMIT $1", "LIMIT 1 + 0"] {
            let bound = |depth: usize| {
                let mut block = "TRUE".to_string();
                for _ in 0..depth {
                    block = level.replace("{i}", &block).replace("{c}", count);
                }
                let sql = format!("SELECT {block}");
                let before = blocks_bound();
                answer(&db, &sql, params(count)).unwrap_or_else(|e| panic!("{sql}: {e}"));
                blocks_bound() - before
            };
            let (three, six) = (bound(3), bound(6));
            assert!(
                six <= 3 * three,
                "{item} {count}: {three} blocks bound 3 deep, {six} 6 deep"
            );
        }
    }
}

/// A zero for a count that reads `$1`, else no parameter
fn zero_param(count: &str) -> Vec<Value> {
    match count.contains('$') {
        true => vec![Value::Integer(0)],
        false => vec![],
    }
}

#[test]
fn a_volatile_key_reads_the_item_its_same_named_alias_names() {
    let _guard = serial();
    let db = Database::open("memory://volatile_key_same_named_alias").unwrap();
    db.execute("CREATE TABLE u (id INTEGER PRIMARY KEY)", ())
        .unwrap();
    db.execute("INSERT INTO u VALUES (1), (2)", ()).unwrap();
    // A bare name reads the first item so named, one in an expression the last
    let shapes = [
        ("RANDOM() < 2 AS r, {q} AS r", "r, {w} = r"),
        ("RANDOM() < 2 AS r, {q} AS r", "1, {w} = r"),
        ("RANDOM() < 2 AS r, {q} AS r", "{w} = r, r"),
        ("{q} AS r, RANDOM() < 2 AS r", "2, NOT r"),
        ("{q} AS r, RANDOM() < 2 AS r", "NOT r, u.id"),
    ];
    let rows = [
        ("(1, 2)", "(u.id, 2)"),
        ("(SELECT 1, 2)", "(u.id, 2)"),
        ("(RANDOM() < 2, 2)", "(TRUE, 2)"),
        ("(SELECT RANDOM() < 2, 2)", "(TRUE, 2)"),
    ];
    for (items, keys) in shapes {
        for (q, w) in rows {
            let keys = keys.replace("{w}", w);
            let apart = keys.contains("u.id");
            for (count, want) in [
                ("LIMIT 1", true),
                ("LIMIT 1 + 0", true),
                ("OFFSET 1", apart),
                ("LIMIT 0", false),
                ("LIMIT 1 - 1", false),
                ("LIMIT $1", false),
                ("LIMIT $1 + 0", false),
            ] {
                let sql = format!(
                    "SELECT EXISTS (SELECT DISTINCT ON ({keys}) {} FROM u {count})",
                    items.replace("{q}", q)
                );
                let got = answer(&db, &sql, zero_param(count));
                assert_eq!(got, Ok(vec![Some(want)]), "{sql}");
            }
        }
    }
}

#[test]
fn a_drawing_row_alias_is_drawn_once_per_row_for_all_its_keys() {
    let _guard = serial();
    let db = Database::open("memory://volatile_key_drawing_row").unwrap();
    db.execute("CREATE TABLE u (id INTEGER PRIMARY KEY)", ())
        .unwrap();
    db.execute("INSERT INTO u VALUES (1), (2)", ()).unwrap();
    let _counter = counter();
    for q in ["(NEXT_COUNT() <= 2, 2)", "(SELECT NEXT_COUNT() <= 2, 2)"] {
        // The keys, and the times a block with no outer name runs: once in each
        for (keys, block_calls) in [
            ("q = (TRUE, 2), q = (FALSE, 2)", 2),
            ("q = (TRUE, 2), (FALSE, 2) = q", 2),
            ("q IS NOT DISTINCT FROM (TRUE, 2), u.id = 0", 1),
        ] {
            for (count, want) in [
                ("OFFSET 1", 0),
                ("LIMIT 1", 1),
                ("LIMIT 1 + 0", 1),
                ("LIMIT 0", 0),
                ("LIMIT 1 - 1", 0),
                ("LIMIT $1", 0),
                ("LIMIT $1 + 0", 0),
            ] {
                let sql = format!(
                    "SELECT CASE WHEN EXISTS (SELECT DISTINCT ON ({keys}) {q} AS q \
                     FROM u {count}) THEN 1 ELSE 0 END"
                );
                let (rows, calls) = counted(&db, &sql, zero_param(count));
                assert_eq!(rows.unwrap(), [Some(want)], "{sql}");
                // OFFSET 1 reads both rows, a row drawing once for all its keys
                let most = match q.starts_with("(SELECT") {
                    true => block_calls,
                    false => 2,
                };
                match count {
                    "OFFSET 1" => assert_eq!(calls, most, "{sql}"),
                    _ => assert!(calls <= most, "{sql}: {calls} calls"),
                }
            }
        }
    }
    // A block runs whole: once per statement with no outer name, else once per row
    for (key, items, want_calls) in [
        ("q = (TRUE, 2)", "(SELECT NEXT_COUNT() = 1, 2) AS q", 1),
        (
            "q = p",
            "(SELECT NEXT_COUNT() <= 2, u.id) AS q, (TRUE, u.id) AS p",
            2,
        ),
    ] {
        let sql = format!(
            "SELECT CASE WHEN EXISTS (SELECT DISTINCT ON ({key}) {items} \
             FROM u OFFSET 1) THEN 1 ELSE 0 END"
        );
        let (rows, calls) = counted(&db, &sql, vec![]);
        assert_eq!((rows.unwrap(), calls), (vec![Some(0)], want_calls), "{sql}");
    }
}

#[test]
fn a_volatile_key_item_read_only_on_some_rows_is_computed_in_its_key() {
    let _guard = serial();
    let db = Database::open("memory://volatile_key_conditional_item").unwrap();
    db.execute("CREATE TABLE u (id INTEGER PRIMARY KEY, s TEXT)", ())
        .unwrap();
    db.execute("INSERT INTO u VALUES (1, 'bad'), (2, '2')", ())
        .unwrap();
    // The first row never reads `CAST(u.s ...)`, which fails on it
    let cast = "CAST(u.s AS INTEGER)";
    let shapes = [
        (
            "(RANDOM() < 2, {cast}) AS q",
            "CASE WHEN u.id = 1 THEN FALSE ELSE q = (TRUE, 2) END",
        ),
        (
            "{cast} + CAST(RANDOM() * 0 AS INTEGER) AS r",
            "u.id = 1 OR r = 3",
        ),
        ("RANDOM() < 2 AS d, {cast} AS r", "d, u.id = 1 OR r = 3"),
        ("RANDOM() < 2 AS d, {cast} AS r", "d, u.id = 2 AND r = 2"),
        (
            "RANDOM() < 2 AS d, {cast} AS r",
            "d, COALESCE(u.id = 2, r = 2)",
        ),
        // A bare `r` reads the first item so named, not the last one
        ("RANDOM() < 2 AS r, {cast} AS r", "r, u.id = 1 OR r = 3"),
        (
            "RANDOM() < 2 AS r, (RANDOM() < 2, {cast}) AS r",
            "r, CASE WHEN u.id = 1 THEN FALSE ELSE r = (TRUE, 2) END",
        ),
        // The program reads no member of an empty list, nor an ESCAPE but LIKE's
        ("RANDOM() AS d, {cast} AS r", "d, r IN ()"),
        ("RANDOM() AS d, {cast} AS r", "d, r NOT IN ()"),
        (
            "RANDOM() AS d, CAST(u.s AS TEXT) || CAST({cast} AS TEXT) AS r",
            "d, 'a' GLOB 'a' ESCAPE r",
        ),
        (
            "RANDOM() AS d, CAST(u.s AS TEXT) || CAST({cast} AS TEXT) AS r",
            "d, 'a' REGEXP 'a' ESCAPE r",
        ),
        // A name its key's own subquery reads on every row stays listed
        (
            "RANDOM() < 2 AS d, u.id AS r",
            "d, (SELECT r) = 2 OR u.id = 0",
        ),
        // An EXISTS list binds the name and computes nothing of it
        (
            "{cast} + CAST(RANDOM() * 0 AS INTEGER) AS r",
            "EXISTS (SELECT r WHERE u.id > 1)",
        ),
        (
            "RANDOM() AS d, {cast} AS r",
            "d, EXISTS (SELECT (SELECT r) WHERE u.id > 1)",
        ),
        ("u.id AS r", "EXISTS (SELECT r WHERE u.id > 1)"),
        (
            "RANDOM() < 2 AS d, {cast} AS r",
            "d, EXISTS (SELECT r AS z WHERE u.id > 1)",
        ),
        // WHERE reads the last item of a name, and a column before any item
        (
            "RANDOM() < 2 AS d, u.id AS r",
            "d, EXISTS (SELECT r AS z, u.id AS z WHERE z = 2)",
        ),
        (
            "RANDOM() < 2 AS d, {cast} AS r",
            "d, EXISTS (SELECT r AS z, u.id AS z WHERE z = 2)",
        ),
        (
            "RANDOM() < 2 AS d, u.id AS r",
            "d, EXISTS (SELECT r AS id FROM u v WHERE id = u.id AND v.id = 2)",
        ),
    ];
    for (items, keys) in shapes {
        for (count, params) in [
            ("LIMIT 1", vec![]),
            ("LIMIT 1 + 0", vec![]),
            ("LIMIT $1", vec![Value::Integer(1)]),
            ("OFFSET 1", vec![]),
        ] {
            let sql = format!(
                "SELECT EXISTS (SELECT DISTINCT ON ({keys}) {} FROM u {count})",
                items.replace("{cast}", cast)
            );
            assert_eq!(answer(&db, &sql, params), Ok(vec![Some(true)]), "{sql}");
        }
    }
    // A read on some rows, or by an EXISTS list's WHERE or ORDER BY, is computed in its key
    for key in [
        "u.id = 1 OR (SELECT r) = 3",
        "EXISTS (SELECT r AS z WHERE z = 2)",
        "EXISTS (SELECT 1 WHERE r = 2)",
        "EXISTS (SELECT r AS z ORDER BY z LIMIT 1)",
        "EXISTS (SELECT u.id AS z, r AS z ORDER BY z LIMIT 1)",
    ] {
        for r in ["u.id", cast] {
            let sql = format!(
                "SELECT EXISTS (SELECT DISTINCT ON (d, {key}) \
                 RANDOM() < 2 AS d, {r} AS r FROM u OFFSET 1)"
            );
            let got = answer(&db, &sql, vec![]);
            assert!(
                got.as_ref()
                    .is_err_and(|e| e.contains("column 'r' not found")),
                "{sql}: {got:?}"
            );
        }
    }
    // An ORDER BY alias binds as a WHERE one: the last item so named, after a column
    for key in [
        "EXISTS (SELECT r AS z, u.id AS z ORDER BY z LIMIT 1)",
        "EXISTS (SELECT r AS id FROM u v ORDER BY id LIMIT 1)",
    ] {
        let sql = format!(
            "SELECT EXISTS (SELECT DISTINCT ON (d, {key}) \
             RANDOM() < 2 AS d, {cast} AS r FROM u OFFSET 1)"
        );
        assert_eq!(answer(&db, &sql, vec![]), Ok(vec![Some(false)]), "{sql}");
    }
}

#[test]
fn a_key_subquery_cannot_read_an_earlier_alias_in_place_of_a_dropped_one() {
    let _guard = serial();
    let db = setup("distinct_key_dropped_duplicate_alias");
    for block in ["SELECT r WHERE TRUE", "SELECT r FROM t LIMIT 1"] {
        let sql = format!(
            "SELECT EXISTS (SELECT DISTINCT ON (r, ({block})) \
             RANDOM() < 2 AS r, u.id AS r FROM u WHERE u.id <= 2 OFFSET 1)"
        );
        let got = answer(&db, &sql, vec![]);
        assert!(
            got.as_ref()
                .is_err_and(|e| e.contains("column 'r' not found")),
            "{sql}: {got:?}"
        );
    }
}

#[test]
fn a_key_exists_cannot_substitute_null_for_a_computed_item() {
    let _guard = serial();
    let db = setup("distinct_key_nested_exists_computed_alias");
    let item = "CAST(CASE WHEN r IS NULL THEN 'bad' ELSE '1' END AS INTEGER)";
    for (block, computed) in [
        (format!("SELECT {item} FROM u a CROSS JOIN u b"), true),
        (
            format!("WITH c AS (SELECT id FROM u) SELECT {item} FROM c"),
            true,
        ),
        (format!("SELECT {item} FROM (SELECT id FROM u) d"), false),
        (
            format!("SELECT {item}, ROW_NUMBER() OVER () FROM u a"),
            true,
        ),
    ] {
        let sql = format!(
            "SELECT EXISTS (SELECT DISTINCT ON (EXISTS ({block})) RANDOM() AS r \
             FROM u WHERE u.id <= 2 OFFSET 1)"
        );
        let got = answer(&db, &sql, vec![]);
        if computed {
            assert!(
                got.as_ref()
                    .is_err_and(|e| e.contains("column 'r' not found")),
                "{sql}: {got:?}"
            );
        } else {
            assert_eq!(got, Ok(vec![Some(false)]), "{sql}");
        }
    }
}
