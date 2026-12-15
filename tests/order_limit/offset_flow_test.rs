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

//! A read with an OFFSET and no LIMIT or ORDER BY hands on its rows as the
//! scan reads them, the first ones skipped, never computing a SELECT item for
//! them

use stoolap::{Database, Result};

const CAST_ERROR: &str = "type error: cannot cast TEXT 'bad' to INTEGER";

/// 20,000 rows of `t`, `v` the row's id, whose 15,000th note no CAST reads
/// as an integer; `effects` is empty
fn open(dsn: &str, seal: bool) -> Database {
    let db = Database::open(dsn).unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER, note TEXT)",
        (),
    )
    .unwrap();
    db.execute(
        "INSERT INTO t SELECT value, value, CASE WHEN value = 15000 THEN 'bad' \
         ELSE CAST(value AS TEXT) END FROM generate_series(1, 20000)",
        (),
    )
    .unwrap();
    db.execute("CREATE TABLE effects (v INTEGER)", ()).unwrap();
    if seal {
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    db
}

/// Each case on a memory table and on a sealed file table
fn each(name: &str, check: impl Fn(&Database, bool)) {
    check(&open(&format!("memory://offset_flow_{name}"), false), false);
    let dir = tempfile::tempdir().unwrap();
    check(
        &open(&format!("file://{}", dir.path().display()), true),
        true,
    );
}

fn ints(db: &Database, sql: &str) -> Result<Vec<i64>> {
    db.query(sql, ())
        .and_then(|rows| rows.map(|row| row?.get::<i64>(0)).collect())
}

/// The rows read before the read failed, and its error
fn read_until_error(db: &Database, sql: &str) -> (Vec<i64>, Option<String>) {
    let mut read = Vec::new();
    let rows = match db.query(sql, ()) {
        Ok(rows) => rows,
        Err(error) => return (read, Some(error.to_string())),
    };
    for row in rows {
        match row.and_then(|row| row.get::<i64>(0)) {
            Ok(value) => read.push(value),
            Err(error) => return (read, Some(error.to_string())),
        }
    }
    (read, None)
}

#[test]
fn a_long_offset_read_gives_its_rows_before_a_later_rows_error() {
    each("later_error", |db, file| {
        for sql in [
            "SELECT id FROM t WHERE CAST(note AS INTEGER) >= 0 OFFSET 10",
            "SELECT * FROM t WHERE CAST(note AS INTEGER) >= 0 OFFSET 10",
            "SELECT id FROM (SELECT * FROM t OFFSET 0) d \
             WHERE CAST(note AS INTEGER) >= 0 OFFSET 10",
        ] {
            let (read, error) = read_until_error(db, sql);
            assert_eq!(read.first(), Some(&11), "{sql}, file {file}");
            assert_eq!(read.len(), 14_989, "{sql}, file {file}");
            assert_eq!(error.as_deref(), Some(CAST_ERROR), "{sql}, file {file}");
        }
    });
}

#[test]
fn an_item_failing_on_a_skipped_row_does_not_fail_the_read() {
    each("skipped_item", |db, file| {
        for sql in [
            "SELECT CAST(note AS INTEGER) FROM t OFFSET 15000",
            "SELECT CAST(note AS INTEGER) FROM t WHERE v >= 14990 OFFSET 11",
            "SELECT CAST(note AS INTEGER) + 1 FROM t WHERE v >= 14990 OFFSET 11",
        ] {
            let read = ints(db, sql).unwrap_or_else(|e| panic!("{sql}, file {file}: {e}"));
            assert_eq!(read.len(), 5_000, "{sql}, file {file}");
        }
    });
}

#[test]
fn a_where_error_among_the_skipped_rows_fails_the_read() {
    each("skipped_error", |db, file| {
        let sql = "SELECT id FROM t WHERE CAST(note AS INTEGER) >= 0 OFFSET 16000";
        // The read opens; its first row is the error
        let mut rows = db
            .query(sql, ())
            .unwrap_or_else(|e| panic!("file {file}: opening failed: {e}"));
        let first = rows
            .next()
            .map(|row| row.map(|_| ()).map_err(|e| e.to_string()));
        assert_eq!(first, Some(Err(CAST_ERROR.to_string())), "file {file}");
    });
}

#[test]
fn an_offset_reads_error_stops_the_next_statement_of_its_call() {
    each("call", |db, file| {
        for offset in [10, 16000] {
            let call = format!(
                "SELECT id FROM t WHERE CAST(note AS INTEGER) >= 0 OFFSET {offset}; \
                 INSERT INTO effects VALUES (1)"
            );
            let stopped = db.execute(&call, ()).map(|_| ());
            assert_eq!(
                stopped.map_err(|e| e.to_string()),
                Err(CAST_ERROR.to_string()),
                "offset {offset}, file {file}"
            );
            let effects: i64 = db.query_one("SELECT COUNT(*) FROM effects", ()).unwrap();
            assert_eq!(effects, 0, "offset {offset}, file {file}");
        }
    });
}

#[test]
fn an_offset_is_applied_once_on_each_path() {
    each("once", |db, file| {
        let cases: [(&str, Vec<i64>); 6] = [
            ("SELECT id FROM t WHERE note <> '' OFFSET 20000", vec![]),
            ("SELECT id FROM t WHERE note <> '' OFFSET 25000", vec![]),
            (
                "SELECT id FROM t WHERE note <> '' OFFSET 19998",
                vec![19_999, 20_000],
            ),
            (
                "SELECT DISTINCT v % 3 FROM t WHERE note <> '' OFFSET 1",
                vec![2, 0],
            ),
            (
                "SELECT id FROM (SELECT id FROM t WHERE note <> '' OFFSET 19998) d \
                 UNION ALL SELECT id FROM t WHERE v <= 2",
                vec![19_999, 20_000, 1, 2],
            ),
            (
                "SELECT id FROM t WHERE v <= 3 \
                 UNION ALL SELECT id FROM t WHERE v >= 19999 OFFSET 2",
                vec![3, 19_999, 20_000],
            ),
        ];
        for (sql, expected) in cases {
            assert_eq!(ints(db, sql).unwrap(), expected, "{sql}, file {file}");
        }
        let every = ints(db, "SELECT id FROM t WHERE note <> '' OFFSET 0").unwrap();
        assert_eq!(every, (1..=20_000).collect::<Vec<_>>(), "file {file}");
    });
}

/// A subquery that stops at its first rows stops as it does without the
/// OFFSET: the later row's error is not read
#[test]
fn an_offset_subquery_stops_as_one_without_it() {
    each("subquery", |db, file| {
        let filtered = "SELECT id FROM t WHERE CAST(note AS INTEGER) >= 0";
        let exists: Result<bool> =
            db.query_one(&format!("SELECT EXISTS ({filtered} OFFSET 10)"), ());
        assert!(matches!(exists, Ok(true)), "file {file}: {exists:?}");
        for sql in [
            format!("SELECT ({filtered})"),
            format!("SELECT ({filtered} OFFSET 10)"),
        ] {
            let scalar = ints(db, &sql).map_err(|e| e.to_string());
            assert!(
                matches!(&scalar, Err(e) if e.contains("more than one row")),
                "{sql}, file {file}: {scalar:?}"
            );
        }
        // Sorted, the rows past the OFFSET still decide the scalar
        let sorted = "SELECT (SELECT v FROM t WHERE v <= 100 ORDER BY v DESC OFFSET";
        let two = ints(db, &format!("{sorted} 98)")).map_err(|e| e.to_string());
        assert!(
            matches!(&two, Err(e) if e.contains("more than one row")),
            "file {file}: {two:?}"
        );
        assert_eq!(
            ints(db, &format!("{sorted} 99)")).unwrap(),
            [1],
            "file {file}"
        );
        // With a LIMIT or an order the block reads as before: the third row's
        // error, never a cut at two rows
        let failing = "SELECT v FROM t WHERE v >= 14998 AND CAST(note AS INTEGER) >= 0";
        for sql in [
            format!("SELECT ({failing} LIMIT 100)"),
            format!("SELECT ({failing} LIMIT 100 OFFSET 1)"),
            format!("SELECT ({failing} ORDER BY v OFFSET 1)"),
            format!("SELECT ({failing} ORDER BY v LIMIT 100 OFFSET 1)"),
        ] {
            let scalar = ints(db, &sql).map_err(|e| e.to_string());
            assert_eq!(scalar, Err(CAST_ERROR.to_string()), "{sql}, file {file}");
        }
        // An EXISTS stops at its first row past the OFFSET, LIMIT or none
        for sql in [
            format!("SELECT EXISTS ({failing} LIMIT 100)"),
            format!("SELECT EXISTS ({failing} LIMIT 100 OFFSET 1)"),
        ] {
            let exists: Result<bool> = db.query_one(&sql, ());
            assert!(matches!(exists, Ok(true)), "{sql}, file {file}: {exists:?}");
        }
    });
}

/// An OFFSET a statement holds below its top reads every row before handing
/// one on, so the later row's error comes whatever reads the rows
#[test]
fn a_nested_offset_reads_its_rows_before_handing_one_on() {
    each("nested", |db, file| {
        let failing = "SELECT id FROM t WHERE CAST(note AS INTEGER) >= 0 OFFSET 1";
        // A view's query runs as it is made, before its table holds a row
        for sql in [
            "CREATE TABLE s (id INTEGER PRIMARY KEY, note TEXT)",
            "CREATE VIEW w AS SELECT id FROM s WHERE CAST(note AS INTEGER) >= 0 OFFSET 1",
            "INSERT INTO s SELECT id, note FROM t",
        ] {
            db.execute(sql, ()).unwrap();
        }
        db.execute("CREATE TABLE k (id INTEGER PRIMARY KEY)", ())
            .unwrap();
        db.execute("INSERT INTO k VALUES (3)", ()).unwrap();
        for sql in [
            format!("SELECT id FROM ({failing}) d LIMIT 1"),
            format!("SELECT id FROM (SELECT id FROM ({failing}) d) e LIMIT 1"),
            "SELECT id FROM w LIMIT 1".to_string(),
            format!("WITH c AS ({failing}) SELECT id FROM c LIMIT 1"),
            format!("SELECT id FROM ({failing}) d UNION ALL SELECT 0 LIMIT 2"),
            format!("SELECT 0 UNION ALL SELECT id FROM ({failing}) d LIMIT 2"),
            format!("SELECT d.id FROM ({failing}) d JOIN k ON k.id = d.id LIMIT 1"),
        ] {
            let read = ints(db, &sql).map_err(|e| e.to_string());
            assert_eq!(read, Err(CAST_ERROR.to_string()), "{sql}, file {file}");
        }
        // The second row breaks k's key after the error the read comes to
        let insert = db
            .execute(&format!("INSERT INTO k {failing}"), ())
            .map_err(|e| e.to_string());
        assert_eq!(insert, Err(CAST_ERROR.to_string()), "file {file}");
    });
}

/// A statement read whole by something other than its caller, a CTE, a
/// CREATE TABLE AS or an INSERT in a transaction, reads every row its WHERE
/// passes before any item is computed, so the WHERE error of a later row
/// comes before the item error of a kept one
#[test]
fn a_whole_read_inside_a_statement_raises_the_where_error_first() {
    each("whole_inside", |db, file| {
        for sql in [
            "CREATE TABLE p (id INTEGER PRIMARY KEY, a TEXT, b TEXT)",
            "INSERT INTO p VALUES (1, '1', '1'), (2, 'bad_item', '1'), (3, '3', 'bad_where')",
            "CREATE TABLE q (x INTEGER)",
        ] {
            db.execute(sql, ()).unwrap();
        }
        if file {
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        }
        let failing = "SELECT CAST(a AS INTEGER) AS x FROM p WHERE CAST(b AS INTEGER) > 0 OFFSET 1";
        let where_error = Err("type error: cannot cast TEXT 'bad_where' to INTEGER".to_string());
        for sql in [
            format!("WITH c(x) AS ({failing}) SELECT x FROM c"),
            format!("WITH c AS ({failing}) SELECT x FROM c UNION ALL SELECT x FROM c"),
            format!("WITH RECURSIVE c(x) AS ({failing}) SELECT x FROM c"),
        ] {
            let read = ints(db, &sql).map(|_| ()).map_err(|e| e.to_string());
            assert_eq!(read, where_error, "{sql}, file {file}");
        }
        let created = db
            .execute(&format!("CREATE TABLE z AS {failing}"), ())
            .map(|_| ())
            .map_err(|e| e.to_string());
        assert_eq!(created, where_error, "file {file}");
        let insert = format!("INSERT INTO q {failing}");
        for prepared in [false, true] {
            db.execute("BEGIN", ()).unwrap();
            let inserted = match prepared {
                false => db.execute(&insert, ()),
                true => db.prepare(&insert).and_then(|p| p.execute(())),
            };
            db.execute("ROLLBACK", ()).unwrap();
            let inserted = inserted.map(|_| ()).map_err(|e| e.to_string());
            assert_eq!(inserted, where_error, "prepared {prepared}, file {file}");
        }
        // The statement itself still skips its rows as they come
        let item_error = Err("type error: cannot cast TEXT 'bad_item' to INTEGER".to_string());
        for sql in [
            failing.to_string(),
            format!("WITH d(y) AS (SELECT 1) {failing}"),
        ] {
            let read = ints(db, &sql).map(|_| ()).map_err(|e| e.to_string());
            assert_eq!(read, item_error, "{sql}, file {file}");
        }
    });
}

#[test]
fn a_cached_offset_read_gives_the_rows_of_a_missed_one() {
    each("cache", |db, file| {
        let expected: Vec<i64> = (6..=500).collect();
        let stats = || {
            let stats = db.semantic_cache_stats().unwrap();
            (stats.exact_hits, stats.subsumption_hits, stats.misses)
        };
        // A `SELECT *` is kept: missed, then an exact hit, then narrowed from
        // a wider answer the cache keeps
        let star = "SELECT * FROM t WHERE v <= 500 OFFSET 5";
        db.clear_semantic_cache().unwrap();
        let (exact, narrowed, missed) = stats();
        assert_eq!(ints(db, star).unwrap(), expected, "file {file}");
        assert_eq!(stats(), (exact, narrowed, missed + 1), "file {file}");
        assert_eq!(ints(db, star).unwrap(), expected, "file {file}");
        assert_eq!(stats(), (exact + 1, narrowed, missed + 1), "file {file}");
        db.clear_semantic_cache().unwrap();
        let wide = db.query("SELECT * FROM t WHERE v <= 1000", ()).unwrap();
        assert_eq!(wide.count(), 1000, "file {file}");
        let (exact, narrowed, missed) = stats();
        assert_eq!(ints(db, star).unwrap(), expected, "file {file}");
        assert_eq!(stats(), (exact, narrowed + 1, missed), "file {file}");
        // A column list never reaches the cache: each read is the prepared one
        let columns = "SELECT id FROM t WHERE v <= 500 OFFSET 5";
        let before = stats();
        for _ in 0..2 {
            assert_eq!(ints(db, columns).unwrap(), expected, "file {file}");
        }
        assert_eq!(stats(), before, "file {file}");
    });
}

#[cfg(feature = "test-failpoints")]
mod deadline {
    use super::*;
    use stoolap::executor::DeadlineSite;
    use stoolap::test_failpoints::{
        count_deadline_charges, deadline_charges, keep_deadlines, pass_deadline_after_here,
        FailpointGuard,
    };
    use stoolap::Error;

    const READS: [&str; 2] = [
        "SELECT id FROM t WHERE CAST(note AS INTEGER) <= 14000 OFFSET 1000",
        "SELECT id FROM (SELECT * FROM t OFFSET 0) d \
         WHERE CAST(note AS INTEGER) <= 14000 OFFSET 1000",
    ];

    #[test]
    fn the_skipped_rows_are_charged_to_the_deadline() {
        let _guard = FailpointGuard::new();
        each("charged", |db, file| {
            for sql in READS {
                count_deadline_charges(DeadlineSite::Result);
                let mut rows = db.query_with_timeout(sql, (), 60_000).unwrap();
                let first = rows.next().map(|row| row.and_then(|row| row.get::<i64>(0)));
                let charged = deadline_charges();
                keep_deadlines();
                assert_eq!(first.unwrap().unwrap(), 1001, "{sql}, file {file}");
                assert!(charged > 1000, "{sql}, file {file}: {charged} charged");
            }
        });
    }

    #[test]
    fn a_deadline_passed_among_or_after_the_skipped_rows_stops_the_read() {
        let _guard = FailpointGuard::new();
        each("deadline", |db, file| {
            for sql in READS {
                // A derived source's row is charged by its own read and the
                // outer one, so 2,500 charges pass its 1,000 skipped rows too
                for (charges, given) in [(500, 0..1), (2500, 1..2500)] {
                    pass_deadline_after_here(DeadlineSite::Result, charges);
                    let read: Vec<_> = match db.query_with_timeout(sql, (), 60_000) {
                        Ok(rows) => rows.collect(),
                        Err(error) => vec![Err(error)],
                    };
                    keep_deadlines();
                    let rows = read.iter().filter(|row| row.is_ok()).count();
                    assert!(
                        matches!(read.last(), Some(Err(Error::QueryCancelled))),
                        "{sql}, {charges} charges, file {file}"
                    );
                    assert!(
                        given.contains(&rows),
                        "{sql}, {charges} charges, file {file}: {rows} rows"
                    );
                }
            }
        });
    }
}
