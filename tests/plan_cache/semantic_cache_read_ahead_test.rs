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

//! A read the semantic cache may keep reads its answer ahead up to the rows
//! an entry keeps: an answer within them is kept whatever the table's size,
//! a longer one comes whole, in its order, and is not kept

use stoolap::Database;

/// The rows one entry keeps
const ENTRY_ROWS: i64 = 10_000;

/// An answer whose rows go on past those read ahead
const PAST_ENTRY_ROWS: i64 = ENTRY_ROWS + 1_500;

/// A table `t` of `rows` rows, `v` and `note` the row's id, in memory or
/// in a file database with its rows in volumes
fn table(name: &str, file: bool, rows: i64, dir: &tempfile::TempDir) -> Database {
    let db = match file {
        false => Database::open(&format!("memory://semantic_read_ahead_{name}")).unwrap(),
        true => Database::open(&format!("file://{}", dir.path().display())).unwrap(),
    };
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER, note TEXT)",
        (),
    )
    .unwrap();
    db.execute(
        &format!(
            "INSERT INTO t SELECT value, value, CAST(value AS TEXT) FROM generate_series(1, {rows})"
        ),
        (),
    )
    .unwrap();
    if file {
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    db
}

fn ids(db: &Database, sql: &str) -> Vec<i64> {
    db.query(sql, ())
        .unwrap()
        .map(|row| row.unwrap().get::<i64>(0).unwrap())
        .collect()
}

fn hits(db: &Database) -> u64 {
    db.semantic_cache_stats().unwrap().hits
}

const DATE_AT_MIDNIGHT: &str = "DATE '2024-01-01' = TIMESTAMP '2024-01-01 00:00:00'";

#[test]
fn a_constant_comparison_does_not_change_a_limited_join_probe_cache_key() {
    for file in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let db = table("constant_comparison_join_probe", file, ENTRY_ROWS, &dir);
        let sql = format!(
            "WITH probe AS (SELECT * FROM t WHERE v < 2 OR {DATE_AT_MIDNIGHT}), \
                  build AS (SELECT * FROM t WHERE v < 2) \
             SELECT p.id FROM probe p INNER JOIN build b ON p.id = b.id LIMIT 2"
        );
        let before = db.semantic_cache_stats().unwrap();
        let rows = ids(&db, &sql);
        let after = db.semantic_cache_stats().unwrap();
        assert_eq!(
            rows,
            [1],
            "file {file}, exact hits {}, misses {}",
            after.exact_hits - before.exact_hits,
            after.misses - before.misses
        );
    }
}

#[test]
fn a_constant_comparison_does_not_change_the_cache_key_between_statements() {
    for file in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let db = table("constant_comparison_two_statements", file, 3, &dir);
        assert_eq!(
            ids(
                &db,
                &format!("SELECT * FROM t WHERE v < 2 OR {DATE_AT_MIDNIGHT}")
            ),
            [1, 2, 3],
            "file {file}"
        );
        let before = db.semantic_cache_stats().unwrap();
        let rows = ids(&db, "SELECT * FROM t WHERE v < 2");
        let after = db.semantic_cache_stats().unwrap();
        assert_eq!(
            rows,
            [1],
            "file {file}, exact hits {}, misses {}",
            after.exact_hits - before.exact_hits,
            after.misses - before.misses
        );
    }
}

#[test]
fn a_small_safe_probe_of_a_limited_hash_join_is_kept() {
    let dir = tempfile::tempdir().unwrap();
    let db = table("small_safe_join_probe", false, ENTRY_ROWS, &dir);
    db.execute("CREATE INDEX t_by_v ON t(v)", ()).unwrap();
    let stmt = db
        .prepare(
            "WITH young AS (SELECT * FROM t WHERE v < 1500), \
                  rich AS (SELECT * FROM t WHERE note > '0') \
             SELECT y.id, r.id FROM young y INNER JOIN rich r ON y.id = r.id LIMIT 50",
        )
        .unwrap();
    let read = || {
        let rows = stmt.query(()).unwrap();
        assert_eq!(
            rows.map(|row| {
                let row = row.unwrap();
                let id = row.get::<i64>(0).unwrap();
                assert_eq!(row.get::<i64>(1).unwrap(), id);
                assert!((1..1500).contains(&id));
                id
            })
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
            50
        );
    };
    read();
    let before = db.semantic_cache_stats().unwrap();
    read();
    let after = db.semantic_cache_stats().unwrap();
    assert_eq!(
        (
            after.exact_hits - before.exact_hits,
            after.misses - before.misses
        ),
        (2, 0)
    );
}

#[test]
fn a_limited_hash_join_does_not_read_a_fallible_or_large_probe_ahead() {
    for file in [false, true] {
        for (rows, predicate) in [
            (ENTRY_ROWS, "v < 1500 AND CAST(note AS INTEGER) >= 1"),
            (ENTRY_ROWS + 1, "v < 1500"),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let db = table("limited_hash_join_probe_guard", file, rows, &dir);
            db.execute("UPDATE t SET note = 'bad' WHERE id = 1200", ())
                .unwrap();
            let sql = format!(
                "WITH young AS (SELECT * FROM t WHERE {predicate}), \
                      rich AS (SELECT * FROM t WHERE note > '0' AND v < 2000) \
                 SELECT y.id FROM young y INNER JOIN rich r ON y.id = r.id LIMIT 50"
            );
            let stmt = db.prepare(&sql).unwrap();
            let read = || {
                let count = stmt
                    .query(())
                    .unwrap()
                    .try_fold(0, |n, row| row.map(|_| n + 1))
                    .unwrap();
                assert_eq!(count, 50, "file {file}, {predicate}");
            };
            read();
            let before = db.semantic_cache_stats().unwrap();
            read();
            let after = db.semantic_cache_stats().unwrap();
            assert_eq!(
                (
                    after.exact_hits - before.exact_hits,
                    after.misses - before.misses
                ),
                (1, 1),
                "file {file}, {predicate}"
            );
        }
    }
}

#[test]
fn answers_within_the_entry_rows_are_kept_and_a_longer_one_comes_whole() {
    for file in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let db = table("sizes", file, ENTRY_ROWS + 2_000, &dir);
        for (rows, kept) in [
            (ENTRY_ROWS - 1, true),
            (ENTRY_ROWS, true),
            (ENTRY_ROWS + 1, false),
            (PAST_ENTRY_ROWS, false),
        ] {
            let sql = format!("SELECT * FROM t WHERE v <= {rows}");
            let whole: Vec<i64> = (1..=rows).collect();
            assert_eq!(ids(&db, &sql), whole, "{rows} rows, file {file}");
            let before = hits(&db);
            assert_eq!(ids(&db, &sql), whole, "{rows} rows again, file {file}");
            assert_eq!(
                hits(&db) > before,
                kept,
                "{rows} rows kept: {kept}, file {file}"
            );
        }
    }
}

#[test]
fn a_small_answer_over_a_table_past_the_entry_rows_is_kept() {
    for file in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let db = table("large", file, 110_000, &dir);
        let sql = "SELECT * FROM t WHERE v <= 50";
        assert_eq!(ids(&db, sql), (1..=50).collect::<Vec<_>>());
        let before = hits(&db);
        assert_eq!(ids(&db, sql), (1..=50).collect::<Vec<_>>());
        assert!(hits(&db) > before, "a hit on the second read, file {file}");
    }
}

#[test]
fn an_offset_is_skipped_once_from_the_answer_read_ahead() {
    for file in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let db = table("offset", file, ENTRY_ROWS + 2_000, &dir);
        let longer = PAST_ENTRY_ROWS;
        assert_eq!(
            ids(
                &db,
                &format!("SELECT * FROM t WHERE v <= {longer} OFFSET 3")
            ),
            (4..=longer).collect::<Vec<_>>(),
            "past the entry rows, file {file}"
        );
        assert_eq!(
            ids(&db, "SELECT * FROM t WHERE v <= 500 OFFSET 3"),
            (4..=500).collect::<Vec<_>>(),
            "within them, file {file}"
        );
        let before = hits(&db);
        assert_eq!(
            ids(&db, "SELECT * FROM t WHERE v <= 500"),
            (1..=500).collect::<Vec<_>>(),
            "the entry holds the whole answer, file {file}"
        );
        assert!(hits(&db) > before, "a hit, file {file}");
    }
}

#[test]
fn a_set_operation_branch_reads_its_whole_answer() {
    let dir = tempfile::tempdir().unwrap();
    let db = table("union", false, ENTRY_ROWS + 2_000, &dir);
    let longer = PAST_ENTRY_ROWS;
    let union = |rows: i64| {
        let mut got = ids(
            &db,
            &format!("SELECT * FROM t WHERE v <= {rows} UNION ALL SELECT * FROM t WHERE v <= 2"),
        );
        got.sort_unstable();
        got
    };
    let mut want: Vec<i64> = (1..=longer).chain([1, 2]).collect();
    want.sort_unstable();
    assert_eq!(union(longer), want, "past the entry rows");
    let mut want: Vec<i64> = (1..=500).chain([1, 2]).collect();
    want.sort_unstable();
    assert_eq!(union(500), want, "within them");
    let before = hits(&db);
    assert_eq!(
        ids(&db, "SELECT * FROM t WHERE v <= 500"),
        (1..=500).collect::<Vec<_>>()
    );
    assert!(hits(&db) > before, "the branch's answer was kept");
}

#[test]
fn a_join_side_within_the_entry_rows_is_kept_and_a_longer_one_is_read_whole() {
    for file in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let db = table("join", file, 110_000, &dir);
        db.execute("CREATE TABLE p (id INTEGER PRIMARY KEY)", ())
            .unwrap();
        db.execute("INSERT INTO p SELECT value FROM generate_series(1, 5)", ())
            .unwrap();
        // Every column of the side is read, so a side in volumes gives whole rows
        let join = |rows: i64| {
            let sql = format!(
                "SELECT p.id, t.* FROM p JOIN t ON t.v % 5 + 1 = p.id WHERE t.id <= {rows}"
            );
            let mut side: Vec<i64> = db
                .query(&sql, ())
                .unwrap()
                .map(|row| row.unwrap().get::<i64>(1).unwrap())
                .collect();
            side.sort_unstable();
            side
        };
        for (rows, kept) in [(500, true), (PAST_ENTRY_ROWS, false)] {
            let whole: Vec<i64> = (1..=rows).collect();
            assert_eq!(join(rows), whole, "{rows} side rows, file {file}");
            let before = hits(&db);
            assert_eq!(join(rows), whole, "{rows} side rows again, file {file}");
            assert_eq!(
                hits(&db) > before,
                kept,
                "{rows} side rows kept: {kept}, file {file}"
            );
        }
    }
}

#[test]
fn an_error_within_the_rows_read_ahead_comes_from_the_query_and_keeps_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let db = table("error", false, 5_000, &dir);
    db.execute("UPDATE t SET note = 'x' WHERE id = 300", ())
        .unwrap();
    let sql = "SELECT * FROM t WHERE CAST(note AS INTEGER) <= 1000";
    assert!(db.query(sql, ()).is_err(), "the cast fails at row 300");
    assert!(db.query(sql, ()).is_err(), "and again: nothing was kept");
}

const LONG_CAST: &str = "SELECT * FROM t WHERE CAST(note AS INTEGER) > 0";
const LONG_CAST_ERROR: &str = "type error: cannot cast TEXT 'bad' to INTEGER";
const LONG_CAST_ROWS: i64 = 12_000;

fn late_cast_table(name: &str, file: bool, dir: &tempfile::TempDir) -> Database {
    let db = table(name, file, LONG_CAST_ROWS, dir);
    db.execute("UPDATE t SET note = 'bad' WHERE id = 12000", ())
        .unwrap();
    db.execute("CREATE TABLE effects (v INTEGER)", ()).unwrap();
    if file {
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    db
}

#[test]
fn a_cast_error_past_read_ahead_stops_the_next_statement() {
    for file in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let db = late_cast_table("program_cast", file, &dir);
        let call = format!("{LONG_CAST}; INSERT INTO effects VALUES (1)");
        let stopped = db.execute(&call, ());
        let effects: i64 = db.query_one("SELECT COUNT(*) FROM effects", ()).unwrap();
        assert_eq!(
            (
                stopped.map_err(|error| error.to_string()).err().as_deref(),
                effects
            ),
            (Some(LONG_CAST_ERROR), 0),
            "file {file}"
        );
    }
}

#[test]
fn a_cast_error_past_read_ahead_stops_a_named_program() {
    for file in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let db = late_cast_table("named_program_cast", file, &dir);
        let call = format!("{LONG_CAST}; INSERT INTO effects VALUES (:effect)");
        let stopped = db.execute_named(&call, stoolap::named_params! { effect: 1 });
        let effects: i64 = db.query_one("SELECT COUNT(*) FROM effects", ()).unwrap();
        assert_eq!(
            (
                stopped.map_err(|error| error.to_string()).err().as_deref(),
                effects
            ),
            (Some(LONG_CAST_ERROR), 0),
            "file {file}"
        );
    }
}

#[test]
fn a_cast_error_stops_the_next_statement_in_a_transaction() {
    for file in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let db = late_cast_table("transaction_program_cast", file, &dir);
        let mut tx = db.begin().unwrap();
        let call = format!("{LONG_CAST}; INSERT INTO effects VALUES (1)");
        let stopped = tx.execute(&call, ());
        let effects: i64 = tx.query_one("SELECT COUNT(*) FROM effects", ()).unwrap();
        assert_eq!(
            (
                stopped.map_err(|error| error.to_string()).err().as_deref(),
                effects
            ),
            (Some(LONG_CAST_ERROR), 0),
            "file {file}"
        );
    }
}

#[test]
fn a_final_select_still_reports_its_late_error_when_read() {
    for file in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let db = late_cast_table("final_program_cast", file, &dir);
        let program = format!("SELECT 1; {LONG_CAST}");
        for sql in [LONG_CAST, &program] {
            let mut rows = db.query(sql, ()).unwrap();
            for _ in 1..LONG_CAST_ROWS {
                rows.next().unwrap().unwrap();
            }
            match rows.next() {
                Some(Err(error)) => assert_eq!(error.to_string(), LONG_CAST_ERROR),
                _ => panic!("expected a CAST error at row {LONG_CAST_ROWS}, file {file}: {sql}"),
            }
            assert!(rows.next().is_none());
        }
    }
}

#[test]
fn a_closed_answer_past_the_entry_rows_gives_no_more_rows() {
    for file in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let db = table("close", file, ENTRY_ROWS + 2_000, &dir);
        let executor = stoolap::Executor::new(std::sync::Arc::clone(db.engine()));
        let ctx = stoolap::ExecutionContext::new();
        let sql = format!("SELECT * FROM t WHERE v <= {PAST_ENTRY_ROWS}");
        // Closed among the rows read ahead, then among those read after them
        for read in [5, ENTRY_ROWS as usize + 5] {
            let mut rows = executor.execute_with_context(&sql, &ctx).unwrap();
            for _ in 0..read {
                assert!(rows.next());
            }
            rows.close().unwrap();
            assert!(!rows.next(), "a row after close, {read} read, file {file}");
        }
    }
}

#[cfg(feature = "test-failpoints")]
mod deadline {
    use super::*;
    use stoolap::executor::DeadlineSite;
    use stoolap::test_failpoints::{
        keep_deadlines, key_read_paths_taken, pass_deadline_after_here, pass_deadline_at_here,
        pass_deadline_checks_here, reset_key_read_paths, FailpointGuard,
    };
    use stoolap::Error;

    #[test]
    fn a_deadline_in_small_safe_join_probe_read_ahead_stops_the_call() {
        let _guard = FailpointGuard::new();
        for file in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let db = table("small_safe_join_probe_deadline", file, ENTRY_ROWS, &dir);
            let rich = "SELECT * FROM t WHERE note = '1'";
            assert_eq!(ids(&db, rich), vec![1]);
            let sql = "WITH young AS (SELECT * FROM t WHERE v < 1500), \
                            rich AS (SELECT * FROM t WHERE note = '1') \
                       SELECT y.id FROM young y INNER JOIN rich r ON y.id = r.id LIMIT 1";
            db.prepare(sql).unwrap();
            pass_deadline_after_here(DeadlineSite::Result, 100);
            let stopped = db.query_with_timeout(sql, (), 60_000);
            keep_deadlines();
            assert!(
                matches!(stopped, Err(Error::QueryCancelled)),
                "file {file}: {:?}",
                stopped.err()
            );
        }
    }

    /// A limited join that takes no hash key from its ON stops at its first
    /// joined row within a budget of result rows its probe's 1,499 would
    /// pass; a join the plan reads whole does not
    #[test]
    fn a_limited_join_that_hashes_on_no_key_stops_without_reading_its_probe_ahead() {
        let _guard = FailpointGuard::new();
        for file in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let db = table("limited_join_no_key_probe", file, ENTRY_ROWS, &dir);
            let rich = "SELECT * FROM t WHERE note = '1'";
            assert_eq!(ids(&db, rich), vec![1]);
            for (on, stops) in [
                ("y.id = r.id OR y.v = r.v", true),
                ("y.id + 0 = r.id + 0", true),
                ("y.id <= r.id", false),
            ] {
                let sql = format!(
                    "WITH young AS (SELECT * FROM t WHERE v < 1500), \
                          rich AS (SELECT * FROM t WHERE note = '1') \
                     SELECT y.id FROM young y INNER JOIN rich r ON {on} LIMIT 1"
                );
                db.prepare(&sql).unwrap();
                pass_deadline_after_here(DeadlineSite::Result, 100);
                let read = db.query_with_timeout(&sql, (), 60_000).and_then(|rows| {
                    rows.map(|row| row.map(|_| ()))
                        .collect::<Result<Vec<_>, _>>()
                });
                keep_deadlines();
                match (read, stops) {
                    (Ok(rows), true) => assert_eq!(rows.len(), 1, "file {file}, {on}"),
                    (Err(Error::QueryCancelled), false) => {}
                    (read, _) => panic!("file {file}, {on}: {read:?}"),
                }
            }
        }
    }

    #[test]
    fn a_deadline_within_the_rows_read_ahead_comes_from_the_query_and_keeps_nothing() {
        let _guard = FailpointGuard::new();
        let dir = tempfile::tempdir().unwrap();
        let db = table("deadline_within", false, 5_000, &dir);
        let sql = "SELECT * FROM t WHERE v <= 1000";
        pass_deadline_after_here(DeadlineSite::Result, 100);
        let stopped = db.query_with_timeout(sql, (), 60_000);
        keep_deadlines();
        assert!(
            matches!(stopped, Err(Error::QueryCancelled)),
            "the query is stopped: {:?}",
            stopped.err()
        );
        let before = hits(&db);
        assert_eq!(ids(&db, sql).len(), 1000);
        assert_eq!(hits(&db), before, "nothing was kept");
    }

    #[test]
    fn a_deadline_after_read_ahead_stops_the_next_statement() {
        let _guard = FailpointGuard::new();
        for file in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let db = table("program_deadline", file, LONG_CAST_ROWS, &dir);
            db.execute("CREATE TABLE effects (v INTEGER)", ()).unwrap();
            // Buffered rows are charged by the scanner, read-ahead and replay.
            pass_deadline_after_here(DeadlineSite::Result, 3 * (ENTRY_ROWS as usize + 1) + 1);
            let stopped = db.query_with_timeout(
                "SELECT * FROM t WHERE v > 0; INSERT INTO effects VALUES (1)",
                (),
                60_000,
            );
            keep_deadlines();
            let effects: i64 = db.query_one("SELECT COUNT(*) FROM effects", ()).unwrap();
            assert!(
                matches!(stopped, Err(Error::QueryCancelled)) && effects == 0,
                "file {file}: error {:?}, effects {effects}",
                stopped.err()
            );
        }
    }

    #[test]
    fn a_deadline_past_the_rows_read_ahead_still_stops_the_read() {
        let _guard = FailpointGuard::new();
        let dir = tempfile::tempdir().unwrap();
        let db = table("deadline_past", false, 40_000, &dir);
        let sql = "SELECT * FROM t WHERE v <= 30000";
        let mut rows = db.query_with_timeout(sql, (), 60_000).unwrap();
        // The rows read ahead, then the rest of the read past its deadline
        for _ in 0..=ENTRY_ROWS {
            rows.next().unwrap().unwrap();
        }
        pass_deadline_at_here(DeadlineSite::Result);
        let read: Vec<_> = rows.collect();
        keep_deadlines();
        assert!(
            matches!(read.last(), Some(Err(Error::QueryCancelled))),
            "the read ends at its deadline"
        );
        assert!(
            read.len() < 100,
            "{} rows read past those read ahead",
            read.len()
        );
    }

    #[test]
    fn a_deadline_stops_the_materialized_tail_of_a_pk_member_read() {
        let _guard = FailpointGuard::new();
        let dir = tempfile::tempdir().unwrap();
        let db = table("deadline_pk_tail", false, 12_000, &dir);
        let keys = (1..=12_000)
            .map(|id| id.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let sql = format!("SELECT * FROM t WHERE id IN ({keys})");

        for consumed in [ENTRY_ROWS + 2, 12_000] {
            reset_key_read_paths();
            let mut rows = db.query_with_timeout(&sql, (), 60_000).unwrap();
            assert!(key_read_paths_taken().contains(&"key_members"));
            for _ in 0..consumed {
                rows.next().unwrap().unwrap();
            }
            if consumed == 12_000 {
                pass_deadline_checks_here();
            } else {
                pass_deadline_at_here(DeadlineSite::Result);
            }
            let next = rows.next();
            keep_deadlines();
            assert!(
                matches!(next, Some(Err(Error::QueryCancelled))),
                "deadline after {consumed} rows"
            );
            assert!(rows.next().is_none());
        }
    }

    #[test]
    fn a_deadline_passed_within_a_short_hit_ends_its_read() {
        let _guard = FailpointGuard::new();
        for file in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let db = table("deadline_short_hit", file, 1_000, &dir);
            // An exact hit, then a narrowed one, of three rows each
            for (warm, sql) in [
                (
                    "SELECT * FROM t WHERE v <= 3",
                    "SELECT * FROM t WHERE v <= 3",
                ),
                (
                    "SELECT * FROM t WHERE v <= 9",
                    "SELECT * FROM t WHERE v <= 3",
                ),
            ] {
                db.clear_semantic_cache().unwrap();
                assert!(db.query(warm, ()).unwrap().count() > 0);
                let before = hits(&db);
                let mut answer = db.query_with_timeout(sql, (), 60_000).unwrap();
                assert_eq!(hits(&db), before + 1, "{warm}, file {file}: a hit");
                assert!(answer.next().unwrap().is_ok());
                pass_deadline_checks_here();
                let read: Vec<_> = answer.collect();
                keep_deadlines();
                assert!(
                    matches!(read.last(), Some(Err(Error::QueryCancelled))),
                    "{warm}, file {file}: the hit ends at its deadline, {} read",
                    read.len()
                );
            }
        }
    }

    #[test]
    fn a_deadline_passed_within_a_whole_narrowed_hit_stops_the_query() {
        let _guard = FailpointGuard::new();
        for file in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let db = table("deadline_narrowed_hit", file, 1_000, &dir);
            assert_eq!(ids(&db, "SELECT * FROM t WHERE v <= 9").len(), 9);
            let before = hits(&db);
            // The statement reads every row: they are judged before it returns
            pass_deadline_at_here(DeadlineSite::Result);
            let stopped = db.query_with_timeout("SELECT * FROM t WHERE v <= 3", (), 60_000);
            keep_deadlines();
            assert!(
                matches!(stopped, Err(Error::QueryCancelled)),
                "file {file}: the query is stopped: {:?}",
                stopped.err()
            );
            assert_eq!(hits(&db), before + 1, "file {file}: a hit");
        }
    }

    #[test]
    fn a_deadline_passed_after_the_query_stops_the_rows_read_ahead() {
        let _guard = FailpointGuard::new();
        for file in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let db = table("deadline_after", file, 110_000, &dir);
            // One kept, one past the rows an entry keeps
            for rows in [9_000, PAST_ENTRY_ROWS] {
                let sql = format!("SELECT * FROM t WHERE v <= {rows}");
                let answer = db.query_with_timeout(&sql, (), 60_000).unwrap();
                pass_deadline_at_here(DeadlineSite::Result);
                let read: Vec<_> = answer.collect();
                keep_deadlines();
                assert!(
                    matches!(read.last(), Some(Err(Error::QueryCancelled))),
                    "{rows} rows, file {file}: the read ends at its deadline"
                );
                assert!(
                    read.len() < 100,
                    "{rows} rows, file {file}: {} read",
                    read.len()
                );
            }
            // The 9,000 rows kept answer the same read and a narrower one
            for sql in [
                "SELECT * FROM t WHERE v <= 9000",
                "SELECT * FROM t WHERE v <= 5000",
            ] {
                let before = hits(&db);
                let answer = db.query_with_timeout(sql, (), 60_000).unwrap();
                assert_eq!(hits(&db), before + 1, "{sql}, file {file}: a hit");
                pass_deadline_at_here(DeadlineSite::Result);
                let read: Vec<_> = answer.collect();
                keep_deadlines();
                assert!(
                    matches!(read.first(), Some(Err(Error::QueryCancelled))),
                    "{sql}, file {file}: the hit stops at its deadline, {} read",
                    read.len()
                );
            }
        }
    }
}
