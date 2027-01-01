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

//! AS OF TIMESTAMP on a system-versioned table answers with the rows of
//! that time from the table and its history table: with hot, sealed and
//! compacted rows, after a reopen, and whatever was committed since

use std::path::Path;
use std::sync::atomic::Ordering;

use stoolap::core::Value;
use stoolap::executor::DeadlineSite;
use stoolap::test_failpoints::{self as fp, FailpointGuard};
use stoolap::{Database, Error};

use crate::oracle;

const RECORDED: oracle::Answers = crate::answers!("versioning_as_of");

fn open(dir: &Path) -> Database {
    let dsn = format!(
        "file://{}?checkpoint_interval=0&checkpoint_on_close=off&compact_threshold=100",
        dir.display()
    );
    Database::open(&dsn).unwrap_or_else(|e| panic!("the open failed: {e}"))
}

fn run(db: &Database, sql: &str) {
    db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
}

/// The rows of `sql`, whose every `$1` is `time`, or its error
fn answer(db: &Database, sql: &str, time: i64) -> Result<Vec<String>, String> {
    let rows = db.query(sql, (time,)).map_err(|e| e.to_string())?;
    rows.map(|row| {
        let row = row.map_err(|e| e.to_string())?;
        let cells = (0..row.len()).map(|at| row.get_value(at).unwrap().to_string());
        Ok(cells.collect::<Vec<_>>().join("|"))
    })
    .collect()
}

fn rows(db: &Database, sql: &str, time: i64) -> Vec<String> {
    answer(db, sql, time).unwrap_or_else(|e| panic!("{sql} at {time}: {e}"))
}

fn check_recorded(db: &Database, sql: &str, time: i64, unordered: bool) {
    let result = db.query(sql, (time,)).unwrap();
    let columns = result.columns().join("|");
    let mut values: Vec<_> = result
        .map(|row| {
            row.unwrap()
                .as_row()
                .iter()
                .map(|value| format!("{}:{value}", value.data_type()))
                .collect::<Vec<_>>()
                .join("|")
        })
        .collect();
    if unordered {
        values.sort_unstable();
    }
    values.insert(0, columns);
    assert_eq!(oracle::check(&RECORDED, sql, &values), None);
}

/// The one time `sql` selects, in nanoseconds
fn nanos(db: &Database, sql: &str) -> i64 {
    let row = db.query(sql, ()).unwrap().next().unwrap().unwrap();
    match row.get_value(0) {
        Some(Value::Timestamp(at)) => at.timestamp_nanos_opt().unwrap(),
        other => panic!("{sql}: {other:?}"),
    }
}

/// The time of the last commit that wrote `t`
fn last_commit(db: &Database) -> i64 {
    nanos(
        db,
        "SELECT MAX(at) FROM (SELECT MAX(valid_from) AS at FROM t \
         UNION ALL SELECT MAX(valid_to) FROM t_history) u",
    )
}

/// The writes of `t`, a commit each, and the rows it holds after them
const COMMITS: [(&str, &[&str]); 8] = [
    (
        "INSERT INTO t VALUES (1, 10, 'a'), (2, 20, 'b'), (3, 30, 'c')",
        &["1|10|a", "2|20|b", "3|30|c"],
    ),
    (
        "UPDATE t SET n = 11 WHERE id = 1",
        &["1|11|a", "2|20|b", "3|30|c"],
    ),
    ("DELETE FROM t WHERE id = 2", &["1|11|a", "3|30|c"]),
    (
        "INSERT INTO t VALUES (2, 21, 'd')",
        &["1|11|a", "2|21|d", "3|30|c"],
    ),
    (
        "UPDATE t SET id = 4 WHERE id = 3",
        &["1|11|a", "2|21|d", "4|30|c"],
    ),
    (
        "UPDATE t SET n = n + 1, s = NULL",
        &["1|12|NULL", "2|22|NULL", "4|31|NULL"],
    ),
    ("DELETE FROM t", &[]),
    ("INSERT INTO t VALUES (1, 10, 'a')", &["1|10|a"]),
];

/// Each answer of `t` at `time`, which held `held`
fn check_time(db: &Database, time: i64, held: &[&str], when: &str) {
    let with = |part: &str| -> Vec<&str> {
        (held.iter().copied())
            .filter(|row| format!("|{row}|").contains(part))
            .collect()
    };
    let all = "SELECT id, n, s FROM t AS OF TIMESTAMP $1 ORDER BY id";
    assert_eq!(rows(db, all, time), held, "{when}");
    let mut unordered = rows(db, "SELECT * FROM t AS OF TIMESTAMP $1", time);
    unordered.sort_unstable();
    let mut expected = held.to_vec();
    expected.sort_unstable();
    assert_eq!(unordered, expected, "{when}: without ORDER BY");
    for id in 1..=4 {
        let of_key = with(&format!("|{id}|"));
        let of_key: Vec<_> = (of_key.into_iter())
            .filter(|row| row.starts_with(&id.to_string()))
            .collect();
        for sql in [
            format!("SELECT id, n, s FROM t AS OF TIMESTAMP $1 WHERE id = {id}"),
            format!("SELECT x.* FROM t AS OF TIMESTAMP $1 x WHERE x.id = {id} AND x.n > 0"),
            format!("SELECT * FROM (SELECT * FROM t AS OF TIMESTAMP $1) d WHERE id = {id}"),
        ] {
            assert_eq!(rows(db, &sql, time), of_key, "{when}: {sql}");
        }
        let read = format!("SELECT (SELECT n FROM t AS OF TIMESTAMP $1 WHERE id = {id})");
        let n = (of_key.first()).map_or("NULL", |row| row.split('|').nth(1).unwrap());
        assert_eq!(rows(db, &read, time), [n], "{when}: {read}");
    }
    let by_n = "SELECT id, n, s FROM t AS OF TIMESTAMP $1 WHERE n = 21";
    assert_eq!(rows(db, by_n, time), with("|21|"), "{when}");
    let in_s = "SELECT id, n, s FROM t AS OF TIMESTAMP $1 WHERE s IN ('b', 'd')";
    let of_s: Vec<_> = with("|b|").into_iter().chain(with("|d|")).collect();
    assert_eq!(rows(db, in_s, time), of_s, "{when}");
    let counts = "SELECT COUNT(*), (SELECT COUNT(*) FROM t AS OF TIMESTAMP $1 a \
                  JOIN t AS OF TIMESTAMP $1 b ON a.id = b.id) FROM t AS OF TIMESTAMP $1";
    let count = held.len();
    assert_eq!(
        rows(db, counts, time),
        [format!("{count}|{count}")],
        "{when}"
    );
}

/// The times just before and at each commit of [`COMMITS`], with the rows
/// of each
fn check_commits(db: &Database, stamps: &[i64], when: &str) {
    let before = std::iter::once(&[][..]).chain(COMMITS.iter().map(|(_, held)| *held));
    for ((&stamp, before), (sql, held)) in stamps.iter().zip(before).zip(COMMITS) {
        check_time(db, stamp - 1, before, &format!("{when}, before {sql}"));
        check_time(db, stamp, held, &format!("{when}, after {sql}"));
    }
}

const CREATE: &str =
    "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER, s TEXT) WITH SYSTEM VERSIONING";

#[test]
fn as_of_skips_order_only_for_an_unordered_row_consumer() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    run(&db, CREATE);
    run(
        &db,
        "INSERT INTO t VALUES (1, 0, 'a'), (2, 0, 'b'), (3, 0, 'c')",
    );
    let time = last_commit(&db);
    run(&db, "UPDATE t SET n = 1 WHERE id = 2");
    for seal in [false, true] {
        if seal {
            run(&db, "PRAGMA CHECKPOINT");
        }
        for (sql, unordered) in [
            ("SELECT id FROM t AS OF TIMESTAMP $1", true),
            ("SELECT id FROM t AS OF TIMESTAMP $1 ORDER BY n DESC", false),
            ("SELECT id FROM t AS OF TIMESTAMP $1 ORDER BY id", false),
        ] {
            check_recorded(&db, sql, time, unordered);
        }
        for (sql, path, expected) in [
            (
                "SELECT id FROM t AS OF TIMESTAMP $1",
                "unordered",
                &["1", "2", "3"][..],
            ),
            (
                "SELECT id FROM t AS OF TIMESTAMP $1 ORDER BY n DESC",
                "key_order",
                &["1", "2", "3"],
            ),
            (
                "SELECT id FROM t AS OF TIMESTAMP $1 ORDER BY id",
                "ordered_rows",
                &["1", "2", "3"],
            ),
            (
                "SELECT -id AS id FROM t AS OF TIMESTAMP $1 ORDER BY id",
                "key_order",
                &["-3", "-2", "-1"],
            ),
            (
                "SELECT id FROM t AS OF TIMESTAMP $1 ORDER BY id DESC",
                "key_order",
                &["3", "2", "1"],
            ),
            (
                "SELECT id FROM t AS OF TIMESTAMP $1 ORDER BY n DESC LIMIT 1 OFFSET 1",
                "key_order",
                &["2"],
            ),
            (
                "SELECT id, ROW_NUMBER() OVER (ORDER BY n) FROM t AS OF TIMESTAMP $1 ORDER BY id",
                "key_order",
                &["1|1", "2|2", "3|3"],
            ),
            (
                "SELECT d.id FROM (SELECT id FROM t AS OF TIMESTAMP $1 LIMIT 1) d",
                "key_order",
                &["1"],
            ),
        ] {
            let mut got = rows(&db, sql, time);
            if path == "unordered" {
                got.sort_unstable();
            }
            assert_eq!(got, expected, "{sql}");
            let plan = rows(&db, &format!("EXPLAIN ANALYZE {sql}"), time);
            assert!(
                plan.iter()
                    .any(|line| line.contains(&format!("as_of.{path}"))),
                "{sql}: {plan:?}"
            );
            assert_eq!(
                plan.iter().any(|line| line.contains("as_of.ordered_rows")),
                path == "ordered_rows",
                "{sql}: {plan:?}"
            );
            if path == "unordered" {
                assert!(
                    plan.iter().any(|line| line.contains("as_of.owned_rows")),
                    "{sql}: {plan:?}"
                );
            }
            if matches!(path, "unordered" | "ordered_rows") {
                fp::pass_deadline_at_here(DeadlineSite::Scan);
                let error = db.query_with_timeout(sql, (time,), 3_600_000).err();
                fp::keep_deadlines();
                assert!(
                    matches!(error, Some(Error::QueryCancelled)),
                    "{sql}: {error:?}"
                );
            }
        }
    }
}

#[test]
fn as_of_merges_typed_aggregates_over_the_same_view() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    run(&db, CREATE);
    run(
        &db,
        "INSERT INTO t VALUES (1, 4, 'a'), (2, 8, 'b'), (3, NULL, 'c')",
    );
    let past = last_commit(&db);
    run(&db, "UPDATE t SET n = 11 WHERE id = 2");
    run(&db, "PRAGMA CHECKPOINT");
    run(&db, "UPDATE t SET n = 24 WHERE id = 1");
    let live = last_commit(&db);

    let stats = "SELECT COUNT(*), SUM(n), AVG(n), MIN(n), MAX(n) FROM t AS OF TIMESTAMP $1";
    check_recorded(&db, stats, past, false);
    for (sql, time, expected, grouped) in [
        (stats, past - 1, &["0|NULL|NULL|NULL|NULL"][..], true),
        (stats, past, &["3|12|6|4|8"], true),
        (stats, live, &["3|35|17.5|11|24"], true),
        (
            "SELECT SUM(n) + 1 AS total FROM t AS OF TIMESTAMP $1",
            past,
            &["13"],
            true,
        ),
        (
            "SELECT COUNT(*), SUM(n) FROM t AS OF TIMESTAMP $1 WHERE id = 3",
            past,
            &["1|NULL"],
            false,
        ),
        (
            "SELECT s, SUM(n) FROM t AS OF TIMESTAMP $1 GROUP BY s ORDER BY s",
            past,
            &["a|4", "b|8", "c|NULL"],
            false,
        ),
        (
            "SELECT STRING_AGG(s, ',') FROM t AS OF TIMESTAMP $1",
            past,
            &["a,b,c"],
            false,
        ),
        (
            "SELECT COUNT(DISTINCT n), SUM(n) FILTER (WHERE id > 1), SUM(n + 1) FROM t AS OF TIMESTAMP $1",
            past,
            &["2|8|14"],
            false,
        ),
    ] {
        assert_eq!(rows(&db, sql, time), expected, "{sql} at {time}");
        let plan = rows(&db, &format!("EXPLAIN ANALYZE {sql}"), time);
        assert_eq!(
            plan.iter().any(|line| line.contains("as_of.grouped")),
            grouped,
            "{sql}: {plan:?}"
        );
    }

    run(&db, "UPDATE t SET n = NULL");
    let nulls = last_commit(&db);
    run(&db, "UPDATE t SET s = s || '!'");
    assert_eq!(rows(&db, stats, nulls), ["3|NULL|NULL|NULL|NULL"]);
    run(&db, "UPDATE t SET n = 9223372036854775807 WHERE id = 1");
    run(&db, "UPDATE t SET n = 1 WHERE id = 2");
    let overflow = last_commit(&db);
    run(&db, "UPDATE t SET n = NULL WHERE id = 1");
    assert!(answer(&db, stats, overflow)
        .unwrap_err()
        .contains("Integer overflow in SUM: 9223372036854775808 is outside the INTEGER range"));
    run(&db, "DELETE FROM t");
    assert_eq!(rows(&db, stats, past), ["3|12|6|4|8"]);
    assert!(rows(&db, &format!("EXPLAIN ANALYZE {stats}"), past)
        .iter()
        .any(|line| line.contains("as_of.grouped")));
}

/// The table's volume proves that each of its rows had begun; a history of
/// hot rows alone leaves both tables' rows to the general read
#[test]
fn as_of_names_the_proofs_of_the_groups_it_answers_from() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    run(&db, CREATE);
    run(&db, "INSERT INTO t VALUES (1, 4, 'a'), (2, 8, 'b')");
    run(&db, "PRAGMA CHECKPOINT");
    run(&db, "INSERT INTO t VALUES (3, 5, 'c')");
    run(&db, "UPDATE t SET n = 6 WHERE id = 3");
    let time = last_commit(&db);
    let sql = "SELECT COUNT(*), SUM(n) FROM t AS OF TIMESTAMP $1";
    for (history, proved) in [("hot", false), ("sealed", true)] {
        assert_eq!(rows(&db, sql, time), ["3|18"], "{history}");
        let plan = rows(&db, &format!("EXPLAIN ANALYZE {sql}"), time);
        let named = |path: &str| plan.iter().any(|line| line.contains(path));
        assert_eq!(named("as_of.grouped"), proved, "{history}: {plan:?}");
        assert_eq!(
            named("volume.condition_proved"),
            proved,
            "{history}: {plan:?}"
        );
        run(&db, "PRAGMA CHECKPOINT");
    }
}

#[test]
fn each_time_answers_alike_however_its_rows_are_stored() {
    let _guard = FailpointGuard::new();
    for (layout, seal_each) in [("memory", false), ("file", false), ("sealed", true)] {
        let dir = tempfile::tempdir().unwrap();
        let db = match layout {
            "memory" => Database::open("memory://versioning_as_of_times").unwrap(),
            _ => open(dir.path()),
        };
        run(&db, CREATE);
        run(&db, "CREATE INDEX by_n ON t (n)");
        let mut stamps = Vec::new();
        for (sql, _) in COMMITS {
            run(&db, sql);
            stamps.push(last_commit(&db));
            if seal_each {
                run(&db, "PRAGMA CHECKPOINT");
            }
            // A time read before still answers alike as later commits land
            check_commits(&db, &stamps, layout);
        }
        assert!(stamps.is_sorted_by(|a, b| a < b), "{stamps:?}");
        if layout == "memory" {
            continue;
        }
        run(&db, "PRAGMA CHECKPOINT");
        check_commits(&db, &stamps, "all sealed");
        run(&db, "PRAGMA COMPACT_THRESHOLD = 2");
        run(&db, "PRAGMA CHECKPOINT");
        check_commits(&db, &stamps, "compacted");
        db.close().unwrap();
        for turn in ["reopened", "reopened again"] {
            let db = open(dir.path());
            check_commits(&db, &stamps, turn);
            db.close().unwrap();
        }
    }
}

/// A reopen with the clock behind the commits goes on from them, and a time
/// before the open that a table without system versioning is also read at
/// has no answer: its history is gone
#[test]
fn a_mixed_read_below_the_reopen_is_refused_with_the_clock_set_back() {
    const HOUR: i64 = 3600 * 1_000_000_000;
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    run(&db, CREATE);
    run(&db, "CREATE TABLE d (id INTEGER PRIMARY KEY, n INTEGER)");
    run(&db, "INSERT INTO t VALUES (1, 0, 'a')");
    run(&db, "INSERT INTO d VALUES (1, 0)");
    run(&db, "BEGIN");
    run(&db, "UPDATE t SET n = 1");
    run(&db, "UPDATE d SET n = 1");
    run(&db, "COMMIT");
    let stamp = last_commit(&db);
    db.close().unwrap();

    fp::COMMIT_CLOCK_SHIFT.store(-HOUR, Ordering::Release);
    let db = open(dir.path());
    let mixed = "SELECT t.n, d.n FROM t AS OF TIMESTAMP $1 \
                 JOIN d AS OF TIMESTAMP $1 ON t.id = d.id";
    for time in [stamp - HOUR, stamp - 1] {
        let error = answer(&db, mixed, time).unwrap_err();
        assert!(error.contains("AS OF"), "{time}: {error}");
    }
    let alone = "SELECT n FROM t AS OF TIMESTAMP $1";
    assert_eq!(rows(&db, alone, stamp - 1), ["0"]);
    assert_eq!(rows(&db, alone, stamp), ["1"]);
    assert_eq!(rows(&db, mixed, stamp), ["1|1"]);
    run(&db, "UPDATE t SET n = 2");
    let next = last_commit(&db);
    assert!(next > stamp, "the stamps went back: {next} after {stamp}");
    assert_eq!(rows(&db, alone, next - 1), ["1"]);
    assert_eq!(rows(&db, alone, next), ["2"]);
    fp::COMMIT_CLOCK_SHIFT.store(0, Ordering::Release);
}

/// A RESTORE brings the history back, and of a table without system
/// versioning the rows alone: a time before it that both are read at has no
/// answer
#[test]
fn a_mixed_read_below_a_restore_is_refused() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    run(&db, CREATE);
    run(&db, "CREATE TABLE d (id INTEGER PRIMARY KEY, n INTEGER)");
    run(&db, "INSERT INTO t VALUES (1, 0, 'a')");
    run(&db, "INSERT INTO d VALUES (1, 0)");
    let commit = |n: i64| {
        run(&db, "BEGIN");
        run(&db, &format!("UPDATE t SET n = {n}"));
        run(&db, &format!("UPDATE d SET n = {n}"));
        run(&db, "COMMIT");
        last_commit(&db)
    };
    let mixed = "SELECT t.n, d.n FROM t AS OF TIMESTAMP $1 \
                 JOIN d AS OF TIMESTAMP $1 ON t.id = d.id";
    let stamp = commit(1);
    let between = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as i64;
    run(&db, "UPDATE d SET n = 5");
    assert_eq!(rows(&db, mixed, between), ["1|1"]);
    run(&db, "PRAGMA SNAPSHOT");
    let lost = commit(2);
    run(&db, "PRAGMA RESTORE");

    // Refused as out of reach, never by the bounds of a commit before it
    for time in [between, stamp - 1, stamp, lost] {
        let read = answer(&db, mixed, time);
        let refused = (read.as_ref()).is_err_and(|error| error.contains("commit log reaches"));
        assert!(refused, "{time}: {read:?}");
    }
    let alone = "SELECT n FROM t AS OF TIMESTAMP $1";
    assert_eq!(rows(&db, alone, stamp - 1), ["0"]);
    assert_eq!(rows(&db, alone, stamp), ["1"]);
    assert_eq!(rows(&db, alone, lost), ["1"], "the restore undid it");
    assert_eq!(rows(&db, mixed, i64::MAX), ["1|5"]);
    let next = commit(3);
    assert_eq!(rows(&db, alone, next - 1), ["1"]);
    assert_eq!(rows(&db, mixed, i64::MAX), ["3|3"]);
}

/// A column added later is in the history after the two times, and the rows
/// written before it show its default: every way the table is read gives its
/// own column order
#[test]
fn a_time_before_an_added_column_shows_its_default() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    run(&db, CREATE);
    run(&db, "INSERT INTO t VALUES (1, 10, 'a'), (2, 20, 'b')");
    run(&db, "UPDATE t SET n = 11 WHERE id = 1");
    let before = last_commit(&db);
    run(&db, "ALTER TABLE t ADD COLUMN c INTEGER DEFAULT 5");
    run(&db, "UPDATE t SET c = 6, s = 'z' WHERE id = 2");
    let changed = last_commit(&db);
    run(&db, "DELETE FROM t WHERE id = 2");
    let shapes = [
        "SELECT * FROM t AS OF TIMESTAMP $1 ORDER BY id",
        "SELECT x.* FROM (SELECT 1 AS one) o JOIN t AS OF TIMESTAMP $1 x ON x.id > 0 ORDER BY x.id",
        "SELECT id, (SELECT n FROM t AS OF TIMESTAMP $1 a WHERE a.id = x.id), \
         (SELECT s FROM t AS OF TIMESTAMP $1 a WHERE a.id = x.id), \
         (SELECT c FROM t AS OF TIMESTAMP $1 a WHERE a.id = x.id) \
         FROM t AS OF TIMESTAMP $1 x ORDER BY id",
    ];
    let check = |db: &Database, when: &str| {
        for sql in shapes {
            assert_eq!(
                rows(db, sql, before - 1),
                ["1|10|a|5", "2|20|b|5"],
                "{when}: {sql}"
            );
            assert_eq!(
                rows(db, sql, before),
                ["1|11|a|5", "2|20|b|5"],
                "{when}: {sql}"
            );
            assert_eq!(
                rows(db, sql, changed),
                ["1|11|a|5", "2|20|z|6"],
                "{when}: {sql}"
            );
        }
        let of_c = "SELECT id, c FROM t AS OF TIMESTAMP $1 WHERE c = 6";
        assert_eq!(rows(db, of_c, changed), ["2|6"], "{when}");
        assert!(rows(db, of_c, changed - 1).is_empty(), "{when}");
    };
    check(&db, "hot");
    run(&db, "PRAGMA CHECKPOINT");
    check(&db, "sealed");
    db.close().unwrap();
    check(&open(dir.path()), "reopened");
}
