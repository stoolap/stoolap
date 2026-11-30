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

//! A volume published by a commit shows its rows only to the reads that see
//! that commit: an older snapshot, a statement whose view was taken before
//! it, and a read while it is in flight answer as if it were not there

#![cfg(feature = "test-failpoints")]

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use stoolap::core::{Row, Value};
use stoolap::Database;

const QUERIES: &[&str] = &[
    "SELECT COUNT(*) FROM t",
    "SELECT SUM(v) FROM t",
    "SELECT MIN(v) FROM t",
    "SELECT MAX(v) FROM t",
    "SELECT MIN(k) FROM t",
    "SELECT MAX(k) FROM t",
    "SELECT MAX(id) FROM t",
    "SELECT COUNT(DISTINCT k), COUNT(*) FROM t",
    "SELECT DISTINCT k FROM t ORDER BY k",
    "SELECT k, COUNT(*), MAX(v) FROM t GROUP BY k ORDER BY k",
    "SELECT COUNT(*), SUM(v) FROM t WHERE v >= 20",
    "SELECT id, v FROM t WHERE id = 102",
    "SELECT id FROM t WHERE id IN (2, 101, 103) ORDER BY id",
    "SELECT id FROM t WHERE id > 100 ORDER BY id",
    "SELECT id FROM t WHERE k = 2 ORDER BY id",
    "SELECT id FROM t WHERE k IN (2, 7) ORDER BY id",
    "SELECT id FROM t WHERE k IN (SELECT x FROM u) ORDER BY id",
    "SELECT id FROM t WHERE k NOT IN (SELECT x FROM u) ORDER BY id",
    "SELECT id, k FROM t ORDER BY k, id LIMIT 3",
    "SELECT id, k FROM t ORDER BY k DESC, id LIMIT 3",
    "SELECT id FROM t ORDER BY id DESC LIMIT 2",
    "SELECT id FROM t ORDER BY k DESC LIMIT 2",
    "SELECT id FROM t LIMIT 100",
    "SELECT * FROM t",
    "SELECT id, ROW_NUMBER() OVER (PARTITION BY k ORDER BY id) FROM t ORDER BY id",
    "SELECT t.id, u.x FROM t JOIN u ON u.x = t.k ORDER BY t.id",
    "SELECT u.x, t.id FROM u JOIN t ON t.k = u.x ORDER BY u.x, t.id",
    "SELECT u.x, t.id FROM u LEFT JOIN t ON t.k = u.x ORDER BY u.x, t.id LIMIT 10",
    "SELECT u.x, t.id FROM u JOIN t ON t.id = u.id + 100 ORDER BY u.x",
];

/// The rows the born volume publishes, ids no other row holds
fn born_rows() -> Vec<(i64, Row)> {
    (101..=104)
        .map(|id| {
            let k = if id % 2 == 0 { 2 } else { 7 };
            let row = Row::from_values(vec![
                Value::Integer(id),
                Value::Integer(k),
                Value::Integer(id * 10),
            ]);
            (id, row)
        })
        .collect()
}

fn setup(db: &Database) {
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER NOT NULL, v INTEGER NOT NULL)",
        (),
    )
    .unwrap();
    db.execute("CREATE INDEX t_k ON t (k)", ()).unwrap();
    db.execute(
        "INSERT INTO t VALUES (1, 1, 10), (2, 2, 20), (3, 2, 30), (4, 3, 40), (5, 5, 50)",
        (),
    )
    .unwrap();
    db.execute("CREATE TABLE u (id INTEGER PRIMARY KEY, x INTEGER)", ())
        .unwrap();
    db.execute("INSERT INTO u VALUES (1, 2), (2, 3), (3, 9)", ())
        .unwrap();
    db.engine().seal_for_test().unwrap();
}

/// The rows `sql` gives, sorted: a query without ORDER BY may give them in
/// another order on another path
fn answer(db: &Database, sql: &str) -> Vec<String> {
    let mut rows: Vec<String> = db
        .query(sql, ())
        .unwrap()
        .map(|row| {
            let row = row.unwrap();
            (0..row.len())
                .map(|i| format!("{:?}", row.get_value(i)))
                .collect::<Vec<_>>()
                .join(",")
        })
        .collect();
    rows.sort_unstable();
    rows
}

fn answers(db: &Database) -> Vec<Vec<String>> {
    QUERIES.iter().map(|sql| answer(db, sql)).collect()
}

fn differences(seen: &[Vec<String>], expected: &[Vec<String>]) -> Vec<String> {
    QUERIES
        .iter()
        .zip(seen.iter().zip(expected))
        .filter(|(_, (seen, expected))| seen != expected)
        .map(|(sql, (seen, expected))| format!("{sql}: {seen:?}, expected {expected:?}"))
        .collect()
}

#[test]
fn an_older_snapshot_reads_none_of_a_volume_born_after_it() {
    let db = Database::open("memory://born_volume_older_snapshot").unwrap();
    setup(&db);
    db.execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
        .unwrap();
    let before = answers(&db);
    let other = db.clone();
    let stage = other
        .engine()
        .stage_born_volume_for_test("t", &born_rows())
        .unwrap();
    other.engine().complete_born_volume_for_test(stage);
    let wrong = differences(&answers(&db), &before);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    let changed = db.execute("UPDATE t SET v = 0 WHERE id > 100", ()).unwrap();
    assert_eq!(changed, 0, "the snapshot updated rows it does not see");
    db.execute("COMMIT", ()).unwrap();
    assert_eq!(
        answer(&db, "SELECT COUNT(*), SUM(v) FROM t"),
        vec!["Some(Integer(9)),Some(Integer(4250))"],
        "a transaction begun after the commit sees the volume"
    );
}

#[test]
fn a_statement_whose_view_was_taken_first_reads_none_of_the_volume() {
    let mut wrong = Vec::new();
    for (n, sql) in QUERIES.iter().enumerate() {
        let before = Database::open(&format!("memory://born_volume_statement_before_{n}")).unwrap();
        setup(&before);
        let expected = answer(&before, sql);
        let db = Database::open(&format!("memory://born_volume_statement_{n}")).unwrap();
        setup(&db);
        let published = Rc::new(Cell::new(false));
        let (other, flag) = (db.clone(), Rc::clone(&published));
        stoolap::test_failpoints::after_statement_view_taken(move || {
            let stage = other
                .engine()
                .stage_born_volume_for_test("t", &born_rows())
                .unwrap();
            other.engine().complete_born_volume_for_test(stage);
            flag.set(true);
        });
        let seen = answer(&db, sql);
        if !published.get() {
            // A primary key read takes no view: it reads the newest commits
            stoolap::test_failpoints::after_statement_view_taken(|| {});
            assert!(
                sql.contains("id = 102"),
                "{sql}: the volume was not published inside"
            );
            continue;
        }
        if seen != expected {
            wrong.push(format!("{sql}: {seen:?}, expected {expected:?}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_read_while_the_commit_is_in_flight_reads_none_of_the_volume() {
    let db = Database::open("memory://born_volume_in_flight").unwrap();
    setup(&db);
    let before = answers(&db);
    let stage = db
        .engine()
        .stage_born_volume_for_test("t", &born_rows())
        .unwrap();
    // A new session: no answer of the session above is reused
    let during = db.clone();
    let wrong = differences(&answers(&during), &before);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    db.engine().complete_born_volume_for_test(stage);
    assert_eq!(
        answer(&db.clone(), "SELECT COUNT(*), SUM(v) FROM t"),
        vec!["Some(Integer(9)),Some(Integer(4250))"],
        "the volume shows once its commit completed"
    );
}

#[test]
fn a_compaction_while_the_commit_is_in_flight_leaves_the_volume_hidden() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=3600",
        dir.path().display()
    ))
    .unwrap();
    setup(&db);
    let before = answers(&db);
    let stage = db
        .engine()
        .stage_born_volume_for_test("t", &born_rows())
        .unwrap();
    db.engine().compact_for_test().unwrap();
    let wrong = differences(&answers(&db.clone()), &before);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    db.engine().complete_born_volume_for_test(stage);
    assert_eq!(
        answer(&db.clone(), "SELECT COUNT(*), SUM(v) FROM t"),
        vec!["Some(Integer(9)),Some(Integer(4250))"]
    );
}

#[test]
fn a_birth_every_reader_sees_retires_and_the_shortcuts_count_the_volume() {
    let db = Database::open("memory://born_volume_retired").unwrap();
    setup(&db);
    let reader = db.clone();
    reader
        .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
        .unwrap();
    let seen_before = answer(&reader, "SELECT COUNT(*) FROM t");
    let stage = db
        .engine()
        .stage_born_volume_for_test("t", &born_rows())
        .unwrap();
    db.engine().complete_born_volume_for_test(stage);
    assert!(
        db.engine().retire_volume_births_for_test("t"),
        "a snapshot that does not see the birth keeps it"
    );
    assert_eq!(answer(&reader, "SELECT COUNT(*) FROM t"), seen_before);
    reader.execute("COMMIT", ()).unwrap();
    assert!(
        !db.engine().retire_volume_births_for_test("t"),
        "no reader is left that does not see the birth"
    );
    let shown = RefCell::new(Vec::new());
    for sql in [
        "SELECT COUNT(*) FROM t",
        "SELECT MIN(v), MAX(v) FROM t",
        "SELECT MAX(id) FROM t",
        "SELECT SUM(v) FROM t",
    ] {
        shown.borrow_mut().extend(answer(&db, sql));
    }
    assert_eq!(
        shown.into_inner(),
        vec![
            "Some(Integer(9))",
            "Some(Integer(10)),Some(Integer(1040))",
            "Some(Integer(104))",
            "Some(Integer(4250))"
        ]
    );
}
