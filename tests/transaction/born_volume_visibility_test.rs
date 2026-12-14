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

/// An older snapshot inserting the key of a volume row deleted since
/// conflicts only when it saw the row: a row of a volume born after it was
/// never its, so the key is free as for a hot row inserted and deleted since
#[test]
fn an_older_snapshot_inserts_the_key_of_a_born_row_deleted_since() {
    let db = Database::open("memory://born_volume_insert_deleted").unwrap();
    setup(&db);
    let old = || {
        let mut old = db
            .begin_with_isolation(stoolap::core::IsolationLevel::SnapshotIsolation)
            .unwrap();
        let _: i64 = old.query_one("SELECT COUNT(*) FROM t", ()).unwrap();
        old
    };
    let mut unseen = old();
    let stage = db
        .engine()
        .stage_born_volume_for_test("t", &born_rows())
        .unwrap();
    db.engine().complete_born_volume_for_test(stage);
    // The open older snapshot keeps the volume's birth for this one to see
    let mut saw = old();
    db.execute("DELETE FROM t WHERE id = 101", ()).unwrap();
    let end = saw.execute("INSERT INTO t VALUES (101, 7, 0)", ());
    assert!(
        matches!(end, Err(stoolap::Error::WriteConflict { .. })),
        "a row the snapshot saw: {end:?}"
    );
    saw.rollback().unwrap();
    let inserted = unseen.execute("INSERT INTO t VALUES (101, 7, 0)", ());
    assert_eq!(
        inserted.unwrap(),
        1,
        "a row of a volume born after the snapshot"
    );
    unseen.commit().unwrap();
    assert_eq!(
        answer(&db, "SELECT id, v FROM t WHERE id > 100 ORDER BY id"),
        vec![
            "Some(Integer(101)),Some(Integer(0))",
            "Some(Integer(102)),Some(Integer(1020))",
            "Some(Integer(103)),Some(Integer(1030))",
            "Some(Integer(104)),Some(Integer(1040))"
        ]
    );
}

#[test]
fn a_snapshot_begun_while_the_commit_is_in_flight_reads_none_of_the_volume() {
    let db = Database::open("memory://born_volume_snapshot_in_flight").unwrap();
    setup(&db);
    let before = Database::open("memory://born_volume_snapshot_in_flight_before").unwrap();
    setup(&before);
    let expected = answers(&before);
    let stage = db
        .engine()
        .stage_born_volume_for_test("t", &born_rows())
        .unwrap();
    let reader = db.clone();
    reader
        .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
        .unwrap();
    let wrong = differences(&answers(&reader), &expected);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    let changed = reader
        .execute("UPDATE t SET v = 0 WHERE id > 100", ())
        .unwrap();
    assert_eq!(
        changed, 0,
        "the snapshot updated rows of a commit in flight"
    );
    db.engine().complete_born_volume_for_test(stage);
    let wrong = differences(&answers(&reader), &expected);
    assert!(
        wrong.is_empty(),
        "after the commit completed: {}",
        wrong.join("\n")
    );
    assert!(
        db.engine().retire_volume_births_for_test("t"),
        "the volume's birth retired under a snapshot that does not see it"
    );
    let wrong = differences(&answers(&reader), &expected);
    assert!(
        wrong.is_empty(),
        "after births retired: {}",
        wrong.join("\n")
    );
    reader.execute("ROLLBACK", ()).unwrap();
    assert!(!db.engine().retire_volume_births_for_test("t"));
}

#[test]
fn a_fetch_by_id_returns_no_row_of_a_commit_in_flight() {
    use stoolap::storage::traits::Engine;

    let db = Database::open("memory://born_volume_fetch_by_id").unwrap();
    setup(&db);
    let stage = db
        .engine()
        .stage_born_volume_for_test("t", &born_rows())
        .unwrap();
    let engine = db.engine();
    let (_, token) = engine.get_version_store("t").unwrap().schema_and_token();
    let ids = |rows: stoolap::core::RowVec| rows.iter().map(|(id, _)| *id).collect::<Vec<i64>>();
    let rows = engine.fetch_rows_by_ids("t", &[2, 101], token).unwrap();
    assert_eq!(
        ids(rows),
        vec![2],
        "a row of the commit in flight came back"
    );
    db.engine().complete_born_volume_for_test(stage);
    let rows = engine.fetch_rows_by_ids("t", &[2, 101], token).unwrap();
    let mut seen = ids(rows);
    seen.sort_unstable();
    assert_eq!(seen, vec![2, 101]);
}

#[test]
fn a_fetch_by_ids_across_the_commit_and_the_birth_retiring_reads_one_state() {
    use stoolap::storage::traits::Engine;

    let db = Database::open("memory://born_volume_fetch_across").unwrap();
    setup(&db);
    let stage = db
        .engine()
        .stage_born_volume_for_test("t", &born_rows())
        .unwrap();
    // The fetch meets the commit in flight and reads through a view, the
    // commit completing once the view's sealed ids are classified
    let (other, done) = (db.clone(), Rc::new(Cell::new(false)));
    let flag = Rc::clone(&done);
    stoolap::test_failpoints::after_row_ids_classified(move || {
        other.engine().complete_born_volume_for_test(stage);
        assert!(
            other.engine().retire_volume_births_for_test("t"),
            "the fetch's view, taken before the commit, did not keep the birth"
        );
        flag.set(true);
    });
    let engine = db.engine();
    let (_, token) = engine.get_version_store("t").unwrap().schema_and_token();
    let rows = engine.fetch_rows_by_ids("t", &[101, 102], token).unwrap();
    assert!(done.get(), "the commit did not complete inside the read");
    let seen: Vec<i64> = rows.iter().map(|(id, _)| *id).collect();
    assert!(seen.is_empty(), "one fetch read two states: {seen:?}");
}

#[test]
fn a_snapshot_reads_ids_of_one_volume_by_one_state() {
    let db = Database::open("memory://born_volume_ids_one_state").unwrap();
    setup(&db);
    let stage = db
        .engine()
        .stage_born_volume_for_test("t", &born_rows())
        .unwrap();
    let reader = db.clone();
    reader
        .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
        .unwrap();
    let (other, done) = (db.clone(), Rc::new(Cell::new(false)));
    let flag = Rc::clone(&done);
    stoolap::test_failpoints::after_segment_row_hot_checked(move || {
        other.engine().complete_born_volume_for_test(stage);
        other.engine().retire_volume_births_for_test("t");
        flag.set(true);
    });
    let seen = answer(&reader, "SELECT id FROM t WHERE id IN (101, 102)");
    assert!(done.get(), "the read took no sealed lookup by id");
    assert!(
        seen.is_empty() || seen.len() == 2,
        "one read of two ids of one commit saw one: {seen:?}"
    );
    reader.execute("COMMIT", ()).unwrap();
}

#[test]
fn a_column_retyped_after_the_commit_keeps_the_volume_from_an_older_snapshot() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=3600",
        dir.path().display()
    ))
    .unwrap();
    setup(&db);
    let reader = db.clone();
    reader
        .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
        .unwrap();
    assert_eq!(
        answer(&reader, "SELECT COUNT(*) FROM u"),
        vec!["Some(Integer(3))"]
    );
    let stage = db
        .engine()
        .stage_born_volume_for_test("t", &born_rows())
        .unwrap();
    db.engine().complete_born_volume_for_test(stage);
    db.execute("ALTER TABLE t MODIFY COLUMN v FLOAT", ())
        .unwrap();
    assert_eq!(
        answer(&reader, "SELECT COUNT(*) FROM t WHERE id > 100"),
        vec!["Some(Integer(0))"],
        "the retyped volume showed rows born after the snapshot"
    );
    reader.execute("COMMIT", ()).unwrap();
    assert_eq!(
        answer(&db.clone(), "SELECT COUNT(*) FROM t WHERE id > 100"),
        vec!["Some(Integer(4))"]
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

#[test]
fn a_fetch_by_ids_reads_a_volume_compaction_dropped_through_its_capture() {
    use stoolap::storage::traits::Engine;

    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=3600",
        dir.path().display()
    ))
    .unwrap();
    setup(&db);
    let (_, cold) = db.engine().cold_volumes_for_test("t");
    assert!(cold > 0, "no volume of t went cold");
    let (other, done) = (db.clone(), Rc::new(Cell::new(false)));
    let flag = Rc::clone(&done);
    stoolap::test_failpoints::after_cold_row_fetched(move || {
        other
            .execute("DELETE FROM t WHERE id IN (2, 3)", ())
            .unwrap();
        other.engine().compact_for_test().unwrap();
        flag.set(true);
    });
    let engine = db.engine();
    let (_, token) = engine.get_version_store("t").unwrap().schema_and_token();
    let rows = engine.fetch_rows_by_ids("t", &[2, 3], token).unwrap();
    assert!(
        done.get(),
        "the delete and compaction did not land between the ids"
    );
    let mut seen: Vec<i64> = rows.iter().map(|(id, _)| *id).collect();
    seen.sort_unstable();
    assert!(
        seen == [2, 3] || seen.is_empty(),
        "one fetch read two states: {seen:?}"
    );
}

#[test]
fn a_fetch_by_id_keeps_a_sealed_row_a_delete_in_flight_tombstoned() {
    use stoolap::storage::traits::Engine;

    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=3600",
        dir.path().display()
    ))
    .unwrap();
    setup(&db);
    let engine = db.engine();
    let (_, token) = engine.get_version_store("t").unwrap().schema_and_token();
    let ids = |rows: stoolap::core::RowVec| rows.iter().map(|(id, _)| *id).collect::<Vec<i64>>();
    let (reader, seen) = (db.clone(), Rc::new(RefCell::new(None)));
    let during = Rc::clone(&seen);
    stoolap::test_failpoints::before_commit_visible(move || {
        let rows = reader.engine().fetch_rows_by_ids("t", &[2], token).unwrap();
        *during.borrow_mut() = Some(ids(rows));
    });
    db.execute("DELETE FROM t WHERE id = 2", ()).unwrap();
    assert_eq!(
        seen.borrow_mut().take(),
        Some(vec![2]),
        "a delete not yet committed hid the row"
    );
    let rows = engine.fetch_rows_by_ids("t", &[2], token).unwrap();
    assert!(ids(rows).is_empty(), "the committed delete left the row");
}
