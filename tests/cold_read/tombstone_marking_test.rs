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

//! A long scan of sealed volumes marks every tombstoned row id once in place
//! of looking each row up; a short or selective one never does. The rows are
//! the ones each statement sees either way

#![cfg(feature = "test-failpoints")]

use stoolap::api::Transaction;
use stoolap::core::{IsolationLevel, Value};
use stoolap::executor::Deadline;
use stoolap::storage::traits::Engine;
use stoolap::test_failpoints::hidden_row_markings;
use stoolap::Database;

const ROWS: i64 = 10_000;

/// Volumes of `ROWS` rows (id, v, w): v the row's number, w it modulo 10. Ids
/// are `step` apart, so 1 gives a range and 3 packed ids
fn sealed(dir: &std::path::Path, step: i64, volumes: i64) -> Database {
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=3600&compact_threshold=1000",
        dir.display()
    ))
    .unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER, w INTEGER)",
        (),
    )
    .unwrap();
    for volume in 0..volumes {
        let (from, to) = (volume * ROWS, (volume + 1) * ROWS - 1);
        fill(&db, step, from, to, "value % 10");
    }
    db
}

fn fill(db: &Database, step: i64, from: i64, to: i64, w: &str) {
    db.execute(
        &format!(
            "INSERT INTO t SELECT value * {step}, value, {w} FROM generate_series({from}, {to})"
        ),
        (),
    )
    .unwrap();
    db.engine().seal_for_test().unwrap();
}

/// (rows, sum of v, sum of ids) of a statement that gives id and v, and how
/// often it marked the rows to pass over
fn read(db: &Database, sql: &str) -> ((i64, i64, i64), usize) {
    let before = hidden_row_markings();
    let got = totals(db.query(sql, ()).unwrap());
    (got, hidden_row_markings() - before)
}

fn read_in(tx: &mut Transaction, sql: &str) -> ((i64, i64, i64), usize) {
    let before = hidden_row_markings();
    let got = totals(tx.query(sql, ()).unwrap());
    (got, hidden_row_markings() - before)
}

fn totals(rows: stoolap::Rows) -> (i64, i64, i64) {
    rows.map(Result::unwrap).fold((0, 0, 0), |(n, v, id), row| {
        (
            n + 1,
            v + row.get::<i64>(1).unwrap(),
            id + row.get::<i64>(0).unwrap(),
        )
    })
}

const ALL: &str = "SELECT id, v FROM t";

#[test]
fn a_long_scan_marks_once_for_all_volumes_and_gives_the_rows_left() {
    let dir = tempfile::tempdir().unwrap();
    let db = sealed(dir.path(), 1, 2);
    db.execute("DELETE FROM t WHERE w = 0", ()).unwrap();
    // 0..19999 without the multiples of 10
    let left = (18_000, 180_000_000, 180_000_000);
    assert_eq!(read(&db, ALL), (left, 1));
    assert_eq!(
        read(&db, "SELECT id, v FROM t WHERE w = 3 AND v >= 0"),
        ((2_000, 19_996_000, 19_996_000), 1)
    );
}

#[test]
fn packed_ids_are_located_too() {
    let dir = tempfile::tempdir().unwrap();
    let db = sealed(dir.path(), 3, 1);
    db.execute("DELETE FROM t WHERE v % 100 = 0", ()).unwrap();
    assert_eq!(read(&db, ALL), ((9_900, 49_500_000, 148_500_000), 1));
}

#[test]
fn a_short_or_selective_or_backward_read_marks_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let db = sealed(dir.path(), 1, 1);
    db.execute("CREATE INDEX t_v ON t(v)", ()).unwrap();
    db.execute("DELETE FROM t WHERE v < 5", ()).unwrap();
    assert_eq!(
        read(&db, "SELECT id, v FROM t LIMIT 1"),
        ((1, 5, 5), 0),
        "LIMIT 1"
    );
    assert_eq!(
        read(&db, "SELECT id, v FROM t LIMIT 100"),
        ((100, 5_450, 5_450), 0),
        "LIMIT 100"
    );
    assert_eq!(
        read(&db, "SELECT id, v FROM t WHERE v = 7000"),
        ((1, 7_000, 7_000), 0),
        "one value"
    );
    assert_eq!(
        read(&db, "SELECT id, v FROM t WHERE id BETWEEN 0 AND 104"),
        ((100, 5_450, 5_450), 0),
        "a range of keys"
    );
    assert_eq!(
        read(&db, "SELECT id, v FROM t ORDER BY id DESC LIMIT 9994"),
        ((9_994, 49_994_985, 49_994_985), 0),
        "backward"
    );
}

#[test]
fn a_limit_passes_over_deleted_rows_and_stops_at_the_rows_it_wants() {
    let dir = tempfile::tempdir().unwrap();
    for step in [1, 3] {
        let db = sealed(&dir.path().join(step.to_string()), step, 2);
        // The newest volume is read first: 10,005, 10,015, .. 10,995 are left
        // of its first 1,000 rows
        db.execute(
            "DELETE FROM t WHERE v BETWEEN 10000 AND 10999 AND w <> 5",
            (),
        )
        .unwrap();
        let mut tx = db.begin().unwrap();
        tx.execute("DELETE FROM t WHERE v = 10995", ()).unwrap();
        let mut names = |sql: &str| -> Vec<i64> {
            let rows = tx.query(sql, ()).unwrap();
            rows.map(|row| row.unwrap().get::<i64>(0).unwrap() / step)
                .collect()
        };
        assert_eq!(names("SELECT id FROM t LIMIT 3"), [10_005, 10_015, 10_025]);
        assert_eq!(
            names("SELECT id FROM t LIMIT 4 OFFSET 97"),
            [10_975, 10_985, 11_000, 11_001]
        );
        assert_eq!(
            names("SELECT id FROM t WHERE w = 5 AND v >= 0 LIMIT 2 OFFSET 98"),
            [10_985, 11_005]
        );
        // The last rows of the first volume read and the first of the next
        assert_eq!(
            names("SELECT id FROM t LIMIT 3 OFFSET 9097"),
            [19_998, 19_999, 0]
        );
        assert_eq!(names("SELECT id FROM t LIMIT 100000").len(), 19_099);
    }
}

#[test]
fn a_scan_cut_to_one_volume_does_not_pay_for_the_others() {
    let dir = tempfile::tempdir().unwrap();
    let db = sealed(dir.path(), 1, 1);
    fill(&db, 1, ROWS, ROWS + 3_999, "100");
    // To mark them costs 3,024 lookups. Of the second volume's rows 976 are
    // left by then, of both volumes' 10,976
    db.execute("DELETE FROM t WHERE v < 8000", ()).unwrap();
    assert_eq!(
        read(&db, "SELECT id, v FROM t WHERE w >= 100"),
        ((4_000, 47_998_000, 47_998_000), 0)
    );
    assert_eq!(read(&db, ALL), ((6_000, 65_997_000, 65_997_000), 1));
}

#[test]
fn a_snapshot_keeps_the_rows_deleted_after_it() {
    let dir = tempfile::tempdir().unwrap();
    let db = sealed(dir.path(), 1, 1);
    db.execute("DELETE FROM t WHERE w = 0", ()).unwrap();
    let mut old = db
        .begin_with_isolation(IsolationLevel::SnapshotIsolation)
        .unwrap();
    let before = (9_000, 45_000_000, 45_000_000);
    assert_eq!(read_in(&mut old, ALL), (before, 1));
    db.execute("DELETE FROM t WHERE w = 1", ()).unwrap();
    assert_eq!(read_in(&mut old, ALL), (before, 1));
    assert_eq!(read(&db, ALL), ((8_000, 40_004_000, 40_004_000), 1));
}

#[test]
fn a_table_joined_to_its_own_past_reads_each_side_as_of_its_time() {
    let dir = tempfile::tempdir().unwrap();
    let db = sealed(dir.path(), 1, 1);
    db.execute("DELETE FROM t WHERE w = 0", ()).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(3));
    let before: String = db.query_one("SELECT CAST(NOW() AS TEXT)", ()).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(3));
    db.execute("DELETE FROM t WHERE w = 1", ()).unwrap();
    for (sides, shown) in [
        (
            format!("t AS OF TIMESTAMP '{before}' a LEFT JOIN t b"),
            (9_000, 8_000),
        ),
        (
            format!("t a LEFT JOIN t AS OF TIMESTAMP '{before}' b"),
            (8_000, 8_000),
        ),
    ] {
        let sql = format!("SELECT COUNT(a.id), COUNT(b.id) FROM {sides} ON b.id = a.id");
        let row = db.query(&sql, ()).unwrap().next().unwrap().unwrap();
        assert_eq!((row.get(0).unwrap(), row.get(1).unwrap()), shown);
    }
}

#[test]
fn a_transactions_own_deletes_and_a_newer_copy_stay_hidden_past_the_marking() {
    let dir = tempfile::tempdir().unwrap();
    let db = sealed(dir.path(), 1, 1);
    db.execute("DELETE FROM t WHERE w = 0", ()).unwrap();
    // The newest copies of the rows with w = 1 stand in a second volume
    db.execute("UPDATE t SET v = v + 1 WHERE w = 1", ())
        .unwrap();
    db.engine().seal_for_test().unwrap();
    let mut tx = db.begin().unwrap();
    assert_eq!(tx.execute("DELETE FROM t WHERE w = 2", ()).unwrap(), 1_000);
    let ((rows, v, id), marked) = read_in(&mut tx, ALL);
    assert_eq!((rows, v, id), (8_000, 40_004_000, 40_003_000));
    assert!(marked >= 1);
    tx.rollback().unwrap();
    assert_eq!(read(&db, ALL).0, (9_000, 45_001_000, 45_000_000));
}

#[test]
fn a_delete_that_returns_its_rows_marks_and_an_update_looks_each_up() {
    let dir = tempfile::tempdir().unwrap();
    let db = sealed(dir.path(), 1, 1);
    db.execute("DELETE FROM t WHERE w = 0", ()).unwrap();
    assert_eq!(
        read(
            &db,
            "UPDATE t SET v = v + 1 WHERE w + 0 = 9 RETURNING id, v"
        ),
        ((1_000, 5_005_000, 5_004_000), 0)
    );
    assert_eq!(
        read(&db, "DELETE FROM t WHERE w + 0 = 8 RETURNING id, v"),
        ((1_000, 5_003_000, 5_003_000), 1)
    );
    assert_eq!(read(&db, ALL), ((8_000, 39_998_000, 39_997_000), 1));
}

#[test]
fn a_scan_past_the_marking_names_each_row_by_its_id() {
    let dir = tempfile::tempdir().unwrap();
    let db = sealed(dir.path(), 3, 2);
    db.execute("DELETE FROM t WHERE w = 0", ()).unwrap();
    let tx = db.engine().begin_transaction().unwrap();
    let table = tx.get_table("t").unwrap();
    for takes in [false, true] {
        let before = hidden_row_markings();
        let mut scan = table.scan(&[0, 1], None, Deadline::NONE).unwrap();
        let (mut rows, mut ids) = (0, 0);
        while scan.next() {
            let (id, row) = match takes {
                true => scan.take_row_with_id(),
                false => (scan.current_row_id(), scan.row().clone()),
            };
            assert_eq!(row.get(0), Some(&Value::Integer(id)));
            assert_eq!(row.get(1), Some(&Value::Integer(id / 3)));
            (rows, ids) = (rows + 1, ids + id);
        }
        assert!(scan.err().is_none());
        // Three times the sum of 0..19999 without the multiples of 10
        assert_eq!((rows, ids), (18_000, 540_000_000), "takes {takes}");
        assert_eq!(hidden_row_markings() - before, 1, "takes {takes}");
    }
}

#[test]
fn ties_keep_the_order_of_row_ids_past_the_marking() {
    let dir = tempfile::tempdir().unwrap();
    let db = sealed(dir.path(), 1, 1);
    db.execute("DELETE FROM t WHERE w = 0", ()).unwrap();
    let before = hidden_row_markings();
    let rows = db
        .query("SELECT id FROM t ORDER BY w LIMIT 3 OFFSET 998", ())
        .unwrap();
    let ids: Vec<i64> = rows.map(|row| row.unwrap().get(0).unwrap()).collect();
    assert_eq!(ids, [9_981, 9_991, 2]);
    assert_eq!(hidden_row_markings() - before, 1);
}

#[test]
fn an_aggregate_counts_the_rows_its_statement_sees() {
    let dir = tempfile::tempdir().unwrap();
    for step in [1, 3] {
        let db = sealed(&dir.path().join(step.to_string()), step, 1);
        let mut old = db
            .begin_with_isolation(IsolationLevel::SnapshotIsolation)
            .unwrap();
        let sum = "SELECT COUNT(*), SUM(v) FROM t WHERE v >= 0";
        assert_eq!(read_in(&mut old, sum).0, (1, 49_995_000, 10_000));
        db.execute("DELETE FROM t WHERE w < 8", ()).unwrap();
        // Rows beside the volume's: their tombstones are none of its
        fill(&db, step, ROWS, ROWS + 999, "0");
        db.execute(&format!("DELETE FROM t WHERE v >= {ROWS}"), ())
            .unwrap();
        // 10k + 8 and 10k + 9 for k in 0..1000
        assert_eq!(read(&db, sum).0, (1, 10_007_000, 2_000), "step {step}");
        assert_eq!(read_in(&mut old, sum).0, (1, 49_995_000, 10_000));
    }
}
