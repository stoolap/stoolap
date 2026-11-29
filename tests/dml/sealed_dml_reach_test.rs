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

//! An UPDATE or DELETE reaches sealed rows as a SELECT of its WHERE reads
//! them, and changes exactly the rows its WHERE passes

use stoolap::Database;

const ROWS: i64 = 3000;

/// A row of `t`: id, k, v
type Model = Vec<(i64, i64, i64)>;

/// What a table holds before a statement runs, and the model of it
enum State {
    Sealed,
    /// Sealed, then some rows changed, their indexed key among them
    Changed,
    /// Sealed, then some rows deleted
    Deleted,
    /// Sealed, then more rows inserted
    Grown,
    /// Sealed, then half the rows changed, so a narrow statement asks the
    /// hot store of each sealed row instead of gathering every hot id
    HalfChanged,
}

const STATES: [State; 5] = [
    State::Sealed,
    State::Changed,
    State::Deleted,
    State::Grown,
    State::HalfChanged,
];

fn open(dir: &std::path::Path, state: &State) -> (Database, Model) {
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=0&sync_mode=none",
        dir.display()
    ))
    .unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER, v INTEGER)".to_string(),
        "CREATE INDEX t_k ON t (k)".to_string(),
        format!("INSERT INTO t SELECT value, value % 50, value FROM generate_series(1, {ROWS})"),
        "PRAGMA CHECKPOINT".to_string(),
    ] {
        db.execute(&sql, ()).unwrap();
    }
    let mut model: Model = (1..=ROWS).map(|id| (id, id % 50, id)).collect();
    match state {
        State::Sealed => {}
        State::Changed => {
            db.execute("UPDATE t SET k = 99, v = v + 100000 WHERE id % 11 = 0", ())
                .unwrap();
            for row in model.iter_mut().filter(|row| row.0 % 11 == 0) {
                row.1 = 99;
                row.2 += 100_000;
            }
        }
        State::Deleted => {
            db.execute("DELETE FROM t WHERE id % 13 = 0", ()).unwrap();
            model.retain(|row| row.0 % 13 != 0);
        }
        State::Grown => {
            db.execute(
                &format!(
                    "INSERT INTO t SELECT value, value % 50, value FROM generate_series({}, {})",
                    ROWS + 1,
                    ROWS + 200
                ),
                (),
            )
            .unwrap();
            model.extend((ROWS + 1..=ROWS + 200).map(|id| (id, id % 50, id)));
        }
        State::HalfChanged => {
            db.execute("UPDATE t SET k = k + 1, v = v + 7 WHERE id % 2 = 0", ())
                .unwrap();
            for row in model.iter_mut().filter(|row| row.0 % 2 == 0) {
                row.1 += 1;
                row.2 += 7;
            }
        }
    }
    (db, model)
}

type Shape = (&'static str, fn(&(i64, i64, i64)) -> bool);

const SHAPES: [Shape; 8] = [
    ("id BETWEEN 100 AND 140", |r| (100..=140).contains(&r.0)),
    ("id IN (5, 77, 1001, 2999, 3100)", |r| {
        [5, 77, 1001, 2999, 3100].contains(&r.0)
    }),
    ("k = 7", |r| r.1 == 7),
    ("k BETWEEN 3 AND 5", |r| (3..=5).contains(&r.1)),
    ("k = 7 AND v > 1500", |r| r.1 == 7 && r.2 > 1500),
    ("v < 30", |r| r.2 < 30),
    ("id IN (5, 77, 1001, 2999, 3100) AND v > 50", |r| {
        [5, 77, 1001, 2999, 3100].contains(&r.0) && r.2 > 50
    }),
    ("id IN (5, NULL, 1001, 1001)", |r| [5, 1001].contains(&r.0)),
];

/// COUNT(*), SUM(v) and SUM(k) of the table
fn totals(db: &Database) -> (i64, i64, i64) {
    let row = db
        .query("SELECT COUNT(*), SUM(v), SUM(k) FROM t", ())
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    (
        row.get(0).unwrap(),
        row.get(1).unwrap(),
        row.get(2).unwrap(),
    )
}

fn model_totals(model: &Model) -> (i64, i64, i64) {
    (
        model.len() as i64,
        model.iter().map(|r| r.2).sum(),
        model.iter().map(|r| r.1).sum(),
    )
}

#[test]
fn an_update_or_delete_of_sealed_rows_changes_the_rows_its_where_passes() {
    let mut wrong = Vec::new();
    for state in &STATES {
        for (sql_where, passes) in SHAPES {
            let dir = tempfile::tempdir().unwrap();
            let (db, mut model) = open(dir.path(), state);
            let sql = format!("UPDATE t SET v = -v WHERE {sql_where}");
            let want = model.iter().filter(|r| passes(r)).count() as i64;
            let got = db.execute(&sql, ()).unwrap();
            for row in model.iter_mut().filter(|r| passes(r)) {
                row.2 = -row.2;
            }
            if got != want || totals(&db) != model_totals(&model) {
                wrong.push(format!("{sql}: {got} rows, want {want}"));
            }
            let sql = format!("DELETE FROM t WHERE {sql_where}");
            let want = model.iter().filter(|r| passes(r)).count() as i64;
            let got = db.execute(&sql, ()).unwrap();
            model.retain(|r| !passes(r));
            if got != want || totals(&db) != model_totals(&model) {
                wrong.push(format!("{sql}: {got} rows, want {want}"));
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

#[cfg(feature = "test-failpoints")]
#[test]
fn a_narrow_update_or_delete_asks_only_the_sealed_rows_a_read_reads() {
    use stoolap::test_failpoints::{cold_delete_rows_walked, cold_update_rows_walked};
    let dir = tempfile::tempdir().unwrap();
    let (db, _) = open(dir.path(), &State::Sealed);
    let mut wrong = Vec::new();
    for (sql_where, rows, most) in [
        ("id BETWEEN 100 AND 109", 10, 10),
        ("id IN (5, 77, 1001)", 3, 3),
        ("k = 7", 60, 60),
    ] {
        let before = cold_update_rows_walked();
        let sql = format!("UPDATE t SET v = v + 1 WHERE {sql_where}");
        assert_eq!(db.execute(&sql, ()).unwrap(), rows, "{sql}");
        let walked = cold_update_rows_walked() - before;
        if walked > most {
            wrong.push(format!("{sql}: {walked} sealed rows asked, at most {most}"));
        }
    }
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    for (sql_where, rows, most) in [
        ("id BETWEEN 200 AND 209", 10, 10),
        ("id IN (6, 78, 1002)", 3, 3),
        // 208, of the range above, held k = 8
        ("k = 8", 59, 60),
    ] {
        let before = cold_delete_rows_walked();
        let sql = format!("DELETE FROM t WHERE {sql_where}");
        assert_eq!(db.execute(&sql, ()).unwrap(), rows, "{sql}");
        let walked = cold_delete_rows_walked() - before;
        if walked > most {
            wrong.push(format!("{sql}: {walked} sealed rows asked, at most {most}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_narrow_write_beside_many_hot_rows_asks_the_hot_store_row_by_row() {
    use stoolap::test_failpoints::write_hot_id_gathers;
    let dir = tempfile::tempdir().unwrap();
    let (db, model) = open(dir.path(), &State::HalfChanged);
    let count = |passes: &dyn Fn(&(i64, i64, i64)) -> bool| {
        model.iter().filter(|r| passes(r)).count() as i64
    };
    for (sql, want) in [
        (
            "UPDATE t SET v = v + 1 WHERE id BETWEEN 101 AND 110",
            count(&|r| (101..=110).contains(&r.0)),
        ),
        ("DELETE FROM t WHERE k = 7", count(&|r| r.1 == 7)),
    ] {
        let before = write_hot_id_gathers();
        assert_eq!(db.execute(sql, ()).unwrap(), want, "{sql}");
        assert_eq!(
            write_hot_id_gathers() - before,
            0,
            "{sql} gathered the hot ids"
        );
    }
    let before = write_hot_id_gathers();
    db.execute("UPDATE t SET v = v + 1 WHERE v < 1000000", ())
        .unwrap();
    assert!(
        write_hot_id_gathers() > before,
        "a statement reading every sealed row gathers the hot ids once"
    );
}
