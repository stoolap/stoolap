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

//! A read that stops early reads no more of an index range's rows than it
//! hands on (#1454)

#![cfg(feature = "test-failpoints")]

use std::cell::Cell;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Mutex};
use std::time::Duration;

use stoolap::core::{Result, Value};
use stoolap::executor::DeadlineSite;
use stoolap::functions::scalar::SleepFunction;
use stoolap::functions::{global_registry, FunctionInfo, ScalarFunction};
use stoolap::test_failpoints::{
    after_hot_ids_step, hot_index_rows_read, keep_deadlines, pass_deadline_at_here,
    prepared_strategy_runs_here, reset_scan_paths, scan_paths_taken, FailpointGuard,
    PreparedStrategy,
};
use stoolap::{Database, Error};

const ROWS: i64 = 20_000;

/// The most rows of an index's ids a scan's first two steps read
const TWO_STEPS: usize = 64 + 128;

/// `ROWS` rows of `p`, `v` the row's id, indexed on `v`, and `joined` rows
/// of `b`
fn open(dsn: &str, joined: i64) -> Database {
    let db = Database::open(dsn).unwrap();
    for sql in [
        "CREATE TABLE p (id INTEGER PRIMARY KEY, v INTEGER, note TEXT)".to_string(),
        "CREATE INDEX p_v ON p(v)".to_string(),
        "CREATE TABLE b (id INTEGER PRIMARY KEY, v INTEGER)".to_string(),
        format!(
            "INSERT INTO p SELECT value, value, CAST(value AS TEXT) \
             FROM generate_series(1, {ROWS})"
        ),
    ] {
        db.execute(&sql, ()).unwrap();
    }
    if joined > 0 {
        let sql = format!("INSERT INTO b SELECT value, value FROM generate_series(1, {joined})");
        db.execute(&sql, ()).unwrap();
    }
    db
}

fn ids(db: &Database, sql: &str) -> Vec<i64> {
    let rows = db.query(sql, ()).unwrap();
    let mut ids: Vec<i64> = rows
        .map(|row| row.unwrap().get::<i64>(0).unwrap())
        .collect();
    ids.sort_unstable();
    ids
}

/// The sorted answer of `sql` and the rows of index ids its scans read
fn counted(db: &Database, sql: &str) -> (Vec<i64>, usize) {
    let before = hot_index_rows_read();
    let answer = ids(db, sql);
    (answer, hot_index_rows_read() - before)
}

fn join(range: &str, limit: &str) -> String {
    format!(
        "WITH young AS (SELECT * FROM p WHERE {range}), rich AS (SELECT * FROM b WHERE v > 0) \
         SELECT y.id FROM young y INNER JOIN rich r ON y.id = r.id {limit}"
    )
}

#[test]
fn a_limited_join_reads_its_index_side_as_far_as_it_joins() {
    let db = open("memory://limited_index_read_join", 50);
    let expected: Vec<i64> = (1..=50).collect();
    for range in ["v > 0", "v <= 2000"] {
        reset_scan_paths();
        let (answer, read) = counted(&db, &join(range, "LIMIT 50"));
        assert_eq!(answer, expected, "{range}");
        assert!(read <= TWO_STEPS, "{range}: {read} rows of index ids read");
        assert!(
            scan_paths_taken().contains(&"index_streamed"),
            "{range}: {:?}",
            scan_paths_taken()
        );
    }
}

#[test]
fn a_join_without_a_limit_reads_its_index_side_at_once() {
    let db = open("memory://limited_index_read_whole", 50);
    reset_scan_paths();
    let (answer, read) = counted(&db, &join("v <= 2000", ""));
    assert_eq!(answer, (1..=50).collect::<Vec<_>>());
    assert_eq!(read, 2000);
    assert!(!scan_paths_taken().contains(&"index_streamed"));
}

#[test]
fn a_side_whose_where_can_fail_answers_as_its_rows_are_joined() {
    // The CAST is asked of the rows the join reads, a row it never reaches
    // raising nothing, as before
    let db = open("memory://limited_index_read_fallible", 0);
    db.execute(
        "INSERT INTO b SELECT value * 200, value FROM generate_series(1, 50)",
        (),
    )
    .unwrap();
    db.execute("UPDATE p SET note = 'bad' WHERE id = 15000", ())
        .unwrap();
    let sql = join("v > 0 AND CAST(note AS INTEGER) > 0", "LIMIT 50");
    let (answer, read) = counted(&db, &sql);
    assert_eq!(answer, (1..=50).map(|id| id * 200).collect::<Vec<_>>());
    assert!(read < ROWS as usize, "{read} rows of index ids read");
}

/// Runs the join, `write`s from another thread once its side read its
/// first step, then reads on: the rows are the ones the read began with,
/// or none when the writes overtook the statement's view, which runs the
/// statement again over the table they left
fn read_on_after(dsn: &str, write: &'static [&'static str], overtaken: bool) {
    // The joined rows lie apart, so the side is read in several steps
    let db = open(dsn, 0);
    db.execute(
        "INSERT INTO b SELECT value * 200, value FROM generate_series(1, 50)",
        (),
    )
    .unwrap();
    let writer = db.clone();
    let written = Rc::new(Cell::new(false));
    let done = Rc::clone(&written);
    let read_then = Rc::new(Cell::new(0));
    let read_at = Rc::clone(&read_then);
    let before = hot_index_rows_read();
    after_hot_ids_step(move || {
        read_at.set(hot_index_rows_read() - before);
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let wrote = write.iter().all(|sql| writer.execute(sql, ()).is_ok());
            let _ = tx.send(wrote);
        });
        done.set(rx.recv_timeout(Duration::from_secs(5)) == Ok(true));
    });
    let sql = "WITH young AS (SELECT * FROM p WHERE v > 0), \
               rich AS (SELECT * FROM b WHERE v > 0) \
               SELECT y.id, y.note FROM young y INNER JOIN rich r ON y.id = r.id LIMIT 50";
    let rows = db.query(sql, ()).unwrap();
    let mut seen: Vec<(i64, String)> = rows
        .map(|row| {
            let row = row.unwrap();
            (row.get::<i64>(0).unwrap(), row.get::<String>(1).unwrap())
        })
        .collect();
    assert!(written.get(), "{dsn}: {write:?} ran inside the read");
    assert!(
        read_then.get() <= 64,
        "{dsn}: {} rows read",
        read_then.get()
    );
    seen.sort_unstable();
    let expected: Vec<(i64, String)> = match overtaken {
        true => Vec::new(),
        false => (1..=50).map(|n| (n * 200, (n * 200).to_string())).collect(),
    };
    assert_eq!(seen, expected, "{dsn}: {write:?}");
}

#[test]
fn an_index_join_asks_its_blocks_with_the_rows_its_outer_side_holds() {
    // Ten outer rows pass the side's WHERE among the 20,000 its index
    // holds: the block probes per call for so few rows, as before, the
    // side read at once to count them
    let db = open("memory://limited_index_read_blocks", ROWS);
    for sql in [
        "UPDATE p SET note = 'x' WHERE id % 2000 = 0",
        "CREATE TABLE c (id INTEGER PRIMARY KEY, k INTEGER, j INTEGER)",
        "INSERT INTO c SELECT value, value, value FROM generate_series(1, 5000)",
        "CREATE INDEX c_k ON c(k)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    for sql in [
        "WITH y AS (SELECT * FROM p WHERE v > 0 AND note = 'x') \
         SELECT y.id FROM y INNER JOIN b ON b.id = y.id \
         WHERE EXISTS (SELECT 1 FROM c WHERE c.k = y.v AND c.j = b.v) LIMIT 1000",
        "SELECT y.id FROM (SELECT * FROM p WHERE v > 0 AND note = 'x') y \
         INNER JOIN b ON b.id = y.id \
         WHERE EXISTS (SELECT 1 FROM c WHERE c.k = y.v AND c.j = b.v) LIMIT 1000",
    ] {
        let probes = prepared_strategy_runs_here(PreparedStrategy::Probe);
        let sets = prepared_strategy_runs_here(PreparedStrategy::KeyedSet);
        reset_scan_paths();
        assert_eq!(ids(&db, sql), vec![2000, 4000]);
        let ran =
            [PreparedStrategy::Probe, PreparedStrategy::KeyedSet].map(prepared_strategy_runs_here);
        assert_eq!(ran, [probes + 10, sets], "{sql}");
        assert!(!scan_paths_taken().contains(&"index_streamed"), "{sql}");
    }
}

#[test]
fn a_deadline_passed_between_two_steps_stops_the_lazy_read() {
    let _guard = FailpointGuard::new();
    let db = open("memory://limited_index_read_deadline", 0);
    db.execute(
        "INSERT INTO b SELECT value * 200, value FROM generate_series(1, 50)",
        (),
    )
    .unwrap();
    let before = hot_index_rows_read();
    after_hot_ids_step(|| pass_deadline_at_here(DeadlineSite::StorageRead));
    let read: Vec<_> = match db.query_with_timeout(&join("v > 0", "LIMIT 50"), (), 60_000) {
        Ok(rows) => rows.collect(),
        Err(error) => vec![Err(error)],
    };
    keep_deadlines();
    assert!(
        matches!(read.last(), Some(Err(Error::QueryCancelled))),
        "{read:?}"
    );
    // The first step, then the charge of the next one's first run
    let read = hot_index_rows_read() - before;
    assert!(read <= TWO_STEPS, "{read} rows of index ids read");
}

#[test]
fn a_lazy_side_reads_its_rows_as_they_were_when_it_began() {
    const CHANGED: &[&str] = &[
        "UPDATE p SET note = 'x' WHERE id % 2 = 0",
        "DELETE FROM p WHERE id % 3 = 0",
    ];
    const SEALED: &[&str] = &[
        "UPDATE p SET note = 'x' WHERE id % 2 = 0",
        "DELETE FROM p WHERE id % 3 = 0",
        "PRAGMA CHECKPOINT",
    ];
    read_on_after("memory://limited_index_read_changed", CHANGED, false);
    let truncate = &["TRUNCATE TABLE p"];
    read_on_after("memory://limited_index_read_truncated", truncate, true);
    let dir = tempfile::tempdir().unwrap();
    read_on_after(&format!("file://{}", dir.path().display()), SEALED, false);
}

#[test]
fn a_thinned_side_read_in_long_runs_keeps_its_rows() {
    // The side's WHERE keeps five rows lying apart in row id order, so its
    // read grows to runs read by walking the ids they span; writes after
    // its first step change none of the rows it hands on
    let db = open("memory://limited_index_read_thinned", 0);
    for sql in [
        "UPDATE p SET v = (id * 7919) % 20000 + 1",
        "UPDATE p SET note = 'x' WHERE id % 4000 = 0",
        "INSERT INTO b SELECT value * 1000, value FROM generate_series(1, 20)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let writer = db.clone();
    let wrote = Rc::new(Cell::new(false));
    let once = Rc::clone(&wrote);
    after_hot_ids_step(move || {
        if once.replace(true) {
            return;
        }
        let writer = writer.clone();
        std::thread::spawn(move || {
            for sql in [
                "UPDATE p SET note = 'x' WHERE id % 1000 = 0",
                "DELETE FROM p WHERE id = 8000",
            ] {
                writer.execute(sql, ()).unwrap();
            }
        })
        .join()
        .unwrap();
    });
    let before = hot_index_rows_read();
    let sql = "WITH y AS (SELECT * FROM p WHERE v > 0 AND note = 'x'), \
               r AS (SELECT * FROM b WHERE v > 0) \
               SELECT y.id FROM y INNER JOIN r ON y.id = r.id LIMIT 50";
    assert_eq!(ids(&db, sql), vec![4000, 8000, 12000, 16000, 20000]);
    assert!(wrote.get());
    assert_eq!(hot_index_rows_read() - before, ROWS as usize);
}

#[test]
fn a_long_run_from_the_least_to_the_greatest_row_id_reads_its_rows() {
    // The two ids lie in the side's third run, of 256 ids: their span is
    // every integer a key holds, too wide to walk
    let db = open("memory://limited_index_read_extreme_ids", 0);
    for id in [i64::MIN + 1, i64::MAX] {
        db.execute("INSERT INTO p VALUES ($1, 200, 'x')", (id,))
            .unwrap();
        db.execute("INSERT INTO b VALUES ($1, 1)", (id,)).unwrap();
    }
    let sql = "WITH y AS (SELECT * FROM p WHERE v > 0 AND note = 'x'), \
               r AS (SELECT * FROM b WHERE v > 0) \
               SELECT y.id FROM y INNER JOIN r ON y.id = r.id LIMIT 50";
    reset_scan_paths();
    assert_eq!(ids(&db, sql), vec![i64::MIN + 1, i64::MAX]);
    assert!(scan_paths_taken().contains(&"index_streamed"));
}

static CHURNED: AtomicBool = AtomicBool::new(false);
static CHURN_DB: Mutex<Option<Database>> = Mutex::new(None);

/// On its first call, commits 5,000 updates of the row with id 1 of `p`
/// from another thread; 1 on every call
#[derive(Default)]
struct Churn;

impl ScalarFunction for Churn {
    fn name(&self) -> &str {
        "CHURN"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo {
            name: "CHURN".into(),
            ..SleepFunction.info()
        }
    }

    fn evaluate(&self, _args: &[Value]) -> Result<Value> {
        if !CHURNED.swap(true, Ordering::SeqCst) {
            let db = CHURN_DB.lock().unwrap().clone().unwrap();
            std::thread::spawn(move || {
                for n in 0..5000 {
                    let sql = "UPDATE p SET note = $1 WHERE id = 1";
                    db.execute(sql, (n.to_string(),)).unwrap();
                }
            })
            .join()
            .unwrap();
        }
        Ok(Value::Integer(1))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(Self)
    }
}

#[test]
fn a_lazy_read_under_a_deadline_passes_versions_committed_after_it_began() {
    // The joined side's root holds versions of its first row the statement
    // does not see, committed after it began and before the side opened:
    // the timed read passes them to the one it sees
    let _ = global_registry().register_scalar::<Churn>();
    let db = open("memory://limited_index_read_long_chain", 50);
    *CHURN_DB.lock().unwrap() = Some(db.clone());
    let sql = "WITH r AS (SELECT * FROM b WHERE v > 0 AND CHURN() > 0), \
               y AS (SELECT * FROM p WHERE v > 0) \
               SELECT y.id, y.note FROM y INNER JOIN r ON y.id = r.id LIMIT 50";
    reset_scan_paths();
    let rows: Vec<(i64, String)> = (db.query_with_timeout(sql, (), 60_000).unwrap())
        .map(|row| {
            let row = row.unwrap();
            (row.get::<i64>(0).unwrap(), row.get::<String>(1).unwrap())
        })
        .collect();
    assert!(CHURNED.load(Ordering::SeqCst));
    assert!(scan_paths_taken().contains(&"index_streamed"));
    assert!(rows.contains(&(1, "1".to_string())), "{rows:?}");
}
