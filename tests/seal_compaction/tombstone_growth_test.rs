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

//! A table's tombstones are appended to while readers hold them: no reader
//! gains or loses one as the table that holds them grows, and compaction,
//! a reopen and TRUNCATE leave the rows a full copy would

#![cfg(feature = "test-failpoints")]

use std::path::Path;
use std::sync::mpsc;
use std::thread::JoinHandle;
use std::time::Duration;

use stoolap::core::IsolationLevel;
use stoolap::test_failpoints::{
    after_cold_view_begun, after_tombstones_grown, before_cold_view, FailpointGuard,
};
use stoolap::Database;

const WATCHDOG: Duration = Duration::from_secs(20);

fn open(dir: &Path) -> Database {
    Database::open(&format!(
        "file://{}?checkpoint_interval=3600&compact_threshold=1000",
        dir.display()
    ))
    .unwrap()
}

/// Seals the rows (id, id) for the ids into one volume
fn seal(db: &Database, ids: std::ops::RangeInclusive<i64>) {
    let values: Vec<String> = ids.map(|id| format!("({id}, {id})")).collect();
    db.execute(&format!("INSERT INTO t VALUES {}", values.join(",")), ())
        .unwrap();
    db.engine().seal_for_test().unwrap();
}

/// (rows, sum of v) by a scan, and the rows found of ids 1, 2 and 6000 by key
fn read(db: &Database) -> (i64, i64, [i64; 3]) {
    let one = |sql: &str| -> i64 { db.query_one(sql, ()).unwrap() };
    let by_key = |id: i64| one(&format!("SELECT COUNT(*) FROM t WHERE id = {id}"));
    (
        one("SELECT COUNT(*) FROM t"),
        one("SELECT COALESCE(SUM(v), 0) FROM t"),
        [by_key(1), by_key(2), by_key(6000)],
    )
}

#[test]
fn the_rows_stay_the_same_through_growth_compaction_reopen_and_truncate() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)", ())
        .unwrap();
    seal(&db, 1..=3000);
    seal(&db, 3001..=6000);
    assert_eq!(read(&db), (6000, 18_003_000, [1, 1, 1]));

    let mut old = db
        .begin_with_isolation(IsolationLevel::SnapshotIsolation)
        .unwrap();
    let mut old_count = || -> i64 {
        let mut rows = old.query("SELECT COUNT(*) FROM t", ()).unwrap();
        rows.next().unwrap().unwrap().get(0).unwrap()
    };
    assert_eq!(old_count(), 6000);
    // One commit for 50 rows and then one a row, over several sizes of the
    // table; the even ids go
    db.execute("DELETE FROM t WHERE id <= 100 AND id % 2 = 0", ())
        .unwrap();
    for id in (102..=2000).step_by(2) {
        db.execute("DELETE FROM t WHERE id = $1", (id,)).unwrap();
    }
    db.execute("DELETE FROM t WHERE id > 2000 AND id % 2 = 0", ())
        .unwrap();
    let odd = (3000, 9_000_000, [1, 0, 0]);
    assert_eq!(read(&db), odd);
    assert_eq!(old_count(), 6000, "a snapshot lost rows deleted after it");
    db.engine().compact_for_test().unwrap();
    assert_eq!(read(&db), odd);
    assert_eq!(old_count(), 6000, "a snapshot lost rows to a compaction");
    old.rollback().unwrap();
    drop(old);

    seal(&db, 6001..=6010);
    db.execute("DELETE FROM t WHERE id > 6000", ()).unwrap();
    assert_eq!(read(&db), odd);
    db.execute("PRAGMA COMPACT_THRESHOLD = 2", ()).unwrap();
    db.engine().compact_for_test().unwrap();
    assert_eq!(read(&db), odd);
    db.close().unwrap();
    drop(db);

    let db = open(dir.path());
    assert_eq!(read(&db), odd);
    db.execute("DELETE FROM t WHERE id = 1", ()).unwrap();
    assert_eq!(read(&db), (2999, 8_999_999, [0, 0, 0]));
    db.execute("TRUNCATE TABLE t", ()).unwrap();
    assert_eq!(read(&db), (0, 0, [0, 0, 0]));
    seal(&db, 1..=2);
    db.execute("DELETE FROM t WHERE id = 2", ()).unwrap();
    assert_eq!(read(&db), (1, 1, [1, 0, 0]));
    db.close().unwrap();
    drop(db);

    let db = open(dir.path());
    assert_eq!(read(&db), (1, 1, [1, 0, 0]));
}

#[test]
fn a_read_before_during_and_after_a_growth_of_the_tombstones_sees_its_rows() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)", ())
        .unwrap();
    seal(&db, 1..=500);

    let mut grown_at = Vec::new();
    for id in 1..=400_i64 {
        let (capture, reading) = read_up_to_the_capture(db.clone());
        let (growing, grown) = mpsc::channel();
        let deleter = db.clone();
        after_cold_view_begun(move || {
            let deleting = std::thread::spawn(move || {
                after_tombstones_grown(move || {
                    growing.send(id).unwrap();
                    drop(capture);
                });
                deleter.execute("DELETE FROM t WHERE id = $1", (id,))
            });
            assert_eq!(deleting.join().unwrap().unwrap(), 1);
        });
        let before: Vec<i64> = (id..=500).collect();
        assert_eq!(ids(&db), before, "captured before the DELETE of {id}");
        // Its cut is from before that commit, its tombstones hold it already
        let rows = reading.join().unwrap();
        assert_eq!(rows, before, "captured as the DELETE of {id} grew");
        assert_eq!(ids(&db), before[1..], "begun after the DELETE of {id}");
        grown_at.extend(grown.try_iter());
    }
    assert_eq!(grown_at, [1, 8, 15, 29, 57, 113, 225]);
}

/// The ids of the rows an aggregate reads, in order, one as often as it is read
fn ids(db: &Database) -> Vec<i64> {
    let mut ids = Vec::new();
    for row in db
        .query("SELECT v, COUNT(*) FROM t GROUP BY v", ())
        .unwrap()
    {
        let row = row.unwrap();
        let times: i64 = row.get(1).unwrap();
        ids.extend((0..times).map(|_| row.get::<i64>(0).unwrap()));
    }
    ids.sort_unstable();
    ids
}

/// Starts a read of the ids on a thread of its own and returns when it is
/// about to ask for the lock on the tombstones; it asks as the sender drops
fn read_up_to_the_capture(db: Database) -> (mpsc::Sender<()>, JoinHandle<Vec<i64>>) {
    let (come, came) = mpsc::channel();
    let (capture, captured) = mpsc::channel();
    let reading = std::thread::spawn(move || {
        before_cold_view(move || {
            come.send(()).unwrap();
            let _ = captured.recv();
        });
        ids(&db)
    });
    came.recv_timeout(WATCHDOG)
        .expect("the reader did not come to its capture");
    (capture, reading)
}
