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

//! A snapshot sees the commits complete when it begins and no other: a
//! commit in flight then stays out of sight after it completes, in the hot
//! store and in the volumes, through seal, compaction and GC

#![cfg(feature = "test-failpoints")]

use std::path::Path;
use std::sync::mpsc;
use std::thread::JoinHandle;
use std::time::Duration;

use stoolap::Database;

const WATCHDOG: Duration = Duration::from_secs(15);

const QUERIES: &[&str] = &[
    "SELECT id, v FROM t ORDER BY id",
    "SELECT v FROM t WHERE id = 1",
    "SELECT v FROM t WHERE id = 2",
    "SELECT id FROM t WHERE id IN (1, 2, 3) ORDER BY id LIMIT 2",
    "SELECT id FROM t WHERE v >= 10 ORDER BY id",
    "SELECT COUNT(*) FROM t",
    "SELECT SUM(v) FROM t",
    "SELECT MIN(v), MAX(v) FROM t",
    "SELECT id, CASE WHEN v > 15 THEN 'big' ELSE 'small' END FROM t ORDER BY id",
    "SELECT v, COUNT(*) FROM t GROUP BY v HAVING COUNT(*) > 0 ORDER BY v",
];

fn answers(db: &Database) -> Vec<String> {
    QUERIES
        .iter()
        .map(|sql| {
            let rows: Vec<String> = db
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
            format!("{sql} -> {}", rows.join(" | "))
        })
        .collect()
}

fn ids(db: &Database) -> Vec<i64> {
    db.query("SELECT id FROM t ORDER BY id", ())
        .unwrap()
        .map(|row| row.unwrap().get(0).unwrap())
        .collect()
}

fn prepared_ids(db: &Database) -> Vec<i64> {
    db.prepare("SELECT id FROM t WHERE id >= $1 ORDER BY id")
        .unwrap()
        .query((1,))
        .unwrap()
        .map(|row| row.unwrap().get(0).unwrap())
        .collect()
}

/// A commit of `sqls` on another handle, held before it becomes visible
struct Held {
    finish: mpsc::Sender<()>,
    commit: JoinHandle<()>,
}

impl Held {
    fn start(db: &Database, sqls: &'static [&'static str]) -> Self {
        let (published_tx, published_rx) = mpsc::channel();
        let (finish, finish_rx) = mpsc::channel::<()>();
        let writer = db.clone();
        let commit = std::thread::spawn(move || {
            let mut tx = writer.begin().unwrap();
            for sql in sqls {
                tx.execute(sql, ()).unwrap();
            }
            stoolap::test_failpoints::before_commit_visible(move || {
                published_tx.send(()).unwrap();
                finish_rx.recv_timeout(WATCHDOG).unwrap();
            });
            tx.commit().unwrap();
        });
        published_rx.recv_timeout(WATCHDOG).unwrap();
        Self { finish, commit }
    }

    fn complete(self) {
        self.finish.send(()).unwrap();
        self.commit.join().unwrap();
    }
}

fn open_file(dir: &Path) -> Database {
    Database::open(&format!(
        "file://{}?checkpoint_interval=3600",
        dir.display()
    ))
    .unwrap()
}

fn table(db: &Database, sealed: bool) {
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1, 10)", ()).unwrap();
    if sealed {
        db.engine().seal_for_test().unwrap();
    }
}

/// One commit deletes row 1 and inserts row 2 and is held in flight;
/// another inserts row 3 and completes; then a snapshot begins
fn check(db: &Database, read_in_flight: bool, maintain: &dyn Fn(&Database)) -> Vec<String> {
    let held = Held::start(
        db,
        &["DELETE FROM t WHERE id = 1", "INSERT INTO t VALUES (2, 20)"],
    );
    db.execute("INSERT INTO t VALUES (3, 30)", ()).unwrap();
    let reader = db.clone();
    reader
        .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
        .unwrap();
    let mut wrong = Vec::new();
    let in_flight = read_in_flight.then(|| answers(&reader));
    if read_in_flight && ids(&reader) != [1, 3] {
        wrong.push(format!(
            "in flight: ids {:?}, expected [1, 3]",
            ids(&reader)
        ));
    }
    held.complete();
    let stage = |name: &str, wrong: &mut Vec<String>| {
        let seen = ids(&reader);
        if seen != [1, 3] {
            wrong.push(format!("{name}: ids {seen:?}, expected [1, 3]"));
        }
        let prepared = prepared_ids(&reader);
        if prepared != [1, 3] {
            wrong.push(format!(
                "{name}: prepared ids {prepared:?}, expected [1, 3]"
            ));
        }
        if let Some(before) = &in_flight {
            for (now, then) in answers(&reader).iter().zip(before) {
                if now != then {
                    wrong.push(format!("{name}: {now}, in flight {then}"));
                }
            }
        }
    };
    stage("completed", &mut wrong);
    maintain(db);
    stage("maintained", &mut wrong);
    reader.execute("COMMIT", ()).unwrap();
    let after = ids(db);
    if after != [2, 3] {
        wrong.push(format!("a later read: ids {after:?}, expected [2, 3]"));
    }
    wrong
}

fn gc(db: &Database) {
    db.engine().registry().run_gc();
}

fn seal_compact_gc(db: &Database) {
    db.engine().seal_for_test().unwrap();
    db.engine().compact_for_test().unwrap();
    gc(db);
}

#[test]
fn a_snapshot_keeps_out_a_hot_commit_in_flight_at_its_begin() {
    let mut wrong = Vec::new();
    for read_in_flight in [true, false] {
        let db =
            Database::open(&format!("memory://snapshot_begin_cut_hot_{read_in_flight}")).unwrap();
        table(&db, false);
        for line in check(&db, read_in_flight, &gc) {
            wrong.push(format!("read in flight {read_in_flight}: {line}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_snapshot_keeps_out_a_commit_in_flight_at_its_begin_over_sealed_rows() {
    let mut wrong = Vec::new();
    for read_in_flight in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let db = open_file(dir.path());
        table(&db, true);
        for line in check(&db, read_in_flight, &seal_compact_gc) {
            wrong.push(format!("read in flight {read_in_flight}: {line}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_snapshot_set_inside_a_transaction_reads_the_commits_complete_at_the_set() {
    let db = Database::open("memory://snapshot_begin_cut_set").unwrap();
    table(&db, false);
    let held = Held::start(&db, &["INSERT INTO t VALUES (2, 20)"]);
    let reader = db.clone();
    reader.execute("BEGIN", ()).unwrap();
    assert_eq!(ids(&reader), [1]);
    db.execute("INSERT INTO t VALUES (4, 40)", ()).unwrap();
    reader
        .execute("SET isolation_level = 'SNAPSHOT'", ())
        .unwrap();
    assert_eq!(ids(&reader), [1, 4], "the commits complete at the SET");
    held.complete();
    assert_eq!(ids(&reader), [1, 4], "a commit in flight at the SET");
    reader
        .execute("SET isolation_level = 'SNAPSHOT'", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (5, 50)", ()).unwrap();
    assert_eq!(ids(&reader), [1, 4], "a second SET moved the snapshot");
    reader.execute("COMMIT", ()).unwrap();
    assert_eq!(ids(&db), [1, 2, 4, 5]);
}
