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

//! The log is cut while writers go on: every copy of the files taken around
//! a cut opens with the rows of some moment no older than what was promised

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

use stoolap::storage::mvcc::wal_manager::CheckpointMetadata;
use stoolap::test_failpoints as fp;
use stoolap::Database;

use crate::synced_copy::synced_copy;

const MODES: [&str; 3] = ["normal", "full", "none"];
/// The updates that fill a row's chain with the ten versions it may hold
const FULL_HISTORY: i64 = 9;

type Rows = BTreeMap<i64, i64>;

/// No interval sync and no cycle of its own during a test
fn open(dir: &Path, sync: &str) -> Database {
    let dir = dir.display();
    Database::open(&format!(
        "file://{dir}?sync={sync}&sync_interval_ms=3600000&checkpoint_interval=3600"
    ))
    .unwrap_or_else(|e| panic!("{dir}: {e}"))
}

fn exec(db: &Database, sql: &str) {
    db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
}

fn pairs(db: &Database, sql: &str) -> Vec<(i64, i64)> {
    let rows = db.query(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    rows.map(|row| {
        let row = row.unwrap();
        (row.get(0).unwrap(), row.get(1).unwrap())
    })
    .collect()
}

fn rows(db: &Database, table: &str) -> Rows {
    let found = pairs(db, &format!("SELECT id, n FROM {table}"));
    let rows: Rows = found.iter().copied().collect();
    assert_eq!(rows.len(), found.len(), "{table} holds an id twice");
    rows
}

/// The files as written: what a killed process leaves
fn written_copy(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let path = entry.unwrap().path();
        let target = to.join(path.file_name().unwrap());
        if path.is_dir() {
            written_copy(&path, &target);
        } else if path.file_name().unwrap() != "db.lock" {
            std::fs::copy(&path, &target).unwrap();
        }
    }
}

/// A database whose synced files are noted. Fields drop in order: the close
/// writes into the directory
struct Live {
    db: Database,
    dir: tempfile::TempDir,
    _guard: fp::FailpointGuard,
}

impl Live {
    fn new(sync: &str) -> Self {
        let guard = fp::FailpointGuard::new();
        let dir = tempfile::tempdir().unwrap();
        let live = dir.path().join("live");
        fp::note_synced_files_under(Some(&live));
        let db = open(&live, sync);
        Self {
            db,
            dir,
            _guard: guard,
        }
    }

    /// With table t holding ids 1 to 20 in a volume and 21 to 40 hot, n as the id
    fn with_rows(sync: &str) -> Self {
        let live = Self::new(sync);
        exec(
            &live.db,
            "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)",
        );
        exec(
            &live.db,
            "INSERT INTO t SELECT value, value FROM generate_series(1, 20)",
        );
        exec(&live.db, "PRAGMA CHECKPOINT");
        exec(
            &live.db,
            "INSERT INTO t SELECT value, value FROM generate_series(21, 40)",
        );
        live
    }

    fn at(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    /// Takes a loss of power's copy and a killed process's, named by `step`
    fn copies(&self, step: &str) -> impl FnOnce() + 'static {
        let live = self.at("live");
        let (power, killed) = (self.power(step), self.killed(step));
        move || {
            synced_copy(&live, &power);
            written_copy(&live, &killed);
        }
    }

    fn power(&self, step: &str) -> PathBuf {
        self.at(&format!("{step}-power"))
    }

    fn killed(&self, step: &str) -> PathBuf {
        self.at(&format!("{step}-killed"))
    }

    /// The LSN the log may be cut behind
    fn boundary(&self) -> u64 {
        let meta = self.at("live/wal/checkpoint.meta");
        CheckpointMetadata::read_from_file(&meta).map_or(0, |meta| meta.lsn)
    }

    fn log_files(&self) -> Vec<String> {
        let files = std::fs::read_dir(self.at("live/wal")).unwrap();
        let mut names: Vec<String> = files
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .filter(|name| name.ends_with(".log"))
            .collect();
        names.sort();
        names
    }

    /// Runs the background thread's cycle here; whether it cut the log
    fn cycle(&self) -> bool {
        let before = self.boundary();
        self.db.engine().background_checkpoint_for_test().unwrap();
        self.boundary() > before
    }
}

/// A commit on a thread of its own, stopped at the step `arm` names
struct Paused {
    release: mpsc::Sender<()>,
    thread: std::thread::JoinHandle<()>,
}

impl Paused {
    fn start(db: &Database, sql: &'static str, arm: fn(Box<dyn FnOnce()>)) -> Self {
        let db = db.clone();
        let (reached, arrived) = mpsc::channel();
        let (release, released) = mpsc::channel();
        let thread = std::thread::spawn(move || {
            arm(Box::new(move || {
                reached.send(()).unwrap();
                let _ = released.recv();
            }));
            exec(&db, sql);
        });
        arrived.recv().unwrap();
        Self { release, thread }
    }

    fn finish(self) {
        self.release.send(()).unwrap();
        self.thread.join().unwrap();
    }
}

fn with(base: &Rows, changes: &[(i64, Option<i64>)]) -> Rows {
    let mut rows = base.clone();
    for &(id, n) in changes {
        match n {
            Some(n) => rows.insert(id, n),
            None => rows.remove(&id),
        };
    }
    rows
}

fn first_forty() -> Rows {
    (1..=40).map(|id| (id, id)).collect()
}

/// The copies `step` names hold t as one of `states`, each after one commit
/// more; the last one in every copy under full, and in a killed process's copy
/// unless under none, which keeps commits in the process's buffer
fn assert_a_state(live: &Live, sync: &str, step: &str, states: &[Rows]) {
    let newest = states.last().unwrap();
    for (image, acknowledged) in [
        (live.power(step), sync == "full"),
        (live.killed(step), sync != "none"),
    ] {
        let found = rows(&open(&image, "normal"), "t");
        let known = states.iter().rposition(|state| *state == found);
        assert!(known.is_some(), "sync={sync}, {image:?}: {found:?}");
        assert!(
            !acknowledged || found == *newest,
            "sync={sync}, {image:?}: {found:?}"
        );
    }
}

/// Ends the writers also when the test fails
struct StopOnDrop(Arc<AtomicBool>);

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

#[test]
fn the_log_is_cut_while_writers_update_the_same_keys() {
    let live = Live::with_rows("normal");
    let first = live.log_files();
    let stop = Arc::new(AtomicBool::new(false));
    let stopped = StopOnDrop(Arc::clone(&stop));
    let newest: Arc<[AtomicI64; 2]> = Arc::new([AtomicI64::new(0), AtomicI64::new(0)]);
    let (wrote, first_writes) = mpsc::channel();
    let writers: Vec<_> = (0..2)
        .map(|at| {
            let (db, stop, newest) = (live.db.clone(), Arc::clone(&stop), Arc::clone(&newest));
            let mut wrote = Some(wrote.clone());
            std::thread::spawn(move || {
                let range = (at as i64 * 20 + 1, at as i64 * 20 + 20);
                for n in 1000.. {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    exec(
                        &db,
                        &format!(
                            "UPDATE t SET n = {n} WHERE id BETWEEN {} AND {}",
                            range.0, range.1
                        ),
                    );
                    newest[at].store(n, Ordering::Release);
                    if let Some(wrote) = wrote.take() {
                        wrote.send(()).unwrap();
                    }
                }
            })
        })
        .collect();
    for _ in &writers {
        (first_writes.recv_timeout(Duration::from_secs(60))).expect("a writer's first update");
    }
    let mut cuts = 0;
    for cycle in 0..60 {
        let before = [0, 1].map(|at| newest[at].load(Ordering::Acquire));
        if live.cycle() {
            cuts += 1;
        }
        if cuts == 3 {
            live.copies("busy")();
            let found = rows(&open(&live.killed("busy"), "normal"), "t");
            assert_eq!(found.len(), 40, "cycle {cycle}");
            for (id, n) in found {
                let at = usize::from(id > 20);
                assert!(n >= before[at], "row {id} went back to {n}");
            }
            break;
        }
    }
    drop(stopped);
    for writer in writers {
        writer.join().unwrap();
    }
    assert_eq!(cuts, 3, "no quiet moment was needed");
    let left = live.log_files();
    assert!(
        first.iter().all(|name| !left.contains(name)),
        "the old log files are gone: {first:?}, {left:?}"
    );
}

#[test]
fn a_row_replaced_after_the_boundary_is_there_old_or_new() {
    for sync in MODES {
        // In the volume the seal is writing, or only hot before it
        for id in [7, 27] {
            let live = Live::with_rows(sync);
            let writer = live.db.clone();
            let sql = format!("UPDATE t SET n = 1000 WHERE id = {id}");
            fp::after_seal_volumes_built(move || exec(&writer, &sql));
            fp::after_checkpoint_manifests_persisted(live.copies("written"));
            let before = live.boundary();
            exec(&live.db, "PRAGMA CHECKPOINT");
            assert!(live.boundary() > before, "the later row held the cut back");
            live.copies("cut")();
            let states = [first_forty(), with(&first_forty(), &[(id, Some(1000))])];
            assert_a_state(&live, sync, "written", &states);
            assert_a_state(&live, sync, "cut", &states);
        }
    }
}

#[test]
fn an_unfinished_commit_holds_the_cut_only_over_a_row_from_before_the_boundary() {
    for sync in MODES {
        for replaced in [false, true] {
            let live = Live::with_rows(sync);
            let (writer, slot) = (live.db.clone(), Arc::new(Mutex::new(None)));
            let paused = Arc::clone(&slot);
            fp::after_catalog_copies_written(move || {
                if replaced {
                    exec(&writer, "UPDATE t SET n = 1000 WHERE id = 27");
                }
                let commit = Paused::start(
                    &writer,
                    "UPDATE t SET n = 2000 WHERE id = 27",
                    fp::before_commit_marker,
                );
                *paused.lock().unwrap() = Some(commit);
            });
            assert_eq!(live.cycle(), replaced, "sync={sync}, replaced: {replaced}");
            live.copies("unfinished")();
            let mut states = vec![first_forty()];
            if replaced {
                states.push(with(&first_forty(), &[(27, Some(1000))]));
            }
            assert_a_state(&live, sync, "unfinished", &states);
            slot.lock().unwrap().take().unwrap().finish();
            assert!(live.cycle(), "the commit ended");
            live.copies("ended")();
            let ended = with(&first_forty(), &[(27, Some(2000))]);
            assert_a_state(&live, "full", "ended", &[ended]);
        }
    }
}

/// The commit drops every older version but the one it replaces
#[test]
fn an_unfinished_commit_over_a_row_with_a_full_history_holds_the_cut() {
    for sync in MODES {
        let live = Live::with_rows(sync);
        for n in 1..=FULL_HISTORY {
            exec(&live.db, &format!("UPDATE t SET n = {n} WHERE id = 27"));
        }
        let (writer, slot) = (live.db.clone(), Arc::new(Mutex::new(None)));
        let paused = Arc::clone(&slot);
        fp::after_catalog_copies_written(move || {
            let sql = "UPDATE t SET n = 2000 WHERE id = 27";
            let commit = Paused::start(&writer, sql, fp::before_commit_marker);
            *paused.lock().unwrap() = Some(commit);
        });
        assert!(!live.cycle(), "sync={sync}: the older row is nowhere else");
        live.copies("unfinished")();
        let old = with(&first_forty(), &[(27, Some(FULL_HISTORY))]);
        assert_a_state(&live, "full", "unfinished", &[old]);
        slot.lock().unwrap().take().unwrap().finish();
        assert!(live.cycle(), "the commit ended");
    }
}

#[test]
fn an_insert_unfinished_at_the_cut_does_not_hold_it() {
    for sync in MODES {
        let live = Live::with_rows(sync);
        let (writer, slot) = (live.db.clone(), Arc::new(Mutex::new(None)));
        let paused = Arc::clone(&slot);
        fp::after_catalog_copies_written(move || {
            let sql = "INSERT INTO t VALUES (50, 50)";
            let commit = Paused::start(&writer, sql, fp::before_commit_marker);
            *paused.lock().unwrap() = Some(commit);
        });
        assert!(live.cycle(), "sync={sync}: its records lie behind the cut");
        live.copies("unfinished")();
        assert_a_state(&live, "full", "unfinished", &[first_forty()]);
        slot.lock().unwrap().take().unwrap().finish();
        live.copies("ended")();
        let inserted = with(&first_forty(), &[(50, Some(50))]);
        assert_a_state(&live, sync, "ended", &[first_forty(), inserted]);
    }
}

/// The insert took its sequence before the update, which finished first
#[test]
fn an_insert_unfinished_at_the_cut_does_not_hide_an_update_that_finished() {
    for sync in MODES {
        let live = Live::with_rows(sync);
        let (writer, slot) = (live.db.clone(), Arc::new(Mutex::new(None)));
        let paused = Arc::clone(&slot);
        fp::after_seal_volumes_built(move || {
            let sql = "INSERT INTO t VALUES (50, 50)";
            let commit = Paused::start(&writer, sql, fp::before_commit_marker);
            *paused.lock().unwrap() = Some(commit);
            exec(&writer, "UPDATE t SET n = 1000 WHERE id = 27");
        });
        let before = live.boundary();
        exec(&live.db, "PRAGMA CHECKPOINT");
        assert!(
            live.boundary() > before,
            "sync={sync}: the older row is gone"
        );
        live.copies("unfinished")();
        let updated = with(&first_forty(), &[(27, Some(1000))]);
        let states = [first_forty(), updated.clone()];
        assert_a_state(&live, sync, "unfinished", &states);
        slot.lock().unwrap().take().unwrap().finish();
        live.copies("ended")();
        let states = [updated.clone(), with(&updated, &[(50, Some(50))])];
        assert_a_state(&live, sync, "ended", &states);
    }
}

#[test]
fn a_commit_half_recorded_at_the_boundary_is_whole_after_the_cut() {
    for sync in MODES {
        for (sql, change) in [
            ("INSERT INTO t VALUES (50, 50)", (50, Some(50))),
            ("UPDATE t SET n = 1000 WHERE id = 7", (7, Some(1000))),
            ("UPDATE t SET n = 1000 WHERE id = 27", (27, Some(1000))),
            ("DELETE FROM t WHERE id = 7", (7, None)),
            ("DELETE FROM t WHERE id = 27", (27, None)),
        ] {
            let live = Live::with_rows(sync);
            let paused = Paused::start(&live.db, sql, fp::after_table_wal_recorded);
            let other = live.db.clone();
            // Another commit goes on while this one and the boundary stand
            fp::after_catalog_copies_written(move || {
                exec(&other, "UPDATE t SET n = 5 WHERE id = 30");
            });
            assert!(!live.cycle(), "sync={sync}, {sql}: its marker is to come");
            live.copies("half")();
            let without = with(&first_forty(), &[(30, Some(5))]);
            assert_a_state(&live, sync, "half", &[first_forty(), without.clone()]);
            paused.finish();
            assert!(live.cycle(), "sync={sync}, {sql}: the commit ended");
            live.copies("cut")();
            let whole = with(&without, &[change]);
            assert_a_state(&live, "full", "cut", &[whole]);
        }
    }
}

#[test]
fn a_load_into_volumes_over_the_boundary_holds_the_cut() {
    const LOADED: i64 = 70_000;
    for sync in MODES {
        let live = Live::new(sync);
        exec(
            &live.db,
            "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)",
        );
        let input = live.at("rows.csv");
        let mut out = std::io::BufWriter::new(std::fs::File::create(&input).unwrap());
        writeln!(out, "id,n").unwrap();
        for id in 1..=LOADED {
            writeln!(out, "{id},{id}").unwrap();
        }
        drop(out);
        let (engine, meta) = (Arc::clone(live.db.engine()), live.at("live/wal"));
        let lsn = move || {
            CheckpointMetadata::read_from_file(&meta.join("checkpoint.meta"))
                .map_or(0, |meta| meta.lsn)
        };
        let checked = Arc::new(AtomicBool::new(false));
        let ran = Arc::clone(&checked);
        fp::before_volume_load_publishes(move || {
            let before = lsn();
            engine.background_checkpoint_for_test().unwrap();
            assert_eq!(lsn(), before, "the rows are in the log alone");
            ran.store(true, Ordering::Release);
        });
        let sql = format!(
            "COPY t FROM '{}' WITH (FORMAT CSV, HEADER true)",
            input.display()
        );
        assert_eq!(live.db.execute(&sql, ()).unwrap(), LOADED);
        assert!(
            checked.load(Ordering::Acquire),
            "sync={sync}: no cycle ran within the load"
        );
        let all: Rows = (1..=LOADED).map(|id| (id, id)).collect();
        live.copies("loaded")();
        assert_a_state(&live, sync, "loaded", &[Rows::new(), all.clone()]);
        assert!(live.cycle(), "the load ended");
        live.copies("cut")();
        assert_a_state(&live, "full", "cut", &[all]);
    }
}

/// One commit, and what it makes of t
type Commit = (&'static [&'static str], &'static [(i64, Option<i64>)]);

const AFTER_THE_BOUNDARY: [Commit; 7] = [
    (&["UPDATE t SET n = 1007 WHERE id = 7"], &[(7, Some(1007))]),
    (
        &["UPDATE t SET n = 1027 WHERE id = 27"],
        &[(27, Some(1027))],
    ),
    (&["DELETE FROM t WHERE id = 8"], &[(8, None)]),
    (&["DELETE FROM t WHERE id = 28"], &[(28, None)]),
    (
        &[
            "BEGIN",
            "DELETE FROM t WHERE id = 9",
            "INSERT INTO t VALUES (9, 1009)",
            "COMMIT",
        ],
        &[(9, Some(1009))],
    ),
    (
        &[
            "BEGIN",
            "DELETE FROM t WHERE id = 29",
            "INSERT INTO t VALUES (29, 1029)",
            "INSERT INTO u VALUES (1, 1)",
            "COMMIT",
        ],
        &[(29, Some(1029))],
    ),
    (&["INSERT INTO t VALUES (60, 60)"], &[(60, Some(60))]),
];

#[test]
fn every_change_after_the_boundary_survives_the_cut() {
    for sync in MODES {
        for sealed in [true, false] {
            let live = Live::with_rows(sync);
            exec(
                &live.db,
                "CREATE TABLE u (id INTEGER PRIMARY KEY, n INTEGER)",
            );
            let writer = live.db.clone();
            let change = move || {
                for (commit, _) in AFTER_THE_BOUNDARY {
                    for sql in commit {
                        exec(&writer, sql);
                    }
                }
            };
            // The seal of the same cycle moves them, or they came as it built
            match sealed {
                true => fp::after_catalog_copies_written(change),
                false => fp::after_seal_volumes_built(change),
            }
            fp::after_checkpoint_manifests_persisted(live.copies("written"));
            let before = live.boundary();
            exec(&live.db, "PRAGMA CHECKPOINT");
            assert!(live.boundary() > before, "sync={sync}, sealed: {sealed}");
            live.copies("cut")();
            let mut states = vec![first_forty()];
            for (_, changes) in AFTER_THE_BOUNDARY {
                states.push(with(states.last().unwrap(), changes));
            }
            for step in ["written", "cut"] {
                assert_a_state(&live, sync, step, &states);
                for image in [live.power(step), live.killed(step)] {
                    let db = open(&image, "normal");
                    let other_table = rows(&db, "u") == Rows::from([(1, 1)]);
                    let this_table = rows(&db, "t").get(&29) == Some(&1029);
                    assert_eq!(other_table, this_table, "one commit, {image:?}");
                }
            }
        }
    }
}

/// A snapshot that keeps a row inserted after it hot
fn hold_rows_hot(db: &Database) -> Database {
    let reader = db.clone();
    exec(&reader, "BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT");
    assert_eq!(pairs(&reader, "SELECT COUNT(*), 0 FROM t").len(), 1);
    reader
}

#[test]
fn a_schema_change_after_the_boundary_survives_it() {
    type Change = (&'static [&'static str], &'static str, &'static [(i64, i64)]);
    const CHANGES: [Change; 7] = [
        (
            &[
                "ALTER TABLE t ADD COLUMN k INTEGER DEFAULT 4",
                "UPDATE t SET k = 5 WHERE id = 27",
            ],
            "SELECT id, k FROM t WHERE id IN (7, 27) ORDER BY id",
            &[(7, 4), (27, 5)],
        ),
        (
            &["ALTER TABLE t MODIFY COLUMN n TEXT"],
            "SELECT id, LENGTH(n) FROM t WHERE id IN (7, 27) ORDER BY id",
            &[(7, 1), (27, 2)],
        ),
        (
            &[
                "ALTER TABLE t RENAME TO r",
                "UPDATE r SET n = 1 WHERE id = 27",
            ],
            "SELECT id, n FROM r WHERE id IN (7, 27) ORDER BY id",
            &[(7, 7), (27, 1)],
        ),
        (
            &["TRUNCATE TABLE t", "INSERT INTO t VALUES (7, 70)"],
            "SELECT id, n FROM t",
            &[(7, 70)],
        ),
        (
            &[
                "DROP TABLE t",
                "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)",
                "INSERT INTO t VALUES (7, 71)",
            ],
            "SELECT id, n FROM t",
            &[(7, 71)],
        ),
        (
            &[
                "BEGIN",
                "CREATE TABLE c (id INTEGER PRIMARY KEY, n INTEGER)",
                "INSERT INTO c VALUES (1, 2)",
                "COMMIT",
            ],
            "SELECT id, n FROM c",
            &[(1, 2)],
        ),
        (
            &[
                "CREATE INDEX t_n ON t (n)",
                "UPDATE t SET n = 300 WHERE id IN (7, 27)",
            ],
            "SELECT id, n FROM t WHERE n = 300 ORDER BY id",
            &[(7, 300), (27, 300)],
        ),
    ];
    for sync in MODES {
        for (change, query, answer) in CHANGES {
            // Cut in the cycle that took the boundary, or kept over cycles
            for kept in [false, true] {
                let live = Live::with_rows(sync);
                exec(
                    &live.db,
                    "CREATE TABLE s (id INTEGER PRIMARY KEY, n INTEGER)",
                );
                let reader = kept.then(|| hold_rows_hot(&live.db));
                exec(&live.db, "INSERT INTO s VALUES (1, 1)");
                let writer = live.db.clone();
                fp::after_catalog_copies_written(move || {
                    for sql in change {
                        exec(&writer, sql);
                    }
                });
                let what = format!("sync={sync}, kept: {kept}, {change:?}");
                assert_eq!(live.cycle(), !kept, "{what}");
                live.copies("first")();
                let mut steps = vec!["first"];
                if let Some(reader) = reader {
                    live.cycle();
                    live.copies("kept")();
                    exec(&reader, "ROLLBACK");
                    assert!(live.cycle(), "{what}: the reader ended");
                    live.copies("ended")();
                    steps.extend(["kept", "ended"]);
                }
                for step in steps {
                    for image in [live.power(step), live.killed(step)] {
                        let db = open(&image, "normal");
                        assert_eq!(pairs(&db, query), answer, "{what}, {image:?}");
                        assert_eq!(pairs(&db, "SELECT id, n FROM s"), [(1, 1)], "{what}");
                    }
                }
            }
        }
    }
}

#[test]
fn an_id_given_after_the_copies_is_not_given_again_and_the_log_is_cut() {
    for sync in MODES {
        for (change, next) in [
            (
                &["INSERT INTO a (n) VALUES (4)", "DELETE FROM a WHERE n = 4"][..],
                5,
            ),
            (
                &["INSERT INTO a VALUES (100, 4)", "DELETE FROM a WHERE n = 4"],
                101,
            ),
            (&["TRUNCATE TABLE a", "INSERT INTO a (n) VALUES (9)"], 2),
        ] {
            let live = Live::new(sync);
            exec(
                &live.db,
                "CREATE TABLE a (id INTEGER PRIMARY KEY AUTO_INCREMENT, n INTEGER)",
            );
            exec(&live.db, "INSERT INTO a (n) VALUES (1), (2), (3)");
            let writer = live.db.clone();
            // The counter is read for the copies, then written by these
            fp::after_catalog_copies_written(move || {
                for sql in change {
                    exec(&writer, sql);
                }
            });
            assert!(live.cycle(), "sync={sync}, {change:?}");
            live.copies("cut")();
            for image in [live.power("cut"), live.killed("cut")] {
                let db = open(&image, "normal");
                exec(&db, "INSERT INTO a (n) VALUES (50)");
                let given = pairs(&db, "SELECT id, n FROM a WHERE n = 50");
                assert_eq!(given, [(next, 50)], "sync={sync}, {change:?}, {image:?}");
            }
        }
    }
}

/// The ids' records lie before the boundary, the counter's copy is older
#[test]
fn an_id_given_while_the_copies_are_written_does_not_stop_the_cut() {
    let live = Live::new("normal");
    exec(
        &live.db,
        "CREATE TABLE a (id INTEGER PRIMARY KEY AUTO_INCREMENT, n INTEGER)",
    );
    exec(&live.db, "INSERT INTO a (n) VALUES (1)");
    let writer = live.db.clone();
    fp::after_catalog_copies_taken(move || {
        exec(&writer, "INSERT INTO a (n) VALUES (2)");
        exec(&writer, "DELETE FROM a WHERE n = 2");
    });
    assert!(live.cycle());
    live.copies("cut")();
    for image in [live.power("cut"), live.killed("cut")] {
        let db = open(&image, "normal");
        exec(&db, "INSERT INTO a (n) VALUES (50)");
        assert_eq!(pairs(&db, "SELECT id, n FROM a WHERE n = 50"), [(3, 50)]);
    }
}

#[test]
fn a_boundary_a_reader_holds_back_is_kept_and_starts_no_more_log_files() {
    for sync in MODES {
        let live = Live::with_rows(sync);
        let reader = hold_rows_hot(&live.db);
        exec(&live.db, "INSERT INTO t VALUES (50, 50)");
        assert!(!live.cycle(), "the reader does not see the row");
        let files = live.log_files();
        for _ in 0..20 {
            assert!(!live.cycle());
        }
        assert_eq!(live.log_files(), files, "sync={sync}");
        exec(&live.db, "UPDATE t SET n = 1000 WHERE id = 7");
        live.copies("kept")();
        let inserted = with(&first_forty(), &[(50, Some(50))]);
        let updated = with(&inserted, &[(7, Some(1000))]);
        assert_a_state(
            &live,
            sync,
            "kept",
            &[first_forty(), inserted, updated.clone()],
        );
        exec(&reader, "ROLLBACK");
        assert!(live.cycle(), "the first cycle after the reader cuts");
        live.copies("cut")();
        assert_a_state(&live, "full", "cut", &[updated]);
    }
}

#[test]
fn a_row_committed_while_the_copies_are_written_holds_the_cut_while_hot() {
    for sync in MODES {
        let live = Live::with_rows(sync);
        let reader = hold_rows_hot(&live.db);
        let writer = live.db.clone();
        // Its records lie before the boundary
        fp::after_catalog_copies_taken(move || exec(&writer, "INSERT INTO t VALUES (50, 50)"));
        assert!(!live.cycle(), "sync={sync}: the reader keeps the row hot");
        live.copies("hot")();
        let inserted = with(&first_forty(), &[(50, Some(50))]);
        assert_a_state(&live, sync, "hot", &[first_forty(), inserted.clone()]);
        exec(&reader, "ROLLBACK");
        assert!(live.cycle(), "the reader ended");
        live.copies("cut")();
        assert_a_state(&live, "full", "cut", &[inserted]);
    }
}

#[test]
fn a_seal_a_commit_asked_for_takes_no_boundary_while_rows_stay_hot() {
    let live = Live::with_rows("normal");
    let engine = Arc::clone(live.db.engine());
    let requested = || {
        let before = live.boundary();
        engine.requested_checkpoint_for_test().unwrap();
        live.boundary() > before
    };
    let reader = hold_rows_hot(&live.db);
    exec(&live.db, "INSERT INTO t VALUES (50, 50)");
    let files = live.log_files();
    assert!(!requested());
    assert_eq!(live.log_files(), files, "no catalog copy was written");

    // One taken when the interval was over is cut to
    assert!(!live.cycle());
    let kept = live.log_files();
    assert!(kept.len() > files.len(), "the copies start a file");
    // A checkpoint asked for takes its own in its place
    exec(&live.db, "PRAGMA CHECKPOINT");
    assert!(live.log_files().len() > kept.len());
    exec(&live.db, "UPDATE t SET n = 1 WHERE id = 7");
    exec(&reader, "ROLLBACK");
    assert!(requested());

    // With nothing left hot it takes one and cuts
    exec(&live.db, "INSERT INTO t VALUES (51, 51)");
    assert!(requested());
}

/// A transaction that created a table, still open, leaves no boundary
#[test]
fn a_table_created_in_an_open_transaction_holds_the_boundary() {
    let live = Live::with_rows("normal");
    let creator = live.db.clone();
    exec(&creator, "BEGIN");
    exec(
        &creator,
        "CREATE TABLE c (id INTEGER PRIMARY KEY, n INTEGER)",
    );
    exec(&creator, "INSERT INTO c VALUES (1, 2)");
    assert!(!live.cycle());
    live.copies("open")();
    exec(&creator, "COMMIT");
    assert!(live.cycle());
    live.copies("ended")();
    for image in [live.power("open"), live.killed("open")] {
        assert!(open(&image, "normal")
            .query("SELECT id FROM c", ())
            .is_err());
    }
    for image in [live.power("ended"), live.killed("ended")] {
        let db = open(&image, "normal");
        assert_eq!(pairs(&db, "SELECT id, n FROM c"), [(1, 2)]);
    }
}

#[test]
fn a_cycle_on_an_empty_database_does_not_stop_later_cuts() {
    for sync in MODES {
        let live = Live::new(sync);
        assert!(!live.cycle(), "sync={sync}: there is no log to cut");
        exec(&live.db, "PRAGMA CHECKPOINT");
        exec(
            &live.db,
            "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)",
        );
        for id in 1..=3 {
            exec(&live.db, &format!("INSERT INTO t VALUES ({id}, {id})"));
            assert!(live.cycle(), "sync={sync}, row {id}");
        }
        live.copies("cut")();
        let all: Rows = (1..=3).map(|id| (id, id)).collect();
        assert_a_state(&live, "full", "cut", &[all]);
    }
}

/// A commit older than the cleanup's margin replaces a row, then fails at its
/// second table, and the cleanup forgets it between the cut check's copy of
/// t's version root and its question about the row; its status slot then
/// still says it was rolled back, or a later transaction took the slot over
#[test]
fn a_rollback_forgotten_within_a_cycle_leaves_the_row_it_replaced() {
    for slot_taken in [false, true] {
        forget_a_rollback_within_a_cycle(slot_taken);
    }
}

fn forget_a_rollback_within_a_cycle(slot_taken: bool) {
    const FORGOTTEN_AFTER: i64 = 20_000;
    let live = Live::with_rows("normal");
    exec(
        &live.db,
        "CREATE TABLE u (id INTEGER PRIMARY KEY, k INTEGER UNIQUE)",
    );
    let writer = live.db.clone();
    exec(&writer, "BEGIN");
    exec(&writer, "UPDATE t SET n = 2000 WHERE id = 27");
    exec(&writer, "INSERT INTO u VALUES (1, 5)");
    let registry = live.db.engine().registry();
    let next = registry.begin_transaction().0;
    registry.abort_transaction(next);
    registry.reserve_txn_ids_through(next + FORGOTTEN_AFTER);
    exec(&live.db, "INSERT INTO u VALUES (2, 5)");

    let (reached, arrived) = mpsc::channel();
    let (release, released) = mpsc::channel::<()>();
    let (ended, end) = mpsc::channel();
    let commit = move || {
        // At u its versions of t are published
        fp::after_table_wal_recorded(move || {
            fp::after_table_wal_recorded(move || {
                reached.send(()).unwrap();
                let _ = released.recv();
            });
        });
        ended.send(writer.execute("COMMIT", ()).is_err()).unwrap();
    };
    let forgotten = Arc::new(AtomicBool::new(false));
    let (engine, done) = (Arc::clone(live.db.engine()), Arc::clone(&forgotten));
    fp::after_catalog_copies_written(move || {
        let commit = std::thread::spawn(commit);
        (arrived.recv_timeout(Duration::from_secs(60))).expect("the commit reached u");
        fp::after_cut_root("t", move || {
            release.send(()).unwrap();
            let failed = end.recv_timeout(Duration::from_secs(60)).unwrap();
            assert!(failed, "the key is taken");
            commit.join().unwrap();
            assert!(engine.cleanup_old_transactions(Duration::ZERO) > 0);
            if slot_taken {
                let registry = engine.registry();
                registry.reserve_txn_ids_through(next + 2 * FORGOTTEN_AFTER);
                registry.abort_transaction(registry.begin_transaction().0);
            }
            done.store(true, Ordering::Release);
        });
    });
    assert!(
        !live.cycle(),
        "slot taken: {slot_taken}, the row is only hot"
    );
    assert!(
        forgotten.load(Ordering::Acquire),
        "the cut check read no root of t"
    );
    live.copies("after")();
    assert_a_state(&live, "full", "after", &[first_forty()]);
    assert!(live.cycle(), "the row is sealed next");
}

/// The raw API may create a table under another name than its schema's
#[test]
fn a_hot_row_of_a_table_its_schema_names_otherwise_holds_the_cut() {
    use stoolap::core::{DataType, SchemaBuilder};
    use stoolap::storage::Engine;
    for sync in MODES {
        let live = Live::with_rows(sync);
        let schema = SchemaBuilder::new("x")
            .column("id", DataType::Integer, false, true)
            .column("n", DataType::Integer, true, false)
            .build();
        let mut txn = live.db.engine().begin_transaction().unwrap();
        txn.create_table("y", schema).unwrap();
        txn.commit().unwrap();
        assert!(live.cycle());
        let reader = hold_rows_hot(&live.db);
        exec(&live.db, "INSERT INTO y VALUES (1, 1)");
        assert!(!live.cycle(), "sync={sync}: the row is only hot");
        exec(&reader, "ROLLBACK");
        assert!(live.cycle(), "sync={sync}: the reader ended");
        assert_eq!(rows(&live.db, "y"), Rows::from([(1, 1)]));
    }
}

/// The moments of one seeded run: what each commit made of t
struct Moments {
    states: Mutex<Vec<Rows>>,
    random: Mutex<u64>,
}

impl Moments {
    fn draw(&self, below: u64) -> u64 {
        let mut state = self.random.lock().unwrap();
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state % below
    }

    /// Commits one to four changes of random keys, as one transaction
    fn commit(&self, db: &Database) {
        let mut now = self.states.lock().unwrap().last().unwrap().clone();
        exec(db, "BEGIN");
        for _ in 0..=self.draw(4) {
            let (id, n) = (self.draw(60) as i64 + 1, self.draw(1_000_000) as i64);
            let sql = match (now.contains_key(&id), self.draw(3)) {
                (true, 0) => format!("DELETE FROM t WHERE id = {id}"),
                (true, _) => format!("UPDATE t SET n = {n} WHERE id = {id}"),
                (false, _) => format!("INSERT INTO t VALUES ({id}, {n})"),
            };
            exec(db, &sql);
            match sql.starts_with("DELETE") {
                true => now.remove(&id),
                false => now.insert(id, n),
            };
        }
        exec(db, "COMMIT");
        self.states.lock().unwrap().push(now);
    }
}

#[test]
fn a_seeded_load_survives_a_copy_at_every_step_of_its_cycles() {
    for (sync, seed) in [("normal", 11_u64), ("full", 12), ("none", 13)] {
        let live = Live::with_rows(sync);
        let moments = Arc::new(Moments {
            states: Mutex::new(vec![first_forty()]),
            random: Mutex::new(seed),
        });
        let mut copied: Vec<(String, Arc<AtomicI64>)> = Vec::new();
        for round in 0..12 {
            let mut at = |step: &str, arm: &dyn Fn(Box<dyn FnOnce()>)| {
                let name = format!("{round}-{step}");
                let (db, moments) = (live.db.clone(), Arc::clone(&moments));
                let reached = Arc::new(AtomicI64::new(-1));
                let (take, newest) = (live.copies(&name), Arc::clone(&reached));
                arm(Box::new(move || {
                    for _ in 0..=moments.draw(3) {
                        moments.commit(&db);
                    }
                    take();
                    let count = moments.states.lock().unwrap().len() as i64;
                    newest.store(count - 1, Ordering::SeqCst);
                }));
                copied.push((name, reached));
            };
            at("copies", &|hook| fp::after_catalog_copies_written(hook));
            at("built", &|hook| fp::after_seal_volumes_built(hook));
            at("decided", &|hook| fp::after_checkpoint_cut_taken(hook));
            at("manifests", &|hook| {
                fp::after_checkpoint_manifests_persisted(hook)
            });
            live.cycle();
            at("after", &|hook| hook());
        }
        let states = moments.states.lock().unwrap();
        let reached = (copied.iter()).filter(|(_, at)| at.load(Ordering::SeqCst) >= 0);
        let mut decided = 0;
        for (name, at) in reached {
            decided += usize::from(name.ends_with("decided"));
            let until = at.load(Ordering::SeqCst) as usize;
            assert_a_state(&live, sync, name, &states[..=until]);
        }
        assert!(decided >= 6, "sync={sync}: {decided} of 12 cycles cut");
        // A hook left over holds a handle
        fp::after_catalog_copies_written(|| ());
        fp::after_checkpoint_cut_taken(|| ());
        fp::after_seal_volumes_built(|| ());
    }
}
