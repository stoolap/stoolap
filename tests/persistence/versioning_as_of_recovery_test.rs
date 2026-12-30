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

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use stoolap::storage::mvcc::wal_manager::{CheckpointMetadata, WalFlags};
use stoolap::storage::volume::manifest::{table_dir_named, TableManifest};
use stoolap::test_failpoints::{self as fp, FailpointGuard};
use stoolap::{Database, Params, Value};

use crate::synced_copy::synced_copy;
use crate::wal_torn_tail_test::{records, wal_file, whole_records};

const CURRENT: &str = "SELECT id, n FROM t ORDER BY id";
const AS_OF: &str = "SELECT id, n FROM t AS OF TIMESTAMP $1 ORDER BY id";

fn open(dir: &Path, mode: &str) -> Database {
    Database::open(&format!(
        "file://{}?sync_mode={mode}&sync_interval_ms=3600000&checkpoint_interval=0\
         &checkpoint_on_close=off&compact_threshold=100",
        dir.display()
    ))
    .unwrap()
}

fn run(db: &Database, sql: &str) {
    db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
}

fn nanos(value: Value) -> i64 {
    let Value::Timestamp(at) = value else {
        panic!("expected a timestamp, got {value:?}");
    };
    at.timestamp_nanos_opt().unwrap()
}

fn stamp(db: &Database) -> i64 {
    nanos(
        db.query_one("SELECT valid_from FROM t WHERE id = 1", ())
            .unwrap(),
    )
}

fn seed(db: &Database) -> [i64; 2] {
    run(
        db,
        "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER) WITH SYSTEM VERSIONING",
    );
    run(db, "INSERT INTO t VALUES (1, 10), (2, 99)");
    let first = stamp(db);
    update(db);
    [first, stamp(db)]
}

fn update(db: &Database) {
    run(db, "BEGIN");
    run(db, "UPDATE t SET n = n + 1 WHERE id = 1");
    run(db, "COMMIT");
}

fn pairs(db: &Database, sql: &str, params: impl Params) -> Vec<(i64, i64)> {
    db.query(sql, params)
        .unwrap()
        .map(|row| {
            let row = row.unwrap();
            (row.get(0).unwrap(), row.get(1).unwrap())
        })
        .collect()
}

fn check(db: &Database, times: &[i64], kept: usize) {
    assert!(times.is_sorted_by(|a, b| a < b), "{times:?}");
    let last = 10 + kept as i64 - 1;
    assert_eq!(pairs(db, CURRENT, ()), [(1, last), (2, 99)]);
    assert_eq!(stamp(db), times[kept - 1]);
    let history: Vec<_> = db
        .query(
            "SELECT id, n, valid_from, valid_to FROM t_history ORDER BY valid_from",
            (),
        )
        .unwrap()
        .map(|row| {
            let row = row.unwrap();
            (
                row.get::<i64>(0).unwrap(),
                row.get::<i64>(1).unwrap(),
                nanos(row.get(2).unwrap()),
                nanos(row.get(3).unwrap()),
            )
        })
        .collect();
    let expected: Vec<_> = times[..kept]
        .windows(2)
        .enumerate()
        .map(|(i, span)| (1, 10 + i as i64, span[0], span[1]))
        .collect();
    assert_eq!(history, expected);
    for (i, &time) in times.iter().enumerate() {
        let after = (10 + i as i64).min(last);
        assert_eq!(
            pairs(db, AS_OF, (time,)),
            [(1, after), (2, 99)],
            "at {time}"
        );
        if i > 0 {
            let before = (9 + i as i64).min(last);
            assert_eq!(
                pairs(db, AS_OF, (time - 1,)),
                [(1, before), (2, 99)],
                "before {time}"
            );
        }
    }
}

fn manifest(dir: &Path, table: &str) -> (PathBuf, TableManifest) {
    let dir = table_dir_named(&dir.join("volumes"), table).unwrap();
    let stored = TableManifest::read_from_disk(&dir.join("manifest.bin")).unwrap();
    (dir, stored.manifest)
}

fn last_marker(log: &Path) -> (u64, u64) {
    let bytes = fs::read(log).unwrap();
    assert!(whole_records(&bytes));
    let &(start, len, flags) = records(&bytes).last().unwrap();
    assert!(WalFlags::from_byte(flags).contains(WalFlags::COMMIT_MARKER));
    let lsn = u64::from_le_bytes(bytes[start + 8..start + 16].try_into().unwrap());
    (lsn, (start + len) as u64)
}

fn full_boundary(sealed: bool) {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let (live, whole, short) = (
        dir.path().join("live"),
        dir.path().join("whole"),
        dir.path().join("short"),
    );
    fp::note_synced_files_under(Some(&live));
    let db = open(&live, "full");
    let [first, second] = seed(&db);
    if sealed {
        run(&db, "PRAGMA CHECKPOINT");
    }
    assert_eq!(manifest(&live, "t").1.segments.len(), usize::from(sealed));
    update(&db);
    let synced = fp::synced_files();
    let times = [first, second, stamp(&db)];
    let log = wal_file(&live);
    let (_, end) = last_marker(&log);
    assert_eq!(
        synced.get(&log),
        Some(&end),
        "COMMIT returns at its marker's sync boundary"
    );
    synced_copy(&live, &whole);
    synced_copy(&live, &short);
    fs::OpenOptions::new()
        .write(true)
        .open(wal_file(&short))
        .unwrap()
        .set_len(end - 1)
        .unwrap();

    check(&open(&whole, "full"), &times, 3);
    fp::COMMIT_CLOCK_SHIFT.store(-3_600_000_000_000, Ordering::Release);
    let cut = open(&short, "full");
    check(&cut, &times, 2);
    update(&cut);
    let next = stamp(&cut);
    assert!(
        next > second,
        "the new stamp exceeds every surviving endpoint"
    );
    check(&cut, &[first, second, next], 3);
}

#[test]
fn full_commit_of_a_hot_row_recovers_at_its_synced_marker() {
    full_boundary(false);
}

#[test]
fn full_commit_of_a_sealed_row_recovers_at_its_synced_marker() {
    full_boundary(true);
}

#[test]
fn normal_wal_prefix_keeps_the_current_change_and_history_together_or_neither() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    for sealed in [false, true] {
        let live = dir.path().join(format!("live-{sealed}"));
        let copy = dir.path().join(format!("copy-{sealed}"));
        fp::note_synced_files_under(Some(&live));
        let db = open(&live, "normal");
        let [first, second] = seed(&db);
        if sealed {
            run(&db, "PRAGMA CHECKPOINT");
        } else {
            run(&db, "CREATE INDEX before_normal_update ON t (n)");
        }
        assert_eq!(manifest(&live, "t").1.segments.len(), usize::from(sealed));
        update(&db);
        let times = [first, second, stamp(&db)];
        synced_copy(&live, &copy);
        let recovered = open(&copy, "normal");
        let kept = match stamp(&recovered) {
            t if t == second => 2,
            t if t == times[2] => 3,
            other => panic!("unexpected current stamp {other}"),
        };
        check(&recovered, &times, kept);
    }
}

#[test]
fn as_of_reopens_from_sealed_and_compacted_history_with_wal_cut_to_sync() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let live = dir.path().join("live");
    fp::note_synced_files_under(Some(&live));
    let db = open(&live, "full");
    let mut times = Vec::from(seed(&db));
    run(&db, "PRAGMA CHECKPOINT");
    update(&db);
    times.push(stamp(&db));
    run(&db, "PRAGMA CHECKPOINT");
    update(&db);
    times.push(stamp(&db));
    let (marker_lsn, _) = last_marker(&wal_file(&live));
    run(&db, "PRAGMA CHECKPOINT");

    let (_, history) = manifest(&live, "t_history");
    assert_eq!(history.segments.len(), 3);
    for stage in ["sealed", "compacted"] {
        if stage == "compacted" {
            run(&db, "PRAGMA COMPACT_THRESHOLD = 2");
            run(&db, "PRAGMA CHECKPOINT");
        }
        let copy = dir.path().join(stage);
        // Only the WAL is bounded by measured syncs, not the copied checkpoint files.
        synced_copy(&live, &copy);
        let checkpoint =
            CheckpointMetadata::read_from_file(&copy.join("wal/checkpoint.meta")).unwrap();
        assert!(checkpoint.lsn >= marker_lsn);
        let (_, base) = manifest(&copy, "t");
        let (history_dir, stored) = manifest(&copy, "t_history");
        assert_eq!(base.checkpoint_lsn, checkpoint.lsn);
        assert_eq!(stored.checkpoint_lsn, checkpoint.lsn);
        if stage == "compacted" {
            assert_eq!(stored.segments.len(), 1);
            for old in &history.segments {
                assert_ne!(stored.segments[0].segment_id, old.segment_id);
                assert!(!history_dir
                    .join(format!("vol_{:016x}.vol", old.segment_id))
                    .exists());
            }
        }
        check(&open(&copy, "full"), &times, 4);
    }
}

#[test]
fn as_of_recovers_after_the_writer_exits_without_closing() {
    const CHILD_DIR: &str = "STOOLAP_AS_OF_RECOVERY_CHILD";
    const RETURNED: i32 = 42;
    if let Some(path) = std::env::var_os(CHILD_DIR) {
        let db = open(Path::new(&path), "full");
        let [first, second] = seed(&db);
        run(&db, "PRAGMA CHECKPOINT");
        update(&db);
        let third = stamp(&db);
        fs::write(
            Path::new(&path).with_extension("returned"),
            format!("{first} {second} {third}"),
        )
        .unwrap();
        std::process::exit(RETURNED);
    }

    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let live = dir.path().join("live");
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "versioning_as_of_recovery_test::as_of_recovers_after_the_writer_exits_without_closing",
        ])
        .env(CHILD_DIR, &live)
        .status()
        .unwrap();
    assert_eq!(status.code(), Some(RETURNED));
    let returned = fs::read_to_string(live.with_extension("returned")).unwrap();
    let times: Vec<i64> = returned
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    assert_eq!(times.len(), 3);
    check(&open(&live, "full"), &times, 3);
}
