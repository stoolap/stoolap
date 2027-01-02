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

//! A manifest reaches disk only after the log is synced through every
//! commit it names, so a loss of power leaves a row's old or new value

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

use stoolap::storage::mvcc::wal_manager::CheckpointMetadata;
use stoolap::storage::volume::manifest::{table_dir_named, TableManifest};
use stoolap::test_failpoints as fp;
use stoolap::Database;

use crate::synced_copy::synced_copy;

const ROWS: i64 = 100;
const MODES: [&str; 3] = ["normal", "full", "none"];

/// No interval sync during a test: what a commit syncs is its mode's alone
fn open(dir: &Path, sync: &str) -> Database {
    let dir = dir.display();
    Database::open(&format!(
        "file://{dir}?sync={sync}&sync_interval_ms=3600000&checkpoint_interval=3600"
    ))
    .unwrap()
}

fn exec(db: &Database, sql: &str) {
    db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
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

/// A database with ids 1 to ROWS in a volume, n as the id, the log cut
/// behind them. Fields drop in order: the close writes into the directory
struct Sealed {
    db: Database,
    dir: tempfile::TempDir,
    _guard: fp::FailpointGuard,
}

impl Sealed {
    fn new(sync: &str) -> Self {
        let guard = fp::FailpointGuard::new();
        let dir = tempfile::tempdir().unwrap();
        let live = dir.path().join("live");
        fp::note_synced_files_under(Some(&live));
        let db = open(&live, sync);
        exec(&db, "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)");
        exec(
            &db,
            &format!("INSERT INTO t SELECT value, value FROM generate_series(1, {ROWS})"),
        );
        exec(&db, "PRAGMA CHECKPOINT");
        Self {
            db,
            dir,
            _guard: guard,
        }
    }

    fn at(&self, name: &str) -> PathBuf {
        self.dir.path().join(name)
    }

    /// Copies the files as a loss of power and as a killed process leave them
    fn copies(&self) -> impl FnOnce() + 'static {
        let (live, power, killed) = (self.at("live"), self.at("power"), self.at("killed"));
        move || {
            synced_copy(&live, &power);
            written_copy(&live, &killed);
        }
    }
}

/// The ids of the tombstones the manifest of `t` in `image` stores
fn tombstones(image: &Path) -> Vec<i64> {
    let dir = table_dir_named(&image.join("volumes"), "t").unwrap();
    let stored = TableManifest::read_from_disk(&dir.join("manifest.bin")).unwrap();
    let mut ids: Vec<i64> = stored.tombstones.iter().map(|(id, _)| *id).collect();
    ids.sort_unstable();
    ids
}

/// The log files of `image` by name, with what they hold
fn log_files(image: &Path) -> BTreeMap<String, Vec<u8>> {
    let files = std::fs::read_dir(image.join("wal")).unwrap();
    let named = files.map(|entry| {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_str().unwrap().to_string();
        (name, std::fs::read(path).unwrap())
    });
    named.filter(|(name, _)| name.ends_with(".log")).collect()
}

/// The LSN `checkpoint.meta` of `image` lets the log be cut behind
fn boundary(image: &Path) -> u64 {
    let meta = image.join("wal/checkpoint.meta");
    CheckpointMetadata::read_from_file(&meta).unwrap().lsn
}

fn rows(db: &Database) -> BTreeMap<i64, Vec<i64>> {
    let mut found: BTreeMap<i64, Vec<i64>> = BTreeMap::new();
    let query = "SELECT id, n FROM t";
    for row in db.query(query, ()).unwrap() {
        let row = row.unwrap();
        let (id, n) = (row.get::<i64>(0).unwrap(), row.get::<i64>(1).unwrap());
        found.entry(id).or_default().push(n);
    }
    found
}

/// Three commits over sealed rows: 7 updated; 9 deleted and 1009 inserted;
/// 11 deleted and inserted again
fn write(db: &Database) {
    exec(db, "UPDATE t SET n = 1007 WHERE id = 7");
    exec(db, "BEGIN");
    exec(db, "DELETE FROM t WHERE id = 9");
    exec(db, "INSERT INTO t VALUES (1009, 1009)");
    exec(db, "COMMIT");
    exec(db, "BEGIN");
    exec(db, "DELETE FROM t WHERE id = 11");
    exec(db, "INSERT INTO t VALUES (11, 1011)");
    exec(db, "COMMIT");
}

/// Each commit of `write` is in `image` whole or not at all, and whole when
/// `acknowledged`; every other row is as it was sealed
fn assert_whole_commits(image: &Path, acknowledged: bool, what: &str) {
    let found = rows(&open(image, "normal"));
    let old_or_new = |id: i64, new: i64| {
        let n = found.get(&id).map(Vec::as_slice);
        let kept = n == Some(&[new][..]) || (!acknowledged && n == Some(&[id][..]));
        assert!(kept, "{what}: row {id} is {n:?}");
    };
    old_or_new(7, 1007);
    old_or_new(11, 1011);
    let moved = (found.get(&9).cloned(), found.get(&1009).cloned());
    let (before, after) = ((Some(vec![9]), None), (None, Some(vec![1009])));
    assert!(
        moved == after || (!acknowledged && moved == before),
        "{what}: rows 9 and 1009 are {moved:?}"
    );
    for id in (1..=ROWS).filter(|id| ![7, 9, 11].contains(id)) {
        assert_eq!(found.get(&id), Some(&vec![id]), "{what}: row {id}");
    }
}

fn assert_both_copies(sealed: &Sealed, sync: &str, what: &str) {
    for image in ["power", "killed"] {
        // Full synced each commit before it returned
        let acknowledged = sync == "full";
        assert_whole_commits(
            &sealed.at(image),
            acknowledged,
            &format!("sync={sync}, {what}, {image}"),
        );
    }
}

#[test]
fn a_row_updated_between_the_log_sync_and_the_manifest_survives() {
    let sealed = Sealed::new("normal");
    let writer = sealed.db.clone();
    fp::after_checkpoint_managers_taken(move || exec(&writer, "UPDATE t SET n = 0 WHERE id = 7"));
    fp::after_checkpoint_manifests_persisted(sealed.copies());
    exec(&sealed.db, "PRAGMA CHECKPOINT");
    assert_eq!(
        tombstones(&sealed.at("power")),
        [7],
        "the manifest names it"
    );
    let found = rows(&open(&sealed.at("power"), "normal"));
    assert_eq!(found.get(&7), Some(&vec![0]));
    assert_eq!(found.len() as i64, ROWS);
}

#[test]
fn a_commit_a_checkpoint_manifest_names_is_whole() {
    for sync in MODES {
        for cut in [false, true] {
            let sealed = Sealed::new(sync);
            let reader = sealed.db.clone();
            if !cut {
                // A row a snapshot cannot see stays hot, as a busy writer's do
                exec(&reader, "BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT");
                let _: i64 = reader.query_one("SELECT COUNT(*) FROM t", ()).unwrap();
                exec(&sealed.db, "INSERT INTO t VALUES (2000, 2000)");
            }
            let writer = sealed.db.clone();
            if cut {
                fp::after_checkpoint_cut_taken(move || write(&writer));
            } else {
                fp::after_checkpoint_managers_taken(move || write(&writer));
            }
            fp::after_checkpoint_manifests_persisted(sealed.copies());
            exec(&sealed.db, "PRAGMA CHECKPOINT");
            assert_eq!(tombstones(&sealed.at("power")), [7, 9, 11]);
            assert_both_copies(&sealed, sync, &format!("cut: {cut}"));
        }
    }
}

#[test]
fn a_commit_a_compaction_applied_is_whole() {
    for sync in MODES {
        let sealed = Sealed::new(sync);
        // A second volume: a table of one waits for more to merge
        exec(
            &sealed.db,
            "INSERT INTO t SELECT value, value FROM generate_series(3001, 3100)",
        );
        let writer = sealed.db.clone();
        fp::after_checkpoint_manifests_persisted(move || write(&writer));
        let applied = Arc::new(AtomicUsize::new(0));
        let note = Arc::clone(&applied);
        fp::after_compaction_dedup(move |pairs| note.store(pairs, Ordering::SeqCst));
        exec(&sealed.db, "PRAGMA CHECKPOINT");
        assert_eq!(applied.load(Ordering::SeqCst), 3);
        sealed.copies()();
        assert_both_copies(&sealed, sync, "compaction");
    }
}

#[test]
fn a_commit_that_empties_every_merged_volume_is_whole() {
    for sync in MODES {
        let sealed = Sealed::new(sync);
        exec(
            &sealed.db,
            "INSERT INTO t SELECT value, value FROM generate_series(3001, 3100)",
        );
        let writer = sealed.db.clone();
        fp::after_checkpoint_manifests_persisted(move || {
            exec(&writer, "BEGIN");
            exec(&writer, "DELETE FROM t WHERE id > 0");
            exec(&writer, "INSERT INTO t VALUES (9000, 9000)");
            exec(&writer, "COMMIT");
        });
        exec(&sealed.db, "PRAGMA CHECKPOINT");
        sealed.copies()();
        for image in ["power", "killed"] {
            let image = sealed.at(image);
            let dir = table_dir_named(&image.join("volumes"), "t").unwrap();
            let stored = TableManifest::read_from_disk(&dir.join("manifest.bin")).unwrap();
            assert!(stored.manifest.segments.is_empty(), "no volume is left");
            let found = rows(&open(&image, "normal"));
            assert_eq!(found, BTreeMap::from([(9000, vec![9000])]), "sync={sync}");
        }
    }
}

#[test]
fn a_dropped_table_is_gone_once_its_files_are() {
    for sync in MODES {
        let sealed = Sealed::new(sync);
        exec(&sealed.db, "DROP TABLE t");
        sealed.copies()();
        for image in ["power", "killed"] {
            let db = open(&sealed.at(image), "normal");
            assert!(
                db.query("SELECT id FROM t", ()).is_err(),
                "sync={sync}, {image}: the table is back without its rows"
            );
        }
    }
}

#[test]
fn a_failed_log_sync_writes_no_manifest_and_cuts_nothing() {
    for sync in ["normal", "none"] {
        let sealed = Sealed::new(sync);
        let live = sealed.at("live");
        let (logs, cut_at) = (log_files(&live), boundary(&live));
        let (writer, under) = (sealed.db.clone(), live.clone());
        fp::after_checkpoint_cut_taken(move || {
            write(&writer);
            fp::fail_wal_syncs_under(Some(&under));
        });
        let failed = sealed.db.execute("PRAGMA CHECKPOINT", ());
        assert!(failed.is_err(), "the caller learns of it");
        assert!(tombstones(&live).is_empty(), "the manifest is the old one");
        assert_eq!(boundary(&live), cut_at, "sync={sync}: the boundary moved");
        // The catalog copies began a new file: a cut removes the ones before it
        let left = log_files(&live);
        for (name, bytes) in &logs {
            let kept = left.get(name).is_some_and(|now| now.starts_with(bytes));
            assert!(kept, "sync={sync}: {name} was cut");
        }
        assert!(left.len() > logs.len(), "sync={sync}: no new file");
        sealed.copies()();
        fp::fail_wal_syncs_under(None);
        assert_both_copies(&sealed, sync, "failed sync");
    }
}

#[test]
fn a_drop_whose_log_sync_failed_is_not_replayed() {
    for sync in MODES {
        for in_transaction in [false, true] {
            let what = format!("sync={sync}, in a transaction: {in_transaction}");
            let sealed = Sealed::new(sync);
            if in_transaction {
                exec(&sealed.db, "BEGIN");
            }
            fp::fail_wal_syncs_under(Some(&sealed.at("live")));
            let dropped = sealed.db.execute("DROP TABLE t", ());
            assert!(dropped.is_err(), "{what}: the caller learns of it");
            sealed.copies()();
            fp::fail_wal_syncs_under(None);
            for image in ["power", "killed"] {
                let found = rows(&open(&sealed.at(image), "normal"));
                let kept: BTreeMap<_, _> = (1..=ROWS).map(|id| (id, vec![id])).collect();
                assert_eq!(found, kept, "{what}, {image}");
            }
        }
    }
}

/// The volume files of `t` in `image`
fn volume_files(image: &Path) -> BTreeSet<String> {
    let dir = table_dir_named(&image.join("volumes"), "t").unwrap();
    let files = std::fs::read_dir(dir).unwrap();
    let names = files.map(|entry| entry.unwrap().file_name().into_string().unwrap());
    names.filter(|name| name.ends_with(".vol")).collect()
}

#[test]
fn a_checkpoint_tells_of_a_log_sync_its_compaction_failed() {
    for sync in ["normal", "none"] {
        for emptied in [false, true] {
            let what = format!("sync={sync}, every volume emptied: {emptied}");
            let sealed = Sealed::new(sync);
            exec(
                &sealed.db,
                "INSERT INTO t SELECT value, value FROM generate_series(3001, 3100)",
            );
            let writer = sealed.db.clone();
            fp::after_checkpoint_manifests_persisted(move || {
                if emptied {
                    exec(&writer, "DELETE FROM t WHERE id > 0");
                } else {
                    write(&writer);
                }
            });
            let (live, under) = (sealed.at("live"), sealed.at("live"));
            let before = Arc::new(Mutex::new(BTreeSet::new()));
            let inputs = Arc::clone(&before);
            fp::after_compaction_dedup(move |_| {
                *inputs.lock().unwrap() = volume_files(&under);
                fp::fail_wal_syncs_under(Some(&under));
            });
            let failed = sealed.db.execute("PRAGMA CHECKPOINT", ());
            assert!(failed.is_err(), "{what}: the caller learns of it");
            let inputs = before.lock().unwrap();
            assert_eq!(inputs.len(), 2, "{what}: two volumes were merged");
            assert!(inputs.is_subset(&volume_files(&live)), "{what}: one went");
            sealed.copies()();
            fp::fail_wal_syncs_under(None);
            if !emptied {
                assert_both_copies(&sealed, sync, &what);
                continue;
            }
            // The DELETE reached the file, not the disk
            let found = rows(&open(&sealed.at("killed"), "normal"));
            assert!(found.is_empty(), "{what}: {found:?}");
            let found = rows(&open(&sealed.at("power"), "normal"));
            let sealed_rows = (1..=ROWS).chain(3001..=3100);
            let kept: BTreeMap<_, _> = sealed_rows.map(|id| (id, vec![id])).collect();
            assert_eq!(found, kept, "{what}");
        }
    }
}

#[test]
fn a_compaction_with_nothing_to_merge_tells_of_a_failed_log_sync() {
    let sealed = Sealed::new("full");
    let engine = sealed.db.engine();
    engine.compact_for_test().unwrap();
    let before = volume_files(&sealed.at("live"));
    fp::fail_wal_syncs_under(Some(&sealed.at("live")));
    let refused = sealed.db.execute("UPDATE t SET n = 0 WHERE id = 7", ());
    assert!(refused.is_err(), "the log takes no more writes");
    fp::fail_wal_syncs_under(None);
    assert!(engine.compact_for_test().is_err());
    let after = volume_files(&sealed.at("live"));
    assert_eq!(after, before, "there was nothing to merge");
}

#[test]
fn a_commit_goes_on_while_a_manifest_waits_for_the_log() {
    let sealed = Sealed::new("normal");
    let (first, second) = (sealed.db.clone(), sealed.db.clone());
    let (done, finished) = mpsc::channel();
    fp::after_manifest_captured(move || {
        exec(&first, "UPDATE t SET n = 0 WHERE id = 7");
        fp::before_wal_sync(move || {
            let (sent, committed) = mpsc::channel();
            std::thread::spawn(move || {
                exec(&second, "UPDATE t SET n = 0 WHERE id = 8");
                drop(second);
                let _ = sent.send(());
            });
            let free = committed.recv_timeout(Duration::from_secs(20)).is_ok();
            let _ = done.send(free);
        });
    });
    exec(&sealed.db, "PRAGMA CHECKPOINT");
    // A hook that did not run holds a handle: gone before the database closes
    fp::before_wal_sync(|| ());
    assert_eq!(
        finished.try_recv(),
        Ok(true),
        "the capture's locks are free"
    );
}

#[test]
fn a_manifest_syncs_the_log_only_past_what_is_synced() {
    for (sync, commits, syncs) in [
        ("normal", true, true),
        ("none", true, true),
        ("normal", false, false),
        ("none", false, false),
        ("full", true, false),
    ] {
        let sealed = Sealed::new(sync);
        let writer = sealed.db.clone();
        let synced = Arc::new(AtomicBool::new(false));
        let note = Arc::clone(&synced);
        fp::after_manifest_captured(move || {
            if commits {
                write(&writer);
            }
            fp::before_wal_sync(move || note.store(true, Ordering::SeqCst));
        });
        let seen = Arc::new(AtomicBool::new(false));
        let (read, kept) = (Arc::clone(&synced), Arc::clone(&seen));
        fp::after_checkpoint_manifests_persisted(move || {
            kept.store(read.load(Ordering::SeqCst), Ordering::SeqCst);
        });
        exec(&sealed.db, "PRAGMA CHECKPOINT");
        assert_eq!(
            seen.load(Ordering::SeqCst),
            syncs,
            "sync={sync}, commits since the sync: {commits}"
        );
    }
}

/// A killed process left its log written, not synced; the open after it
/// syncs what it replays before it writes any manifest
#[test]
fn an_open_syncs_the_log_it_replays() {
    let sealed = Sealed::new("normal");
    write(&sealed.db);
    sealed.copies()();
    let (killed, after) = (sealed.at("killed"), sealed.at("after"));
    fp::note_synced_files_under(Some(&killed));
    let (from, to) = (killed.clone(), after.clone());
    fp::before_column_pins(move || synced_copy(&from, &to));
    drop(open(&killed, "normal"));
    assert_whole_commits(&after, true, "the log the open replayed");
}
