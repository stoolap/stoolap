// Copyright 2027 Stoolap Contributors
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

use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::Duration;

use stoolap::storage::mvcc::wal_manager::CheckpointMetadata;
use stoolap::storage::volume::manifest::table_dir_named;
use stoolap::test_failpoints as fp;
use stoolap::Database;

use crate::synced_copy::synced_copy;

fn open(dir: &Path, sync: &str) -> stoolap::Result<Database> {
    Database::open(&format!(
        "file://{}?sync={sync}&sync_interval_ms=3600000&checkpoint_interval=3600",
        dir.display()
    ))
}

fn rows_at(dir: &Path) -> stoolap::Result<Vec<(i64, i64)>> {
    open(dir, "normal")?
        .query("SELECT id, n FROM t ORDER BY id", ())?
        .map(|row| {
            let row = row?;
            Ok((row.get(0)?, row.get(1)?))
        })
        .collect()
}

fn truncate_then_kill(sync: &str) {
    const CHILD_DIR: &str = "STOOLAP_TRUNCATE_DURABILITY_DIR";
    const READY: &str = "TRUNCATE acknowledged; synced copy ready";

    if let Some(dir) = std::env::var_os(CHILD_DIR) {
        let dir = Path::new(&dir);
        let live = dir.join("live");
        let _guard = fp::FailpointGuard::new();
        fp::note_synced_files_under(Some(&live));
        let db = open(&live, sync).unwrap();
        db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)", ())
            .unwrap();
        db.execute("INSERT INTO t VALUES (1, 17), (2, 29)", ())
            .unwrap();
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        let volumes = table_dir_named(&live.join("volumes"), "t").unwrap();
        let volume = std::fs::read_dir(volumes)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .find(|path| path.extension().is_some_and(|ext| ext == "vol"))
            .unwrap();
        assert!(!fp::synced_files().is_empty());
        let (live_for_copy, before_delete) = (live.clone(), dir.join("before-delete"));
        fp::after_volumes_listed_for_delete(move || {
            assert!(volume.is_file());
            synced_copy(&live_for_copy, &before_delete);
        });
        assert_eq!(db.execute("TRUNCATE TABLE t", ()).unwrap(), 2);
        synced_copy(&live, &dir.join("synced"));
        println!("{READY}");
        // The parent holds this pipe open until it kills the child.
        std::io::stdin().read_line(&mut String::new()).unwrap();
        std::process::exit(1);
    }

    let dir = tempfile::tempdir().unwrap();
    let thread = std::thread::current();
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", thread.name().unwrap(), "--nocapture"])
        .env(CHILD_DIR, dir.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let ready = BufReader::new(child.stdout.take().unwrap())
        .lines()
        .any(|line| line.unwrap().contains(READY));
    if ready {
        child.kill().unwrap();
    }
    let status = child.wait().unwrap();
    assert!(
        ready && !status.success(),
        "child did not reach kill: {status}"
    );

    let written = rows_at(&dir.path().join("live"));
    let synced = rows_at(&dir.path().join("synced"));
    assert_eq!(
        rows_at(&dir.path().join("before-delete")).unwrap(),
        [],
        "sync={sync}: the TRUNCATE record must already be synced before volume deletion"
    );
    assert!(
        matches!((&written, &synced), (Ok(a), Ok(b)) if a.is_empty() && b.is_empty()),
        "sync={sync}: killed process kept {written:?}; synced WAL kept {synced:?}"
    );
}

#[test]
fn truncate_survives_process_death_with_sync_none() {
    truncate_then_kill("none");
}

#[test]
fn truncate_survives_process_death_with_sync_normal() {
    truncate_then_kill("normal");
}

#[test]
fn truncate_survives_process_death_with_sync_full() {
    truncate_then_kill("full");
}

fn failed_truncate_during_checkpoint(sync: &str, before_manifests: bool) {
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let live = dir.path().join("live");
    fp::note_synced_files_under(Some(&live));
    let db = open(&live, sync).unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER)", ())
        .unwrap();
    db.execute("CREATE TABLE fence (id INTEGER PRIMARY KEY)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1, 17), (2, 29)", ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let manifest = table_dir_named(&live.join("volumes"), "t")
        .unwrap()
        .join("manifest.bin");
    let boundary = || {
        CheckpointMetadata::read_from_file(&live.join("wal/checkpoint.meta"))
            .unwrap()
            .lsn
    };
    let old_manifest = std::fs::read(&manifest).unwrap();
    let old_boundary = boundary();
    assert!(old_boundary > 0);
    let old_logs: Vec<_> = fp::synced_files()
        .into_keys()
        .filter(|path| path.is_file())
        .collect();
    assert!(!old_logs.is_empty());
    let (at_managers, wait_for_managers) = mpsc::channel();
    let (truncate_finished, wait_for_truncate) = mpsc::channel();
    let writer = db.clone();
    let writer_dir = live.clone();
    let writer = std::thread::spawn(move || {
        wait_for_managers
            .recv_timeout(Duration::from_secs(10))
            .unwrap();
        writer.execute("INSERT INTO t VALUES (3, 41)", ()).unwrap();
        // A sync without sealing keeps row 3 recoverable only through the WAL.
        writer.execute("TRUNCATE TABLE fence", ()).unwrap();
        fp::fail_wal_syncs_under(Some(&writer_dir));
        let result = writer.execute("TRUNCATE TABLE t", ());
        fp::fail_wal_syncs_under(None);
        truncate_finished.send(result).unwrap();
    });
    let fail_truncate = move || {
        at_managers.send(()).unwrap();
        let error = wait_for_truncate
            .recv_timeout(Duration::from_secs(10))
            .unwrap()
            .unwrap_err();
        assert!(error.to_string().contains("failpoint: WAL sync"), "{error}");
    };
    if before_manifests {
        fp::after_checkpoint_managers_taken(fail_truncate);
    } else {
        fp::after_checkpoint_manifests_persisted(fail_truncate);
    }
    let error = db.execute("PRAGMA CHECKPOINT", ()).unwrap_err();
    writer.join().unwrap();
    assert!(error.to_string().contains("WAL is poisoned"), "{error}");

    let synced = dir.path().join("synced");
    synced_copy(&live, &synced);
    let rows = rows_at(&synced).unwrap();
    assert_eq!(rows, [(1, 17), (2, 29), (3, 41)], "sync={sync}");
    if before_manifests {
        assert_eq!(std::fs::read(&manifest).unwrap(), old_manifest);
    }
    assert_eq!(boundary(), old_boundary);
    assert!(old_logs.iter().all(|path| path.is_file()));
}

#[test]
fn checkpoint_preserves_rows_of_failed_truncate_with_sync_none() {
    failed_truncate_during_checkpoint("none", true);
}

#[test]
fn checkpoint_preserves_rows_of_failed_truncate_with_sync_normal() {
    failed_truncate_during_checkpoint("normal", true);
}

#[test]
fn checkpoint_preserves_rows_of_failed_truncate_with_sync_full() {
    failed_truncate_during_checkpoint("full", true);
}

#[test]
fn checkpoint_does_not_publish_cut_after_failed_truncate() {
    failed_truncate_during_checkpoint("full", false);
}
