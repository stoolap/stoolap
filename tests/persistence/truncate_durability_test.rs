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
        assert!(std::fs::read_dir(&volumes).unwrap().any(|entry| entry
            .unwrap()
            .path()
            .extension()
            .is_some_and(|ext| ext == "vol")));
        assert!(!fp::synced_files().is_empty());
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
