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

//! A copy of a database whose log holds only what a successful sync covered,
//! as `note_synced_files_under` noted it: what a loss of power may leave of
//! the log. The other files are copied as they stand

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use stoolap::test_failpoints as fp;

/// Copies the database in `from` to `to`, each log file cut to its synced
/// length and one never synced left out
pub fn synced_copy(from: &Path, to: &Path) {
    copy(from, to, &fp::synced_files());
}

fn copy(from: &Path, to: &Path, synced: &BTreeMap<PathBuf, u64>) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let path = entry.unwrap().path();
        let target = to.join(path.file_name().unwrap());
        if path.is_dir() {
            copy(&path, &target, synced);
        } else if path.extension().is_some_and(|kind| kind == "log") {
            let Some(&length) = synced.get(&path) else {
                continue;
            };
            std::fs::copy(&path, &target).unwrap();
            let log = std::fs::OpenOptions::new().write(true).open(&target);
            let log = log.unwrap();
            // A cut after a failed write may have left the file shorter
            if log.metadata().unwrap().len() > length {
                log.set_len(length).unwrap();
            }
        } else if path.file_name().unwrap() != "db.lock" {
            std::fs::copy(&path, &target).unwrap();
        }
    }
}
