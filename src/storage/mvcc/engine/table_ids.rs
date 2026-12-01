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

//! The move of the tables from before ids into directories named by ids:
//! the journal of the ids an open gave them, which the open after it
//! applies before it reads a directory

use std::path::{Path, PathBuf};

use crate::common::KeyMap;
use crate::core::{Error, Result};
use crate::storage::volume::manifest::{TableId, TableManifest};
use crate::storage::volume::writer::VolumeFile;

use super::TABLE_IDS_FILE;

const MAGIC: &[u8; 8] = b"STLTIDS1";

/// The id given to each table from before ids, by the table's name and the
/// name its directory had, and the log's last LSN when they were given:
/// the log from the boundary to it holds catalog copies alone
pub(super) struct Journal {
    last_lsn: u64,
    tables: Vec<(String, String, TableId)>,
}

fn io_error(what: &str, path: &Path, e: std::io::Error) -> Error {
    Error::internal(format!("failed to {} {}: {}", what, path.display(), e))
}

/// Makes the entries of directory `path` durable; Windows flushes them
/// with the files and opens no directory for a sync
fn sync_dir(path: &Path) -> Result<()> {
    #[cfg(not(windows))]
    (std::fs::File::open(path).and_then(|dir| dir.sync_all()))
        .map_err(|e| io_error("sync", path, e))?;
    #[cfg(windows)]
    let _ = path;
    Ok(())
}

impl Journal {
    /// A new id for each table in `tables`, given as its name and the name
    /// of its directory
    pub(super) fn new(last_lsn: u64, tables: Vec<(String, String)>) -> Self {
        let tables = (tables.into_iter())
            .map(|(name, dir)| (name, dir, TableId::generate()))
            .collect();
        Self { last_lsn, tables }
    }

    fn path(db_dir: &Path) -> PathBuf {
        db_dir.join(TABLE_IDS_FILE)
    }

    pub(super) fn last_lsn(&self) -> u64 {
        self.last_lsn
    }

    /// The id given to table `name`
    pub(super) fn id_of(&self, name: &str) -> Option<TableId> {
        let found = self.tables.iter().find(|(table, ..)| table == name);
        found.map(|(.., id)| *id)
    }

    /// The journal in `db_dir`, None when it has none
    pub(super) fn read(db_dir: &Path) -> Result<Option<Self>> {
        let path = Self::path(db_dir);
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(io_error("read", &path, e)),
        };
        let damaged = || {
            Error::internal(format!(
                "{} is damaged: the ids given to the tables created before table ids are \
                 not known (refusing to open)",
                path.display()
            ))
        };
        let (body, crc) =
            (bytes.split_at_checked(bytes.len().wrapping_sub(4))).ok_or_else(damaged)?;
        let crc = u32::from_le_bytes(crc.try_into().map_err(|_| damaged())?);
        if crc32fast::hash(body) != crc || !body.starts_with(MAGIC) {
            return Err(damaged());
        }
        let mut at = MAGIC.len();
        let mut take = |n: usize| -> Result<&[u8]> {
            let field = body.get(at..at + n).ok_or_else(damaged)?;
            at += n;
            Ok(field)
        };
        let last_lsn = u64::from_le_bytes(take(8)?.try_into().map_err(|_| damaged())?);
        let count = u32::from_le_bytes(take(4)?.try_into().map_err(|_| damaged())?);
        let mut tables = Vec::new();
        for _ in 0..count {
            let mut text = || -> Result<String> {
                let len = u16::from_le_bytes(take(2)?.try_into().map_err(|_| damaged())?);
                String::from_utf8(take(len as usize)?.to_vec()).map_err(|_| damaged())
            };
            let (name, dir) = (text()?, text()?);
            let bits = u128::from_le_bytes(take(16)?.try_into().map_err(|_| damaged())?);
            tables.push((name, dir, TableId::from_bits(bits).ok_or_else(damaged)?));
        }
        Ok(Some(Self { last_lsn, tables }))
    }

    /// Writes the journal into `db_dir`, whole and durable or not at all
    pub(super) fn write(&self, db_dir: &Path) -> Result<()> {
        let mut bytes = MAGIC.to_vec();
        bytes.extend_from_slice(&self.last_lsn.to_le_bytes());
        bytes.extend_from_slice(&(self.tables.len() as u32).to_le_bytes());
        for (name, dir, id) in &self.tables {
            for text in [name, dir] {
                let len = u16::try_from(text.len())
                    .map_err(|_| Error::internal(format!("table name '{}' is too long", text)))?;
                bytes.extend_from_slice(&len.to_le_bytes());
                bytes.extend_from_slice(text.as_bytes());
            }
            bytes.extend_from_slice(&id.to_bits().to_le_bytes());
        }
        bytes.extend_from_slice(&crc32fast::hash(&bytes).to_le_bytes());

        let path = Self::path(db_dir);
        let tmp = path.with_extension("bin.tmp");
        {
            use std::io::Write;
            let mut file = std::fs::File::create(&tmp).map_err(|e| io_error("create", &tmp, e))?;
            file.write_all(&bytes)
                .map_err(|e| io_error("write", &tmp, e))?;
            file.sync_all().map_err(|e| io_error("sync", &tmp, e))?;
        }
        std::fs::rename(&tmp, &path).map_err(|e| io_error("rename", &tmp, e))?;
        sync_dir(db_dir)
    }

    /// Each table with the name its directory had and the id given to it
    pub(super) fn tables(&self) -> impl Iterator<Item = (&str, &str, TableId)> {
        (self.tables.iter()).map(|(name, dir, id)| (name.as_str(), dir.as_str(), *id))
    }

    pub(super) fn remove(db_dir: &Path) -> Result<()> {
        let path = Self::path(db_dir);
        match std::fs::remove_file(&path) {
            Ok(()) => sync_dir(db_dir),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(io_error("remove", &path, e)),
        }
    }

    /// Moves each table's directory under `vol_dir` to its id and writes
    /// the id into its manifest; a step found done is passed by
    pub(super) fn apply(&self, vol_dir: &Path) -> Result<()> {
        for (name, dir, id) in &self.tables {
            let (named, by_id) = (vol_dir.join(dir), vol_dir.join(id.to_string()));
            if !named.is_dir() {
                continue;
            }
            if by_id.exists() {
                return Err(Error::internal(format!(
                    "table '{}' has files in {} and in {} (refusing to open)",
                    name,
                    named.display(),
                    by_id.display()
                )));
            }
            // A volume file the engine holds follows its directory
            VolumeFile::relocate(&named, &by_id, || std::fs::rename(&named, &by_id))
                .map_err(|e| io_error("move", &named, e))?;
            #[cfg(feature = "test-failpoints")]
            crate::test_failpoints::table_dir_moved();
        }
        // A move an open before this one made may not be durable yet
        if vol_dir.is_dir() {
            sync_dir(vol_dir)?;
        }
        for (name, _, id) in &self.tables {
            let path = vol_dir.join(id.to_string()).join("manifest.bin");
            if !path.exists() {
                continue;
            }
            let stored = TableManifest::read_from_disk(&path)?;
            let mut manifest = stored.manifest;
            match manifest.table_id {
                Some(held) if held == *id => continue,
                Some(held) => {
                    return Err(Error::internal(format!(
                        "the manifest {} is of table id {}, table '{}' was given id {} \
                         (refusing to open)",
                        path.display(),
                        held,
                        name,
                        id
                    )));
                }
                None => manifest.table_id = Some(*id),
            }
            let tombstones: KeyMap<i64, u64> = stored.tombstones.into_iter().collect();
            manifest.write_to_disk(&path, &tombstones)?;
        }
        Ok(())
    }
}
