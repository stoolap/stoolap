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

//! The directories of tables created before ids move to directories named
//! by new ids at an open: which table each belongs to is read from the log
//! first, and written down before the first move

use super::{renamed_to, MVCCEngine, PersistenceManager, ALTER_RENAME_TABLE};
use crate::common::{KeyMap, KeySet};
use crate::core::{Error, Result};
use crate::storage::mvcc::wal_manager::WALOperationType;
use crate::storage::volume::manifest::{sync_dir, TableId, TableManifest};
use std::io::Write;
use std::path::{Path, PathBuf};

/// The file under `volumes/` that holds the binding until the log is cut
const BINDING_FILE: &str = "table_ids.bin";
const BINDING_MAGIC: &[u8; 8] = b"STLTIDS1";

/// A table directory named after its table, as the open found it
pub(super) struct NamedDir {
    /// The directory's name
    pub(super) dir: String,
    /// The table name its manifest was last written with
    pub(super) written: String,
    /// The boundary of the last checkpoint that wrote its manifest, 0 for none
    pub(super) checkpoint_lsn: u64,
}

impl NamedDir {
    /// Whether the directory may hold rows the log does not: only a cut
    /// writes a boundary, and every row after the last one is in the log
    fn holds_cut_rows(&self) -> bool {
        self.checkpoint_lsn > 0
    }
}

/// Whether the open must read the log for the owners of `named`: a
/// directory a checkpoint wrote at or after the published boundary
pub(super) fn needs_owners(named: &[NamedDir], published: Option<u64>) -> bool {
    named
        .iter()
        .any(|dir| dir.holds_cut_rows() && published.is_none_or(|lsn| dir.checkpoint_lsn >= lsn))
}

/// A directory of a table from before ids and the id it moves to
pub(super) struct BoundDir {
    pub(super) dir: String,
    /// The LSN of the record the replay creates the table at
    pub(super) created_at: u64,
    pub(super) id: TableId,
}

/// Each directory a table from before ids moves out of, kept in
/// `volumes/` from before the first move until a checkpoint carrying the
/// ids has cut the log, so an open after a crash moves the rest the same way
#[derive(Default)]
pub(super) struct Binding {
    pub(super) dirs: Vec<BoundDir>,
}

/// A table the log names, from the record that creates it in the log read
struct LoggedTable {
    created_at: u64,
    /// The boundary whose catalog copies created it, which it lived at
    copied_at: Option<u64>,
    dropped_at: Option<u64>,
    /// Created by a record without an id
    named: bool,
    /// Each name it took, from the LSN it took it at
    names: Vec<(u64, String)>,
}

impl LoggedTable {
    fn alive_at(&self, lsn: u64) -> bool {
        (self.created_at <= lsn || self.copied_at == Some(lsn))
            && self.dropped_at.is_none_or(|dropped| dropped > lsn)
    }

    /// Whether it was called `name` at `lsn` or later
    fn called_since(&self, lsn: u64, name: &str) -> bool {
        let from = (self.names.iter())
            .rposition(|(at, _)| *at <= lsn)
            .unwrap_or(0);
        self.names[from..].iter().any(|(_, n)| n == name)
    }
}

fn io_error(what: &str, path: &Path, e: std::io::Error) -> Error {
    Error::internal(format!("failed to {what} {}: {e}", path.display()))
}

impl Binding {
    fn path(vol_dir: &Path) -> PathBuf {
        vol_dir.join(BINDING_FILE)
    }

    /// The id the table a record at `lsn` creates takes
    pub(super) fn id_created_at(&self, lsn: u64) -> Option<TableId> {
        (self.dirs.iter())
            .find(|bound| bound.created_at == lsn)
            .map(|bound| bound.id)
    }

    pub(super) fn read(vol_dir: &Path) -> Result<Option<Self>> {
        let path = Self::path(vol_dir);
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(io_error("read", &path, e)),
        };
        let corrupt = || {
            Error::internal(format!(
                "{} is damaged: the tables it moves to id directories are not known \
                 (refusing to open)",
                path.display()
            ))
        };
        let (body, crc) = bytes
            .split_at_checked(bytes.len().wrapping_sub(4))
            .ok_or_else(corrupt)?;
        let crc = u32::from_le_bytes(crc.try_into().map_err(|_| corrupt())?);
        if crc32fast::hash(body) != crc || !body.starts_with(BINDING_MAGIC) {
            return Err(corrupt());
        }
        let mut at = BINDING_MAGIC.len();
        let mut take = |n: usize| -> Result<&[u8]> {
            let field = body.get(at..at + n).ok_or_else(corrupt)?;
            at += n;
            Ok(field)
        };
        let count = u32::from_le_bytes(take(4)?.try_into().map_err(|_| corrupt())?);
        let mut dirs = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let created_at = u64::from_le_bytes(take(8)?.try_into().map_err(|_| corrupt())?);
            let bits = u128::from_le_bytes(take(16)?.try_into().map_err(|_| corrupt())?);
            let id = TableId::from_bits(bits).ok_or_else(corrupt)?;
            let len = u16::from_le_bytes(take(2)?.try_into().map_err(|_| corrupt())?);
            let dir = String::from_utf8(take(len as usize)?.to_vec()).map_err(|_| corrupt())?;
            dirs.push(BoundDir {
                dir,
                created_at,
                id,
            });
        }
        if at != body.len() {
            return Err(corrupt());
        }
        Ok(Some(Self { dirs }))
    }

    /// Writes the binding durably, its entry in `volumes/` included
    pub(super) fn write(&self, vol_dir: &Path) -> Result<()> {
        let mut bytes = BINDING_MAGIC.to_vec();
        bytes.extend_from_slice(&(self.dirs.len() as u32).to_le_bytes());
        for bound in &self.dirs {
            bytes.extend_from_slice(&bound.created_at.to_le_bytes());
            bytes.extend_from_slice(&bound.id.to_bits().to_le_bytes());
            bytes.extend_from_slice(&(bound.dir.len() as u16).to_le_bytes());
            bytes.extend_from_slice(bound.dir.as_bytes());
        }
        bytes.extend_from_slice(&crc32fast::hash(&bytes).to_le_bytes());
        let path = Self::path(vol_dir);
        let tmp = path.with_extension("tmp");
        let mut file = std::fs::File::create(&tmp).map_err(|e| io_error("create", &tmp, e))?;
        file.write_all(&bytes)
            .and_then(|()| file.sync_all())
            .map_err(|e| io_error("write", &tmp, e))?;
        std::fs::rename(&tmp, &path).map_err(|e| io_error("rename", &tmp, e))?;
        sync_dir(vol_dir).map_err(|e| io_error("sync", vol_dir, e))
    }

    /// Removes the binding once the log holds no record without an id
    pub(super) fn remove(vol_dir: &Path) -> Result<()> {
        let path = Self::path(vol_dir);
        match std::fs::remove_file(&path) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                return Err(io_error("remove", &path, e));
            }
            _ => {}
        }
        sync_dir(vol_dir).map_err(|e| io_error("sync", vol_dir, e))
    }

    /// Moves each bound directory to its id's and writes the id into its
    /// manifest; a step a crash left done is found done
    pub(super) fn apply(&self, vol_dir: &Path) -> Result<()> {
        for bound in &self.dirs {
            let old = vol_dir.join(&bound.dir);
            let new = vol_dir.join(bound.id.to_string());
            match (old.try_exists()?, new.try_exists()?) {
                (true, false) => {
                    std::fs::rename(&old, &new).map_err(|e| io_error("move", &old, e))?;
                    sync_dir(vol_dir).map_err(|e| io_error("sync", vol_dir, e))?;
                    #[cfg(any(test, feature = "test-failpoints"))]
                    crate::test_failpoints::table_directory_moved_to_id();
                }
                (false, true) => {}
                (true, true) => {
                    return Err(Error::internal(format!(
                        "both {} and {} exist, and the table's files move from the first to \
                         the second (refusing to open; nothing was moved)",
                        old.display(),
                        new.display()
                    )));
                }
                (false, false) => {
                    return Err(Error::internal(format!(
                        "neither {} nor {} exists, and the table's files move from the first \
                         to the second (refusing to open)",
                        old.display(),
                        new.display()
                    )));
                }
            }
            let path = new.join("manifest.bin");
            let mut stored = TableManifest::read_from_disk(&path)?;
            match stored.manifest.table_id {
                Some(id) if id == bound.id => {}
                Some(id) => {
                    return Err(Error::internal(format!(
                        "the manifest {} is of table id {}, not {} (refusing to open)",
                        path.display(),
                        id,
                        bound.id
                    )));
                }
                None => {
                    stored.manifest.table_id = Some(bound.id);
                    let tombstones: KeyMap<i64, u64> = stored.tombstones.into_iter().collect();
                    stored.manifest.write_to_disk(&path, &tombstones)?;
                }
            }
        }
        Ok(())
    }
}

impl MVCCEngine {
    /// The table from before ids each directory of `named` belongs to, read
    /// from the log the replay reads, from `from_lsn`, before any file moves.
    /// A directory belongs to the table that lived at its manifest's
    /// boundary, was called by its written name since, and is called by the
    /// directory's name now, or kept the written name through a rename whose
    /// record a crash lost to a name the log never gave a table
    pub(super) fn bind_named_dirs(
        &self,
        pm: &PersistenceManager,
        from_lsn: u64,
        named: &[NamedDir],
    ) -> Result<Binding> {
        let boundaries: KeySet<u64> = (named.iter())
            .filter(|dir| dir.holds_cut_rows())
            .map(|dir| dir.checkpoint_lsn)
            .collect();
        let mut tables: Vec<LoggedTable> = Vec::new();
        let mut live: KeyMap<String, usize> = KeyMap::default();
        let mut copies: Option<u64> = None;
        pm.replay_two_phase(from_lsn, |entry| {
            if boundaries.contains(&entry.lsn.wrapping_sub(1)) {
                copies = Some(entry.lsn - 1);
            }
            let copy = matches!(
                entry.operation,
                WALOperationType::CreateTable
                    | WALOperationType::CreateIndex
                    | WALOperationType::CreateView
                    | WALOperationType::Commit
            );
            if !copy {
                copies = None;
            }
            match entry.operation {
                WALOperationType::CreateTable => {
                    let (schema, table_id, _) = self.deserialize_schema(&entry.data)?;
                    let name = schema.table_name_lower;
                    if !live.contains_key(&name) {
                        live.insert(name.clone(), tables.len());
                        tables.push(LoggedTable {
                            created_at: entry.lsn,
                            copied_at: copies,
                            dropped_at: None,
                            named: table_id.is_none(),
                            names: vec![(entry.lsn, name)],
                        });
                    }
                }
                WALOperationType::DropTable => {
                    if let Some(at) = live.remove(&entry.table_name.to_lowercase()) {
                        tables[at].dropped_at = Some(entry.lsn);
                    }
                }
                WALOperationType::AlterTable if entry.data.first() == Some(&ALTER_RENAME_TABLE) => {
                    let new = renamed_to(&entry.data).unwrap_or_default().to_lowercase();
                    if !live.contains_key(&new)
                        && let Some(at) = live.remove(&entry.table_name.to_lowercase())
                    {
                        tables[at].names.push((entry.lsn, new.clone()));
                        live.insert(new, at);
                    }
                }
                _ => {}
            }
            Ok(())
        })?;

        let ever_called =
            |name: &str| (tables.iter()).any(|table| table.names.iter().any(|(_, n)| n == name));
        let mut owned: KeyMap<usize, &NamedDir> = KeyMap::default();
        let mut binding = Binding::default();
        for dir in named.iter().filter(|dir| dir.holds_cut_rows()) {
            let lsn = dir.checkpoint_lsn;
            let owner = (live.get(&dir.dir).copied())
                .filter(|&at| tables[at].called_since(lsn, &dir.written))
                .or_else(|| {
                    (!ever_called(&dir.dir))
                        .then(|| live.get(&dir.written).copied())
                        .flatten()
                })
                .filter(|&at| tables[at].named && tables[at].alive_at(lsn));
            let Some(at) = owner else {
                eprintln!(
                    "Warning: volumes/{} holds files of no table the log names (left in place)",
                    dir.dir
                );
                continue;
            };
            if let Some(other) = owned.insert(at, dir) {
                let name = &tables[at].names[tables[at].names.len() - 1].1;
                return Err(Error::internal(format!(
                    "table '{}' has two directories, volumes/{} and volumes/{}, and which \
                     holds its rows is not known (refusing to open; nothing was moved)",
                    name, other.dir, dir.dir
                )));
            }
            binding.dirs.push(BoundDir {
                dir: dir.dir.clone(),
                created_at: tables[at].created_at,
                id: TableId::generate(),
            });
        }
        Ok(binding)
    }
}

impl MVCCEngine {
    /// The error of an open whose checkpoint did not cut a log that holds
    /// tables from before ids, with what held each table back
    pub(super) fn uncut_migration(&self) -> Error {
        let mut held = Vec::new();
        let stores = self.version_stores.read();
        let mgrs = self.segment_managers.read();
        for (name, store) in stores.iter() {
            let mgr = mgrs.get(name);
            if let Some(Err(e)) = mgr.map(|mgr| mgr.check_available()) {
                held.push(e.to_string());
            } else if store.committed_row_count() > 0 {
                held.push(format!("table '{name}' holds rows no volume took"));
            }
            if mgr.is_some_and(|mgr| mgr.has_incomplete_change()) {
                held.push(format!(
                    "table '{name}' holds a column type change whose manifest is not written"
                ));
            }
        }
        if held.is_empty() {
            held.push("the checkpoint did not cut the log".to_string());
        }
        Error::internal(format!(
            "the log holds tables from before ids, and the checkpoint that records their \
             ids could not cut it: {} (refusing to open; the moved directories, \
             volumes/{} and the log are kept for the next open)",
            held.join("; "),
            BINDING_FILE
        ))
    }
}
