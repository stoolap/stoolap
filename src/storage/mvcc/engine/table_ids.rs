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

//! Tables created before ids take ids at an open: which table a directory
//! named after a table belongs to is read from the log first, and every id
//! given is written down before a move or a log record depends on it

use super::{renamed_to, MVCCEngine, PersistenceManager, ALTER_MODIFY_COLUMN, ALTER_RENAME_TABLE};
use crate::common::KeyMap;
use crate::core::{Error, Result};
use crate::storage::mvcc::persistence::IndexMetadata;
use crate::storage::mvcc::snapshot::SnapshotReader;
use crate::storage::mvcc::wal_manager::WALOperationType;
use crate::storage::volume::manifest::{sync_dir, TableId, TableManifest};
use std::io::Write;
use std::path::{Path, PathBuf};

/// The file in the database directory that holds the binding until the
/// log is cut: outside `volumes/`, whose names tables took
pub const BINDING_FILE: &str = "table_ids.bin";
const BINDING_MAGIC: &[u8; 8] = b"STLTIDS1";
/// The operation byte of an ALTER TABLE ... DROP COLUMN record
const ALTER_DROP_COLUMN: u8 = 2;

/// A table directory named after its table, as the open found it
pub(super) struct NamedDir {
    /// The directory's name
    pub(super) dir: String,
    /// The table name its manifest was last written with
    pub(super) written: String,
    /// The boundary of the last checkpoint that wrote its manifest, 0 for none
    pub(super) checkpoint_lsn: u64,
    /// Its manifest lists volumes
    pub(super) holds_volumes: bool,
    /// It has no manifest, and the name it was written under is not known
    pub(super) unlisted: bool,
}

impl NamedDir {
    /// Whether the directory may hold rows the log does not: a cut writes
    /// its boundary into every manifest before it truncates, so a
    /// directory without one holds only rows the log still has. One whose
    /// boundary lies before the log's first record held no live table at
    /// the cut that truncated it
    fn holds_rows_beyond(&self, log_start: u64) -> bool {
        self.checkpoint_lsn > 0 && log_start <= self.checkpoint_lsn
    }
}

/// Whether the open must read the log for the owners of `named`, the log's
/// records lying above `log_start`
pub(super) fn needs_owners(named: &[NamedDir], log_start: u64) -> bool {
    named.iter().any(|dir| dir.holds_rows_beyond(log_start))
}

/// The directories without a boundary that list volumes: the rows they hold
/// are in the log, from the record that created their table on
fn unbounded_with_volumes(named: &[NamedDir]) -> impl Iterator<Item = &NamedDir> {
    (named.iter()).filter(|dir| dir.checkpoint_lsn == 0 && dir.holds_volumes)
}

/// The table directories of `snapshot_dir`, none when it is missing; a
/// listing that cannot be read is an error, never a table less
pub(super) fn snapshot_tables(snapshot_dir: &Path) -> Result<Vec<String>> {
    let entries = match std::fs::read_dir(snapshot_dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(io_error("read", snapshot_dir, e)),
    };
    let mut tables = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| io_error("read", snapshot_dir, e))?;
        let file_type = entry
            .file_type()
            .map_err(|e| io_error("read", &entry.path(), e))?;
        if file_type.is_dir() {
            tables.push(entry.file_name().to_string_lossy().into_owned());
        }
    }
    Ok(tables)
}

/// Removes the snapshots a migration moved into volumes, durably, before
/// its binding goes: without both, an open would migrate them again
pub(super) fn remove_snapshots(db_dir: &Path) -> Result<()> {
    let snapshot_dir = db_dir.join("snapshots");
    match std::fs::remove_dir_all(&snapshot_dir) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            return Err(io_error("remove", &snapshot_dir, e));
        }
        _ => {}
    }
    sync_dir(db_dir).map_err(|e| io_error("sync", db_dir, e))
}

/// Where a table from before ids comes from, keyed so a later open finds
/// it again
#[derive(Clone)]
enum Source {
    /// A directory named after it, moved to the id, and the LSN of the
    /// record the replay creates the table at
    Dir(String, u64),
    /// No directory: the LSN of the record that creates it
    Record(u64),
    /// A snapshot of a database from before volumes, by table name
    Snapshot(String),
}

/// The ids given to tables from before ids, kept from before the first
/// move or record that depends on one until a checkpoint carrying the ids
/// has cut the log, so an open after a crash gives the same ids
#[derive(Clone, Default)]
pub(super) struct Binding {
    tables: Vec<(Source, TableId)>,
    /// The LSN the replay that gave them started after: a later open
    /// finds the records the ids are keyed by only from there
    replay_from: Option<u64>,
    /// The boundary of the cut carrying the ids; once it is the published
    /// one, the log before it may be gone and the ids are no longer needed
    cut_at: Option<u64>,
}

/// A table the log names, from the first record that does
struct LoggedTable {
    /// The LSN of the record that created it, None for a table the log
    /// names before any record creates it
    created_at: Option<u64>,
    /// The time that record was written at, in nanoseconds
    created_time: i64,
    /// The LSN of the first record that creates it, where a replay makes
    /// its store
    record: Option<u64>,
    dropped_at: Option<u64>,
    /// Created by a record without an id, None until a record says
    before_ids: Option<bool>,
    /// Some record creating it carries an id
    carries_id: bool,
    /// The LSN of its first row record
    first_row: Option<u64>,
    /// The LSN of its latest creating record, 0 while the log has none
    copied_at: u64,
    /// The LSN of its last record a replay cannot apply without the table
    last_need: Option<u64>,
    /// Each name it took, from the LSN it took it at; 0 for its name
    /// before the log's records
    names: Vec<(u64, String)>,
}

impl LoggedTable {
    fn last_name(&self) -> &str {
        &self.names[self.names.len() - 1].1
    }

    /// Whether a record creates it or cannot be applied without it; a
    /// record a replay passes by may name a table that never was
    fn evidenced(&self) -> bool {
        self.copied_at > 0 || self.last_need.is_some()
    }

    /// Whether it was called `name` at `lsn` or later
    fn called_since(&self, lsn: u64, name: &str) -> bool {
        let from = (self.names.iter())
            .rposition(|(at, _)| *at <= lsn)
            .unwrap_or(0);
        self.names[from..].iter().any(|(_, n)| n == name)
    }

    /// Which of its names is `name`, if it lived under it at `lsn`
    fn called_at(&self, lsn: u64, name: &str) -> Option<usize> {
        let at = self.names.iter().rposition(|(from, _)| *from <= lsn)?;
        let lived = self.dropped_at.is_none_or(|dropped| dropped > lsn);
        (lived && self.names[at].1 == name).then_some(at)
    }

    /// Whether it held `name` at some LSN in (`after`, `before`)
    fn held_between(&self, name: &str, after: u64, before: u64) -> bool {
        self.names.iter().enumerate().any(|(i, (from, n))| {
            let until = (self.names.get(i + 1).map(|(at, _)| *at))
                .or(self.dropped_at)
                .unwrap_or(u64::MAX);
            n == name && *from < before && until > after
        })
    }
}

fn io_error(what: &str, path: &Path, e: std::io::Error) -> Error {
    Error::internal(format!("failed to {what} {}: {e}", path.display()))
}

impl Binding {
    fn path(db_dir: &Path) -> PathBuf {
        db_dir.join(BINDING_FILE)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.tables.is_empty()
    }

    /// The LSN the replay that gave the ids started after, which an open
    /// continuing them starts after too
    pub(super) fn replay_from(&self) -> Option<u64> {
        self.replay_from
    }

    pub(super) fn set_replay_from(&mut self, lsn: u64) {
        self.replay_from = Some(lsn);
    }

    /// Whether the cut that carries the ids is the published boundary
    pub(super) fn cut_published(&self, published: u64) -> bool {
        self.cut_at.is_some_and(|lsn| lsn == published)
    }

    /// Names the boundary of the cut about to carry the ids, written once
    /// every manifest holds it and before it is published
    pub(super) fn set_cut_at(&mut self, lsn: u64) {
        self.cut_at = Some(lsn);
    }

    /// The id of the table a record at `lsn` creates
    pub(super) fn id_created_at(&self, lsn: u64) -> Option<TableId> {
        self.tables.iter().find_map(|(source, id)| match source {
            Source::Dir(_, at) | Source::Record(at) if *at == lsn => Some(*id),
            _ => None,
        })
    }

    /// Whether id `id` was given to a record's table that had no directory
    /// to move, whose rows are in the log while that record is
    pub(super) fn holds_no_files(&self, id: TableId) -> bool {
        (self.tables.iter())
            .any(|(source, bound)| *bound == id && matches!(source, Source::Record(_)))
    }

    /// New ids for the tables of a snapshot from before volumes, by the
    /// names of their directories
    pub(super) fn for_snapshots(tables: &[String]) -> Self {
        let tables = (tables.iter())
            .map(|name| (Source::Snapshot(name.to_lowercase()), TableId::generate()))
            .collect();
        Self {
            tables,
            ..Self::default()
        }
    }

    /// Whether it holds the ids of a snapshot migration
    pub(super) fn has_snapshots(&self) -> bool {
        (self.tables.iter()).any(|(source, _)| matches!(source, Source::Snapshot(_)))
    }

    /// The id of table `name` of a snapshot from before volumes
    pub(super) fn id_of_snapshot(&self, name: &str) -> Option<TableId> {
        self.tables.iter().find_map(|(source, id)| match source {
            Source::Snapshot(table) if table == name => Some(*id),
            _ => None,
        })
    }

    pub(super) fn add_record(&mut self, lsn: u64, id: TableId) {
        self.tables.push((Source::Record(lsn), id));
    }

    pub(super) fn add_snapshot(&mut self, name: &str, id: TableId) {
        self.tables.push((Source::Snapshot(name.to_string()), id));
    }

    pub(super) fn read(db_dir: &Path) -> Result<Option<Self>> {
        let path = Self::path(db_dir);
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(io_error("read", &path, e)),
        };
        let corrupt = || {
            Error::internal(format!(
                "{} is damaged: the ids given to tables from before ids are not known \
                 (refusing to open)",
                path.display()
            ))
        };
        let (body, crc) =
            (bytes.split_at_checked(bytes.len().wrapping_sub(4))).ok_or_else(corrupt)?;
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
        let replay_from = u64::from_le_bytes(take(8)?.try_into().map_err(|_| corrupt())?);
        let replay_from = (replay_from != u64::MAX).then_some(replay_from);
        let cut_at = u64::from_le_bytes(take(8)?.try_into().map_err(|_| corrupt())?);
        let cut_at = (cut_at != u64::MAX).then_some(cut_at);
        let count = u32::from_le_bytes(take(4)?.try_into().map_err(|_| corrupt())?);
        let mut tables = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let kind = take(1)?[0];
            let bits = u128::from_le_bytes(take(16)?.try_into().map_err(|_| corrupt())?);
            let id = TableId::from_bits(bits).ok_or_else(corrupt)?;
            let mut lsn = || -> Result<u64> {
                Ok(u64::from_le_bytes(
                    take(8)?.try_into().map_err(|_| corrupt())?,
                ))
            };
            let source = match kind {
                1 | 3 => {
                    let created_at = if kind == 1 { lsn()? } else { 0 };
                    let len = u16::from_le_bytes(take(2)?.try_into().map_err(|_| corrupt())?);
                    let name =
                        String::from_utf8(take(len as usize)?.to_vec()).map_err(|_| corrupt())?;
                    match kind {
                        1 => Source::Dir(name, created_at),
                        _ => Source::Snapshot(name),
                    }
                }
                2 => Source::Record(lsn()?),
                _ => return Err(corrupt()),
            };
            tables.push((source, id));
        }
        if at != body.len() {
            return Err(corrupt());
        }
        Ok(Some(Self {
            tables,
            replay_from,
            cut_at,
        }))
    }

    /// Writes the binding durably, its entry in the database directory
    /// included
    pub(super) fn write(&self, db_dir: &Path) -> Result<()> {
        let mut bytes = BINDING_MAGIC.to_vec();
        bytes.extend_from_slice(&self.replay_from.unwrap_or(u64::MAX).to_le_bytes());
        bytes.extend_from_slice(&self.cut_at.unwrap_or(u64::MAX).to_le_bytes());
        bytes.extend_from_slice(&(self.tables.len() as u32).to_le_bytes());
        for (source, id) in &self.tables {
            let (kind, lsn, name) = match source {
                Source::Dir(dir, at) => (1u8, Some(*at), Some(dir.as_str())),
                Source::Record(at) => (2, Some(*at), None),
                Source::Snapshot(table) => (3, None, Some(table.as_str())),
            };
            bytes.push(kind);
            bytes.extend_from_slice(&id.to_bits().to_le_bytes());
            if let Some(lsn) = lsn {
                bytes.extend_from_slice(&lsn.to_le_bytes());
            }
            if let Some(name) = name {
                bytes.extend_from_slice(&(name.len() as u16).to_le_bytes());
                bytes.extend_from_slice(name.as_bytes());
            }
        }
        bytes.extend_from_slice(&crc32fast::hash(&bytes).to_le_bytes());
        let path = Self::path(db_dir);
        let tmp = path.with_extension("bin.tmp");
        let mut file = std::fs::File::create(&tmp).map_err(|e| io_error("create", &tmp, e))?;
        file.write_all(&bytes)
            .and_then(|()| file.sync_all())
            .map_err(|e| io_error("write", &tmp, e))?;
        std::fs::rename(&tmp, &path).map_err(|e| io_error("rename", &tmp, e))?;
        sync_dir(db_dir).map_err(|e| io_error("sync", db_dir, e))
    }

    /// Removes the binding once the log holds no record that needs it
    pub(super) fn remove(db_dir: &Path) -> Result<()> {
        let path = Self::path(db_dir);
        match std::fs::remove_file(&path) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                return Err(io_error("remove", &path, e));
            }
            _ => {}
        }
        sync_dir(db_dir).map_err(|e| io_error("sync", db_dir, e))
    }

    /// Moves each bound directory to its id's and writes the id into its
    /// manifest; a step a crash left done is found done
    pub(super) fn apply(&self, vol_dir: &Path) -> Result<()> {
        for (source, id) in &self.tables {
            let Source::Dir(dir, _) = source else {
                continue;
            };
            let old = vol_dir.join(dir);
            let new = vol_dir.join(id.to_string());
            match (old.try_exists()?, new.try_exists()?) {
                (true, false) => {
                    std::fs::rename(&old, &new).map_err(|e| io_error("move", &old, e))?;
                    sync_dir(vol_dir).map_err(|e| io_error("sync", vol_dir, e))?;
                    #[cfg(any(test, feature = "test-failpoints"))]
                    crate::test_failpoints::table_directory_moved_to_id();
                }
                // A move a crash cut short of its directory sync
                (false, true) => sync_dir(vol_dir).map_err(|e| io_error("sync", vol_dir, e))?,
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
                Some(found) if found == *id => {}
                Some(found) => {
                    return Err(Error::internal(format!(
                        "the manifest {} is of table id {}, not {} (refusing to open)",
                        path.display(),
                        found,
                        id
                    )));
                }
                None => {
                    stored.manifest.table_id = Some(*id);
                    let tombstones: KeyMap<i64, u64> = stored.tombstones.into_iter().collect();
                    stored.manifest.write_to_disk(&path, &tombstones)?;
                }
            }
        }
        Ok(())
    }
}

/// The tables the log names and the index of each live one by name
#[derive(Default)]
struct Catalog {
    tables: Vec<LoggedTable>,
    live: KeyMap<String, usize>,
    /// Each view the log creates: the LSNs of its first and its latest
    /// creating record and of its drop
    views: Vec<(u64, u64, Option<u64>)>,
    live_views: KeyMap<String, usize>,
    /// Each index whose table no later record may have changed, by table,
    /// with the LSN of its latest creating record
    indexes: Vec<(usize, String, u64)>,
    /// Where a replay cannot start: from a record that creates a table,
    /// index or view to the last that needs it, the log's end for a live one
    spans: Vec<(u64, u64)>,
}

/// Records a replay passes by for a table loaded from the file of a first
/// snapshot, those of a name from `from` to `until`, the file's LSN at the
/// latest: the file holds what they tell. One from before `created`, the
/// time the file's schema was made, is of an earlier table of the name
pub(super) struct Passed {
    pub(super) from: u64,
    pub(super) until: u64,
    pub(super) created: i64,
    pub(super) table: String,
}

/// How an open reads a first snapshot without its metadata
#[derive(Default)]
pub(super) struct SnapshotPlan {
    /// The tables read from the log alone, their files left unread
    pub(super) from_log: Vec<String>,
    /// The records passed by for the tables loaded from their files, by
    /// lowercase table name
    pub(super) passed: KeyMap<String, Vec<Passed>>,
    /// The transactions that wrote such a record and committed after the
    /// file's LSN: the file does not hold their rows
    pub(super) in_flight: Vec<i64>,
}

/// The transactions with a row record that `passed` covers and a commit
/// record after the range it lies in
fn in_flight(pm: &PersistenceManager, passed: &KeyMap<String, Vec<Passed>>) -> Result<Vec<i64>> {
    let mut open: Vec<(i64, u64)> = Vec::new();
    pm.replay_two_phase_after(0, |entry| {
        match entry.operation {
            WALOperationType::Insert | WALOperationType::Update | WALOperationType::Delete => {
                let name = entry.table_name.to_lowercase();
                let until = (passed.get(name.as_str()).into_iter().flatten())
                    .filter(|range| range.from <= entry.lsn && entry.lsn <= range.until)
                    .map(|range| range.until)
                    .max();
                if let Some(until) = until {
                    open.push((entry.txn_id, until));
                }
            }
            WALOperationType::Commit => {
                open.retain(|(txn, until)| *txn != entry.txn_id || entry.lsn > *until);
            }
            _ => {}
        }
        Ok(())
    })?;
    open.sort_unstable();
    open.dedup_by_key(|(txn, _)| *txn);
    Ok(open.into_iter().map(|(txn, _)| txn).collect())
}

/// Each table of `snapshot_dir` whose newest snapshot file can be read,
/// with the time its schema was made and the file's LSN
pub(super) fn snapshot_files(snapshot_dir: &Path) -> Result<Vec<(String, i64, u64)>> {
    let mut files = Vec::new();
    for table in snapshot_tables(snapshot_dir)? {
        let dir = snapshot_dir.join(&table);
        let newest = (MVCCEngine::find_snapshots_newest_first(&dir))
            .map_err(|e| io_error("read", &dir, e))?
            .into_iter()
            .next();
        let Some(reader) = newest.and_then(|path| SnapshotReader::open(path).ok()) else {
            continue;
        };
        let created = reader.schema().created_at.timestamp_nanos_opt();
        files.push((table, created.unwrap_or(i64::MAX), reader.source_lsn()));
    }
    Ok(files)
}

impl Catalog {
    /// The live table called `name`; one the log has not created yet lived
    /// before the log's records
    fn named(&mut self, name: &str) -> usize {
        if let Some(&at) = self.live.get(name) {
            return at;
        }
        self.tables.push(LoggedTable {
            created_at: None,
            created_time: 0,
            record: None,
            dropped_at: None,
            before_ids: None,
            carries_id: false,
            first_row: None,
            copied_at: 0,
            last_need: None,
            names: vec![(0, name.to_string())],
        });
        self.live.insert(name.to_string(), self.tables.len() - 1);
        self.tables.len() - 1
    }

    /// `named`, for a record at `lsn` a replay cannot apply without the table
    fn needed(&mut self, name: &str, lsn: u64) -> usize {
        let at = self.named(name);
        self.tables[at].last_need = Some(lsn);
        at
    }

    /// Ends the stretch table `at` is known through from its latest
    /// creating record: a replay starting inside it, before the last record
    /// that needs the table, cannot apply that record
    fn close_stretch(&mut self, at: usize) {
        let table = &self.tables[at];
        if let Some(need) = table.last_need.filter(|&need| need > table.copied_at) {
            self.spans.push((table.copied_at, need));
        }
    }

    /// Whether a replay starting after `lsn` finds each table created
    /// before a record needs it, and each live table and view created at all
    fn catalog_follows(&self, lsn: u64) -> bool {
        !(self.spans.iter()).any(|&(from, until)| from <= lsn && lsn < until)
    }

    /// The latest LSN below `before`, and at or above `log_start`, that no
    /// table or view lives across: a live one from its first record in the
    /// log on, a dropped table to the last record that needs it. A replay
    /// from there reads every live table's and view's whole history
    fn whole_before(&self, before: u64, log_start: u64) -> Option<u64> {
        let tables = self.tables.iter().filter_map(|table| {
            let until = match table.dropped_at {
                None if table.evidenced() => u64::MAX,
                _ => table.last_need?,
            };
            Some((table.created_at.unwrap_or(0), until))
        });
        let views =
            (self.views.iter()).map(|&(from, _, dropped)| (from, dropped.unwrap_or(u64::MAX)));
        let lives: Vec<(u64, u64)> = tables.chain(views).collect();
        let mut lsn = before.checked_sub(1)?;
        while let Some(created) = (lives.iter())
            .filter(|&&(from, until)| from <= lsn && lsn < until)
            .map(|&(from, _)| from)
            .min()
        {
            lsn = created.checked_sub(1)?;
        }
        (lsn >= log_start).then_some(lsn)
    }

    /// Whether table `at` may own `dir`, written under its manifest's name
    /// at `lsn` or later: called that since, and by the directory's name
    /// now, or live while no live table has that name, as after a rename
    /// whose record a crash lost
    fn may_own(&self, at: usize, dir: &NamedDir, lsn: u64) -> bool {
        let table = &self.tables[at];
        let moved_away = table.dropped_at.is_none() && !self.live.contains_key(&dir.dir);
        table.called_since(lsn, &dir.written) && (table.last_name() == dir.dir || moved_away)
    }

    /// Whether table `at` may have lived at `lsn`: created at or before it,
    /// or by a record after it under a name no other table held since,
    /// which a checkpoint's catalog copy is
    fn may_live_at(&self, at: usize, lsn: u64) -> bool {
        let table = &self.tables[at];
        if table.dropped_at.is_some_and(|dropped| dropped <= lsn) {
            return false;
        }
        match table.created_at {
            Some(created) if created > lsn => {
                let name = &table.names[0].1;
                !(self.tables.iter().enumerate())
                    .any(|(other, t)| other != at && t.held_between(name, lsn, created))
            }
            _ => true,
        }
    }
}

/// What an open found before it chose where its replay starts
pub(super) struct Found<'a> {
    /// The table directories named after their tables
    pub(super) named: &'a [NamedDir],
    /// The boundaries manifests hold
    pub(super) confirmed: &'a [u64],
    /// The boundary checkpoint.meta holds, 0 for none
    pub(super) published: u64,
    /// The LSN the oldest log file follows
    pub(super) log_start: u64,
    /// Whether table_ids.bin binds tables from before ids
    pub(super) bound: bool,
}

impl MVCCEngine {
    /// The LSN a replay asked to start after `from_lsn` starts after: the
    /// latest of `confirmed`, the boundaries manifests hold, of `published`
    /// if its catalog copies follow it, and of the points no table or view
    /// lives across, that is before the first row of each directory without
    /// a boundary. Read from the log when the start is not a manifest's
    /// and the log holds records before it
    pub(super) fn replay_covering(
        &self,
        pm: &PersistenceManager,
        found: &Found,
        from_lsn: u64,
    ) -> Result<u64> {
        let Found {
            named,
            confirmed,
            published,
            log_start,
            bound,
        } = *found;
        // Every manifest is written after the catalog copies of its boundary
        let settled = log_start >= from_lsn || confirmed.contains(&from_lsn);
        let unbounded = unbounded_with_volumes(named).next().is_some();
        if !unbounded && settled {
            return Ok(from_lsn);
        }
        let log = self.read_catalog(pm, 0)?;
        // A record carries an id once the binding is durable, and the binding
        // goes once this format, which copies first, published its cut
        if !bound && log.tables.iter().any(|table| table.carries_id) {
            return Ok(from_lsn);
        }
        let mut needed = from_lsn;
        for dir in unbounded_with_volumes(named) {
            // A table that took an id has its files elsewhere
            let mut owners = (0..log.tables.len())
                .filter(|&at| {
                    let table = &log.tables[at];
                    table.dropped_at.is_none() && !table.carries_id && log.may_own(at, dir, 0)
                })
                .peekable();
            // Volumes without a manifest under a name no table has, as a
            // rename a crash cut short leaves them: any table's rows
            if dir.unlisted && owners.peek().is_none() && TableId::parse(&dir.dir).is_none() {
                needed = needed.min(log_start);
            }
            let first_row = owners.filter_map(|at| log.tables[at].first_row).min();
            needed = needed.min(first_row.map_or(u64::MAX, |lsn| lsn.saturating_sub(1)));
        }
        if needed == from_lsn && settled {
            return Ok(from_lsn);
        }
        let boundary = (confirmed.iter().copied().chain([published, from_lsn]))
            .filter(|&lsn| log_start <= lsn && lsn <= needed)
            .filter(|&lsn| confirmed.contains(&lsn) || log.catalog_follows(lsn))
            .max();
        let whole = log.whole_before(needed.saturating_add(1), log_start);
        boundary.max(whole).ok_or_else(|| {
            Error::internal(format!(
                "the log holds records at or before LSN {from_lsn} that no file holds, rows of \
                 a table sealed without a checkpoint boundary or a table, index or view no \
                 later record creates, and neither a boundary its catalog copies follow nor a \
                 point the log holds every table from lies at or before LSN {needed} (refusing \
                 to open)"
            ))
        })
    }

    /// How the tables of a first snapshot whose metadata was never written
    /// come back, the log holding every record. `files` gives each table
    /// with a readable file, the time its schema was made and the file's LSN
    pub(super) fn plan_uncommitted_snapshot(
        &self,
        pm: &PersistenceManager,
        files: &[(String, i64, u64)],
    ) -> Result<SnapshotPlan> {
        let log = self.read_catalog(pm, 0)?;
        let mut plan = SnapshotPlan::default();
        for (name, created, lsn) in files {
            let (name, created, lsn) = (name.to_lowercase(), *created, *lsn);
            let known =
                (log.tables.iter()).find_map(|table| Some((table, table.called_at(lsn, &name)?)));
            // The log's table of the name is the file's when its creating
            // record was written after the file's schema was made
            if known.is_some_and(|(table, _)| {
                table.created_at.is_some() && created <= table.created_time
            }) {
                plan.from_log.push(name);
                continue;
            }
            // v0.3.7 logs no record for a table a transaction creates or drops
            let moved = log.tables.iter().find(|table| {
                table.created_at.is_some()
                    && table.dropped_at.is_none_or(|dropped| dropped > lsn)
                    && table.called_at(lsn, &name).is_none()
                    && (table.names.iter()).any(|(from, held)| *from <= lsn && *held == name)
            });
            if let Some(moved) = moved {
                return Err(Error::internal(format!(
                    "the snapshot of table '{name}' is of a table no log record creates, and \
                     the log's table '{}' had that name before it: the log cannot be replayed \
                     beside the snapshot (refusing to open)",
                    moved.last_name()
                )));
            }
            plan.passed.entry(name.clone()).or_default().push(Passed {
                from: 0,
                until: lsn,
                created,
                table: name.clone(),
            });
            let Some((table, at)) = known else {
                continue;
            };
            for (i, (from, earlier)) in table.names[..at].iter().enumerate() {
                plan.passed
                    .entry(earlier.clone())
                    .or_default()
                    .push(Passed {
                        from: *from,
                        until: table.names[i + 1].0,
                        created,
                        table: name.clone(),
                    });
            }
        }
        if !plan.passed.is_empty() {
            plan.in_flight = in_flight(pm, &plan.passed)?;
        }
        Ok(plan)
    }

    /// The tables the log's records after `from_lsn` tell
    fn read_catalog(&self, pm: &PersistenceManager, from_lsn: u64) -> Result<Catalog> {
        let mut log = Catalog::default();
        pm.replay_two_phase_after(from_lsn, |entry| {
            let name = entry.table_name.to_lowercase();
            match entry.operation {
                WALOperationType::CreateTable => {
                    let (schema, table_id, _) = self.deserialize_schema(&entry.data)?;
                    let name = schema.table_name_lower;
                    let before_ids = Some(table_id.is_none());
                    match log.live.get(&name) {
                        Some(&at) => {
                            log.close_stretch(at);
                            let table = &mut log.tables[at];
                            table.before_ids.get_or_insert(table_id.is_none());
                            table.carries_id |= table_id.is_some();
                            table.record.get_or_insert(entry.lsn);
                            table.copied_at = entry.lsn;
                        }
                        None => {
                            log.live.insert(name.clone(), log.tables.len());
                            log.tables.push(LoggedTable {
                                created_at: Some(entry.lsn),
                                created_time: entry.timestamp,
                                record: Some(entry.lsn),
                                dropped_at: None,
                                before_ids,
                                carries_id: table_id.is_some(),
                                first_row: None,
                                copied_at: entry.lsn,
                                last_need: None,
                                names: vec![(entry.lsn, name)],
                            });
                        }
                    }
                }
                WALOperationType::DropTable => {
                    let at = log.named(&name);
                    log.close_stretch(at);
                    log.live.remove(&name);
                    log.tables[at].dropped_at = Some(entry.lsn);
                    log.indexes.retain(|(table, ..)| *table != at);
                }
                WALOperationType::AlterTable if entry.data.first() == Some(&ALTER_RENAME_TABLE) => {
                    let new = renamed_to(&entry.data).unwrap_or_default().to_lowercase();
                    if !log.live.contains_key(&new) {
                        let at = log.needed(&name, entry.lsn);
                        log.live.remove(&name);
                        log.tables[at].names.push((entry.lsn, new.clone()));
                        log.live.insert(new, at);
                    }
                }
                WALOperationType::Insert | WALOperationType::Update | WALOperationType::Delete => {
                    let at = log.needed(&name, entry.lsn);
                    log.tables[at].first_row.get_or_insert(entry.lsn);
                }
                WALOperationType::AlterTable
                    if entry.data.first() == Some(&ALTER_MODIFY_COLUMN) =>
                {
                    log.needed(&name, entry.lsn);
                }
                // A replay passes these by when their table is not there
                WALOperationType::TruncateTable => {
                    log.named(&name);
                }
                WALOperationType::AlterTable => {
                    let at = log.named(&name);
                    // A dropped column takes its indexes with it, with no record
                    if entry.data.first() == Some(&ALTER_DROP_COLUMN) {
                        log.indexes.retain(|(table, ..)| *table != at);
                    }
                }
                WALOperationType::CreateIndex => {
                    let at = log.named(&name);
                    if let Ok(index) = IndexMetadata::deserialize(&entry.data) {
                        log.indexes
                            .retain(|(table, name, _)| !(*table == at && *name == index.name));
                        log.indexes.push((at, index.name, entry.lsn));
                    }
                }
                WALOperationType::DropIndex => {
                    let at = log.named(&name);
                    let index = String::from_utf8_lossy(&entry.data);
                    log.indexes
                        .retain(|(table, name, _)| !(*table == at && *name == *index));
                }
                WALOperationType::CreateView => {
                    let name = super::ViewDefinition::deserialize(&entry.data)?.name;
                    match log.live_views.get(&name) {
                        Some(&at) => log.views[at].1 = entry.lsn,
                        None => {
                            log.live_views.insert(name, log.views.len());
                            log.views.push((entry.lsn, entry.lsn, None));
                        }
                    }
                }
                WALOperationType::DropView => {
                    let name = String::from_utf8_lossy(&entry.data).to_lowercase();
                    if let Some(at) = log.live_views.remove(&name) {
                        log.views[at].2 = Some(entry.lsn);
                    }
                }
                _ => {}
            }
            Ok(())
        })?;
        for table in log.tables.iter().filter(|table| table.dropped_at.is_none()) {
            if table.evidenced() {
                log.spans.push((table.copied_at, u64::MAX));
            }
        }
        for &(_, copied_at, dropped) in &log.views {
            if dropped.is_none() {
                log.spans.push((copied_at, u64::MAX));
            }
        }
        for &(table, _, copied_at) in &log.indexes {
            if log.tables[table].evidenced() {
                log.spans.push((copied_at, u64::MAX));
            }
        }
        Ok(log)
    }

    /// The table from before ids each directory of `named` belongs to, read
    /// from the log the replay reads, records above `from_lsn`, before any
    /// file moves; `log_start` is the LSN the log's oldest file follows.
    /// A directory belongs to a table that may have lived at its manifest's
    /// boundary and was called by the written name since
    pub(super) fn bind_named_dirs(
        &self,
        pm: &PersistenceManager,
        from_lsn: u64,
        log_start: u64,
        named: &[NamedDir],
    ) -> Result<Binding> {
        let log = self.read_catalog(pm, from_lsn)?;
        let mut owned: KeyMap<usize, &NamedDir> = KeyMap::default();
        let mut binding = Binding::default();
        for dir in named.iter().filter(|dir| dir.checkpoint_lsn > 0) {
            if !dir.holds_rows_beyond(log_start) {
                eprintln!(
                    "Warning: volumes/{} holds files of no table the log names (left in place)",
                    dir.dir
                );
                continue;
            }
            let lsn = dir.checkpoint_lsn;
            // A rename whose record a crash lost moved the directory to a
            // name no table holds now
            let candidates: Vec<usize> = (0..log.tables.len())
                .filter(|&at| {
                    log.tables[at].before_ids != Some(false)
                        && log.may_own(at, dir, lsn)
                        && log.may_live_at(at, lsn)
                })
                .collect();
            let live: Vec<usize> = (candidates.iter().copied())
                .filter(|&at| log.tables[at].dropped_at.is_none())
                .collect();
            match (live.as_slice(), candidates.len()) {
                ([], _) => {
                    eprintln!(
                        "Warning: volumes/{} holds files of no live table (left in place)",
                        dir.dir
                    );
                }
                (&[at], 1) => {
                    let Some(created_at) = log.tables[at].record else {
                        return Err(Error::internal(format!(
                            "table '{}' owns volumes/{} but no record in the log creates it \
                             (refusing to open; nothing was moved)",
                            log.tables[at].last_name(),
                            dir.dir
                        )));
                    };
                    if let Some(other) = owned.insert(at, dir) {
                        return Err(Error::internal(format!(
                            "table '{}' has two directories, volumes/{} and volumes/{}, and \
                             which holds its rows is not known (refusing to open; nothing was \
                             moved)",
                            log.tables[at].last_name(),
                            other.dir,
                            dir.dir
                        )));
                    }
                    let source = Source::Dir(dir.dir.clone(), created_at);
                    binding.tables.push((source, TableId::generate()));
                }
                _ => {
                    let names: Vec<&str> = (candidates.iter())
                        .map(|&at| log.tables[at].last_name())
                        .collect();
                    return Err(Error::internal(format!(
                        "volumes/{} may hold the rows of any of the tables {:?}, and which is \
                         not known (refusing to open; nothing was moved)",
                        dir.dir, names
                    )));
                }
            }
        }
        Ok(binding)
    }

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
             ids could not cut it: {} (refusing to open; the moved directories, {} and \
             the log are kept for the next open)",
            held.join("; "),
            BINDING_FILE
        ))
    }
}
