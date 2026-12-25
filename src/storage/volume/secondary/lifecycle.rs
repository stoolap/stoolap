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

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use super::builder::{
    build_side_file_staged, least_workspace, BytesInput, ColumnInput, KeySource, NextKey, TempFiles,
};
use super::directory::copied_bytes;
use super::pages::INDEX_BUILDS;
use super::reader::IndexFile;
use super::side_index::{float_key, KeyKind, SideTarget};
use super::writer::VolumeFile;
use super::{invalid, is_refused, MAX_BYTE_KEY, PAGE_BYTES, SIDE_EXT, VERSION};

/// The side file next to a volume file.
pub fn side_path(volume_path: &Path) -> PathBuf {
    volume_path.with_extension(SIDE_EXT)
}

/// The side file of `generation` beside `volume_path`: a build that
/// replaces a volume's side file writes a file of its own name, so the
/// holders of the one before keep theirs, on disk and by path. The seal's
/// and the compaction's first file keeps the plain name
pub fn side_path_for(volume_path: &Path, generation: u64) -> PathBuf {
    volume_path.with_extension(format!("g{generation:x}.{SIDE_EXT}"))
}

/// The side files of a table's directory, of every generation, grouped by
/// the volume they stand beside: one directory read serves every volume
/// of the table, at reopen and at retirement alike
pub struct SideFiles {
    by_volume: std::collections::HashMap<String, Vec<PathBuf>>,
}

impl SideFiles {
    pub fn in_dir(dir: &Path) -> Self {
        let mut by_volume: std::collections::HashMap<String, Vec<PathBuf>> =
            std::collections::HashMap::new();
        for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some(SIDE_EXT) {
                continue;
            }
            if let Some(stem) = side_stem(&path) {
                by_volume.entry(stem).or_default().push(path);
            }
        }
        for files in by_volume.values_mut() {
            files.sort();
        }
        Self { by_volume }
    }

    /// The side files beside `volume_path`
    pub fn of(&self, volume_path: &Path) -> &[PathBuf] {
        volume_path
            .file_stem()
            .and_then(|s| s.to_str())
            .and_then(|stem| self.by_volume.get(stem))
            .map_or(&[], |files| files.as_slice())
    }

    /// The side file to attach beside `volume_path` at reopen: the newest
    /// generation that opens; the older generations that open go, and a
    /// file that does not open stays where it is, logged, since a failed
    /// open shows nothing about the file
    pub fn open_for(&self, volume_path: &Path, file_id: u64) -> Option<Arc<IndexFile>> {
        let mut newest: Option<(PathBuf, Arc<IndexFile>)> = None;
        let mut unreadable = 0usize;
        for side in self.of(volume_path) {
            let handle = VolumeFile::shared(side);
            match IndexFile::open_through(&handle, file_id) {
                Ok(file) => {
                    let file = Arc::new(file);
                    match newest.take() {
                        Some((older_path, older)) if older.generation() >= file.generation() => {
                            drop(file);
                            retire_file(side);
                            newest = Some((older_path, older));
                        }
                        Some((older_path, older)) => {
                            drop(older);
                            retire_file(&older_path);
                            newest = Some((side.clone(), file));
                        }
                        None => newest = Some((side.clone(), file)),
                    }
                }
                Err(error) => {
                    eprintln!("Warning: side index {:?} unavailable: {error}", side);
                    unreadable += 1;
                }
            }
        }
        if newest.is_none() && unreadable > 0 {
            eprintln!("Warning: the volume {:?} is uncovered", volume_path);
        }
        newest.map(|(_, file)| file)
    }

    /// Retires the side files beside `volume_path`, of every generation:
    /// each goes once its last holder lets go
    pub fn retire_for(&self, volume_path: &Path) {
        for side in self.of(volume_path) {
            retire_file(side);
        }
    }

    /// Retires every side file of the directory, whatever volume it stood
    /// beside: what a table's removal asks
    pub fn retire_all(&self) {
        for side in self.by_volume.values().flatten() {
            retire_file(side);
        }
    }
}

/// The volume id a side file's stem stands for, the generation stripped
pub fn side_stem(path: &Path) -> Option<String> {
    let stem = path.file_stem()?.to_str()?;
    Some(match stem.rsplit_once(".g") {
        Some((volume, generation)) if !generation.is_empty() => volume.to_string(),
        _ => stem.to_string(),
    })
}

static NEXT_GENERATION: AtomicU64 = AtomicU64::new(0);

/// A generation no earlier side file of this process carries, and none of
/// an earlier process with a probability the clock gives.
// fetch_update is deprecated in 1.99; try_update is stable only from 1.95, above the 1.89 MSRV
#[allow(deprecated)]
pub fn next_generation() -> u64 {
    let now = crate::common::time_compat::SystemTime::now()
        .duration_since(crate::common::time_compat::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(1);
    NEXT_GENERATION
        .fetch_update(Ordering::AcqRel, Ordering::Acquire, |last| {
            Some(now.max(last + 1))
        })
        .map(|last| now.max(last + 1))
        .unwrap_or(now)
}

// =============================================================================
// The engine's side files: built with a volume, opened with it, retired
// with it
// =============================================================================

/// Builds that failed with an I/O error, apart from those the budget refused
pub static BUILDS_FAILED: AtomicU64 = AtomicU64::new(0);
/// Side files built and then discarded because the index definitions
/// changed before the volume was published
pub static SIDES_DISCARDED: AtomicU64 = AtomicU64::new(0);

/// The share of the builds budget one build of the engine takes at most
const BUILD_SHARE_BYTES: usize = 16 * 1024 * 1024;

/// The workspace one build of the engine takes: its share of the builds
/// budget less the `input` decode admitted beside it, and at least what
/// `rows` rows of `columns` columns need
pub fn workspace_for(rows: usize, entries: (usize, usize), input: usize) -> usize {
    let share = (INDEX_BUILDS.stats().budget_bytes as usize).min(BUILD_SHARE_BYTES);
    share
        .saturating_sub(input)
        .max(least_workspace(rows, entries))
}

/// The key row `i` of a column is held under
enum RowKey {
    Key(i64),
    /// A NULL, or a NaN in a FLOAT column: the row has no key
    Absent,
    /// Past the column's values
    Short,
    /// A column no key kind holds
    Unindexable,
}

fn row_key(data: &super::column::ColumnData, i: usize) -> RowKey {
    use super::column::ColumnData;
    let null = |nulls: &[bool]| nulls.get(i).copied().unwrap_or(false);
    let key = match data {
        ColumnData::Int64 { values, nulls } | ColumnData::TimestampWords { values, nulls } => {
            if null(nulls) {
                return RowKey::Absent;
            }
            values.get(i).copied()
        }
        ColumnData::Float64 { values, nulls } => {
            if null(nulls) {
                return RowKey::Absent;
            }
            match values.get(i) {
                Some(f) if f.is_nan() => return RowKey::Absent,
                f => f.map(|&f| float_key(f)),
            }
        }
        ColumnData::Boolean { values, nulls } => {
            if null(nulls) {
                return RowKey::Absent;
            }
            values.get(i).map(|&b| b as i64)
        }
        _ => return RowKey::Unindexable,
    };
    key.map_or(RowKey::Short, RowKey::Key)
}

/// The `(position, key)` pairs of a keyed column of `volume`, rows without
/// a key left out: a column already decoded is read in place, else one row
/// group at a time through the group cache. A decode or type error ends the
/// pairs and is left in `failure`, so the build's caller can tell a short
/// input from a complete one.
fn volume_pairs<'a>(
    volume: &'a super::writer::FrozenVolume,
    column: usize,
    failure: &'a std::cell::Cell<Option<std::io::Error>>,
) -> impl Iterator<Item = (u32, i64)> + 'a {
    let rows = volume.meta.row_count;
    let fail = move |what: &str| {
        failure.set(Some(invalid(what)));
        None
    };
    let pairs: Box<dyn Iterator<Item = (u32, i64)> + 'a> = match volume.columns.resident(column) {
        Some(data) if matches!(row_key(data, 0), RowKey::Unindexable) => {
            Box::new(std::iter::from_fn(move || fail("column is not indexable")))
        }
        Some(data) => Box::new(
            (0..rows)
                .map(move |i| (i, row_key(data, i)))
                .take_while(|(_, key)| !matches!(key, RowKey::Short))
                .filter_map(|(i, key)| match key {
                    RowKey::Key(key) => Some((i as u32, key)),
                    _ => None,
                }),
        ),
        None => match volume.columns.compressed_store() {
            None => Box::new(std::iter::from_fn(move || {
                fail("column data is not loaded")
            })),
            Some(store) => Box::new(GroupPairs {
                store,
                column,
                rows,
                group_size: store.group_size().max(1),
                current: None,
                next: 0,
                failure,
                reads: Default::default(),
            }),
        },
    };
    Bounded { pairs, rows }
}

/// The pairs of a column still in its compressed form, holding one
/// decoded group at a time
struct GroupPairs<'a> {
    store: &'a super::writer::CompressedBlockStore,
    column: usize,
    rows: usize,
    group_size: usize,
    current: Option<(usize, Arc<super::column::ColumnData>)>,
    next: usize,
    failure: &'a std::cell::Cell<Option<std::io::Error>>,
    reads: super::writer::ScanReads,
}

impl Iterator for GroupPairs<'_> {
    type Item = (u32, i64);

    fn next(&mut self) -> Option<Self::Item> {
        while self.next < self.rows {
            let group = self.next / self.group_size;
            if self.current.as_ref().is_none_or(|(g, _)| *g != group) {
                // The group done with goes before the next is decoded, so
                // one group's decode is what the input holds at most
                self.current = None;
                match self
                    .store
                    .group_column_in(self.column, group, &mut self.reads)
                {
                    Ok(decoded) => self.current = Some((group, decoded)),
                    Err(error) => {
                        self.failure.set(Some(error));
                        self.next = self.rows;
                        return None;
                    }
                }
            }
            let position = self.next;
            self.next += 1;
            let decoded = &self.current.as_ref()?.1;
            let i = position - group * self.group_size;
            let error = match row_key(decoded, i) {
                RowKey::Key(key) => return Some((position as u32, key)),
                RowKey::Absent => continue,
                RowKey::Short => "row group shorter than its rows",
                RowKey::Unindexable => "column is not indexable",
            };
            self.failure.set(Some(invalid(error)));
            self.next = self.rows;
            return None;
        }
        self.current = None;
        None
    }
}

/// How one cell went into a key
enum Cell {
    Pushed,
    Null,
    /// A TEXT longer than the key can still take, not pushed
    TooLong,
    /// A column no key holds, or a row past its group
    Failed(&'static str),
}

fn push_cell(data: &super::column::ColumnData, i: usize, out: &mut Vec<u8>) -> Cell {
    use super::column::ColumnData;
    use super::side_index::{push_bool, push_f64, push_i64, push_text};
    let short = Cell::Failed("row group shorter than its rows");
    match data {
        ColumnData::Int64 { values, nulls } | ColumnData::TimestampWords { values, nulls } => {
            match (nulls.get(i), values.get(i)) {
                (Some(true), _) => Cell::Null,
                (_, Some(&v)) => {
                    push_i64(out, v);
                    Cell::Pushed
                }
                _ => short,
            }
        }
        ColumnData::Float64 { values, nulls } => match (nulls.get(i), values.get(i)) {
            (Some(true), _) => Cell::Null,
            (_, Some(&f)) => {
                push_f64(out, f);
                Cell::Pushed
            }
            _ => short,
        },
        ColumnData::Boolean { values, nulls } => match (nulls.get(i), values.get(i)) {
            (Some(true), _) => Cell::Null,
            (_, Some(&b)) => {
                push_bool(out, b);
                Cell::Pushed
            }
            _ => short,
        },
        ColumnData::Dictionary {
            ids,
            dictionary,
            nulls,
        } => match (nulls.get(i), ids.get(i)) {
            (Some(true), _) => Cell::Null,
            (_, Some(&id)) => match dictionary.get(id as usize) {
                // Its tag and terminator take three bytes beside the text
                Some(text) if out.len() + 3 + text.len() > MAX_BYTE_KEY => Cell::TooLong,
                Some(text) => {
                    push_text(out, text.as_bytes());
                    Cell::Pushed
                }
                None => Cell::Failed("dictionary id out of range"),
            },
            _ => short,
        },
        _ => Cell::Failed("column is not indexable"),
    }
}

/// The ordered-bytes keys of a volume's rows over `columns`: decoded
/// columns are read in place, the rest one row group of each at a time. A
/// single-column key leaves NULL rows out; a composite keeps them, the NULL
/// component marked. A decode or type error ends the keys into `failure`
pub(super) struct VolumeKeys<'a> {
    pub(super) volume: &'a super::writer::FrozenVolume,
    pub(super) columns: Vec<usize>,
    pub(super) groups: Vec<Option<(usize, Arc<super::column::ColumnData>)>>,
    pub(super) rows: usize,
    pub(super) next: usize,
    pub(super) failure: &'a std::cell::Cell<Option<std::io::Error>>,
    pub(super) reads: super::writer::ScanReads,
}

impl VolumeKeys<'_> {
    fn fail(&mut self, error: std::io::Error) -> Option<NextKey> {
        self.failure.set(Some(error));
        self.next = self.rows;
        None
    }
}

impl KeySource for VolumeKeys<'_> {
    fn next_key(&mut self, out: &mut Vec<u8>) -> Option<NextKey> {
        let single = self.columns.len() == 1;
        'rows: while self.next < self.rows {
            let row = self.next;
            self.next += 1;
            out.clear();
            for c in 0..self.columns.len() {
                let column = self.columns[c];
                let cell = if let Some(data) = self.volume.columns.resident(column) {
                    push_cell(data, row, out)
                } else {
                    let Some(store) = self.volume.columns.compressed_store() else {
                        return self.fail(invalid("column data is not loaded"));
                    };
                    let size = store.group_size().max(1);
                    let group = row / size;
                    if self.groups[c].as_ref().is_none_or(|(g, _)| *g != group) {
                        // The group done with goes before the next is decoded
                        self.groups[c] = None;
                        match store.group_column_in(column, group, &mut self.reads) {
                            Ok(decoded) => self.groups[c] = Some((group, decoded)),
                            Err(error) => return self.fail(error),
                        }
                    }
                    let (_, data) = self.groups[c].as_ref()?;
                    push_cell(data, row - group * size, out)
                };
                match cell {
                    Cell::Pushed => {}
                    Cell::Null if single => continue 'rows,
                    Cell::Null => super::side_index::push_null(out),
                    Cell::TooLong => return Some(NextKey::TooLong),
                    Cell::Failed(what) => return self.fail(invalid(what)),
                }
                if out.len() > MAX_BYTE_KEY {
                    return Some(NextKey::TooLong);
                }
            }
            return Some(NextKey::Row(row as u32));
        }
        for group in &mut self.groups {
            *group = None;
        }
        None
    }
}

/// What decoding one row group of `column` allocates at most, beyond the
/// build's own workspace: the compressed block read, its decompressed
/// bytes and the decoded column, one group at a time. Nothing for a
/// column already decoded.
pub(super) fn decode_allowance(volume: &super::writer::FrozenVolume, column: usize) -> usize {
    if volume.columns.resident(column).is_some() {
        return 0;
    }
    let Some(store) = volume.columns.compressed_store() else {
        return 0;
    };
    let decompressed = store
        .decompressed_lens()
        .get(column)
        .and_then(|groups| groups.iter().max().copied())
        .unwrap_or(0);
    // The compressed block is at most the LZ4 bound of its bytes
    let compressed = decompressed + decompressed / 255 + 16;
    compressed
        + decompressed
        + store.group_size() * (std::mem::size_of::<i64>() + std::mem::size_of::<bool>())
}

/// An iterator with the volume's row count as its upper size bound, so a
/// build reserves the page metadata it needs rather than a quarter of its
/// workspace
struct Bounded<'a> {
    pairs: Box<dyn Iterator<Item = (u32, i64)> + 'a>,
    rows: usize,
}

impl Iterator for Bounded<'_> {
    type Item = (u32, i64);
    fn next(&mut self) -> Option<Self::Item> {
        self.pairs.next()
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        (0, Some(self.rows))
    }
}

/// Builds the side file of the volume at `volume_path` for the entries
/// `identities` names, and opens it. The build's workspace and the decode of its input are
/// admitted together against the builds budget. `Ok(None)` leaves the
/// volume uncovered: no identities, an admission the budget refused
/// (counted by the ledger), or a side file that could not be written or
/// read back (counted in `BUILDS_FAILED`); each is logged and leaves no
/// file. An error reading the volume itself is the caller's failure, not
/// the side file's, and comes back as `Err`.
pub fn build_side_for(
    volume: &super::writer::FrozenVolume,
    volume_path: &Path,
    file_id: u64,
    identities: &[SideTarget],
) -> std::io::Result<Option<Arc<IndexFile>>> {
    match stage_side_for(volume, volume_path, file_id, identities, None, None)? {
        SideBuild::Built(staged) => match staged.publish(&side_path(volume_path), file_id) {
            Ok(side) => Ok(Some(side)),
            Err(error) => {
                BUILDS_FAILED.fetch_add(1, Ordering::Relaxed);
                eprintln!(
                    "Warning: side index {:?} unreadable after its build: {error}",
                    side_path(volume_path)
                );
                retire_side_of(volume_path);
                Ok(None)
            }
        },
        SideBuild::Refused | SideBuild::Failed => Ok(None),
    }
}

/// What a build came to: the staged file, or the budget's refusal, or a
/// failure that was logged and counted
pub enum SideBuild {
    Built(StagedSide),
    Refused,
    Failed,
}

/// A side file built and checked but not yet at its volume's path: it
/// lives in its build directory beside the volume until `publish` renames
/// it over the path, and goes with the directory when dropped before
pub struct StagedSide {
    temps: TempFiles,
    file_id: u64,
    generation: u64,
}

impl StagedSide {
    /// The generation the staged file carries: its name once published
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Follows the volume's directory to where it is now: a table rename
    /// moved the build directory along, and every later step, a discard
    /// included, must find it there
    pub fn relocate(&mut self, volume_path: &Path) {
        if self.temps.build_dir.exists() {
            return;
        }
        if let (Some(dir), Some(name)) = (volume_path.parent(), self.temps.build_dir.file_name()) {
            let moved = dir.join(name);
            if moved.exists() {
                self.temps.build_dir = moved;
            }
        }
    }

    /// Reads the staged file, to check what it covers before it is published
    pub fn open(&self) -> std::io::Result<IndexFile> {
        IndexFile::open(&self.temps.tmp_path(), self.file_id)
    }

    /// Renames the staged file to `side`, a name of its own generation,
    /// and opens it through that path's shared handle
    pub fn publish(self, side: &Path, file_id: u64) -> std::io::Result<Arc<IndexFile>> {
        let built = self.temps.tmp_path();
        std::fs::rename(&built, side)?;
        let mut temps = self.temps;
        temps.finished_at();
        drop(temps);
        let handle = VolumeFile::shared(side);
        IndexFile::open_through(&handle, file_id).map(Arc::new)
    }
}

/// Builds the side file of `volume` beside it, staged: admitted through the
/// builds budget as the seal's build is, and when `cap` is given, sized to
/// fit under it (a backfill takes at most its share of the budget, and a
/// build that does not fit even at its least is refused). An entry the
/// `earlier` file holds, in any version, is copied from it, not built
pub fn stage_side_for(
    volume: &super::writer::FrozenVolume,
    volume_path: &Path,
    file_id: u64,
    identities: &[SideTarget],
    cap: Option<usize>,
    earlier: Option<&IndexFile>,
) -> std::io::Result<SideBuild> {
    if identities.is_empty() {
        return Ok(SideBuild::Refused);
    }
    let side = side_path(volume_path);
    let held = |target: &SideTarget| earlier.filter(|earlier| earlier.records(target));
    let copies: Vec<(&IndexFile, &SideTarget)> = identities
        .iter()
        .filter_map(|target| Some((held(target)?, target)))
        .collect();
    let copy_bytes = match copies.is_empty() {
        true => 0,
        false => {
            PAGE_BYTES
                + copies
                    .iter()
                    .filter_map(|&(earlier, target)| {
                        Some(copied_bytes(
                            earlier.directory().entry(target.identity)?,
                            target,
                        ))
                    })
                    .sum::<usize>()
        }
    };
    let identities: Vec<&SideTarget> = identities.iter().filter(|t| held(t).is_none()).collect();
    // Entries are built one after another; an ordered-bytes entry decodes
    // a group of each of its columns at once
    let input = identities
        .iter()
        .map(|target| {
            target
                .components
                .iter()
                .map(|&(column, _)| decode_allowance(volume, column))
                .sum::<usize>()
        })
        .max()
        .unwrap_or(0);
    let byte_entries = identities
        .iter()
        .filter(|t| t.kind == KeyKind::OrderedBytes)
        .count();
    let entries = (identities.len() - byte_entries, byte_entries);
    let mut workspace = workspace_for(volume.meta.row_count, entries, input) + copy_bytes;
    if let Some(cap) = cap {
        let least = least_workspace(volume.meta.row_count, entries) + copy_bytes;
        if input + least > cap {
            INDEX_BUILDS.count_refused();
            return Ok(SideBuild::Refused);
        }
        workspace = workspace.min(cap - input).max(least);
    }
    let Some(_input_admitted) = INDEX_BUILDS.try_charge(input) else {
        eprintln!(
            "Warning: side index {:?} not built: the budget refused its input's decode",
            side
        );
        return Ok(SideBuild::Refused);
    };
    let failure = std::cell::Cell::new(None);
    let columns = identities
        .iter()
        .filter(|target| target.kind == KeyKind::OrderedI64)
        .filter_map(|target| {
            let &[(column, domain)] = target.components.as_slice() else {
                return None;
            };
            Some(ColumnInput {
                column: column as u32,
                identity: target.identity,
                domain,
                pairs: Box::new(volume_pairs(volume, column, &failure)),
            })
        })
        .collect();
    let bytes = identities
        .iter()
        .filter(|target| target.kind == KeyKind::OrderedBytes)
        .map(|target| BytesInput {
            identity: target.identity,
            components: target
                .components
                .iter()
                .map(|&(column, domain)| (column as u32, domain))
                .collect(),
            keys: Box::new(VolumeKeys {
                volume,
                columns: target.components.iter().map(|&(c, _)| c).collect(),
                groups: vec![None; target.components.len()],
                rows: volume.meta.row_count,
                next: 0,
                failure: &failure,
                reads: Default::default(),
            }),
        })
        .collect();
    let generation = next_generation();
    let built = build_side_file_staged(&side, generation, &copies, columns, bytes, workspace);
    if let Some(error) = failure.take() {
        // The volume could not be read: whatever was written goes
        return Err(error);
    }
    match built {
        Ok((_, temps)) => Ok(SideBuild::Built(StagedSide {
            temps,
            file_id,
            generation,
        })),
        Err(error) if is_refused(&error) => {
            eprintln!("Warning: side index {:?} not built: {error}", side);
            Ok(SideBuild::Refused)
        }
        Err(error) => {
            BUILDS_FAILED.fetch_add(1, Ordering::Relaxed);
            eprintln!("Warning: side index {:?} failed: {error}", side);
            Ok(SideBuild::Failed)
        }
    }
}

fn retire_file(side: &Path) {
    match VolumeFile::retire_path(side) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => eprintln!("Warning: side index {:?} not retired: {error}", side),
    }
}

/// Retires the side files beside `volume_path`, of every generation: each
/// goes once its last holder lets go. A loop over a table's volumes reads
/// the directory once through `SideFiles` instead
pub fn retire_side_of(volume_path: &Path) {
    if let Some(dir) = volume_path.parent() {
        SideFiles::in_dir(dir).retire_for(volume_path);
    }
}

/// Whether `built` may take the place of `before`: it records every entry
/// of `wanted` that `before` records, and one at least that it does not,
/// or it is of a newer format than `before`
pub fn advances(built: &IndexFile, before: Option<&IndexFile>, wanted: &[SideTarget]) -> bool {
    // A file of an earlier format gives way to the current one: the format is the gain
    let mut gained = before.is_some_and(|before| before.version() < built.version());
    for target in wanted {
        let had = before.is_some_and(|before| before.records(target));
        let has = built.records(target);
        if had && !has {
            return false;
        }
        gained |= has && !had;
    }
    gained
}

/// Whether any entry of `side` still stands for an index the catalog has
/// now, `current` being the entries it builds
pub fn still_covers(side: &IndexFile, current: &[SideTarget]) -> bool {
    current.iter().any(|target| side.records(target))
}

/// Whether `side` records every entry in `wanted`, built or found
/// unsupported: what a backfill asks of a volume's file before leaving it
/// alone
pub fn covers_all(side: &IndexFile, wanted: &[SideTarget]) -> bool {
    wanted.iter().all(|target| side.records(target))
}

/// Whether `side` still serves `wanted` in the current format: it records
/// every entry in `wanted`, and it is of the version the engine writes
/// now. What a backfill asks of a volume's file before leaving it alone:
/// a file of an earlier format is read as it was written, and the query
/// path loses what the newer format added to it
pub fn serves_all(side: &IndexFile, wanted: &[SideTarget]) -> bool {
    side.version() == VERSION && covers_all(side, wanted)
}

/// Discards a side file built for a volume whose index definitions
/// changed before it was published: the volume is uncovered
pub fn discard_side(side: Arc<IndexFile>) {
    SIDES_DISCARDED.fetch_add(1, Ordering::Relaxed);
    side.handle().retire();
    drop(side);
}
