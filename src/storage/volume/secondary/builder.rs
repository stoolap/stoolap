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

use std::collections::VecDeque;
use std::io::{BufRead, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use super::directory::{
    copied_bytes, BytePageMeta, BytePages, ColumnDirectory, Directory, KeyPageMeta, PosPageMeta,
};
use super::pages::INDEX_BUILDS;
use super::reader::IndexFile;
use super::side_index::{Domain, KeyKind, Outcome, SideTarget};
use super::{
    invalid, refused, BYTE_KEY_OVERHEAD, FOOTER_LEN, HEADER_LEN, HEAVY_SLOTS, KEYS_PER_PAGE,
    KEY_BUFFER_BYTES, MAGIC, PAGE_BYTES, PAGE_OVERHEAD, POSITIONS_PER_PAGE, SCAN_SHARE, VERSION,
};

// =============================================================================
// Building
// =============================================================================

/// What a build did, for the measurements.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct BuildReport {
    pub keys: u64,
    pub positions: u64,
    pub key_pages: usize,
    pub pos_pages: usize,
    pub file_bytes: u64,
    /// Sorted runs spilled to disk because the pairs exceeded the workspace
    pub runs_spilled: usize,
    /// Merges of runs into runs, before the merge into pages
    pub merge_passes: usize,
    /// The most runs merged at once
    pub max_fan_in: usize,
    /// The most run files alive at once
    pub max_live_runs: usize,
    /// The most bytes this build held at once in its own ledger
    pub workspace_peak: usize,
    pub build_ns: u64,
}

/// A column to index: its physical index and its `(position, key)` pairs,
/// null rows left out, in any order. An iterator without an upper size
/// bound is accepted, with a quarter of the remaining workspace kept for
/// its page metadata; a column whose metadata outgrows that fails the
/// build, and a hint avoids the failure.
pub struct ColumnInput<'a> {
    pub column: u32,
    /// The identity of the index definition the column is built for
    pub identity: u64,
    /// The domain the pairs' keys are encoded in
    pub domain: Domain,
    pub pairs: Box<dyn Iterator<Item = (u32, i64)> + 'a>,
}

const PAIR_BYTES: usize = std::mem::size_of::<(i64, u32)>();
/// Each merge input reads through a buffer of this size
pub const MERGE_READ_BYTES: usize = 16 * 1024;
/// Runs merged at once at most, whatever the workspace: a ceiling on open
/// descriptors
pub const MAX_FAN_IN: usize = 32;
const MIN_FAN_IN: usize = 2;
const MIN_RUN_PAIRS: usize = 1024;
/// The output buffer of the side file and of a spilled run
const OUT_BUFFER_BYTES: usize = 64 * 1024;
/// What the page writer holds whatever the input: a key page, a position
/// page and the encoded body of the page being written
const WRITER_BYTES: usize = KEYS_PER_PAGE * std::mem::size_of::<(i64, u64)>()
    + POSITIONS_PER_PAGE * std::mem::size_of::<u32>()
    + PAGE_BYTES;
/// One entry of the merge heap
const MERGE_HEAP_ENTRY: usize = std::mem::size_of::<std::cmp::Reverse<((i64, u32), usize)>>();
/// What one merge input costs beside its read buffer: its reader, its heap
/// entry and its path
const MERGE_INPUT_BYTES: usize = std::mem::size_of::<RunReader>()
    + MERGE_HEAP_ENTRY
    + std::mem::size_of::<PathBuf>()
    + RUN_NAME_BYTES;
/// A run's path fits this
const RUN_NAME_BYTES: usize = 256;
/// The least workspace a build accepts: the writer's buffers, the output
/// buffer, the buffer of a run being spilled or merged into, two merge
/// inputs with their read buffers, and a run of `MIN_RUN_PAIRS`; the page
/// metadata an input needs comes on top and is checked per input
pub const MIN_WORKSPACE_BYTES: usize = WRITER_BYTES
    + 2 * OUT_BUFFER_BYTES
    + MIN_FAN_IN * (MERGE_READ_BYTES + MERGE_INPUT_BYTES)
    + MIN_RUN_PAIRS * PAIR_BYTES
    + COLUMN_SLOT_BYTES;

/// What one input column costs the build beside its pages: its directory
/// entry and the charge of its page metadata; the minimum covers one, and
/// every further column adds its own
pub const COLUMN_SLOT_BYTES: usize =
    std::mem::size_of::<ColumnDirectory>() + std::mem::size_of::<Charge<'static>>();

/// The page metadata `rows` rows produce at most, at the doubling
/// capacities the writer's vectors grow by
pub fn metadata_allowance(rows: usize) -> usize {
    let key_pages = rows
        .div_ceil(KEYS_PER_PAGE)
        .max(1)
        .next_power_of_two()
        .max(4);
    let pos_pages = rows
        .div_ceil(POSITIONS_PER_PAGE)
        .max(1)
        .next_power_of_two()
        .max(4);
    key_pages * std::mem::size_of::<KeyPageMeta>() + pos_pages * std::mem::size_of::<PosPageMeta>()
}

fn workspace_exceeded(what: &str, bytes: usize, used: usize, workspace: usize) -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        format!(
            "side index build: {bytes} bytes for {what} would take the build to {} bytes, over its workspace of {workspace}",
            used + bytes
        ),
    )
}

/// The build's own ledger over its workspace: every byte the build holds
/// is taken here before it is allocated, and a take the workspace cannot
/// hold fails the build. The workspace itself is admitted whole to the
/// builds ledger before the build starts.
struct Budget {
    workspace: usize,
    used: std::cell::Cell<usize>,
    peak: std::cell::Cell<usize>,
}

impl Budget {
    fn new(workspace: usize) -> Self {
        Self {
            workspace,
            used: std::cell::Cell::new(0),
            peak: std::cell::Cell::new(0),
        }
    }

    fn left(&self) -> usize {
        self.workspace - self.used.get()
    }

    fn take(&self, bytes: usize, what: &str) -> std::io::Result<Charge<'_>> {
        let used = self.used.get();
        if used + bytes > self.workspace {
            return Err(workspace_exceeded(what, bytes, used, self.workspace));
        }
        self.used.set(used + bytes);
        self.peak.set(self.peak.get().max(used + bytes));
        Ok(Charge {
            bytes,
            budget: self,
        })
    }
}

/// Bytes taken from a build's budget, given back on drop.
struct Charge<'b> {
    bytes: usize,
    budget: &'b Budget,
}

impl Charge<'_> {
    fn grow(&mut self, more: usize, what: &str) -> std::io::Result<()> {
        let used = self.budget.used.get();
        if used + more > self.budget.workspace {
            return Err(workspace_exceeded(what, more, used, self.budget.workspace));
        }
        self.budget.used.set(used + more);
        self.budget
            .peak
            .set(self.budget.peak.get().max(used + more));
        self.bytes += more;
        Ok(())
    }
}

impl Drop for Charge<'_> {
    fn drop(&mut self) {
        self.budget
            .used
            .set(self.budget.used.get().saturating_sub(self.bytes));
    }
}

/// A build's own directory beside its target, `<name>.build-<pid>-<generation>`
/// (`<name>.build-<generation>` on WASI), created by the build and refused
/// if it already exists, so that every file in it is the build's: the
/// temporary output and the runs. On a failure the directory goes with
/// everything in it; on success the output is renamed out of it and the
/// empty directory is removed. Nothing outside it is ever touched, and a
/// relative target without a parent builds beside itself in the current
/// directory.
pub(super) struct TempFiles {
    pub(super) build_dir: PathBuf,
    keep: bool,
}

impl TempFiles {
    fn new(path: &Path, generation: u64) -> std::io::Result<Self> {
        let dir = match path.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
            _ => PathBuf::from("."),
        };
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| invalid("side file path has no name"))?;
        // std::process::id() panics on WASI, where the clock-based generation
        // alone names the directory: an instance has no second process
        #[cfg(not(target_os = "wasi"))]
        let build_dir = dir.join(format!(
            "{name}.build-{}-{generation:x}",
            std::process::id()
        ));
        #[cfg(target_os = "wasi")]
        let build_dir = dir.join(format!("{name}.build-{generation:x}"));
        std::fs::create_dir(&build_dir)?;
        Ok(Self {
            build_dir,
            keep: false,
        })
    }

    pub(super) fn tmp_path(&self) -> PathBuf {
        self.build_dir.join("out")
    }

    fn run_path(&self, column: usize, level: usize, number: usize) -> PathBuf {
        self.build_dir
            .join(format!("run{column}-L{level}-{number}"))
    }

    /// Removes the runs left of column `column`'s build
    fn remove_runs(&self, column: usize) -> std::io::Result<()> {
        let prefix = format!("run{column}-");
        for entry in std::fs::read_dir(&self.build_dir)? {
            let entry = entry?;
            if entry
                .file_name()
                .to_str()
                .is_some_and(|n| n.starts_with(&prefix))
            {
                std::fs::remove_file(entry.path())?;
            }
        }
        Ok(())
    }

    /// The output was renamed out; the directory is empty and goes
    pub(super) fn finished(mut self) {
        self.keep = true;
        let _ = std::fs::remove_dir(&self.build_dir);
    }

    /// The same, for a directory a holder keeps
    pub(super) fn finished_at(&mut self) {
        self.keep = true;
        let _ = std::fs::remove_dir(&self.build_dir);
    }
}

impl Drop for TempFiles {
    fn drop(&mut self) {
        if !self.keep {
            let _ = std::fs::remove_dir_all(&self.build_dir);
        }
    }
}

/// The sorted runs of one column on disk: at most `fan_in - 1` queued at
/// each level, a level's runs merged into one run of the next level as
/// soon as there are `fan_in` of them, so the files alive and the names
/// held are bounded by the fan-in and the levels, not by the input. A run
/// is named by its level and a number the level hands out in order.
struct Runs<'t> {
    temps: &'t TempFiles,
    column: usize,
    fan_in: usize,
    /// The runs hold i64 pairs or ordered-bytes records
    kind: KeyKind,
    levels: Vec<Level>,
    live: usize,
}

#[derive(Default)]
struct Level {
    /// The number the level's next run takes
    next: usize,
    /// The runs of the level not yet merged, oldest first
    queued: VecDeque<usize>,
}

impl<'t> Runs<'t> {
    fn new(temps: &'t TempFiles, column: usize, fan_in: usize, kind: KeyKind) -> Self {
        Self {
            temps,
            column,
            fan_in,
            kind,
            levels: Vec::new(),
            live: 0,
        }
    }

    fn path(&self, level: usize, number: usize) -> PathBuf {
        self.temps.run_path(self.column, level, number)
    }

    /// The path the next run of `level` takes; `added` records it once
    /// it is written
    fn next_path(&mut self, level: usize) -> PathBuf {
        if self.levels.len() <= level {
            self.levels.resize_with(level + 1, Level::default);
        }
        self.path(level, self.levels[level].next)
    }

    /// The run at `next_path(level)` was written; merges the level
    /// upward while it is full.
    fn added(
        &mut self,
        level: usize,
        budget: &Budget,
        report: &mut BuildReport,
    ) -> std::io::Result<()> {
        let mut level = level;
        loop {
            let number = self.levels[level].next;
            self.levels[level].next += 1;
            self.levels[level].queued.push_back(number);
            self.live += 1;
            report.max_live_runs = report.max_live_runs.max(self.live);
            if self.levels[level].queued.len() < self.fan_in {
                return Ok(());
            }
            let inputs: Vec<PathBuf> = self.levels[level]
                .queued
                .iter()
                .map(|&n| self.path(level, n))
                .collect();
            let target = self.next_path(level + 1);
            self.merge_into(&inputs, &target, budget, report)?;
            self.levels[level].queued.clear();
            self.live -= inputs.len();
            level += 1;
        }
    }

    fn merge_into(
        &mut self,
        inputs: &[PathBuf],
        target: &Path,
        budget: &Budget,
        report: &mut BuildReport,
    ) -> std::io::Result<()> {
        let names = budget.take(
            inputs.iter().map(|p| p.capacity()).sum::<usize>() + std::mem::size_of_val(inputs),
            "run names",
        )?;
        let sink_buffer = budget.take(OUT_BUFFER_BYTES, "merge output buffer")?;
        match self.kind {
            KeyKind::OrderedI64 => {
                let mut sink = RunSink::create(target)?;
                merge_runs(inputs, budget, report, |key, pos| sink.push(key, pos))?;
                sink.finish()?;
            }
            KeyKind::OrderedBytes => {
                let mut sink =
                    BufWriter::with_capacity(OUT_BUFFER_BYTES, std::fs::File::create(target)?);
                merge_byte_runs(inputs, budget, report, |key, pos| {
                    sink.write_all(&(key.len() as u16).to_le_bytes())?;
                    sink.write_all(key)?;
                    sink.write_all(&pos.to_le_bytes())
                })?;
                sink.flush()?;
            }
        }
        drop(sink_buffer);
        drop(names);
        for input in inputs {
            std::fs::remove_file(input)?;
        }
        report.merge_passes += 1;
        Ok(())
    }

    /// Every run alive as `(level, number)`, oldest level first
    fn all(&self) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for (level, l) in self.levels.iter().enumerate() {
            for &n in &l.queued {
                out.push((level, n));
            }
        }
        out
    }

    /// Merges runs together until at most `fan_in` are left, and returns
    /// their paths
    fn settle(
        &mut self,
        budget: &Budget,
        report: &mut BuildReport,
    ) -> std::io::Result<Vec<PathBuf>> {
        loop {
            let all = self.all();
            if all.len() <= self.fan_in {
                return Ok(all.iter().map(|&(l, n)| self.path(l, n)).collect());
            }
            // The oldest `fan_in` runs go into a new run at the top level
            let taken: Vec<(usize, usize)> = all.into_iter().take(self.fan_in).collect();
            let inputs: Vec<PathBuf> = taken.iter().map(|&(l, n)| self.path(l, n)).collect();
            let top = self.levels.len();
            let target = self.next_path(top);
            self.merge_into(&inputs, &target, budget, report)?;
            for (l, n) in taken {
                self.levels[l].queued.retain(|&q| q != n);
            }
            self.live -= inputs.len();
            self.added(top, budget, report)?;
        }
    }
}

/// Writes the side file at `path` for `columns`, under `workspace_bytes`
/// of memory for everything the build holds at once: the sort run, the
/// page writer, the output buffer, the spilled runs' names, merge readers
/// and heap, and the page metadata of every column built so far. Pairs
/// are sorted in runs that fit, runs are spilled next to the file and
/// merged upward as they accumulate, in a fan-in the workspace and a
/// descriptor ceiling bound. Written whole to a temporary file and renamed
/// into place, with its generation in the header; a failure at any step
/// removes the files the build created and keeps what was published. The
/// workspace is admitted whole to the builds ledger first, and a build
/// the ledger refuses (`is_refused`) creates nothing.
pub fn build_side_file(
    path: &Path,
    generation: u64,
    columns: Vec<ColumnInput<'_>>,
    workspace_bytes: usize,
) -> std::io::Result<BuildReport> {
    build_side_file_with(path, generation, columns, Vec::new(), workspace_bytes)
}

/// `build_side_file` with ordered-bytes entries after the i64 ones
pub fn build_side_file_with(
    path: &Path,
    generation: u64,
    columns: Vec<ColumnInput<'_>>,
    bytes: Vec<BytesInput<'_>>,
    workspace_bytes: usize,
) -> std::io::Result<BuildReport> {
    let (report, temps) =
        build_side_file_staged(path, generation, &[], columns, bytes, workspace_bytes)?;
    std::fs::rename(temps.tmp_path(), path)?;
    temps.finished();
    Ok(report)
}

/// `build_side_file` up to the rename: the output stays in its build
/// directory beside `path`, to be published by the caller or dropped. The
/// entries in `copies` are copied from an earlier file before any is built
pub(super) fn build_side_file_staged(
    path: &Path,
    generation: u64,
    copies: &[(&IndexFile, &SideTarget)],
    columns: Vec<ColumnInput<'_>>,
    bytes: Vec<BytesInput<'_>>,
    workspace_bytes: usize,
) -> std::io::Result<(BuildReport, TempFiles)> {
    if workspace_bytes < MIN_WORKSPACE_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "side index build needs at least {MIN_WORKSPACE_BYTES} bytes of workspace, {workspace_bytes} given"
            ),
        ));
    }
    let _admitted = INDEX_BUILDS
        .try_charge(workspace_bytes)
        .ok_or_else(|| refused("a build workspace"))?;
    let started = crate::common::time_compat::Instant::now();
    let budget = Budget::new(workspace_bytes);
    let mut report = BuildReport::default();
    // The output buffer and the writer's page buffers live for the build,
    // and so do the directory's columns and their metadata charges, one
    // slot per input column, taken before either vector is allocated
    let fixed = budget.take(OUT_BUFFER_BYTES + WRITER_BYTES, "output and page buffers")?;
    let entries = copies.len() + columns.len() + bytes.len();
    let per_column = budget.take(entries * COLUMN_SLOT_BYTES, "the directory's columns")?;
    let temps = TempFiles::new(path, generation)?;
    let tmp = temps.tmp_path();
    let temps = temps;
    let mut out = BufWriter::with_capacity(OUT_BUFFER_BYTES, std::fs::File::create(&tmp)?);
    out.write_all(&MAGIC)?;
    out.write_all(&VERSION.to_le_bytes())?;
    out.write_all(&generation.to_le_bytes())?;
    let mut offset = HEADER_LEN;
    let mut directory = Directory {
        generation,
        version: VERSION,
        columns: Vec::with_capacity(entries),
    };
    // The reservations of the columns' page metadata, kept while the
    // directory is
    let mut meta_charges: Vec<Charge<'_>> = Vec::with_capacity(entries);
    let first_byte_slot = columns.len();
    // An entry the workspace cannot hold is left out, its bytes written
    // over, and the next pass builds it; the first such refusal is the
    // build's when no entry is built
    let mut refusal = None;
    let mut rewound = false;
    if !copies.is_empty() {
        let buffer = budget.take(PAGE_BYTES, "a page copy buffer")?;
        let mut buf = Vec::with_capacity(PAGE_BYTES);
        for (k, &(earlier, target)) in copies.iter().enumerate() {
            let copied = earlier
                .directory()
                .entry(target.identity)
                .ok_or_else(|| invalid("index has no entry"))
                .and_then(|source| {
                    budget.take(copied_bytes(source, target), "copied page metadata")
                })
                .and_then(|metas| {
                    let (entry, next) = earlier.copy_entry(target, &mut out, offset, &mut buf)?;
                    Ok((entry, next, metas))
                });
            match copied {
                Ok((entry, next_offset, metas)) => {
                    meta_charges.push(metas);
                    directory.columns.push(entry);
                    offset = next_offset;
                }
                Err(error) if entry_refused(&error) => {
                    leave_out(&mut out, offset, &temps, entries + k)?;
                    rewound = true;
                    refusal.get_or_insert(error);
                }
                Err(error) => return Err(error),
            }
        }
        drop(buf);
        drop(buffer);
    }
    for (ci, input) in columns.into_iter().enumerate() {
        match build_i64_entry(&mut out, offset, input, &temps, ci, &budget, &mut report) {
            Ok((column_dir, next_offset, metas)) => {
                meta_charges.push(metas);
                directory.columns.push(column_dir);
                offset = next_offset;
            }
            Err(error) if entry_refused(&error) => {
                leave_out(&mut out, offset, &temps, ci)?;
                rewound = true;
                refusal.get_or_insert(error);
            }
            Err(error) => return Err(error),
        }
    }
    for (bi, input) in bytes.into_iter().enumerate() {
        let slot = first_byte_slot + bi;
        match build_byte_entry(&mut out, offset, input, &temps, slot, &budget, &mut report) {
            Ok((entry, next_offset, metas)) => {
                meta_charges.push(metas);
                directory.columns.push(entry);
                offset = next_offset;
            }
            Err(error) if entry_refused(&error) => {
                leave_out(&mut out, offset, &temps, slot)?;
                rewound = true;
                refusal.get_or_insert(error);
            }
            Err(error) => return Err(error),
        }
    }
    if let (true, Some(error)) = (directory.columns.is_empty(), refusal) {
        return Err(error);
    }
    for entry in &directory.columns {
        report.keys += entry.n_keys;
        report.positions += entry.n_positions;
        report.key_pages += entry.key_pages.len() + entry.bytes.len();
        report.pos_pages += entry.pos_pages.len();
    }
    let dir_len = directory.encoded_len();
    let dir_charge = budget.take(dir_len, "the encoded directory")?;
    let mut dir = Vec::with_capacity(dir_len);
    directory.encode_into(&mut dir);
    out.write_all(&dir)?;
    out.write_all(&offset.to_le_bytes())?;
    out.write_all(&(dir.len() as u32).to_le_bytes())?;
    out.write_all(&crc32fast::hash(&dir).to_le_bytes())?;
    out.write_all(&MAGIC)?;
    out.flush()?;
    {
        let file = out.into_inner().map_err(|e| e.into_error())?;
        if rewound {
            file.set_len(offset + dir_len as u64 + FOOTER_LEN)?;
        }
        file.sync_all()?;
    }
    // Each owner before the charge that backs it
    drop(dir);
    drop(dir_charge);
    drop(directory);
    drop(meta_charges);
    drop(per_column);
    drop(fixed);
    report.file_bytes = offset + dir_len as u64 + FOOTER_LEN;
    report.workspace_peak = budget.peak.get();
    report.build_ns = started.elapsed().as_nanos() as u64;
    Ok((report, temps))
}

/// Whether an entry's build was stopped by what the workspace or a budget
/// could give it, not by the volume or the disk
fn entry_refused(error: &std::io::Error) -> bool {
    matches!(
        error.kind(),
        std::io::ErrorKind::InvalidInput | std::io::ErrorKind::WouldBlock
    )
}

/// Leaves a refused entry out: the output goes back to where it began, so
/// the next entry writes over its bytes, and its runs go
fn leave_out(
    out: &mut BufWriter<std::fs::File>,
    offset: u64,
    temps: &TempFiles,
    slot: usize,
) -> std::io::Result<()> {
    use std::io::Seek;
    out.seek(std::io::SeekFrom::Start(offset))?;
    temps.remove_runs(slot)
}

/// Builds one ordered i64 entry into `out` at `offset` within what the
/// budget has left: pairs sorted in runs that fit, spilled and merged in a
/// fan-in the budget bounds
fn build_i64_entry<'b>(
    out: &mut BufWriter<std::fs::File>,
    offset: u64,
    input: ColumnInput<'_>,
    temps: &TempFiles,
    ci: usize,
    budget: &'b Budget,
    report: &mut BuildReport,
) -> std::io::Result<(ColumnDirectory, u64, Charge<'b>)> {
    let workspace_bytes = budget.workspace;
    // What this column may spend: the workspace less what earlier
    // columns still hold, less a merge's fixed costs, less the page
    // metadata this column will need (a quarter of the rest when the
    // input gives no bound)
    let hint = input.pairs.size_hint().1;
    let left = budget.left();
    let after_sink = left.checked_sub(OUT_BUFFER_BYTES).ok_or_else(|| {
        workspace_exceeded(
            "a merge output buffer",
            OUT_BUFFER_BYTES,
            budget.used.get(),
            workspace_bytes,
        )
    })?;
    let allowance = match hint {
        Some(rows) => metadata_allowance(rows),
        None => after_sink / 4,
    };
    let for_runs = after_sink.checked_sub(allowance).ok_or_else(|| {
        workspace_exceeded(
            "page metadata",
            allowance,
            budget.used.get(),
            workspace_bytes,
        )
    })?;
    // The sort run and a cascade merge's inputs are alive together, so
    // the merge inputs take at most half of what is left and the run
    // the rest
    let per_input = MERGE_READ_BYTES + MERGE_INPUT_BYTES;
    let fan_in = ((for_runs / 2) / per_input).clamp(MIN_FAN_IN, MAX_FAN_IN);
    let free = for_runs.saturating_sub(fan_in * per_input);
    let run_capacity = free / PAIR_BYTES;
    if run_capacity < MIN_RUN_PAIRS {
        return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!(
                    "side index build: {left} bytes of workspace left for column {} cannot hold {fan_in} merge inputs and a sort run of {MIN_RUN_PAIRS} pairs beside its page metadata of {allowance} bytes",
                    input.column
                ),
            ));
    }
    // A run holds what the workspace allows, or fewer when the input
    // says it is smaller, so a small column reserves what it needs
    let run_len = run_capacity.min(hint.unwrap_or(run_capacity).max(MIN_RUN_PAIRS));
    let run_charge = budget.take(run_len * PAIR_BYTES, "a sort run")?;
    let mut pairs: Vec<(i64, u32)> = Vec::with_capacity(run_len);
    let mut runs = Runs::new(temps, ci, fan_in, KeyKind::OrderedI64);
    for (pos, key) in input.pairs {
        if pairs.len() == run_len {
            pairs.sort_unstable();
            let run = runs.next_path(0);
            spill(&run, &pairs, budget)?;
            report.runs_spilled += 1;
            runs.added(0, budget, report)?;
            pairs.clear();
        }
        pairs.push((key, pos));
    }
    pairs.sort_unstable();
    let mut writer = PageWriter::new(out, offset, input.column, input.identity, budget);
    if runs.live == 0 {
        for &(key, pos) in &pairs {
            writer.push(key, pos)?;
        }
        drop(pairs);
        drop(run_charge);
    } else {
        let run = runs.next_path(0);
        spill(&run, &pairs, budget)?;
        report.runs_spilled += 1;
        runs.added(0, budget, report)?;
        drop(pairs);
        drop(run_charge);
        let inputs = runs.settle(budget, report)?;
        let names = budget.take(
            inputs.iter().map(|p| p.capacity()).sum::<usize>()
                + inputs.capacity() * std::mem::size_of::<PathBuf>(),
            "run names",
        )?;
        merge_runs(&inputs, budget, report, |key, pos| writer.push(key, pos))?;
        drop(names);
        for input in &inputs {
            std::fs::remove_file(input)?;
        }
    }
    let (mut column_dir, next_offset, metas) = writer.finish()?;
    column_dir.domain = Some(input.domain);
    Ok((column_dir, next_offset, metas))
}

#[cfg(test)]
thread_local! {
    /// A test fails the spill with this number (from one) on its thread
    pub(super) static FAIL_SPILL: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    pub(super) static SPILLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Ordered-bytes records a merge has emitted on this thread
    pub(super) static BYTES_MERGED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// A test has the budget refuse the build after this page is written
    pub(super) static REFUSE_PAGE: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    pub(super) static PAGES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn spill(run: &Path, pairs: &[(i64, u32)], budget: &Budget) -> std::io::Result<()> {
    let _buffer = budget.take(OUT_BUFFER_BYTES, "a spill buffer")?;
    #[cfg(test)]
    {
        let number = SPILLS.with(|s| {
            s.set(s.get() + 1);
            s.get()
        });
        if FAIL_SPILL.with(|f| f.get()) == Some(number) {
            return Err(std::io::Error::other("spill failed by the test"));
        }
    }
    let mut sink = RunSink::create(run)?;
    for &(key, pos) in pairs {
        sink.push(key, pos)?;
    }
    sink.finish()
}

/// Merges `runs` in key order into `emit`, one reader per run; the
/// readers, their buffers and the heap are taken from the budget for the
/// merge's life.
fn merge_runs(
    runs: &[PathBuf],
    budget: &Budget,
    report: &mut BuildReport,
    mut emit: impl FnMut(i64, u32) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let _inputs = budget.take(
        runs.len() * (MERGE_READ_BYTES + std::mem::size_of::<RunReader>() + MERGE_HEAP_ENTRY),
        "merge inputs",
    )?;
    report.max_fan_in = report.max_fan_in.max(runs.len());
    let mut readers: Vec<RunReader> = Vec::with_capacity(runs.len());
    for run in runs {
        readers.push(RunReader::open(run)?);
    }
    let mut heap: std::collections::BinaryHeap<std::cmp::Reverse<((i64, u32), usize)>> =
        std::collections::BinaryHeap::with_capacity(runs.len());
    for (i, reader) in readers.iter_mut().enumerate() {
        if let Some(pair) = reader.next_pair()? {
            heap.push(std::cmp::Reverse((pair, i)));
        }
    }
    while let Some(std::cmp::Reverse(((key, pos), i))) = heap.pop() {
        emit(key, pos)?;
        if let Some(pair) = readers[i].next_pair()? {
            heap.push(std::cmp::Reverse((pair, i)));
        }
    }
    Ok(())
}

/// A sorted run of ordered-bytes keys being filled: the records back to
/// back as `[len u16][key][pos u32]`, and where each starts beside the
/// eight bytes its key holds past the run's common prefix
pub(super) struct ByteRun {
    pub(super) records: Vec<u8>,
    pub(super) starts: Vec<(u64, u32)>,
}

impl ByteRun {
    pub(super) fn key_pos(&self, start: u32) -> (&[u8], u32) {
        let at = start as usize;
        let len = u16::from_le_bytes([self.records[at], self.records[at + 1]]) as usize;
        let key = &self.records[at + 2..at + 2 + len];
        let pos = &self.records[at + 2 + len..at + BYTE_KEY_OVERHEAD + len];
        (key, u32::from_le_bytes([pos[0], pos[1], pos[2], pos[3]]))
    }

    /// Orders the records by key, then position. Two keys whose eight
    /// bytes past the common prefix differ are ordered by those bytes,
    /// read big-endian with a short key padded by zeros; the rest are
    /// compared whole
    pub(super) fn sort(&mut self) {
        let mut starts = std::mem::take(&mut self.starts);
        let skip = self.common_prefix(&starts);
        for (prefix, start) in starts.iter_mut() {
            let tail = self.key_pos(*start).0.get(skip..).unwrap_or_default();
            let mut bytes = [0u8; 8];
            let n = tail.len().min(8);
            bytes[..n].copy_from_slice(&tail[..n]);
            *prefix = u64::from_be_bytes(bytes);
        }
        starts.sort_unstable_by(|a, b| {
            a.0.cmp(&b.0)
                .then_with(|| self.key_pos(a.1).cmp(&self.key_pos(b.1)))
        });
        self.starts = starts;
    }

    /// The length of the prefix every key of the run starts with
    fn common_prefix(&self, starts: &[(u64, u32)]) -> usize {
        let Some(&(_, first)) = starts.first() else {
            return 0;
        };
        let first = self.key_pos(first).0;
        let mut len = first.len();
        for &(_, start) in &starts[1..] {
            let key = self.key_pos(start).0;
            len = first[..len]
                .iter()
                .zip(key)
                .take_while(|(a, b)| a == b)
                .count();
            if len == 0 {
                break;
            }
        }
        len
    }

    fn spill(&self, run: &Path, budget: &Budget) -> std::io::Result<()> {
        let _buffer = budget.take(OUT_BUFFER_BYTES, "a spill buffer")?;
        let mut out = BufWriter::with_capacity(OUT_BUFFER_BYTES, std::fs::File::create(run)?);
        for &(_, start) in &self.starts {
            let at = start as usize;
            let len = u16::from_le_bytes([self.records[at], self.records[at + 1]]) as usize;
            out.write_all(&self.records[at..at + BYTE_KEY_OVERHEAD + len])?;
        }
        out.flush()
    }

    fn clear(&mut self) {
        self.records.clear();
        self.starts.clear();
    }
}

/// Reads one spilled ordered-bytes record into `key`, giving its position
fn next_byte_record(
    reader: &mut std::io::BufReader<std::fs::File>,
    key: &mut Vec<u8>,
) -> std::io::Result<Option<u32>> {
    if reader.fill_buf()?.is_empty() {
        return Ok(None);
    }
    let mut len = [0u8; 2];
    reader.read_exact(&mut len)?;
    key.clear();
    key.resize(u16::from_le_bytes(len) as usize, 0);
    reader.read_exact(key)?;
    let mut pos = [0u8; 4];
    reader.read_exact(&mut pos)?;
    Ok(Some(u32::from_le_bytes(pos)))
}

/// Merges spilled ordered-bytes runs in key order into `emit`; the heap's
/// key buffers are filled again in place, so the merge allocates them once
fn merge_byte_runs(
    runs: &[PathBuf],
    budget: &Budget,
    report: &mut BuildReport,
    mut emit: impl FnMut(&[u8], u32) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let _inputs = budget.take(
        runs.len() * (MERGE_READ_BYTES + PAGE_BYTES + MERGE_INPUT_BYTES),
        "merge inputs",
    )?;
    report.max_fan_in = report.max_fan_in.max(runs.len());
    let mut readers = Vec::with_capacity(runs.len());
    for run in runs {
        readers.push(std::io::BufReader::with_capacity(
            MERGE_READ_BYTES,
            std::fs::File::open(run)?,
        ));
    }
    let mut heap = std::collections::BinaryHeap::with_capacity(runs.len());
    for (i, reader) in readers.iter_mut().enumerate() {
        let mut key = Vec::with_capacity(PAGE_BYTES);
        if let Some(pos) = next_byte_record(reader, &mut key)? {
            heap.push(std::cmp::Reverse((key, pos, i)));
        }
    }
    while let Some(std::cmp::Reverse((mut key, pos, i))) = heap.pop() {
        #[cfg(test)]
        BYTES_MERGED.with(|m| m.set(m.get() + 1));
        emit(&key, pos)?;
        if let Some(pos) = next_byte_record(&mut readers[i], &mut key)? {
            heap.push(std::cmp::Reverse((key, pos, i)));
        }
    }
    Ok(())
}

/// Builds one ordered-bytes entry into `out` at `offset` within what the
/// budget has left: keys sorted in runs that fit, spilled and merged in a
/// fan-in the budget bounds. A key too long for a key page makes the index
/// unsupported for this volume: its runs go and the entry holds no keys
#[allow(clippy::too_many_arguments)]
fn build_byte_entry<'b, W: Write>(
    out: &mut W,
    offset: u64,
    mut input: BytesInput<'_>,
    temps: &TempFiles,
    slot: usize,
    budget: &'b Budget,
    report: &mut BuildReport,
) -> std::io::Result<(ColumnDirectory, u64, Charge<'b>)> {
    let left = budget.left();
    let after_sink = left.saturating_sub(OUT_BUFFER_BYTES + 3 * PAGE_BYTES);
    let for_runs = after_sink - after_sink / 4;
    let per_input = MERGE_READ_BYTES + PAGE_BYTES + MERGE_INPUT_BYTES;
    let fan_in = ((for_runs / 2) / per_input).clamp(MIN_FAN_IN, MAX_FAN_IN);
    let free = for_runs.saturating_sub(fan_in * per_input + KEY_BUFFER_BYTES);
    let start_bytes = std::mem::size_of::<(u64, u32)>();
    let starts_cap = free / 2 / start_bytes;
    let records_cap = free - free / 2;
    if records_cap < PAGE_BYTES || starts_cap < MIN_RUN_PAIRS {
        return Err(workspace_exceeded(
            "an ordered-bytes sort run",
            PAGE_BYTES,
            budget.used.get(),
            budget.workspace,
        ));
    }
    let run_charge = budget.take(
        records_cap + starts_cap * start_bytes + KEY_BUFFER_BYTES,
        "a sort run",
    )?;
    let mut run = ByteRun {
        records: Vec::with_capacity(records_cap),
        starts: Vec::with_capacity(starts_cap),
    };
    let mut key = Vec::with_capacity(KEY_BUFFER_BYTES);
    let mut runs = Runs::new(temps, slot, fan_in, KeyKind::OrderedBytes);
    let mut unsupported = false;
    while let Some(next) = input.keys.next_key(&mut key) {
        let NextKey::Row(pos) = next else {
            unsupported = true;
            break;
        };
        if run.records.len() + BYTE_KEY_OVERHEAD + key.len() > records_cap
            || run.starts.len() == starts_cap
        {
            run.sort();
            let path = runs.next_path(0);
            run.spill(&path, budget)?;
            report.runs_spilled += 1;
            runs.added(0, budget, report)?;
            run.clear();
        }
        run.starts.push((0, run.records.len() as u32));
        run.records
            .extend_from_slice(&(key.len() as u16).to_le_bytes());
        run.records.extend_from_slice(&key);
        run.records.extend_from_slice(&pos.to_le_bytes());
    }
    if unsupported {
        drop(run);
        drop(run_charge);
        for (level, number) in runs.all() {
            std::fs::remove_file(runs.path(level, number))?;
        }
        let (column, domain) = input.components[0];
        let entry = ColumnDirectory {
            column,
            identity: input.identity,
            n_keys: 0,
            n_positions: 0,
            key_pages: Vec::new(),
            pos_pages: Vec::new(),
            heavy_keys: None,
            kind: KeyKind::OrderedBytes,
            outcome: Outcome::Unsupported,
            domain: Some(domain),
            components: input.components,
            bytes: BytePages::default(),
        };
        return Ok((entry, offset, Charge { bytes: 0, budget }));
    }
    run.sort();
    let mut writer = PageWriter::for_bytes(out, offset, input.identity, input.components, budget)?;
    if runs.live == 0 {
        for &(_, start) in &run.starts {
            let (key, pos) = run.key_pos(start);
            writer.push_bytes(key, pos)?;
        }
        drop(run);
        drop(run_charge);
    } else {
        let path = runs.next_path(0);
        run.spill(&path, budget)?;
        report.runs_spilled += 1;
        runs.added(0, budget, report)?;
        drop(run);
        drop(run_charge);
        let inputs = runs.settle(budget, report)?;
        let names = budget.take(
            inputs.iter().map(|p| p.capacity()).sum::<usize>()
                + inputs.capacity() * std::mem::size_of::<PathBuf>(),
            "run names",
        )?;
        merge_byte_runs(&inputs, budget, report, |key, pos| {
            writer.push_bytes(key, pos)
        })?;
        drop(names);
        for input in &inputs {
            std::fs::remove_file(input)?;
        }
    }
    writer.finish()
}

struct RunSink {
    out: BufWriter<std::fs::File>,
}

impl RunSink {
    fn create(path: &Path) -> std::io::Result<Self> {
        Ok(Self {
            out: BufWriter::with_capacity(OUT_BUFFER_BYTES, std::fs::File::create(path)?),
        })
    }

    fn push(&mut self, key: i64, pos: u32) -> std::io::Result<()> {
        self.out.write_all(&key.to_le_bytes())?;
        self.out.write_all(&pos.to_le_bytes())
    }

    fn finish(mut self) -> std::io::Result<()> {
        self.out.flush()
    }
}

struct RunReader {
    reader: std::io::BufReader<std::fs::File>,
}

impl RunReader {
    fn open(path: &Path) -> std::io::Result<Self> {
        Ok(Self {
            reader: std::io::BufReader::with_capacity(MERGE_READ_BYTES, std::fs::File::open(path)?),
        })
    }

    fn next_pair(&mut self) -> std::io::Result<Option<(i64, u32)>> {
        if self.reader.fill_buf()?.is_empty() {
            return Ok(None);
        }
        let mut key = [0u8; 8];
        let mut pos = [0u8; 4];
        self.reader.read_exact(&mut key)?;
        self.reader.read_exact(&mut pos)?;
        Ok(Some((i64::from_le_bytes(key), u32::from_le_bytes(pos))))
    }
}

/// Streams `(key, position)` pairs in order into key and position pages.
/// Its page buffers are part of the build's fixed charge; the page
/// metadata it collects is taken from the budget as it grows.
struct PageWriter<'a, 'b, W: Write> {
    out: &'a mut W,
    offset: u64,
    column: u32,
    identity: u64,
    key_page: Vec<(i64, u64)>,
    key_page_first_key_index: u64,
    key_page_pos_start: u64,
    pos_page: Vec<u32>,
    pos_page_start: u64,
    body: Vec<u8>,
    key_pages: Vec<KeyPageMeta>,
    pos_pages: Vec<PosPageMeta>,
    metas: Charge<'b>,
    current: Option<i64>,
    n_keys: u64,
    n_positions: u64,
    /// The position index the last closed key ended at
    closed_end: u64,
    /// The keys with the most positions so far and their counts, at most
    /// `HEAVY_SLOTS`, from which the heavy keys are kept at the end
    heaviest: Vec<(i64, u64)>,
    heaviest_charge: Charge<'b>,
    /// The smallest count in `heaviest` once it is full: a key with no
    /// more is passed by without a look at the list
    lightest: u64,
    /// The key pages of an ordered-bytes entry, when the writer writes one
    bytes: Option<Box<ByteKeyState>>,
}

/// What a writer of ordered-bytes keys keeps: the key being counted, the
/// key page being filled, the boundaries and heavy keys gathered so far
struct ByteKeyState {
    components: Vec<(u32, Domain)>,
    current: Vec<u8>,
    has_current: bool,
    /// The key page's entries so far, and where its last one starts
    entries: Vec<u8>,
    count: u32,
    last_at: usize,
    /// The last key of the page written before
    previous_last: Vec<u8>,
    pages: BytePages,
    heaviest: Vec<(Vec<u8>, u64)>,
    lightest: u64,
}

impl<'a, 'b, W: Write> PageWriter<'a, 'b, W> {
    /// A writer of an ordered-bytes entry over `components`, its key
    /// buffers taken from the budget
    fn for_bytes(
        out: &'a mut W,
        offset: u64,
        identity: u64,
        components: Vec<(u32, Domain)>,
        budget: &'b Budget,
    ) -> std::io::Result<Self> {
        let mut writer = Self::new(out, offset, components[0].0, identity, budget);
        writer
            .metas
            .grow(3 * PAGE_BYTES, "ordered-bytes key buffers")?;
        writer.bytes = Some(Box::new(ByteKeyState {
            components,
            current: Vec::with_capacity(PAGE_BYTES),
            has_current: false,
            entries: Vec::with_capacity(PAGE_BYTES),
            count: 0,
            last_at: 0,
            previous_last: Vec::with_capacity(PAGE_BYTES),
            pages: BytePages::default(),
            heaviest: Vec::new(),
            lightest: 0,
        }));
        Ok(writer)
    }

    fn new(out: &'a mut W, offset: u64, column: u32, identity: u64, budget: &'b Budget) -> Self {
        Self {
            out,
            offset,
            column,
            identity,
            key_page: Vec::with_capacity(KEYS_PER_PAGE),
            key_page_first_key_index: 0,
            key_page_pos_start: 0,
            pos_page: Vec::with_capacity(POSITIONS_PER_PAGE),
            pos_page_start: 0,
            body: Vec::with_capacity(PAGE_BYTES),
            key_pages: Vec::new(),
            pos_pages: Vec::new(),
            metas: Charge { bytes: 0, budget },
            current: None,
            n_keys: 0,
            n_positions: 0,
            closed_end: 0,
            heaviest: Vec::new(),
            heaviest_charge: Charge { bytes: 0, budget },
            lightest: 0,
            bytes: None,
        }
    }

    /// `push` for an ordered-bytes key, which must fit a key page
    fn push_bytes(&mut self, key: &[u8], pos: u32) -> std::io::Result<()> {
        let state = self
            .bytes
            .as_mut()
            .ok_or_else(|| invalid("a writer of i64 keys given bytes"))?;
        if !state.has_current || state.current.as_slice() != key {
            if state.has_current {
                if state.current.as_slice() > key {
                    return Err(invalid("pairs out of order"));
                }
                self.close_byte_key()?;
            }
            let state = self.bytes.as_mut().expect("checked above");
            state.current.clear();
            state.current.extend_from_slice(key);
            state.has_current = true;
        }
        if self.pos_page.len() == POSITIONS_PER_PAGE {
            self.flush_pos_page()?;
        }
        self.pos_page.push(pos);
        self.n_positions += 1;
        Ok(())
    }

    fn close_byte_key(&mut self) -> std::io::Result<()> {
        if self.n_positions > u32::MAX as u64 {
            return Err(invalid("more positions than a volume can hold"));
        }
        let entry = BYTE_KEY_OVERHEAD + self.bytes.as_ref().map_or(0, |s| s.current.len());
        if entry + PAGE_OVERHEAD > PAGE_BYTES {
            return Err(invalid("a key does not fit a key page"));
        }
        if self
            .bytes
            .as_ref()
            .is_some_and(|s| PAGE_OVERHEAD + s.entries.len() + entry > PAGE_BYTES)
        {
            self.flush_byte_page()?;
        }
        let count = self.n_positions - self.closed_end;
        self.closed_end = self.n_positions;
        self.n_keys += 1;
        let n_positions = self.n_positions;
        let state = self.bytes.as_mut().expect("a bytes writer");
        state.last_at = state.entries.len();
        state
            .entries
            .extend_from_slice(&(state.current.len() as u16).to_le_bytes());
        state.entries.extend_from_slice(&state.current);
        state
            .entries
            .extend_from_slice(&(n_positions as u32).to_le_bytes());
        state.count += 1;
        if state.heaviest.len() < HEAVY_SLOTS {
            self.heaviest_charge
                .grow(state.current.len() + 32, "heavy keys")?;
            state.heaviest.push((state.current.clone(), count));
            if state.heaviest.len() == HEAVY_SLOTS {
                state.lightest = state.heaviest.iter().map(|(_, c)| *c).min().unwrap_or(0);
            }
        } else if count > state.lightest {
            let lightest = state.lightest;
            if let Some(slot) = state.heaviest.iter_mut().find(|(_, c)| *c == lightest) {
                if slot.0.capacity() < state.current.len() {
                    self.heaviest_charge
                        .grow(state.current.len() - slot.0.capacity(), "heavy keys")?;
                }
                slot.0.clear();
                slot.0.extend_from_slice(&state.current);
                slot.1 = count;
            }
            state.lightest = state.heaviest.iter().map(|(_, c)| *c).min().unwrap_or(0);
        }
        Ok(())
    }

    /// Writes the ordered-bytes key page being filled, recording its
    /// boundaries: the shortest string above the page before's last key and
    /// at most this page's first key, and this page's last key whole
    fn flush_byte_page(&mut self) -> std::io::Result<()> {
        let Some(state) = self.bytes.as_mut() else {
            return Ok(());
        };
        if state.count == 0 {
            return Ok(());
        }
        self.body.clear();
        self.body.extend_from_slice(&state.count.to_le_bytes());
        self.body.extend_from_slice(&state.entries);
        let key_at = |entries: &[u8], at: usize| -> (usize, usize) {
            let len = u16::from_le_bytes([entries[at], entries[at + 1]]) as usize;
            (at + 2, at + 2 + len)
        };
        let (first_start, first_end) = key_at(&state.entries, 0);
        let (last_start, last_end) = key_at(&state.entries, state.last_at);
        let first = &state.entries[first_start..first_end];
        let last = &state.entries[last_start..last_end];
        let lower_len = if state.pages.is_empty() {
            0
        } else {
            let common = first
                .iter()
                .zip(&state.previous_last)
                .take_while(|(a, b)| a == b)
                .count();
            (common + 1).min(first.len())
        };
        let more = lower_len + last.len();
        if state.pages.arena.capacity() < state.pages.arena.len() + more {
            let grown = (state.pages.arena.capacity() * 2).max(state.pages.arena.len() + more);
            self.metas
                .grow(grown - state.pages.arena.capacity(), "page boundaries")?;
            state
                .pages
                .arena
                .reserve_exact(grown - state.pages.arena.len());
        }
        Self::reserve_meta(&mut self.metas, &mut state.pages.pages)?;
        let lower = state.pages.push_bytes(&first[..lower_len]);
        let upper = state.pages.push_bytes(last);
        state.previous_last.clear();
        state.previous_last.extend_from_slice(last);
        let count = state.count as u64;
        let end = u32::from_le_bytes(
            state.entries[last_end..last_end + 4]
                .try_into()
                .expect("4 bytes"),
        ) as u64;
        state.entries.clear();
        state.count = 0;
        let crc = crc32fast::hash(&self.body);
        self.out.write_all(&self.body)?;
        self.out.write_all(&crc.to_le_bytes())?;
        let offset = self.offset;
        let len = (self.body.len() + 4) as u32;
        self.offset += len as u64;
        let state = self.bytes.as_mut().expect("a bytes writer");
        state.pages.pages.push(BytePageMeta {
            lower,
            upper,
            offset,
            len,
            key_start: self.key_page_first_key_index,
            pos_start: self.key_page_pos_start,
        });
        self.key_page_first_key_index += count;
        self.key_page_pos_start = end;
        Ok(())
    }

    fn push(&mut self, key: i64, pos: u32) -> std::io::Result<()> {
        match self.current {
            Some(k) if k == key => {}
            Some(k) => {
                if k > key {
                    return Err(invalid("pairs out of order"));
                }
                self.close_key(k)?;
                self.current = Some(key);
            }
            None => self.current = Some(key),
        }
        if self.pos_page.len() == POSITIONS_PER_PAGE {
            self.flush_pos_page()?;
        }
        self.pos_page.push(pos);
        self.n_positions += 1;
        Ok(())
    }

    fn close_key(&mut self, key: i64) -> std::io::Result<()> {
        if self.n_positions > u32::MAX as u64 {
            return Err(invalid("more positions than a volume can hold"));
        }
        if self.key_page.len() == KEYS_PER_PAGE {
            self.flush_key_page()?;
        }
        self.key_page.push((key, self.n_positions));
        self.n_keys += 1;
        let count = self.n_positions - self.closed_end;
        self.closed_end = self.n_positions;
        if self.heaviest.capacity() == 0 {
            self.heaviest_charge.grow(
                HEAVY_SLOTS * std::mem::size_of::<(i64, u64)>(),
                "heavy keys",
            )?;
            self.heaviest.reserve_exact(HEAVY_SLOTS);
        }
        if self.heaviest.len() < HEAVY_SLOTS {
            self.heaviest.push((key, count));
            if self.heaviest.len() == HEAVY_SLOTS {
                self.lightest = self.heaviest.iter().map(|(_, c)| *c).min().unwrap_or(0);
            }
        } else if count > self.lightest {
            if let Some(slot) = self.heaviest.iter_mut().find(|(_, c)| *c == self.lightest) {
                *slot = (key, count);
            }
            self.lightest = self.heaviest.iter().map(|(_, c)| *c).min().unwrap_or(0);
        }
        Ok(())
    }

    fn write_page(&mut self) -> std::io::Result<(u64, u32)> {
        let crc = crc32fast::hash(&self.body);
        self.out.write_all(&self.body)?;
        self.out.write_all(&crc.to_le_bytes())?;
        let at = self.offset;
        let len = (self.body.len() + 4) as u32;
        self.offset += len as u64;
        #[cfg(test)]
        {
            let number = PAGES.with(|p| {
                p.set(p.get() + 1);
                p.get()
            });
            if REFUSE_PAGE.with(|r| r.get()) == Some(number) {
                return Err(refused("a page, by the test"));
            }
        }
        Ok((at, len))
    }

    /// Takes the growth of a metadata vector from the budget before it
    /// is pushed to
    fn reserve_meta<T>(metas: &mut Charge<'_>, vec: &mut Vec<T>) -> std::io::Result<()> {
        if vec.len() == vec.capacity() {
            let grown = vec.capacity().max(4) * 2;
            metas.grow(
                (grown - vec.capacity()) * std::mem::size_of::<T>(),
                "page metadata",
            )?;
            vec.reserve_exact(grown - vec.len());
        }
        Ok(())
    }

    fn flush_key_page(&mut self) -> std::io::Result<()> {
        if self.key_page.is_empty() {
            return Ok(());
        }
        self.body.clear();
        self.body
            .extend_from_slice(&(self.key_page.len() as u32).to_le_bytes());
        for (key, end) in &self.key_page {
            self.body.extend_from_slice(&key.to_le_bytes());
            self.body.extend_from_slice(&(*end as u32).to_le_bytes());
        }
        let (offset, len) = self.write_page()?;
        let first_key = self.key_page[0].0;
        let last = self.key_page[self.key_page.len() - 1];
        Self::reserve_meta(&mut self.metas, &mut self.key_pages)?;
        self.key_pages.push(KeyPageMeta {
            first_key,
            last_key: last.0,
            offset,
            len,
            key_start: self.key_page_first_key_index,
            pos_start: self.key_page_pos_start,
        });
        self.key_page_first_key_index += self.key_page.len() as u64;
        self.key_page_pos_start = last.1;
        self.key_page.clear();
        Ok(())
    }

    fn flush_pos_page(&mut self) -> std::io::Result<()> {
        if self.pos_page.is_empty() {
            return Ok(());
        }
        self.body.clear();
        self.body
            .extend_from_slice(&(self.pos_page.len() as u32).to_le_bytes());
        for pos in &self.pos_page {
            self.body.extend_from_slice(&pos.to_le_bytes());
        }
        let (offset, len) = self.write_page()?;
        Self::reserve_meta(&mut self.metas, &mut self.pos_pages)?;
        self.pos_pages.push(PosPageMeta {
            offset,
            len,
            pos_start: self.pos_page_start,
        });
        self.pos_page_start += self.pos_page.len() as u64;
        self.pos_page.clear();
        Ok(())
    }

    /// The column's directory, the offset after its pages, and the charge
    /// of the directory's vectors, which the caller keeps for as long as
    /// it keeps them
    fn finish(mut self) -> std::io::Result<(ColumnDirectory, u64, Charge<'b>)> {
        if self.bytes.is_some() {
            return self.finish_bytes();
        }
        if let Some(key) = self.current.take() {
            self.close_key(key)?;
        }
        self.flush_pos_page()?;
        self.flush_key_page()?;
        let n_positions = self.n_positions;
        let heavy = |(_, count): &&(i64, u64)| count * SCAN_SHARE > n_positions;
        let count = self.heaviest.iter().filter(heavy).count();
        self.metas
            .grow(count * std::mem::size_of::<(i64, u64)>(), "heavy keys")?;
        let mut heavy_keys = Vec::with_capacity(count);
        heavy_keys.extend(self.heaviest.iter().filter(heavy).copied());
        heavy_keys.sort_unstable_by_key(|(key, _)| *key);
        let column = ColumnDirectory {
            column: self.column,
            identity: self.identity,
            n_keys: self.n_keys,
            n_positions: self.n_positions,
            key_pages: std::mem::take(&mut self.key_pages),
            pos_pages: std::mem::take(&mut self.pos_pages),
            heavy_keys: Some(heavy_keys),
            kind: KeyKind::OrderedI64,
            outcome: Outcome::Built,
            domain: None,
            components: Vec::new(),
            bytes: BytePages::default(),
        };
        let budget = self.metas.budget;
        let metas = std::mem::replace(&mut self.metas, Charge { bytes: 0, budget });
        Ok((column, self.offset, metas))
    }

    /// `finish` for an ordered-bytes entry
    fn finish_bytes(mut self) -> std::io::Result<(ColumnDirectory, u64, Charge<'b>)> {
        if self.bytes.as_ref().is_some_and(|s| s.has_current) {
            self.close_byte_key()?;
        }
        self.flush_pos_page()?;
        self.flush_byte_page()?;
        let n_positions = self.n_positions;
        let mut state = self.bytes.take().expect("a bytes writer");
        state
            .heaviest
            .retain(|(_, count)| count * SCAN_SHARE > n_positions);
        state.heaviest.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let key_bytes: usize = state.heaviest.iter().map(|(key, _)| key.len()).sum();
        self.metas.grow(
            key_bytes + state.heaviest.len() * std::mem::size_of::<(u32, u16, u64)>(),
            "heavy keys",
        )?;
        let mut pages = std::mem::take(&mut state.pages);
        pages.arena.reserve_exact(key_bytes);
        pages.heavy.reserve_exact(state.heaviest.len());
        for (key, count) in &state.heaviest {
            let (at, len) = pages.push_bytes(key);
            pages.heavy.push((at, len, *count));
        }
        let column = ColumnDirectory {
            column: self.column,
            identity: self.identity,
            n_keys: self.n_keys,
            n_positions: self.n_positions,
            key_pages: Vec::new(),
            pos_pages: std::mem::take(&mut self.pos_pages),
            heavy_keys: None,
            kind: KeyKind::OrderedBytes,
            outcome: Outcome::Built,
            domain: Some(state.components[0].1),
            components: std::mem::take(&mut state.components),
            bytes: pages,
        };
        let budget = self.metas.budget;
        let metas = std::mem::replace(&mut self.metas, Charge { bytes: 0, budget });
        Ok((column, self.offset, metas))
    }
}

/// What one `KeySource::next_key` call read
#[derive(Debug, PartialEq, Eq)]
pub enum NextKey {
    /// The key in `out` belongs to the row at this position
    Row(u32),
    /// A key longer than `MAX_BYTE_KEY`, stopped before `out` outgrew
    /// `KEY_BUFFER_BYTES`
    TooLong,
}

/// Where an ordered-bytes entry's build takes its keys: each call writes the
/// next keyed row's key into `out`, None at the end
pub trait KeySource {
    fn next_key(&mut self, out: &mut Vec<u8>) -> Option<NextKey>;
}

/// An ordered-bytes entry to build: the index's identity, its components'
/// physical columns and domains in key order, and where its keys come from
pub struct BytesInput<'a> {
    pub identity: u64,
    pub components: Vec<(u32, Domain)>,
    pub keys: Box<dyn KeySource + 'a>,
}

/// The least workspace a build of `rows` rows needs for `entries`, its i64
/// and its ordered-bytes entries
pub fn least_workspace(rows: usize, (i64_entries, byte_entries): (usize, usize)) -> usize {
    MIN_WORKSPACE_BYTES
        + i64_entries * (metadata_allowance(rows) + COLUMN_SLOT_BYTES)
        + byte_entries * (BYTE_ENTRY_BYTES + COLUMN_SLOT_BYTES)
}

/// What an ordered-bytes entry's build takes at its least: its key buffers,
/// a sort run of a few pages, two merge inputs with key buffers, and room
/// for its boundaries
const BYTE_ENTRY_BYTES: usize = 4 * PAGE_BYTES
    + OUT_BUFFER_BYTES
    + MIN_FAN_IN * (MERGE_READ_BYTES + PAGE_BYTES + MERGE_INPUT_BYTES)
    + 4 * PAGE_BYTES
    + MIN_RUN_PAIRS * std::mem::size_of::<u32>() * 4;
