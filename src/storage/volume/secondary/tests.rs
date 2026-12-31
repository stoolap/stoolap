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

use parking_lot::Mutex;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;

use super::builder::{
    build_side_file_staged, ByteRun, BYTES_MERGED, FAIL_SPILL, PAGES, REFUSE_PAGE, SPILLS,
};
use super::directory::{copied_bytes, rewrite_in_legacy_layout};
use super::lifecycle::{decode_allowance, VolumeKeys};
use super::pages::{DEFAULT_BUDGET_BYTES, DEFAULT_BUILD_BUDGET_BYTES};
use super::side_index::{Capability, Domain, KeyKind, Outcome, SideTarget};
use super::*;

/// Held by a test that builds side files: their budgets and counts are the
/// process's
pub(in crate::storage::volume) static SERIAL: Mutex<()> = Mutex::new(());

/// A run of `keys`, each at the position of its index, sorted
fn sorted_run(keys: &[Vec<u8>]) -> Vec<(Vec<u8>, u32)> {
    let mut run = ByteRun {
        records: Vec::new(),
        starts: Vec::new(),
    };
    for (pos, key) in keys.iter().enumerate() {
        run.starts.push((0, run.records.len() as u32));
        run.records
            .extend_from_slice(&(key.len() as u16).to_le_bytes());
        run.records.extend_from_slice(key);
        run.records.extend_from_slice(&(pos as u32).to_le_bytes());
    }
    run.sort();
    run.starts
        .iter()
        .map(|&(_, start)| {
            let (key, pos) = run.key_pos(start);
            (key.to_vec(), pos)
        })
        .collect()
}

#[test]
fn a_byte_run_sorts_as_its_keys_compare() {
    let tails: [&[u8]; 14] = [
        b"",
        b"\0",
        b"\0\0",
        b"\x01",
        b"0",
        b"0000000",
        b"00000000",
        b"00000000a",
        b"00000000b",
        b"0000000\0z",
        b"0000000\0",
        b"9",
        b"\xff\xff\xff\xff\xff\xff\xff\xff\x01",
        b"\xff\xff\xff\xff\xff\xff\xff\xff",
    ];
    let mut seed = 7u64;
    let mut generated = Vec::new();
    for _ in 0..2000 {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let len = (seed >> 59) as usize;
        let tail: Vec<u8> = (0..len)
            .map(|i| [0u8, 1, b'0', b'9', 0xff][(seed.rotate_right(i as u32 * 3) % 5) as usize])
            .collect();
        generated.push(tail);
    }
    for prefix in [&b"\x01customer-"[..], b""] {
        let mut keys: Vec<Vec<u8>> = tails
            .iter()
            .map(|t| t.to_vec())
            .chain(generated.iter().cloned())
            .map(|tail| [prefix, &tail].concat())
            .collect();
        // The same key at several positions
        keys.extend(keys[..20].to_vec());
        let mut want: Vec<(Vec<u8>, u32)> = keys
            .iter()
            .enumerate()
            .map(|(pos, key)| (key.clone(), pos as u32))
            .collect();
        want.sort();
        assert_eq!(sorted_run(&keys), want, "prefix {prefix:?}");
    }
}

#[test]
fn a_key_too_long_for_a_page_stops_within_the_key_buffer() {
    use crate::core::{DataType, Row, SchemaBuilder, Value};
    let schema = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .column("s", DataType::Text, true, false)
        .build();
    let texts = [
        "x".repeat(1 << 20),
        "\0".repeat(MAX_BYTE_KEY - 3),
        "short".to_string(),
        "a".repeat(MAX_BYTE_KEY - 3),
        "b".repeat(MAX_BYTE_KEY / 2),
    ];
    let mut builder = super::super::writer::VolumeBuilder::new(&schema);
    for (id, text) in texts.iter().enumerate() {
        let id = id as i64;
        builder.add_row(
            id,
            &Row::from_values(vec![Value::Integer(id), Value::text(text)]),
        );
    }
    let volume = builder.finish().unwrap();
    let read = |columns: Vec<usize>| {
        let failure = std::cell::Cell::new(None);
        let mut keys = VolumeKeys {
            volume: &volume,
            groups: vec![None; columns.len()],
            columns,
            rows: volume.meta.row_count,
            next: 0,
            failure: &failure,
            reads: Default::default(),
        };
        let mut out = Vec::with_capacity(KEY_BUFFER_BYTES);
        let mut reads = Vec::new();
        while let Some(next) = keys.next_key(&mut out) {
            assert_eq!(out.capacity(), KEY_BUFFER_BYTES, "the key buffer grew");
            reads.push(next);
        }
        assert!(failure.take().is_none());
        reads
    };
    use NextKey::{Row as At, TooLong};
    assert_eq!(read(vec![1]), [TooLong, TooLong, At(2), At(3), At(4)]);
    assert_eq!(
        read(vec![1, 1]),
        [TooLong, TooLong, At(2), TooLong, TooLong]
    );
}

/// TEXT keys of rows `0..rows`, out of order, one per row
struct ScatteredTexts {
    next: u32,
    rows: u32,
}

fn scattered_text(pos: u32) -> Vec<u8> {
    let mut key = Vec::new();
    let scrambled = (pos as u64 * 2_654_435_761) % 1_000_003;
    super::super::side_index::push_text(
        &mut key,
        format!("customer-{scrambled:08}-{pos}").as_bytes(),
    );
    key
}

impl KeySource for ScatteredTexts {
    fn next_key(&mut self, out: &mut Vec<u8>) -> Option<NextKey> {
        (self.next < self.rows).then(|| {
            out.clear();
            out.extend_from_slice(&scattered_text(self.next));
            self.next += 1;
            NextKey::Row(self.next - 1)
        })
    }
}

#[test]
fn ordered_bytes_runs_merge_level_by_level() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("bytes.sidx");
    let rows = 50_000u32;
    BYTES_MERGED.with(|m| m.set(0));
    let report = build_side_file_with(
        &path,
        next_generation(),
        Vec::new(),
        vec![BytesInput {
            identity: 4,
            components: vec![(1, Domain::Text)],
            keys: Box::new(ScatteredTexts { next: 0, rows }),
        }],
        MIN_WORKSPACE_BYTES + 400_000,
    )
    .unwrap();
    let merged = BYTES_MERGED.with(|m| m.get());
    let (runs, fan_in) = (report.runs_spilled, report.max_fan_in);
    assert!(runs >= 8 * fan_in, "{runs} runs with fan-in {fan_in}");
    // Each record passes once through each level and once into the pages
    let levels = (runs as f64).log(fan_in as f64).ceil() as usize;
    assert!(
        merged <= rows as usize * (levels + 1),
        "{merged} records merged for {rows} rows in {runs} runs, fan-in {fan_in}"
    );
    let file = IndexFile::open(&path, 10).unwrap();
    assert_eq!(file.range_bytes(4, &[], None).unwrap(), (0, rows as u64));
    for pos in (0..rows).step_by(997) {
        let key = scattered_text(pos);
        let mut upper = key.clone();
        *upper.last_mut().unwrap() = 1;
        let range = file.range_bytes(4, &key, Some(&upper)).unwrap();
        assert_eq!(all_positions_of(&file, 4, range), [pos]);
    }
}

/// A counting allocator for the tests of this binary: live and peak
/// bytes per thread, so a build's or a lookup's allocations are
/// measured on the thread that makes them, whatever other tests do
#[cfg(not(feature = "jemalloc"))]
mod counting {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    pub struct Counting;

    thread_local! {
        static LIVE: Cell<usize> = const { Cell::new(0) };
        static PEAK: Cell<usize> = const { Cell::new(0) };
    }

    // SAFETY: every call is forwarded to System with the same arguments;
    // the counters only read the layout
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            let _ = LIVE.try_with(|live| {
                let now = live.get() + layout.size();
                live.set(now);
                let _ = PEAK.try_with(|peak| peak.set(peak.get().max(now)));
            });
            // SAFETY: the caller's layout contract is passed on unchanged
            unsafe { System.alloc(layout) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            let _ = LIVE.try_with(|live| live.set(live.get().saturating_sub(layout.size())));
            // SAFETY: `ptr` came from System.alloc with this layout, as the caller promises
            unsafe { System.dealloc(ptr, layout) }
        }
    }

    #[global_allocator]
    static COUNTING: Counting = Counting;

    /// Starts the thread's peak from its live bytes now
    pub fn mark() -> usize {
        LIVE.with(|live| {
            let now = live.get();
            PEAK.with(|peak| peak.set(now));
            now
        })
    }

    /// The most bytes live on this thread since `mark`, above it
    pub fn peak_since(mark: usize) -> usize {
        PEAK.with(|peak| peak.get().saturating_sub(mark))
    }
}

/// Bytes a build or a lookup may allocate beyond its ledger: the
/// strings of file names and open calls, and the iterator's box
#[cfg(not(feature = "jemalloc"))]
const ALLOC_SLACK: usize = 32 * 1024;

fn build(path: &Path, pairs: Vec<(u32, i64)>, workspace: usize) -> BuildReport {
    build_side_file(
        path,
        next_generation(),
        vec![ColumnInput {
            column: 1,
            identity: 1,
            domain: Domain::Integer,
            pairs: Box::new(pairs.into_iter()),
        }],
        workspace,
    )
    .unwrap()
}

fn all_positions(file: &IndexFile, range: (u64, u64), window: usize) -> Vec<u32> {
    let mut cursor = file.cursor(1, range, window).unwrap();
    let mut out = Vec::new();
    while let Some(w) = cursor.next_window().unwrap() {
        assert!(w.windows(2).all(|p| p[0] <= p[1]), "a window is sorted");
        assert!(w.len() <= window);
        out.extend_from_slice(w);
    }
    out
}

fn leftovers(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
        .filter(|n| n.contains(".build-") || n.ends_with(".tmp"))
        .collect();
    names.sort();
    names
}

/// Positions `0..rows` with scattered keys, as a streaming iterator
fn scattered(rows: u32, modulus: u64) -> impl Iterator<Item = (u32, i64)> {
    (0..rows).map(move |p| (p, ((p as u64 * 104_729) % modulus) as i64))
}

/// The same, without an upper size bound
struct Unbounded<I: Iterator>(I);

impl<I: Iterator> Iterator for Unbounded<I> {
    type Item = I::Item;
    fn next(&mut self) -> Option<Self::Item> {
        self.0.next()
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        (0, None)
    }
}

const WORKSPACE: usize = 64 * 1024 * 1024;

fn two_columns() -> Vec<ColumnInput<'static>> {
    [(1u32, 11u64), (2, 22)]
        .into_iter()
        .map(|(column, identity)| ColumnInput {
            column,
            identity,
            domain: Domain::Integer,
            pairs: Box::new(scattered(100_000, 100_003 + column as u64)),
        })
        .collect()
}

#[test]
fn an_entry_the_budget_refuses_midway_is_left_out_and_the_others_are_kept() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.sidx");
    // The first entry has written pages when the refusal comes
    PAGES.with(|p| p.set(0));
    REFUSE_PAGE.with(|r| r.set(Some(3)));
    let report = build_side_file(&path, next_generation(), two_columns(), WORKSPACE);
    REFUSE_PAGE.with(|r| r.set(None));
    let report = report.unwrap();
    assert_eq!(
        std::fs::metadata(&path).unwrap().len(),
        report.file_bytes,
        "the refused entry's bytes are written over or cut off"
    );
    let file = IndexFile::open(&path, 1).unwrap();
    assert!(file.directory().entry(11).is_none(), "the refused entry");
    let kept = file.directory().entry(22).expect("the other entry");
    assert_eq!(kept.n_positions, 100_000);
    let key = (7 * 104_729 % 100_005) as i64;
    let (start, end) = file.equal(22, key).unwrap().unwrap();
    assert!(end > start);
    assert!(
        std::fs::read_dir(dir.path()).unwrap().all(|e| !e
            .unwrap()
            .file_name()
            .to_string_lossy()
            .contains(".build-")),
        "no run of the refused entry is left"
    );
    // The last entry refused midway: its bytes are cut off
    let mut first = two_columns();
    first.truncate(1);
    let alone = build_side_file(&path, next_generation(), first, WORKSPACE).unwrap();
    PAGES.with(|p| p.set(0));
    REFUSE_PAGE.with(|r| r.set(Some(alone.key_pages + alone.pos_pages + 3)));
    let report = build_side_file(&path, next_generation(), two_columns(), WORKSPACE);
    REFUSE_PAGE.with(|r| r.set(None));
    let report = report.unwrap();
    assert_eq!(report.file_bytes, alone.file_bytes);
    assert_eq!(std::fs::metadata(&path).unwrap().len(), report.file_bytes);
    let file = IndexFile::open(&path, 1).unwrap();
    assert!(file.directory().entry(22).is_none());
    assert_eq!(file.directory().entry(11).unwrap().n_positions, 100_000);
    // Read through the file written over the one read above
    let (start, end) = file.equal(11, key).unwrap().unwrap();
    assert!(end > start);
}

/// Builds `columns` at `path` with the entries `copies` copied first
fn build_with_copies(
    path: &Path,
    copies: &[(&IndexFile, &SideTarget)],
    columns: Vec<ColumnInput<'_>>,
) -> std::io::Result<()> {
    let (_, temps) = build_side_file_staged(
        path,
        next_generation(),
        copies,
        columns,
        Vec::new(),
        WORKSPACE,
    )?;
    std::fs::rename(temps.tmp_path(), path)?;
    temps.finished();
    Ok(())
}

#[test]
fn an_entry_copied_from_an_earlier_file_reads_as_it_did() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let (first, second) = (dir.path().join("a.sidx"), dir.path().join("b.sidx"));
    build_side_file(&first, next_generation(), two_columns(), WORKSPACE).unwrap();
    let earlier = IndexFile::open(&first, 1).unwrap();
    let mut fresh = two_columns();
    fresh.truncate(1);
    let [b] = integer_target(2, 22);
    build_with_copies(&second, &[(&earlier, &b)], fresh).unwrap();
    let copied = IndexFile::open(&second, 2).unwrap();
    let (was, now) = (
        earlier.directory().entry(22).unwrap(),
        copied.directory().entry(22).unwrap(),
    );
    assert_eq!((now.n_keys, now.n_positions), (was.n_keys, was.n_positions));
    assert_eq!(now.key_pages.len(), was.key_pages.len());
    assert_ne!(now.key_pages[0].offset, was.key_pages[0].offset, "moved");
    assert!(copied.directory().entry(11).is_some(), "the built entry");
    for p in (0..100_000u32).step_by(997) {
        let key = ((p as u64 * 104_729) % 100_005) as i64;
        assert_eq!(
            copied.equal(22, key).unwrap(),
            earlier.equal(22, key).unwrap()
        );
    }
}

#[test]
fn a_copy_that_reads_a_damaged_page_fails_the_build() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let (first, second) = (dir.path().join("a.sidx"), dir.path().join("b.sidx"));
    build_side_file(&first, next_generation(), two_columns(), WORKSPACE).unwrap();
    let at = IndexFile::open(&first, 1)
        .unwrap()
        .directory()
        .entry(22)
        .unwrap()
        .pos_pages[1]
        .offset;
    let mut bytes = std::fs::read(&first).unwrap();
    bytes[at as usize + 9] ^= 0x40;
    std::fs::write(&first, &bytes).unwrap();
    let earlier = IndexFile::open(&first, 1).unwrap();
    let [b] = integer_target(2, 22);
    let error = build_with_copies(&second, &[(&earlier, &b)], Vec::new()).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::InvalidData, "{error}");
    assert!(!second.exists());
}

#[test]
fn a_rebuild_advances_only_keeping_every_entry_and_adding_one() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let target = |identity, column| SideTarget {
        identity,
        kind: KeyKind::OrderedI64,
        components: smallvec::smallvec![(column, Domain::Integer)],
    };
    let wanted = [target(11, 1), target(22, 2)];
    let file = |name: &str, keep: &[u64]| {
        let path = dir.path().join(name);
        let mut columns = two_columns();
        columns.retain(|c| keep.contains(&c.identity));
        build_side_file(&path, next_generation(), columns, WORKSPACE).unwrap();
        IndexFile::open(&path, 1).unwrap()
    };
    let (only_a, only_b, both) = (file("a", &[11]), file("b", &[22]), file("ab", &[11, 22]));
    assert!(advances(&only_a, None, &wanted));
    assert!(advances(&both, Some(&only_a), &wanted));
    assert!(!advances(&only_b, Some(&only_a), &wanted), "loses 11");
    assert!(!advances(&only_a, Some(&only_a), &wanted), "gains nothing");
    assert!(!advances(&only_a, Some(&both), &wanted));
}

#[test]
fn a_rebuild_in_the_current_format_advances_over_an_older_one() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let (legacy, fresh) = (dir.path().join("a.sidx"), dir.path().join("b.sidx"));
    build_side_file(&legacy, next_generation(), two_columns(), WORKSPACE).unwrap();
    let [a] = integer_target(1, 11);
    let key = (7 * 104_729 % 100_004) as i64;
    let built = IndexFile::open(&legacy, 1).unwrap();
    let want = all_positions_of(&built, 11, built.equal(11, key).unwrap().unwrap());
    drop(built);
    rewrite_as_legacy(&legacy);
    let earlier = IndexFile::open(&legacy, 2).unwrap();
    assert!(
        earlier.version() < VERSION,
        "the rewrite left an older format"
    );
    assert!(earlier.records(&a), "the older file records the entry");
    // The same entry copied into the current format: the format is the gain
    build_with_copies(&fresh, &[(&earlier, &a)], Vec::new()).unwrap();
    let rebuilt = IndexFile::open(&fresh, 3).unwrap();
    assert_eq!(rebuilt.version(), VERSION);
    assert!(advances(&rebuilt, Some(&earlier), std::slice::from_ref(&a)));
    assert!(!advances(
        &earlier,
        Some(&rebuilt),
        std::slice::from_ref(&a)
    ));
    let got = all_positions_of(&rebuilt, 11, rebuilt.equal(11, key).unwrap().unwrap());
    assert_eq!(got, want, "the copied entry reads as it did");
}

#[test]
fn a_build_whose_every_entry_is_refused_is_refused() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.sidx");
    let mut columns = two_columns();
    columns.truncate(1);
    PAGES.with(|p| p.set(0));
    REFUSE_PAGE.with(|r| r.set(Some(1)));
    let result = build_side_file(&path, next_generation(), columns, WORKSPACE);
    REFUSE_PAGE.with(|r| r.set(None));
    assert!(result.is_err_and(|e| is_refused(&e)));
    assert!(!path.exists());
}

#[test]
fn keys_map_to_their_positions_through_pages() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.sidx");
    // 50,000 rows, key = row % 977 so every key has about 51 positions
    let pairs: Vec<(u32, i64)> = (0..50_000u32).map(|p| (p, (p % 977) as i64)).collect();
    let report = build(&path, pairs.clone(), WORKSPACE);
    assert_eq!(report.keys, 977);
    assert_eq!(report.positions, 50_000);
    assert_eq!(report.runs_spilled, 0);
    assert!(report.pos_pages >= 50_000 / POSITIONS_PER_PAGE);
    let file = IndexFile::open(&path, 1).unwrap();
    for key in [0i64, 1, 500, 976] {
        let range = file.equal(1, key).unwrap().unwrap();
        let want: Vec<u32> = pairs
            .iter()
            .filter(|(_, k)| *k == key)
            .map(|(p, _)| *p)
            .collect();
        assert_eq!(all_positions(&file, range, 7), want, "key {key}");
    }
    assert_eq!(file.equal(1, 977).unwrap(), None);
    assert_eq!(file.equal(1, -1).unwrap(), None);
    let range = file.range(1, 100, 103).unwrap();
    let mut want: Vec<u32> = pairs
        .iter()
        .filter(|(_, k)| (100..=103).contains(k))
        .map(|(p, _)| *p)
        .collect();
    want.sort_unstable();
    let mut got = all_positions(&file, range, 1000);
    got.sort_unstable();
    assert_eq!(got, want);
    assert!(file.candidate_bound(1, 100, 103).unwrap() >= want.len() as u64);
    assert_eq!(file.range(1, 2000, 3000).unwrap(), (0, 0));
    assert_eq!(file.candidate_bound(1, 2000, 3000).unwrap(), 0);
}

#[test]
fn a_column_lists_the_keys_past_the_scan_share() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("heavy.sidx");
    // 50,000 rows: 5,000 of key 5000, after every lighter key, and
    // 2,500 of key 7777, exactly one in twenty, which is not past it
    let pairs: Vec<(u32, i64)> = (0..50_000u32)
        .map(|p| match p % 20 {
            0 | 1 => (p, 5000),
            2 => (p, 7777),
            _ => (p, (p % 977) as i64),
        })
        .collect();
    build(&path, pairs, WORKSPACE);
    let file = IndexFile::open(&path, 1).unwrap();
    let column = file.directory().entry(1).unwrap();
    assert_eq!(
        column.heavy_keys.as_deref(),
        Some(&[(5000i64, 5000u64)][..])
    );
}

#[test]
fn version_4_and_5_directories_still_read() {
    // One empty entry as version 5 wrote it: column 1, the i64 tag,
    // identity 3, no keys or pages, no heavy keys
    let mut v5 = 1u32.to_le_bytes().to_vec();
    v5.extend_from_slice(&1u32.to_le_bytes());
    v5.push(KEY_I64);
    v5.extend_from_slice(&3u64.to_le_bytes());
    v5.extend_from_slice(&[0u8; 24]);
    v5.push(0);
    // Version 4 wrote the same entry without the heavy key count
    let v4 = &v5[..v5.len() - 1];
    let (read, _) = Directory::decode(VERSION_WITHOUT_HEAVY_KEYS, 7, v4, 1 << 20).unwrap();
    assert_eq!(read.columns[0].heavy_keys, None);
    let (read, _) = Directory::decode(VERSION_WITH_HEAVY_KEYS, 7, &v5, 1 << 20).unwrap();
    let entry = &read.columns[0];
    assert_eq!(entry.heavy_keys, Some(Vec::new()));
    assert_eq!((entry.column, entry.identity), (1, 3));
    assert_eq!(entry.kind, KeyKind::OrderedI64);
    assert_eq!(entry.outcome, Outcome::Built);
    assert_eq!(entry.domain, None, "a version 5 entry records no domain");
    assert!(Directory::decode(VERSION_WITH_HEAVY_KEYS, 7, v4, 1 << 20).is_err());
    assert!(Directory::decode(VERSION_WITHOUT_HEAVY_KEYS, 7, &v5, 1 << 20).is_err());
    assert!(Directory::decode(VERSION, 7, &v5, 1 << 20).is_err());
}

#[test]
fn a_version_6_directory_records_kind_outcome_and_domain() {
    let entry = |outcome, n_keys| ColumnDirectory {
        column: 2,
        identity: 9,
        n_keys,
        n_positions: 0,
        key_pages: Vec::new(),
        pos_pages: Vec::new(),
        heavy_keys: Some(Vec::new()),
        kind: KeyKind::OrderedI64,
        outcome,
        domain: Some(Domain::Float),
        components: vec![(2, Domain::Float)],
        bytes: BytePages::default(),
    };
    let encode = |columns| {
        let mut out = Vec::new();
        Directory {
            generation: 7,
            version: VERSION,
            columns,
        }
        .encode_into(&mut out);
        out
    };
    let built = encode(vec![entry(Outcome::Built, 0)]);
    let (read, _) = Directory::decode(VERSION, 7, &built, 1 << 20).unwrap();
    assert_eq!(read.columns, vec![entry(Outcome::Built, 0)]);
    assert_eq!(read.version, VERSION, "the version is carried");
    let unsupported = encode(vec![entry(Outcome::Unsupported, 0)]);
    let (read, _) = Directory::decode(VERSION, 7, &unsupported, 1 << 20).unwrap();
    assert_eq!(read.columns[0].outcome, Outcome::Unsupported);
    assert!(
        Directory::decode(
            VERSION,
            7,
            &encode(vec![entry(Outcome::Unsupported, 1)]),
            1 << 20
        )
        .is_err(),
        "an unsupported entry holds no keys"
    );
    // The entry count, the identity, then the kind, outcome and the
    // component's domain bytes
    for (at, what) in [(12, "kind"), (13, "outcome"), (22, "domain")] {
        let mut bad = built.clone();
        bad[at] = 0xEE;
        assert!(
            Directory::decode(VERSION, 7, &bad, 1 << 20).is_err(),
            "an unknown {what} is refused"
        );
    }
    let mut two_components = built.clone();
    two_components[14..18].copy_from_slice(&2u32.to_le_bytes());
    assert!(Directory::decode(VERSION, 7, &two_components, 1 << 20).is_err());
}

#[test]
fn a_key_with_a_million_positions_spans_pages_and_a_window_holds_a_bounded_slice() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.sidx");
    let n = 1_000_000u32;
    let pairs: Vec<(u32, i64)> = (0..n).map(|p| (p, 42)).chain([(n, 43)]).collect();
    let report = build(&path, pairs, WORKSPACE);
    assert_eq!(report.keys, 2);
    assert!(
        report.pos_pages > 100,
        "{} position pages",
        report.pos_pages
    );
    INDEX_PAGES.clear();
    let baseline = INDEX_PAGES.stats().charged_bytes;
    let file = Arc::new(IndexFile::open(&path, 2).unwrap());
    let range = file.equal(1, 42).unwrap().unwrap();
    assert_eq!(range, (0, n as u64));
    {
        // The positions are 0, 1, 2, ..., so each stands at its own index
        let reader = file.reader(1, 1).unwrap();
        let first = |range, position| reader.first_at_least(range, position).unwrap();
        for position in (0..n).step_by(4999).chain([1, n - 1, n]) {
            assert_eq!(first(range, position), position as u64);
        }
        assert_eq!(first((5000, 900_000), 7), 5000);
        assert_eq!(first((5000, 900_000), 950_000), 900_000);
        assert_eq!(first((70, 70), 7), 70);
    }
    INDEX_PAGES.clear();
    // Eight pages of budget over the directory: the walk over 4 MB of
    // positions must fit in it, holding one page and one window at a
    // time; the high-water mark sees every charge, not the state
    // between calls
    let budget = INDEX_PAGES.stats().charged_bytes + 8 * PAGE_BYTES;
    INDEX_PAGES.set_budget_bytes(budget as u64);
    INDEX_PAGES.reset_peak();
    let over_before = INDEX_PAGES.stats().over_budget;
    let mut cursor = file.cursor(1, range, 4096).unwrap();
    let mut seen = 0u64;
    while let Some(w) = cursor.next_window().unwrap() {
        assert_eq!(w[0] as u64, seen);
        seen += w.len() as u64;
    }
    assert_eq!(seen, n as u64);
    let peak = INDEX_PAGES.stats().peak_bytes;
    assert!(peak <= budget, "peak charged {peak} within budget {budget}");
    assert_eq!(
        INDEX_PAGES.stats().over_budget,
        over_before,
        "no load went over budget"
    );
    assert_eq!(file.equal(1, 43).unwrap(), Some((n as u64, n as u64 + 1)));
    drop(cursor);
    drop(file);
    INDEX_PAGES.clear();
    INDEX_PAGES.set_budget_bytes(DEFAULT_BUDGET_BYTES);
    assert_eq!(INDEX_PAGES.stats().charged_bytes, baseline);
}

#[test]
fn a_reader_space_keeps_its_charge_while_it_holds_the_buffers() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.sidx");
    let pairs: Vec<(u32, i64)> = (0..1000u32).map(|p| (p, p as i64)).collect();
    build(&path, pairs, WORKSPACE);
    INDEX_PAGES.clear();
    let baseline = INDEX_PAGES.stats().charged_bytes;
    let file = Arc::new(IndexFile::open(&path, 7).unwrap());

    let mut space = ReaderSpace::default();
    let reader = file.reader_in(1, 1024, &mut space).unwrap();
    let active = INDEX_PAGES.stats().charged_bytes - baseline;
    assert!(
        active >= reader_bytes(1024),
        "a reader is charged for its buffers"
    );
    reader.release_into(&mut space);
    assert_eq!(
        INDEX_PAGES.stats().charged_bytes - baseline,
        active,
        "the space holds the buffers and their charge"
    );
    assert_eq!(space.reserved_bytes(), active);

    // A smaller window shrinks neither the buffers nor the charge
    let reader = file.reader_in(1, 1, &mut space).unwrap();
    assert_eq!(INDEX_PAGES.stats().charged_bytes - baseline, active);
    reader.release_into(&mut space);
    assert_eq!(INDEX_PAGES.stats().charged_bytes - baseline, active);

    // A second space under a budget the first one fills is refused
    INDEX_PAGES.set_budget_bytes((baseline + active) as u64);
    let mut other = ReaderSpace::default();
    let refused_reader = file.reader_in(1, 1024, &mut other);
    assert!(refused_reader.is_err_and(|e| is_refused(&e)));
    assert_eq!(other.reserved_bytes(), 0);
    INDEX_PAGES.set_budget_bytes(DEFAULT_BUDGET_BYTES);

    // A larger window grows the buffers, admitted before they grow
    let reader = file.reader_in(1, 4096, &mut space).unwrap();
    let grown = INDEX_PAGES.stats().charged_bytes - baseline;
    assert!(grown >= active + (4096 - 1024) * POS_ENTRY);
    reader.release_into(&mut space);
    assert_eq!(INDEX_PAGES.stats().charged_bytes - baseline, grown);

    drop(space);
    assert_eq!(
        INDEX_PAGES.stats().charged_bytes,
        baseline,
        "released with the buffers"
    );
}

#[test]
fn a_key_buffer_is_charged_while_it_holds_its_bytes() {
    use super::super::side_index::text_key_len;
    let _serial = SERIAL.lock();
    INDEX_PAGES.clear();
    let baseline = INDEX_PAGES.stats().charged_bytes;
    let long = "k".repeat(MAX_BYTE_KEY - 3);
    let len = text_key_len(long.as_bytes()).unwrap();
    let mut key = KeyBuffer::default();
    assert_eq!(key.text_range(long.as_bytes(), len), Some(len));
    let held = INDEX_PAGES.stats().charged_bytes - baseline;
    assert!(held >= 2 * len, "the key and its bound are charged");
    assert_eq!(key.reserved_bytes(), held);
    assert_eq!(key.bytes.capacity(), held, "charged at its capacity");

    // A shorter key reuses the bytes and their charge
    assert!(key.text(b"short", text_key_len(b"short").unwrap()));
    assert_eq!(key.bytes(), &[1, b's', b'h', b'o', b'r', b't', 0, 0]);
    assert_eq!(INDEX_PAGES.stats().charged_bytes - baseline, held);

    // A second buffer under a budget the first fills is refused, and
    // allocates nothing
    INDEX_PAGES.set_budget_bytes((baseline + held) as u64);
    let mut other = KeyBuffer::default();
    assert_eq!(other.text_range(long.as_bytes(), len), None);
    assert!(!other.text(long.as_bytes(), len));
    assert_eq!((other.bytes.capacity(), other.reserved_bytes()), (0, 0));
    INDEX_PAGES.set_budget_bytes(DEFAULT_BUDGET_BYTES);

    drop(key);
    assert_eq!(
        INDEX_PAGES.stats().charged_bytes,
        baseline,
        "released with the buffer"
    );
}

#[test]
fn a_page_is_charged_at_the_capacity_of_its_vectors_and_its_raw_bytes_only_while_parsed() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.sidx");
    let pairs: Vec<(u32, i64)> = (0..100_000u32).map(|p| (p, p as i64)).collect();
    build(&path, pairs, WORKSPACE);
    INDEX_PAGES.clear();
    let baseline = INDEX_PAGES.stats().charged_bytes;
    let directories = INDEX_DIRECTORIES.stats().charged_bytes;
    let file = IndexFile::open(&path, 7).unwrap();
    assert_eq!(
        INDEX_DIRECTORIES.stats().charged_bytes - directories,
        file.directory().bytes(),
        "the directory is charged to its own ledger"
    );
    assert_eq!(INDEX_PAGES.stats().charged_bytes, baseline);
    INDEX_PAGES.reset_peak();
    let key_page = INDEX_PAGES.load(&file, 1, PageKind::Keys, 0).unwrap();
    let PageContent::Keys { keys, ends } = key_page.content() else {
        panic!("key page")
    };
    assert_eq!(keys.len(), KEYS_PER_PAGE, "a full key page");
    assert_eq!(
        key_page.bytes(),
        keys.capacity() * 8 + ends.capacity() * 8,
        "charged at the vectors' capacity, not the encoded length"
    );
    assert_eq!(
        INDEX_PAGES.stats().charged_bytes,
        baseline + key_page.bytes(),
        "the raw bytes were released after the parse"
    );
    assert_eq!(
        INDEX_PAGES.stats().peak_bytes,
        baseline + key_page.bytes() + PAGE_BYTES,
        "the raw page was charged while it was parsed"
    );
    let pos_page = INDEX_PAGES.load(&file, 1, PageKind::Positions, 0).unwrap();
    let PageContent::Positions(positions) = pos_page.content() else {
        panic!("position page")
    };
    assert_eq!(pos_page.bytes(), positions.capacity() * 4);
    drop(key_page);
    drop(pos_page);
    drop(file);
    INDEX_PAGES.clear();
    assert_eq!(INDEX_PAGES.stats().charged_bytes, baseline);
}

#[test]
fn a_build_beyond_its_workspace_spills_runs_merges_them_upward_and_answers_the_same() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let small = dir.path().join("small.sidx");
    let large = dir.path().join("large.sidx");
    let pairs: Vec<(u32, i64)> = scattered(400_000, 20_011).collect();
    // The minimum plus this input's page metadata
    let workspace = MIN_WORKSPACE_BYTES + metadata_allowance(400_000);
    let a = build(&small, pairs.clone(), workspace);
    let b = build(&large, pairs, WORKSPACE);
    assert!(a.runs_spilled > MAX_FAN_IN, "{} runs", a.runs_spilled);
    assert!(a.merge_passes >= 2, "{} passes", a.merge_passes);
    assert!(a.max_fan_in <= MAX_FAN_IN);
    assert!(
        a.max_live_runs <= a.max_fan_in * 12,
        "{} runs alive at once with a fan-in of {}",
        a.max_live_runs,
        a.max_fan_in
    );
    assert!(
        a.workspace_peak <= workspace,
        "peak {} within the workspace {}",
        a.workspace_peak,
        workspace
    );
    assert_eq!(b.runs_spilled, 0);
    assert_eq!(b.merge_passes, 0);
    assert_eq!(
        std::fs::read(&small).unwrap()[HEADER_LEN as usize..],
        std::fs::read(&large).unwrap()[HEADER_LEN as usize..]
    );
    assert!(leftovers(dir.path()).is_empty());
    let err = build_side_file(
        &dir.path().join("tiny.sidx"),
        next_generation(),
        vec![ColumnInput {
            column: 1,
            identity: 1,
            domain: Domain::Integer,
            pairs: Box::new(std::iter::empty()),
        }],
        MIN_WORKSPACE_BYTES - 1,
    )
    .unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
}

/// The three shapes the review measured over the workspace, held to it
/// by the build's own ledger and checked against the allocator.
#[test]
fn a_workspace_bounds_the_whole_build_for_every_input_shape() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();

    // 1. One column of 1.2 million unique keys under the minimum: more
    //    than a thousand runs, merged upward as they come
    let path = dir.path().join("many-runs.sidx");
    let workspace = MIN_WORKSPACE_BYTES + metadata_allowance(1_200_000);
    #[cfg(not(feature = "jemalloc"))]
    let mark = counting::mark();
    let report = build_side_file(
        &path,
        next_generation(),
        vec![ColumnInput {
            column: 1,
            identity: 1,
            domain: Domain::Integer,
            pairs: Box::new(scattered(1_200_000, 1_200_001)),
        }],
        workspace,
    )
    .unwrap();
    #[cfg(not(feature = "jemalloc"))]
    {
        let peak = counting::peak_since(mark);
        assert!(
            peak <= workspace + ALLOC_SLACK,
            "many runs: allocator peak {peak} within {workspace} plus slack"
        );
    }
    assert!(report.runs_spilled > 1000, "{} runs", report.runs_spilled);
    assert!(report.workspace_peak <= workspace);
    assert!(
        report.max_live_runs <= report.max_fan_in * 12,
        "{} runs alive with fan-in {}",
        report.max_live_runs,
        report.max_fan_in
    );
    let file = IndexFile::open(&path, 10).unwrap();
    assert_eq!(
        file.equal(1, ((777u64 * 104_729) % 1_200_001) as i64)
            .unwrap()
            .map(|(s, e)| e - s),
        Some(1)
    );

    // 2. Three columns of 400,000 rows under 512 KiB: earlier columns'
    //    metadata counts against the later ones
    let path = dir.path().join("three.sidx");
    let workspace = 512 * 1024;
    #[cfg(not(feature = "jemalloc"))]
    let mark = counting::mark();
    let report = build_side_file(
        &path,
        next_generation(),
        (1..=3)
            .map(|c| ColumnInput {
                column: c,
                identity: u64::from(c),
                domain: Domain::Integer,
                pairs: Box::new(scattered(400_000, 65_521 + c as u64)),
            })
            .collect(),
        workspace,
    )
    .unwrap();
    #[cfg(not(feature = "jemalloc"))]
    {
        let peak = counting::peak_since(mark);
        assert!(
            peak <= workspace + ALLOC_SLACK,
            "three columns: allocator peak {peak} within {workspace} plus slack"
        );
    }
    assert!(
        report.workspace_peak <= workspace,
        "{}",
        report.workspace_peak
    );
    let file = IndexFile::open(&path, 11).unwrap();
    for c in 1..=3u64 {
        assert!(file
            .equal(c, ((5u64 * 104_729) % (65_521 + c)) as i64)
            .unwrap()
            .is_some());
    }

    // 3. An input without a size bound: a quarter of the workspace is
    //    kept for its metadata; the build either fits or refuses, and
    //    never allocates past the workspace
    let path = dir.path().join("unbounded.sidx");
    #[cfg(not(feature = "jemalloc"))]
    let mark = counting::mark();
    let result = build_side_file(
        &path,
        next_generation(),
        vec![ColumnInput {
            column: 1,
            identity: 1,
            domain: Domain::Integer,
            pairs: Box::new(Unbounded(scattered(4_194_304, 4_194_301))),
        }],
        MIN_WORKSPACE_BYTES,
    );
    #[cfg(not(feature = "jemalloc"))]
    {
        let peak = counting::peak_since(mark);
        assert!(
            peak <= MIN_WORKSPACE_BYTES + ALLOC_SLACK,
            "unbounded: allocator peak {peak} within {MIN_WORKSPACE_BYTES} plus slack"
        );
    }
    match result {
        Ok(report) => assert!(report.workspace_peak <= MIN_WORKSPACE_BYTES),
        Err(err) => {
            assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput, "{err}");
            assert!(!path.exists(), "nothing was published");
        }
    }
    assert!(
        leftovers(dir.path()).is_empty(),
        "{:?}",
        leftovers(dir.path())
    );
    // The same input with its bound given builds under a workspace that
    // holds its metadata
    let hinted = build_side_file(
        &path,
        next_generation(),
        vec![ColumnInput {
            column: 1,
            identity: 1,
            domain: Domain::Integer,
            pairs: Box::new(scattered(4_194_304, 4_194_301)),
        }],
        MIN_WORKSPACE_BYTES + metadata_allowance(4_194_304),
    )
    .unwrap();
    assert!(hinted.workspace_peak <= MIN_WORKSPACE_BYTES + metadata_allowance(4_194_304));
}

#[test]
fn a_failed_build_touches_nothing_but_its_own_directory() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("alpha.sidx");
    // A published file whose name looks like a build's leftovers, and
    // a stray file with the target's name as a prefix
    let lookalike = dir.path().join("alpha.sidx.run-backup.sidx");
    build(
        &lookalike,
        (0..500u32).map(|p| (p, p as i64)).collect(),
        WORKSPACE,
    );
    let stray = dir.path().join("alpha.sidx.tmp");
    std::fs::write(&stray, b"not ours").unwrap();
    SPILLS.with(|c| c.set(0));
    FAIL_SPILL.with(|f| f.set(Some(1)));
    let result = build_side_file(
        &path,
        next_generation(),
        vec![ColumnInput {
            column: 1,
            identity: 1,
            domain: Domain::Integer,
            pairs: Box::new(scattered(100_000, 100_003)),
        }],
        MIN_WORKSPACE_BYTES + metadata_allowance(100_000),
    );
    FAIL_SPILL.with(|f| f.set(None));
    assert!(result.is_err());
    assert!(!path.exists());
    assert!(
        IndexFile::open(&lookalike, 12)
            .unwrap()
            .equal(1, 7)
            .unwrap()
            .is_some(),
        "the published lookalike still answers"
    );
    assert_eq!(std::fs::read(&stray).unwrap(), b"not ours");
    assert!(
        std::fs::read_dir(dir.path()).unwrap().all(|e| !e
            .unwrap()
            .file_name()
            .to_string_lossy()
            .contains(".build-")),
        "the build's own directory is gone"
    );
    // A directory already standing where the build's would be is not
    // the build's: the build refuses and leaves it
    let generation = next_generation();
    let taken = dir.path().join(format!(
        "alpha.sidx.build-{}-{generation:x}",
        std::process::id()
    ));
    std::fs::create_dir(&taken).unwrap();
    std::fs::write(taken.join("out"), b"someone else's").unwrap();
    let err = build_side_file(
        &path,
        generation,
        vec![ColumnInput {
            column: 1,
            identity: 1,
            domain: Domain::Integer,
            pairs: Box::new(std::iter::empty()),
        }],
        WORKSPACE,
    )
    .unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::AlreadyExists);
    assert_eq!(std::fs::read(taken.join("out")).unwrap(), b"someone else's");
}

#[test]
fn a_relative_target_without_a_parent_builds_beside_itself_and_cleans_up() {
    let _serial = SERIAL.lock();
    // A bare name resolves to the current directory; the build is
    // refused after its directory was created, and nothing stays
    let name = format!("relative-{}.sidx", std::process::id());
    let path = Path::new(&name);
    let result = build_side_file(
        path,
        next_generation(),
        vec![ColumnInput {
            column: 1,
            identity: 1,
            domain: Domain::Integer,
            pairs: Box::new(Unbounded(scattered(4_194_304, 4_194_301))),
        }],
        MIN_WORKSPACE_BYTES,
    );
    assert!(result.is_err(), "refused for its metadata");
    let stale: Vec<String> = std::fs::read_dir(".")
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
        .filter(|n| n.starts_with(&name))
        .collect();
    assert!(stale.is_empty(), "{stale:?}");
    // And a bare name builds and is found where it was asked for
    build(
        path,
        (0..100u32).map(|p| (p, p as i64)).collect(),
        WORKSPACE,
    );
    assert!(IndexFile::open(path, 13)
        .unwrap()
        .equal(1, 7)
        .unwrap()
        .is_some());
    std::fs::remove_file(path).unwrap();
}

#[test]
fn the_directory_s_columns_are_taken_from_the_budget_before_they_are_allocated() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("many-columns.sidx");
    let empty = || {
        (1..=2000u32)
            .map(|c| ColumnInput {
                column: c,
                identity: u64::from(c),
                domain: Domain::Integer,
                pairs: Box::new(std::iter::empty()),
            })
            .collect::<Vec<_>>()
    };
    // Under the minimum the 2,000 slots do not fit beside the buffers:
    // refused before anything is allocated or created
    #[cfg(not(feature = "jemalloc"))]
    let mark = counting::mark();
    let err = build_side_file(&path, next_generation(), empty(), MIN_WORKSPACE_BYTES).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput, "{err}");
    #[cfg(not(feature = "jemalloc"))]
    assert!(
        counting::peak_since(mark) <= 2000 * std::mem::size_of::<ColumnInput<'_>>() + ALLOC_SLACK,
        "nothing beyond the inputs was allocated"
    );
    assert!(leftovers(dir.path()).is_empty());
    // With room for the slots they build within the budget
    let slots = 2000 * COLUMN_SLOT_BYTES;
    let workspace = MIN_WORKSPACE_BYTES + slots + 2000 * metadata_allowance(0);
    #[cfg(not(feature = "jemalloc"))]
    let mark = counting::mark();
    let report = build_side_file(&path, next_generation(), empty(), workspace).unwrap();
    #[cfg(not(feature = "jemalloc"))]
    {
        let peak = counting::peak_since(mark);
        assert!(
            peak <= workspace + 2000 * std::mem::size_of::<ColumnInput<'_>>() + ALLOC_SLACK,
            "many columns: allocator peak {peak} within {workspace} plus the inputs and slack"
        );
    }
    assert!(report.workspace_peak <= workspace);
    let file = IndexFile::open(&path, 14).unwrap();
    assert_eq!(file.directory().columns.len(), 2000);
}

#[test]
fn a_fixed_workspace_holds_while_the_input_grows() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let workspace = 512 * 1024;
    for rows in [50_000u32, 200_000, 800_000] {
        let path = dir.path().join(format!("{rows}.sidx"));
        let report = build(&path, scattered(rows, 65_521).collect(), workspace);
        assert!(
            report.workspace_peak <= workspace,
            "{rows} rows: peak {} within {workspace}",
            report.workspace_peak
        );
        assert!(report.max_fan_in <= MAX_FAN_IN);
        let file = IndexFile::open(&path, 8).unwrap();
        let probe_key = (12_345u64 * 104_729) % 65_521;
        let (start, end) = file.equal(1, probe_key as i64).unwrap().unwrap();
        assert_eq!(
            (end - start) as usize,
            (0..rows)
                .filter(|p| (*p as u64 * 104_729) % 65_521 == probe_key)
                .count()
        );
    }
    assert!(leftovers(dir.path()).is_empty());
}

#[test]
fn a_failed_spill_and_a_failed_finish_leave_no_temporary_file() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.sidx");
    build(
        &path,
        (0..1000u32).map(|p| (p, p as i64)).collect(),
        WORKSPACE,
    );
    let published = std::fs::read(&path).unwrap();
    // The second spill fails after the first succeeded
    SPILLS.with(|c| c.set(0));
    FAIL_SPILL.with(|f| f.set(Some(2)));
    let pairs: Vec<(u32, i64)> = (0..300_000u32).map(|p| (p, (p % 1000) as i64)).collect();
    let result = build_side_file(
        &path,
        next_generation(),
        vec![ColumnInput {
            column: 1,
            identity: 1,
            domain: Domain::Integer,
            pairs: Box::new(pairs.clone().into_iter()),
        }],
        MIN_WORKSPACE_BYTES + metadata_allowance(300_000),
    );
    FAIL_SPILL.with(|f| f.set(None));
    assert!(result.is_err(), "the second spill fails");
    assert!(
        leftovers(dir.path()).is_empty(),
        "{:?}",
        leftovers(dir.path())
    );
    assert_eq!(
        std::fs::read(&path).unwrap(),
        published,
        "the published file is untouched"
    );

    // The final rename fails: the destination is a directory
    let blocked = dir.path().join("blocked.sidx");
    std::fs::create_dir(&blocked).unwrap();
    let result = build_side_file(
        &blocked,
        next_generation(),
        vec![ColumnInput {
            column: 1,
            identity: 1,
            domain: Domain::Integer,
            pairs: Box::new(pairs.into_iter()),
        }],
        WORKSPACE,
    );
    assert!(result.is_err());
    assert!(
        leftovers(dir.path()).is_empty(),
        "{:?}",
        leftovers(dir.path())
    );
    INDEX_PAGES.clear();
}

#[test]
fn a_corrupt_page_fails_alone_and_a_corrupt_directory_fails_the_open() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.sidx");
    let pairs: Vec<(u32, i64)> = (0..30_000u32).map(|p| (p, (p % 5000) as i64)).collect();
    build(&path, pairs, WORKSPACE);
    let good = std::fs::read(&path).unwrap();
    let file = IndexFile::open(&path, 3).unwrap();
    let second_pos_page = file.directory().entry(1).unwrap().pos_pages[1].offset as usize + 10;
    let mut bad = good.clone();
    bad[second_pos_page] ^= 0xff;
    std::fs::write(&path, &bad).unwrap();
    INDEX_PAGES.clear();
    // Key 1 lives in the first position page, key 1366 in the second
    let range = file.equal(1, 1).unwrap().unwrap();
    assert_eq!(
        all_positions(&file, range, 100).len(),
        6,
        "the first page is intact"
    );
    let range = file.equal(1, 1366).unwrap().unwrap();
    let mut cursor = file.cursor(1, range, 100).unwrap();
    let first = cursor.next_window().map(|w| w.map(|w| w.len()));
    let err = first.unwrap_err();
    assert!(err.to_string().contains("checksum"), "{err}");
    let mut bad_dir = good.clone();
    let len = bad_dir.len();
    bad_dir[len - FOOTER_LEN as usize - 3] ^= 0x01;
    std::fs::write(&path, &bad_dir).unwrap();
    let err = match IndexFile::open(&path, 3) {
        Err(err) => err,
        Ok(_) => panic!("a corrupt directory opened"),
    };
    assert!(err.to_string().contains("directory checksum"), "{err}");
    std::fs::write(&path, &good[..good.len() - 5]).unwrap();
    assert!(IndexFile::open(&path, 3).is_err());
}

/// A window that fails to read is no window: the walk stays where it
/// began, reports the same remainder, and once the file is repaired
/// the same walk yields every position once
#[test]
fn a_failed_window_is_retried_without_repeating_positions() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.sidx");
    build(
        &path,
        (0..20_000u32).map(|p| (p, 1i64)).collect(),
        WORKSPACE,
    );
    let file = Arc::new(IndexFile::open(&path, 3).unwrap());
    let good = std::fs::read(&path).unwrap();
    let mut bad = good.clone();
    let second_page = file.directory().entry(1).unwrap().pos_pages[1].offset as usize + 10;
    bad[second_page] ^= 0xff;
    std::fs::write(&path, &bad).unwrap();
    INDEX_PAGES.clear();
    let mut walk = SidePlan::new(Arc::clone(&file), 1, (4096, 10_000))
        .walk(4096)
        .unwrap();
    // The pages come through the reader's own buffers, not the cache
    let charged = INDEX_PAGES.stats().charged_bytes;
    INDEX_PAGES.set_budget_bytes(charged as u64);
    let err = walk.next_position().unwrap_err();
    assert!(err.to_string().contains("checksum"), "{err}");
    assert_eq!(walk.remaining(), 5904, "the walk stayed where it began");
    std::fs::write(&path, &good).unwrap();
    let mut got = Vec::new();
    while let Some(position) = walk.next_position().unwrap() {
        got.push(position);
    }
    drop(walk);
    INDEX_PAGES.set_budget_bytes(DEFAULT_BUDGET_BYTES);
    INDEX_PAGES.clear();
    assert_eq!(got.len(), 5904);
    let unique: std::collections::BTreeSet<usize> = got.iter().copied().collect();
    assert_eq!(unique.len(), 5904, "every position once");
    assert_eq!(got[0], 4096);
}

/// A refill that fails after a window was served: the walk reports the
/// remainder from the window's end and, repaired, yields the rest once
#[test]
fn a_failed_refill_after_a_served_window_keeps_the_remainder() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.sidx");
    build(
        &path,
        (0..20_000u32).map(|p| (p, 1i64)).collect(),
        WORKSPACE,
    );
    let file = Arc::new(IndexFile::open(&path, 3).unwrap());
    let good = std::fs::read(&path).unwrap();
    let mut bad = good.clone();
    let second_page = file.directory().entry(1).unwrap().pos_pages[1].offset as usize + 10;
    bad[second_page] ^= 0xff;
    INDEX_PAGES.clear();
    let mut walk = SidePlan::new(Arc::clone(&file), 1, (0, 20_000))
        .walk(4096)
        .unwrap();
    let charged = INDEX_PAGES.stats().charged_bytes;
    INDEX_PAGES.set_budget_bytes(charged as u64);
    let mut got = Vec::new();
    for _ in 0..4096 {
        got.push(walk.next_position().unwrap().unwrap());
    }
    assert_eq!(walk.remaining(), 15_904);
    std::fs::write(&path, &bad).unwrap();
    let err = walk.next_position().unwrap_err();
    assert!(err.to_string().contains("checksum"), "{err}");
    assert_eq!(
        walk.remaining(),
        15_904,
        "the failed refill changed nothing"
    );
    std::fs::write(&path, &good).unwrap();
    while let Some(position) = walk.next_position().unwrap() {
        got.push(position);
    }
    drop(walk);
    INDEX_PAGES.set_budget_bytes(DEFAULT_BUDGET_BYTES);
    INDEX_PAGES.clear();
    assert_eq!(got.len(), 20_000);
    let unique: std::collections::BTreeSet<usize> = got.iter().copied().collect();
    assert_eq!(unique.len(), 20_000, "every position once");
}

/// A directory read once groups the generations by volume; the newest
/// that opens is attached and a newer one that does not open stays
#[test]
fn side_files_are_grouped_by_volume_and_an_unreadable_newer_one_stays() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let volume = dir.path().join("vol_1.vol");
    let other = dir.path().join("vol_2.vol");
    build(
        &side_path(&volume),
        (0..10u32).map(|p| (p, 1i64)).collect(),
        WORKSPACE,
    );
    build(
        &side_path_for(&volume, 9),
        (0..10u32).map(|p| (p, 2i64)).collect(),
        WORKSPACE,
    );
    build(
        &side_path(&other),
        (0..10u32).map(|p| (p, 3i64)).collect(),
        WORKSPACE,
    );
    let files = SideFiles::in_dir(dir.path());
    assert_eq!(files.of(&volume).len(), 2);
    assert_eq!(files.of(&other).len(), 1);
    assert!(files.of(&dir.path().join("vol_3.vol")).is_empty());
    INDEX_PAGES.clear();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let newer = side_path_for(&volume, 9);
        std::fs::set_permissions(&newer, std::fs::Permissions::from_mode(0o000)).unwrap();
        let attached = files.open_for(&volume, 1).unwrap();
        assert!(
            attached.equal(1, 1).unwrap().is_some(),
            "the older generation serves"
        );
        drop(attached);
        assert!(
            newer.exists(),
            "the newer generation stays for a later open"
        );
        std::fs::set_permissions(&newer, std::fs::Permissions::from_mode(0o644)).unwrap();
    }
    let attached = SideFiles::in_dir(dir.path()).open_for(&volume, 1).unwrap();
    assert!(
        attached.equal(1, 2).unwrap().is_some(),
        "the newest generation"
    );
    drop(attached);
    assert!(!side_path(&volume).exists(), "the older generation went");
    assert!(side_path(&other).exists(), "the other volume's file stays");
}

#[test]
fn a_replacement_is_a_new_file_and_the_old_holder_keeps_its_own() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.sidx");
    build(
        &path,
        (0..1000u32).map(|p| (p, p as i64)).collect(),
        WORKSPACE,
    );
    let old = IndexFile::open(&path, 4).unwrap();
    // A replacement is a file of its own generation's name: the old
    // holder keeps its own file, through the cache and on its own
    // buffers alike
    let replacement = side_path_for(&dir.path().join("v.vol"), 7);
    build(
        &replacement,
        (0..1000u32).map(|p| (p, (p * 2) as i64)).collect(),
        WORKSPACE,
    );
    INDEX_PAGES.clear();
    assert_eq!(old.equal(1, 5).unwrap(), Some((5, 6)));
    let new = IndexFile::open(&replacement, 4).unwrap();
    assert_ne!(new.generation(), old.generation());
    assert_eq!(new.equal(1, 5).unwrap(), None);
    assert!(new.equal(1, 10).unwrap().is_some());
    let mut reader = Arc::new(old).reader(1, 100).unwrap();
    INDEX_PAGES.set_budget_bytes(INDEX_PAGES.stats().charged_bytes as u64);
    INDEX_PAGES.clear();
    assert_eq!(reader.equal(5).unwrap(), Some((5, 6)), "on its own buffers");
    reader.walk((0, 1000));
    assert_eq!(reader.next_window().unwrap().map(|w| w.len()), Some(100));
    drop(reader);
    INDEX_PAGES.set_budget_bytes(DEFAULT_BUDGET_BYTES);
    INDEX_PAGES.clear();
    // Beside a volume, the newest generation is the one attached
    let volume = dir.path().join("v.vol");
    let attached = SideFiles::in_dir(dir.path()).open_for(&volume, 4).unwrap();
    assert_eq!(attached.generation(), new.generation());
    assert_eq!(side_stem(&replacement).as_deref(), Some("v"));
}

#[test]
fn a_held_page_stays_charged_after_its_eviction_and_the_budget_is_honoured_otherwise() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.sidx");
    let pairs: Vec<(u32, i64)> = (0..200_000u32).map(|p| (p, (p % 40_000) as i64)).collect();
    build(&path, pairs, WORKSPACE);
    INDEX_PAGES.clear();
    let baseline = INDEX_PAGES.stats();
    let file = IndexFile::open(&path, 5).unwrap();
    // A budget of three pages above the baseline
    INDEX_PAGES.set_budget_bytes((baseline.charged_bytes + 3 * PAGE_BYTES) as u64);
    let held = INDEX_PAGES.load(&file, 1, PageKind::Positions, 0).unwrap();
    let held_bytes = held.bytes();
    let before = INDEX_PAGES.stats();
    for page in 1..12 {
        INDEX_PAGES
            .load(&file, 1, PageKind::Positions, page)
            .unwrap();
    }
    let after = INDEX_PAGES.stats();
    assert!(
        after.evictions > before.evictions,
        "pages were evicted to stay in budget"
    );
    assert!(
        after.charged_bytes as u64 <= after.budget_bytes,
        "charged {} within budget {}",
        after.charged_bytes,
        after.budget_bytes
    );
    assert!(
        after.charged_bytes >= baseline.charged_bytes + held_bytes,
        "the held page's bytes are still charged"
    );
    // Lowering the budget under the held page revokes nothing; a load
    // that cannot fit beside it is refused and counted, and answered
    // again once the budget allows
    let refused_before = after.refused;
    INDEX_PAGES.set_budget_bytes(baseline.charged_bytes as u64);
    let stats = INDEX_PAGES.stats();
    assert!(
        stats.charged_bytes >= baseline.charged_bytes + held_bytes,
        "a held page cannot be evicted"
    );
    let err = match INDEX_PAGES.load(&file, 1, PageKind::Positions, 20) {
        Err(err) => err,
        Ok(_) => panic!("a load over the budget with nothing to evict was granted"),
    };
    assert!(is_refused(&err), "{err}");
    assert_eq!(INDEX_PAGES.stats().refused, refused_before + 1);
    assert_eq!(
        INDEX_PAGES.stats().charged_bytes,
        stats.charged_bytes,
        "a refused load charged nothing"
    );
    INDEX_PAGES.set_budget_bytes((baseline.charged_bytes + 3 * PAGE_BYTES) as u64);
    INDEX_PAGES.load(&file, 1, PageKind::Positions, 20).unwrap();
    drop(held);
    drop(file);
    INDEX_PAGES.clear();
    INDEX_PAGES.set_budget_bytes(DEFAULT_BUDGET_BYTES);
    assert_eq!(
        INDEX_PAGES.stats().charged_bytes,
        baseline.charged_bytes,
        "everything released"
    );
}

#[test]
fn a_shown_key_walk_charges_its_key_copies_and_a_refusal_hands_on_no_key() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.sidx");
    let pairs: Vec<(u32, i64)> = (0..200_000u32).map(|p| (p, (p % 40_000) as i64)).collect();
    build(&path, pairs, WORKSPACE);
    INDEX_PAGES.clear();
    let baseline = INDEX_PAGES.stats().charged_bytes;
    let file = Arc::new(IndexFile::open(&path, 5).unwrap());
    let reader = file.reader(1, 1).unwrap();
    INDEX_PAGES.set_budget_bytes(INDEX_PAGES.stats().charged_bytes as u64);
    let mut keys = 0;
    let err = reader
        .each_shown_key(|_| true, |_| keys += 1, |_| true)
        .unwrap_err();
    assert!(is_refused(&err), "{err}");
    assert_eq!(keys, 0, "a refused walk hands on no key");
    INDEX_PAGES.set_budget_bytes(DEFAULT_BUDGET_BYTES);
    let before = INDEX_PAGES.stats().charged_bytes;
    let mut least = usize::MAX;
    let shown = reader
        .each_shown_key(
            |p| p % 2 == 0,
            |_| {
                keys += 1;
                least = least.min(INDEX_PAGES.stats().charged_bytes);
            },
            |_| true,
        )
        .unwrap();
    assert_eq!((shown, keys), (100_000, 20_000), "the even keys' positions");
    let copies = KEYS_PER_PAGE * (std::mem::size_of::<i64>() + std::mem::size_of::<u64>());
    assert!(
        least >= before + copies,
        "charged {least} while the walk runs, at least {before} + {copies} for the copies"
    );
    drop(reader);
    drop(file);
    INDEX_PAGES.clear();
    assert_eq!(
        INDEX_PAGES.stats().charged_bytes,
        baseline,
        "everything released"
    );
}

#[test]
fn statistics_reservations_and_evictions_do_not_wait_on_each_other() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.sidx");
    let pairs: Vec<(u32, i64)> = (0..200_000u32).map(|p| (p, (p % 40_000) as i64)).collect();
    build(&path, pairs, WORKSPACE);
    INDEX_PAGES.clear();
    let file = Arc::new(IndexFile::open(&path, 9).unwrap());
    INDEX_PAGES.set_budget_bytes((INDEX_PAGES.stats().charged_bytes + 2 * PAGE_BYTES) as u64);
    let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut workers = Vec::new();
    for w in 0..4usize {
        let file = Arc::clone(&file);
        let done = Arc::clone(&done);
        workers.push(std::thread::spawn(move || {
            let mut i = 0usize;
            while !done.load(Ordering::Relaxed) {
                match w % 2 {
                    0 => {
                        let _ = INDEX_PAGES.stats();
                        let _ = INDEX_PAGES.reserve(1);
                    }
                    _ => {
                        let page = (i * 7 + w) % 12;
                        // Refused under the two-page budget at times
                        let _ = INDEX_PAGES.load(&file, 1, PageKind::Positions, page);
                        if i.is_multiple_of(50) {
                            INDEX_PAGES.clear();
                        }
                    }
                }
                i += 1;
            }
        }));
    }
    std::thread::sleep(std::time::Duration::from_millis(500));
    done.store(true, Ordering::Relaxed);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    for worker in workers {
        while !worker.is_finished() {
            assert!(
                    std::time::Instant::now() < deadline,
                    "a worker is still blocked after the stop: statistics, reservations and evictions wait on each other"
                );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        worker.join().unwrap();
    }
    drop(file);
    INDEX_PAGES.clear();
    INDEX_PAGES.set_budget_bytes(DEFAULT_BUDGET_BYTES);
}

#[test]
fn a_build_is_refused_while_the_others_hold_the_builds_budget() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.sidx");
    let baseline = INDEX_BUILDS.stats();
    INDEX_BUILDS.set_budget_bytes((baseline.charged_bytes + WORKSPACE) as u64);
    // Another build holds one byte of the budget: this one does not fit
    // whole, creates nothing and is counted
    let other = INDEX_BUILDS.try_charge(1).unwrap();
    let err = build_side_file(
        &path,
        next_generation(),
        vec![ColumnInput {
            column: 1,
            identity: 1,
            domain: Domain::Integer,
            pairs: Box::new(scattered(1000, 97)),
        }],
        WORKSPACE,
    )
    .unwrap_err();
    assert!(is_refused(&err), "{err}");
    assert!(!path.exists());
    assert!(leftovers(dir.path()).is_empty());
    assert_eq!(INDEX_BUILDS.stats().refused, baseline.refused + 1);
    drop(other);
    // With the budget free it builds, holding its whole workspace
    // meanwhile and releasing it after
    INDEX_BUILDS.reset_peak();
    build(&path, scattered(1000, 97).collect(), WORKSPACE);
    assert_eq!(
        INDEX_BUILDS.stats().peak_bytes,
        baseline.charged_bytes + WORKSPACE
    );
    assert_eq!(INDEX_BUILDS.stats().charged_bytes, baseline.charged_bytes);
    INDEX_BUILDS.set_budget_bytes(DEFAULT_BUILD_BUDGET_BYTES);
}

#[test]
fn a_column_records_the_identity_it_was_built_for() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.sidx");
    build_side_file(
        &path,
        next_generation(),
        vec![
            ColumnInput {
                column: 1,
                identity: 41,
                domain: Domain::Integer,
                pairs: Box::new(scattered(1000, 97)),
            },
            ColumnInput {
                column: 2,
                identity: 0,
                domain: Domain::Integer,
                pairs: Box::new(scattered(1000, 89)),
            },
        ],
        WORKSPACE,
    )
    .unwrap();
    let file = IndexFile::open(&path, 15).unwrap();
    assert!(file.covers(41, &[1], Capability::Equality));
    assert!(file.covers(41, &[1], Capability::Range));
    assert!(
        !file.covers(42, &[1], Capability::Equality),
        "another index's identity"
    );
    assert!(
        !file.covers(41, &[3], Capability::Equality),
        "the entry is over another column"
    );
    assert!(
        !file.covers(0, &[2], Capability::Equality),
        "an entry without an identity covers nothing"
    );
    // Every open of the same path reads through the one handle
    let again = IndexFile::open(&path, 15).unwrap();
    assert!(Arc::ptr_eq(file.handle(), again.handle()));
    // A file of the previous format is not opened: its columns carry
    // no identity, and the volume is uncovered until rewritten
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[4..8].copy_from_slice(&3u32.to_le_bytes());
    std::fs::write(&path, &bytes).unwrap();
    let err = match IndexFile::open(&path, 15) {
        Err(err) => err,
        Ok(_) => panic!("a VERSION 3 side file opened"),
    };
    assert!(err.to_string().contains("version"), "{err}");
}

#[test]
fn a_version_5_file_is_still_served() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.sidx");
    build(&path, scattered(20_000, 977).collect(), WORKSPACE);
    let built = Arc::new(IndexFile::open(&path, 41).unwrap());
    let key = (5 * 104_729) % 977;
    let want = built.equal(1, key).unwrap().expect("the key is present");
    let want_positions = all_positions_of(&built, 1, want);
    drop(built);
    rewrite_as_legacy(&path);
    let old = Arc::new(IndexFile::open(&path, 42).unwrap());
    let entry = old.directory().entry(1).unwrap();
    assert_eq!(entry.domain, None, "a version 5 entry records no domain");
    assert!(old.covers(1, &[1], Capability::Equality));
    assert!(old.covers(1, &[1], Capability::Range));
    let got = old.equal(1, key).unwrap().expect("the key is present");
    assert_eq!(all_positions_of(&old, 1, got), want_positions);
}

#[test]
fn two_indexes_on_one_column_are_read_apart() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.sidx");
    build_side_file(
        &path,
        next_generation(),
        vec![
            ColumnInput {
                column: 1,
                identity: 7,
                domain: Domain::Integer,
                pairs: Box::new((0..100u32).map(|p| (p, p as i64))),
            },
            ColumnInput {
                column: 1,
                identity: 9,
                domain: Domain::Integer,
                pairs: Box::new((0..100u32).map(|p| (99 - p, 1000 + p as i64))),
            },
        ],
        WORKSPACE,
    )
    .unwrap();
    let file = Arc::new(IndexFile::open(&path, 31).unwrap());
    assert!(file.covers(7, &[1], Capability::Equality));
    assert!(file.covers(9, &[1], Capability::Equality));
    // The first entry's pages are cached before the second is read
    let a = file.equal(7, 5).unwrap().expect("key 5 in the first index");
    assert_eq!(all_positions_of(&file, 7, a), [5]);
    assert_eq!(
        file.equal(9, 5).unwrap(),
        None,
        "the second index has no key 5"
    );
    let b = file
        .equal(9, 1005)
        .unwrap()
        .expect("key 1005 in the second index");
    assert_eq!(all_positions_of(&file, 9, b), [94]);
    let mut reader = file.reader(9, 16).unwrap();
    let range = reader
        .equal(1005)
        .unwrap()
        .expect("the reader finds it too");
    reader.walk(range);
    assert_eq!(reader.next_window().unwrap(), Some(&[94u32][..]));
}

fn all_positions_of(file: &IndexFile, identity: u64, range: (u64, u64)) -> Vec<u32> {
    let mut cursor = file.cursor(identity, range, 64).unwrap();
    let mut out = Vec::new();
    while let Some(w) = cursor.next_window().unwrap() {
        out.extend_from_slice(w);
    }
    out
}

/// A file-backed volume of `rows` integer rows in two columns, its
/// blocks compressed on disk, so the side build decodes its input
fn file_backed(dir: &Path, rows: usize) -> (super::super::writer::FrozenVolume, PathBuf) {
    use crate::core::{DataType, SchemaBuilder};
    let schema = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .column("k", DataType::Integer, false, false)
        .build();
    let ids: Vec<i64> = (0..rows as i64).collect();
    let keys: Vec<i64> = ids.iter().map(|i| (i * 104_729) % 65_521).collect();
    let nulls = vec![false; rows];
    let mut writer =
        super::super::output::VolumeFileWriter::new(&dir.join("t"), 1, &schema, rows, true)
            .unwrap();
    writer
        .append_typed(
            &ids,
            &[
                super::super::writer::TypedCells::Int64 {
                    values: &ids,
                    nulls: &nulls,
                },
                super::super::writer::TypedCells::Int64 {
                    values: &keys,
                    nulls: &nulls,
                },
            ],
        )
        .unwrap();
    let (volume, path) = writer.finish().unwrap();
    assert!(
        volume.columns.resident(1).is_none(),
        "the column is on disk"
    );
    (volume, path)
}

fn integer_target(column: usize, identity: u64) -> [SideTarget; 1] {
    [SideTarget {
        identity,
        kind: KeyKind::OrderedI64,
        components: smallvec::smallvec![(column, Domain::Integer)],
    }]
}

#[test]
fn a_legacy_entry_is_copied_with_its_components_and_heavy_keys() {
    let _serial = SERIAL.lock();
    for version in [VERSION_WITHOUT_HEAVY_KEYS, VERSION_WITH_HEAVY_KEYS] {
        let dir = tempfile::tempdir().unwrap();
        let (first, second) = (dir.path().join("a.sidx"), dir.path().join("b.sidx"));
        // Key 7 holds a third of the positions, key 8 a tenth
        let skewed = (0..60_000u32).map(|p| {
            let key = match p % 30 {
                0..10 => 7,
                10..13 => 8,
                _ => p as i64 + 100,
            };
            (p, key)
        });
        build_side_file(
            &first,
            next_generation(),
            vec![ColumnInput {
                column: 1,
                identity: 11,
                domain: Domain::Integer,
                pairs: Box::new(skewed),
            }],
            WORKSPACE,
        )
        .unwrap();
        let built = IndexFile::open(&first, 1).unwrap();
        let heavy = built.directory().entry(11).unwrap().heavy_keys.clone();
        assert_eq!(heavy.as_ref().map(Vec::len), Some(2));
        let want = all_positions_of(&built, 11, built.equal(11, 8).unwrap().unwrap());
        drop(built);
        rewrite_in_legacy_layout(&first, version);
        let earlier = IndexFile::open(&first, 2).unwrap();
        let old = earlier.directory().entry(11).unwrap();
        assert_eq!(old.domain, None);
        assert_eq!(old.heavy_keys.is_some(), version == VERSION_WITH_HEAVY_KEYS);
        let [a] = integer_target(1, 11);
        let mut fresh = two_columns();
        fresh.retain(|c| c.identity == 22);
        build_with_copies(&second, &[(&earlier, &a)], fresh).unwrap();
        drop(earlier);
        let copied = IndexFile::open(&second, 3).unwrap();
        let entry = copied.directory().entry(11).unwrap();
        assert_eq!(entry.heavy_keys, heavy, "version {version}");
        assert_eq!(entry.domain, Some(Domain::Integer));
        assert_eq!(entry.components, [(1, Domain::Integer)]);
        assert!(copied.records(&a));
        let got = copied.equal(11, 8).unwrap().unwrap();
        assert_eq!(all_positions_of(&copied, 11, got), want);
        assert!(copied.directory().entry(22).is_some());
    }
}

/// `file_backed` with a BOOLEAN column f, true on one row in a thousand,
/// whose groups decode to an eighth of the integer column's
fn file_backed_with_flag(dir: &Path, rows: usize) -> (super::super::writer::FrozenVolume, PathBuf) {
    use super::super::writer::TypedCells;
    use crate::core::{DataType, SchemaBuilder};
    let schema = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .column("k", DataType::Integer, false, false)
        .column("f", DataType::Boolean, false, false)
        .build();
    let ids: Vec<i64> = (0..rows as i64).collect();
    let keys: Vec<i64> = ids.iter().map(|i| (i * 104_729) % 65_521).collect();
    let flags: Vec<bool> = ids.iter().map(|i| i % 1000 == 7).collect();
    let nulls = vec![false; rows];
    let mut writer =
        super::super::output::VolumeFileWriter::new(&dir.join("t"), 1, &schema, rows, true)
            .unwrap();
    let int = |values| TypedCells::Int64 {
        values,
        nulls: &nulls,
    };
    let flag = TypedCells::Boolean {
        values: &flags,
        nulls: &nulls,
    };
    writer
        .append_typed(&ids, &[int(&ids), int(&keys), flag])
        .unwrap();
    writer.finish().unwrap()
}

#[test]
fn a_legacy_entry_the_budget_cannot_rebuild_is_kept_while_another_is_added() {
    let _serial = SERIAL.lock();
    for version in [VERSION_WITHOUT_HEAVY_KEYS, VERSION_WITH_HEAVY_KEYS] {
        let dir = tempfile::tempdir().unwrap();
        let rows = 131_072;
        let (volume, path) = file_backed_with_flag(dir.path(), rows);
        let [a] = integer_target(1, 41);
        let b = SideTarget {
            identity: 42,
            kind: KeyKind::OrderedI64,
            components: smallvec::smallvec![(2, Domain::Boolean)],
        };
        build_side_for(&volume, &path, 1, std::slice::from_ref(&a))
            .unwrap()
            .expect("A built");
        rewrite_in_legacy_layout(&side_path(&path), version);
        let earlier = IndexFile::open(&side_path(&path), 1).unwrap();
        let key = (5 * 104_729) % 65_521;
        let want = all_positions_of(&earlier, 41, earlier.equal(41, key).unwrap().unwrap());
        // Room for B and A's copy, not for decoding A's column again
        let (input_b, input_a) = (decode_allowance(&volume, 2), decode_allowance(&volume, 1));
        let copy = PAGE_BYTES + copied_bytes(earlier.directory().entry(41).unwrap(), &a);
        let cap = input_b + least_workspace(rows, (1, 0)) + copy;
        let rebuild = input_a.max(input_b) + least_workspace(rows, (2, 0));
        assert!(rebuild > cap, "A cannot be rebuilt: {rebuild} within {cap}");
        let wanted = [a.clone(), b.clone()];
        let staged =
            match stage_side_for(&volume, &path, 1, &wanted, Some(cap), Some(&earlier)).unwrap() {
                SideBuild::Built(staged) => staged,
                _ => panic!("version {version}: refused although A can be copied"),
            };
        let built = staged.open().unwrap();
        assert!(built.records(&a) && built.records(&b));
        assert!(advances(&built, Some(&earlier), &wanted));
        drop(built);
        let published = dir.path().join("published.sidx");
        drop(staged.publish(&published, 2).unwrap());
        let reopened = IndexFile::open(&published, 3).unwrap();
        let got = reopened.equal(41, key).unwrap().unwrap();
        assert_eq!(all_positions_of(&reopened, 41, got), want);
        let flagged = reopened.equal(42, 1).unwrap().unwrap();
        let want_flagged: Vec<u32> = (0..rows as u32).filter(|i| i % 1000 == 7).collect();
        assert_eq!(all_positions_of(&reopened, 42, flagged), want_flagged);
    }
}

#[test]
fn the_input_s_decode_is_admitted_with_the_build_and_the_allocation_stays_within_it() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let (volume, path) = file_backed(dir.path(), 131_072);
    let identity = 41u64;
    // No group cache: every decode is the build's own allocation. The
    // cache is process global; the guard holds its lock and puts the
    // default back, on a panic too
    let _cache = super::super::group_cache::test_budget::hold(0);
    let baseline = INDEX_BUILDS.stats();
    // A budget under the input's decode: refused before anything is
    // decoded or written
    let input = decode_allowance(&volume, 1);
    assert!(input > 131_072 * 8, "{input} bytes for a group's decode");
    INDEX_BUILDS.set_budget_bytes((baseline.charged_bytes + input / 2) as u64);
    let refused = build_side_for(&volume, &path, 1, &integer_target(1, identity)).unwrap();
    assert!(refused.is_none());
    assert_eq!(INDEX_BUILDS.stats().refused, baseline.refused + 1);
    assert!(!side_path(&path).exists());
    // A budget of exactly the input's decode and the least workspace:
    // admitted whole, and the build's allocation stays within it
    let share = input + MIN_WORKSPACE_BYTES + metadata_allowance(131_072) + COLUMN_SLOT_BYTES;
    INDEX_BUILDS.set_budget_bytes((baseline.charged_bytes + share) as u64);
    INDEX_BUILDS.reset_peak();
    #[cfg(not(feature = "jemalloc"))]
    let mark = counting::mark();
    let side = build_side_for(&volume, &path, 1, &integer_target(1, identity))
        .unwrap()
        .expect("built");
    let admitted = INDEX_BUILDS.stats().peak_bytes - baseline.charged_bytes;
    #[cfg(not(feature = "jemalloc"))]
    {
        let peak = counting::peak_since(mark);
        assert!(
            peak <= admitted + side.directory().bytes() + 2 * ALLOC_SLACK,
            "allocator peak {peak} within the admitted {admitted} plus the directory and slack"
        );
    }
    assert_eq!(
        admitted, share,
        "the input's decode and the workspace share the admission"
    );
    assert_eq!(
        side.equal(identity, (7 * 104_729) % 65_521)
            .unwrap()
            .map(|(s, e)| e - s),
        Some(3)
    );
    assert_eq!(
        INDEX_BUILDS.stats().charged_bytes,
        baseline.charged_bytes,
        "workspace and input released"
    );
    drop(side);
    INDEX_BUILDS.set_budget_bytes(DEFAULT_BUILD_BUDGET_BYTES);
}

#[test]
fn a_volume_that_cannot_be_read_fails_its_side_build_as_the_caller_s_error() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let (volume, path) = file_backed(dir.path(), 1_000);
    let identity = 41u64;
    std::fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(0)
        .unwrap();
    let failed_before = BUILDS_FAILED.load(Ordering::Relaxed);
    let err = match build_side_for(&volume, &path, 1, &integer_target(1, identity)) {
        Err(err) => err,
        Ok(_) => panic!("a volume that cannot be read built a side file"),
    };
    assert!(!is_refused(&err), "{err}");
    assert!(!side_path(&path).exists(), "no short side file is left");
    assert_eq!(
        BUILDS_FAILED.load(Ordering::Relaxed),
        failed_before,
        "the volume's error is not a side file failure"
    );
    assert_eq!(INDEX_BUILDS.stats().charged_bytes, 0);
}

#[test]
fn a_side_file_that_does_not_open_at_reopen_is_left_in_place() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let volume_path = dir.path().join("vol_0000000000000001.vol");
    let side = side_path(&volume_path);
    build(
        &side,
        (0..100u32).map(|p| (p, p as i64)).collect(),
        WORKSPACE,
    );
    let bytes = std::fs::read(&side).unwrap();
    std::fs::write(&side, &bytes[..bytes.len() - 3]).unwrap();
    let open = || SideFiles::in_dir(volume_path.parent().unwrap()).open_for(&volume_path, 1);
    assert!(open().is_none());
    assert!(side.exists(), "the file stays for whoever can read it");
    std::fs::write(&side, &bytes).unwrap();
    assert!(open().is_some());
}

#[test]
fn a_reader_refused_its_working_reservation_is_refused_before_any_row() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.sidx");
    build(
        &path,
        (0..1000u32).map(|p| (p, p as i64)).collect(),
        WORKSPACE,
    );
    INDEX_PAGES.clear();
    let file = Arc::new(IndexFile::open(&path, 16).unwrap());
    let refused_before = INDEX_PAGES.stats().refused;
    INDEX_PAGES.set_budget_bytes(INDEX_PAGES.stats().charged_bytes as u64);
    let err = match file.reader(1, 64) {
        Err(err) => err,
        Ok(_) => panic!("a reader was admitted with no budget"),
    };
    assert!(is_refused(&err), "{err}");
    assert_eq!(INDEX_PAGES.stats().refused, refused_before + 1);
    INDEX_PAGES.set_budget_bytes(DEFAULT_BUDGET_BYTES);
}

#[test]
fn an_admitted_reader_completes_through_its_own_buffers_when_the_cache_admits_nothing() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.sidx");
    let pairs: Vec<(u32, i64)> = (0..200_000u32).map(|p| (p, (p % 40_000) as i64)).collect();
    build(&path, pairs.clone(), WORKSPACE);
    INDEX_PAGES.clear();
    let file = Arc::new(IndexFile::open(&path, 17).unwrap());
    // What the cache path answers, with the budget open
    INDEX_PAGES.set_budget_bytes(DEFAULT_BUDGET_BYTES);
    let range = file.range(1, 100, 2_100).unwrap();
    let want = all_positions(&file, range, 512);
    let want_equal = file.equal(1, 7).unwrap();
    INDEX_PAGES.clear();
    // The reader is admitted, then the budget drops to what is held:
    // every cache load is refused from here on
    let mut reader = file.reader(1, 512).unwrap();
    INDEX_PAGES.set_budget_bytes(INDEX_PAGES.stats().charged_bytes as u64);
    let refused_before = INDEX_PAGES.stats().refused;
    assert_eq!(reader.equal(7).unwrap(), want_equal);
    assert_eq!(reader.range(100, 2_100).unwrap(), range);
    reader.walk(range);
    let mut got = Vec::new();
    while let Some(w) = reader.next_window().unwrap() {
        assert!(w.len() <= 512);
        got.extend_from_slice(w);
    }
    assert_eq!(got, want, "the same positions as the cache path");
    assert!(
        reader.own_pages() > 0,
        "pages were read through the reader's own buffers"
    );
    assert!(
        INDEX_PAGES.stats().refused > refused_before,
        "the cache refused meanwhile"
    );
    drop(reader);
    drop(file);
    INDEX_PAGES.clear();
    INDEX_PAGES.set_budget_bytes(DEFAULT_BUDGET_BYTES);
}

#[test]
fn a_checksum_failure_mid_walk_is_the_reader_s_error_and_it_does_not_advance_past_it() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.sidx");
    let pairs: Vec<(u32, i64)> = (0..30_000u32).map(|p| (p, (p % 5000) as i64)).collect();
    build(&path, pairs, WORKSPACE);
    let good = std::fs::read(&path).unwrap();
    let file = Arc::new(IndexFile::open(&path, 18).unwrap());
    let second = file.directory().entry(1).unwrap().pos_pages[1].offset as usize + 10;
    let mut bad = good.clone();
    bad[second] ^= 0xff;
    std::fs::write(&path, &bad).unwrap();
    INDEX_PAGES.clear();
    // Key 1366 lives in the second position page; a small window puts
    // the failing page at the head of the walk
    let mut reader = file.reader(1, 4).unwrap();
    let range = reader.equal(1366).unwrap().unwrap();
    reader.walk(range);
    let remaining = reader.remaining();
    let err = match reader.next_window() {
        Err(err) => err,
        Ok(_) => panic!("a corrupt page was served"),
    };
    assert!(err.to_string().contains("checksum"), "{err}");
    assert!(!is_refused(&err));
    assert_eq!(reader.remaining(), remaining, "not advanced past the page");
    std::fs::write(&path, &good).unwrap();
    INDEX_PAGES.clear();
    assert_eq!(reader.next_window().unwrap().map(|w| w.len()), Some(4));
}

#[test]
fn a_window_that_fails_on_its_second_page_returns_nothing_and_keeps_its_place() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.sidx");
    // One key over three position pages
    build(&path, (0..20_000u32).map(|p| (p, 42)).collect(), WORKSPACE);
    let good = std::fs::read(&path).unwrap();
    let file = Arc::new(IndexFile::open(&path, 19).unwrap());
    let second = file.directory().entry(1).unwrap().pos_pages[1].offset as usize + 10;
    let mut bad = good.clone();
    bad[second] ^= 0xff;
    std::fs::write(&path, &bad).unwrap();
    INDEX_PAGES.clear();
    // A window wider than a page: its first page reads, its second
    // fails, and the walk reports nothing and stays where it began
    let mut reader = file.reader(1, 8_192).unwrap();
    let range = reader.equal(42).unwrap().unwrap();
    reader.walk(range);
    assert_eq!(reader.remaining(), 20_000);
    assert!(reader.next_window().is_err());
    assert_eq!(
        reader.remaining(),
        20_000,
        "no progress for a window not returned"
    );
    // Repaired, the same window comes whole from the start
    std::fs::write(&path, &good).unwrap();
    INDEX_PAGES.clear();
    let window = reader.next_window().unwrap().unwrap();
    assert_eq!(window.len(), 8_192);
    assert_eq!(window[0], 0);
    assert_eq!(reader.remaining(), 20_000 - 8_192);
    // The cache-only cursor keeps its place the same way
    std::fs::write(&path, &bad).unwrap();
    INDEX_PAGES.clear();
    let mut cursor = file.cursor(1, range, 8_192).unwrap();
    assert!(cursor.next_window().is_err());
    assert_eq!(cursor.remaining(), 20_000);
}

#[test]
fn a_range_bound_from_the_directory_is_never_below_the_exact_count() {
    let _serial = SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.sidx");
    let pairs: Vec<(u32, i64)> = (0..100_000u32).map(|p| (p, (p % 30_000) as i64)).collect();
    build(&path, pairs.clone(), WORKSPACE);
    let file = IndexFile::open(&path, 6).unwrap();
    for (low, high) in [(0, 0), (10, 2050), (2040, 2050), (29_990, 40_000), (-5, 3)] {
        let (start, end) = file.range(1, low, high).unwrap();
        let exact = pairs
            .iter()
            .filter(|(_, k)| (low..=high).contains(k))
            .count() as u64;
        assert_eq!(end - start, exact, "range {low}..={high}");
        assert!(file.candidate_bound(1, low, high).unwrap() >= exact);
    }
}
