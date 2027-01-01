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

use super::persistence::{MANIFEST_VERSION, MANIFEST_VERSION_V8, SEGMENT_ENTRY_V8};
use super::visibility::{compute_visibility_bitmaps, covered, mask_outputs, segment_bounds};
use super::*;

fn segment_holding(ids: &[i64], dead: Option<&[u32]>) -> ColdSegment {
    use crate::core::{DataType, Row, SchemaBuilder, Value};
    let schema = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .build();
    let mut builder = super::super::writer::VolumeBuilder::new(&schema);
    for &id in ids {
        builder.add_row(id, &Row::from_values(vec![Value::Integer(id)]));
    }
    let volume = Arc::new(builder.finish().unwrap());
    let visible = dead.map(|dead| Arc::new(bits_without(ids.len(), dead)));
    ColdSegment {
        volume,
        mapping: super::super::writer::ColumnMapping {
            sources: Vec::new(),
            names: Vec::new(),
            is_identity: true,
        },
        schema_version: 0,
        visible,
        dead: dead.map(Arc::from),
        file: None,
        side: None,
        born: None,
    }
}

#[test]
fn an_output_row_is_hidden_by_a_newer_live_copy_and_not_by_a_dead_one() {
    // Output 1 holds 1, 2, 3; segment 2 a dead copy of 2; segment 3 a
    // live copy of 3. An output larger than the newer volumes walks
    // them; a smaller one searches them, their order decided by the build
    let walked: (&[i64], &[i64], &[i64]) = (&[1, 2, 3, 4, 5, 6], &[2, 9], &[3, 20]);
    let searched: (&[i64], &[i64], &[i64]) = (&[1, 2, 3], &[2, 9, 10, 11], &[3, 20, 21, 22]);
    for (output, dead_copy, live_copy) in [walked, searched] {
        let mut segments: crate::common::KeyMap<u64, ColdSegment> = [
            (1, segment_holding(output, None)),
            (2, segment_holding(dead_copy, Some(&[0]))),
            (3, segment_holding(live_copy, None)),
        ]
        .into_iter()
        .collect();
        assert!(segments[&2].volume.meta.row_order.get().is_some());
        let bounds = [(1, (1, 6)), (2, (2, 11)), (3, (3, 22))]
            .into_iter()
            .collect();
        mask_outputs(&[1, 2, 3], &[1], &bounds, &mut segments);
        let visible = segments[&1].visible.as_ref().expect("row 3 is hidden");
        let bit = |pos: usize| visible[pos >> 6] & (1u64 << (pos & 63)) != 0;
        assert!(bit(0) && bit(1), "1 and 2 stay: a dead copy hides nothing");
        assert!(!bit(2), "3 goes behind the newer live copy");
    }
}

fn undecided(mut cs: ColdSegment) -> ColdSegment {
    let volume = Arc::get_mut(&mut cs.volume).unwrap();
    Arc::get_mut(&mut volume.meta).unwrap().row_order = std::sync::OnceLock::new();
    cs
}

#[test]
fn tombstones_take_away_only_visible_copies() {
    let mut shadowed = segment_holding(&(0..1000).collect::<Vec<_>>(), None);
    let mut bits = bits_without(1000, &[5]);
    bits[15] |= !((1u64 << 40) - 1);
    shadowed.visible = Some(Arc::new(bits));
    let segments: KeyMap<u64, ColdSegment> = [
        (1, shadowed),
        (2, segment_holding(&[5, 2000, 2001, 2002], None)),
        (3, segment_holding(&[7, 3000, 3001], Some(&[0]))),
        (
            4,
            undecided(segment_holding(&[4000, 4001, 4002, 4003], None)),
        ),
        (5, segment_holding(&[5000, 5001], None)),
    ]
    .into_iter()
    .collect();
    let bounds = [(1, 0, 999), (2, 5, 2002), (3, 7, 3001), (4, 4000, 4003)];
    let visible: usize = segments.values().map(super::visible_positions).sum();
    assert_eq!(
        visible, 1011,
        "bits past a volume's last row count for nothing"
    );
    let walking = |tombstones: &TombstoneSet| {
        let before = crate::storage::failpoints::volume::count_ids_walked();
        let hits = tombstoned_visible(&segments, tombstones, &bounds);
        (
            hits,
            crate::storage::failpoints::volume::count_ids_walked() - before,
        )
    };

    let few: TombstoneSet = [5, 7, 9_999, 4001, 5001, 50]
        .into_iter()
        .map(|id| (id, 1))
        .collect();
    let (hits, walked) = walking(&few);
    assert_eq!(
        hits, 5,
        "5 and 7 only where visible, 9999 nowhere, 4001 and 5001 walked, 50"
    );
    assert!(same_as_walk(1011 - 5, &segments, &few));
    assert!(segments[&4].volume.meta.row_order.get().is_none());

    let dense: TombstoneSet = (0..100).map(|id| (id, 1)).collect();
    let (dense_hits, dense_walked) = walking(&dense);
    assert_eq!(dense_hits, 100);
    assert!(same_as_walk(1011 - 100, &segments, &dense));
    if cfg!(feature = "test-failpoints") {
        assert_eq!(walked, 4 + 3 + 4 + 2, "volume 1 is searched");
        assert_eq!(dense_walked, 1013, "too many tombstones walk every volume");
    }
    assert!(segments[&4].volume.meta.row_order.get().is_none());
}

#[test]
fn a_tombstone_set_mostly_emptied_costs_a_count_what_it_still_holds() {
    let segments: KeyMap<u64, ColdSegment> = [
        (1, segment_holding(&(0..1000).collect::<Vec<_>>(), None)),
        (2, segment_holding(&(1000..2000).collect::<Vec<_>>(), None)),
    ]
    .into_iter()
    .collect();
    let bounds = [(1, 0, 999), (2, 1000, 1999)];
    let mut tombstones: Tombstones = (0..100_000).map(|id| (id, 1)).collect();
    let gone: Vec<_> = (0..100_000).filter(|&id| id != 5).collect();
    assert!(tombstones.remove_each(gone.iter().map(|&id| (id, None))));
    let before = crate::storage::failpoints::volume::count_ids_walked();
    assert_eq!(tombstoned_visible(&segments, &tombstones, &bounds), 1);
    if cfg!(feature = "test-failpoints") {
        assert_eq!(
            crate::storage::failpoints::volume::count_ids_walked() - before,
            0,
            "one volume is searched for the tombstone left, the other skipped"
        );
    }
}

#[test]
fn many_small_segments_find_their_ranges_by_search() {
    let segments: KeyMap<u64, ColdSegment> = (0..1024u64)
        .map(|s| {
            let lo = s as i64 * 100;
            (
                s,
                segment_holding(&(lo..lo + 100).collect::<Vec<_>>(), None),
            )
        })
        .collect();
    let bounds: Vec<(u64, i64, i64)> = (0..1024u64)
        .map(|s| (s, s as i64 * 100, s as i64 * 100 + 99))
        .collect();
    let tombstones = [(5, 1)].into_iter().collect();
    let before = crate::storage::failpoints::volume::count_bounds_probes();
    assert_eq!(tombstoned_visible(&segments, &tombstones, &bounds), 1);
    if cfg!(feature = "test-failpoints") {
        let probes = crate::storage::failpoints::volume::count_bounds_probes() - before;
        assert!(
            probes <= 1024 * 12,
            "{probes} comparisons for 1024 segments"
        );
    }
}

#[test]
fn test_manifest_new() {
    let m = TableManifest::new("test_table");
    assert_eq!(m.table_name.as_str(), "test_table");
    assert!(m.segments.is_empty());
    assert_eq!(m.next_segment_id, 1);
    assert_eq!(m.checkpoint_lsn, 0);
}

#[test]
fn test_manifest_allocate_id() {
    let mut m = TableManifest::new("t");
    assert_eq!(m.allocate_segment_id(), 1);
    assert_eq!(m.allocate_segment_id(), 2);
    assert_eq!(m.allocate_segment_id(), 3);
    assert_eq!(m.next_segment_id, 4);
}

#[test]
fn test_manifest_add_remove_segment() {
    let mut m = TableManifest::new("t");
    m.add_segment(SegmentMeta {
        segment_id: 1,
        file_path: PathBuf::from("vol_001.vol"),
        row_count: 1000,
        min_row_id: 1,
        max_row_id: 1000,
        creation_lsn: 100,
        seal_seq: 0,
        schema_version: 0,
    });
    m.add_segment(SegmentMeta {
        segment_id: 2,
        file_path: PathBuf::from("vol_002.vol"),
        row_count: 500,
        min_row_id: 1001,
        max_row_id: 1500,
        creation_lsn: 200,
        seal_seq: 0,
        schema_version: 0,
    });
    assert_eq!(m.segments.len(), 2);

    m.remove_segments(&[1]);
    assert_eq!(m.segments.len(), 1);
    assert_eq!(m.segments[0].segment_id, 2);
}

#[test]
fn test_manifest_serialize_roundtrip() {
    let mut m = TableManifest::new("my_table");
    m.next_segment_id = 5;
    m.checkpoint_lsn = 42;
    m.table_id = TableId::from_bits(0x0123_4567_89ab_cdef_fedc_ba98_7654_3210);
    let tombstones = [(10, 0), (20, 3), (30, 0)].into_iter().collect();
    m.add_segment(SegmentMeta {
        segment_id: 1,
        file_path: PathBuf::from("seg_0001.vol"),
        row_count: 10000,
        min_row_id: 1,
        max_row_id: 10000,
        creation_lsn: 10,
        seal_seq: 0,
        schema_version: 3,
    });
    m.add_segment(SegmentMeta {
        segment_id: 3,
        file_path: PathBuf::from("seg_0003.vol"),
        row_count: 5000,
        min_row_id: 10001,
        max_row_id: 15000,
        creation_lsn: 30,
        seal_seq: 0,
        schema_version: 5,
    });

    let data = m.serialize(&tombstones).unwrap();
    let StoredManifest {
        manifest: loaded,
        tombstones: mut loaded_tombstones,
    } = TableManifest::deserialize(&data).unwrap();

    assert_eq!(loaded.table_name.as_str(), "my_table");
    assert_eq!(loaded.table_id, m.table_id);
    assert_eq!(loaded.next_segment_id, 5);
    assert_eq!(loaded.checkpoint_lsn, 42);
    assert_eq!(loaded.segments.len(), 2);
    assert_eq!(loaded.segments[0].segment_id, 1);
    assert_eq!(loaded.segments[0].row_count, 10000);
    assert_eq!(loaded.segments[0].min_row_id, 1);
    assert_eq!(loaded.segments[0].max_row_id, 10000);
    assert_eq!(loaded.segments[0].file_path, PathBuf::from("seg_0001.vol"));
    assert_eq!(loaded.segments[1].segment_id, 3);
    assert_eq!(loaded.segments[1].creation_lsn, 30);
    assert_eq!(loaded.segments[0].schema_version, 3);
    assert_eq!(loaded.segments[1].schema_version, 5);
    loaded_tombstones.sort_unstable();
    assert_eq!(loaded_tombstones, vec![(10, 0), (20, 3), (30, 0)]);
}

#[test]
fn a_cleanup_keeps_a_tombstone_of_the_largest_sequence_in_the_manifest() {
    let mgr = SegmentManager::new("t", None);
    mgr.add_tombstones(&[1], u64::MAX);
    mgr.add_tombstones(&[2, 3], 7);
    let stored = || {
        let data = mgr.manifest().serialize(&mgr.tombstone_set()).unwrap();
        let mut stored = TableManifest::deserialize(&data).unwrap().tombstones;
        stored.sort_unstable();
        stored
    };
    mgr.remove_tombstones_for_rows(&[2]);
    assert_eq!(stored(), [(1, u64::MAX), (3, 7)]);
    mgr.remove_tombstones_for_rows(&[1]);
    assert_eq!(stored(), [(3, 7)]);
}

#[test]
fn test_manifest_serialize_reserves_once() {
    let mut m = TableManifest::new("t");
    m.column_renames
        .push((SmartString::from("a"), SmartString::from("b")));
    m.dropped_columns.push((SmartString::from("c"), 2));
    let tombstones = (0..10_000).map(|id| (id, 1)).collect();
    let data = m.serialize(&tombstones).unwrap();
    assert_eq!(
        data.capacity(),
        data.len(),
        "the buffer grew past its reservation"
    );
}

#[test]
fn test_persist_holds_its_mutex_from_capture_to_write() {
    let dir = tempfile::tempdir().unwrap();
    let mgr = Arc::new(SegmentManager::new("t", Some(dir.path().to_path_buf())));
    mgr.add_tombstones(&[1], 1);
    let held = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (hook_mgr, hook_held) = (Arc::clone(&mgr), Arc::clone(&held));
    crate::storage::failpoints::volume::after_manifest_captured(move || {
        let locked = hook_mgr.persisting.try_lock().is_none();
        hook_held.store(locked, std::sync::atomic::Ordering::SeqCst);
    });
    mgr.persist_manifest_only().unwrap();
    assert!(
        held.load(std::sync::atomic::Ordering::SeqCst),
        "the persist mutex was free between the capture and the write"
    );
}

#[test]
fn test_manifest_disk_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("manifest.bin");

    let mut m = TableManifest::new("disk_test");
    let tombstones = [(5, 0), (10, 0)].into_iter().collect();
    m.add_segment(SegmentMeta {
        segment_id: 1,
        file_path: PathBuf::from("vol.vol"),
        row_count: 100,
        min_row_id: 1,
        max_row_id: 100,
        creation_lsn: 0,
        seal_seq: 0,
        schema_version: 0,
    });

    m.write_to_disk(&path, &tombstones).unwrap();
    let mut loaded = TableManifest::read_from_disk(&path).unwrap();

    assert_eq!(loaded.manifest.table_name.as_str(), "disk_test");
    assert_eq!(loaded.manifest.segments.len(), 1);
    loaded.tombstones.sort_unstable();
    assert_eq!(loaded.tombstones, vec![(5, 0), (10, 0)]);
}

/// The guard marks the whole interval in which rows are leaving, so a
/// reader that consults it is told so until the outermost one drops.
#[test]
fn test_destruction_guard_marks_the_interval() {
    let mgr = SegmentManager::new("test", None);
    assert!(!mgr.is_destruction_in_progress());
    {
        let _outer = mgr.begin_destruction();
        assert!(mgr.is_destruction_in_progress());
        {
            let _inner = mgr.begin_destruction();
            assert!(mgr.is_destruction_in_progress());
        }
        assert!(
            mgr.is_destruction_in_progress(),
            "the outer guard still holds the interval open"
        );
    }
    assert!(!mgr.is_destruction_in_progress());
}

#[test]
fn test_segment_manager_register_and_query() {
    use crate::core::{DataType, Row, SchemaBuilder, Value};

    let schema = SchemaBuilder::new("test")
        .column("id", DataType::Integer, false, true)
        .build();

    let mut builder = super::super::writer::VolumeBuilder::new(&schema);
    for i in 1..=10i64 {
        builder.add_row(i, &Row::from_values(vec![Value::Integer(i)]));
    }
    let volume = Arc::new(builder.finish().unwrap());

    let mgr = SegmentManager::new("test", None);
    let meta = SegmentMeta {
        segment_id: 1,
        file_path: PathBuf::from("test.vol"),
        row_count: 10,
        min_row_id: 1,
        max_row_id: 10,
        creation_lsn: 0,
        seal_seq: 0,
        schema_version: 0,
    };
    mgr.register_segment(1, volume, meta, None).unwrap();

    assert_eq!(mgr.segment_count(), 1);
    assert_eq!(mgr.total_row_count(), 10);
    assert!(mgr.row_exists(5).unwrap());
    assert!(!mgr.row_exists(11).unwrap());
}

fn tombstones_of(mgr: &SegmentManager) -> Vec<(i64, u64)> {
    let mut all: Vec<(i64, u64)> = mgr.tombstone_set().iter().collect();
    all.sort_unstable();
    all
}

#[test]
fn a_cleanup_that_removes_nothing_leaves_the_shared_map_in_place() {
    let mgr = SegmentManager::new("t", None);
    let ids: Vec<i64> = (1..=1_000).collect();
    mgr.add_tombstones(&ids, 1);
    let snapshot = mgr.tombstone_set();

    mgr.remove_tombstones_for_rows(&[5_000, 5_001]);
    assert!(
        snapshot.is_same(&mgr.tombstone_set()),
        "removing absent ids copied the map"
    );

    mgr.add_tombstones(&ids, 2);
    let restamped = mgr.tombstone_set();
    let applied: Vec<(i64, u64)> = snapshot.iter().collect();
    mgr.remove_applied_tombstones(&applied);
    assert!(
        restamped.is_same(&mgr.tombstone_set()),
        "a cleanup whose sequences all changed copied the map"
    );
    assert_eq!(mgr.tombstone_count(), 1_000);
}

#[test]
fn a_small_cleanup_visits_its_batch_not_the_map() {
    let mgr = SegmentManager::new("t", None);
    let ids: Vec<i64> = (0..100_000).collect();
    mgr.add_tombstones(&ids, 1);
    let visits = || CLEANUP_VISITS.with(|v| v.get());

    let batch: Vec<i64> = (0..10).collect();
    let before = visits();
    mgr.remove_tombstones_for_rows(&batch);
    assert!(visits() - before <= 20, "visited {}", visits() - before);

    let applied: Vec<(i64, u64)> = (10..20).map(|rid| (rid, 1)).collect();
    let before = visits();
    mgr.remove_applied_tombstones(&applied);
    assert!(visits() - before <= 20, "visited {}", visits() - before);
    assert_eq!(mgr.tombstone_count(), 100_000 - 20);
}

#[test]
fn a_cleanup_that_removes_nothing_keeps_the_count() {
    use std::sync::atomic::Ordering::Relaxed;
    let mgr = SegmentManager::new("t", None);
    let ids: Vec<i64> = (0..1_000).collect();
    mgr.add_tombstones(&ids, 1);
    mgr.remove_tombstones_for_rows(&[999, -1]);
    assert_eq!(mgr.tombstone_count(), 999);

    let epoch = mgr.count_epoch.load(Relaxed);
    mgr.remove_tombstones_for_rows(&[999, -1]);
    mgr.remove_applied_tombstones(&[(5, 2), (-1, 1)]);
    assert_eq!(mgr.count_epoch.load(Relaxed), epoch);
    assert_eq!(mgr.tombstone_count(), 999);
}

#[test]
fn a_cleanup_keeps_old_views_newer_stamps_and_other_ids() {
    // Fewer ids named than the set holds, and more
    for extra in [0_i64, 1_000] {
        let mgr = SegmentManager::new("t", None);
        let ids: Vec<i64> = (1..=10).collect();
        mgr.add_tombstones(&ids, 1);
        let snapshot = mgr.tombstone_set();
        mgr.add_tombstones(&[3], 5);

        let applied: Vec<(i64, u64)> = (1..=4)
            .map(|rid| (rid, snapshot.get(&rid).unwrap()))
            .collect();
        mgr.remove_applied_tombstones(&applied);
        let rows: Vec<i64> = [5, 99].into_iter().chain(200..200 + extra).collect();
        mgr.remove_tombstones_for_rows(&rows);

        let mut expected = vec![(3, 5)];
        expected.extend((6..=10).map(|rid| (rid, 1)));
        assert_eq!(tombstones_of(&mgr), expected, "with {extra} extra targets");
        let mut old: Vec<(i64, u64)> = snapshot.iter().collect();
        old.sort_unstable();
        assert_eq!(old, ids.iter().map(|&r| (r, 1)).collect::<Vec<_>>());
    }
}

#[test]
fn test_segment_manager_tombstones() {
    use crate::core::{DataType, Row, SchemaBuilder, Value};

    let schema = SchemaBuilder::new("test")
        .column("id", DataType::Integer, false, true)
        .build();

    let mut builder = super::super::writer::VolumeBuilder::new(&schema);
    for i in 1..=10i64 {
        builder.add_row(i, &Row::from_values(vec![Value::Integer(i)]));
    }
    let volume = Arc::new(builder.finish().unwrap());

    let mgr = SegmentManager::new("test", None);
    mgr.register_segment(
        1,
        volume,
        SegmentMeta {
            segment_id: 1,
            file_path: PathBuf::from("test.vol"),
            row_count: 10,
            min_row_id: 1,
            max_row_id: 10,
            creation_lsn: 0,
            seal_seq: 0,
            schema_version: 0,
        },
        None,
    )
    .unwrap();

    // Tombstone row_id=5 (commit_seq=1)
    mgr.add_tombstones(&[5], 1);
    assert!(!mgr.row_exists(5).unwrap());
    assert!(mgr.row_exists(4).unwrap());
    assert!(mgr.row_exists(6).unwrap());
    assert_eq!(mgr.total_row_count(), 9);
    assert!(mgr.is_tombstoned(5));
    assert!(!mgr.is_tombstoned(4));
}

#[test]
fn test_segment_manager_volumes_newest_first() {
    use crate::core::{DataType, Row, SchemaBuilder, Value};

    let schema = SchemaBuilder::new("test")
        .column("id", DataType::Integer, false, true)
        .build();

    let mgr = SegmentManager::new("test", None);

    for seg_id in [1u64, 3, 2] {
        let mut builder = super::super::writer::VolumeBuilder::new(&schema);
        builder.add_row(
            seg_id as i64,
            &Row::from_values(vec![Value::Integer(seg_id as i64)]),
        );
        let vol = Arc::new(builder.finish().unwrap());
        mgr.register_segment(
            seg_id,
            vol,
            SegmentMeta {
                segment_id: seg_id,
                file_path: PathBuf::from(format!("vol_{}.vol", seg_id)),
                row_count: 1,
                min_row_id: seg_id as i64,
                max_row_id: seg_id as i64,
                creation_lsn: 0,
                seal_seq: 0,
                schema_version: 0,
            },
            None,
        )
        .unwrap();
    }

    let newest_first = mgr.get_volumes_newest_first().unwrap();
    assert_eq!(newest_first.len(), 3);
    // get_volumes_newest_first reverses manifest insertion order.
    // Segments were registered as [1, 3, 2], so reversed = [2, 3, 1].
    assert_eq!(newest_first[0].0, 2);
    assert_eq!(newest_first[1].0, 3);
    assert_eq!(newest_first[2].0, 1);
}

#[test]
fn a_recluster_request_opened_during_a_check_stays_open() {
    let mgr = SegmentManager::new("t", None);
    let first = mgr
        .recluster_request()
        .expect("a new manager starts with a request open");
    // The key changes while the check for `first` runs
    mgr.request_recluster();
    mgr.recluster_done(first);
    assert!(
        mgr.recluster_pending(),
        "closing the older request closed the one opened since"
    );
    let second = mgr.recluster_request().unwrap();
    mgr.recluster_done(second);
    assert!(!mgr.recluster_pending());
    // A stale close changes nothing
    mgr.recluster_done(first);
    assert!(!mgr.recluster_pending());
}

/// One row per id, `k` walking down as the id walks up, so the
/// volume is in id order and out of `k` order
fn descending_k_volume(schema: &crate::core::Schema, rows: i64) -> Arc<FrozenVolume> {
    use crate::core::{Row, Value};
    let mut builder = super::super::writer::VolumeBuilder::new(schema);
    for i in 1..=rows {
        builder.add_row(
            i,
            &Row::from_values(vec![
                Value::Integer(i),
                Value::Integer(i),
                Value::Integer(rows - i),
            ]),
        );
    }
    Arc::new(builder.finish().unwrap())
}

fn meta_of(seg_id: u64, rows: i64) -> SegmentMeta {
    SegmentMeta {
        segment_id: seg_id,
        file_path: PathBuf::from(format!("vol_{}.vol", seg_id)),
        row_count: rows as usize,
        min_row_id: 1,
        max_row_id: rows,
        creation_lsn: 0,
        seal_seq: 0,
        schema_version: 0,
    }
}

#[test]
fn a_key_is_checked_through_the_volume_column_mapping() {
    use crate::core::{DataType, SchemaBuilder};
    let sealed_with = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .column("a", DataType::Integer, false, false)
        .column("k", DataType::Integer, false, false)
        .build();
    // `a` was dropped since: k is schema column 1 and volume column 2
    let current = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .column("k", DataType::Integer, false, false)
        .build();
    let mgr = SegmentManager::new("t", None);
    mgr.register_segment(
        1,
        descending_k_volume(&sealed_with, 8),
        meta_of(1, 8),
        Some(&current),
    )
    .unwrap();
    assert_eq!(mgr.known_key_order(1, &[1]), None);
    assert!(
        !mgr.decide_key_order(1, &[1]).unwrap(),
        "the verdict read volume column 1 (ascending a) for schema column 1 (descending k)"
    );
    assert_eq!(mgr.known_key_order(1, &[1]), Some(false));
    // A key column the volume predates orders nothing
    let widened = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .column("k", DataType::Integer, false, false)
        .column("z", DataType::Integer, true, false)
        .build();
    mgr.invalidate_mappings(&widened).unwrap();
    assert!(mgr.decide_key_order(1, &[2]).unwrap());
    assert!(!mgr.decide_key_order(1, &[2, 1]).unwrap());
}

#[test]
fn a_recorded_order_is_kept_by_physical_column_and_read_through_the_mapping() {
    use crate::core::{DataType, Row, SchemaBuilder, Value};
    // Built and sealed as (id, d, k, v), k the key at position 2 and in
    // order; d is dropped afterwards, so the schema's k is at 1 and v at 2
    let sealed_with = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .column("d", DataType::Integer, false, false)
        .column("k", DataType::Integer, false, false)
        .column("v", DataType::Integer, false, false)
        .build();
    let mut builder = super::super::writer::VolumeBuilder::new(&sealed_with);
    for i in 1..=4i64 {
        builder.add_row(
            i,
            &Row::from_values(vec![
                Value::Integer(i),
                Value::Integer(0),
                Value::Integer(i),
                Value::Integer(5 - i),
            ]),
        );
    }
    let volume = Arc::new(builder.finish().unwrap());
    let mgr = SegmentManager::new("t", None);
    mgr.register_segment(1, volume, meta_of(1, 4), Some(&sealed_with))
        .unwrap();
    // The drop completes before the writer records the order it wrote:
    // the schema's positions have moved, the volume's have not
    let current = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .column("k", DataType::Integer, false, false)
        .column("v", DataType::Integer, false, false)
        .build();
    mgr.record_column_drop("d", 1, None);
    mgr.invalidate_mappings(&current).unwrap();
    mgr.record_key_order(1, &[2]);
    assert_eq!(
        mgr.known_key_order(1, &[1]),
        Some(true),
        "k moved to position 1 and is still the recorded ordered column"
    );
    assert_eq!(
        mgr.known_key_order(1, &[2]),
        None,
        "v at position 2 was never checked; a record by the old key position would claim it"
    );
    assert!(!mgr.decide_key_order(1, &[2]).unwrap());
}

#[test]
fn a_verdict_leaves_with_its_segment() {
    use crate::core::{DataType, SchemaBuilder};
    let schema = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .column("a", DataType::Integer, false, false)
        .column("k", DataType::Integer, false, false)
        .build();
    let mgr = SegmentManager::new("t", None);
    for seg_id in [1u64, 2, 3, 4] {
        mgr.register_segment(
            seg_id,
            descending_k_volume(&schema, 4),
            meta_of(seg_id, 4),
            Some(&schema),
        )
        .unwrap();
        assert!(!mgr.decide_key_order(seg_id, &[2]).unwrap());
    }
    mgr.replace_segments_atomic_multi(
        vec![(5, descending_k_volume(&schema, 4), meta_of(5, 4))],
        &[1],
        None,
        Vec::new(),
    )
    .unwrap();
    mgr.remove_segments(&[2]);
    mgr.replace_segments_atomic_remove_only(&[3]).unwrap();
    mgr.record_key_order(5, &[2]);
    {
        let verdicts = mgr.key_order_verdicts.lock();
        assert!(
            !verdicts.contains_key(&1) && !verdicts.contains_key(&2) && !verdicts.contains_key(&3)
        );
        assert_eq!(verdicts.get(&4).map(|v| v.1), Some(false));
        assert_eq!(verdicts.get(&5).map(|v| v.1), Some(true));
    }
    mgr.clear();
    assert!(mgr.key_order_verdicts.lock().is_empty());
}

#[test]
fn test_segment_manager_clear() {
    let mgr = SegmentManager::new("test", None);
    mgr.manifest.write().add_segment(SegmentMeta {
        segment_id: 1,
        file_path: PathBuf::from("x.vol"),
        row_count: 10,
        min_row_id: 1,
        max_row_id: 10,
        creation_lsn: 0,
        seal_seq: 0,
        schema_version: 0,
    });
    mgr.add_tombstones(&[5], 1);

    assert_eq!(mgr.segment_count(), 1);
    mgr.clear();
    assert_eq!(mgr.segment_count(), 0);
    assert!(mgr.tombstone_set().is_empty());
}

static EVICTION_EPOCH_LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

/// A hot volume of `ids` with a compressed store attached
fn volume_of(ids: &[i64]) -> Arc<FrozenVolume> {
    use crate::core::{DataType, Row, SchemaBuilder, Value};
    let schema = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .build();
    let mut builder = super::super::writer::VolumeBuilder::new(&schema);
    builder.allow_any_row_order();
    for &id in ids {
        builder.add_row(id, &Row::from_values(vec![Value::Integer(id)]));
    }
    let mut volume = builder.finish().unwrap();
    let (_, store) = crate::storage::volume::io::serialize_v4_public(&volume).unwrap();
    volume.columns.attach_compressed_store(store);
    Arc::new(volume)
}

fn meta_for_ids(id: u64, ids: &[i64]) -> SegmentMeta {
    SegmentMeta {
        segment_id: id,
        file_path: PathBuf::from(format!("{id}.vol")),
        row_count: ids.len(),
        min_row_id: *ids.iter().min().unwrap_or(&0),
        max_row_id: *ids.iter().max().unwrap_or(&0),
        creation_lsn: 0,
        seal_seq: 0,
        schema_version: 0,
    }
}

fn register_with_dead(mgr: &SegmentManager, id: u64, ids: &[i64], dead: &[u32]) {
    let volume = volume_of(ids);
    let prepared = mgr.prepare_registration(std::slice::from_ref(&volume));
    let dead = (!dead.is_empty()).then(|| Arc::<[u32]>::from(dead));
    let entry = (id, volume, meta_for_ids(id, ids), None, None, dead);
    assert!(mgr
        .register_sealed(vec![entry], prepared, None, None)
        .is_ok());
}

fn visible_positions(mgr: &SegmentManager, id: u64) -> Vec<usize> {
    let segs = mgr.segments_raw();
    let cs = &segs[&id];
    (0..cs.volume.meta.row_count)
        .filter(|&i| cs.is_visible(i))
        .collect()
}

#[test]
fn ids_are_looked_for_in_an_undecided_volume_without_ordering_it() {
    let mgr = SegmentManager::new("t", None);
    let unordered = ColdSegment {
        volume: volume_of(&[9, 5, 7]),
        ..segment_holding(&[1, 2, 3], Some(&[1]))
    };
    let segments = [
        (1, segment_holding(&[1, 2], None)),
        (2, undecided(unordered)),
    ];
    list(&mgr, segments);
    let missing = |ids: &[i64]| look_for(&mgr, ids, Deadline::NONE).unwrap();
    assert_eq!(missing(&[9, 2, 7]), None);
    assert_eq!(missing(&[9, 6, 2, 3]), Some(3));
    assert_eq!(missing(&[7, 5]), Some(5), "5 has only a dead copy");
    let segments = mgr.segments_raw();
    assert!(segments[&2].volume.meta.row_order.get().is_none());
}

/// Makes `segments` the table's, in the map and in the manifest
fn list(mgr: &SegmentManager, segments: impl IntoIterator<Item = (u64, ColdSegment)>) {
    let segments: KeyMap<u64, ColdSegment> = segments.into_iter().collect();
    for (&id, cs) in &segments {
        let ids: Vec<i64> = cs.volume.meta.row_ids.iter().collect();
        mgr.manifest.write().add_segment(meta_for_ids(id, &ids));
    }
    *mgr.segments.write() = Arc::new(segments);
}

/// `first_in_no_volume` as an UPDATE's claims ask it, `LOOKED` from zero
fn look_for(mgr: &SegmentManager, ids: &[i64], by: Deadline) -> crate::core::Result<Option<i64>> {
    LOOKED.with(|n| n.set((0, 0)));
    mgr.first_in_no_volume(ids.iter().copied(), (by, DeadlineSite::StorageUpdate))
}

#[test]
fn a_map_taken_under_a_fence_goes_once_after_the_outermost_is_let_go() {
    use crate::storage::failpoints::volume::before_kept_maps_go;
    let outer = Arc::new(SegmentManager::new("t", None));
    let inner = SegmentManager::new("u", None);
    // The second time finds the thread's list empty again
    for _ in 0..2 {
        let held = outer.acquire_seal_read();
        let nested = inner.acquire_seal_read();
        // More than are kept whole, each taken twice
        let taken = [(); 7].map(|()| {
            let segment = segment_holding(&[1], None);
            let volume = Arc::downgrade(&segment.volume);
            *inner.segments.write() = Arc::new([(1, segment)].into_iter().collect());
            drop(inner.segments_raw());
            drop(inner.segments_raw());
            volume
        });
        *inner.segments.write() = Arc::new(KeyMap::default());
        let holders = || taken.each_ref().map(std::sync::Weak::strong_count);
        drop(nested);
        assert_eq!(holders(), [1; 7], "the outer fence is still held");
        let free = std::rc::Rc::new(std::cell::Cell::new(false));
        let (slot, fence) = (std::rc::Rc::clone(&free), Arc::clone(&outer));
        before_kept_maps_go(move || slot.set(fence.seal_fence.try_write().is_some()));
        drop(held);
        assert!(free.get(), "a map went before the fence was free");
        assert_eq!(holders(), [0; 7]);
    }
}

#[test]
fn a_map_under_a_fence_is_kept_for_its_new_files_and_whole_only_the_first_few() {
    use super::super::side_index::{Domain, KeyKind, SideTarget};
    use super::super::writer::VolumeFile;
    use crate::storage::failpoints::volume::{kept_at_fence_ends, kept_maps_compared};
    let _serial = secondary::tests::SERIAL.lock();
    let dir = tempfile::tempdir().unwrap();
    let target = SideTarget {
        identity: 1,
        kind: KeyKind::OrderedI64,
        components: smallvec::smallvec![(0, Domain::Integer)],
    };
    let path = dir.path().join("vol_1.vol");
    let side = || {
        secondary::build_side_for(&volume_of(&[1]), &path, 1, std::slice::from_ref(&target))
            .unwrap()
            .unwrap()
    };
    let (x, y, z) = (side(), side(), side());
    let file = |name: &str| VolumeFile::shared(&dir.path().join(name));
    let (a, b, c, d) = (file("a"), file("b"), file("c"), file("d"));
    // Every segment is another form of its volume
    let on = |file: &Arc<VolumeFile>, side: Option<&Arc<secondary::IndexFile>>| ColdSegment {
        file: Some(Arc::clone(file)),
        side: side.map(Arc::clone),
        ..segment_holding(&[1], None)
    };
    let steps = [
        ("the first", vec![(1, on(&a, None)), (2, on(&b, None))], 1),
        ("reloaded", vec![(1, on(&a, None)), (2, on(&b, None))], 0),
        ("again", vec![(1, on(&a, None)), (2, on(&b, None))], 0),
        ("one removed", vec![(1, on(&a, None))], 0),
        ("another file", vec![(1, on(&c, None))], 1),
        ("a side attached", vec![(1, on(&a, Some(&x)))], 1),
        ("reloaded with it", vec![(1, on(&a, Some(&x)))], 0),
        ("another side", vec![(1, on(&a, Some(&y)))], 1),
        ("a fifth with a file", vec![(1, on(&d, Some(&x)))], 0),
        ("a side with it", vec![(1, on(&d, Some(&z)))], 0),
        ("no file", vec![(1, segment_holding(&[1], None))], 0),
        ("the side again", vec![(1, on(&d, Some(&z)))], 0),
    ];
    let (_, no_file, _) = steps.iter().find(|step| step.0 == "no file").unwrap();
    let volume = Arc::downgrade(&no_file[0].1.volume);
    let mgr = SegmentManager::new("t", None);
    let fence = mgr.acquire_seal_read();
    let mut maps = Vec::new();
    for (step, segments, whole) in steps {
        *mgr.segments.write() = Arc::new(segments.into_iter().collect());
        let compared = kept_maps_compared();
        for _ in 0..4 {
            drop(mgr.segments_raw());
        }
        assert_eq!(kept_maps_compared() - compared, 1, "{step}: walked once");
        maps.push((step, whole, Arc::downgrade(&*mgr.segments.read())));
    }
    *mgr.segments.write() = Arc::new(KeyMap::default());
    for (step, whole, map) in &maps {
        assert_eq!(map.strong_count(), *whole, "{step}");
    }
    let files = [a, b, c, d].map(|file| Arc::downgrade(&file));
    let sides = [x, y, z].map(|side| Arc::downgrade(&side));
    let holders = || {
        let files = files.iter().map(std::sync::Weak::strong_count);
        let sides = sides.iter().map(std::sync::Weak::strong_count);
        files.chain(sides).chain([volume.strong_count()])
    };
    assert!(
        holders().all(|n| n > 0),
        "{:?}",
        holders().collect::<Vec<_>>()
    );
    let before = kept_at_fence_ends();
    drop(fence);
    let kept = kept_at_fence_ends();
    assert_eq!((kept.0 - before.0, kept.1 - before.1), (4, 3));
    assert!(maps.iter().all(|(_, _, map)| map.strong_count() == 0));
    assert!(
        holders().all(|n| n == 0),
        "{:?}",
        holders().collect::<Vec<_>>()
    );
}

#[test]
fn a_volume_whose_ids_do_not_meet_the_ones_looked_for_is_not_looked_in() {
    let mgr = SegmentManager::new("t", None);
    // Volume n holds 100n + 3, 100n + 1 and 100n + 2, their order undecided
    let volume = |n: i64| ColdSegment {
        volume: volume_of(&[100 * n + 3, 100 * n + 1, 100 * n + 2]),
        ..segment_holding(&[1], None)
    };
    list(&mgr, (1..=8).map(|n| (n as u64, undecided(volume(n)))));
    let looked = |ids: &[i64]| {
        let missing = look_for(&mgr, ids, Deadline::NONE).unwrap();
        (missing, LOOKED.with(|n| n.get().0))
    };
    assert_eq!(looked(&[50]), (Some(50), 0), "before every volume");
    assert_eq!(looked(&[250]), (Some(250), 0), "between two");
    assert_eq!(looked(&[804, 900]), (Some(804), 0), "past every volume");
    assert_eq!(looked(&[301]), (None, 1), "the smallest id of one");
    assert_eq!(looked(&[303]), (None, 1), "the largest id of one");
    assert_eq!(looked(&[203, 302, 401]), (None, 3), "one in each of three");
}

#[test]
fn a_look_for_ids_past_its_deadline_reads_none() {
    let mgr = SegmentManager::new("t", None);
    let unordered = ColdSegment {
        volume: volume_of(&[9, 5, 7]),
        ..segment_holding(&[1], None)
    };
    list(&mgr, [(1, undecided(unordered))]);
    let passed = Deadline::at(Some(crate::common::time_compat::Instant::now()));
    // 50 is in no volume's range, so nothing but taking it is left to charge
    for id in [7, 50] {
        let looked = look_for(&mgr, &[id], passed);
        assert!(matches!(looked, Err(crate::core::Error::QueryCancelled)));
        assert_eq!(LOOKED.with(|n| n.get()), (0, 0), "{id}");
    }
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_look_for_ids_makes_room_for_many_volumes_without_the_manifest_lock() {
    use crate::storage::failpoints::volume::after_many_volumes_room_made;
    let mgr = Arc::new(SegmentManager::new("t", None));
    list(
        &mgr,
        (1..=18).map(|n| (n as u64, segment_holding(&[n], None))),
    );
    let added = Arc::clone(&mgr);
    after_many_volumes_room_made(move || {
        let mut manifest = added.manifest.try_write().expect("the lock is held");
        manifest.add_segment(meta_for_ids(19, &[19]));
        let mut segments = KeyMap::clone(&added.segments.read());
        segments.insert(19, segment_holding(&[19], None));
        *added.segments.write() = Arc::new(segments);
    });
    let ids: Vec<i64> = (1..=19).collect();
    assert_eq!(look_for(&mgr, &ids, Deadline::NONE).unwrap(), None);
    assert_eq!(LOOKED.with(|n| n.get().0), 19);
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_look_for_ids_is_charged_by_the_beat_in_every_volume_it_reads() {
    use crate::common::failpoints::{an_hour_away, pass_deadline_after_here};
    let _guard = crate::storage::failpoints::guard();
    let many = 3 * CHARGE_BEAT as i64;
    // Too far apart to be packed, so whether they ascend is asked of each
    let ascending: Vec<i64> = (0..many).map(|n| n << 32).collect();
    let mut last_apart = ascending.clone();
    last_apart.swap(many as usize - 2, many as usize - 1);
    // Each beat's ids ascend, and only the first two beats' meet out of order
    let mut beats_apart = ascending.clone();
    beats_apart.swap(CHARGE_BEAT - 1, CHARGE_BEAT);
    let descending: Vec<i64> = ascending.iter().rev().copied().collect();
    let below: Vec<i64> = (-many..0).collect();
    let (one, late) = (&ascending[1..2], &ascending[many as usize - 2..][..1]);
    let past = &ascending[CHARGE_BEAT - 1..][..1];
    // Taking the ids, listing the volumes, comparing the volume's ids, then
    // searching for the ids or gathering them and walking the volume
    for (held, order_known, asked, missing, beats) in [
        (&ascending, true, &ascending[..], None, 3 + 1 + 3),
        (&ascending, true, &below[..], Some(-many), 3 + 1),
        (&ascending, false, one, None, 1 + 1 + 3 + 1),
        (&last_apart, false, late, None, 1 + 1 + 3 + 1 + 3),
        (&beats_apart, false, past, None, 1 + 1 + 2 + 1 + 2),
        (&descending, false, one, None, 1 + 1 + 1 + 1 + 3),
    ] {
        let mgr = SegmentManager::new("t", None);
        let cs = ColdSegment {
            volume: volume_of(held),
            ..segment_holding(&[1], None)
        };
        let cs = if order_known { cs } else { undecided(cs) };
        assert_eq!(cs.volume.meta.row_order.get().is_some(), order_known);
        list(&mgr, [(1, cs)]);
        for charges in 0..=beats {
            pass_deadline_after_here(DeadlineSite::StorageUpdate, charges);
            let looked = look_for(&mgr, asked, an_hour_away());
            let read = LOOKED.with(|n| n.get().1);
            assert!(read <= charges * CHARGE_BEAT, "{read} ids, {charges} paid");
            match charges < beats {
                true => assert!(matches!(looked, Err(crate::core::Error::QueryCancelled))),
                false => assert_eq!(looked.unwrap(), missing),
            }
        }
        let segments = mgr.segments_raw();
        let decided = segments[&1].volume.meta.row_order.get().is_some();
        assert_eq!(decided, order_known, "the look decided the volume's order");
    }
}

#[test]
fn a_dead_copy_stays_folded_through_every_recompute() {
    let mgr = SegmentManager::new("t", None);
    register_with_dead(&mgr, 1, &[1, 2, 3, 4], &[1]);
    assert_eq!(visible_positions(&mgr, 1), vec![0, 2, 3], "registered");
    assert_eq!(mgr.segments_raw()[&1].locate_authoritative(2), None);
    assert_eq!(mgr.segments_raw()[&1].locate_authoritative(3), Some(2));
    mgr.recompute_visibility();
    assert_eq!(visible_positions(&mgr, 1), vec![0, 2, 3], "one segment");
    register_with_dead(&mgr, 2, &[10, 11], &[]);
    mgr.recompute_visibility();
    assert_eq!(visible_positions(&mgr, 1), vec![0, 2, 3], "two segments");
    assert_eq!(visible_positions(&mgr, 2), vec![0, 1]);
}

#[test]
fn a_dead_copy_hides_no_older_copy() {
    let mgr = SegmentManager::new("t", None);
    register_with_dead(&mgr, 1, &[1, 2], &[]);
    register_with_dead(&mgr, 2, &[1, 3], &[0]);
    for stage in ["registered", "recomputed"] {
        assert_eq!(visible_positions(&mgr, 1), vec![0, 1], "{stage}");
        assert_eq!(visible_positions(&mgr, 2), vec![1], "{stage}");
        assert_eq!(mgr.deduped_row_count().unwrap(), 3, "{stage}");
        mgr.recompute_visibility();
    }
}

#[test]
fn a_recompute_masks_each_copy_by_the_newer_ranges_it_shares() {
    for fifth in [[2, 3, 30], [3, 30, 2]] {
        let mgr = SegmentManager::new("t", None);
        register_with_dead(&mgr, 1, &[1, 2, 3, 4, 5], &[]);
        register_with_dead(&mgr, 2, &[4, 5, 6], &[]);
        register_with_dead(&mgr, 3, &[5, 9], &[]);
        register_with_dead(&mgr, 4, &[20, 21], &[]);
        register_with_dead(&mgr, 5, &fifth, &[]);
        register_with_dead(&mgr, 6, &[1], &[0]);
        mgr.recompute_visibility();
        assert_eq!(
            visible_positions(&mgr, 1),
            vec![0],
            "1 kept by a dead copy only, {fifth:?}"
        );
        assert_eq!(
            visible_positions(&mgr, 2),
            vec![0, 2],
            "5 is newer in segment 3, {fifth:?}"
        );
        assert_eq!(visible_positions(&mgr, 3), vec![0, 1]);
        assert_eq!(visible_positions(&mgr, 4), vec![0, 1]);
        assert_eq!(visible_positions(&mgr, 5), vec![0, 1, 2]);
        assert!(visible_positions(&mgr, 6).is_empty());
        assert!(
            mgr.segments_raw()[&4].visible.is_none(),
            "no overlap keeps no bitmap, {fifth:?}"
        );
        assert_eq!(mgr.deduped_row_count().unwrap(), 10);
    }
}

#[test]
fn ranges_that_all_overlap_are_held_as_one_part() {
    let parts = covered(Some((0, 1000)), (0..64).map(|i| (i * 10, i * 10 + 500)));
    assert_eq!(&*parts, &[(0, 1000)], "64 overlapping ranges, one part");
    let apart = covered(
        Some((0, 100)),
        [(0, 9), (11, 20), (50, 400), (200, 300)].into_iter(),
    );
    assert_eq!(&*apart, &[(0, 9), (11, 20), (50, 100)]);
    assert!(covered(None, [(0, 9)].into_iter()).is_empty());
}

#[test]
fn a_recompute_reads_each_row_a_bounded_number_of_times_when_every_range_overlaps() {
    let rows = 256i64;
    for segments in [4i64, 16, 64] {
        for ascending in [true, false] {
            let mgr = SegmentManager::new("t", None);
            for k in 0..segments {
                let mut ids: Vec<i64> = (0..rows).map(|i| i * segments + k).collect();
                if !ascending {
                    ids.reverse();
                }
                register_with_dead(&mgr, k as u64 + 1, &ids, &[]);
            }
            VISIBILITY_VISITS.with(|v| v.set(0));
            mgr.recompute_visibility();
            let visits = VISIBILITY_VISITS.with(|v| v.get());
            let total = (segments * rows) as usize;
            assert!(
                    visits <= 3 * total,
                    "{segments} interleaved segments of {rows} rows, ascending {ascending}, read {visits} rows"
                );
            assert_eq!(mgr.deduped_row_count().unwrap(), total);
        }
    }
}

#[test]
fn a_published_registration_hands_its_hidden_rows_back() {
    let mgr = SegmentManager::new("t", None);
    register_with_dead(&mgr, 1, &[1, 2, 3], &[]);
    let volume = volume_of(&[2, 3, 4]);
    let prepared = mgr.prepare_registration(std::slice::from_ref(&volume));
    let entry = (2, volume, meta_for_ids(2, &[2, 3, 4]), None, None, None);
    let Ok(published) = mgr
        .register_sealed(vec![entry], prepared, None, None)
        .unwrap()
    else {
        panic!("the registration was stale");
    };
    let hidden: Vec<&Vec<(i64, u32)>> = published.changes.iter().map(|c| &c.3).collect();
    assert_eq!(
        hidden,
        vec![&vec![(2, 1), (3, 2)]],
        "the buffers stay with the caller"
    );
    assert_eq!(visible_positions(&mgr, 1), vec![0]);
}

#[test]
fn a_dead_copy_brings_back_no_copy_that_was_already_hidden() {
    let mgr = SegmentManager::new("t", None);
    register_with_dead(&mgr, 1, &[1, 2], &[0]);
    register_with_dead(&mgr, 2, &[1, 3], &[0]);
    for stage in ["registered", "recomputed"] {
        assert_eq!(visible_positions(&mgr, 1), vec![1], "{stage}");
        assert_eq!(mgr.deduped_row_count().unwrap(), 2, "{stage}");
        mgr.recompute_visibility();
    }
}

#[test]
fn a_removed_segment_takes_its_dead_copies() {
    let mgr = SegmentManager::new("t", None);
    register_with_dead(&mgr, 1, &[1, 2], &[0]);
    assert_eq!(mgr.manifest().dead_copies.len(), 1);
    mgr.remove_segments(&[1]);
    assert!(mgr.manifest().dead_copies.is_empty());
}

/// A V6 or V7 manifest of one segment as those versions wrote it: no
/// entry length, no identity, a CRC-32 IEEE; V7 adds the dead copies
fn legacy_manifest(version: u32, seg: &SegmentMeta, dead: &[u32]) -> Vec<u8> {
    let mut out = b"STMF".to_vec();
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&2u64.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(b"t");
    out.extend_from_slice(&1u32.to_le_bytes());
    for field in [
        seg.segment_id,
        seg.row_count as u64,
        seg.min_row_id as u64,
        seg.max_row_id as u64,
        seg.creation_lsn,
        seg.seal_seq,
        seg.schema_version,
    ] {
        out.extend_from_slice(&field.to_le_bytes());
    }
    let path = seg.file_path.to_string_lossy();
    out.extend_from_slice(&(path.len() as u32).to_le_bytes());
    out.extend_from_slice(path.as_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    if version == 7 {
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&seg.segment_id.to_le_bytes());
        out.extend_from_slice(&(dead.len() as u32).to_le_bytes());
        for d in dead {
            out.extend_from_slice(&d.to_le_bytes());
        }
    }
    let crc = crc32fast::hash(&out);
    out.extend_from_slice(&crc.to_le_bytes());
    out
}

#[test]
fn v6_and_v7_manifests_read_with_their_crc_and_layout() {
    let seg = meta_for_ids(1, &[1, 2, 3]);
    let v7 = TableManifest::deserialize(&legacy_manifest(7, &seg, &[0, 2]))
        .unwrap()
        .manifest;
    assert_eq!(v7.segments.len(), 1);
    assert_eq!(v7.segments[0].max_row_id, 3);
    assert_eq!(v7.dead_copies.get(&1).map(|d| d.to_vec()), Some(vec![0, 2]));
    assert!(v7.identities.is_empty());
    let v6 = TableManifest::deserialize(&legacy_manifest(6, &seg, &[]))
        .unwrap()
        .manifest;
    assert_eq!((v6.segments.len(), v6.dead_copies.len()), (1, 0));
}

#[test]
fn a_manifest_keeps_file_identities_and_its_dead_copies() {
    let identity = super::super::writer::FileIdentity {
        len: 4096,
        nonce: 0x0123_4567_89ab_cdef,
        table_crc: 0xdead_beef,
    };
    let mut m = TableManifest::new("t");
    m.add_segment(meta_for_ids(1, &[1, 2, 3]));
    m.add_segment(meta_for_ids(2, &[4, 5]));
    m.identities.insert(1, identity);
    m.dead_copies.insert(1, Arc::from(vec![0u32, 2]));
    let bytes = m.serialize(&TombstoneSet::default()).unwrap();
    assert_eq!(&bytes[4..8], &MANIFEST_VERSION.to_le_bytes());
    let back = TableManifest::deserialize(&bytes).unwrap().manifest;
    assert_eq!(back.identities.get(&1), Some(&identity));
    assert_eq!(back.identities.get(&2), None, "no identity was recorded");
    assert_eq!(back.segments[1].max_row_id, 5);
    assert_eq!(
        back.dead_copies.get(&1).map(|d| d.to_vec()),
        Some(vec![0, 2])
    );
}

#[test]
fn a_v8_manifest_reads_without_a_table_id() {
    let mut m = TableManifest::new("t");
    m.table_id = TableId::from_bits(5);
    m.add_segment(meta_for_ids(1, &[1, 2, 3]));
    let bytes = m.serialize(&TombstoneSet::default()).unwrap();
    // The id follows the header and the name
    let at = 4 + 4 + 8 + 8 + 4 + 1;
    let mut v8 = bytes[..at].to_vec();
    v8.extend_from_slice(&bytes[at + 16..bytes.len() - 4]);
    v8[4..8].copy_from_slice(&MANIFEST_VERSION_V8.to_le_bytes());
    let crc = crc32c::crc32c(&v8);
    v8.extend_from_slice(&crc.to_le_bytes());
    let back = TableManifest::deserialize(&v8).unwrap().manifest;
    assert_eq!(back.table_id, None);
    assert_eq!(back.segments[0].max_row_id, 3);
}

#[test]
fn a_v8_entry_skips_fields_a_later_writer_appended() {
    let mut m = TableManifest::new("t");
    m.add_segment(meta_for_ids(1, &[1, 2, 3]));
    let bytes = m.serialize(&TombstoneSet::default()).unwrap();
    // The entry length sits after the header, the name, the table id
    // and the count
    let at = 4 + 4 + 8 + 8 + 4 + 1 + 16 + 4;
    let mut longer = bytes[..bytes.len() - 4].to_vec();
    longer[at..at + 4].copy_from_slice(&((SEGMENT_ENTRY_V8 + 8) as u32).to_le_bytes());
    let path_at = at + 4 + SEGMENT_ENTRY_V8;
    longer.splice(path_at..path_at, [0xAAu8; 8]);
    let crc = crc32c::crc32c(&longer);
    longer.extend_from_slice(&crc.to_le_bytes());
    let back = TableManifest::deserialize(&longer).unwrap().manifest;
    assert_eq!(back.segments[0].file_path, PathBuf::from("1.vol"));
}

#[test]
fn a_manifest_newer_than_this_build_or_with_a_v7_checksum_is_refused() {
    let mut m = TableManifest::new("t");
    m.add_segment(meta_for_ids(1, &[1, 2, 3]));
    let bytes = m.serialize(&TombstoneSet::default()).unwrap();
    let mut payload = bytes[..bytes.len() - 4].to_vec();
    payload[4..8].copy_from_slice(&(MANIFEST_VERSION + 1).to_le_bytes());
    let crc = crc32c::crc32c(&payload);
    payload.extend_from_slice(&crc.to_le_bytes());
    assert!(TableManifest::deserialize(&payload).is_err());

    let mut ieee = bytes[..bytes.len() - 4].to_vec();
    let crc = crc32fast::hash(&ieee);
    ieee.extend_from_slice(&crc.to_le_bytes());
    assert!(TableManifest::deserialize(&ieee).is_err());
}

/// The visibility every segment would get from a computation over the
/// manager's segments as they stand
fn reference_visibility(mgr: &SegmentManager) -> Vec<(u64, Option<Vec<u64>>)> {
    let order: Vec<u64> = mgr
        .manifest
        .read()
        .segments
        .iter()
        .map(|m| m.segment_id)
        .collect();
    let bounds = segment_bounds(&mgr.manifest.read().segments);
    let mut map = (*mgr.segments_raw()).clone();
    compute_visibility_bitmaps(&order, &bounds, &mut map);
    order
        .iter()
        .map(|id| (*id, map[id].visible.as_ref().map(|v| (**v).clone())))
        .collect()
}

fn published_visibility(mgr: &SegmentManager) -> Vec<(u64, Option<Vec<u64>>)> {
    let order: Vec<u64> = mgr
        .manifest
        .read()
        .segments
        .iter()
        .map(|m| m.segment_id)
        .collect();
    let map = mgr.segments_raw();
    order
        .iter()
        .map(|id| (*id, map[id].visible.as_ref().map(|v| (**v).clone())))
        .collect()
}

#[test]
fn a_publication_prepared_outside_the_locks_is_the_one_computed_under_them() {
    let mgr = SegmentManager::new("publish", None);
    let a: Vec<i64> = (1..=70).collect();
    let b: Vec<i64> = (50..=120).collect();
    mgr.register_segment(1, volume_of(&a), meta_for_ids(1, &a), None)
        .unwrap();
    mgr.register_segment(2, volume_of(&b), meta_for_ids(2, &b), None)
        .unwrap();
    // A is rewritten as C; C keeps A's place, and B still masks the ids
    // it shares with C
    let c: Vec<i64> = (1..=70).collect();
    let outputs = vec![(3, volume_of(&c), meta_for_ids(3, &c))];
    let owners = mgr.output_owners(&outputs, Vec::new());
    let prepared = mgr.prepare_publication(&outputs, &[1], &owners);
    assert!(mgr
        .commit_publication(prepared, &outputs, &[1], None, &owners, true, || {})
        .unwrap()
        .is_ok_and(|fresh| fresh));
    let order: Vec<u64> = mgr
        .manifest
        .read()
        .segments
        .iter()
        .map(|m| m.segment_id)
        .collect();
    assert_eq!(order, vec![3, 2]);
    assert_eq!(published_visibility(&mgr), reference_visibility(&mgr));
    let c_visible = mgr.segments_raw()[&3]
        .visible
        .clone()
        .expect("C overlaps B");
    assert!(c_visible[0] & 1 == 1, "id 1 is C's alone");
    let masked = (0..70)
        .filter(|i| c_visible[i >> 6] & (1u64 << (i & 63)) == 0)
        .count();
    assert_eq!(masked, 21, "ids 50 to 70 are B's");
}

/// `volume_of(ids)` written out and read back, its order undecided as a
/// reopen leaves it until a lookup
fn reopened_volume_of(dir: &std::path::Path, id: u64, ids: &[i64]) -> Arc<FrozenVolume> {
    let path =
        crate::storage::volume::io::write_volume_to_disk(dir, "t", id, &volume_of(ids)).unwrap();
    Arc::new(crate::storage::volume::io::read_volume_from_disk(&path).unwrap())
}

fn register_prepared(mgr: &SegmentManager, id: u64, ids: &[i64]) -> bool {
    let volume = volume_of(ids);
    let prepared = mgr.prepare_registration(std::slice::from_ref(&volume));
    mgr.register_sealed(
        vec![(id, volume, meta_for_ids(id, ids), None, None, None)],
        prepared,
        None,
        None,
    )
    .is_ok()
}

#[test]
fn a_seal_registration_prepared_outside_the_locks_is_the_full_computation() {
    let mgr = SegmentManager::new("register_prepared", None);
    let a: Vec<i64> = (1..=200).collect();
    let b: Vec<i64> = (150..=300).collect();
    let c: Vec<i64> = (1000..=1100).collect();
    mgr.register_segment(1, volume_of(&a), meta_for_ids(1, &a), None)
        .unwrap();
    mgr.register_segment(2, volume_of(&b), meta_for_ids(2, &b), None)
        .unwrap();
    mgr.register_segment(3, volume_of(&c), meta_for_ids(3, &c), None)
        .unwrap();
    // Masks rows of A that B masked already, rows of B, and one of C
    let d: Vec<i64> = (100..=160).chain([1050, 5000]).collect();
    assert!(register_prepared(&mgr, 4, &d), "nothing moved in between");
    assert_eq!(published_visibility(&mgr), reference_visibility(&mgr));
    // A volume in key order holds its ids out of id order
    let e: Vec<i64> = vec![1099, 7, 250, 3, 1001];
    assert!(register_prepared(&mgr, 5, &e));
    assert_eq!(published_visibility(&mgr), reference_visibility(&mgr));
    // Ids no older segment holds change no bitmap
    let f: Vec<i64> = (9000..=9100).collect();
    let before = published_visibility(&mgr);
    assert!(register_prepared(&mgr, 6, &f));
    let mut expected = before;
    expected.push((6, None));
    assert_eq!(published_visibility(&mgr), expected);
    // An older volume smaller than the new one, spanning its range with
    // none of its ids, is walked itself
    let g: Vec<i64> = vec![20_000, 1_000_000];
    mgr.register_segment(7, volume_of(&g), meta_for_ids(7, &g), None)
        .unwrap();
    let h: Vec<i64> = (20_001..=120_000).collect();
    assert!(register_prepared(&mgr, 8, &h));
    assert_eq!(published_visibility(&mgr), reference_visibility(&mgr));
    assert!(mgr.segments_raw()[&7].visible.is_none(), "nothing shared");
}

#[test]
fn many_seal_registrations_prepared_outside_the_locks_track_the_full_computation() {
    let mgr = SegmentManager::new("register_prepared_many", None);
    let dir = tempfile::tempdir().unwrap();
    let mut x: u64 = 0x2545_F491_4F6C_DD1D;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    for id in 1..=12u64 {
        let start = (next() % 400) as i64;
        let len = 1 + (next() % 150) as i64;
        let mut ids: Vec<i64> = (start..start + len).filter(|_| next() % 3 != 0).collect();
        if ids.is_empty() {
            ids.push(start);
        }
        if id % 2 == 0 {
            ids.reverse();
        }
        // Some volumes are read back with their order undecided, and every
        // third round the older segments have theirs decided, as a lookup
        // decides it, so both ways of masking are compared
        if id % 3 == 0 {
            for cs in mgr.segments_raw().values() {
                let _ = cs.volume.row_order();
            }
        }
        if id % 4 == 1 {
            // Loaded as a reopen loads it, so it is older with its order
            // undecided when the next seals register
            let volume = reopened_volume_of(dir.path(), id, &ids);
            mgr.register_segment(id, volume, meta_for_ids(id, &ids), None)
                .unwrap();
        } else {
            assert!(register_prepared(&mgr, id, &ids));
        }
        assert_eq!(
            published_visibility(&mgr),
            reference_visibility(&mgr),
            "after registration {id}"
        );
    }
}

#[test]
fn a_seal_registration_sorts_no_permutation_for_an_older_volume() {
    let mgr = SegmentManager::new("register_no_permutation", None);
    // A volume in key order holds its ids out of id order, and one read
    // back from its file has its order undecided until a lookup
    let a: Vec<i64> = (1..=300).rev().collect();
    let dir = tempfile::tempdir().unwrap();
    let reopened = reopened_volume_of(dir.path(), 1, &a);
    mgr.register_segment(1, reopened, meta_for_ids(1, &a), None)
        .unwrap();
    let d: Vec<i64> = (100..=110).collect();
    assert!(register_prepared(&mgr, 2, &d));
    assert_eq!(published_visibility(&mgr), reference_visibility(&mgr));
    assert!(
        mgr.segments_raw()[&1].volume.meta.row_order.get().is_none(),
        "the older volume's order is left undecided"
    );
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_read_by_key_finds_a_volumes_order_without_the_manifest_lock() {
    use crate::storage::failpoints::volume::when_row_order_is_asked;
    let mgr = Arc::new(SegmentManager::new("row_order_unlocked", None));
    let older: Vec<i64> = (1..=300).rev().collect();
    let dir = tempfile::tempdir().unwrap();
    let reopened = reopened_volume_of(dir.path(), 1, &older);
    mgr.register_segment(1, reopened, meta_for_ids(1, &older), None)
        .unwrap();
    let newer: Vec<i64> = (100..=110).collect();
    assert!(register_prepared(&mgr, 2, &newer));
    let read = |id: i64| {
        let mut rows = crate::core::RowVec::new();
        let cut = crate::storage::mvcc::registry::CommitCut::every();
        mgr.get_cold_rows_normalized([id], None, &cut, &mut rows)
            .unwrap();
        rows.iter().map(|(id, _)| *id).collect::<Vec<_>>()
    };
    let known = || mgr.segments_raw()[&1].volume.meta.row_order.get().is_some();
    assert_eq!(read(105), [105]);
    assert!(!known(), "a row the newer volume holds asks no older one");
    let unlocked = Arc::new(parking_lot::Mutex::new(None));
    let (seen, asked) = (Arc::clone(&unlocked), Arc::clone(&mgr));
    when_row_order_is_asked(move || {
        *seen.lock() = Some(asked.manifest.try_write().is_some());
    });
    assert_eq!(read(200), [200]);
    assert_eq!(*unlocked.lock(), Some(true));
    assert!(known());
    assert_eq!(read(201), [201]);
    assert!(read(301).is_empty());
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_read_by_key_lists_the_volume_added_after_it_made_room() {
    use crate::storage::failpoints::volume::after_many_volumes_room_made;
    let mgr = Arc::new(SegmentManager::new("volume_added_after_room", None));
    let add = |mgr: &SegmentManager, id: i64| {
        mgr.register_segment(
            id as u64,
            volume_of(&[id]),
            meta_for_ids(id as u64, &[id]),
            None,
        )
        .unwrap();
    };
    for id in 1..=18 {
        add(&mgr, id);
    }
    let added = Arc::clone(&mgr);
    after_many_volumes_room_made(move || add(&added, 19));
    let mut rows = crate::core::RowVec::new();
    let cut = crate::storage::mvcc::registry::CommitCut::every();
    mgr.get_cold_rows_normalized([1, 18, 19, 20], None, &cut, &mut rows)
        .unwrap();
    let read: Vec<i64> = rows.iter().map(|(id, _)| *id).collect();
    assert_eq!(read, [1, 18, 19]);
}

/// Two segments, and a preparation for ids 50 to 60 made before the
/// second one masked rows it never saw
fn stale_registration(name: &str) -> (SegmentManager, Vec<SealedEntry>, PreparedRegistration) {
    let mgr = SegmentManager::new(name, None);
    let a: Vec<i64> = (1..=100).collect();
    mgr.register_segment(1, volume_of(&a), meta_for_ids(1, &a), None)
        .unwrap();
    let d: Vec<i64> = (50..=60).collect();
    let volume = volume_of(&d);
    let prepared = mgr.prepare_registration(std::slice::from_ref(&volume));
    let b: Vec<i64> = vec![55, 70, 200];
    mgr.register_segment(2, volume_of(&b), meta_for_ids(2, &b), None)
        .unwrap();
    let entries = vec![(3, volume, meta_for_ids(3, &d), None, None, None)];
    (mgr, entries, prepared)
}

#[test]
fn a_stale_seal_registration_publishes_nothing_and_is_prepared_again() {
    let (mgr, entries, prepared) = stale_registration("register_prepared_stale");
    let before = published_visibility(&mgr);
    let Err((entries, stale)) = mgr.register_sealed(entries, prepared, None, None).unwrap() else {
        panic!("a stale preparation is not published");
    };
    assert_eq!(published_visibility(&mgr), before, "nothing published");
    assert!(
        !stale.changes.is_empty(),
        "the preparation comes back with its bitmaps"
    );
    drop(stale);
    let volumes: Vec<Arc<FrozenVolume>> = entries.iter().map(|e| Arc::clone(&e.1)).collect();
    let prepared = mgr.prepare_registration(&volumes);
    assert!(
        mgr.register_sealed(entries, prepared, None, None).is_ok(),
        "prepared again, it stands"
    );
    assert_eq!(published_visibility(&mgr), reference_visibility(&mgr));
}

#[test]
fn a_replacement_handed_back_runs_nothing_before_it_is_visible() {
    let mgr = SegmentManager::new("replacement_before_visible", None);
    let a: Vec<i64> = (1..=70).collect();
    mgr.register_segment(1, volume_of(&a), meta_for_ids(1, &a), None)
        .unwrap();
    let outputs = vec![(3, volume_of(&a), meta_for_ids(3, &a))];
    let prepared = mgr.prepare_replacement(outputs, &[1], Vec::new());
    let d: Vec<i64> = vec![2, 130];
    mgr.register_segment(4, volume_of(&d), meta_for_ids(4, &d), None)
        .unwrap();
    let ran = std::cell::Cell::new(0);
    let Ok(Err(stale)) = mgr.commit_replacement_with(prepared, None, || ran.set(ran.get() + 1))
    else {
        panic!("a preparation a seal moved under is handed back");
    };
    assert_eq!(ran.get(), 0, "ran for a replacement handed back");
    let (volumes, ids, sides) = (*stale).into_parts();
    let prepared = mgr.prepare_replacement(volumes, &ids, sides);
    assert!(mgr
        .commit_replacement_with(prepared, None, || ran.set(ran.get() + 1))
        .is_ok_and(|done| done.is_ok()));
    assert_eq!(ran.get(), 1, "ran once for the published replacement");
}

#[test]
fn a_publication_prepared_on_a_stale_snapshot_is_computed_under_the_locks() {
    let mgr = SegmentManager::new("publish_stale", None);
    let a: Vec<i64> = (1..=70).collect();
    let b: Vec<i64> = (50..=120).collect();
    mgr.register_segment(1, volume_of(&a), meta_for_ids(1, &a), None)
        .unwrap();
    mgr.register_segment(2, volume_of(&b), meta_for_ids(2, &b), None)
        .unwrap();
    let c: Vec<i64> = (1..=70).collect();
    let outputs = vec![(3, volume_of(&c), meta_for_ids(3, &c))];
    let owners = mgr.output_owners(&outputs, Vec::new());
    let prepared = mgr.prepare_publication(&outputs, &[1], &owners);
    // A seal lands in between: D takes ids 2 and 130 from everyone below
    let d: Vec<i64> = vec![2, 130];
    mgr.register_segment(4, volume_of(&d), meta_for_ids(4, &d), None)
        .unwrap();
    assert!(mgr
        .commit_publication(prepared, &outputs, &[1], None, &owners, true, || {})
        .unwrap()
        .is_ok_and(|fresh| !fresh));
    let order: Vec<u64> = mgr
        .manifest
        .read()
        .segments
        .iter()
        .map(|m| m.segment_id)
        .collect();
    assert_eq!(order, vec![3, 2, 4]);
    assert_eq!(published_visibility(&mgr), reference_visibility(&mgr));
    let c_visible = mgr.segments_raw()[&3]
        .visible
        .clone()
        .expect("C overlaps B and D");
    assert!(c_visible[0] & (1 << 1) == 0, "id 2 is D's");
    assert!(c_visible[0] & 1 == 1, "id 1 is C's");
}

#[test]
fn a_publication_of_nothing_keeps_the_volume_a_seal_added_meanwhile_visible() {
    let mgr = SegmentManager::new("publish_empty", None);
    let a: Vec<i64> = (1..=10).collect();
    mgr.register_segment(1, volume_of(&a), meta_for_ids(1, &a), None)
        .unwrap();
    // Every row of A is gone: the compaction publishes nothing, and a
    // seal lands between its two steps
    let b: Vec<i64> = vec![20, 21];
    let fresh = mgr
        .publish_with(Vec::new(), &[1], None, Vec::new(), |mgr| {
            mgr.register_segment(2, volume_of(&b), meta_for_ids(2, &b), None)
                .unwrap();
        })
        .unwrap();
    assert!(!fresh);
    assert!(mgr.has_segments(), "the sealed volume is there to read");
    let order: Vec<u64> = mgr
        .manifest
        .read()
        .segments
        .iter()
        .map(|m| m.segment_id)
        .collect();
    assert_eq!(order, vec![2]);
    assert!(mgr.segments_raw().contains_key(&2));
}

#[test]
fn test_eviction_lifecycle() {
    use crate::core::{DataType, Row, SchemaBuilder, Value};

    let schema = SchemaBuilder::new("evict_test")
        .column("id", DataType::Integer, false, true)
        .column("name", DataType::Text, false, false)
        .build();

    let mgr = SegmentManager::new("evict_test", None);

    // Register a volume (simulates seal). VolumeBuilder produces hot (eager) volumes.
    let mut builder = super::super::writer::VolumeBuilder::new(&schema);
    for i in 1..=100i64 {
        builder.add_row(
            i,
            &Row::from_values(vec![Value::Integer(i), Value::from(format!("name_{}", i))]),
        );
    }
    let mut volume = builder.finish().unwrap();
    // Attach compressed store so hot→warm transition works.
    let (_, store) = crate::storage::volume::io::serialize_v4_public(&volume).unwrap();
    volume.columns.attach_compressed_store(store);
    let volume = Arc::new(volume);

    mgr.register_segment(
        1,
        volume,
        SegmentMeta {
            segment_id: 1,
            file_path: PathBuf::from("test.vol"),
            row_count: 100,
            min_row_id: 1,
            max_row_id: 100,
            creation_lsn: 0,
            seal_seq: 0,
            schema_version: 0,
        },
        None,
    )
    .unwrap();

    // Verify: volume starts hot (eager + compressed store).
    {
        let segs = mgr.segments_raw();
        let cs = segs.get(&1).unwrap();
        assert!(cs.volume.columns.is_eager(), "should start hot");
        assert!(
            cs.volume.columns.has_compressed_store(),
            "should have compressed store"
        );
        assert!(!cs.volume.is_warm(), "hot is not warm");
        assert!(!cs.volume.is_cold(), "hot is not cold");
    }

    // Data is correct while hot.
    {
        let vols = mgr.get_volumes_newest_first().unwrap();
        let (_, cs) = &vols[0];
        let row = cs.volume.get_row(0).unwrap();
        assert_eq!(row[0], Value::Integer(1));
    }

    // GLOBAL_EVICTION_EPOCH is process-global: epoch-driving tests
    // must serialize and use base-relative epochs or they corrupt
    // each other's idle-cycle accounting under parallel test runs.
    let _epoch_guard = EVICTION_EPOCH_LOCK.lock();
    let base =
        super::super::writer::GLOBAL_EVICTION_EPOCH.load(std::sync::atomic::Ordering::Relaxed);

    // Helper: mirror engine's evict_idle_volumes behavior.
    // Engine does: fetch_add → GLOBAL.fetch_max → mgr.evict_idle_volumes.
    let run_eviction = |mgr: &SegmentManager, epoch: u64| {
        super::super::writer::GLOBAL_EVICTION_EPOCH
            .fetch_max(base + epoch, std::sync::atomic::Ordering::Relaxed);
        mgr.evict_idle_volumes(base + epoch, false);
    };

    // ── Eviction cycle 0..2: not enough idle cycles, no eviction ──
    for epoch in 0..3u64 {
        run_eviction(&mgr, epoch);
        let segs = mgr.segments_raw();
        let cs = segs.get(&1).unwrap();
        assert!(
            cs.volume.columns.is_eager(),
            "epoch {}: should still be hot (< MIN_IDLE_CYCLES)",
            epoch
        );
    }

    // ── Eviction cycle 3: idle for 3 cycles → hot → warm ──
    run_eviction(&mgr, 3);
    {
        let segs = mgr.segments_raw();
        let cs = segs.get(&1).unwrap();
        assert!(
            cs.volume.is_warm(),
            "epoch 3: should be warm after eviction"
        );
        assert!(
            !cs.volume.columns.is_eager(),
            "epoch 3: warm means not eager"
        );
        assert!(
            cs.volume.columns.has_compressed_store(),
            "epoch 3: warm still has compressed store"
        );
    }

    // Data is correct while warm (decompresses from compressed store).
    {
        let vols = mgr.get_volumes_newest_first().unwrap();
        let (_, cs) = &vols[0];
        let row = cs.volume.get_row(49).unwrap();
        assert_eq!(row[0], Value::Integer(50));
    }

    // ── Mark accessed (simulates a query) → should NOT be evicted ──
    // get_volumes_newest_first marks all volumes.
    let _ = mgr.get_volumes_newest_first();

    // Eviction cycles 4..6: volume was accessed, should stay warm/hot.
    for epoch in 4..7u64 {
        run_eviction(&mgr, epoch);
        let segs = mgr.segments_raw();
        let cs = segs.get(&1).unwrap();
        assert!(
            !cs.volume.is_cold(),
            "epoch {}: actively queried volume should NOT go cold",
            epoch
        );
    }

    // ── Stop querying. After idle cycles: should eventually go cold ──
    // The volume was marked u64::MAX by get_volumes_newest_first and
    // the eviction at epoch 4 reset it to 4. The row read above went
    // through the row's group, not the whole column, so the volume is
    // still warm: at epoch 6 the delta is 2 and it stays, at epoch 7
    // the delta is 3 and warm goes cold
    {
        let segs = mgr.segments_raw();
        let cs = segs.get(&1).unwrap();
        assert!(cs.volume.is_warm(), "epoch 6: delta=2, still warm");
    }
    run_eviction(&mgr, 7);
    {
        let segs = mgr.segments_raw();
        let cs = segs.get(&1).unwrap();
        assert!(
            cs.volume.is_cold(),
            "epoch 7: should be cold after 3 idle cycles"
        );
        assert!(
            !cs.volume.columns.has_compressed_store(),
            "cold has no compressed store"
        );
    }

    // Metadata still accessible on cold volumes.
    assert!(
        mgr.row_exists(50).unwrap(),
        "metadata (row_ids) should work on cold"
    );
    assert_eq!(mgr.total_row_count(), 100);

    // Volume is still in the map (not removed).
    assert_eq!(mgr.segment_count(), 1);
}

#[test]
fn a_rename_moves_the_files_before_the_name_changes() {
    use crate::core::{DataType, Row, SchemaBuilder, Value};
    let dir = tempfile::tempdir().unwrap();
    let schema = SchemaBuilder::new("before")
        .column("id", DataType::Integer, false, true)
        .build();
    let mut builder = super::super::writer::VolumeBuilder::new(&schema);
    for i in 1..=10i64 {
        builder.add_row(i, &Row::from_values(vec![Value::Integer(i)]));
    }
    let volume = builder.finish().unwrap();
    let path =
        crate::storage::volume::io::write_volume_to_disk(dir.path(), "before", 1, &volume).unwrap();
    let mgr = SegmentManager::new("before", Some(dir.path().to_path_buf()));
    mgr.register_segment(
        1,
        Arc::new(crate::storage::volume::io::read_volume_from_disk(&path).unwrap()),
        SegmentMeta {
            segment_id: 1,
            file_path: PathBuf::from("vol_0000000000000001.vol"),
            row_count: 10,
            min_row_id: 1,
            max_row_id: 10,
            creation_lsn: 0,
            seal_seq: 0,
            schema_version: 0,
        },
        None,
    )
    .unwrap();
    assert!(mgr.segments_raw().get(&1).unwrap().volume.is_warm());
    // A reader holds the volume across the move; while the files move
    // the name is still the old one
    let held = Arc::clone(&mgr.segments_raw().get(&1).unwrap().volume);
    mgr.rename_with("after", || {
        assert_eq!(mgr.table_name(), "before");
        super::super::writer::VolumeFile::relocate(
            &dir.path().join("before"),
            &dir.path().join("after"),
            || std::fs::rename(dir.path().join("before"), dir.path().join("after")),
        )
    })
    .unwrap();
    assert_eq!(mgr.table_name(), "after");
    // The reader still holding the volume reads it at its new place,
    // and a reload finds it there too
    assert_eq!(held.get_row(9).unwrap()[0], Value::Integer(10));
    let cold = Arc::new(held.to_cold());
    drop(held);
    drop(cold);
    let reloaded = mgr.ensure_volume(1).unwrap().unwrap();
    assert_eq!(reloaded.get_row(9).unwrap()[0], Value::Integer(10));
    // A failed move leaves the name as it was
    let error = mgr
        .rename_with("elsewhere", || Err(std::io::Error::other("no move")))
        .unwrap_err();
    assert_eq!(error.to_string(), "no move");
    assert_eq!(mgr.table_name(), "after");
}

#[test]
fn a_registration_keeps_its_file_when_a_rename_attempts_to_split_owner_acquisition() {
    use super::super::writer::VolumeFile;
    use std::sync::atomic::{AtomicBool, Ordering};

    let dir = tempfile::tempdir().unwrap();
    let volume = volume_of(&[1, 2]);
    assert!(volume.file_owner().is_none());
    crate::storage::volume::io::write_volume_to_disk(dir.path(), "before", 1, &volume).unwrap();
    let mgr = Arc::new(SegmentManager::new(
        "before",
        Some(dir.path().to_path_buf()),
    ));
    let moved = Arc::new(AtomicBool::new(false));
    let move_table = {
        let mgr = Arc::clone(&mgr);
        let moved = Arc::clone(&moved);
        let before = dir.path().join("before");
        let after = dir.path().join("after");
        move || {
            mgr.rename_with("after", || {
                VolumeFile::relocate(&before, &after, || std::fs::rename(&before, &after))
            })
            .unwrap();
            moved.store(true, Ordering::Relaxed);
        }
    };
    crate::storage::failpoints::volume::after_volume_file_path({
        let mgr = Arc::clone(&mgr);
        let move_table = move_table.clone();
        move || {
            let rename_can_start = mgr.reloading.try_lock().is_some();
            if rename_can_start {
                move_table();
            }
        }
    });
    mgr.register_segment(
        1,
        Arc::new(volume.to_cold()),
        meta_for_ids(1, &[1, 2]),
        None,
    )
    .unwrap();
    if !moved.load(Ordering::Relaxed) {
        move_table();
    }

    let view = mgr.cold_snapshot();
    let file = view.segs[&1].file.as_ref().unwrap();
    assert!(
        file.path().exists(),
        "the captured owner must follow the file"
    );
    let loaded = mgr.ensure_pinned_volume(1, file).unwrap().unwrap();
    assert_eq!(loaded.get_row(1).unwrap()[0], Value::Integer(2));
}

#[test]
fn test_cold_reload_failure_fails_closed() {
    use crate::core::{DataType, Row, SchemaBuilder, Value};

    let schema = SchemaBuilder::new("cold_fail")
        .column("id", DataType::Integer, false, true)
        .build();

    // No volume_dir: once the volume goes cold there is nowhere to
    // reload it from, which models a reload failure deterministically.
    let mgr = SegmentManager::new("cold_fail", None);
    let mut builder = super::super::writer::VolumeBuilder::new(&schema);
    for i in 1..=100i64 {
        builder.add_row(i, &Row::from_values(vec![Value::Integer(i)]));
    }
    let mut volume = builder.finish().unwrap();
    let (_, store) = crate::storage::volume::io::serialize_v4_public(&volume).unwrap();
    volume.columns.attach_compressed_store(store);
    mgr.register_segment(
        1,
        Arc::new(volume),
        SegmentMeta {
            segment_id: 1,
            file_path: PathBuf::from("cold_fail.vol"),
            row_count: 100,
            min_row_id: 1,
            max_row_id: 100,
            creation_lsn: 0,
            seal_seq: 0,
            schema_version: 0,
        },
        None,
    )
    .unwrap();

    let _epoch_guard = EVICTION_EPOCH_LOCK.lock();
    let base =
        super::super::writer::GLOBAL_EVICTION_EPOCH.load(std::sync::atomic::Ordering::Relaxed);
    let run_eviction = |mgr: &SegmentManager, epoch: u64| {
        super::super::writer::GLOBAL_EVICTION_EPOCH
            .fetch_max(base + epoch, std::sync::atomic::Ordering::Relaxed);
        mgr.evict_idle_volumes(base + epoch, false);
    };
    for epoch in 0..=10u64 {
        run_eviction(&mgr, epoch);
    }
    assert!(
        mgr.segments_raw().get(&1).unwrap().volume.is_cold(),
        "precondition: volume must be cold"
    );

    // Every data-access path must fail closed instead of silently
    // serving a partial (or empty) view of the table.
    assert!(mgr.ensure_volume(1).is_err(), "ensure_volume must fail");
    assert!(
        mgr.get_volumes_newest_first().is_err(),
        "get_volumes_newest_first must fail instead of dropping the segment"
    );
    assert!(
        mgr.segments_snapshot().is_err(),
        "the DML statement snapshot must fail before any mutation"
    );
    let snap = mgr.statement_snapshot();
    assert!(snap.has_cold);
    assert!(
        snap.volume(&mgr, 1, &snap.segs[&1]).is_err(),
        "a statement's read of the cold volume must fail closed too"
    );
}

#[test]
fn a_statement_snapshot_reads_the_cold_flag_with_its_map() {
    let mgr = Arc::new(SegmentManager::new("cold_flag", None));
    let writer = Arc::clone(&mgr);
    let blocked = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let seen = Arc::clone(&blocked);
    // Between the map and the flag, a publication only attempts the
    // write lock: waiting for it under the read guard would deadlock
    crate::storage::failpoints::volume::on_cold_map_captured(move || {
        let attempt = std::thread::spawn(move || writer.segments.try_write().is_none());
        seen.store(attempt.join().unwrap(), std::sync::atomic::Ordering::SeqCst);
    });
    let _snap = mgr.statement_snapshot();
    assert!(
        blocked.load(std::sync::atomic::Ordering::SeqCst),
        "no publication lands between the captured map and its cold flag"
    );
}

#[test]
fn test_statement_snapshot_survives_concurrent_compaction() {
    use crate::core::{DataType, Row, SchemaBuilder, Value};

    let schema = SchemaBuilder::new("snap_compact")
        .column("id", DataType::Integer, false, true)
        .build();
    let mgr = SegmentManager::new("snap_compact", None);

    let build_volume = |vals: std::ops::RangeInclusive<i64>| {
        let mut b = super::super::writer::VolumeBuilder::new(&schema);
        for i in vals {
            b.add_row(i, &Row::from_values(vec![Value::Integer(i)]));
        }
        Arc::new(b.finish().unwrap())
    };

    mgr.register_segment(
        1,
        build_volume(1..=10),
        SegmentMeta {
            segment_id: 1,
            file_path: PathBuf::from("s1.vol"),
            row_count: 10,
            min_row_id: 1,
            max_row_id: 10,
            creation_lsn: 0,
            seal_seq: 0,
            schema_version: 0,
        },
        None,
    )
    .unwrap();

    let snap = mgr.statement_snapshot();

    // Background compaction replaces segment 1 with segment 2 while the
    // statement snapshot is live.
    mgr.replace_segments_atomic_multi(
        vec![(
            2,
            build_volume(1..=10),
            SegmentMeta {
                segment_id: 2,
                file_path: PathBuf::from("s2.vol"),
                row_count: 10,
                min_row_id: 1,
                max_row_id: 10,
                creation_lsn: 0,
                seal_seq: 1,
                schema_version: 0,
            },
        )],
        &[1],
        None,
        Vec::new(),
    )
    .unwrap();

    // The snapshot must keep serving ITS view: segment 1, one volume.
    // (The live-manifest ordering bug returned zero volumes here.)
    let vols = snap.volumes_newest_first();
    assert_eq!(vols.len(), 1, "snapshot must not lose its segment");
    assert_eq!(vols[0].0, 1);
    assert_eq!(vols[0].1.volume.get_row(0).unwrap()[0], Value::Integer(1));
}
#[test]
fn test_unique_lookup_uses_statement_snapshot_not_live_state() {
    use crate::core::{DataType, Row, SchemaBuilder, Value};

    let schema = SchemaBuilder::new("uniq_snap")
        .column("id", DataType::Integer, false, true)
        .build();
    // No volume_dir: once the live map goes cold, live lookups must
    // fail to reload while the statement snapshot keeps working.
    let mgr = SegmentManager::new("uniq_snap", None);
    let mut b = super::super::writer::VolumeBuilder::new(&schema);
    for i in 1..=10i64 {
        b.add_row(i, &Row::from_values(vec![Value::Integer(i)]));
    }
    let mut volume = b.finish().unwrap();
    let (_, store) = crate::storage::volume::io::serialize_v4_public(&volume).unwrap();
    volume.columns.attach_compressed_store(store);
    mgr.register_segment(
        1,
        Arc::new(volume),
        SegmentMeta {
            segment_id: 1,
            file_path: PathBuf::from("uniq.vol"),
            row_count: 10,
            min_row_id: 1,
            max_row_id: 10,
            creation_lsn: 0,
            seal_seq: 0,
            schema_version: 0,
        },
        None,
    )
    .unwrap();

    let snap = mgr.statement_snapshot();

    let _epoch_guard = EVICTION_EPOCH_LOCK.lock();
    let base =
        super::super::writer::GLOBAL_EVICTION_EPOCH.load(std::sync::atomic::Ordering::Relaxed);
    for e in 0..=10u64 {
        super::super::writer::GLOBAL_EVICTION_EPOCH
            .fetch_max(base + e, std::sync::atomic::Ordering::Relaxed);
        mgr.evict_idle_volumes(base + e, false);
    }
    assert!(
        mgr.segments_raw().get(&1).unwrap().volume.is_cold(),
        "precondition: live map must be cold"
    );

    let target = Value::Integer(5);
    let defaults = [Value::Integer(0)];
    // The statement-snapshot lookup keeps serving its view
    let found = mgr
        .find_row_id_by_values_in(&snap, &[0], &[&target], &defaults)
        .unwrap();
    assert_eq!(found, Some(5), "snapshot lookup must succeed");
}
