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

use std::sync::Arc;

use crate::core::{DataType, Row, Schema};

use super::super::column::ROW_GROUP_SIZE;
use super::super::row_ids::RowIds;
use super::blocks::{ReadAhead, ADVISED, READ_AHEAD_BLOCKS, READ_AHEAD_BYTES};
use super::file::VOLUME_FILES;

use super::*;
use crate::core::SchemaBuilder;

#[test]
fn a_far_time_appended_as_its_word_reads_as_the_row_path_writes_it() {
    let schema = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .column("ts", DataType::Timestamp, true, false)
        .build();
    let t = crate::core::parse_timestamp("2254-01-01 00:00:00.000001").unwrap();
    let row = Row::from_values(vec![Value::Integer(1), Value::Timestamp(t)]);
    let mut by_row = VolumeBuilder::new(&schema);
    by_row.add_row(1, &row);
    let word = crate::core::value::timestamp_code(&t).unwrap();
    let mut by_word = VolumeBuilder::new(&schema);
    let cells = [
        TypedCells::Int64 {
            values: &[1],
            nulls: &[false],
        },
        TypedCells::TimestampWords {
            values: &[word],
            nulls: &[false],
        },
    ];
    by_word.append_typed(&[1], &cells).unwrap();
    let hash = super::super::column::ColumnBloomFilter::hash_value_static(&row[1]);
    for builder in [by_row, by_word] {
        let volume = builder.finish().unwrap();
        assert_eq!(volume.get_row(0).unwrap(), row);
        assert!(volume.blooms.might_contain_hash(1, hash).unwrap());
    }
}

fn test_schema() -> Schema {
    SchemaBuilder::new("test")
        .column("id", DataType::Integer, false, true)
        .column("time", DataType::Timestamp, false, false)
        .column("exchange", DataType::Text, false, false)
        .column("price", DataType::Float, false, false)
        .build()
}

/// A retirement is not a deletion: the file goes when its last holder
/// lets go, so a reader that pinned it reads on past the compaction that
/// retired it. This is the route the engine's cleanup takes for a volume
/// whose blocks are in RAM rather than in its file.
#[test]
fn a_retired_file_goes_when_its_last_holder_lets_go() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("v.vol");
    std::fs::write(&path, b"x").unwrap();

    let reader = VolumeFile::shared(&path);
    VolumeFile::shared(&path).retire();
    assert!(
        path.exists(),
        "a holder keeps the file after the compaction retires it"
    );

    drop(reader);
    assert!(!path.exists(), "the last holder's drop removes it");
}

#[test]
fn a_new_file_owner_waits_for_the_previous_owners_cleanup() {
    for retired in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("v.vol");
        std::fs::write(&path, b"old").unwrap();
        let old = VolumeFile::shared(&path);
        if retired {
            old.retire();
        }
        let weak = Arc::downgrade(&old);
        let mut registry = VOLUME_FILES.lock();
        let dropping = std::thread::spawn(move || drop(old));
        while weak.strong_count() != 0 {
            std::thread::yield_now();
        }
        let new = VolumeFile::shared_in(&path, &mut registry);
        let exists = path.exists();
        std::fs::write(&path, b"new").unwrap();
        drop(registry);
        dropping.join().unwrap();
        assert_eq!(exists, !retired);
        assert_eq!(std::fs::read(&path).unwrap(), b"new");
        drop(new);
    }
}

#[test]
fn a_read_during_a_move_waits_for_it() {
    let dir = tempfile::tempdir().unwrap();
    let old_dir = dir.path().join("old");
    let new_dir = dir.path().join("new");
    std::fs::create_dir(&old_dir).unwrap();
    std::fs::write(old_dir.join("v.vol"), b"x").unwrap();
    let file = VolumeFile::shared(&old_dir.join("v.vol"));
    let reader = Arc::clone(&file);
    let (tx, rx) = std::sync::mpsc::channel();
    let read = parking_lot::Mutex::new(None);
    VolumeFile::relocate(&old_dir, &new_dir, || {
        let reader = Arc::clone(&reader);
        let tx = tx.clone();
        *read.lock() = Some(std::thread::spawn(move || {
            let opened = reader.open().map(|_| reader.path());
            tx.send(()).unwrap();
            opened
        }));
        // The read waits until the move is done
        assert!(rx
            .recv_timeout(std::time::Duration::from_millis(200))
            .is_err());
        std::fs::rename(&old_dir, &new_dir)
    })
    .unwrap();
    let opened = read.lock().take().unwrap().join().unwrap();
    assert_eq!(opened.unwrap(), new_dir.join("v.vol"));
    assert_eq!(file.path(), new_dir.join("v.vol"));
}

#[test]
fn a_holder_letting_go_during_a_move_does_not_block_it() {
    let dir = tempfile::tempdir().unwrap();
    let old_dir = dir.path().join("old");
    let new_dir = dir.path().join("new");
    std::fs::create_dir(&old_dir).unwrap();
    std::fs::write(old_dir.join("v.vol"), b"x").unwrap();
    let file = VolumeFile::shared(&old_dir.join("v.vol"));
    file.retire();
    let moved = std::thread::spawn(move || {
        VolumeFile::relocate(&old_dir, &new_dir, || {
            drop(file);
            std::fs::rename(&old_dir, &new_dir)
        })
        .unwrap();
        new_dir
    });
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !moved.is_finished() && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(
        moved.is_finished(),
        "the move waits on its own registry lock"
    );
    let new_dir = moved.join().unwrap();
    // The retired file went with the last holder, at its new place
    assert!(!new_dir.join("v.vol").exists());
    assert!(!dir.path().join("old").join("v.vol").exists());
}

/// Descriptors of this process open on the file with inode `ino`
#[cfg(unix)]
fn descriptors_open(ino: u64) -> usize {
    use std::os::unix::fs::MetadataExt;
    std::fs::read_dir("/dev/fd")
        .unwrap()
        .flatten()
        .filter(|fd| std::fs::metadata(fd.path()).is_ok_and(|m| m.ino() == ino))
        .count()
}

#[test]
fn a_file_whose_last_holder_lets_go_during_a_move_is_removed_at_its_new_place() {
    let dir = tempfile::tempdir().unwrap();
    let old_dir = dir.path().join("old");
    let new_dir = dir.path().join("new");
    std::fs::create_dir(&old_dir).unwrap();
    std::fs::write(old_dir.join("v.vol"), b"x").unwrap();
    let file = VolumeFile::shared(&old_dir.join("v.vol"));
    file.retire();
    // A block read keeps a descriptor the move must not meet
    drop(file.block_reader().unwrap());
    #[cfg(unix)]
    let ino = {
        use std::os::unix::fs::MetadataExt;
        std::fs::metadata(old_dir.join("v.vol")).unwrap().ino()
    };
    let gone = Arc::downgrade(&file);
    let id = file.id;
    // The moves hold the registry; the last holder lets go meanwhile,
    // its drop waiting on the lock
    let mut registry = VOLUME_FILES.lock();
    let letting_go = std::thread::spawn(move || drop(file));
    while gone.strong_count() > 0 {
        std::thread::yield_now();
    }
    let until = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while !crate::storage::failpoints::volume::descriptor_closed_at_drop(id) {
        assert!(
            std::time::Instant::now() < until,
            "the letting-go file's drop did not close its descriptor before the move"
        );
        std::thread::yield_now();
    }
    // There, back, and there again: the same names twice over
    for (from, to) in [
        (&old_dir, &new_dir),
        (&new_dir, &old_dir),
        (&old_dir, &new_dir),
    ] {
        let (result, held) = VolumeFile::relocate_in(&mut registry, from, to, || {
            #[cfg(unix)]
            assert!(
                descriptors_open(ino) == 0,
                "the letting-go file kept its descriptor open during the move"
            );
            std::fs::rename(from, to)
        });
        result.unwrap();
        assert!(held.is_empty());
    }
    drop(registry);
    letting_go.join().unwrap();
    assert!(!new_dir.join("v.vol").exists());
    assert!(!old_dir.exists());
    let registry = VOLUME_FILES.lock();
    assert!(registry.letting_go.is_empty());
    assert!(!registry.files.contains_key(&new_dir.join("v.vol")));
}

#[test]
fn a_row_reader_decodes_each_group_once_for_a_loop() {
    // A cache too small for both groups of both columns, so a reader
    // that let its groups go would decode them again row after row
    let _budget = crate::storage::volume::group_cache::test_budget::hold(1);
    let schema = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .column("name", DataType::Text, true, false)
        .build();
    let rows = ROW_GROUP_SIZE as i64 + 100;
    let mut builder = VolumeBuilder::new(&schema);
    for i in 0..rows {
        builder.add_row(
            i,
            &Row::from_values(vec![Value::Integer(i), Value::text(format!("n{}", i % 7))]),
        );
    }
    let mut volume = builder.finish().unwrap();
    let (_, store) = crate::storage::volume::io::serialize_v4_public(&volume).unwrap();
    volume.columns.attach_compressed_store(store);
    let warm = Arc::new(volume.to_warm().unwrap());
    // Counted on this volume's own store, apart from what other tests
    // decode meanwhile
    let store = warm.columns.compressed_store().unwrap();
    let before = store.decoded_groups();
    let mut reader = RowReader::new(Arc::clone(&warm));
    for i in (0..rows as usize).step_by(97) {
        let row = reader
            .row(
                i,
                &ColumnMapping {
                    sources: Vec::new(),
                    names: Vec::new(),
                    is_identity: true,
                },
            )
            .unwrap();
        assert_eq!(row[0], Value::Integer(i as i64));
    }
    let decoded = store.decoded_groups() - before;
    // Two groups of `name`, each decoded once; `id` is read from the row ids
    assert_eq!(decoded, 2, "groups decoded {decoded} times");
}

#[test]
fn fed_bloom_filters_take_rows_added_either_way() {
    let schema = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .column("name", DataType::Text, true, false)
        .build();
    let mut builder = VolumeBuilder::new(&schema);
    builder.feed_bloom_filters(4);
    builder.add_row(
        1,
        &Row::from_values(vec![Value::Integer(1), Value::text("one")]),
    );
    let ids = [2i64];
    let nulls = [false];
    let name = builder.intern_text(1, "two").unwrap();
    builder
        .append_typed(
            &ids,
            &[
                TypedCells::Int64 {
                    values: &ids,
                    nulls: &nulls,
                },
                TypedCells::Dictionary {
                    ids: &[name],
                    nulls: &nulls,
                },
            ],
        )
        .unwrap();
    let volume = builder.finish().unwrap();
    let bloom = |col| volume.blooms.filter(col).unwrap().unwrap();
    assert!(bloom(0).might_contain(&Value::Integer(1)));
    assert!(bloom(0).might_contain(&Value::Integer(2)));
    assert!(bloom(1).might_contain(&Value::text("one")));
    assert!(bloom(1).might_contain(&Value::text("two")));
}

#[test]
fn a_float_sum_runs_in_row_order_across_typed_batches() {
    // The volume's sum is what add_row reaches row by row: minus 1e308
    // and zeros in one batch, two 1e308 in the next. Summing the
    // second batch on its own overflows before it joins the running sum
    let schema = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .column("v", DataType::Float, false, false)
        .build();
    let mut first = vec![0.0; 4096];
    first[0] = -1e308;
    let second = vec![1e308, 1e308];
    let mut by_rows = VolumeBuilder::new(&schema);
    let mut ids = Vec::new();
    for (i, v) in first.iter().chain(&second).enumerate() {
        by_rows.add_row(
            i as i64,
            &Row::from_values(vec![Value::Integer(i as i64), Value::Float(*v)]),
        );
        ids.push(i as i64);
    }
    let mut typed = VolumeBuilder::new(&schema);
    let nulls = vec![false; 4096];
    for (batch_ids, values) in [(&ids[..4096], &first[..]), (&ids[4096..], &second[..])] {
        let ints: Vec<i64> = batch_ids.to_vec();
        typed
            .append_typed(
                batch_ids,
                &[
                    TypedCells::Int64 {
                        values: &ints,
                        nulls: &nulls[..batch_ids.len()],
                    },
                    TypedCells::Float64 {
                        values,
                        nulls: &nulls[..batch_ids.len()],
                    },
                ],
            )
            .unwrap();
    }
    let (by_rows, typed) = (by_rows.finish().unwrap(), typed.finish().unwrap());
    let (want, got) = (
        by_rows.meta.stats.columns[1].sum_float,
        typed.meta.stats.columns[1].sum_float,
    );
    assert!(want.is_finite());
    assert_eq!(
        got.to_bits(),
        want.to_bits(),
        "typed sum {got}, by rows {want}"
    );
}

#[test]
fn test_freeze_basic() {
    let schema = test_schema();
    let mut builder = VolumeBuilder::with_capacity(&schema, 3);

    let ts1 = chrono::Utc::now();
    let ts2 = ts1 + chrono::Duration::minutes(1);
    let ts3 = ts2 + chrono::Duration::minutes(1);

    builder.add_row(
        1,
        &Row::from_values(vec![
            Value::Integer(1),
            Value::Timestamp(ts1),
            Value::text("binance"),
            Value::Float(100.0),
        ]),
    );
    builder.add_row(
        2,
        &Row::from_values(vec![
            Value::Integer(2),
            Value::Timestamp(ts2),
            Value::text("coinbase"),
            Value::Float(101.5),
        ]),
    );
    builder.add_row(
        3,
        &Row::from_values(vec![
            Value::Integer(3),
            Value::Timestamp(ts3),
            Value::text("binance"),
            Value::Float(99.0),
        ]),
    );

    let volume = builder.finish().unwrap();

    assert_eq!(volume.meta.row_count, 3);
    assert_eq!(volume.columns.len(), 4);
    assert_eq!(volume.meta.stats.count_star(), 3);

    // Check typed access
    assert_eq!(volume.columns.get(0).unwrap().get_i64(0), 1);
    assert_eq!(volume.columns.get(0).unwrap().get_i64(2), 3);
    assert_eq!(volume.columns.get(3).unwrap().get_f64(1), 101.5);

    // Check dictionary encoding
    assert_eq!(volume.columns.get(2).unwrap().get_str(0), "binance");
    assert_eq!(volume.columns.get(2).unwrap().get_str(1), "coinbase");
    assert_eq!(volume.columns.get(2).unwrap().get_str(2), "binance");
    // binance appears twice but uses same dict ID
    assert_eq!(
        volume.columns.get(2).unwrap().get_dict_id(0),
        volume.columns.get(2).unwrap().get_dict_id(2)
    );

    // Check zone maps
    assert_eq!(volume.meta.zone_maps[0].min, Value::Integer(1));
    assert_eq!(volume.meta.zone_maps[0].max, Value::Integer(3));
    assert_eq!(volume.meta.zone_maps[3].min, Value::Float(99.0));
    assert_eq!(volume.meta.zone_maps[3].max, Value::Float(101.5));

    // Check stats
    assert_eq!(volume.meta.stats.sum(3), 300.5); // 100.0 + 101.5 + 99.0

    // Check sortedness
    assert!(volume.is_sorted(0)); // id is sorted
    assert!(volume.is_sorted(1)); // time is sorted

    // Check row reconstruction
    let row = volume.get_row(0).unwrap();
    assert_eq!(row.get(0), Some(&Value::Integer(1)));
    assert_eq!(row.get(2), Some(&Value::text("binance")));
}

/// One sealed volume (id, a, c) with a = 1 and c = 9, read under
/// schemas that reached their names by renames and drops
fn sealed_ac() -> FrozenVolume {
    let schema = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .column("a", DataType::Integer, false, false)
        .column("c", DataType::Integer, false, false)
        .build();
    let mut builder = VolumeBuilder::new(&schema);
    builder.add_row(
        1,
        &Row::from_values(vec![
            Value::Integer(1),
            Value::Integer(1),
            Value::Integer(9),
        ]),
    );
    builder.finish().unwrap()
}

fn sm(s: &str) -> crate::common::SmartString {
    crate::common::SmartString::from(s)
}

#[test]
fn a_history_with_versions_is_walked_in_order_and_one_without_is_read_as_before() {
    let volume = sealed_ac();
    // Sealed at version 1; then a renamed to b (2), b dropped (3), c
    // renamed to b (4): the schema's b is the old c
    let schema = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .column("b", DataType::Integer, false, false)
        .build();
    let renames = vec![(sm("a"), sm("b")), (sm("c"), sm("b"))];
    let drops = vec![
        (sm(&rename_marker(0)), 2),
        (sm("b"), 3),
        (sm(&rename_marker(1)), 4),
    ];
    let mapping = compute_column_mapping_with_drops(&schema, &volume, &drops, 1, &renames).unwrap();
    assert!(matches!(mapping.sources[1], ColSource::Volume(2)));
    // The same records without the rename markers have no order: the
    // one-step reading of before applies, and b, dropped at or after
    // the seal, resolves to its default
    let drops = vec![(sm("b"), 3)];
    let mapping = compute_column_mapping_with_drops(&schema, &volume, &drops, 1, &renames).unwrap();
    assert!(matches!(mapping.sources[1], ColSource::Default(_)));
    // A rename recorded in the version the seal carries happened
    // before the seal and is not walked
    let schema = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .column("a", DataType::Integer, false, false)
        .column("c", DataType::Integer, false, false)
        .build();
    let renames = vec![(sm("x"), sm("a"))];
    let drops = vec![(sm(&rename_marker(0)), 1)];
    let mapping = compute_column_mapping_with_drops(&schema, &volume, &drops, 1, &renames).unwrap();
    assert!(mapping.is_identity && matches!(mapping.sources[1], ColSource::Volume(1)));
}

#[test]
fn a_reading_turns_on_a_drop_only_where_the_volume_holds_the_dropped_name() {
    let volume = sealed_ac();
    let schema = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .column("a", DataType::Integer, false, false)
        .column("c", DataType::Integer, false, false)
        .build();
    let drops = vec![(sm("c"), 3)];
    assert_eq!(
        reading_turns_on_a_drop(&schema, &volume, &drops, 1, &[]),
        Some("c")
    );
    let mut builder = VolumeBuilder::new(
        &SchemaBuilder::new("t")
            .column("id", DataType::Integer, false, true)
            .column("a", DataType::Integer, false, false)
            .build(),
    );
    builder.add_row(
        1,
        &Row::from_values(vec![Value::Integer(1), Value::Integer(1)]),
    );
    assert_eq!(
        reading_turns_on_a_drop(&schema, &builder.finish().unwrap(), &drops, 1, &[]),
        None,
        "c was added after a volume that never held it"
    );
    // a came from b since the seal, and b was dropped
    let schema = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .column("a", DataType::Integer, false, false)
        .build();
    let renames = vec![(sm("b"), sm("a"))];
    let drops = vec![(sm(&rename_marker(0)), 2), (sm("b"), 3)];
    assert_eq!(
        reading_turns_on_a_drop(&schema, &volume, &drops, 1, &renames),
        Some("a")
    );
}

#[test]
fn a_column_the_volume_holds_in_another_type_is_an_error_unless_rewritten() {
    let mut builder = VolumeBuilder::new(
        &SchemaBuilder::new("t")
            .column("id", DataType::Integer, false, true)
            .column("k", DataType::Integer, false, false)
            .build(),
    );
    builder.add_row(
        1,
        &Row::from_values(vec![Value::Integer(1), Value::Integer(7)]),
    );
    let volume = builder.finish().unwrap();
    let schema = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .column("k", DataType::Text, false, false)
        .build();
    assert!(compute_column_mapping_with_drops(&schema, &volume, &[], 1, &[]).is_err());
    let rewrite = compute_rewrite_mapping(&schema, &volume, &[], 1, &[]).unwrap();
    assert!(matches!(rewrite.sources[1], ColSource::Volume(1)));
}

#[test]
fn test_freeze_with_nulls() {
    let schema = test_schema();
    let mut builder = VolumeBuilder::new(&schema);

    builder.add_row(
        1,
        &Row::from_values(vec![
            Value::Integer(1),
            Value::Null(DataType::Timestamp),
            Value::text("binance"),
            Value::Null(DataType::Float),
        ]),
    );

    let volume = builder.finish().unwrap();
    assert!(volume.columns.get(1).unwrap().is_null(0));
    assert!(volume.columns.get(3).unwrap().is_null(0));
    assert!(!volume.columns.get(0).unwrap().is_null(0));

    let row = volume.get_row(0).unwrap();
    assert_eq!(row.get(0), Some(&Value::Integer(1)));
    assert!(row.get(1).unwrap().is_null());
}

#[test]
fn test_binary_search_on_sorted() {
    let schema = SchemaBuilder::new("test")
        .column("time", DataType::Timestamp, false, false)
        .build();
    let mut builder = VolumeBuilder::new(&schema);

    let base = chrono::Utc::now();
    for i in 0..100 {
        let ts = base + chrono::Duration::minutes(i);
        builder.add_row(i, &Row::from_values(vec![Value::Timestamp(ts)]));
    }

    let volume = builder.finish().unwrap();
    assert!(volume.is_sorted(0));

    // Binary search for row 50
    let target_nanos = {
        let ts = base + chrono::Duration::minutes(50);
        ts.timestamp_nanos_opt()
            .unwrap_or(ts.timestamp() * 1_000_000_000)
    };
    let idx = volume
        .columns
        .get(0)
        .unwrap()
        .binary_search_ge(target_nanos);
    assert_eq!(idx, 50);
}

#[test]
fn test_projection() {
    let schema = test_schema();
    let mut builder = VolumeBuilder::new(&schema);

    builder.add_row(
        1,
        &Row::from_values(vec![
            Value::Integer(1),
            Value::Timestamp(chrono::Utc::now()),
            Value::text("binance"),
            Value::Float(100.0),
        ]),
    );

    let volume = builder.finish().unwrap();

    // Project only id and price (columns 0 and 3)
    let row = volume.get_row_projected(0, &[0, 3]).unwrap();
    assert_eq!(row.len(), 2);
    assert_eq!(row.get(0), Some(&Value::Integer(1)));
    assert_eq!(row.get(1), Some(&Value::Float(100.0)));
}

#[test]
fn a_volume_counts_the_capacity_of_its_unique_indexes() {
    let schema = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .column("code", DataType::Integer, true, false)
        .build();
    let mut builder = VolumeBuilder::new(&schema);
    for i in 0..10_000i64 {
        let code = if i % 4 == 0 {
            Value::Null(DataType::Integer)
        } else {
            Value::Integer(i * 7)
        };
        builder.add_row(i, &Row::from_values(vec![Value::Integer(i), code]));
    }
    let volume = builder.finish().unwrap();
    let before = volume.memory_size();
    volume.prebuild_unique_index(&[1]).unwrap();
    let (len, capacity) = {
        let indices = volume.unique_indices.read();
        (indices[&vec![1]].len(), indices[&vec![1]].capacity())
    };
    assert_eq!(len, 7_500, "null codes are left out of the index");
    assert!(capacity > len, "capacity {capacity} above length {len}");
    assert_eq!(
        volume.memory_size() - before,
        capacity * std::mem::size_of::<UniqueEntry>(),
        "the built index is counted by its capacity"
    );
}

/// The (offset, length) of the reads this thread advised in `f`
fn advised_in(f: impl FnOnce()) -> Vec<(u64, usize)> {
    ADVISED.with(|advised| advised.borrow_mut().clear());
    f();
    ADVISED.with(|advised| std::mem::take(&mut *advised.borrow_mut()))
}

/// The groups advised past the last one read, and the reads advised,
/// after one reader reads `reads` of a column of `groups` blocks of
/// `len` bytes each
fn advised_ahead(reads: &[usize], groups: usize, len: usize) -> (usize, Vec<(u64, usize)>) {
    let file = tempfile::tempfile().unwrap();
    let lens = vec![len; groups];
    let offsets: Vec<u64> = (0..groups as u64).map(|g| g * len as u64).collect();
    let mut ahead = ReadAhead::default();
    let advised = advised_in(|| {
        for &group in reads {
            ahead.read(&file, &offsets, &lens, group);
        }
    });
    let last = *reads.last().unwrap();
    (ahead.advised - (last + 1), advised)
}

#[test]
fn a_read_that_does_not_follow_the_last_advises_nothing() {
    for (reads, what) in [
        (&[7][..], "a point read"),
        (&[0, 2, 4, 6, 8], "a pruned scan"),
        (&[3, 2], "a backward read"),
    ] {
        assert_eq!(advised_ahead(reads, 500, 100), (0, Vec::new()), "{what}");
    }
    assert_eq!(
        advised_ahead(&[0, 1, 2, 9], 500, 100).0,
        0,
        "a jump ends the run"
    );
}

#[test]
fn a_scan_is_advised_ahead_by_a_window_that_doubles_to_its_cap() {
    // Small blocks: 4 on the first read that follows, then the window
    // doubles; it is topped up once half of it has been read
    assert_eq!(advised_ahead(&[0, 1], 500, 100).0, 4);
    assert_eq!(advised_ahead(&[0, 1, 2], 500, 100).0, 8);
    let scan: Vec<usize> = (0..200).collect();
    let (ahead, advised) = advised_ahead(&scan, 500, 100);
    assert!(
        (READ_AHEAD_BLOCKS / 2..=READ_AHEAD_BLOCKS).contains(&ahead),
        "{ahead}"
    );
    // Each block advised once, in order, every one of them past the read
    let offsets: Vec<u64> = advised.iter().map(|&(offset, _)| offset).collect();
    assert!(offsets.windows(2).all(|w| w[0] < w[1]), "{offsets:?}");
    // Nothing past the column's last block
    let (ahead, advised) = advised_ahead(&scan, 210, 100);
    assert_eq!(ahead, 10);
    assert_eq!(advised.last().map(|&(offset, _)| offset), Some(209 * 100));
}

#[test]
fn a_block_past_the_window_bytes_is_advised_in_part() {
    // 64 MiB blocks: the first window advises 1 MiB of the next block,
    // and no later read advises more than the 16 MiB cap
    let (_, first) = advised_ahead(&[0, 1], 500, 64 << 20);
    assert_eq!(first, vec![(2 * (64 << 20), 1 << 20)]);
    let scan: Vec<usize> = (0..50).collect();
    let (_, advised) = advised_ahead(&scan, 500, 64 << 20);
    assert!(!advised.is_empty());
    assert!(
        advised.iter().all(|&(_, len)| len <= READ_AHEAD_BYTES),
        "{advised:?}"
    );
}

/// A volume file of `groups` groups of a narrow column, read back
fn file_volume(groups: usize) -> (FrozenVolume, tempfile::TempDir) {
    // Not the key, whose groups are built from the row ids
    let schema = crate::core::SchemaBuilder::new("t")
        .column("n", DataType::Integer, false, false)
        .build();
    let mut builder = VolumeBuilder::new(&schema);
    for i in 0..(groups * ROW_GROUP_SIZE) as i64 {
        builder.add_row(i, &Row::from_values(vec![Value::Integer(i)]));
    }
    let dir = tempfile::tempdir().unwrap();
    let path =
        super::super::io::write_volume_to_disk(dir.path(), "t", 1, &builder.finish().unwrap())
            .unwrap();
    (super::super::io::read_volume_from_disk(&path).unwrap(), dir)
}

#[test]
fn point_reads_of_consecutive_groups_advise_nothing() {
    let _budget = crate::storage::volume::group_cache::test_budget::hold(0);
    let (volume, _dir) = file_volume(4);
    let store = volume.columns.compressed_store().unwrap();
    // Two point reads that happen to fall on groups 0 and 1, then a
    // scan's reader over the same store, read between them
    let advised = advised_in(|| {
        store.group_column(0, 0).unwrap();
        store.group_column(0, 1).unwrap();
        store.group_column(0, 2).unwrap();
    });
    assert_eq!(advised, Vec::new());
    let mut scan = ScanReads::default();
    let advised = advised_in(|| {
        store.group_column_in(0, 0, &mut scan).unwrap();
        store.group_column(0, 3).unwrap();
        store.group_column_in(0, 1, &mut scan).unwrap();
    });
    assert_eq!(advised.len(), 2, "groups 2 and 3, after the scan's 0 and 1");
}

#[test]
fn readers_of_one_store_keep_their_own_runs() {
    let file = tempfile::tempfile().unwrap();
    let lens = vec![100; 500];
    let offsets: Vec<u64> = (0..500u64).map(|g| g * 100).collect();
    let (mut a, mut b) = (ReadAhead::default(), ReadAhead::default());
    let advised = advised_in(|| {
        a.read(&file, &offsets, &lens, 0);
        b.read(&file, &offsets, &lens, 400);
        a.read(&file, &offsets, &lens, 1);
    });
    // A's run goes on as if B had not read: 4 blocks after group 1
    let want: Vec<(u64, usize)> = (2..6u64).map(|g| (g * 100, 100)).collect();
    assert_eq!(advised, want);
}

#[test]
fn a_locator_is_trusted_only_when_it_orders_the_ids() {
    let dir = tempfile::tempdir().unwrap();
    let ids = RowIds::from(vec![30i64, 10, 20]);
    let place = |name: &str, order: &[u32], crc_off: u32| {
        let bytes: Vec<u8> = order.iter().flat_map(|p| p.to_le_bytes()).collect();
        let path = dir.path().join(name);
        std::fs::write(&path, &bytes).unwrap();
        LocatorPlace {
            file: VolumeFile::shared(&path),
            at: 0,
            len: bytes.len() as u64,
            crc: super::super::v5::checksum(&bytes).wrapping_add(crc_off),
        }
    };
    assert_eq!(
        place("ok", &[1, 2, 0], 0).read(&ids).as_deref(),
        Some(&[1u32, 2, 0][..])
    );
    for (name, order, crc_off) in [
        ("unordered", &[1u32, 0, 2][..], 0),
        ("out_of_bounds", &[1, 2, 3], 0),
        ("repeated", &[1, 1, 2], 0),
        ("short", &[1, 2], 0),
        ("crc", &[1, 2, 0], 1),
    ] {
        assert_eq!(place(name, order, crc_off).read(&ids), None, "{name}");
    }
}
