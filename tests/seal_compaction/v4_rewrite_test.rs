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
use stoolap::storage::volume::io::{read_volume_from_disk, write_volume_to_disk_v4};
use stoolap::storage::volume::manifest::{table_dir_named, TableId, TableManifest};
use stoolap::Database;

const VOLUME_ROWS: i64 = 65_536;
const VOLUMES: i64 = 3;

fn dsn(dir: &Path) -> String {
    format!(
        "file://{}?checkpoint_interval=3600&compact_threshold=2&target_volume_rows=65536",
        dir.display()
    )
}

/// The name of table t's directory under `volumes/`
fn t_dir(dir: &Path) -> String {
    let table_dir = table_dir_named(&dir.join("volumes"), "t").unwrap();
    table_dir.file_name().unwrap().to_str().unwrap().to_string()
}

fn volume_files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir.join("volumes").join(t_dir(dir)))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "vol"))
        .collect();
    files.sort();
    files
}

fn magics(dir: &Path) -> (usize, usize) {
    let mut counts = (0, 0);
    for path in volume_files(dir) {
        match &std::fs::read(&path).unwrap()[..4] {
            b"STV4" => counts.0 += 1,
            b"STV5" => counts.1 += 1,
            other => panic!("{path:?} starts with {other:?}"),
        }
    }
    counts
}

fn rows(db: &Database) -> Vec<(i64, i64, String)> {
    db.query("SELECT id, v, s FROM t ORDER BY id", ())
        .unwrap()
        .map(|row| {
            let row = row.unwrap();
            (
                row.get(0).unwrap(),
                row.get(1).unwrap(),
                row.get(2).unwrap(),
            )
        })
        .collect()
}

/// Writes the volumes of the closed database at `dir` in the format before V5
fn write_as_v4(dir: &Path) {
    let volumes = dir.join("volumes");
    let t_dir = t_dir(dir);
    for path in volume_files(dir) {
        let name = path.file_stem().unwrap().to_str().unwrap();
        let id = u64::from_str_radix(name.trim_start_matches("vol_"), 16).unwrap();
        let volume = read_volume_from_disk(&path).unwrap();
        write_volume_to_disk_v4(&volumes, &t_dir, id, &volume).unwrap();
    }
    // A manifest of that time recorded no V5 file identities
    let manifest_path = volumes.join(&t_dir).join("manifest.bin");
    let stored = TableManifest::deserialize(&std::fs::read(&manifest_path).unwrap()).unwrap();
    let mut manifest = stored.manifest;
    manifest.identities.clear();
    let tombstones = stored.tombstones.into_iter().collect();
    manifest.write_to_disk(&manifest_path, &tombstones).unwrap();
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_v4_volume_is_pruned_by_a_column_without_a_zero_and_read_by_one_with_it() {
    use stoolap::test_failpoints::columns_decoded_whole;
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v4_zero");
    let apart = format!(
        "file://{}?checkpoint_interval=3600&compact_threshold=100&checkpoint_on_close=off",
        dir.display()
    );
    let db = Database::open(&apart).unwrap();
    let create = "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER, z INTEGER)";
    db.execute(create, ()).unwrap();
    // v falls inside a volume, so its range is found by no binary search
    for first in [1, 1001, 2001] {
        let insert = format!(
            "INSERT INTO t SELECT g.value, {first} * 2 + 999 - g.value, \
             CASE WHEN g.value = {first} + 4 THEN 0 ELSE {first} * 2 + 999 - g.value END \
             FROM generate_series({first}, {first} + 999) g"
        );
        db.execute(&insert, ()).unwrap();
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    db.close().unwrap();
    drop(db);
    write_as_v4(&dir);
    assert_eq!(magics(&dir), (3, 0));

    // The statement, its answer, and the columns read over the three volumes:
    // one and its id where v bounds them, each one's where z does not
    let cases = [
        ("SELECT SUM(id) FROM t WHERE id > 5000", None, 0),
        ("SELECT SUM(id) FROM t WHERE v <= 3", Some(2997), 2),
        ("SELECT SUM(id) FROM t WHERE z <= 3", Some(6012), 6),
        ("SELECT MIN(v) FROM t", Some(1), 0),
        ("SELECT MIN(z) FROM t", Some(0), 3),
        ("SELECT SUM(v) FROM t", Some(4_501_500), 0),
        ("SELECT SUM(z) FROM t", Some(4_495_512), 3),
    ];
    for (sql, expected, columns) in cases {
        let db = Database::open(&apart).unwrap();
        let before = columns_decoded_whole();
        let given: Option<i64> = db.query_one(sql, ()).unwrap();
        let read = columns_decoded_whole() - before;
        db.close().unwrap();
        assert_eq!((given, read), (expected, columns), "{sql}");
    }
}

#[test]
fn an_indexed_bound_of_a_v4_volume_is_the_zero_its_rows_give_first() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v4_zeros");
    let whole = format!("file://{}?checkpoint_interval=3600", dir.display());
    let db = Database::open(&whole).unwrap();
    let create = "CREATE TABLE t (id INTEGER PRIMARY KEY, low FLOAT, high FLOAT)";
    db.execute(create, ()).unwrap();
    // 0.0 in the first row group and -0.0 in the second, each column's bound
    db.execute(
        "INSERT INTO t SELECT g.value, \
         CASE g.value WHEN 5 THEN 0.0 WHEN 65600 THEN 0.0 * -1 ELSE 1.5 END, \
         CASE g.value WHEN 5 THEN 0.0 WHEN 65600 THEN 0.0 * -1 ELSE -1.5 END \
         FROM generate_series(1, 65700) g",
        (),
    )
    .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db.close().unwrap();
    drop(db);
    write_as_v4(&dir);
    assert_eq!(magics(&dir), (1, 0));

    let db = Database::open(&whole).unwrap();
    let text = |sql: &str| -> Vec<String> {
        let rows = db.query(sql, ()).unwrap();
        rows.map(|row| format!("{:?}", row.unwrap().get_value(0).unwrap()))
            .collect()
    };
    let last = text("SELECT low FROM t WHERE id = 65600");
    assert_eq!(last, ["Float(-0.0)"]);
    for (bound, path) in [(false, "aggregate.stats"), (true, "aggregate.index_bound")] {
        if bound {
            db.execute("CREATE INDEX t_low ON t (low)", ()).unwrap();
            db.execute("CREATE INDEX t_high ON t (high)", ()).unwrap();
        }
        for call in ["MIN(low)", "MAX(high)"] {
            let sql = format!("SELECT {call} FROM t");
            assert_eq!(text(&sql), ["Float(0.0)"], "{path}: {call}");
            let plan = text(&format!("EXPLAIN ANALYZE {sql}")).join("\n");
            assert!(plan.contains(path), "{call}: {plan}");
        }
    }
}

#[test]
fn compaction_rewrites_one_v4_volume_per_cycle_as_v5() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v4_rewrite");
    let db = Database::open(&dsn(&dir)).unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER, s TEXT)",
        (),
    )
    .unwrap();
    for n in 0..VOLUMES {
        let (first, last) = (n * VOLUME_ROWS + 1, (n + 1) * VOLUME_ROWS);
        db.execute(
            &format!(
                "INSERT INTO t SELECT g.value, g.value * 3, 'k' || (g.value % 7) \
                 FROM generate_series({first}, {last}) g"
            ),
            (),
        )
        .unwrap();
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    let want = rows(&db);
    db.close().unwrap();
    drop(db);

    write_as_v4(&dir);
    assert_eq!(magics(&dir), (VOLUMES as usize, 0));

    let db = Database::open(&dsn(&dir)).unwrap();
    assert_eq!(rows(&db), want, "the V4 volumes read back");
    let mut left = VOLUMES as usize;
    for cycle in 1..=VOLUMES {
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        let (v4, _) = magics(&dir);
        assert!(
            v4 + 1 == left,
            "cycle {cycle}: V4 volumes went from {left} to {v4}"
        );
        left = v4;
        if left == 0 {
            break;
        }
    }
    assert_eq!(left, 0, "every V4 volume was rewritten");
    assert_eq!(rows(&db), want, "the rewrite kept every row");
    db.close().unwrap();
    drop(db);

    let db = Database::open(&dsn(&dir)).unwrap();
    assert_eq!(magics(&dir).0, 0);
    assert_eq!(rows(&db), want, "the V5 volumes read back after a reopen");
}

/// A database at `dir` whose table t holds the volumes `layout` lists in
/// manifest order: (id, first row, last row, written as V4)
fn registered(dir: &Path, layout: &[(i64, i64, i64, bool)]) {
    use std::sync::Arc;
    use stoolap::core::{DataType, Row, SchemaBuilder, Value};
    use stoolap::storage::volume::io::write_volume_to_disk;
    use stoolap::storage::volume::manifest::{SegmentManager, SegmentMeta};
    use stoolap::storage::volume::writer::VolumeBuilder;

    let db = Database::open(&dsn(dir)).unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER, s TEXT)",
        (),
    )
    .unwrap();
    db.close().unwrap();
    drop(db);
    let schema = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .column("v", DataType::Integer, true, false)
        .column("s", DataType::Text, true, false)
        .build();
    let volumes = dir.join("volumes");
    let t_dir = t_dir(dir);
    let table_id = TableId::parse(&t_dir).unwrap();
    let manager = SegmentManager::with_id("t", table_id, Some(volumes.clone()));
    for &(id, first, last, v4) in layout {
        let mut builder = VolumeBuilder::new(&schema);
        for row in first..=last {
            let values = vec![Value::Integer(row), Value::Integer(id), Value::text("x")];
            builder.add_row(row, &Row::from_values(values));
        }
        let volume = builder.finish().unwrap();
        let path = if v4 {
            write_volume_to_disk_v4(&volumes, &t_dir, id as u64, &volume).unwrap()
        } else {
            write_volume_to_disk(&volumes, &t_dir, id as u64, &volume).unwrap()
        };
        manager
            .register_segment(
                id as u64,
                Arc::new(read_volume_from_disk(&path).unwrap()),
                SegmentMeta {
                    segment_id: id as u64,
                    file_path: path.file_name().unwrap().into(),
                    row_count: (last - first + 1) as usize,
                    min_row_id: first,
                    max_row_id: last,
                    creation_lsn: 0,
                    seal_seq: 0,
                    schema_version: 0,
                },
                Some(&schema),
            )
            .unwrap();
    }
    manager.persist(None).unwrap();
}

#[test]
fn a_v4_volume_whose_overlap_exceeds_the_limit_is_rewritten_alone() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v4_overlap");
    // A to D hold the same rows at the target size, in V4; E, oversized and
    // in V5, is the cycle's own work
    registered(
        &dir,
        &[
            (1, 1, VOLUME_ROWS, true),
            (2, 1, VOLUME_ROWS, true),
            (3, 1, VOLUME_ROWS, true),
            (4, 1, VOLUME_ROWS, true),
            (5, 200_001, 300_000, false),
        ],
    );
    assert_eq!(magics(&dir), (4, 1));

    let db = Database::open(&dsn(&dir)).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    assert_eq!(
        magics(&dir).0,
        3,
        "one cycle rewrote one V4 volume, not the volumes its rows overlap"
    );
    let rows: i64 = db.query_one("SELECT COUNT(*) FROM t", ()).unwrap();
    assert_eq!(rows, VOLUME_ROWS + 100_000);
}

#[test]
fn a_sub_target_v4_volume_counts_against_the_limit() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("v4_sub_target");
    // A, one row short of the target, and B overlap in V4; E, one row in
    // V5, has its row deleted
    registered(
        &dir,
        &[
            (1, 1, VOLUME_ROWS - 1, true),
            (2, 1, VOLUME_ROWS, true),
            (3, 200_001, 200_001, false),
        ],
    );
    assert_eq!(magics(&dir), (2, 1));

    let db = Database::open(&dsn(&dir)).unwrap();
    db.execute("DELETE FROM t WHERE id = 200001", ()).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    assert_eq!(
        magics(&dir).0,
        1,
        "one cycle rewrote one V4 volume, the small one included in the limit"
    );
    let rows: i64 = db.query_one("SELECT COUNT(*) FROM t", ()).unwrap();
    assert_eq!(rows, VOLUME_ROWS);
}
