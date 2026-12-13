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

//! Deleted-row GC must not erase the hash, bitmap, multi-column or HNSW
//! entry of a row inserted again with the same row id while GC runs

use std::sync::Arc;
use std::time::Duration;

use stoolap::storage::index::HnswIndex;
use stoolap::storage::traits::Index;
use stoolap::test_failpoints as fp;
use stoolap::{Database, Value};

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Hash,
    Bitmap,
    Multi,
    /// The multi-column index read by its (a) prefix, built before GC
    Prefix,
    Hnsw,
}

/// Row 1 comes back either as it was or with another key
#[derive(Clone, Copy, PartialEq)]
enum Key {
    Same,
    Other,
}

fn ddl(kind: Kind) -> &'static str {
    match kind {
        Kind::Hash => "CREATE INDEX ix ON t(a) USING HASH",
        Kind::Bitmap => "CREATE INDEX ix ON t(b) USING BITMAP",
        Kind::Multi | Kind::Prefix => "CREATE INDEX ix ON t(a, b)",
        Kind::Hnsw => "CREATE INDEX ix ON t(v) USING HNSW",
    }
}

/// Row 1 as inserted again: the prefix case keeps a = 7 and changes b
fn reinsert(kind: Kind, key: Key) -> &'static str {
    match (kind, key) {
        (_, Key::Same) => "INSERT INTO t VALUES (1, 7, 1, '[1,0,0]')",
        (Kind::Prefix, Key::Other) => "INSERT INTO t VALUES (1, 7, 5, '[1,0,0]')",
        (_, Key::Other) => "INSERT INTO t VALUES (1, 6, 5, '[5,5,5]')",
    }
}

/// The predicate on a key, the index key and the index's plan line
fn predicate(kind: Kind, a: i64, b: i64, v: &str) -> (String, Vec<Value>, &'static str) {
    match kind {
        Kind::Hash => (
            format!("a = {a}"),
            vec![Value::Integer(a)],
            "Index ix (a =)",
        ),
        Kind::Bitmap => (
            format!("b = {b}"),
            vec![Value::Integer(b)],
            "Index ix (b =)",
        ),
        Kind::Multi => (
            format!("a = {a} AND b = {b}"),
            vec![Value::Integer(a), Value::Integer(b)],
            "CompositeIndex ix (a =, b =)",
        ),
        Kind::Prefix => (
            format!("a = {a}"),
            vec![Value::Integer(a)],
            "CompositeIndex ix (a =)",
        ),
        Kind::Hnsw => (v.to_string(), vec![Value::vector(parse(v))], "NearestHnsw"),
    }
}

fn parse(v: &str) -> Vec<f32> {
    v.trim_matches(['[', ']'])
        .split(',')
        .map(|x| x.parse().unwrap())
        .collect()
}

/// The indexed and the full-scan query for a key
fn queries(kind: Kind, a: i64, b: i64, v: &str) -> (String, String) {
    let (pred, _, _) = predicate(kind, a, b, v);
    if kind == Kind::Hnsw {
        let order = format!("VEC_DISTANCE_L2(v, '{pred}')");
        (
            format!("SELECT id FROM t ORDER BY {order} LIMIT 1"),
            format!("SELECT id FROM t ORDER BY {order} + 0 LIMIT 1"),
        )
    } else {
        let scanned = pred.replace(" =", " + 0 =");
        (
            format!("SELECT id FROM t WHERE {pred} ORDER BY id"),
            format!("SELECT id FROM t WHERE {scanned} ORDER BY id"),
        )
    }
}

fn ids(db: &Database, sql: &str) -> Vec<i64> {
    db.query(sql, ())
        .unwrap()
        .map(|row| row.unwrap().get::<i64>(0).unwrap())
        .collect()
}

fn plan(db: &Database, sql: &str) -> String {
    db.query(&format!("EXPLAIN {sql}"), ())
        .unwrap()
        .map(|row| row.unwrap().get::<String>(0).unwrap())
        .collect::<Vec<_>>()
        .join("\n")
}

fn index(db: &Database) -> Arc<dyn Index> {
    db.engine()
        .get_version_store("t")
        .unwrap()
        .get_index("ix")
        .unwrap()
}

/// Row ids the index itself holds for a key, without a visibility check
fn entries(db: &Database, kind: Kind, a: i64, b: i64, v: &str) -> Vec<i64> {
    let (_, key, _) = predicate(kind, a, b, v);
    let index = index(db);
    let mut ids: Vec<i64> = if kind == Kind::Hnsw {
        let hits = index.search_nearest(&key[0], 10, 64).unwrap();
        hits.into_iter().map(|(row_id, _)| row_id).collect()
    } else {
        let hits = index.find(&key).unwrap();
        hits.into_iter().map(|entry| entry.row_id).collect()
    };
    ids.sort_unstable();
    ids
}

/// The indexed query is answered by its index, the other query by a full
/// scan, and each returns the expected rows
fn read_both_ways(db: &Database, kind: Kind, (a, b, v): (i64, i64, &str), expected: &[i64]) {
    let (indexed, scanned) = queries(kind, a, b, v);
    let (_, _, index_plan) = predicate(kind, a, b, v);
    assert!(plan(db, &indexed).contains(index_plan), "{indexed}");
    let scan_plan = plan(db, &scanned);
    assert!(
        scan_plan.contains("SeqScan") && !scan_plan.contains(index_plan),
        "{scanned}: {scan_plan}"
    );
    fp::reset_scan_paths();
    let nearest = fp::nearest_index_answers();
    let by_scan = ids(db, &scanned);
    assert_eq!(fp::scan_paths_taken(), ["seq"], "{scanned}");
    assert_eq!(fp::nearest_index_answers(), nearest, "{scanned}");
    assert_eq!(by_scan, expected, "{scanned}");
    fp::reset_scan_paths();
    let by_index = ids(db, &indexed);
    if kind == Kind::Hnsw {
        // The plan's SeqScan fallback did not answer
        assert_eq!(fp::nearest_index_answers(), nearest + 1, "{indexed}");
    } else {
        assert_eq!(fp::scan_paths_taken(), ["index"], "{indexed}");
    }
    assert_eq!(by_index, expected, "{indexed}");
}

fn race(kind: Kind, key: Key, from_wal: bool) {
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let dsn = if from_wal {
        format!(
            "file://{}?checkpoint_interval=3600&checkpoint_on_close=off",
            dir.path().display()
        )
    } else {
        format!("memory://gc_other_index_{}_{}", kind as u8, key as u8)
    };
    let mut db = Database::open(&dsn).unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER, b INTEGER, v VECTOR(3))",
        (),
    )
    .unwrap();
    db.execute(ddl(kind), ()).unwrap();
    db.execute(
        "INSERT INTO t VALUES (1, 7, 1, '[1,0,0]'), (2, 8, 2, '[0,1,0]'), (3, 9, 3, '[0,0,1]'), \
         (4, 8, 1, '[0,1,1]'), (5, 9, 2, '[1,1,0]')",
        (),
    )
    .unwrap();
    // A PK range takes the batch delete path; row 2 stays deleted
    let delete = "DELETE FROM t WHERE id >= 1 AND id <= 2";
    assert_eq!(db.execute(delete, ()).unwrap(), 2);
    if from_wal {
        db.close().unwrap();
        db = Database::open(&dsn).unwrap();
    }
    if kind == Kind::Prefix {
        assert!(entries(&db, kind, 7, 1, "[1,0,0]").is_empty());
    }

    let writer = db.clone();
    let row = reinsert(kind, key);
    fp::after_gc_rows_removed(move || {
        assert_eq!(writer.execute(row, ()).unwrap(), 1);
    });
    let reclaimed = db
        .engine()
        .get_version_store("t")
        .unwrap()
        .cleanup_deleted_rows(Duration::ZERO);
    assert_eq!(reclaimed, 2);

    // Live rows: 1 as inserted again, 3 (9, 3, [0,0,1]), 4 (8, 1, [0,1,1])
    // and 5 (9, 2, [1,1,0])
    let new_key = match (kind, key) {
        (_, Key::Same) => (7, 1, "[1,0,0]"),
        (Kind::Prefix, Key::Other) => (7, 5, "[1,0,0]"),
        (_, Key::Other) => (6, 5, "[5,5,5]"),
    };
    // Row 4 shares b = 1 with the old row 1
    let new_rows: &[i64] = match (kind, key) {
        (Kind::Bitmap, Key::Same) => &[1, 4],
        _ => &[1],
    };
    read_both_ways(&db, kind, new_key, new_rows);
    // After a reopen rows 3 to 5 are sealed and out of the hot index, so the
    // index is checked only for the rows of this race
    let (a, b, v) = new_key;
    assert!(entries(&db, kind, a, b, v).contains(&1));
    if key == Key::Other && kind != Kind::Prefix {
        // The old key: row 5 is the nearest vector once row 1 moved away
        let old_rows: &[i64] = match kind {
            Kind::Bitmap => &[4],
            Kind::Hnsw => &[5],
            _ => &[],
        };
        read_both_ways(&db, kind, (7, 1, "[1,0,0]"), old_rows);
        if kind != Kind::Hnsw {
            assert!(!entries(&db, kind, 7, 1, "[1,0,0]").contains(&1));
        }
    }
    // The deleted row that did not come back is in no index
    assert!(!entries(&db, kind, 8, 2, "[0,1,0]").contains(&2));
    if kind != Kind::Hnsw {
        // Row 4 has a = 8 and row 5 has b = 2
        let row2_rows: &[i64] = match kind {
            Kind::Hash | Kind::Prefix => &[4],
            Kind::Bitmap => &[5],
            _ => &[],
        };
        read_both_ways(&db, kind, (8, 2, "[0,1,0]"), row2_rows);
    } else {
        // GC still compacts the graph: two of five nodes were tombstoned
        let index = index(&db);
        let hnsw = index.as_any().downcast_ref::<HnswIndex>().unwrap();
        assert_eq!(hnsw.node_count(), 4);
    }
}

fn race_all(kind: Kind) {
    for key in [Key::Same, Key::Other] {
        for from_wal in [false, true] {
            race(kind, key, from_wal);
        }
    }
}

#[test]
fn gc_keeps_a_reinserted_hash_entry() {
    race_all(Kind::Hash);
}

#[test]
fn gc_keeps_a_reinserted_bitmap_entry() {
    race_all(Kind::Bitmap);
}

#[test]
fn gc_keeps_a_reinserted_multi_column_entry() {
    race_all(Kind::Multi);
}

#[test]
fn gc_keeps_a_reinserted_multi_column_prefix_entry() {
    race_all(Kind::Prefix);
}

#[test]
fn gc_keeps_a_reinserted_hnsw_node_and_still_compacts() {
    race_all(Kind::Hnsw);
}
