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

//! The query path over a volume's secondary index side file: an equality
//! or a range on an indexed INTEGER column answers the same rows hot,
//! sealed, reopened and from a metadata-only volume, against rows computed
//! from the fixture's formula, and every visibility rule of the scan holds
//! for a row named by the index: the hot version, the tombstone under the
//! snapshot rule, the transaction's own deletion, a seal or a compaction
//! inside the window. A refused working reservation and an ineligible side
//! file send the volume through the scan with the same answer.

use std::collections::BTreeMap;
#[cfg(feature = "test-failpoints")]
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(feature = "test-failpoints")]
use std::sync::Arc;

use stoolap::api::Transaction;
use stoolap::{Database, IsolationLevel};

use crate::serial;

const ROWS: i64 = 20_000;

/// Eight rows share a key; the key is uncorrelated with the row order.
fn key_of(id: i64) -> i64 {
    ((id * 7919) % ROWS) / 8
}

fn expected_eq(k: i64) -> Vec<i64> {
    (1..=ROWS).filter(|&id| key_of(id) == k).collect()
}

fn expected_range(low: i64, high: i64) -> Vec<i64> {
    (1..=ROWS)
        .filter(|&id| (low..=high).contains(&key_of(id)))
        .collect()
}

fn open(dir: &std::path::Path, extra: &str) -> Database {
    Database::open(&format!(
        "file://{}?sync_mode=none&checkpoint_on_close=off&checkpoint_interval=0&compact_threshold=100{extra}",
        dir.display()
    ))
    .unwrap()
}

fn create(db: &Database) {
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER NOT NULL, v INTEGER NOT NULL)",
        (),
    )
    .unwrap();
}

fn insert(db: &Database, from: i64, to: i64) {
    for chunk_start in (from..=to).step_by(2000) {
        let chunk_end = (chunk_start + 1999).min(to);
        let values = (chunk_start..=chunk_end)
            .map(|id| format!("({id},{},{})", key_of(id), id * 3))
            .collect::<Vec<_>>()
            .join(",");
        db.execute(&format!("INSERT INTO t VALUES {values}"), ())
            .unwrap();
    }
}

/// The ids of t's rows with `k` in `low..=high` that `keep` passes, up to
/// `target`, sorted: read through the ordered collector in batches, each
/// twice the last and at the offset the last ended, as a residual filter
/// under a LIMIT reads them
#[cfg(feature = "test-failpoints")]
fn batched(
    db: &Database,
    (low, high): (i64, i64),
    keep: fn(i64) -> bool,
    target: usize,
) -> Vec<i64> {
    use stoolap::core::Value;
    use stoolap::storage::expression::{AndExpr, ComparisonExpr, Expression};
    use stoolap::storage::traits::{Engine, ScanAccess};
    let tx = db.engine().begin_transaction().unwrap();
    let table = tx.get_table("t").unwrap();
    let mut range = AndExpr::new(vec![
        Box::new(ComparisonExpr::gte("k", Value::Integer(low))),
        Box::new(ComparisonExpr::lte("k", Value::Integer(high))),
    ]);
    range.prepare_for_schema(table.schema());
    let plan = table.limited_index_plan(&range);
    let access = plan.as_ref().map_or(ScanAccess::Seq, ScanAccess::Index);
    let (mut ids, mut size, mut offset) = (Vec::new(), target.max(100), 0);
    while ids.len() < target {
        let batch = table
            .collect_access_rows_with_limit(access, Some(&range), size, offset)
            .unwrap();
        if batch.is_empty() {
            break;
        }
        let read = batch.into_iter().map(|(id, _)| id).filter(|id| keep(*id));
        ids.extend(read);
        offset += size;
        size *= 2;
    }
    ids.truncate(target);
    ids.sort_unstable();
    ids
}

fn ids_db(db: &Database, sql: &str, params: &[i64]) -> Vec<i64> {
    let mut out: Vec<i64> = match params {
        [] => db.query(sql, ()).unwrap(),
        [a] => db.query(sql, (*a,)).unwrap(),
        [a, b] => db.query(sql, (*a, *b)).unwrap(),
        _ => unreachable!(),
    }
    .map(|r| r.unwrap().get(0).unwrap())
    .collect();
    out.sort_unstable();
    out
}

fn ids_tx(tx: &mut Transaction, sql: &str, params: &[i64]) -> Vec<i64> {
    let mut out: Vec<i64> = match params {
        [a] => tx.query(sql, (*a,)).unwrap(),
        [a, b] => tx.query(sql, (*a, *b)).unwrap(),
        _ => unreachable!(),
    }
    .map(|r| r.unwrap().get(0).unwrap())
    .collect();
    out.sort_unstable();
    out
}

const EQ: &str = "SELECT id FROM t WHERE k = $1";
const RANGE: &str = "SELECT id FROM t WHERE k >= $1 AND k <= $2";
const OPEN_RANGE: &str = "SELECT id FROM t WHERE k > $1 AND k < $2";

/// The read counters of `PRAGMA INDEX_READ_STATS`, by column name
fn reads(db: &Database) -> BTreeMap<String, i64> {
    let rows = db.query("PRAGMA INDEX_READ_STATS", ()).unwrap();
    let columns: Vec<String> = rows.columns().to_vec();
    let row = rows.into_iter().next().unwrap().unwrap();
    columns
        .iter()
        .enumerate()
        .map(|(i, c)| (c.clone(), row.get::<i64>(i).unwrap()))
        .collect()
}

fn delta(after: &BTreeMap<String, i64>, before: &BTreeMap<String, i64>, key: &str) -> i64 {
    after[key] - before[key]
}

/// Every shape against the formula, on one database handle.
fn check_all(db: &Database, what: &str) {
    for k in [0, 1, 1234, 2498, 2499] {
        assert_eq!(ids_db(db, EQ, &[k]), expected_eq(k), "{what}: k = {k}");
    }
    assert_eq!(
        ids_db(db, EQ, &[2500]),
        Vec::<i64>::new(),
        "{what}: absent key"
    );
    assert_eq!(
        ids_db(db, RANGE, &[100, 103]),
        expected_range(100, 103),
        "{what}: range"
    );
    assert_eq!(
        ids_db(db, OPEN_RANGE, &[100, 104]),
        expected_range(101, 103),
        "{what}: open range"
    );
    assert_eq!(
        ids_db(db, RANGE, &[2499, 2600]),
        expected_eq(2499),
        "{what}: range past the end"
    );
}

#[test]
fn an_indexed_equality_and_range_answer_the_same_through_seal_reopen_and_eviction() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path(), "");
    create(&db);
    db.execute("CREATE INDEX idx_t_k ON t(k)", ()).unwrap();
    insert(&db, 1, ROWS);
    check_all(&db, "hot");

    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let before = reads(&db);
    check_all(&db, "sealed");
    let after = reads(&db);
    assert!(
        delta(&after, &before, "probes") > 0,
        "sealed lookups went through the side file"
    );
    assert_eq!(delta(&after, &before, "ineligible"), 0);
    assert_eq!(delta(&after, &before, "refused"), 0);
    assert_eq!(
        delta(&after, &before, "candidates"),
        delta(&after, &before, "rows"),
        "every candidate of an untouched volume is visible"
    );

    db.close().unwrap();
    drop(db);
    let db = open(dir.path(), "");
    let before = reads(&db);
    check_all(&db, "reopened");
    let after = reads(&db);
    assert!(delta(&after, &before, "probes") > 0);
}

/// A metadata-only volume is probed on its side file before any data is
/// reloaded: a miss reloads nothing, a hit reloads the volume once.
#[cfg(feature = "test-failpoints")]
#[test]
fn a_metadata_only_volume_is_probed_before_any_reload() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path(), "");
    create(&db);
    db.execute("CREATE INDEX idx_t_k ON t(k)", ()).unwrap();
    insert(&db, 1, ROWS);
    // Key 1000 is taken out, so a range on it is inside the zone map yet
    // empty in the side file
    db.execute("DELETE FROM t WHERE k = 1000", ()).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let (volumes, cold) = db.engine().cold_volumes_for_test("t");
    assert_eq!((volumes, cold), (1, 1), "the volume is metadata-only");
    // An absent key: the bloom filter or the side file answers, and no
    // data is reloaded either way
    let before = reads(&db);
    assert_eq!(ids_db(&db, EQ, &[2500]), Vec::<i64>::new());
    let after = reads(&db);
    assert_eq!(
        delta(&after, &before, "reloads"),
        0,
        "a miss on a metadata-only volume reloads no data"
    );
    // A range inside the zone map (ranges take no bloom filter) that the
    // side file finds empty: probed, missed, nothing reloaded
    let before = reads(&db);
    assert_eq!(ids_db(&db, RANGE, &[1000, 1000]), Vec::<i64>::new());
    let after = reads(&db);
    assert_eq!(delta(&after, &before, "probes"), 1);
    assert_eq!(delta(&after, &before, "misses"), 1);
    assert_eq!(delta(&after, &before, "reloads"), 0);
    // A hit reloads the volume once, after the probe
    let before = reads(&db);
    assert_eq!(ids_db(&db, EQ, &[1234]), expected_eq(1234));
    let after = reads(&db);
    assert_eq!(delta(&after, &before, "probes"), 1);
    assert_eq!(
        delta(&after, &before, "reloads"),
        1,
        "a hit reloads the volume"
    );
    for k in [0, 1, 1234, 2499] {
        assert_eq!(
            ids_db(&db, EQ, &[k]),
            expected_eq(k),
            "metadata-only: k = {k}"
        );
    }
}

#[test]
fn a_volume_sealed_before_its_index_existed_is_scanned_and_later_ones_are_probed() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path(), "");
    create(&db);
    insert(&db, 1, ROWS / 2);
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db.execute("CREATE INDEX idx_t_k ON t(k)", ()).unwrap();
    insert(&db, ROWS / 2 + 1, ROWS);
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();

    let before = reads(&db);
    check_all(&db, "mixed");
    let after = reads(&db);
    assert!(
        delta(&after, &before, "ineligible") > 0,
        "the older volume went to the scan"
    );
    assert!(
        delta(&after, &before, "probes") > 0,
        "the newer volume was probed"
    );
}

/// The hot version is authoritative: a sealed row updated in hot, whether
/// its key stays in the filter or leaves it, is answered from hot or not
/// at all, never as its cold copy too.
#[test]
fn a_hot_version_shadows_the_cold_copy_whether_or_not_it_still_matches() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path(), "");
    create(&db);
    db.execute("CREATE INDEX idx_t_k ON t(k)", ()).unwrap();
    insert(&db, 1, ROWS);
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();

    let same = expected_eq(300)[1];
    let moved = expected_eq(300)[5];
    // One row keeps its key and changes its payload; one leaves the key
    db.execute("UPDATE t SET v = -1 WHERE id = $1", (same,))
        .unwrap();
    db.execute("UPDATE t SET k = 2600 WHERE id = $1", (moved,))
        .unwrap();
    let mut want = expected_eq(300);
    want.retain(|&id| id != moved);
    assert_eq!(
        ids_db(&db, EQ, &[300]),
        want,
        "once each, the moved row gone"
    );
    let payload: i64 = db
        .query_one("SELECT v FROM t WHERE k = 300 AND id = $1", (same,))
        .unwrap();
    assert_eq!(
        payload, -1,
        "the hot version's payload, not the cold copy's"
    );
    assert_eq!(ids_db(&db, EQ, &[2600]), vec![moved]);
    assert_eq!(
        ids_db(&db, RANGE, &[299, 301]),
        expected_range(299, 301)
            .into_iter()
            .filter(|&id| id != moved)
            .collect::<Vec<_>>()
    );
    // Sealed again, the hot versions become cold rows and the old copies
    // carry tombstones: the same answer
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    assert_eq!(ids_db(&db, EQ, &[300]), want);
    assert_eq!(ids_db(&db, EQ, &[2600]), vec![moved]);
}

#[test]
fn a_snapshot_keeps_seeing_the_old_key_after_a_commit_moves_a_sealed_row() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path(), "");
    create(&db);
    db.execute("CREATE INDEX idx_t_k ON t(k)", ()).unwrap();
    insert(&db, 1, ROWS);
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();

    let moved = expected_eq(700)[3];
    let mut snapshot = db
        .begin_with_isolation(IsolationLevel::SnapshotIsolation)
        .unwrap();
    assert_eq!(ids_tx(&mut snapshot, EQ, &[700]), expected_eq(700));

    db.execute("UPDATE t SET k = 2600 WHERE id = $1", (moved,))
        .unwrap();

    assert_eq!(
        ids_tx(&mut snapshot, EQ, &[700]),
        expected_eq(700),
        "the snapshot still sees the row under its old key"
    );
    assert_eq!(
        ids_tx(&mut snapshot, EQ, &[2600]),
        Vec::<i64>::new(),
        "and not under the new one"
    );
    snapshot.rollback().unwrap();

    let mut without = expected_eq(700);
    without.retain(|&id| id != moved);
    assert_eq!(
        ids_db(&db, EQ, &[700]),
        without,
        "a fresh read sees the move"
    );
    assert_eq!(ids_db(&db, EQ, &[2600]), vec![moved]);
    assert_eq!(ids_db(&db, RANGE, &[2599, 2601]), vec![moved]);
}

#[test]
fn a_deleted_sealed_row_is_hidden_from_its_own_transaction_first_and_from_everyone_after_commit() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path(), "");
    create(&db);
    db.execute("CREATE INDEX idx_t_k ON t(k)", ()).unwrap();
    insert(&db, 1, ROWS);
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();

    let gone = expected_eq(900)[0];
    let mut without = expected_eq(900);
    without.retain(|&id| id != gone);

    let mut tx = db.begin().unwrap();
    tx.execute("DELETE FROM t WHERE id = $1", (gone,)).unwrap();
    assert_eq!(
        ids_tx(&mut tx, EQ, &[900]),
        without,
        "the transaction does not see its own deletion"
    );
    assert_eq!(
        ids_db(&db, EQ, &[900]),
        expected_eq(900),
        "others still do until it commits"
    );
    tx.commit().unwrap();
    assert_eq!(ids_db(&db, EQ, &[900]), without);
    assert_eq!(
        ids_db(&db, RANGE, &[899, 901]),
        expected_range(899, 901)
            .into_iter()
            .filter(|&id| id != gone)
            .collect::<Vec<_>>()
    );
}

/// A refused working reservation sends the volume through the scan with
/// the same rows; an ineligible side file (its index dropped and created
/// again) does the same until the next compaction covers the volume.
#[test]
fn a_refused_reservation_and_an_ineligible_side_file_answer_through_the_scan() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path(), "");
    create(&db);
    db.execute("CREATE INDEX idx_t_k ON t(k)", ()).unwrap();
    insert(&db, 1, ROWS);
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();

    db.execute("PRAGMA INDEX_CACHE_MB = 0", ()).unwrap();
    let before = reads(&db);
    check_all(&db, "no cache budget");
    let after = reads(&db);
    assert!(
        delta(&after, &before, "refused") > 0,
        "the reservation was refused"
    );
    assert_eq!(
        delta(&after, &before, "candidates"),
        0,
        "no side file was walked"
    );
    db.execute("PRAGMA INDEX_CACHE_MB = 16", ()).unwrap();

    db.execute("DROP INDEX idx_t_k ON t", ()).unwrap();
    db.execute("CREATE INDEX idx_t_k ON t(k)", ()).unwrap();
    let before = reads(&db);
    check_all(&db, "recreated index");
    let after = reads(&db);
    assert!(
        delta(&after, &before, "ineligible") > 0,
        "the old side file is not eligible for the recreated index"
    );
    assert_eq!(delta(&after, &before, "probes"), 0);
    // A volume sealed under the recreated index is eligible while the old
    // one still goes to the scan; the extra rows carry keys outside the
    // formula's range
    let values = (ROWS + 1..ROWS + 101)
        .map(|id| format!("({id},3000,{})", id * 3))
        .collect::<Vec<_>>()
        .join(",");
    db.execute(&format!("INSERT INTO t VALUES {values}"), ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let before = reads(&db);
    check_all(&db, "one covered volume, one not");
    let after = reads(&db);
    assert!(delta(&after, &before, "ineligible") > 0, "the old volume");
    let before = reads(&db);
    assert_eq!(
        ids_db(&db, EQ, &[3000]),
        (ROWS + 1..ROWS + 101).collect::<Vec<_>>()
    );
    let after = reads(&db);
    // Every row of the new volume carries the key, so its directory sends
    // it to the scan without a page read: the side file decided
    assert!(
        delta(&after, &before, "cost_scans") > 0,
        "the new volume's side file decided"
    );
    assert_eq!(delta(&after, &before, "probes"), 0);
    assert_eq!(
        delta(&after, &before, "ineligible"),
        0,
        "the old volume is pruned by its zone map"
    );
}

/// A wide result is served by the scan: the directory's bound admits the
/// index only for a small share of the volume's rows.
#[test]
fn a_wide_range_goes_to_the_scan_and_a_narrow_one_to_the_index() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path(), "");
    create(&db);
    db.execute("CREATE INDEX idx_t_k ON t(k)", ()).unwrap();
    insert(&db, 1, ROWS);
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let before = reads(&db);
    assert_eq!(
        ids_db(&db, RANGE, &[0, 2000]),
        expected_range(0, 2000),
        "eighty percent of the rows"
    );
    let after = reads(&db);
    assert!(
        delta(&after, &before, "cost_scans") > 0,
        "the cost decision chose the scan"
    );
    assert_eq!(delta(&after, &before, "candidates"), 0);
    assert_eq!(
        delta(&after, &before, "probes"),
        0,
        "the directory decided, no page was read"
    );
    let before = reads(&db);
    assert_eq!(ids_db(&db, RANGE, &[100, 103]), expected_range(100, 103));
    let after = reads(&db);
    assert_eq!(delta(&after, &before, "cost_scans"), 0);
    assert!(delta(&after, &before, "candidates") > 0);
}

/// LIMIT stops the fetch after the window that satisfies it.
#[test]
fn a_limit_stops_after_the_window_that_satisfies_it() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path(), "");
    create(&db);
    db.execute("CREATE INDEX idx_t_k ON t(k)", ()).unwrap();
    insert(&db, 1, ROWS);
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let before = reads(&db);
    let rows: Vec<i64> = db
        .query("SELECT id FROM t WHERE k >= 100 AND k <= 150 LIMIT 3", ())
        .unwrap()
        .map(|r| r.unwrap().get(0).unwrap())
        .collect();
    assert_eq!(rows.len(), 3);
    let want = expected_range(100, 150);
    assert!(rows.iter().all(|id| want.contains(id)));
    let after = reads(&db);
    assert!(
        delta(&after, &before, "rows") < want.len() as i64,
        "not every candidate was fetched: {} of {}",
        delta(&after, &before, "rows"),
        want.len()
    );
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_compaction_inside_the_lookup_window_does_not_change_the_answer_and_the_output_is_indexed() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path(), "");
    create(&db);
    db.execute("CREATE INDEX idx_t_k ON t(k)", ()).unwrap();
    for batch in 0..4 {
        insert(&db, batch * (ROWS / 4) + 1, (batch + 1) * (ROWS / 4));
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    assert_eq!(db.engine().volume_stats().len(), 4);

    let other = db.clone();
    let fired = Arc::new(AtomicBool::new(false));
    let seen = Arc::clone(&fired);
    stoolap::test_failpoints::after_cold_volumes_taken(move || {
        if seen.swap(true, Ordering::Relaxed) {
            return;
        }
        other.execute("PRAGMA COMPACT_THRESHOLD = 2", ()).unwrap();
        other.execute("PRAGMA CHECKPOINT", ()).unwrap();
    });
    let mut tx = db.begin().unwrap();
    assert_eq!(
        ids_tx(&mut tx, RANGE, &[100, 103]),
        expected_range(100, 103)
    );
    tx.rollback().unwrap();
    stoolap::test_failpoints::after_cold_volumes_taken(|| {});
    assert!(
        fired.load(Ordering::Relaxed),
        "the compaction ran inside the read's window"
    );
    assert_eq!(
        db.engine().volume_stats().len(),
        1,
        "the compaction merged the volumes"
    );

    let before = reads(&db);
    check_all(&db, "compacted");
    let after = reads(&db);
    assert!(
        delta(&after, &before, "probes") > 0,
        "the merged volume carries a side file"
    );
    assert_eq!(delta(&after, &before, "ineligible"), 0);
}

/// A seal inside the lookup window: the rows sealed meanwhile come once,
/// from hot or from cold, never twice and never lost.
#[cfg(feature = "test-failpoints")]
#[test]
fn a_seal_inside_the_lookup_window_answers_every_row_once() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path(), "");
    create(&db);
    db.execute("CREATE INDEX idx_t_k ON t(k)", ()).unwrap();
    insert(&db, 1, ROWS / 2);
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    insert(&db, ROWS / 2 + 1, ROWS);

    let other = db.clone();
    let fired = Arc::new(AtomicBool::new(false));
    let seen = Arc::clone(&fired);
    stoolap::test_failpoints::after_cold_volumes_taken(move || {
        if seen.swap(true, Ordering::Relaxed) {
            return;
        }
        other.execute("PRAGMA CHECKPOINT", ()).unwrap();
    });
    let mut tx = db.begin().unwrap();
    assert_eq!(
        ids_tx(&mut tx, RANGE, &[100, 103]),
        expected_range(100, 103)
    );
    tx.rollback().unwrap();
    stoolap::test_failpoints::after_cold_volumes_taken(|| {});
    assert!(
        fired.load(Ordering::Relaxed),
        "the seal ran inside the read's window"
    );
    assert_eq!(db.engine().volume_stats().len(), 2, "the seal landed");
    check_all(&db, "after the seal");
}

#[test]
fn sixteen_volumes_answer_every_shape_through_their_side_files() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path(), "");
    create(&db);
    db.execute("CREATE INDEX idx_t_k ON t(k)", ()).unwrap();
    for batch in 0..16 {
        insert(&db, batch * (ROWS / 16) + 1, (batch + 1) * (ROWS / 16));
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    assert_eq!(db.engine().volume_stats().len(), 16);
    let before = reads(&db);
    check_all(&db, "sixteen volumes");
    let after = reads(&db);
    assert_eq!(delta(&after, &before, "ineligible"), 0);
    assert!(delta(&after, &before, "probes") >= 16);
}

/// A TIMESTAMP bound outside the range nanoseconds hold (a year 3000) has
/// no exact key: the column goes to the scan and the answer is right; a
/// bound inside the range is served by the side file.
#[test]
fn a_timestamp_bound_outside_the_nanosecond_range_goes_to_the_scan() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path(), "");
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, ts TIMESTAMP NOT NULL, v INTEGER NOT NULL)",
        (),
    )
    .unwrap();
    db.execute("CREATE INDEX idx_t_ts ON t(ts)", ()).unwrap();
    // Row ids out of ts order, so the volume does not hold ts sorted
    let values = (1..=600)
        .map(|i| {
            format!(
                "({}, '2020-01-{:02} {:02}:00:00', {i})",
                i * 37 % 600 + 1,
                1 + (i / 24) % 28,
                i % 24
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    db.execute(&format!("INSERT INTO t VALUES {values}"), ())
        .unwrap();
    let count = |sql: &str| -> usize { db.query(sql, ()).unwrap().count() };
    const PAST_THE_RANGE: &str = "SELECT id FROM t WHERE ts < '3000-01-01 00:00:00'";
    const BEFORE_THE_RANGE: &str = "SELECT id FROM t WHERE ts > '1000-01-01 00:00:00'";
    assert_eq!(count(PAST_THE_RANGE), 600);
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let before = reads(&db);
    assert_eq!(count(PAST_THE_RANGE), 600);
    assert_eq!(count(BEFORE_THE_RANGE), 600);
    let after = reads(&db);
    assert_eq!(
        delta(&after, &before, "probes"),
        0,
        "no exact key, no probe"
    );
    let before = reads(&db);
    assert_eq!(
        count("SELECT id FROM t WHERE ts = '2020-01-01 02:00:00'"),
        1
    );
    assert_eq!(
        count("SELECT id FROM t WHERE ts >= '2020-01-01 01:00:00' AND ts < '2020-01-01 03:00:00'"),
        2
    );
    let after = reads(&db);
    assert_eq!(delta(&after, &before, "probes"), 2, "exact keys are probed");
    assert_eq!(delta(&after, &before, "rows"), 3);
}

/// A residual predicate beside the indexed comparison, with a LIMIT, still
/// takes the side file: the ordered collector probes and the residual runs
/// on the candidates alone.
#[test]
fn a_residual_filter_with_a_limit_still_takes_the_side_file() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path(), "");
    create(&db);
    db.execute("CREATE INDEX idx_t_k ON t(k)", ()).unwrap();
    insert(&db, 1, ROWS);
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let before = reads(&db);
    let rows: Vec<i64> = db
        .query(
            "SELECT id FROM t WHERE k = 1234 AND ABS(id + 1) > 0 LIMIT 3",
            (),
        )
        .unwrap()
        .map(|r| r.unwrap().get(0).unwrap())
        .collect();
    let after = reads(&db);
    assert_eq!(rows.len(), 3);
    assert!(rows.iter().all(|id| expected_eq(1234).contains(id)));
    assert!(
        delta(&after, &before, "probes") > 0,
        "the volume was probed"
    );
    assert!(
        delta(&after, &before, "rows") <= 8,
        "at most the key's candidates were read"
    );
}

/// Readers take their reservation when their volume's turn comes and let
/// it go when the walk ends, so a budget that holds one reader serves
/// every volume of a sixteen-volume table in turn.
#[test]
fn a_budget_for_one_reader_serves_sixteen_volumes_in_turn() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path(), "");
    create(&db);
    db.execute("CREATE INDEX idx_t_k ON t(k)", ()).unwrap();
    for batch in 0..16 {
        insert(&db, batch * (ROWS / 16) + 1, (batch + 1) * (ROWS / 16));
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    db.execute("PRAGMA INDEX_CACHE_MB = 1", ()).unwrap();
    let before = reads(&db);
    check_all(&db, "one megabyte");
    let after = reads(&db);
    db.execute("PRAGMA INDEX_CACHE_MB = 16", ()).unwrap();
    assert_eq!(
        delta(&after, &before, "refused"),
        0,
        "no reader was refused"
    );
    assert!(delta(&after, &before, "probes") >= 16);
}

/// The decoded groups of `PRAGMA GROUP_CACHE_STATS`, by column name
fn group_cache(db: &Database) -> BTreeMap<String, i64> {
    let rows = db.query("PRAGMA GROUP_CACHE_STATS", ()).unwrap();
    let columns: Vec<String> = rows.columns().to_vec();
    let row = rows.into_iter().next().unwrap().unwrap();
    columns
        .iter()
        .enumerate()
        .map(|(i, c)| (c.clone(), row.get::<i64>(i).unwrap()))
        .collect()
}

/// A text equality beside the indexed key decodes the text column for the
/// candidates' groups alone: the dictionary prescan over every group of the
/// volume is left out when the side file names the candidates.
#[test]
fn a_text_equality_beside_the_key_decodes_only_the_candidates_groups() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path(), "");
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER NOT NULL, name TEXT NOT NULL, emb VECTOR(2))",
        (),
    )
    .unwrap();
    db.execute("CREATE INDEX idx_t_k ON t(k)", ()).unwrap();
    // Four row groups whose key ranges all overlap, so no zone map prunes
    // one; a key's rows still sit together in a single group
    const GROUPS: i64 = 4;
    const TOTAL: i64 = GROUPS * 65_536;
    let key_of = |id: i64| (id % 1000) * 4 + (id - 1) / 65_536;
    for chunk_start in (1..=TOTAL).step_by(4096) {
        let chunk_end = (chunk_start + 4095).min(TOTAL);
        let values = (chunk_start..=chunk_end)
            .map(|id| format!("({id},{},'n{}','[{},0]')", key_of(id), id % 7, id % 3))
            .collect::<Vec<_>>()
            .join(",");
        db.execute(&format!("INSERT INTO t VALUES {values}"), ())
            .unwrap();
    }
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    assert_eq!(db.engine().volume_stats().len(), 1);
    let db = {
        drop(db);
        open(dir.path(), "")
    };
    let want: Vec<i64> = (1..=TOTAL)
        .filter(|&id| key_of(id) == 2000 && id % 7 == 3)
        .collect();
    assert!(
        want.iter().all(|&id| id <= 65_536),
        "one group holds the key"
    );
    // The scanner path, and the collection path the vector order takes;
    // a column loaded whole would show in the volume's resident bytes
    let resident = |db: &Database| db.engine().volume_stats()[0].4;
    for sql in [
        "SELECT id FROM t WHERE k = 2000 AND name = 'n3'",
        "SELECT id FROM t WHERE k = 2000 AND name = 'n3' ORDER BY VEC_DISTANCE_L2(emb, '[0,0]') LIMIT 100",
    ] {
        db.execute("PRAGMA GROUP_CACHE_MB = 0", ()).unwrap();
        db.execute("PRAGMA GROUP_CACHE_MB = 64", ()).unwrap();
        let cache_before = group_cache(&db);
        let before = reads(&db);
        let resident_before = resident(&db);
        assert_eq!(ids_db(&db, sql, &[]), want, "{sql}");
        let after = reads(&db);
        let cache_after = group_cache(&db);
        assert_eq!(delta(&after, &before, "probes"), 1, "{sql}");
        // One group of each column read, four columns at most; the prescan
        // would add the text column's other groups
        assert!(
            delta(&cache_after, &cache_before, "misses") <= 4,
            "only the candidates' group was decoded: {} groups: {sql}",
            delta(&cache_after, &cache_before, "misses")
        );
        // Bloom filters read on their first probe, about 1.3 bytes a row
        // each; a resident column of k or name is 5 to 9
        let grown = resident(&db) - resident_before;
        assert!(
            grown < 4 * TOTAL as usize,
            "no column loaded whole: {grown} bytes: {sql}"
        );
    }
}

/// Timestamps at the ends of what nanoseconds hold, and bounds outside
/// them: an equality with such a bound matches nothing, a strict bound
/// keeps the end rows, hot and sealed, through SELECT and COUNT alike.
#[test]
fn a_timestamp_bound_outside_the_range_compares_as_a_timestamp() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path(), "");
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, ts TIMESTAMP)", ())
        .unwrap();
    db.execute("CREATE INDEX idx_t_ts ON t(ts)", ()).unwrap();
    db.execute(
        "INSERT INTO t VALUES (1, '2262-04-11 23:47:16.854775'), (2, '1677-09-21 00:12:43.145224'), (3, '2020-01-01')",
        (),
    )
    .unwrap();
    let cases: [(&str, &[i64]); 6] = [
        ("ts = '3000-01-01'", &[]),
        ("ts = '1000-01-01'", &[]),
        ("ts < '3000-01-01'", &[1, 2, 3]),
        ("ts <= '3000-01-01'", &[1, 2, 3]),
        ("ts > '1000-01-01'", &[1, 2, 3]),
        ("ts > '1000-01-01 00:00:00.500'", &[1, 2, 3]),
    ];
    for sealed in [false, true] {
        if sealed {
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        }
        for (predicate, want) in cases {
            let sql = format!("SELECT id FROM t WHERE {predicate}");
            assert_eq!(ids_db(&db, &sql, &[]), want, "{sql}, sealed {sealed}");
            let count: i64 = db
                .query_one(&format!("SELECT COUNT(*) FROM t WHERE {predicate}"), ())
                .unwrap();
            assert_eq!(
                count as usize,
                want.len(),
                "count of {predicate}, sealed {sealed}"
            );
        }
    }
}

/// A read in batches calls the ordered collector again with a larger
/// offset; when the budget is refused
/// between two batches, the second batch's scan must follow the same
/// order as the first batch's walk, or a row comes twice.
#[cfg(feature = "test-failpoints")]
#[test]
fn a_residual_limit_keeps_its_order_when_the_budget_changes_between_batches() {
    use stoolap::storage::volume::secondary::INDEX_PAGES;
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path(), "");
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER NOT NULL)",
        (),
    )
    .unwrap();
    db.execute("CREATE INDEX idx_t_k ON t(k)", ()).unwrap();
    // Keys out of the row order: the rows of key 1 come first, key 0 next
    for lo in (1..=100_000).step_by(1000) {
        let values = (lo..lo + 1000)
            .map(|id| {
                let k = if id <= 903 {
                    1
                } else if id <= 5000 {
                    0
                } else {
                    100
                };
                format!("({id},{k})")
            })
            .collect::<Vec<_>>()
            .join(",");
        db.execute(&format!("INSERT INTO t VALUES {values}"), ())
            .unwrap();
    }
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let first = Arc::clone(&calls);
    let second = Arc::clone(&calls);
    // The hook runs once: the first batch walks the side file and arms the
    // second batch, whose reservation is refused
    stoolap::test_failpoints::after_cold_volumes_taken(move || {
        first.fetch_add(1, Ordering::SeqCst);
        stoolap::test_failpoints::after_cold_volumes_taken(move || {
            second.fetch_add(1, Ordering::SeqCst);
            INDEX_PAGES.set_budget_bytes(0);
        });
    });
    let rows = batched(&db, (0, 1), |id| id == 904, 2);
    stoolap::test_failpoints::after_cold_volumes_taken(|| {});
    db.execute("PRAGMA INDEX_CACHE_MB = 16", ()).unwrap();
    assert!(calls.load(Ordering::SeqCst) > 1, "more than one batch");
    assert_eq!(rows, vec![904]);
}

/// The ordered collector's position vector is admitted against the page
/// budget beside the walk's reader and charged while it lives: refused,
/// the scan answers in the same order; admitted, the ledger's peak shows
/// it.
#[cfg(feature = "test-failpoints")]
#[test]
fn the_ordered_collectors_positions_are_admitted_against_the_budget() {
    use stoolap::storage::volume::secondary::{reader_bytes, INDEX_PAGES, SIDE_WINDOW};
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path(), "");
    create(&db);
    db.execute("CREATE INDEX idx_t_k ON t(k)", ()).unwrap();
    insert(&db, 1, ROWS);
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    // A hundred keys, eight hundred candidates: 3,200 bytes of positions
    let read = || batched(&db, (100, 199), |_| true, 5);
    let want = expected_range(100, 199);
    let positions = 800 * std::mem::size_of::<u32>();
    INDEX_PAGES.clear();
    let idle = INDEX_PAGES.stats().charged_bytes;
    // Room for the walk's reader, not for its positions
    INDEX_PAGES.set_budget_bytes((idle + reader_bytes(SIDE_WINDOW) + positions / 2) as u64);
    let before = reads(&db);
    let rows = read();
    let after = reads(&db);
    INDEX_PAGES.set_budget_bytes(16 * 1024 * 1024);
    assert_eq!(rows.len(), 5);
    assert!(rows.iter().all(|id| want.contains(id)));
    assert_eq!(
        delta(&after, &before, "refused"),
        1,
        "the positions were refused"
    );
    // Room for both: the peak carries the reader and the positions
    INDEX_PAGES.clear();
    INDEX_PAGES.reset_peak();
    let idle = INDEX_PAGES.stats().charged_bytes;
    let before = reads(&db);
    let rows = read();
    let after = reads(&db);
    assert_eq!(rows.len(), 5);
    assert_eq!(delta(&after, &before, "refused"), 0);
    assert!(
        INDEX_PAGES.stats().peak_bytes >= idle + reader_bytes(SIDE_WINDOW) + positions,
        "the positions were charged beside the reader: peak {}",
        INDEX_PAGES.stats().peak_bytes
    );
}

/// A result still being read holds the reader of its side file walk, until
/// it is read to its end, fails, passes its deadline or is dropped. A second
/// read the budget has no room for is refused at once and scans. Run in a
/// process of its own: every walk of the process is charged to one ledger.
#[cfg(feature = "test-failpoints")]
#[test]
fn an_open_walk_holds_its_reader_and_a_second_does_not_wait_for_it() {
    use stoolap::executor::DeadlineSite;
    use stoolap::storage::volume::secondary::{reader_bytes, INDEX_PAGES, SIDE_WINDOW};
    use stoolap::Error;
    const NAME: &str = "secondary_index_query_test::\
        an_open_walk_holds_its_reader_and_a_second_does_not_wait_for_it";
    if std::env::var_os("OPEN_WALK_CHILD").is_none() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", NAME, "--test-threads", "1"])
            .env("OPEN_WALK_CHILD", "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success() && stdout.contains("1 passed"),
            "{stdout}{}",
            String::from_utf8_lossy(&out.stderr)
        );
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path(), "");
    create(&db);
    db.execute("CREATE INDEX idx_t_k ON t(k)", ()).unwrap();
    insert(&db, 1, ROWS);
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let want = expected_range(100, 110);
    let held = || {
        let stats = INDEX_PAGES.stats();
        stats.charged_bytes - stats.cached_bytes
    };
    let open_walk = |sql: &str| {
        // An hour: only the hook passes it
        let mut rows = db.query_with_timeout(sql, (100, 110), 3_600_000).unwrap();
        let first: i64 = rows.next().unwrap().unwrap().get(0).unwrap();
        assert_eq!(held(), reader_bytes(SIDE_WINDOW), "one reader, still open");
        (first, rows)
    };
    INDEX_PAGES.clear();
    assert_eq!(held(), 0);

    let (first, mut rows) = open_walk(RANGE);
    let before = reads(&db);
    INDEX_PAGES.set_budget_bytes(INDEX_PAGES.stats().charged_bytes as u64 + 1000);
    let second = ids_db(&db, RANGE, &[100, 110]);
    INDEX_PAGES.set_budget_bytes(16 * 1024 * 1024);
    assert_eq!(second, want, "the refused read scans");
    assert_eq!(delta(&reads(&db), &before, "refused"), 1);
    assert_eq!(held(), reader_bytes(SIDE_WINDOW), "the first still holds");
    let mut ids = vec![first];
    ids.extend(rows.by_ref().map(|row| row.unwrap().get::<i64>(0).unwrap()));
    ids.sort_unstable();
    assert_eq!(ids, want);
    assert_eq!(held(), 0, "read to its end, not dropped");
    drop(rows);

    drop(open_walk(RANGE));
    assert_eq!(held(), 0, "dropped with rows still to come");

    // A row of the walk has a set read that would walk the same index
    let cached = INDEX_PAGES.stats().charged_bytes as u64;
    INDEX_PAGES.set_budget_bytes(cached + reader_bytes(SIDE_WINDOW) as u64 + 1000);
    let before = reads(&db);
    let own_set = format!(
        "{RANGE} AND (id = {first} OR id IN \
         (SELECT q.id FROM t AS q WHERE q.k >= 105 AND q.k <= 106))"
    );
    let mut own_ids = expected_range(105, 106);
    own_ids.push(first);
    own_ids.sort_unstable();
    own_ids.dedup();
    assert_eq!(ids_db(&db, &own_set, &[100, 110]), own_ids);
    assert_eq!(delta(&reads(&db), &before, "refused"), 1);
    INDEX_PAGES.set_budget_bytes(16 * 1024 * 1024);
    assert_eq!(held(), 0, "the walk and its set have ended");

    // A later row's error ends the walk, and the result is not dropped yet
    let last = want[want.len() - 1];
    let (first, mut rows) = open_walk(&format!(
        "{RANGE} AND CAST(CASE WHEN id = {last} THEN 'bad' ELSE '1' END AS INTEGER) = 1"
    ));
    assert_ne!(first, last);
    let error = rows.find_map(|row| row.err()).unwrap();
    assert!(matches!(error, Error::Type(_)), "{error:?}");
    assert_eq!(held(), 0, "failed, not dropped");
    drop(rows);

    let (_, mut rows) = open_walk(RANGE);
    stoolap::test_failpoints::pass_deadline_after_here(DeadlineSite::Result, 0);
    let error = rows.next().unwrap().unwrap_err();
    assert!(matches!(error, Error::QueryCancelled), "{error:?}");
    assert_eq!(held(), 0, "cancelled, not dropped");
}

/// Small volumes are probed from the cache or not at all: under a budget
/// that cannot hold their pages, they keep the scan's cost instead of a
/// file read per volume; with room, every one is probed.
#[test]
fn small_volumes_are_probed_only_when_their_pages_fit_the_cache() {
    use stoolap::storage::volume::secondary::{reader_bytes, INDEX_PAGES, SIDE_WINDOW};
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path(), "");
    create(&db);
    db.execute("CREATE INDEX idx_t_k ON t(k)", ()).unwrap();
    for batch in 0..16 {
        insert(&db, batch * (ROWS / 16) + 1, (batch + 1) * (ROWS / 16));
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    INDEX_PAGES.clear();
    let idle = INDEX_PAGES.stats().charged_bytes;
    // Room for a reader and a few volumes' pages, not for sixteen
    INDEX_PAGES.set_budget_bytes((idle + reader_bytes(SIDE_WINDOW) + 60 * 1024) as u64);
    let before = reads(&db);
    assert_eq!(ids_db(&db, RANGE, &[100, 103]), expected_range(100, 103));
    assert_eq!(ids_db(&db, RANGE, &[100, 103]), expected_range(100, 103));
    let after = reads(&db);
    INDEX_PAGES.set_budget_bytes(16 * 1024 * 1024);
    assert!(
        delta(&after, &before, "page_scans") >= 16,
        "the volumes whose pages do not fit are scanned: {}",
        delta(&after, &before, "page_scans")
    );
    assert!(
        delta(&after, &before, "probes") >= 4,
        "the volumes whose pages fit are probed: {}",
        delta(&after, &before, "probes")
    );
    assert_eq!(delta(&after, &before, "refused"), 0);
    let before = reads(&db);
    assert_eq!(ids_db(&db, RANGE, &[100, 103]), expected_range(100, 103));
    let after = reads(&db);
    assert_eq!(delta(&after, &before, "page_scans"), 0);
    assert_eq!(delta(&after, &before, "probes"), 16);
}

/// The admission a small volume's probe is decided on counts the missing
/// pages at their parsed size and the raw page of a read beside them: a
/// budget with that room serves repeated lookups from the cache without a
/// load, and one short of it sends the volume to the scan rather than
/// loading and evicting on every lookup.
#[test]
fn a_small_volumes_admission_counts_the_parsed_pages_and_the_raw_read() {
    use stoolap::storage::volume::secondary::{reader_bytes, INDEX_PAGES, PAGE_BYTES, SIDE_WINDOW};
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path(), "");
    create(&db);
    db.execute("CREATE INDEX idx_t_k ON t(k)", ()).unwrap();
    // One position page of rows, every key its own: three key pages. Keys
    // out of row order, so the volume does not hold k sorted
    let values = (1..=8190)
        .map(|id| format!("({id},{},{})", id * 37 % 8191, id * 3))
        .collect::<Vec<_>>()
        .join(",");
    db.execute(&format!("INSERT INTO t VALUES {values}"), ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let lookup = |db: &Database| assert_eq!(ids_db(db, EQ, &[3700]), vec![100]);
    // The parsed size of the two pages a lookup touches, from a warm probe
    INDEX_PAGES.clear();
    let idle = INDEX_PAGES.stats();
    lookup(&db);
    let parsed = INDEX_PAGES.stats().cached_bytes - idle.cached_bytes;
    assert!(parsed > 0);
    // Room for the reader, the parsed pages and one raw page: loaded once
    INDEX_PAGES.clear();
    INDEX_PAGES.set_budget_bytes(
        (idle.charged_bytes + reader_bytes(SIDE_WINDOW) + parsed + PAGE_BYTES) as u64,
    );
    let (loads, evictions) = (INDEX_PAGES.stats().loads, INDEX_PAGES.stats().evictions);
    let before = reads(&db);
    lookup(&db);
    lookup(&db);
    lookup(&db);
    let after = reads(&db);
    let stats = INDEX_PAGES.stats();
    assert_eq!(delta(&after, &before, "probes"), 3);
    assert_eq!(delta(&after, &before, "page_scans"), 0);
    assert_eq!(stats.loads - loads, 2, "the pages were loaded once");
    assert_eq!(stats.evictions - evictions, 0);
    // Short of the raw page: the scan, and nothing loaded or evicted
    INDEX_PAGES.clear();
    INDEX_PAGES.set_budget_bytes(
        (idle.charged_bytes + reader_bytes(SIDE_WINDOW) + parsed + PAGE_BYTES / 2) as u64,
    );
    let (loads, evictions) = (INDEX_PAGES.stats().loads, INDEX_PAGES.stats().evictions);
    let before = reads(&db);
    lookup(&db);
    lookup(&db);
    let after = reads(&db);
    let stats = INDEX_PAGES.stats();
    INDEX_PAGES.set_budget_bytes(16 * 1024 * 1024);
    assert_eq!(delta(&after, &before, "page_scans"), 2);
    assert_eq!(delta(&after, &before, "probes"), 0);
    assert_eq!(stats.loads - loads, 0, "nothing was loaded");
    assert_eq!(stats.evictions - evictions, 0);
}
