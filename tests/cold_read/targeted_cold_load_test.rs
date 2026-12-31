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

//! A DML statement loads only the cold volumes it reads from, through the
//! file owners its snapshot captured

#![cfg(feature = "test-failpoints")]

use std::path::{Path, PathBuf};

use stoolap::storage::traits::Engine;
use stoolap::test_failpoints::{volume_loads, FailpointGuard};
use stoolap::{Database, Value};

const ROWS: i64 = 1_000;

/// `volumes` sealed volumes of ROWS rows each (ids b*ROWS+1 ..), k = id * 10
/// unique, all made cold
fn cold_table(dir: &Path, volumes: i64) -> Database {
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=3600&compact_threshold=1000",
        dir.display()
    ))
    .unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER NOT NULL, v INTEGER NOT NULL)",
        (),
    )
    .unwrap();
    db.execute("CREATE UNIQUE INDEX t_k ON t(k)", ()).unwrap();
    for b in 0..volumes {
        let values: Vec<String> = (b * ROWS + 1..=(b + 1) * ROWS)
            .map(|id| format!("({id}, {}, 0)", id * 10))
            .collect();
        db.execute(&format!("INSERT INTO t VALUES {}", values.join(",")), ())
            .unwrap();
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    let (count, cold) = db.engine().cold_volumes_for_test("t");
    assert_eq!((count, cold), (volumes as usize, volumes as usize));
    db
}

/// Volume loads (requests, file reads) of running `sql`
fn loads_of(db: &Database, sql: &str) -> (usize, usize) {
    let before = volume_loads();
    db.execute(sql, ()).unwrap();
    let after = volume_loads();
    (after.0 - before.0, after.1 - before.1)
}

fn vol_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|x| x == "vol") {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

#[test]
fn an_upsert_on_one_cold_row_loads_only_its_volume() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = cold_table(dir.path(), 8);
    let loads = loads_of(
        &db,
        "INSERT INTO t VALUES (5, 50, 0) ON DUPLICATE KEY UPDATE v = 2",
    );
    assert_eq!(loads, (1, 1), "loads (requests, reads)");
    let v: i64 = db.query_one("SELECT v FROM t WHERE id = 5", ()).unwrap();
    assert_eq!(v, 2);
}

#[test]
fn a_delete_by_primary_key_loads_only_its_volume() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = cold_table(dir.path(), 8);
    assert_eq!(loads_of(&db, "DELETE FROM t WHERE id = 5"), (1, 1));
    let n: i64 = db.query_one("SELECT COUNT(*) FROM t", ()).unwrap();
    assert_eq!(n, 8 * ROWS - 1);
}

#[test]
fn a_delete_whose_predicate_prunes_to_two_volumes_loads_two() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = cold_table(dir.path(), 8);
    let loads = loads_of(&db, "DELETE FROM t WHERE id BETWEEN 1500 AND 2500");
    assert_eq!(loads, (2, 2));
    let n: i64 = db.query_one("SELECT COUNT(*) FROM t", ()).unwrap();
    assert_eq!(n, 8 * ROWS - 1001);
}

#[test]
fn a_damaged_volume_the_statement_prunes_does_not_fail_it() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = cold_table(dir.path(), 8);
    // The newest volume holds ids 7001..8000; the statement reads id 5
    let newest = vol_files(dir.path()).pop().unwrap();
    std::fs::write(&newest, b"damaged").unwrap();
    db.execute("DELETE FROM t WHERE id = 5", ()).unwrap();
}

/// The id and `v` of each row of `t` that `ids` name, by id
fn fetch(db: &Database, ids: &[i64]) -> Vec<(i64, Value)> {
    let engine = db.engine();
    let (_, token) = engine.get_version_store("t").unwrap().schema_and_token();
    let rows = engine.fetch_rows_by_ids("t", ids, token).unwrap();
    let mut rows: Vec<_> = rows.iter().map(|(id, row)| (*id, row[2].clone())).collect();
    rows.sort_unstable_by_key(|(id, _)| *id);
    rows
}

/// A read of several ids lists sixteen volumes in place and more in a buffer,
/// one of a single id lists none
#[test]
fn a_read_by_key_gives_the_newest_copy_among_few_volumes_and_many() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = cold_table(dir.path(), 1);
    for volumes in 2..=18i64 {
        let sql = format!("UPDATE t SET v = {volumes} WHERE id IN (1, 1000)");
        db.execute(&sql, ()).unwrap();
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        assert_eq!(db.engine().cold_volumes_for_test("t").0, volumes as usize);
        let held = [(1, volumes), (500, 0), (1000, volumes)].map(|(id, v)| (id, Value::from(v)));
        assert_eq!(fetch(&db, &[1, 500, 1000, 1001]), held, "{volumes} volumes");
        for row in held {
            assert_eq!(fetch(&db, &[row.0]), [row], "{volumes} volumes");
        }
        assert!(fetch(&db, &[1001]).is_empty(), "{volumes} volumes");
    }
}

fn count(db: &Database) -> i64 {
    db.query_one("SELECT COUNT(*) FROM t", ()).unwrap()
}

#[test]
fn an_unreadable_candidate_fails_the_statement_before_any_change() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = cold_table(dir.path(), 8);
    db.execute("INSERT INTO t VALUES (9001, 90010, 0)", ())
        .unwrap();
    // Ids 1001..2000 live in the second oldest volume
    let second = vol_files(dir.path()).remove(1);
    let bytes = std::fs::read(&second).unwrap();
    std::fs::write(&second, b"damaged").unwrap();
    assert!(db
        .execute("DELETE FROM t WHERE id IN (5, 1005, 9001)", ())
        .is_err());
    // The file comes back so the checks can read the table
    std::fs::write(&second, &bytes).unwrap();
    let hot: i64 = db
        .query_one("SELECT COUNT(*) FROM t WHERE id = 9001", ())
        .unwrap();
    assert_eq!(hot, 1, "the hot row stays");
    let healthy: i64 = db
        .query_one("SELECT COUNT(*) FROM t WHERE id = 5", ())
        .unwrap();
    assert_eq!(healthy, 1, "the healthy candidate's row stays");
}

#[test]
fn a_statement_that_cannot_settle_its_cold_reads_leaves_the_transaction_usable() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = cold_table(dir.path(), 8);
    let mut tx = db.begin().unwrap();
    tx.execute("INSERT INTO t VALUES (9001, 90010, 0)", ())
        .unwrap();
    seal_in_each_round(db.clone(), 3);
    let error = tx.execute("DELETE FROM t WHERE id = 5", ()).unwrap_err();
    assert!(error.to_string().contains("write conflict"), "{error}");
    tx.execute("INSERT INTO t VALUES (9002, 90020, 0)", ())
        .unwrap();
    tx.commit().unwrap();
    assert_eq!(
        count(&db),
        8 * ROWS + 2 + 3,
        "both inserts and the three sealed rows kept, id 5 kept"
    );
}

/// Commits and seals a row from another thread in each of the next
/// `rounds` statement rounds, so none of them settles
fn seal_in_each_round(db: Database, rounds: i64) {
    stoolap::test_failpoints::after_cold_round_prepared(move || {
        let sealer = db.clone();
        let id = 20_000 + rounds;
        std::thread::spawn(move || {
            sealer
                .execute(&format!("INSERT INTO t VALUES ({id}, {}, 0)", id * 10), ())
                .unwrap();
            sealer.engine().seal_for_test().unwrap();
        })
        .join()
        .unwrap();
        if rounds > 1 {
            seal_in_each_round(db, rounds - 1);
        }
    });
}

#[test]
fn a_compaction_after_capture_does_not_hide_a_unique_conflict_or_a_row() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = cold_table(dir.path(), 8);
    let other = db.clone();
    other.execute("PRAGMA compact_threshold = 2", ()).unwrap();
    // k = 10010 belongs to id 1001, in another volume than id 5
    let other_conflict = other.clone();
    stoolap::test_failpoints::after_statement_captured(move || {
        other_conflict.execute("PRAGMA CHECKPOINT", ()).unwrap();
    });
    let error = db
        .execute("UPDATE t SET k = 10010 WHERE id = 5", ())
        .unwrap_err();
    assert!(
        error.to_string().to_lowercase().contains("unique"),
        "{error}"
    );
    stoolap::test_failpoints::after_statement_captured(move || {
        other.execute("PRAGMA CHECKPOINT", ()).unwrap();
    });
    db.execute("UPDATE t SET v = 3 WHERE id = 6", ()).unwrap();
    let v: i64 = db.query_one("SELECT v FROM t WHERE id = 6", ()).unwrap();
    assert_eq!(v, 3);
}

#[test]
fn a_repeated_round_reuses_the_volumes_it_read() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = cold_table(dir.path(), 8);
    let other = db.clone();
    // A seal between the round and the fence makes the round repeat
    stoolap::test_failpoints::after_cold_round_prepared(move || {
        other
            .execute("INSERT INTO t VALUES (9001, 90010, 0)", ())
            .unwrap();
        other.execute("PRAGMA CHECKPOINT", ()).unwrap();
    });
    let loads = loads_of(&db, "UPDATE t SET v = 4 WHERE id = 5");
    assert_eq!(loads, (1, 1), "loads (requests, reads)");
    let v: i64 = db.query_one("SELECT v FROM t WHERE id = 5", ()).unwrap();
    assert_eq!(v, 4);
}

#[test]
fn publication_keeps_a_view_another_reader_published_meanwhile() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = cold_table(dir.path(), 8);
    let other = db.clone();
    let hook_clones = std::rc::Rc::new(std::cell::Cell::new(0));
    let seen = std::rc::Rc::clone(&hook_clones);
    // After the round read id 5's volume, a unique check of another
    // statement loads and publishes the same volume (k = 50 is id 5's)
    stoolap::test_failpoints::after_cold_round_prepared(move || {
        let before = stoolap::test_failpoints::segment_map_clones();
        assert!(other
            .execute("INSERT INTO t VALUES (99999, 50, 0)", ())
            .is_err());
        seen.set(stoolap::test_failpoints::segment_map_clones() - before);
    });
    let before = stoolap::test_failpoints::segment_map_clones();
    db.execute("UPDATE t SET v = 4 WHERE id = 5", ()).unwrap();
    let total = stoolap::test_failpoints::segment_map_clones() - before;
    assert_eq!(
        total - hook_clones.get(),
        0,
        "the statement found the entry warm and left it"
    );
}

#[test]
fn unique_candidates_in_seven_volumes_load_at_the_statement_end_with_one_map_copy() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = cold_table(dir.path(), 8);
    let mut tx = db.begin().unwrap();
    // The first row of volumes 1..7 goes; their keys stay in the blooms
    tx.execute(
        "DELETE FROM t WHERE id IN (1001, 2001, 3001, 4001, 5001, 6001, 7001)",
        (),
    )
    .unwrap();
    db.engine().cold_volumes_for_test("t");
    // Rows 2..8 of the oldest volume take those keys: each check loads the
    // volume the bloom points to and finds the row deleted
    let before = volume_loads();
    let clones = stoolap::test_failpoints::segment_map_clones();
    tx.execute(
        "UPDATE t SET k = ((id - 1) * 1000 + 1) * 10 WHERE id BETWEEN 2 AND 8",
        (),
    )
    .unwrap();
    let updated = volume_loads();
    let update_clones = stoolap::test_failpoints::segment_map_clones() - clones;
    tx.commit().unwrap();
    let after = volume_loads();
    let commit_clones = stoolap::test_failpoints::segment_map_clones() - clones - update_clones;
    assert_eq!(
        (updated.0 - before.0, updated.1 - before.1, update_clones),
        (8, 8, 2),
        "the statement loads the source volume, then its end the seven unique \
         candidates, with one map copy each"
    );
    assert_eq!(
        (after.0 - updated.0, after.1 - updated.1, commit_clones),
        (0, 0, 0),
        "the commit finds them loaded"
    );
    let moved: i64 = db
        .query_one(
            "SELECT COUNT(*) FROM t WHERE id BETWEEN 2 AND 8 AND k % 10000 = 10",
            (),
        )
        .unwrap();
    assert_eq!(moved, 7);
}

#[test]
fn a_captured_load_keeps_the_unique_index_the_cold_entry_built() {
    use std::sync::Arc;
    use stoolap::storage::volume::{io, manifest::table_dir_named, manifest::SegmentManager};
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let _db = cold_table(dir.path(), 1);
    let volume_dir = dir.path().join("volumes");
    let table_dir = table_dir_named(&volume_dir, "t").unwrap();
    let t_dir = table_dir.file_name().unwrap().to_str().unwrap();
    let mgr = SegmentManager::load_from_disk(t_dir, &volume_dir)
        .unwrap()
        .unwrap();
    let vol = io::read_volume_from_disk(&io::list_volumes(&table_dir)[0]).unwrap();
    vol.prebuild_unique_index(&[1]).unwrap();
    let built = Arc::clone(vol.unique_indices.read().get(&vec![1]).unwrap());
    let seg_id = mgr.manifest().segments[0].segment_id;
    assert!(mgr.load_volume_for_existing_segment(seg_id, Arc::new(vol.to_cold()), None));
    drop(vol);
    let snap = mgr.statement_snapshot();
    let cs = snap.segs.get(&seg_id).unwrap();
    assert!(cs.volume.is_cold());
    let loaded = snap.volume(&mgr, seg_id, cs).unwrap();
    assert!(
        loaded
            .unique_indices
            .read()
            .get(&vec![1])
            .is_some_and(|i| Arc::ptr_eq(i, &built)),
        "the loaded volume serves its first lookup from the index already built"
    );
}

#[test]
fn a_prepared_row_whose_sealed_copy_changed_conflicts_and_is_set_once() {
    use stoolap::core::Value;
    use stoolap::storage::traits::Engine;
    use stoolap::test_failpoints as fp;

    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = cold_table(dir.path(), 2);
    db.execute("INSERT INTO t VALUES (9001, 90010, 0)", ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db.engine().cold_volumes_for_test("t");
    let other = db.clone();
    // After the first round set row 9001, another transaction changes it and
    // seals the change into a new volume
    fp::after_cold_round_prepared(move || {
        other
            .execute("UPDATE t SET v = 77 WHERE id = 9001", ())
            .unwrap();
        other.execute("PRAGMA CHECKPOINT", ()).unwrap();
    });
    let mut tx = db.engine().begin_transaction().unwrap();
    let mut table = tx.get_table("t").unwrap();
    let mut calls = 0;
    let result = table.update_by_row_ids(&[5, 9001], &mut |_, mut row| {
        if row.get(0) != Some(&Value::Integer(9001)) {
            return Ok((row, false));
        }
        calls += 1;
        row.set(1, Value::Integer(90011))?;
        Ok((row, true))
    });
    drop(table);
    tx.rollback().unwrap();
    assert_eq!(calls, 1, "the setter ran once");
    assert!(
        result
            .as_ref()
            .is_err_and(|e| e.to_string().contains("write conflict: row 9001")),
        "a changed prepared row conflicts: {result:?}"
    );
}
