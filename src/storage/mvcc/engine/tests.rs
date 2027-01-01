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

use super::backups::convert_backup_snapshot;
use super::compaction::{
    accept_batch, applied_commit_seq, batch_within_proportion, close_batch_over_overlap,
    compaction_chunk_rows, drop_unaccepted_size_members, held_outside,
};
use super::schema_record::try_parse_default_literal;
use super::*;
use crate::core::{DataType, IndexType, Row, SchemaBuilder, Value};

#[test]
fn a_default_text_of_an_older_record_keeps_its_leap_second() {
    let leap = chrono::DateTime::from_timestamp(1_483_228_799, 1_500_000_000).unwrap();
    let next = chrono::DateTime::from_timestamp(1_483_228_800, 500_000_000).unwrap();
    for text in [
        "'2016-12-31 23:59:60.5'",
        "TIMESTAMP '2016-12-31 23:59:60.5'",
    ] {
        let read = |older| try_parse_default_literal(text, DataType::Timestamp, older);
        assert_eq!(read(true), Some(Value::Timestamp(leap)), "{text}");
        assert_eq!(read(false), Some(Value::Timestamp(next)), "{text}");
    }
    // A TIMESTAMP that already holds one is cast to its own type unchanged
    let held = Value::Timestamp(leap);
    let cast = |older| held.coerce_to_type_logged(DataType::Timestamp, older);
    assert_eq!(cast(true), Value::Timestamp(leap));
    assert_eq!(cast(false), Value::Timestamp(next));
}

fn volume_holding(ids: &[i64]) -> Arc<crate::storage::volume::writer::FrozenVolume> {
    let schema = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .build();
    let mut builder = crate::storage::volume::writer::VolumeBuilder::new(&schema);
    for &id in ids {
        builder.add_row(id, &Row::from_values(vec![Value::Integer(id)]));
    }
    Arc::new(builder.finish().unwrap())
}

#[test]
fn a_create_table_record_reads_its_table_id_apart_from_its_id_counter() {
    let engine = MVCCEngine::in_memory();
    let schema = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .build();
    let record = |table_id, counter| {
        let mut data = MVCCEngine::serialize_schema(&schema);
        write_catalog_trailer(&mut data, table_id, counter);
        data
    };
    let table_id = crate::storage::volume::manifest::TableId::from_bits(7);
    let mut copy_before_ids = MVCCEngine::serialize_schema(&schema);
    copy_before_ids.extend_from_slice(&41i64.to_le_bytes());
    for (data, expected) in [
        (copy_before_ids, (None, Some(41))),
        (record(None, None), (None, None)),
        (record(table_id, None), (table_id, None)),
        (record(table_id, Some(41)), (table_id, Some(41))),
    ] {
        let (_, read_id, read_counter, _) = engine.deserialize_schema(&data).unwrap();
        assert_eq!((read_id, read_counter), expected);
    }
    let mut cut = record(table_id, Some(41));
    cut.pop();
    assert!(engine.deserialize_schema(&cut).is_err());
}

/// An AddColumn record for a TIMESTAMP column `d` of table `t`, with the
/// default value field when `value` is given
fn add_column_record(expr: &str, value: Option<&Value>) -> Vec<u8> {
    let mut data = vec![1u8];
    for name in ["t", "d"] {
        data.extend_from_slice(&(name.len() as u16).to_le_bytes());
        data.extend_from_slice(name.as_bytes());
    }
    data.push(DataType::Timestamp.as_u8());
    data.push(1);
    data.extend_from_slice(&(expr.len() as u16).to_le_bytes());
    data.extend_from_slice(expr.as_bytes());
    if let Some(value) = value {
        let bytes = super::super::persistence::serialize_value(value).unwrap();
        data.extend_from_slice(&(bytes.len() as u16).to_le_bytes());
        data.extend_from_slice(&bytes);
    }
    data
}

#[test]
fn an_add_column_record_gives_the_default_it_carries_or_reads_its_expression() {
    let at_alter = crate::core::value::parse_timestamp("2020-02-02 02:02:02.123456789")
        .map(Value::Timestamp)
        .unwrap();
    let cases = [
        ("'2024-01-01 12:00:00'", None, "2024-01-01 12:00:00"),
        (
            "TIMESTAMP '2024-01-01 12:00:00'",
            None,
            "2024-01-01 12:00:00",
        ),
        (
            "CAST('2024-01-01' || ' 12:00:00' AS TIMESTAMP)",
            None,
            "2024-01-01 12:00:00",
        ),
        ("NOW()", Some(&at_alter), "2020-02-02 02:02:02.123456789"),
    ];
    for (expr, carried, want) in cases {
        let engine = MVCCEngine::in_memory();
        engine.open_engine().unwrap();
        let schema = SchemaBuilder::new("t")
            .column("id", DataType::Integer, false, true)
            .build();
        engine.create_table(schema).unwrap();
        engine
            .replay_alter_table(&add_column_record(expr, carried), 1)
            .unwrap();
        let schema = engine.get_table_schema("t").unwrap();
        let want = crate::core::value::parse_timestamp(want)
            .map(Value::Timestamp)
            .unwrap();
        assert_eq!(
            schema.columns[1].default_value,
            Some(want),
            "default of {expr} carrying {carried:?}"
        );
        engine.close_engine().unwrap();
    }
}

#[test]
fn a_table_the_engine_makes_has_its_default_text_computed() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("db").display().to_string();
    let schema = |name: &str, default: &str| {
        let mut schema = SchemaBuilder::new(name)
            .column("id", DataType::Integer, false, true)
            .column("s", DataType::Text, true, false)
            .build();
        schema.columns[1].default_expr = Some(default.to_string());
        schema
    };
    let engine = MVCCEngine::new(Config::with_path(&path));
    engine.open_engine().unwrap();
    engine.create_table(schema("t", "UPPER('a')")).unwrap();

    // The text fits a schema, the value a reopen computes from it does not
    let too_long = || schema("u", "REPEAT('a', 65536)");
    let mut txn = engine.begin_transaction().unwrap();
    let refused = [
        engine.create_table(too_long()).err(),
        txn.create_table("u", too_long()).err(),
    ];
    txn.rollback().unwrap();
    for error in refused {
        let error = error.expect("a value past the limit").to_string();
        assert!(error.contains("the DEFAULT value of column s"), "{error}");
    }
    engine.close_engine().unwrap();

    let reopened = MVCCEngine::new(Config::with_path(&path));
    reopened.open_engine().unwrap();
    let schema = reopened.get_table_schema("t").unwrap();
    assert_eq!(schema.columns[1].default_value, Some(Value::text("A")));
    reopened.close_engine().unwrap();
}

/// Its rows would read as of no time: the log's record refuses the open,
/// the backup's the restore, which changes nothing
#[test]
fn a_versioned_table_whose_start_time_is_not_stored_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("db");
    let mut config = Config::with_path(path.to_string_lossy().into_owned());
    config.persistence.checkpoint_on_close = false;
    let mut schema = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .build();
    let mut column = crate::core::SchemaColumn::versioning(1, chrono::Utc::now());
    column.default_value = None;
    schema.add_column(column).unwrap();
    let refused = |outcome: Result<()>| {
        let error = outcome.expect_err("a table without its start time");
        assert!(error.to_string().contains("holds no start time"), "{error}");
    };

    let engine = MVCCEngine::new(config.clone());
    engine.open_engine().unwrap();
    let kept = SchemaBuilder::new("kept")
        .column("id", DataType::Integer, false, true)
        .build();
    engine.create_table(kept).unwrap();
    let backup = path.join("snapshots/t/snapshot-20240101-000000.000.bin");
    let mut snapshot = crate::storage::mvcc::SnapshotWriter::versioned(&backup).unwrap();
    snapshot.write_schema(&schema).unwrap();
    snapshot.finalize().unwrap();
    refused(engine.restore_from_snapshot(None).map(|_| ()));
    assert!(engine.table_exists("kept").unwrap());
    assert!(!engine.table_exists("t").unwrap());

    let mut data = MVCCEngine::serialize_schema(&schema);
    write_catalog_trailer(&mut data, None, None);
    let record = ("t".to_string(), WALOperationType::CreateTable, data);
    let pm = engine.persistence.as_ref().as_ref().unwrap();
    pm.record_ddl_transaction(1, vec![record]).unwrap();
    engine.close_engine().unwrap();
    drop(engine);
    refused(MVCCEngine::new(config).open_engine());
}

#[test]
fn a_tombstone_held_by_a_volume_left_out_of_the_batch_is_not_applied() {
    // The batch is the selection alone; the older volume that holds a
    // copy of 7 waits outside it, as the base does behind a recluster
    let waiting = volume_holding(&[1, 3, 7, 9]);
    let other = volume_holding(&[20, 30]);
    let candidates: KeySet<i64> = [7, 8, 25].into_iter().collect();
    let held = held_outside(
        &[
            (Arc::clone(&other), Some((20, 30))),
            (Arc::clone(&waiting), None),
        ],
        &candidates,
    );
    assert_eq!(held, [7].into_iter().collect(), "8 and 25 fall in no copy");
    assert!(held_outside(&[(other, Some((20, 30)))], &candidates).is_empty());
    assert!(held_outside(&[], &candidates).is_empty());
    // The recorded range decides before any id is read
    assert!(held_outside(&[(waiting, Some((100, 200)))], &candidates).is_empty());
}

#[test]
fn a_clustered_seal_classifies_its_rows_in_id_order() {
    let dir = tempfile::tempdir().unwrap();
    let db = crate::api::Database::open(&format!(
        "file://{}?checkpoint_interval=0&checkpoint_on_close=off",
        dir.path().display()
    ))
    .unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER) CLUSTER BY (v)",
        (),
    )
    .unwrap();
    let values: Vec<String> = (1..=3_000)
        .map(|id| format!("({id},{})", 3_000 - id))
        .collect();
    db.execute(&format!("INSERT INTO t VALUES {}", values.join(",")), ())
        .unwrap();
    let before = crate::storage::mvcc::version_store::seal_walks();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let walks = crate::storage::mvcc::version_store::seal_walks() - before;
    assert_eq!(
        walks, 2,
        "the classification walked its two chunks in id order"
    );
    let rows: i64 = db.query_one("SELECT COUNT(*) FROM t", ()).unwrap();
    assert_eq!(rows, 3_000);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn a_new_engines_bloom_does_not_age_on_an_older_engines_clock() {
    let first = MVCCEngine::new(Config::in_memory());
    first.open_engine().unwrap();
    for _ in 0..50 {
        first.evict_idle_volumes();
    }

    let dir = tempfile::tempdir().unwrap();
    let db = crate::api::Database::open(&format!(
        "file://{}?cleanup=off&checkpoint_on_close=off",
        dir.path().display()
    ))
    .unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, tag TEXT)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1, 'alpha'), (2, 'zulu')", ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let engine = db.engine();
    let bytes = || {
        let stats = engine.volume_stats();
        assert_eq!(stats.len(), 1);
        assert_eq!(stats[0].2, "file");
        stats[0].4
    };
    let empty = bytes();
    let result = db.query("SELECT id FROM t WHERE tag = 'mike'", ()).unwrap();
    assert_eq!(result.count(), 0);
    let loaded = bytes();
    assert!(loaded > empty, "the negative equality loaded the bloom");
    for _ in 0..3 {
        engine.evict_idle_volumes();
        assert_eq!(bytes(), loaded);
    }
    engine.evict_idle_volumes();
    assert_eq!(bytes(), empty, "the fourth local pass drops the bloom");
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn a_pass_asked_for_while_another_runs_is_left_out() {
    let dir = tempfile::tempdir().unwrap();
    let db = crate::api::Database::open(&format!(
        "file://{}?cleanup=off&checkpoint_on_close=off",
        dir.path().display()
    ))
    .unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, tag TEXT)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1, 'alpha'), (2, 'zulu')", ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let engine = db.engine();
    engine.evict_idle_volumes();

    // While pass 2 waits, another is asked for, and a volume is sealed and
    // its bloom read
    let bytes = Arc::new(Mutex::new((0, 0)));
    let (other, seen) = (db.clone(), Arc::clone(&bytes));
    crate::storage::failpoints::volume::after_eviction_pass_numbered(move || {
        std::thread::spawn(move || {
            other.engine().evict_idle_volumes();
            other
                .execute("INSERT INTO t VALUES (3, 'alpha'), (4, 'zulu')", ())
                .unwrap();
            other.execute("PRAGMA CHECKPOINT", ()).unwrap();
            let new_volume = || other.engine().volume_stats()[1].4;
            let empty = new_volume();
            let absent = other.query("SELECT id FROM t WHERE tag = 'mike'", ());
            assert_eq!(absent.unwrap().count(), 0);
            *seen.lock() = (empty, new_volume());
        })
        .join()
        .unwrap();
    });
    engine.evict_idle_volumes();
    let (empty, loaded) = *bytes.lock();
    assert!(loaded > empty, "the negative equality loaded the bloom");

    // The new volume's bytes, and the passes since pass 1 stamped the first
    // one, which pass 5 replaces
    let mut after = Vec::new();
    for _ in 2..=5 {
        let stats = engine.volume_stats();
        assert_eq!(stats.len(), 2);
        after.push((stats[1].4, stats[0].5));
        engine.evict_idle_volumes();
    }
    assert_eq!(
        after,
        [(loaded, 1), (loaded, 2), (loaded, 3), (empty, 0)],
        "after passes 2 to 5"
    );
}

#[test]
fn a_compaction_applies_a_tombstone_only_below_the_maintenance_limit() {
    let tombstones = [(1, 9), (2, 10), (3, 11)].into_iter().collect();
    assert_eq!(applied_commit_seq(&tombstones, 1, 10), Some(9));
    assert_eq!(applied_commit_seq(&tombstones, 2, 10), None, "at the limit");
    assert_eq!(applied_commit_seq(&tombstones, 3, 10), None);
    assert_eq!(applied_commit_seq(&tombstones, 4, 12), None);
}

/// Volumes at positions 0..n with the given row ids; none base, none
/// deferred unless said
fn batch_of(ids: &[&[i64]]) -> Vec<(u64, usize, bool, bool)> {
    ids.iter()
        .enumerate()
        .map(|(i, rows)| (i as u64 + 1, rows.len(), false, false))
        .collect()
}

/// The pre-closure step: the batch is the base and the selection
fn drop_size_members(
    planned: &[(u64, usize, bool, bool)],
    base: &mut [bool],
    size_only: &[bool],
    selected: &[usize],
    target: usize,
) {
    let members: Vec<bool> = (0..planned.len())
        .map(|position| base[position] || selected.contains(&position))
        .collect();
    drop_unaccepted_size_members(planned, &members, base, size_only, selected, target);
}

#[test]
fn a_near_target_volume_is_not_rewritten_for_a_volume_forty_times_smaller() {
    let target = 1_048_576;
    // The seed volume just under the target and one seal's worth of rows:
    // the seed waits, the small one stays in the batch alone
    let planned = vec![(1, 1_044_000, true, false), (2, 26_215, true, false)];
    let mut base = vec![true, true];
    drop_size_members(&planned, &mut base, &[true, true], &[], target);
    assert_eq!(base, vec![false, true]);
    // Two volumes of the same order merge: one volume instead of two
    let planned = vec![(1, 600_000, true, false), (2, 200_000, true, false)];
    let mut base = vec![true, true];
    drop_size_members(&planned, &mut base, &[true, true], &[], target);
    assert_eq!(base, vec![true, true]);
    // The largest is there to shed tombstones: its own reason, kept;
    // the small one would only come out as a remainder and waits
    let planned = vec![(1, 1_044_000, true, false), (2, 26_215, true, false)];
    let mut base = vec![true, true];
    drop_size_members(&planned, &mut base, &[false, true], &[], target);
    assert_eq!(base, vec![true, false]);
    // The largest was selected by the recluster: kept as well
    let planned = vec![(1, 1_044_000, false, false), (2, 26_215, true, false)];
    let mut base = vec![false, true];
    drop_size_members(&planned, &mut base, &[true, true], &[0], target);
    assert_eq!(base, vec![false, false]);
    // Several small ones and one large: the large waits, the small merge
    let planned = vec![
        (1, 1_000_000, true, false),
        (2, 30_000, true, false),
        (3, 30_000, true, false),
        (4, 30_000, true, false),
    ];
    let mut base = vec![true; 4];
    drop_size_members(&planned, &mut base, &[true; 4], &[], target);
    assert_eq!(base, vec![false, true, true, true]);
    let mut members = planned.clone();
    for (entry, keep) in members.iter_mut().zip(&base) {
        entry.2 = *keep;
    }
    assert!(batch_within_proportion(&members));
}

#[test]
fn a_size_member_the_batch_gains_nothing_from_waits() {
    let target = 1_048_576;
    // The seed with the volume the small ones accumulated into and
    // three seals: within the ratio, but five inputs give two outputs
    // with the seed and four inputs give one without it, the same
    // reduction, so the seed waits. Then the accumulated volume is
    // more than four times the three seals and waits as well
    let planned = vec![
        (1, 1_044_000, true, false),
        (2, 235_944, true, false),
        (3, 13_108, true, false),
        (4, 13_108, true, false),
        (5, 13_108, true, false),
    ];
    let mut base = vec![true; 5];
    drop_size_members(&planned, &mut base, &[true; 5], &[], target);
    assert_eq!(base, vec![false, false, true, true, true]);
    // Without the seed the accumulated volume and the seals merge to
    // one volume instead of four
    let mut base = vec![false, true, true, true, true];
    let planned_rows = [
        (1, 1_044_000),
        (2, 100_000),
        (3, 13_108),
        (4, 13_108),
        (5, 13_108),
    ];
    let planned: Vec<(u64, usize, bool, bool)> = planned_rows
        .iter()
        .map(|(id, rows)| (*id, *rows, true, false))
        .collect();
    drop_size_members(&planned, &mut base, &[true; 5], &[], target);
    assert_eq!(base, vec![false, true, true, true, true]);
    // An oversized volume of exactly two targets and one row: the
    // split gives two volumes either way, the row waits
    let planned = vec![(1, 2 * target, true, false), (2, 1, true, false)];
    let mut base = vec![true, true];
    drop_size_members(&planned, &mut base, &[false, true], &[], target);
    assert_eq!(base, vec![true, false]);
}

#[test]
fn the_estimated_output_count_uses_the_rows_an_output_holds() {
    // A target of 100,000 rows writes outputs of 65,536: three volumes
    // of 40,000 rows become two outputs, one volume fewer, and all
    // three stay; against the raw target one of them would leave
    let planned = vec![
        (1, 40_000, true, false),
        (2, 40_000, true, false),
        (3, 40_000, true, false),
    ];
    let mut base = vec![true; 3];
    drop_size_members(&planned, &mut base, &[true; 3], &[], 100_000);
    assert_eq!(base, vec![true; 3]);
    assert_eq!(compaction_chunk_rows(100_000), 65_536);
    assert_eq!(compaction_chunk_rows(1_000), 65_536);
    assert_eq!(compaction_chunk_rows(1_048_576), 1_048_576);
}

#[test]
fn the_closed_batch_is_judged_again() {
    // Manifest order 31k, 85k, 31k, 1, 1, 1 at a target of 65,536: the
    // five sub-target volumes give one output from five. The clean
    // 85k volume shares a row with the first 31k one, so the closure
    // pulls it in: six inputs for three outputs, and the first 31k
    // volume no longer removes a volume. It leaves and the closure no
    // longer reaches the 85k volume; the second 31k volume is then
    // out of proportion with three single rows and waits as well
    let rows: Vec<&[i64]> = vec![&[1, 2], &[2, 3], &[4], &[5], &[6], &[7]];
    let row_ids: Vec<RowIds> = rows.iter().map(|r| RowIds::from(r.to_vec())).collect();
    let ids_of = |id: u64| &row_ids[id as usize - 1];
    let mut planned = vec![
        (1, 31_000, true, false),
        (2, 85_000, false, false),
        (3, 31_000, true, false),
        (4, 1, true, false),
        (5, 1, true, false),
        (6, 1, true, false),
    ];
    let mut base = vec![true, false, true, true, true, true];
    let size_only = vec![true, false, true, true, true, true];
    let mut selected = Vec::new();
    let (held, reduced) = accept_batch(
        &mut planned,
        &mut base,
        &size_only,
        &mut selected,
        4,
        65_536,
        ids_of,
    );
    assert!(!held && !reduced);
    assert_eq!(
        planned.iter().map(|entry| entry.2).collect::<Vec<_>>(),
        vec![false, false, false, true, true, true]
    );
}

#[test]
fn a_member_the_closure_brings_back_counts_in_the_closed_batch() {
    // Manifest order 5k, 40k, 20k, 20k, 1 at a target of 65,536, the
    // 40k volume sharing a row with the 5k one. The base drops the
    // 40k volume (four inputs give one output without it, five give
    // two with it) and the closure brings it back. It then counts as
    // a member of the closed batch: 85,001 rows for two outputs, and
    // one 20k volume leaves for the same reduction of three at
    // 65,001 rows, the closure holding through the 5k volume
    let rows: Vec<&[i64]> = vec![&[1, 2], &[2, 3], &[4], &[5], &[6]];
    let row_ids: Vec<RowIds> = rows.iter().map(|r| RowIds::from(r.to_vec())).collect();
    let ids_of = |id: u64| &row_ids[id as usize - 1];
    let mut planned = vec![
        (1, 5_000, true, false),
        (2, 40_000, true, false),
        (3, 20_000, true, false),
        (4, 20_000, true, false),
        (5, 1, true, false),
    ];
    let mut base = vec![true; 5];
    let mut selected = Vec::new();
    accept_batch(
        &mut planned,
        &mut base,
        &[true; 5],
        &mut selected,
        4,
        65_536,
        ids_of,
    );
    assert_eq!(
        planned.iter().map(|entry| entry.2).collect::<Vec<_>>(),
        vec![true, true, false, true, true]
    );
    assert_eq!(base, vec![true, false, false, true, true]);
}

#[test]
fn a_closed_batch_stays_within_the_recluster_limit() {
    let rows: Vec<&[i64]> = vec![&[1, 2], &[2, 3], &[3, 4]];
    let row_ids: Vec<RowIds> = rows.iter().map(|r| RowIds::from(r.to_vec())).collect();
    let ids_of = |id: u64| &row_ids[id as usize - 1];
    // Two selected around an ordered volume that shares rows with both:
    // the closure would take all three, so the selection drops to one
    let mut planned = batch_of(&rows);
    let mut selected = vec![0, 2];
    let (held, reduced) =
        close_batch_over_overlap(&mut planned, &[false; 3], &mut selected, 2, ids_of);
    assert!(!held && reduced);
    assert_eq!(selected, vec![0]);
    assert_eq!(
        planned.iter().map(|e| e.2).collect::<Vec<_>>(),
        vec![true, false, false]
    );
    // With room for three the closure takes the middle volume
    let mut planned = batch_of(&rows);
    let mut selected = vec![0, 2];
    let (_, reduced) =
        close_batch_over_overlap(&mut planned, &[false; 3], &mut selected, 3, ids_of);
    assert!(!reduced);
    assert!(planned.iter().all(|e| e.2));
    // A lone member closes over nothing: the volumes around it keep
    // their places on either side of its rewrite
    let rows: Vec<&[i64]> = vec![&[1], &[1, 2], &[2, 3], &[3, 4]];
    let row_ids: Vec<RowIds> = rows.iter().map(|r| RowIds::from(r.to_vec())).collect();
    let ids_of = |id: u64| &row_ids[id as usize - 1];
    let mut planned = batch_of(&rows);
    let mut selected = vec![0];
    let (_, reduced) =
        close_batch_over_overlap(&mut planned, &[false; 4], &mut selected, 2, ids_of);
    assert!(!reduced);
    assert_eq!(
        planned.iter().map(|e| e.2).collect::<Vec<_>>(),
        vec![true, false, false, false]
    );
    // Beside distant base work the same selection goes alone and the
    // base work waits for the next cycle
    let mut planned = batch_of(&rows);
    planned[3].2 = true;
    let mut selected = vec![0];
    let (_, reduced) = close_batch_over_overlap(
        &mut planned,
        &[false, false, false, true],
        &mut selected,
        2,
        ids_of,
    );
    assert!(!reduced && selected == vec![0]);
    assert_eq!(
        planned.iter().map(|e| e.2).collect::<Vec<_>>(),
        vec![true, false, false, false]
    );
}

#[test]
fn a_deferred_volume_sharing_a_row_with_the_batch_holds_it() {
    let rows: Vec<&[i64]> = vec![&[1], &[1, 2], &[5], &[5, 6]];
    let row_ids: Vec<RowIds> = rows.iter().map(|r| RowIds::from(r.to_vec())).collect();
    let ids_of = |id: u64| &row_ids[id as usize - 1];
    let mut planned = batch_of(&rows);
    planned[1].3 = true;
    let mut selected = vec![0, 3];
    let (held, reduced) =
        close_batch_over_overlap(&mut planned, &[false; 4], &mut selected, 3, ids_of);
    assert!(held && !reduced);
    assert!(!planned[1].2, "a deferred volume joined the batch");
    assert!(
        planned[2].2,
        "the volume sharing a row with a member was left out"
    );
}

#[test]
fn test_engine_creation() {
    let engine = MVCCEngine::in_memory();
    assert!(!engine.is_open());
}

#[test]
fn a_committed_transaction_and_upsert_end_their_tracking() {
    let db = crate::api::Database::open("memory://committed_tracking_ends").unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, u INTEGER UNIQUE)",
        "BEGIN",
        "INSERT INTO t VALUES (1, 10)",
        "COMMIT",
        "INSERT INTO t VALUES (2, 20) ON CONFLICT (u) DO NOTHING",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let mut tx = db.begin().unwrap();
    tx.execute("INSERT INTO t VALUES (3, 30)", ()).unwrap();
    db.execute("INSERT INTO t VALUES (4, 30)", ()).unwrap();
    assert!(tx.commit().is_err(), "the commit meets key 30");
    drop(tx);
    let operations = db.engine().operations();
    assert!(operations.tracking_txns.lock().is_empty(), "tracked ids");
    assert!(!operations.tracking_any.load(Ordering::Acquire), "flag");
}

#[test]
fn failed_inserts_of_a_transaction_leave_no_keys_entered() {
    let db = crate::api::Database::open("memory://failed_inserts_leave_no_keys").unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER UNIQUE, b INTEGER UNIQUE)",
        "INSERT INTO t VALUES (0, 0, 0)",
        "BEGIN",
    ] {
        db.execute(sql, ()).unwrap();
    }
    for n in 1..=50 {
        let undone = format!("INSERT INTO t VALUES ({n}, {n}, {n}), (-{n}, 0, -{n})");
        assert!(db.execute(&undone, ()).is_err(), "{undone}");
        let half = format!("INSERT INTO t VALUES ({m}, {m}, 0)", m = n + 100);
        assert!(db.execute(&half, ()).is_err(), "{half}");
    }
    let operations = db.engine().operations();
    let entered: usize = (operations.txn_version_stores().read().values())
        .flatten()
        .map(|(_, store)| store.read().entered_keys())
        .sum();
    assert_eq!(entered, 0, "rows entered under a key");
    db.execute("ROLLBACK", ()).unwrap();
}

#[test]
fn an_added_vector_default_holds_finite_components_unless_replayed() {
    let engine = MVCCEngine::in_memory();
    engine.open_engine().unwrap();
    let schema = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .build();
    engine.create_table(schema).unwrap();
    let nan = || (None, Some(Value::vector(vec![f32::NAN, 1.0])), None);
    let live = engine.create_column_with_default("t", "e", DataType::Vector, true, nan(), 2);
    assert!(
        live.unwrap_err().to_string().contains("cannot hold NaN"),
        "a live change refuses it"
    );
    let short = || (None, Some(Value::vector(vec![1.0])), None);
    let live = engine.create_column_with_default("t", "e", DataType::Vector, true, short(), 2);
    assert!(
        live.unwrap_err().to_string().contains("dimension mismatch"),
        "a live change refuses a short default"
    );
    engine.loading_from_disk.store(true, Ordering::Release);
    let replayed = engine.create_column_with_default("t", "e", DataType::Vector, true, nan(), 2);
    let replayed_short =
        engine.create_column_with_default("t", "f", DataType::Vector, true, short(), 2);
    engine.loading_from_disk.store(false, Ordering::Release);
    assert!(replayed.is_ok(), "a replayed change keeps it: {replayed:?}");
    assert!(
        replayed_short.is_ok(),
        "a replayed short default keeps its column: {replayed_short:?}"
    );
    engine.close_engine().unwrap();
}

#[test]
fn column_ddl_only_uses_an_existing_memory_segment_manager() {
    let engine = MVCCEngine::in_memory();
    engine.open_engine().unwrap();
    let schema = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .build();
    engine.create_table(schema).unwrap();
    engine
        .create_column_with_default("t", "v", DataType::Integer, true, (None, None, None), 0)
        .unwrap();
    assert!(engine.segment_managers.read().is_empty());

    let mgr = engine.get_or_create_segment_manager("t");
    let before = mgr.schema_generation();
    engine
        .create_column_with_default("t", "w", DataType::Integer, true, (None, None, None), 0)
        .unwrap();
    assert_eq!(mgr.schema_generation(), before + 2);
    engine.close_engine().unwrap();
}

#[test]
fn test_engine_open_close() {
    let engine = MVCCEngine::in_memory();

    engine.open_engine().unwrap();
    assert!(engine.is_open());

    engine.close_engine().unwrap();
    assert!(!engine.is_open());
}

#[test]
fn test_engine_create_table() {
    let engine = MVCCEngine::in_memory();
    engine.open_engine().unwrap();

    let schema = SchemaBuilder::new("users")
        .column("id", DataType::Integer, false, true)
        .column("name", DataType::Text, true, false)
        .build();

    let created = engine.create_table(schema).unwrap();
    assert_eq!(created.table_name, "users");

    // Table should exist
    assert!(engine.table_exists("users").unwrap());
    assert!(engine.table_exists("USERS").unwrap()); // Case insensitive

    engine.close_engine().unwrap();
}

#[test]
fn test_engine_drop_table() {
    let engine = MVCCEngine::in_memory();
    engine.open_engine().unwrap();

    let schema = SchemaBuilder::new("temp")
        .column("id", DataType::Integer, false, true)
        .build();

    engine.create_table(schema).unwrap();
    assert!(engine.table_exists("temp").unwrap());

    engine.drop_table_internal("temp").unwrap();
    assert!(!engine.table_exists("temp").unwrap());

    engine.close_engine().unwrap();
}

#[test]
fn test_a_rollback_restores_a_table_whose_name_a_new_one_cannot_take() {
    let engine = MVCCEngine::in_memory();
    engine.open_engine().unwrap();

    // Renamed as recovery renames a table a database written before holds
    let name = "a\\b";
    assert!(
        check_path_name(name, 0, "a table name").is_err(),
        "a new table cannot take it"
    );
    let schema = SchemaBuilder::new("ab")
        .column("id", DataType::Integer, false, true)
        .build();
    engine.create_table(schema).unwrap();
    engine.rename_table("ab", name).unwrap();

    let mut txn = engine.begin_transaction().unwrap();
    txn.drop_table(name).unwrap();
    txn.rollback().unwrap();
    assert!(
        engine.table_exists(name).unwrap(),
        "restored by the rollback"
    );

    engine.close_engine().unwrap();
}

#[test]
fn test_engine_duplicate_table_error() {
    let engine = MVCCEngine::in_memory();
    engine.open_engine().unwrap();

    let schema = SchemaBuilder::new("dup")
        .column("id", DataType::Integer, false, true)
        .build();

    engine.create_table(schema.clone()).unwrap();

    let result = engine.create_table(schema);
    assert!(result.is_err());

    engine.close_engine().unwrap();
}

#[test]
fn test_engine_begin_transaction() {
    let engine = MVCCEngine::in_memory();
    engine.open_engine().unwrap();

    let txn = engine.begin_transaction();
    assert!(txn.is_ok());

    let mut txn = txn.unwrap();
    assert!(txn.id() > 0);

    txn.rollback().unwrap();
    engine.close_engine().unwrap();
}

#[test]
fn test_engine_transaction_create_table() {
    let engine = MVCCEngine::in_memory();
    engine.open_engine().unwrap();

    let mut txn = engine.begin_transaction().unwrap();

    // Create table through transaction
    let schema = SchemaBuilder::new("txn_table")
        .column("id", DataType::Integer, false, true)
        .column("value", DataType::Text, true, false)
        .build();

    let table = txn
        .create_table_with_indexes("txn_table", schema, &[])
        .unwrap();
    assert_eq!(table.name(), "txn_table");

    txn.commit().unwrap();
    engine.close_engine().unwrap();
}

#[test]
fn test_engine_transaction_insert_and_select() {
    let engine = MVCCEngine::in_memory();
    engine.open_engine().unwrap();

    // Create table
    let schema = SchemaBuilder::new("data")
        .column("id", DataType::Integer, false, true)
        .column("name", DataType::Text, true, false)
        .build();
    engine.create_table(schema).unwrap();

    // Insert data in transaction
    let mut txn = engine.begin_transaction().unwrap();
    let mut table = txn.get_table("data").unwrap();

    table
        .insert(Row::from_values(vec![
            Value::Integer(1),
            Value::text("Alice"),
        ]))
        .unwrap();

    table
        .insert(Row::from_values(vec![
            Value::Integer(2),
            Value::text("Bob"),
        ]))
        .unwrap();

    // Scan to verify
    let mut scanner = table
        .scan(&[0, 1], None, crate::common::deadline::Deadline::NONE)
        .unwrap();
    let mut count = 0;
    while scanner.next() {
        count += 1;
    }
    assert_eq!(count, 2);

    txn.commit().unwrap();
    engine.close_engine().unwrap();
}

#[test]
fn test_engine_isolation_level() {
    let engine = MVCCEngine::in_memory();
    engine.open_engine().unwrap();

    // Default should be ReadCommitted
    assert_eq!(engine.get_isolation_level(), IsolationLevel::ReadCommitted);

    engine.close_engine().unwrap();
}

#[test]
fn test_engine_get_version_store() {
    let engine = MVCCEngine::in_memory();
    engine.open_engine().unwrap();

    let schema = SchemaBuilder::new("versioned")
        .column("id", DataType::Integer, false, true)
        .build();
    engine.create_table(schema).unwrap();

    let store = engine.get_version_store("versioned");
    assert!(store.is_ok());

    let store = engine.get_version_store("nonexistent");
    assert!(store.is_err());

    engine.close_engine().unwrap();
}

#[test]
fn test_engine_get_table_schema() {
    let engine = MVCCEngine::in_memory();
    engine.open_engine().unwrap();

    let schema = SchemaBuilder::new("test_schema")
        .column("id", DataType::Integer, false, true)
        .column("name", DataType::Text, true, false)
        .build();
    engine.create_table(schema).unwrap();

    let retrieved = engine.get_table_schema("test_schema").unwrap();
    assert_eq!(retrieved.columns.len(), 2);
    assert_eq!(retrieved.columns[0].name, "id");

    // Non-existent table
    assert!(engine.get_table_schema("nonexistent").is_err());

    engine.close_engine().unwrap();
}

#[test]
fn test_engine_transaction_with_isolation_level() {
    let engine = MVCCEngine::in_memory();
    engine.open_engine().unwrap();

    let txn = engine.begin_transaction_with_level(IsolationLevel::SnapshotIsolation);
    assert!(txn.is_ok());

    let mut txn = txn.unwrap();
    txn.rollback().unwrap();

    engine.close_engine().unwrap();
}

#[test]
fn test_engine_create_snapshot() {
    let engine = MVCCEngine::in_memory();
    engine.open_engine().unwrap();

    // Should succeed (no-op for now)
    assert!(engine.create_snapshot().is_ok());

    engine.close_engine().unwrap();
}

#[test]
fn test_restart_merges_snapshot_and_newer_standalone_volume_without_duplicates() {
    fn count_rows(engine: &MVCCEngine, table_name: &str) -> i64 {
        let tx = engine.begin_transaction().unwrap();
        let table = tx.get_table(table_name).unwrap();
        let mut scanner = table
            .scan(&[0], None, crate::common::deadline::Deadline::NONE)
            .unwrap();
        let mut count = 0i64;
        while scanner.next() {
            count += 1;
        }
        count
    }

    fn pseudo_random_payload(seed: i64, chunks: usize) -> String {
        let mut state = seed as u64 ^ 0x9E37_79B9_7F4A_7C15;
        let mut payload = String::with_capacity(chunks * 16);
        for _ in 0..chunks {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            payload.push_str(&format!("{:016x}", state));
        }
        payload
    }

    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("volume_restart_dedupe");
    let db_path_str = db_path.to_string_lossy().to_string();

    let config = Config::with_path(&db_path_str);
    let engine = MVCCEngine::new(config);
    engine.open_engine().unwrap();

    let schema = SchemaBuilder::new("items")
        .column("id", DataType::Integer, false, true)
        .column("note", DataType::Text, false, false)
        .build();
    engine.create_table(schema).unwrap();

    {
        let mut tx = engine.begin_transaction().unwrap();
        let mut table = tx.get_table("items").unwrap();
        for i in 0..100_000i64 {
            table
                .insert(Row::from_values(vec![
                    Value::Integer(i),
                    Value::text(pseudo_random_payload(i, 16)),
                ]))
                .unwrap();
        }
        tx.commit().unwrap();
    }

    // Checkpoint cycle: seals hot rows into frozen volumes and persists manifests.
    engine.force_checkpoint_cycle().unwrap();
    let table_dir =
        crate::storage::volume::manifest::table_dir_named(&db_path.join("volumes"), "items")
            .unwrap();
    assert!(
        !crate::storage::volume::io::list_volumes(&table_dir).is_empty(),
        "expected sealed standalone volume after checkpoint cycle"
    );

    // Verify manifest was persisted with checkpoint_lsn
    let manifest_path = table_dir.join("manifest.bin");
    assert!(
        manifest_path.exists(),
        "expected manifest.bin after checkpoint cycle"
    );

    engine.close_engine().unwrap();

    let reopen_config = Config::with_path(&db_path_str);
    let reopened = MVCCEngine::new(reopen_config);
    reopened.open_engine().unwrap();
    assert_eq!(count_rows(&reopened, "items"), 100_000);
    reopened.close_engine().unwrap();
}

#[test]
fn test_btree_index_on_volume_backed_table_covers_hot_rows_only() {
    // In the new architecture, hot indexes only cover hot rows.
    // Cold data is accessed via segment zone maps, binary search, and dictionary filters.
    let engine = MVCCEngine::in_memory();
    engine.open_engine().unwrap();

    let schema = SchemaBuilder::new("items")
        .column("id", DataType::Integer, false, true)
        .column("age", DataType::Integer, false, false)
        .build();
    engine.create_table(schema.clone()).unwrap();

    let mut builder = crate::storage::volume::writer::VolumeBuilder::new(&schema);
    builder.add_row(
        1,
        &Row::from_values(vec![Value::Integer(1), Value::Integer(30)]),
    );
    builder.add_row(
        2,
        &Row::from_values(vec![Value::Integer(2), Value::Integer(45)]),
    );
    engine
        .register_volume("items", Arc::new(builder.finish().unwrap()))
        .unwrap();

    let tx = engine.begin_transaction().unwrap();
    let table = tx.get_table("items").unwrap();
    table
        .create_index("idx_items_age", &["age"], false)
        .unwrap();

    // Hot index should be empty (no hot rows)
    let index = table
        .get_index_on_column("age")
        .expect("btree index should exist");
    let row_ids = index.get_row_ids_equal(&[Value::Integer(30)]);
    assert!(
        row_ids.is_empty(),
        "hot index should not contain volume rows"
    );

    // But full table scan should still find volume rows
    let rows = table.collect_all_rows(None).unwrap();
    assert_eq!(rows.len(), 2, "scan should merge volume + hot rows");

    engine.close_engine().unwrap();
}

#[test]
fn test_unique_index_rejects_duplicate_cold_data() {
    // CREATE UNIQUE INDEX must validate cold volume data for duplicates.
    // If cold data already has duplicate values, the unique index must be rejected.
    let engine = MVCCEngine::in_memory();
    engine.open_engine().unwrap();

    let schema = SchemaBuilder::new("items")
        .column("id", DataType::Integer, false, true)
        .column("dup", DataType::Text, false, false)
        .build();
    engine.create_table(schema.clone()).unwrap();

    let mut builder = crate::storage::volume::writer::VolumeBuilder::new(&schema);
    builder.add_row(
        1,
        &Row::from_values(vec![Value::Integer(1), Value::text("dup")]),
    );
    builder.add_row(
        2,
        &Row::from_values(vec![Value::Integer(2), Value::text("dup")]),
    );
    engine
        .register_volume("items", Arc::new(builder.finish().unwrap()))
        .unwrap();

    let tx = engine.begin_transaction().unwrap();
    let table = tx.get_table("items").unwrap();
    let result = table.create_index("idx_dup_unique", &["dup"], true);
    assert!(
        result.is_err(),
        "unique index creation should fail when cold data has duplicates"
    );
    assert!(result
        .unwrap_err()
        .to_string()
        .contains("unique constraint"));

    engine.close_engine().unwrap();
}

#[test]
fn test_unique_index_succeeds_on_distinct_cold_data() {
    // CREATE UNIQUE INDEX should succeed when cold data has no duplicates.
    let engine = MVCCEngine::in_memory();
    engine.open_engine().unwrap();

    let schema = SchemaBuilder::new("items")
        .column("id", DataType::Integer, false, true)
        .column("name", DataType::Text, false, false)
        .build();
    engine.create_table(schema.clone()).unwrap();

    let mut builder = crate::storage::volume::writer::VolumeBuilder::new(&schema);
    builder.add_row(
        1,
        &Row::from_values(vec![Value::Integer(1), Value::text("alice")]),
    );
    builder.add_row(
        2,
        &Row::from_values(vec![Value::Integer(2), Value::text("bob")]),
    );
    engine
        .register_volume("items", Arc::new(builder.finish().unwrap()))
        .unwrap();

    let tx = engine.begin_transaction().unwrap();
    let table = tx.get_table("items").unwrap();
    let result = table.create_index("idx_name_unique", &["name"], true);
    assert!(
        result.is_ok(),
        "unique index creation should succeed when cold data is distinct"
    );

    engine.close_engine().unwrap();
}

#[test]
fn test_hnsw_index_on_volume_backed_table_populates_cold() {
    // HNSW indexes must include cold data because vector similarity search
    // cannot fall back to zone maps like B-tree/Hash indexes can.
    let engine = MVCCEngine::in_memory();
    engine.open_engine().unwrap();

    let schema = SchemaBuilder::new("items")
        .column("id", DataType::Integer, false, true)
        .column("embedding", DataType::Vector, false, false)
        .set_last_vector_dimensions(2)
        .build();
    engine.create_table(schema.clone()).unwrap();

    let mut builder = crate::storage::volume::writer::VolumeBuilder::new(&schema);
    builder.add_row(
        1,
        &Row::from_values(vec![Value::Integer(1), Value::vector(vec![1.0, 0.0])]),
    );
    engine
        .register_volume("items", Arc::new(builder.finish().unwrap()))
        .unwrap();

    let tx = engine.begin_transaction().unwrap();
    let table = tx.get_table("items").unwrap();
    table
        .create_index_with_type(
            "idx_embedding",
            &["embedding"],
            false,
            Some(IndexType::Hnsw),
        )
        .unwrap();

    // HNSW index should include cold data after creation
    let index = table
        .get_index_on_column("embedding")
        .expect("hnsw index should exist");
    let results = index
        .search_nearest(&Value::vector(vec![1.0, 0.0]), 1, 32)
        .unwrap_or_default();
    assert_eq!(
        results.len(),
        1,
        "HNSW index should include cold volume rows"
    );

    // Full table scan also returns volume data
    let rows = table.collect_all_rows(None).unwrap();
    assert_eq!(rows.len(), 1, "scan should find volume rows");

    engine.close_engine().unwrap();
}

#[test]
fn test_engine_list_table_indexes() {
    let engine = MVCCEngine::in_memory();
    engine.open_engine().unwrap();

    let schema = SchemaBuilder::new("indexed")
        .column("id", DataType::Integer, false, true)
        .build();
    engine.create_table(schema).unwrap();

    // Should return empty map (no indexes yet)
    let indexes = engine.list_table_indexes("indexed").unwrap();
    assert!(indexes.is_empty());

    engine.close_engine().unwrap();
}

#[test]
fn test_cross_transaction_visibility() {
    // This test simulates the executor pattern: INSERT in one transaction, SELECT in another
    let engine = MVCCEngine::in_memory();
    engine.open_engine().unwrap();

    // Create table
    let schema = SchemaBuilder::new("test_xact")
        .column("id", DataType::Integer, false, true)
        .column("name", DataType::Text, true, false)
        .build();
    engine.create_table(schema).unwrap();

    // Transaction 1: INSERT
    {
        let mut tx1 = engine.begin_transaction().unwrap();

        let mut table = tx1.get_table("test_xact").unwrap();
        table
            .insert(Row::from_values(vec![
                Value::Integer(1),
                Value::text("Alice"),
            ]))
            .unwrap();

        // Just commit the transaction - it commits all tables via commit_all_tables()
        tx1.commit().unwrap();
    }

    // Transaction 2: SELECT (different transaction)
    {
        let tx2 = engine.begin_transaction().unwrap();
        let table = tx2.get_table("test_xact").unwrap();
        let mut scanner = table
            .scan(&[0, 1], None, crate::common::deadline::Deadline::NONE)
            .unwrap();

        let mut count = 0;
        while scanner.next() {
            count += 1;
        }
        // Should see the committed row from tx1
        assert_eq!(
            count, 1,
            "Transaction 2 should see 1 row committed by Transaction 1"
        );
    }

    engine.close_engine().unwrap();
}

// =========================================================================
// Cleanup Mechanism Tests
// =========================================================================

use crate::storage::CleanupConfig;
use std::time::Duration;

#[test]
fn test_cleanup_config_disabled() {
    let config = Config::in_memory().with_cleanup(CleanupConfig::disabled());
    let engine = MVCCEngine::new(config);
    engine.open_engine().unwrap();
    let engine = Arc::new(engine);

    // start_cleanup should be a no-op when disabled
    engine.start_cleanup();

    // Verify no cleanup handle was set
    let handle = engine.cleanup_handle.lock();
    assert!(
        handle.is_none(),
        "Cleanup handle should be None when disabled"
    );
    drop(handle);

    engine.close_engine().unwrap();
}

#[test]
fn test_cleanup_config_custom_settings() {
    let config = Config::in_memory().with_cleanup(
        CleanupConfig::default()
            .with_interval_secs(30)
            .with_deleted_row_retention_secs(120)
            .with_transaction_retention_secs(600),
    );

    assert_eq!(config.cleanup.interval_secs, 30);
    assert_eq!(config.cleanup.deleted_row_retention_secs, 120);
    assert_eq!(config.cleanup.transaction_retention_secs, 600);
    assert!(config.cleanup.enabled);
}

#[test]
fn test_cleanup_old_transactions_read_committed() {
    // In READ COMMITTED mode (default), transactions cannot be cleaned
    // because visibility depends on their presence in the registry
    let config = Config::in_memory().with_cleanup(CleanupConfig::disabled());
    let engine = MVCCEngine::new(config);
    engine.open_engine().unwrap();

    // Create and commit multiple transactions
    for _ in 0..10 {
        let mut txn = engine.begin_transaction().unwrap();
        txn.commit().unwrap();
    }

    // In READ COMMITTED mode, cleanup returns 0 (by design)
    let cleaned = engine.cleanup_old_transactions(Duration::from_secs(0));
    assert_eq!(
        cleaned, 0,
        "READ COMMITTED mode should not clean transactions"
    );

    engine.close_engine().unwrap();
}

#[test]
fn test_cleanup_old_transactions_snapshot_isolation() {
    use crate::core::IsolationLevel;

    // In SNAPSHOT ISOLATION mode, old transactions can be cleaned
    let config = Config::in_memory().with_cleanup(CleanupConfig::disabled());
    let engine = MVCCEngine::new(config);
    engine.open_engine().unwrap();

    // Set isolation level to Snapshot Isolation
    engine
        .registry
        .set_global_isolation_level(IsolationLevel::SnapshotIsolation);

    // Create and commit multiple transactions
    for _ in 0..10 {
        let mut txn = engine.begin_transaction().unwrap();
        txn.commit().unwrap();
    }

    // Wait a tiny bit for transactions to be "old"
    std::thread::sleep(Duration::from_millis(10));

    // Cleanup with 0 retention should clean all committed transactions
    let cleaned = engine.cleanup_old_transactions(Duration::from_secs(0));
    assert!(
        cleaned > 0,
        "SNAPSHOT mode should clean up old committed transactions"
    );

    engine.close_engine().unwrap();
}

#[test]
fn test_start_and_stop_cleanup() {
    let config = Config::in_memory().with_cleanup(
        CleanupConfig::default()
            .with_interval_secs(60) // Long interval so it doesn't run during test
            .with_deleted_row_retention_secs(0),
    );
    let engine = MVCCEngine::new(config);
    engine.open_engine().unwrap();
    let engine = Arc::new(engine);

    // Start cleanup
    engine.start_cleanup();

    // Verify cleanup handle was set
    {
        let handle = engine.cleanup_handle.lock();
        assert!(
            handle.is_some(),
            "Cleanup handle should be set after start_cleanup"
        );
    }

    // Close engine should stop cleanup
    engine.close_engine().unwrap();

    // Verify cleanup handle was cleared
    {
        let handle = engine.cleanup_handle.lock();
        assert!(
            handle.is_none(),
            "Cleanup handle should be cleared after close"
        );
    }
}

#[test]
fn test_scheduled_cleanup_runs() {
    let config = Config::in_memory().with_cleanup(
        CleanupConfig::default()
            .with_interval_secs(1) // 1 second interval
            .with_deleted_row_retention_secs(0), // Immediate cleanup
    );
    let engine = MVCCEngine::new(config);
    engine.open_engine().unwrap();

    // Create table
    let schema = SchemaBuilder::new("cleanup_test")
        .column("id", DataType::Integer, false, true)
        .build();
    engine.create_table(schema).unwrap();

    // Insert rows
    {
        let mut tx = engine.begin_transaction().unwrap();
        let mut table = tx.get_table("cleanup_test").unwrap();
        for i in 1..=20 {
            table
                .insert(Row::from_values(vec![Value::Integer(i)]))
                .unwrap();
        }
        tx.commit().unwrap();
    }

    // Delete all rows using DELETE with no WHERE clause
    {
        let mut tx = engine.begin_transaction().unwrap();
        let mut table = tx.get_table("cleanup_test").unwrap();
        table
            .delete(
                crate::storage::traits::ScanAccess::Seq,
                None,
                crate::common::deadline::Deadline::NONE,
            )
            .unwrap();
        tx.commit().unwrap();
    }

    // Wrap in Arc for start_cleanup
    let engine = Arc::new(engine);

    // Start cleanup
    engine.start_cleanup();

    // Wait for scheduled cleanup to run
    std::thread::sleep(Duration::from_millis(1500));

    // Verify rows are cleaned
    {
        let tx = engine.begin_transaction().unwrap();
        let table = tx.get_table("cleanup_test").unwrap();
        let mut scanner = table
            .scan(&[0], None, crate::common::deadline::Deadline::NONE)
            .unwrap();
        let mut count = 0;
        while scanner.next() {
            count += 1;
        }
        assert_eq!(
            count, 0,
            "All deleted rows should be cleaned by scheduled cleanup"
        );
    }

    engine.close_engine().unwrap();
}

#[test]
fn a_backup_converted_to_a_volume_gives_a_row_from_before_a_column_its_default() {
    use crate::storage::mvcc::snapshot::{SnapshotReader, SnapshotWriter};
    let dir = tempfile::tempdir().unwrap();
    let convert = |name: &str, default: &str| {
        let mut schema = SchemaBuilder::new("t")
            .column("id", DataType::Integer, false, true)
            .column("ts", DataType::Timestamp, true, false)
            .build();
        schema.columns[1].default_expr = Some(default.to_string());
        let path = dir.path().join(name).join("snapshot-1.bin");
        let mut snapshot = SnapshotWriter::new(&path).unwrap();
        snapshot.write_schema(&schema).unwrap();
        let row = Row::from_values(vec![Value::Integer(1)]);
        let version = crate::storage::mvcc::version_store::RowVersion::new(1, row);
        snapshot.append_row(1, &version).unwrap();
        snapshot.finalize().unwrap();
        drop(snapshot);
        fill_schema_defaults(&mut schema);
        let vol_path = path.with_extension("vol");
        let converted = SnapshotReader::open(&path)
            .and_then(|reader| convert_backup_snapshot(reader, &schema, &vol_path));
        (converted, vol_path.exists())
    };

    let (converted, written) = convert("stored", "'2024-01-01 00:00:00'");
    let day = chrono::DateTime::from_timestamp(1_704_067_200, 0).unwrap();
    let volume = converted.unwrap();
    assert_eq!(
        volume.get_row(0).unwrap().get(1),
        Some(&Value::Timestamp(day))
    );
    assert!(written);

    let (converted, written) = convert("refused", "'2254-01-01 00:00:00.000000001'");
    assert!(
        matches!(&converted, Err(e) if e.to_string().contains("holds no value of its own")),
        "{:?}",
        converted.map(|volume| volume.meta.row_count)
    );
    assert!(!written, "a refused conversion leaves its file");
}

#[test]
fn a_large_backup_with_a_time_no_table_stores_leaves_the_live_rows() {
    use crate::storage::mvcc::snapshot::SnapshotWriter;
    use crate::storage::mvcc::version_store::RowVersion;
    let dir = tempfile::tempdir().unwrap();
    let config = Config::with_path(dir.path().join("db").to_string_lossy().as_ref());
    let schema = SchemaBuilder::new("t")
        .column("id", DataType::Integer, false, true)
        .column("ts", DataType::Timestamp, true, false)
        .column("note", DataType::Text, true, false)
        .build();
    let row = |id: i64, ts: chrono::DateTime<chrono::Utc>, note: String| {
        Row::from_values(vec![
            Value::Integer(id),
            Value::Timestamp(ts),
            Value::text(note),
        ])
    };
    let day = chrono::DateTime::from_timestamp(1_717_200_000, 0).unwrap();
    let ids = |engine: &MVCCEngine| {
        let tx = engine.begin_transaction().unwrap();
        let table = tx.get_table("t").unwrap();
        let none = crate::common::deadline::Deadline::NONE;
        let mut scanner = table.scan(&[0], None, none).unwrap();
        let mut ids = Vec::new();
        while scanner.next() {
            ids.push(scanner.row().get(0).cloned());
        }
        ids
    };
    let engine = MVCCEngine::new(config.clone());
    engine.open_engine().unwrap();
    engine.create_table(schema.clone()).unwrap();
    let mut tx = engine.begin_transaction().unwrap();
    tx.get_table("t")
        .unwrap()
        .insert(row(9, day, "live".into()))
        .unwrap();
    tx.commit().unwrap();

    // Rows 100 to 119 of text no compression shortens take the backup
    // past 16 MiB, and row 120 holds `last`
    let backup_at = |name: &str, last: chrono::DateTime<chrono::Utc>| {
        let backup = dir.path().join("db/snapshots/t").join(name);
        let mut snapshot = SnapshotWriter::new(&backup).unwrap();
        snapshot.write_schema(&schema).unwrap();
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        for id in 100..120 {
            let note = (0..1 << 20)
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    char::from(b'a' + (seed % 26) as u8)
                })
                .collect();
            let version = RowVersion::new(1, row(id, day, note));
            snapshot.append_row(id, &version).unwrap();
        }
        let version = RowVersion::new(1, row(120, last, String::new()));
        snapshot.append_row(120, &version).unwrap();
        snapshot.finalize().unwrap();
        drop(snapshot);
        let size = std::fs::metadata(&backup).unwrap().len();
        assert!(
            size > 16 << 20,
            "{size} bytes restore as rows, not a volume"
        );
        backup
    };
    let backup_names = || {
        let listed = std::fs::read_dir(dir.path().join("db/snapshots/t")).unwrap();
        let mut names: Vec<String> = listed
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    };
    let last = chrono::DateTime::from_timestamp_nanos(i64::MAX);
    let backup = backup_at("snapshot-20240101-000000.000.bin", last);

    let restored = engine.restore_from_snapshot(None);
    assert!(
        matches!(&restored, Err(e) if e.to_string().contains("row 120")
                && e.to_string().contains("take a new backup")),
        "{restored:?}"
    );
    let live = vec![Some(Value::Integer(9))];
    assert_eq!(ids(&engine), live);
    let first = "snapshot-20240101-000000.000.bin";
    assert_eq!(
        backup_names(),
        [first],
        "a file of the refused restore stayed"
    );
    assert!(backup.exists());
    engine.close_engine().unwrap();
    drop(engine);
    let engine = MVCCEngine::new(config);
    engine.open_engine().unwrap();
    assert_eq!(ids(&engine), live, "reopened");

    // A time this build stores outside the window restores, and the
    // volume converted for it leaves nothing an older build would read
    let second = "snapshot-20240102-000000.000.bin";
    let far = chrono::DateTime::from_timestamp(9_000_000_000, 0).unwrap();
    backup_at(second, far);
    engine.restore_from_snapshot(None).unwrap();
    let restored: Vec<_> = (100..=120).map(|id| Some(Value::Integer(id))).collect();
    assert_eq!(ids(&engine), restored);
    assert_eq!(
        backup_names(),
        [first, second],
        "the converted volume stayed"
    );
    engine.close_engine().unwrap();
}
