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

//! An equality on a column with a non-unique index of its own reads a
//! table with sealed rows by the volumes' side files and the hot index, and
//! answers as the plan does. The answers are recorded; each was confirmed by
//! the same statement read inside a transaction, which the key read leaves
//! to the plan

use stoolap::{Database, Value};

const BY_G: &str = "SELECT id FROM s WHERE g = $1";

/// Rows 1 to 2000 with g = id % 200, t = 't' || g and f = g * 0.5, indexed
/// on each, sealed into one volume
fn sealed(dir: &tempfile::TempDir) -> Database {
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=3600&compact_threshold=1000",
        dir.path().display()
    ))
    .unwrap();
    for sql in [
        "CREATE TABLE s (id INTEGER PRIMARY KEY, g INTEGER, t TEXT, f FLOAT)",
        "CREATE INDEX s_g ON s(g)",
        "CREATE INDEX s_t ON s(t)",
        "CREATE INDEX s_f ON s(f)",
        "INSERT INTO s SELECT value, value % 200, 't' || CAST(value % 200 AS TEXT), \
         (value % 200) * 0.5 FROM generate_series(1, 2000)",
        "PRAGMA CHECKPOINT",
    ] {
        db.execute(sql, ()).unwrap();
    }
    assert_eq!(db.engine().volume_stats().len(), 1, "the rows are sealed");
    db
}

/// The ids of key `g` as the table was filled
fn filled(g: i64) -> Vec<i64> {
    (1..=2000).filter(|id| id % 200 == g).collect()
}

fn ids(db: &Database, sql: &str, param: impl Into<Value>) -> Vec<i64> {
    let mut ids: Vec<i64> = db
        .query(sql, (param.into(),))
        .unwrap()
        .map(|row| row.unwrap().get::<i64>(0).unwrap())
        .collect();
    ids.sort_unstable();
    ids
}

/// `ids` of a statement run twice, so the second runs the plan the first
/// made, and whether the key read answered it
fn keyed(db: &Database, sql: &str, param: impl Into<Value>) -> (Vec<i64>, bool) {
    let param = param.into();
    ids(db, sql, param.clone());
    #[cfg(feature = "test-failpoints")]
    stoolap::test_failpoints::take_read_paths();
    let found = ids(db, sql, param);
    #[cfg(feature = "test-failpoints")]
    let keyed = stoolap::test_failpoints::take_read_paths().contains(&"exec.index_get");
    #[cfg(not(feature = "test-failpoints"))]
    let keyed = true;
    (found, keyed)
}

/// `ids` read inside a transaction, which the key read leaves to the plan
fn planned(db: &Database, sql: &str, param: impl Into<Value>) -> Vec<i64> {
    db.execute("BEGIN", ()).unwrap();
    let found = ids(db, sql, param);
    db.execute("ROLLBACK", ()).unwrap();
    found
}

#[test]
fn sealed_and_hot_rows_are_read_by_the_key() {
    let _serial = crate::serial();
    let dir = tempfile::tempdir().unwrap();
    let db = sealed(&dir);
    assert_eq!(keyed(&db, BY_G, 7), (filled(7), true));
    assert_eq!(keyed(&db, BY_G, 1000), (vec![], true));
    // Rows beside the volume, hot
    db.execute(
        "INSERT INTO s VALUES (2001, 7, 't7', 3.5), (2002, 8, 't8', 4.0)",
        (),
    )
    .unwrap();
    let mut both = filled(7);
    both.push(2001);
    assert_eq!(keyed(&db, BY_G, 7), (both.clone(), true));
    assert_eq!(planned(&db, BY_G, 7), both);
    // The WHERE's other conjuncts still hold
    let sql = "SELECT id FROM s WHERE g = $1 AND id > 1000";
    assert_eq!(
        keyed(&db, sql, 7),
        (vec![1007, 1207, 1407, 1607, 1807, 2001], true)
    );
}

#[test]
fn a_sealed_row_updated_or_deleted_leaves_its_key() {
    let _serial = crate::serial();
    let dir = tempfile::tempdir().unwrap();
    let db = sealed(&dir);
    // The volume keeps the old copies, under the old key
    db.execute("UPDATE s SET g = 999 WHERE id = 207", ())
        .unwrap();
    db.execute("DELETE FROM s WHERE id = 407", ()).unwrap();
    let left = vec![7, 607, 807, 1007, 1207, 1407, 1607, 1807];
    assert_eq!(keyed(&db, BY_G, 7), (left.clone(), true));
    assert_eq!(planned(&db, BY_G, 7), left);
    assert_eq!(keyed(&db, BY_G, 999), (vec![207], true));
    // Sealed again, the new copy is in a second volume
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    assert_eq!(keyed(&db, BY_G, 7), (left, true));
    assert_eq!(keyed(&db, BY_G, 999), (vec![207], true));
}

#[test]
fn an_open_transaction_s_writes_are_its_own() {
    let _serial = crate::serial();
    let dir = tempfile::tempdir().unwrap();
    let db = sealed(&dir);
    let other = db.clone();
    let mut tx = other.begin().unwrap();
    tx.execute("DELETE FROM s WHERE id = 607", ()).unwrap();
    tx.execute("UPDATE s SET g = 5 WHERE id = 807", ()).unwrap();
    tx.execute("INSERT INTO s VALUES (3000, 7, 't7', 3.5)", ())
        .unwrap();
    // Not committed: the key read sees none of them
    assert_eq!(keyed(&db, BY_G, 7), (filled(7), true));
    // The transaction reads its own, by the plan
    let mut own: Vec<i64> = tx
        .query(BY_G, (7,))
        .unwrap()
        .map(|row| row.unwrap().get::<i64>(0).unwrap())
        .collect();
    own.sort_unstable();
    let mut expected: Vec<i64> = filled(7)
        .into_iter()
        .filter(|id| ![607, 807].contains(id))
        .collect();
    expected.push(3000);
    assert_eq!(own, expected);
    tx.commit().unwrap();
    assert_eq!(keyed(&db, BY_G, 7), (expected.clone(), true));
    assert_eq!(planned(&db, BY_G, 7), expected);
}

#[test]
fn a_snapshot_or_a_past_point_is_read_by_the_plan() {
    let _serial = crate::serial();
    let dir = tempfile::tempdir().unwrap();
    let db = sealed(&dir);
    let at: String = db.query_one("SELECT CAST(NOW() AS TEXT)", ()).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(20));
    db.execute("UPDATE s SET g = 999 WHERE id = 207", ())
        .unwrap();
    let past = format!("SELECT id FROM s AS OF TIMESTAMP '{at}' WHERE g = $1");
    let (found, by_key) = keyed(&db, &past, 7);
    assert_eq!(found, planned(&db, &past, 7));
    #[cfg(feature = "test-failpoints")]
    assert!(!by_key, "a past point is the plan's");
    let _ = by_key;
    // A snapshot taken before a commit keeps its rows after it
    db.set_default_isolation_level(stoolap::IsolationLevel::SnapshotIsolation)
        .unwrap();
    let mut tx = db.begin().unwrap();
    let before: Vec<i64> = tx
        .query(BY_G, (7,))
        .unwrap()
        .map(|row| row.unwrap().get::<i64>(0).unwrap())
        .collect();
    let other = db.clone();
    other.execute("DELETE FROM s WHERE id = 407", ()).unwrap();
    other.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let mut after: Vec<i64> = tx
        .query(BY_G, (7,))
        .unwrap()
        .map(|row| row.unwrap().get::<i64>(0).unwrap())
        .collect();
    after.sort_unstable();
    tx.commit().unwrap();
    let mut before = before;
    before.sort_unstable();
    assert_eq!(after, before, "the snapshot's rows");
    let (found, by_key) = keyed(&db, BY_G, 7);
    assert_eq!(found, vec![7, 607, 807, 1007, 1207, 1407, 1607, 1807]);
    #[cfg(feature = "test-failpoints")]
    assert!(!by_key, "the key read reads read committed alone");
    let _ = by_key;
}

#[test]
fn an_index_made_after_the_seal_is_read_once_its_side_files_are_built() {
    let _serial = crate::serial();
    let dir = tempfile::tempdir().unwrap();
    let db = sealed(&dir);
    db.execute("CREATE INDEX s_tf ON s(t, f)", ()).unwrap();
    db.execute("DROP INDEX s_g ON s", ()).unwrap();
    db.execute("CREATE INDEX s_g2 ON s(g)", ()).unwrap();
    // The volume has no side file for the new index: the plan reads it
    let (found, by_key) = keyed(&db, BY_G, 7);
    assert_eq!(found, filled(7));
    #[cfg(feature = "test-failpoints")]
    assert!(!by_key, "a volume without a side file is the plan's");
    let _ = by_key;
    // A pass beside another's build, here or in another test, leaves the
    // volume for the next
    let left = || {
        let mut report = db.query("PRAGMA INDEX_BACKFILL", ()).unwrap();
        report.next().unwrap().unwrap().get::<i64>(5).unwrap()
    };
    let mut passes = 0;
    while left() > 0 {
        passes += 1;
        assert!(passes < 500, "the volume's side file was never built");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(keyed(&db, BY_G, 7), (filled(7), true));
}

#[test]
fn a_row_updated_in_its_key_is_read_once() {
    let _serial = crate::serial();
    let dir = tempfile::tempdir().unwrap();
    let db = sealed(&dir);
    // New copies sealed beside the old ones, both under their keys; the key
    // 7 holds one of the forty, 207
    db.execute("UPDATE s SET t = 'moved' WHERE id BETWEEN 201 AND 240", ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    assert_eq!(db.engine().volume_stats().len(), 2);
    assert_eq!(keyed(&db, BY_G, 7), (filled(7), true));
    // The new copy is the one read
    let sql = "SELECT id FROM s WHERE g = $1 AND t || '' = 'moved'";
    assert_eq!(keyed(&db, sql, 7), (vec![207], true));
}

#[test]
fn a_key_holding_more_rows_than_the_read_takes_is_left_to_the_plan() {
    let _serial = crate::serial();
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=3600&compact_threshold=1000",
        dir.path().display()
    ))
    .unwrap();
    // Key 1 holds 256 rows, the most the read takes, key 2 holds 257; each
    // under one row in twenty, so the side file answers
    for sql in [
        "CREATE TABLE c (id INTEGER PRIMARY KEY, k INTEGER)",
        "CREATE INDEX c_k ON c(k)",
        "INSERT INTO c SELECT value, CASE WHEN value <= 256 THEN 1 \
         WHEN value <= 513 THEN 2 ELSE value END FROM generate_series(1, 6000)",
        "PRAGMA CHECKPOINT",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let sql = "SELECT id FROM c WHERE k = $1";
    assert_eq!(keyed(&db, sql, 1), ((1..=256).collect(), true));
    let (found, by_key) = keyed(&db, sql, 2);
    assert_eq!(found, (257..=513).collect::<Vec<_>>());
    #[cfg(feature = "test-failpoints")]
    assert!(!by_key, "a key over the cap is the plan's");
    let _ = by_key;
}

#[test]
fn a_value_of_another_type_answers_as_sql_equality_does() {
    let _serial = crate::serial();
    let dir = tempfile::tempdir().unwrap();
    let db = sealed(&dir);
    // Recorded answers, each the plan's too
    let cases: [(&str, Value, Vec<i64>); 10] = [
        (BY_G, Value::Float(7.0), filled(7)),
        (BY_G, Value::Float(7.5), vec![]),
        (BY_G, Value::text("7"), filled(7)),
        (BY_G, Value::text("x"), vec![]),
        (
            "SELECT id FROM s WHERE t = $1",
            Value::text("t7"),
            filled(7),
        ),
        ("SELECT id FROM s WHERE t = $1", Value::Integer(7), vec![]),
        (
            "SELECT id FROM s WHERE f = $1",
            Value::Float(3.5),
            filled(7),
        ),
        (
            "SELECT id FROM s WHERE f = $1",
            Value::Integer(4),
            filled(8),
        ),
        (
            "SELECT id FROM s WHERE f = $1",
            Value::Float(0.0),
            filled(0),
        ),
        (
            "SELECT id FROM s WHERE f = $1",
            Value::Float(-0.0),
            filled(0),
        ),
    ];
    for (sql, param, expected) in cases {
        let what = format!("{sql} {param:?}");
        assert_eq!(keyed(&db, sql, param.clone()).0, expected, "{what}");
        assert_eq!(planned(&db, sql, param), expected, "plan: {what}");
    }
    assert_eq!(keyed(&db, BY_G, Value::null_unknown()).0, Vec::<i64>::new());
}

#[test]
fn a_column_added_after_the_seal_reads_its_default() {
    let _serial = crate::serial();
    let dir = tempfile::tempdir().unwrap();
    let db = sealed(&dir);
    let sql = "SELECT id, d FROM s WHERE g = $1";
    db.execute("ALTER TABLE s ADD COLUMN d INTEGER DEFAULT 42", ())
        .unwrap();
    db.execute("INSERT INTO s VALUES (2001, 7, 't7', 3.5, 1)", ())
        .unwrap();
    for _ in 0..2 {
        let mut found: Vec<(i64, i64)> = db
            .query(sql, (7,))
            .unwrap()
            .map(|row| {
                let row = row.unwrap();
                (row.get::<i64>(0).unwrap(), row.get::<i64>(1).unwrap())
            })
            .collect();
        found.sort_unstable();
        let mut expected: Vec<(i64, i64)> = filled(7).into_iter().map(|id| (id, 42)).collect();
        expected.push((2001, 1));
        assert_eq!(found, expected);
    }
    assert!(keyed(&db, sql, 7).1, "the key read answers");
}

#[test]
fn a_row_that_left_the_key_is_not_asked_the_where() {
    let _serial = crate::serial();
    let dir = tempfile::tempdir().unwrap();
    let db = sealed(&dir);
    // The volume keeps 207 under the key 7; its new copy overflows the sum
    for sql in [
        "ALTER TABLE s ADD COLUMN n INTEGER DEFAULT 0",
        "UPDATE s SET g = 8, n = 1 WHERE id = 207",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let sql = "SELECT id FROM s WHERE 9223372036854775807 + n > 0 AND g = $1";
    let left: Vec<i64> = filled(7).into_iter().filter(|id| *id != 207).collect();
    assert_eq!(keyed(&db, sql, 7), (left.clone(), true));
    assert_eq!(planned(&db, sql, 7), left);
}

#[cfg(feature = "test-failpoints")]
mod windows {
    use super::*;
    use std::sync::mpsc;
    use std::time::Duration;
    use stoolap::test_failpoints::{
        after_index_get_ids_taken, after_index_get_manager_taken, FailpointGuard,
    };

    /// Rows 2001 to 2040 filled as the sealed ones are: the key 7 holds one
    /// of them, 2007, under the share of a volume a side file answers
    const MORE: &str = "INSERT INTO s SELECT value, value % 200, \
                        't' || CAST(value % 200 AS TEXT), (value % 200) * 0.5 \
                        FROM generate_series(2001, 2040)";

    #[test]
    fn a_volume_without_a_side_file_leaves_the_read_to_the_plan_before_any_page_is_read() {
        use stoolap::test_failpoints::equality_probe_readers;
        let _serial = crate::serial();
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(&format!(
            "file://{}?checkpoint_interval=3600&compact_threshold=1000",
            dir.path().display()
        ))
        .unwrap();
        // The older volume sealed before the index, the newer one after it
        for sql in [
            "CREATE TABLE s (id INTEGER PRIMARY KEY, g INTEGER)",
            "INSERT INTO s SELECT value, value % 200 FROM generate_series(1, 2000)",
            "PRAGMA CHECKPOINT",
            "CREATE INDEX s_g ON s(g)",
            "INSERT INTO s SELECT value, value % 200 FROM generate_series(2001, 4000)",
            "PRAGMA CHECKPOINT",
        ] {
            db.execute(sql, ()).unwrap();
        }
        assert_eq!(db.engine().volume_stats().len(), 2);
        let expected: Vec<i64> = (1..=4000).filter(|id| id % 200 == 7).collect();
        ids(&db, BY_G, 7);
        let readers = equality_probe_readers();
        assert_eq!(keyed(&db, BY_G, 7), (expected, false));
        assert_eq!(
            equality_probe_readers(),
            readers,
            "the newer volume's side file was not read"
        );
    }

    #[test]
    fn a_commit_moving_a_sealed_row_between_the_ids_and_the_rows_is_not_read_half_done() {
        let _guard = FailpointGuard::new();
        let _serial = crate::serial();
        let dir = tempfile::tempdir().unwrap();
        let db = sealed(&dir);
        assert_eq!(keyed(&db, BY_G, 7), (filled(7), true));
        let writer = db.clone();
        // Two rows leave the key and one comes to it, in one commit
        after_index_get_ids_taken(move || {
            let mut tx = writer.begin().unwrap();
            tx.execute("UPDATE s SET g = 8 WHERE id IN (7, 207)", ())
                .unwrap();
            tx.execute("INSERT INTO s VALUES (2500, 7, 't7', 3.5)", ())
                .unwrap();
            tx.commit().unwrap();
        });
        let mut moved: Vec<i64> = filled(7).into_iter().filter(|id| *id > 207).collect();
        moved.push(2500);
        assert_eq!(ids(&db, BY_G, 7), moved, "the commit is read whole");
        assert_eq!(keyed(&db, BY_G, 7), (moved, true));
    }

    #[test]
    fn a_seal_between_the_ids_and_the_rows_reads_the_rows_once() {
        let _guard = FailpointGuard::new();
        let _serial = crate::serial();
        let dir = tempfile::tempdir().unwrap();
        let db = sealed(&dir);
        db.execute(MORE, ()).unwrap();
        let mut both = filled(7);
        both.push(2007);
        assert_eq!(keyed(&db, BY_G, 7), (both.clone(), true));
        let writer = db.clone();
        after_index_get_ids_taken(move || {
            writer.engine().seal_for_test().unwrap();
        });
        assert_eq!(ids(&db, BY_G, 7), both);
        assert_eq!(
            db.engine().volume_stats().len(),
            2,
            "the hot row was sealed"
        );
        assert_eq!(keyed(&db, BY_G, 7), (both, true));
    }

    #[test]
    fn a_compaction_between_the_ids_and_the_rows_reads_the_rows_once() {
        let _guard = FailpointGuard::new();
        let _serial = crate::serial();
        let dir = tempfile::tempdir().unwrap();
        let db = sealed(&dir);
        db.execute("UPDATE s SET g = 999 WHERE id = 207", ())
            .unwrap();
        db.execute("DELETE FROM s WHERE id = 407", ()).unwrap();
        db.execute(MORE, ()).unwrap();
        db.engine().seal_for_test().unwrap();
        assert_eq!(db.engine().volume_stats().len(), 2);
        let expected = vec![7, 607, 807, 1007, 1207, 1407, 1607, 1807, 2007];
        assert_eq!(keyed(&db, BY_G, 7), (expected.clone(), true));
        db.execute("PRAGMA COMPACT_THRESHOLD = 2", ()).unwrap();
        let compactor = db.clone();
        after_index_get_ids_taken(move || {
            let (done, finished) = mpsc::channel();
            std::thread::spawn(move || {
                let _ = done.send(compactor.engine().compact_for_test().is_ok());
            });
            let compacted = finished.recv_timeout(Duration::from_secs(10)).ok();
            assert_eq!(compacted, Some(true), "the compaction did not finish");
        });
        assert_eq!(ids(&db, BY_G, 7), expected);
        assert_eq!(
            db.engine().volume_stats().len(),
            1,
            "the volumes were merged"
        );
        assert_eq!(keyed(&db, BY_G, 7), (expected, true));
    }

    #[test]
    fn a_table_renamed_and_made_again_after_its_manager_is_taken_is_not_read_by_its_new_layout() {
        let _guard = FailpointGuard::new();
        let _serial = crate::serial();
        let dir = tempfile::tempdir().unwrap();
        let db = sealed(&dir);
        let sql = "SELECT id, t FROM s WHERE g = $1";
        ids(&db, sql, 7);
        let writer = db.clone();
        // A table of the old name with its columns in another order
        after_index_get_manager_taken(move || {
            for sql in [
                "ALTER TABLE s RENAME TO s_old",
                "CREATE TABLE s (id INTEGER PRIMARY KEY, t TEXT, g INTEGER, f FLOAT)",
                "CREATE INDEX s2_g ON s(g)",
                "INSERT INTO s SELECT value, 'new', value % 200, 0.0 \
                 FROM generate_series(1, 2000)",
                "PRAGMA CHECKPOINT",
            ] {
                writer.execute(sql, ()).unwrap();
            }
        });
        let found: Result<Vec<(i64, String)>, String> = db
            .query(sql, (7,))
            .map_err(|e| e.to_string())
            .and_then(|rows| {
                rows.map(|row| {
                    let row = row.map_err(|e| e.to_string())?;
                    Ok((
                        row.get::<i64>(0).map_err(|e| e.to_string())?,
                        row.get::<String>(1).map_err(|e| e.to_string())?,
                    ))
                })
                .collect()
            });
        match found {
            Ok(mut rows) => {
                rows.sort_unstable();
                let old: Vec<(i64, String)> =
                    filled(7).into_iter().map(|id| (id, "t7".into())).collect();
                let new: Vec<(i64, String)> =
                    filled(7).into_iter().map(|id| (id, "new".into())).collect();
                assert!(
                    rows == old || rows == new,
                    "the old table's rows or the new one's: {rows:?}"
                );
            }
            Err(e) => assert!(e.contains("schema") || e.contains("Schema"), "{e}"),
        }
    }

    #[test]
    fn a_table_renamed_away_and_back_while_its_manager_is_taken_is_not_read_by_another_s_volumes() {
        // A table of the same columns whose volume prunes the key 7: read
        // by its manager, s would hold no sealed row of it
        renamed_away_and_back(&[
            "INSERT INTO u SELECT value, 1000 + value % 200, 'u', 0.0 \
             FROM generate_series(5001, 7000)",
            "PRAGMA CHECKPOINT",
        ]);
    }

    #[test]
    fn a_table_renamed_away_and_back_while_its_manager_is_taken_is_not_read_by_another_s_hot_rows()
    {
        // A table of the same columns with no volume, holding the key 7 too:
        // read by its manager, s would be read as a table without volumes
        renamed_away_and_back(&["INSERT INTO u SELECT value, value % 200, 'u', 0.0 \
             FROM generate_series(5001, 7000)"]);
    }

    /// s answers the key 7 whole while it and a table u made by `fill` swap
    /// names before the read takes the manager, and swap back before it
    /// finds the store
    fn renamed_away_and_back(fill: &[&str]) {
        use stoolap::test_failpoints::before_index_get_manager_taken;
        let _guard = FailpointGuard::new();
        let _serial = crate::serial();
        let dir = tempfile::tempdir().unwrap();
        let db = sealed(&dir);
        for sql in [
            "CREATE TABLE u (id INTEGER PRIMARY KEY, g INTEGER, t TEXT, f FLOAT)",
            "CREATE INDEX u_g ON u(g)",
        ]
        .iter()
        .chain(fill)
        {
            db.execute(sql, ()).unwrap();
        }
        assert_eq!(keyed(&db, BY_G, 7), (filled(7), true));
        let swap = |db: Database| {
            move || {
                for sql in [
                    "ALTER TABLE s RENAME TO x",
                    "ALTER TABLE u RENAME TO s",
                    "ALTER TABLE x RENAME TO u",
                ] {
                    db.execute(sql, ()).unwrap();
                }
            }
        };
        // The manager is taken while u is s, the store found once s is back
        before_index_get_manager_taken(swap(db.clone()));
        after_index_get_manager_taken(swap(db.clone()));
        assert_eq!(ids(&db, BY_G, 7), filled(7));
    }

    #[test]
    fn a_row_written_under_another_name_after_the_name_is_checked_is_not_read_by_it() {
        use stoolap::test_failpoints::after_index_get_name_checked;
        let _guard = FailpointGuard::new();
        let _serial = crate::serial();
        let dir = tempfile::tempdir().unwrap();
        let db = sealed(&dir);
        assert_eq!(keyed(&db, BY_G, 7), (filled(7), true));
        let writer = db.clone();
        after_index_get_name_checked(move || {
            writer.execute("ALTER TABLE s RENAME TO s_old", ()).unwrap();
            writer
                .execute("INSERT INTO s_old VALUES (2500, 7, 't7', 3.5)", ())
                .unwrap();
        });
        // Read as s before the rename, or not found after it
        let found: Result<Vec<i64>, _> = db.query(BY_G, (7,)).and_then(|rows| {
            rows.map(|row| row.and_then(|row| row.get::<i64>(0)))
                .collect()
        });
        if let Ok(mut found) = found {
            found.sort_unstable();
            assert_eq!(found, filled(7), "a row only s_old holds was read as s");
        }
    }

    /// What this thread added to `PRAGMA INDEX_READ_STATS` while `read` ran
    fn counted(read: impl FnOnce()) -> std::collections::BTreeMap<&'static str, u64> {
        use stoolap::test_failpoints::thread_index_reads;
        let before = thread_index_reads();
        read();
        let after = thread_index_reads();
        (after.iter())
            .map(|(name, by)| (*name, by - before[name]))
            .collect()
    }

    #[test]
    fn a_key_read_counts_the_rows_it_keeps_and_each_volume_it_reloads_once() {
        let _serial = crate::serial();
        let dir = tempfile::tempdir().unwrap();
        let db = sealed(&dir);
        // The first volume keeps 207 under the key 7, the second its new copy
        db.execute("UPDATE s SET g = 8 WHERE id = 207", ()).unwrap();
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        let left: Vec<i64> = filled(7).into_iter().filter(|id| *id != 207).collect();
        assert_eq!(keyed(&db, BY_G, 7), (left.clone(), true));
        assert_eq!(db.engine().cold_volumes_for_test("s"), (2, 2));
        stoolap::test_failpoints::take_read_paths();
        let delta = counted(|| assert_eq!(ids(&db, BY_G, 7), left));
        let keyed = stoolap::test_failpoints::take_read_paths().contains(&"exec.index_get");
        assert!(keyed, "the key read answers");
        assert_eq!(delta["candidates"], 10, "the side file names 207");
        assert_eq!(delta["rows"], 9, "207 no longer holds the key");
        assert_eq!(delta["reloads"], 2, "the rows come from both volumes");
    }

    #[test]
    fn a_volume_another_read_loads_first_is_not_counted_reloaded() {
        let _guard = FailpointGuard::new();
        let _serial = crate::serial();
        let dir = tempfile::tempdir().unwrap();
        let db = sealed(&dir);
        db.execute("UPDATE s SET g = 8 WHERE id = 207", ()).unwrap();
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        let left: Vec<i64> = filled(7).into_iter().filter(|id| *id != 207).collect();
        assert_eq!(keyed(&db, BY_G, 7), (left.clone(), true));
        assert_eq!(db.engine().cold_volumes_for_test("s"), (2, 2));
        // Another thread loads the first volume after this read's fetch
        // found it metadata-only; this read loads the second
        let other = db.clone();
        after_index_get_ids_taken(move || {
            stoolap::test_failpoints::after_segment_row_hot_checked(move || {
                std::thread::spawn(move || {
                    let t: String = other.query_one("SELECT t FROM s WHERE id = 7", ()).unwrap();
                    assert_eq!(t, "t7");
                })
                .join()
                .unwrap();
            });
        });
        let delta = counted(|| assert_eq!(ids(&db, BY_G, 7), left));
        assert_eq!(delta["reloads"], 1, "one volume file was read by this read");
    }

    #[test]
    fn a_hot_row_sealed_after_its_id_is_taken_is_not_counted_a_side_file_row() {
        let _guard = FailpointGuard::new();
        let _serial = crate::serial();
        let dir = tempfile::tempdir().unwrap();
        let db = sealed(&dir);
        // The volume's zone map prunes the key 999: the hot index alone names 2500
        db.execute("INSERT INTO s VALUES (2500, 999, 't', 0.0)", ())
            .unwrap();
        assert_eq!(keyed(&db, BY_G, 999), (vec![2500], true));
        let writer = db.clone();
        after_index_get_ids_taken(move || {
            writer.engine().seal_for_test().unwrap();
        });
        stoolap::test_failpoints::take_read_paths();
        let delta = counted(|| assert_eq!(ids(&db, BY_G, 999), vec![2500]));
        assert_eq!(
            db.engine().volume_stats().len(),
            2,
            "the hot row was sealed"
        );
        let keyed = stoolap::test_failpoints::take_read_paths().contains(&"exec.index_get");
        assert!(keyed, "the key read answers");
        assert_eq!((delta["candidates"], delta["rows"]), (0, 0));
    }

    #[test]
    fn a_column_the_statement_does_not_name_is_not_decoded() {
        use stoolap::test_failpoints::take_group_column_decodes;
        let _serial = crate::serial();
        let dir = tempfile::tempdir().unwrap();
        drop(sealed(&dir));
        // Reopened, the volume is read group by group
        let db = Database::open(&format!(
            "file://{}?checkpoint_interval=3600&compact_threshold=1000",
            dir.path().display()
        ))
        .unwrap();
        take_group_column_decodes();
        assert_eq!(keyed(&db, BY_G, 7), (filled(7), true));
        let decodes = take_group_column_decodes();
        assert!(
            decodes.iter().all(|&(column, _)| column < 2),
            "decoded t or f: {decodes:?}"
        );
        let sql = "SELECT id, t FROM s WHERE g = $1";
        assert_eq!(keyed(&db, sql, 8), (filled(8), true));
        assert!(
            take_group_column_decodes()
                .iter()
                .any(|&(column, _)| column == 2),
            "the statement naming t decoded no block of it"
        );
    }

    #[test]
    fn a_passed_deadline_ends_the_read_before_a_side_file_is_read() {
        use stoolap::test_failpoints::{
            before_index_get_manager_taken, equality_probe_readers, keep_deadlines, pass_deadlines,
            take_read_paths,
        };
        let _guard = FailpointGuard::new();
        let _serial = crate::serial();
        let dir = tempfile::tempdir().unwrap();
        let db = sealed(&dir);
        assert_eq!(keyed(&db, BY_G, 7), (filled(7), true));
        before_index_get_manager_taken(pass_deadlines);
        let readers = equality_probe_readers();
        let found = db
            .query_with_timeout(BY_G, (7,), 60_000)
            .and_then(|rows| rows.collect::<Result<Vec<_>, _>>());
        keep_deadlines();
        assert!(found.is_err(), "the read ran past its deadline");
        assert_eq!(
            equality_probe_readers(),
            readers,
            "a side file was read past the deadline"
        );
        assert!(
            !take_read_paths().contains(&"exec.index_get"),
            "the key read answered past its deadline"
        );
    }

    /// Four volumes of even keys, reopened so their bloom filters are in
    /// their files, and `BY_G` planned by a key past every zone map, which
    /// reads none: an odd key inside the zone maps is left to the filters
    fn even_volumes(dir: &tempfile::TempDir) -> Database {
        let dsn = format!(
            "file://{}?checkpoint_interval=3600&compact_threshold=1000",
            dir.path().display()
        );
        {
            let db = Database::open(&dsn).unwrap();
            db.execute("CREATE TABLE s (id INTEGER PRIMARY KEY, g INTEGER)", ())
                .unwrap();
            db.execute("CREATE INDEX s_g ON s(g)", ()).unwrap();
            for at in 0..4 {
                let (first, last) = (at * 2000 + 1, at * 2000 + 2000);
                db.execute(
                    &format!(
                        "INSERT INTO s SELECT value, (value % 200) * 2 \
                         FROM generate_series({first}, {last})"
                    ),
                    (),
                )
                .unwrap();
                db.execute("PRAGMA CHECKPOINT", ()).unwrap();
            }
            assert_eq!(db.engine().volume_stats().len(), 4);
        }
        let db = Database::open(&dsn).unwrap();
        for _ in 0..2 {
            assert_eq!(ids(&db, BY_G, 10_000), Vec::<i64>::new());
        }
        db
    }

    #[test]
    fn a_passed_deadline_ends_the_read_before_a_bloom_filter_is_read() {
        use stoolap::test_failpoints::{
            before_index_get_manager_taken, bloom_filter_reads, keep_deadlines, pass_deadlines,
        };
        let _guard = FailpointGuard::new();
        let _serial = crate::serial();
        let dir = tempfile::tempdir().unwrap();
        let db = even_volumes(&dir);
        let blooms = bloom_filter_reads();
        before_index_get_manager_taken(pass_deadlines);
        let found = db
            .query_with_timeout(BY_G, (7,), 60_000)
            .and_then(|rows| rows.collect::<Result<Vec<_>, _>>());
        keep_deadlines();
        assert!(found.is_err(), "the read ran past its deadline");
        assert_eq!(
            bloom_filter_reads(),
            blooms,
            "a bloom filter was read past the deadline"
        );
        // Without the deadline the same read asks the filters
        assert_eq!(ids(&db, BY_G, 7), Vec::<i64>::new());
        assert!(
            bloom_filter_reads() > blooms,
            "the key was not left to the filters"
        );
    }

    #[test]
    fn a_deadline_passing_while_a_side_file_is_read_ends_the_read_before_the_next() {
        use stoolap::test_failpoints::{after_equality_probe_reader_taken, equality_probe_readers};
        let _guard = FailpointGuard::new();
        let _serial = crate::serial();
        let dir = tempfile::tempdir().unwrap();
        let db = sealed(&dir);
        // Three more volumes filled as the first: the key 7 is in each
        for at in 1..4 {
            let (first, last) = (at * 2000 + 1, at * 2000 + 2000);
            db.execute(
                &format!(
                    "INSERT INTO s SELECT value, value % 200, 't', 0.0 \
                     FROM generate_series({first}, {last})"
                ),
                (),
            )
            .unwrap();
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        }
        assert_eq!(db.engine().volume_stats().len(), 4);
        let expected: Vec<i64> = (1..=8000).filter(|id| id % 200 == 7).collect();
        assert_eq!(keyed(&db, BY_G, 7), (expected, true));
        let readers = equality_probe_readers();
        // The clock alone passes the deadline, during the first side file's read
        after_equality_probe_reader_taken(|| std::thread::sleep(Duration::from_millis(400)));
        let found = db
            .query_with_timeout(BY_G, (7,), 200)
            .and_then(|rows| rows.collect::<Result<Vec<_>, _>>());
        assert!(found.is_err(), "the read ran past its deadline");
        assert_eq!(
            equality_probe_readers() - readers,
            1,
            "a side file was read after the deadline passed"
        );
    }

    #[test]
    fn a_deadline_passing_while_a_bloom_filter_is_read_ends_the_read_before_the_next() {
        use stoolap::test_failpoints::{after_bloom_filter_read, bloom_filter_reads};
        let _guard = FailpointGuard::new();
        let _serial = crate::serial();
        let dir = tempfile::tempdir().unwrap();
        let db = even_volumes(&dir);
        let blooms = bloom_filter_reads();
        // The clock alone passes the deadline, during the first filter's read
        after_bloom_filter_read(|| std::thread::sleep(Duration::from_millis(400)));
        let found = db
            .query_with_timeout(BY_G, (7,), 200)
            .and_then(|rows| rows.collect::<Result<Vec<_>, _>>());
        assert!(found.is_err(), "the read ran past its deadline");
        assert_eq!(
            bloom_filter_reads() - blooms,
            1,
            "a bloom filter was read after the deadline passed"
        );
    }

    #[test]
    fn a_volume_a_compaction_retires_under_the_read_counts_its_file_reads_not_its_rows() {
        use stoolap::test_failpoints::after_segment_row_hot_checked;
        let _guard = FailpointGuard::new();
        let _serial = crate::serial();
        let dir = tempfile::tempdir().unwrap();
        let db = sealed(&dir);
        db.execute("UPDATE s SET g = 999 WHERE id = 207", ())
            .unwrap();
        db.execute("DELETE FROM s WHERE id = 407", ()).unwrap();
        db.execute(MORE, ()).unwrap();
        db.engine().seal_for_test().unwrap();
        let expected = vec![7, 607, 807, 1007, 1207, 1407, 1607, 1807, 2007];
        assert_eq!(keyed(&db, BY_G, 7), (expected.clone(), true));
        db.execute("PRAGMA COMPACT_THRESHOLD = 2", ()).unwrap();
        assert_eq!(db.engine().cold_volumes_for_test("s"), (2, 2));
        // The volumes merge after the read's lookup found them metadata-only:
        // its rows are read from the retired files it pinned
        let compactor = db.clone();
        after_index_get_ids_taken(move || {
            after_segment_row_hot_checked(move || {
                let (done, finished) = mpsc::channel();
                std::thread::spawn(move || {
                    let _ = done.send(compactor.engine().compact_for_test().is_ok());
                });
                let compacted = finished.recv_timeout(Duration::from_secs(10)).ok();
                assert_eq!(compacted, Some(true), "the compaction did not finish");
            });
        });
        let (requests, reads) = stoolap::test_failpoints::volume_loads();
        let delta = counted(|| assert_eq!(ids(&db, BY_G, 7), expected));
        let (requests, reads) = {
            let (now_requests, now_reads) = stoolap::test_failpoints::volume_loads();
            (now_requests - requests, now_reads - reads)
        };
        assert_eq!(
            db.engine().volume_stats().len(),
            1,
            "the volumes were merged"
        );
        assert!(requests > reads, "the rows asked for no loaded file");
        assert_eq!(
            delta["reloads"], reads as u64,
            "the files read, not the rows"
        );
    }
}
