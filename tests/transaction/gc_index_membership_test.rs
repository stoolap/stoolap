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

use std::time::Duration;

use stoolap::test_failpoints as fp;
use stoolap::{Database, Error, Value};

fn setup(db: &Database, unique: bool) {
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER, v INTEGER)",
        (),
    )
    .unwrap();
    let index = if unique {
        "CREATE UNIQUE INDEX t_k ON t(k)"
    } else {
        "CREATE INDEX t_k ON t(k)"
    };
    db.execute(index, ()).unwrap();
    db.execute("INSERT INTO t VALUES (1, 7, 10), (2, 8, 20)", ())
        .unwrap();
}

fn members(db: &Database, column: &str, key: i64) -> Vec<i64> {
    db.engine()
        .get_version_store("t")
        .unwrap()
        .get_index_by_column(column)
        .unwrap()
        .find(&[Value::Integer(key)])
        .unwrap()
        .into_iter()
        .map(|entry| entry.row_id)
        .collect()
}

fn assert_members(db: &Database, expected: &[i64]) {
    assert_members_at(db, 7, expected);
}

fn assert_members_at(db: &Database, k: i64, expected: &[i64]) {
    let (primary, secondary) = (members(db, "id", 1), members(db, "k", k));
    assert_eq!(
        (primary.as_slice(), secondary.as_slice()),
        (expected, expected),
        "(primary key, secondary index at k = {k})"
    );
}

fn gc(db: &Database) -> i32 {
    db.engine()
        .get_version_store("t")
        .unwrap()
        .cleanup_deleted_rows(Duration::ZERO)
}

fn gc_keeps_reinserted_keys(dsn: &str, unique: bool, delete_sql: &str, deleted: i32, k: i64) {
    let _guard = fp::FailpointGuard::new();
    let db = Database::open(dsn).unwrap();
    setup(&db, unique);
    assert_members(&db, &[1]);
    assert_eq!(db.execute(delete_sql, ()).unwrap(), deleted as i64);
    assert_members(&db, &[]);

    let writer = db.clone();
    fp::after_gc_rows_removed(move || {
        let insert = format!("INSERT INTO t VALUES (1, {k}, 77)");
        assert_eq!(writer.execute(&insert, ()).unwrap(), 1);
        assert_members_at(&writer, k, &[1]);
    });
    assert_eq!(gc(&db), deleted);

    fp::reset_scan_paths();
    let scanned = format!("SELECT v FROM t WHERE k + 0 = {k}");
    assert_eq!(db.query_one::<i64, _>(&scanned, ()).unwrap(), 77);
    assert!(fp::scan_paths_taken().contains(&"seq"));
    fp::reset_key_read_paths();
    let indexed = db.query_one::<i64, _>(&format!("SELECT v FROM t WHERE k = {k}"), ());
    let path = if unique { "unique_get" } else { "index_get" };
    assert!(fp::key_read_paths_taken().contains(&path));
    assert_members_at(&db, k, &[1]);
    assert_eq!(indexed.unwrap(), 77);
    if k != 7 {
        assert!(members(&db, "k", 7).is_empty());
        let old_key = "SELECT COUNT(*) FROM t WHERE k = 7";
        assert_eq!(db.query_one::<i64, _>(old_key, ()).unwrap(), 0);
        let old_key_scanned = "SELECT COUNT(*) FROM t WHERE k + 0 = 7";
        assert_eq!(db.query_one::<i64, _>(old_key_scanned, ()).unwrap(), 0);
    }
    if deleted == 2 {
        assert!(members(&db, "id", 2).is_empty());
        assert!(members(&db, "k", 8).is_empty());
    }
}

#[test]
fn gc_keeps_primary_and_btree_membership_of_a_reinserted_row() {
    gc_keeps_reinserted_keys(
        "memory://gc_keeps_reinserted_btree",
        false,
        "DELETE FROM t WHERE id = 1",
        1,
        7,
    );
}

#[test]
fn gc_keeps_primary_and_unique_btree_membership_after_a_batch_delete() {
    gc_keeps_reinserted_keys(
        "memory://gc_keeps_reinserted_unique",
        true,
        "DELETE FROM t WHERE v <= 20",
        2,
        7,
    );
}

#[test]
fn gc_keeps_a_row_reinserted_with_another_btree_key() {
    gc_keeps_reinserted_keys(
        "memory://gc_keeps_reinserted_btree_other_key",
        false,
        "DELETE FROM t WHERE id = 1",
        1,
        9,
    );
}

#[test]
fn gc_keeps_a_row_reinserted_with_another_unique_key_after_a_batch_delete() {
    gc_keeps_reinserted_keys(
        "memory://gc_keeps_reinserted_unique_other_key",
        true,
        "DELETE FROM t WHERE v <= 20",
        2,
        9,
    );
}

#[test]
fn gc_respects_a_snapshot_and_rollback_preserves_index_membership() {
    let db = Database::open("memory://gc_btree_snapshot_and_rollback").unwrap();
    setup(&db, true);
    db.execute("BEGIN", ()).unwrap();
    assert_eq!(db.execute("DELETE FROM t WHERE id = 1", ()).unwrap(), 1);
    assert_eq!(gc(&db), 0);
    db.execute("ROLLBACK", ()).unwrap();
    assert_members(&db, &[1]);

    let older = db.clone();
    older
        .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
        .unwrap();
    assert_eq!(db.execute("DELETE FROM t WHERE id = 1", ()).unwrap(), 1);
    assert_eq!(gc(&db), 0);
    assert_eq!(
        older
            .query_one::<i64, _>("SELECT v FROM t WHERE k = 7", ())
            .unwrap(),
        10
    );
    older.execute("ROLLBACK", ()).unwrap();
    assert_eq!(gc(&db), 1);
    assert_members(&db, &[]);
}

#[test]
fn a_failed_delete_commit_restores_index_membership() {
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let other_dir = tempfile::tempdir().unwrap();
    let open = |dir: &tempfile::TempDir| {
        Database::open(&format!(
            "file://{}?sync_mode=full&checkpoint_interval=3600&checkpoint_on_close=off",
            dir.path().display()
        ))
        .unwrap()
    };
    let db = open(&dir);
    let other = open(&other_dir);
    setup(&db, true);
    setup(&other, true);
    let target = dir.path().to_path_buf();
    fp::before_commit_marker(move || {
        fp::fail_wal_syncs_under(Some(&target));
        assert_eq!(
            other
                .execute("INSERT INTO t VALUES (3, 9, 30)", ())
                .unwrap(),
            1
        );
    });
    let result = db.execute("DELETE FROM t WHERE v <= 20", ());
    fp::fail_wal_syncs_under(None);
    assert_eq!(result, Err(Error::internal("failpoint: WAL sync")));
    assert_eq!(gc(&db), 0);
    assert_members(&db, &[1]);
    assert_eq!(members(&db, "id", 2), [2]);
    assert_eq!(members(&db, "k", 8), [2]);
}

#[test]
fn gc_preserves_keys_reinserted_after_a_delete_replayed_from_wal() {
    gc_after_wal_replay_keeps_reinserted_keys(7);
}

#[test]
fn gc_preserves_another_key_reinserted_after_a_delete_replayed_from_wal() {
    gc_after_wal_replay_keeps_reinserted_keys(9);
}

fn gc_after_wal_replay_keeps_reinserted_keys(k: i64) {
    let _guard = fp::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!(
        "file://{}?checkpoint_interval=3600&checkpoint_on_close=off",
        dir.path().display()
    );
    {
        let db = Database::open(&dsn).unwrap();
        setup(&db, true);
        assert_eq!(db.execute("DELETE FROM t WHERE id = 1", ()).unwrap(), 1);
        db.close().unwrap();
    }
    let db = Database::open(&dsn).unwrap();
    assert_members(&db, &[]);
    let writer = db.clone();
    fp::after_gc_rows_removed(move || {
        let insert = format!("INSERT INTO t VALUES (1, {k}, 77)");
        assert_eq!(writer.execute(&insert, ()).unwrap(), 1);
    });
    assert_eq!(gc(&db), 1, "the WAL replay must leave a hot delete marker");
    assert_members_at(&db, k, &[1]);
    let indexed = format!("SELECT v FROM t WHERE k = {k}");
    assert_eq!(db.query_one::<i64, _>(&indexed, ()).unwrap(), 77);
    let scanned = format!("SELECT v FROM t WHERE k + 0 = {k}");
    assert_eq!(db.query_one::<i64, _>(&scanned, ()).unwrap(), 77);
    if k != 7 {
        assert!(members(&db, "k", 7).is_empty());
        let old_key = "SELECT COUNT(*) FROM t WHERE k = 7";
        assert_eq!(db.query_one::<i64, _>(old_key, ()).unwrap(), 0);
    }
}
