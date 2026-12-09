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

//! Tests for PRAGMA RESTORE behavior with volume-backed data.
//! Verifies that restore correctly handles volumes, indexes, and data.

use stoolap::storage::volume::manifest::table_dir_named;
use stoolap::Database;

fn query_i64(db: &Database, sql: &str) -> i64 {
    let mut r = db.query(sql, ()).unwrap();
    r.next()
        .and_then(|r| r.ok())
        .and_then(|r| r.get::<i64>(0).ok())
        .unwrap_or(-1)
}

fn query_f64(db: &Database, sql: &str) -> f64 {
    let mut r = db.query(sql, ()).unwrap();
    r.next()
        .and_then(|r| r.ok())
        .and_then(|r| r.get::<f64>(0).ok())
        .unwrap_or(f64::NAN)
}

fn query_str(db: &Database, sql: &str) -> Option<String> {
    let mut r = db.query(sql, ()).unwrap();
    r.next()
        .and_then(|r| r.ok())
        .and_then(|r| r.get::<String>(0).ok())
}

/// Full lifecycle: insert -> snapshot -> modify -> checkpoint -> restore -> verify
#[test]
fn test_restore_clears_volumes_and_restores_data() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}/restore_vol", dir.path().display());

    let db = Database::open(&dsn).unwrap();

    // Create table with data
    db.execute(
        "CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT NOT NULL, price FLOAT NOT NULL)",
        (),
    )
    .unwrap();
    db.execute("INSERT INTO items VALUES (1, 'Alpha', 10.0)", ())
        .unwrap();
    db.execute("INSERT INTO items VALUES (2, 'Beta', 20.0)", ())
        .unwrap();
    db.execute("INSERT INTO items VALUES (3, 'Gamma', 30.0)", ())
        .unwrap();

    // Create backup snapshot (state A: 3 rows)
    db.execute("PRAGMA SNAPSHOT", ()).unwrap();

    // Checkpoint to create volumes
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();

    // Modify data after snapshot (state B: different data)
    db.execute("INSERT INTO items VALUES (4, 'Delta', 40.0)", ())
        .unwrap();
    db.execute("INSERT INTO items VALUES (5, 'Epsilon', 50.0)", ())
        .unwrap();
    db.execute("UPDATE items SET price = 99.0 WHERE id = 1", ())
        .unwrap();
    db.execute("DELETE FROM items WHERE id = 3", ()).unwrap();

    // Checkpoint again (volumes now have state B)
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();

    // Verify state B
    assert_eq!(query_i64(&db, "SELECT COUNT(*) FROM items"), 4);
    assert!((query_f64(&db, "SELECT price FROM items WHERE id = 1") - 99.0).abs() < 0.01);

    // Restore to state A
    db.execute("PRAGMA RESTORE", ()).unwrap();

    // Verify state A is back
    assert_eq!(
        query_i64(&db, "SELECT COUNT(*) FROM items"),
        3,
        "Should have 3 rows after restore"
    );
    let price1 = query_f64(&db, "SELECT price FROM items WHERE id = 1");
    assert!(
        (price1 - 10.0).abs() < 0.01,
        "Alpha price should be 10.0 (original), got {}",
        price1
    );
    assert_eq!(
        query_str(&db, "SELECT name FROM items WHERE id = 3").as_deref(),
        Some("Gamma"),
        "Gamma should exist after restore"
    );
    assert_eq!(
        query_i64(&db, "SELECT COUNT(*) FROM items WHERE id = 4"),
        0,
        "Delta should not exist after restore"
    );
    assert_eq!(
        query_i64(&db, "SELECT COUNT(*) FROM items WHERE id = 5"),
        0,
        "Epsilon should not exist after restore"
    );

    db.close().unwrap();

    // Reopen and verify restore persisted
    let db = Database::open(&dsn).unwrap();
    assert_eq!(query_i64(&db, "SELECT COUNT(*) FROM items"), 3);
    let price1 = query_f64(&db, "SELECT price FROM items WHERE id = 1");
    assert!(
        (price1 - 10.0).abs() < 0.01,
        "Alpha price should survive reopen after restore, got {}",
        price1
    );
    db.close().unwrap();
}

/// Verify indexes survive PRAGMA RESTORE
#[test]
fn test_restore_preserves_indexes() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}/restore_idx", dir.path().display());

    let db = Database::open(&dsn).unwrap();

    db.execute(
        "CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT NOT NULL, age INTEGER, active BOOLEAN)",
        (),
    )
    .unwrap();
    db.execute("CREATE UNIQUE INDEX idx_email ON users (email)", ())
        .unwrap();
    db.execute("CREATE INDEX idx_age ON users (age)", ())
        .unwrap();

    db.execute(
        "INSERT INTO users VALUES (1, 'alice@test.com', 30, true)",
        (),
    )
    .unwrap();
    db.execute("INSERT INTO users VALUES (2, 'bob@test.com', 25, true)", ())
        .unwrap();
    db.execute(
        "INSERT INTO users VALUES (3, 'charlie@test.com', 35, false)",
        (),
    )
    .unwrap();

    // Snapshot (state A)
    db.execute("PRAGMA SNAPSHOT", ()).unwrap();

    // Modify after snapshot
    db.execute(
        "INSERT INTO users VALUES (4, 'diana@test.com', 28, true)",
        (),
    )
    .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();

    // Restore to state A
    db.execute("PRAGMA RESTORE", ()).unwrap();

    // Verify data
    assert_eq!(query_i64(&db, "SELECT COUNT(*) FROM users"), 3);

    // Verify index-assisted lookups work
    let email_lookup = query_str(&db, "SELECT email FROM users WHERE email = 'bob@test.com'");
    assert_eq!(email_lookup.as_deref(), Some("bob@test.com"));

    let age_range = query_i64(
        &db,
        "SELECT COUNT(*) FROM users WHERE age BETWEEN 25 AND 35",
    );
    assert_eq!(age_range, 3);

    // Verify UNIQUE constraint still enforced
    let dup = db.execute(
        "INSERT INTO users VALUES (99, 'alice@test.com', 40, true)",
        (),
    );
    assert!(
        dup.is_err(),
        "UNIQUE index on email should prevent duplicate after restore"
    );

    // Verify PK constraint still enforced
    let dup_pk = db.execute("INSERT INTO users VALUES (1, 'new@test.com', 40, true)", ());
    assert!(
        dup_pk.is_err(),
        "PRIMARY KEY should prevent duplicate after restore"
    );

    // Verify new writes work with indexes after restore
    db.execute(
        "INSERT INTO users VALUES (10, 'new@test.com', 40, true)",
        (),
    )
    .unwrap();
    let new_lookup = query_str(&db, "SELECT email FROM users WHERE email = 'new@test.com'");
    assert_eq!(new_lookup.as_deref(), Some("new@test.com"));

    db.close().unwrap();

    // Reopen and verify indexes persist
    let db = Database::open(&dsn).unwrap();
    assert_eq!(query_i64(&db, "SELECT COUNT(*) FROM users"), 4);
    let email_lookup = query_str(&db, "SELECT email FROM users WHERE email = 'bob@test.com'");
    assert_eq!(email_lookup.as_deref(), Some("bob@test.com"));

    // UNIQUE still enforced after reopen
    let dup = db.execute(
        "INSERT INTO users VALUES (99, 'alice@test.com', 40, true)",
        (),
    );
    assert!(dup.is_err(), "UNIQUE index should survive restore + reopen");
    db.close().unwrap();
}

/// Verify PRAGMA RESTORE with multiple tables
#[test]
fn test_restore_multiple_tables() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}/restore_multi", dir.path().display());

    let db = Database::open(&dsn).unwrap();

    db.execute("CREATE TABLE t1 (id INTEGER PRIMARY KEY, val TEXT)", ())
        .unwrap();
    db.execute("CREATE TABLE t2 (id INTEGER PRIMARY KEY, num FLOAT)", ())
        .unwrap();

    db.execute("INSERT INTO t1 VALUES (1, 'a')", ()).unwrap();
    db.execute("INSERT INTO t1 VALUES (2, 'b')", ()).unwrap();
    db.execute("INSERT INTO t2 VALUES (1, 100.0)", ()).unwrap();
    db.execute("INSERT INTO t2 VALUES (2, 200.0)", ()).unwrap();

    // Snapshot
    db.execute("PRAGMA SNAPSHOT", ()).unwrap();

    // Modify both tables
    db.execute("INSERT INTO t1 VALUES (3, 'c')", ()).unwrap();
    db.execute("DELETE FROM t2 WHERE id = 1", ()).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();

    assert_eq!(query_i64(&db, "SELECT COUNT(*) FROM t1"), 3);
    assert_eq!(query_i64(&db, "SELECT COUNT(*) FROM t2"), 1);

    // Restore
    db.execute("PRAGMA RESTORE", ()).unwrap();

    assert_eq!(query_i64(&db, "SELECT COUNT(*) FROM t1"), 2);
    assert_eq!(query_i64(&db, "SELECT COUNT(*) FROM t2"), 2);

    let sum = query_f64(&db, "SELECT SUM(num) FROM t2");
    assert!((sum - 300.0).abs() < 0.01);

    db.close().unwrap();
}

/// Verify PRAGMA RESTORE with specific timestamp
#[test]
fn test_restore_specific_timestamp() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}/restore_ts", dir.path().display());

    let db = Database::open(&dsn).unwrap();

    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, val TEXT)", ())
        .unwrap();

    // State A: 2 rows
    db.execute("INSERT INTO t VALUES (1, 'first')", ()).unwrap();
    db.execute("INSERT INTO t VALUES (2, 'second')", ())
        .unwrap();
    db.execute("PRAGMA SNAPSHOT", ()).unwrap();

    // Wait a moment so timestamps differ
    std::thread::sleep(std::time::Duration::from_millis(100));

    // State B: 4 rows
    db.execute("INSERT INTO t VALUES (3, 'third')", ()).unwrap();
    db.execute("INSERT INTO t VALUES (4, 'fourth')", ())
        .unwrap();
    db.execute("PRAGMA SNAPSHOT", ()).unwrap();

    // State C: modified
    db.execute("DELETE FROM t WHERE id = 1", ()).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();

    assert_eq!(query_i64(&db, "SELECT COUNT(*) FROM t"), 3);

    // Restore latest snapshot (state B)
    db.execute("PRAGMA RESTORE", ()).unwrap();
    assert_eq!(
        query_i64(&db, "SELECT COUNT(*) FROM t"),
        4,
        "Latest snapshot should have 4 rows"
    );

    db.close().unwrap();
}

/// Verify PRAGMA RESTORE fails gracefully with no snapshots
#[test]
fn test_restore_no_snapshots_error() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}/restore_none", dir.path().display());

    let db = Database::open(&dsn).unwrap();

    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1)", ()).unwrap();

    // No PRAGMA SNAPSHOT was called, so restore should fail
    let result = db.query("PRAGMA RESTORE", ());
    assert!(
        result.is_err(),
        "PRAGMA RESTORE should fail without snapshots"
    );

    // Data should be unaffected
    assert_eq!(query_i64(&db, "SELECT COUNT(*) FROM t"), 1);

    db.close().unwrap();
}

/// Verify PRAGMA RESTORE cleans up old volume files
#[test]
fn test_restore_removes_volume_files() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}/restore_clean", dir.path().display());
    let db_dir = dir.path().join("restore_clean");

    let db = Database::open(&dsn).unwrap();

    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, val TEXT)", ())
        .unwrap();

    for i in 0..100 {
        db.execute(&format!("INSERT INTO t VALUES ({}, 'row_{}')", i, i), ())
            .unwrap();
    }

    // Snapshot then checkpoint to create volumes
    db.execute("PRAGMA SNAPSHOT", ()).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();

    // Verify volumes exist
    let vol_dir = table_dir_named(&db_dir.join("volumes"), "t").unwrap();
    assert!(
        vol_dir.exists(),
        "t's volume directory should exist before restore"
    );

    // Add more data and checkpoint again
    for i in 100..200 {
        db.execute(&format!("INSERT INTO t VALUES ({}, 'row_{}')", i, i), ())
            .unwrap();
    }
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    assert_eq!(query_i64(&db, "SELECT COUNT(*) FROM t"), 200);

    // Restore (should clear volumes from state B and recreate from snapshot)
    db.execute("PRAGMA RESTORE", ()).unwrap();
    assert_eq!(query_i64(&db, "SELECT COUNT(*) FROM t"), 100);

    // A restored table takes a new id, its volumes a new directory
    let restored = table_dir_named(&db_dir.join("volumes"), "t").unwrap();
    assert_ne!(
        restored, vol_dir,
        "the restored table kept its old directory"
    );
    assert!(
        !vol_dir.exists(),
        "the restore left the old volume directory"
    );

    db.close().unwrap();
}

/// Verify writes work correctly after PRAGMA RESTORE
#[test]
fn test_restore_then_write_cycle() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}/restore_write", dir.path().display());

    let db = Database::open(&dsn).unwrap();

    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, val INTEGER NOT NULL)",
        (),
    )
    .unwrap();
    db.execute("INSERT INTO t VALUES (1, 100)", ()).unwrap();
    db.execute("INSERT INTO t VALUES (2, 200)", ()).unwrap();
    db.execute("PRAGMA SNAPSHOT", ()).unwrap();

    // Modify and checkpoint
    db.execute("INSERT INTO t VALUES (3, 300)", ()).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();

    // Restore
    db.execute("PRAGMA RESTORE", ()).unwrap();
    assert_eq!(query_i64(&db, "SELECT COUNT(*) FROM t"), 2);

    // Write new data after restore
    db.execute("INSERT INTO t VALUES (10, 1000)", ()).unwrap();
    db.execute("UPDATE t SET val = 150 WHERE id = 1", ())
        .unwrap();
    db.execute("DELETE FROM t WHERE id = 2", ()).unwrap();

    assert_eq!(query_i64(&db, "SELECT COUNT(*) FROM t"), 2); // 1 + 10
    assert_eq!(query_i64(&db, "SELECT val FROM t WHERE id = 1"), 150);
    assert_eq!(query_i64(&db, "SELECT val FROM t WHERE id = 10"), 1000);

    // Checkpoint and reopen
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db.close().unwrap();

    let db = Database::open(&dsn).unwrap();
    assert_eq!(query_i64(&db, "SELECT COUNT(*) FROM t"), 2);
    assert_eq!(query_i64(&db, "SELECT val FROM t WHERE id = 1"), 150);
    assert_eq!(query_i64(&db, "SELECT val FROM t WHERE id = 10"), 1000);
    db.close().unwrap();
}

/// Verify PRAGMA RESTORE preserves indexes and views via ddl.bin
#[test]
fn test_pragma_restore_indexes_and_views() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}/restore_ddl", dir.path().display());

    let db = Database::open(&dsn).unwrap();

    // Create tables, indexes, views
    db.execute(
        "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT NOT NULL, age INTEGER, active BOOLEAN)",
        (),
    )
    .unwrap();
    db.execute(
        "CREATE TABLE orders (id INTEGER PRIMARY KEY, user_id INTEGER, amount FLOAT)",
        (),
    )
    .unwrap();
    db.execute("CREATE UNIQUE INDEX idx_name ON users (name)", ())
        .unwrap();
    db.execute("CREATE INDEX idx_age ON users (age)", ())
        .unwrap();
    db.execute("CREATE INDEX idx_user ON orders (user_id)", ())
        .unwrap();
    db.execute(
        "CREATE VIEW active_users AS SELECT id, name, age FROM users WHERE active = true",
        (),
    )
    .unwrap();
    db.execute(
        "CREATE VIEW user_totals AS SELECT u.name, SUM(o.amount) as total FROM users u JOIN orders o ON u.id = o.user_id GROUP BY u.name",
        (),
    )
    .unwrap();

    // Insert data
    db.execute("INSERT INTO users VALUES (1, 'Alice', 30, true)", ())
        .unwrap();
    db.execute("INSERT INTO users VALUES (2, 'Bob', 25, true)", ())
        .unwrap();
    db.execute("INSERT INTO users VALUES (3, 'Charlie', 35, false)", ())
        .unwrap();
    db.execute("INSERT INTO orders VALUES (1, 1, 99.99)", ())
        .unwrap();
    db.execute("INSERT INTO orders VALUES (2, 1, 49.50)", ())
        .unwrap();
    db.execute("INSERT INTO orders VALUES (3, 2, 200.00)", ())
        .unwrap();

    // Snapshot (saves ddl.bin with indexes + views)
    db.execute("PRAGMA SNAPSHOT", ()).unwrap();

    // Modify after snapshot
    db.execute("INSERT INTO users VALUES (4, 'Diana', 28, true)", ())
        .unwrap();
    db.execute("DELETE FROM users WHERE id = 3", ()).unwrap();
    db.execute("INSERT INTO orders VALUES (4, 4, 300.00)", ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();

    // PRAGMA RESTORE
    db.execute("PRAGMA RESTORE", ()).unwrap();

    // Verify data restored to snapshot state
    assert_eq!(query_i64(&db, "SELECT COUNT(*) FROM users"), 3);
    assert_eq!(query_i64(&db, "SELECT COUNT(*) FROM orders"), 3);
    assert_eq!(
        query_str(&db, "SELECT name FROM users WHERE id = 3").as_deref(),
        Some("Charlie"),
        "Charlie should exist after restore"
    );
    assert_eq!(
        query_i64(&db, "SELECT COUNT(*) FROM users WHERE id = 4"),
        0,
        "Diana should not exist after restore"
    );

    // Verify indexes restored
    let email_hit = query_str(&db, "SELECT name FROM users WHERE age = 25");
    assert_eq!(
        email_hit.as_deref(),
        Some("Bob"),
        "Index lookup should work"
    );

    // Verify UNIQUE constraint
    let dup = db.execute("INSERT INTO users VALUES (99, 'Alice', 40, true)", ());
    assert!(
        dup.is_err(),
        "UNIQUE index should be enforced after restore"
    );

    // Verify views restored
    let active_count = query_i64(&db, "SELECT COUNT(*) FROM active_users");
    assert_eq!(active_count, 2, "active_users view should show Alice + Bob");

    let alice_total = query_f64(&db, "SELECT total FROM user_totals WHERE name = 'Alice'");
    assert!(
        (alice_total - 149.49).abs() < 0.01,
        "Alice total should be 149.49, got {}",
        alice_total
    );

    let bob_total = query_f64(&db, "SELECT total FROM user_totals WHERE name = 'Bob'");
    assert!(
        (bob_total - 200.0).abs() < 0.01,
        "Bob total should be 200.0, got {}",
        bob_total
    );

    // Verify new writes work after restore
    db.execute("INSERT INTO users VALUES (10, 'Eve', 22, true)", ())
        .unwrap();
    assert_eq!(query_i64(&db, "SELECT COUNT(*) FROM active_users"), 3);

    db.close().unwrap();

    // Reopen and verify persistence
    let db = Database::open(&dsn).unwrap();
    assert_eq!(query_i64(&db, "SELECT COUNT(*) FROM users"), 4);
    assert_eq!(query_i64(&db, "SELECT COUNT(*) FROM active_users"), 3);
    let dup = db.execute("INSERT INTO users VALUES (99, 'Bob', 40, true)", ());
    assert!(
        dup.is_err(),
        "UNIQUE index should survive reopen after restore"
    );
    db.close().unwrap();
}

/// 200 hex digits from a xorshift seeded by `id`, which do not compress
fn payload(id: i64) -> String {
    let mut x = (id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..25)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            format!("{:08x}", x as u32)
        })
        .collect()
}

#[test]
fn test_restore_a_snapshot_past_16_mib_twice() {
    // Serialised with the test that makes promotion fail
    #[cfg(feature = "test-failpoints")]
    let _failpoints = stoolap::test_failpoints::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!("file://{}", dir.path().display())).unwrap();
    db.execute(
        "CREATE TABLE big (id INTEGER PRIMARY KEY, payload TEXT)",
        (),
    )
    .unwrap();
    let insert = db.prepare("INSERT INTO big VALUES ($1, $2)").unwrap();
    let mut tx = db.begin().unwrap();
    for id in 1..=100_000i64 {
        insert.execute_in(&mut tx, (id, payload(id))).unwrap();
    }
    tx.commit().unwrap();
    db.execute("PRAGMA SNAPSHOT", ()).unwrap();

    for restore in 1..=2 {
        db.execute("PRAGMA RESTORE", ())
            .unwrap_or_else(|e| panic!("restore {restore}: {e}"));
        let count: i64 = db.query_one("SELECT COUNT(*) FROM big", ()).unwrap();
        assert_eq!(count, 100_000, "restore {restore}");
        let read: String = db
            .query_one("SELECT payload FROM big WHERE id = 77777", ())
            .unwrap();
        assert_eq!(read, payload(77777), "restore {restore}");
    }
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_restore_waits_for_a_rolled_back_drop_to_bring_its_table_back() {
    use std::sync::mpsc;
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}/restore_rollback", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    for sql in [
        "CREATE TABLE keep (id INTEGER PRIMARY KEY)",
        "INSERT INTO keep VALUES (1)",
        "PRAGMA SNAPSHOT",
        "CREATE TABLE late (id INTEGER PRIMARY KEY)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let dropping = db.clone();
    dropping.execute("BEGIN", ()).unwrap();
    dropping.execute("DROP TABLE late", ()).unwrap();
    let (done, finished) = mpsc::channel();
    let restoring = db.clone();
    let restore = std::thread::spawn(move || {
        let restored = restoring.execute("PRAGMA RESTORE", ()).map(|_| ());
        let _ = done.send(());
        restored
    });
    // The rollback has left the registry and not yet brought `late` back. A
    // restore that waits for the active transactions alone finishes here
    let (seen, early) = mpsc::channel();
    stoolap::test_failpoints::after_rollback_left_registry(move || {
        let finished_here = finished
            .recv_timeout(std::time::Duration::from_secs(1))
            .is_ok();
        let _ = seen.send(finished_here);
    });
    // The restore is waiting for the transaction that holds the drop
    std::thread::sleep(std::time::Duration::from_millis(300));
    dropping.execute("ROLLBACK", ()).unwrap();
    drop(dropping);
    assert!(
        !early.recv().unwrap(),
        "the restore did not wait for the rollback"
    );
    restore.join().unwrap().unwrap();
    db.close().unwrap();

    let db = Database::open(&dsn).unwrap();
    assert_eq!(query_i64(&db, "SELECT COUNT(*) FROM keep"), 1);
    assert!(
        db.query("SELECT * FROM late", ()).is_err(),
        "the table the snapshot does not hold came back"
    );
}

fn insert_next(db: &Database, v: &str) -> i64 {
    db.execute(&format!("INSERT INTO t (v) VALUES ('{v}')"), ())
        .unwrap();
    query_i64(db, &format!("SELECT id FROM t WHERE v = '{v}'"))
}

fn open_counter_table(dsn: &str, rows: i64, deleted: &str) -> Database {
    let db = Database::open(dsn).unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY AUTO_INCREMENT, v TEXT)",
        (),
    )
    .unwrap();
    for i in 1..=rows {
        db.execute(&format!("INSERT INTO t (v) VALUES ('r{i}')"), ())
            .unwrap();
    }
    db.execute(&format!("DELETE FROM t WHERE {deleted}"), ())
        .unwrap();
    db
}

#[test]
fn a_restore_keeps_the_counter_past_deleted_top_ids() {
    #[cfg(feature = "test-failpoints")]
    let _failpoints = stoolap::test_failpoints::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}/counter", dir.path().display());
    let db = open_counter_table(&dsn, 7, "id IN (3, 4, 5, 7)");
    db.execute("PRAGMA SNAPSHOT", ()).unwrap();
    assert_eq!(insert_next(&db, "after-snapshot-1"), 8);
    assert_eq!(insert_next(&db, "after-snapshot-2"), 9);
    db.execute("PRAGMA RESTORE", ()).unwrap();
    db.close().unwrap();

    let db = Database::open(&dsn).unwrap();
    assert_eq!(query_i64(&db, "SELECT COUNT(*) FROM t"), 3);
    assert_eq!(insert_next(&db, "after-restore"), 8);
}

#[test]
fn a_restore_of_an_emptied_table_keeps_its_counter() {
    #[cfg(feature = "test-failpoints")]
    let _failpoints = stoolap::test_failpoints::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}/counter_empty", dir.path().display());
    let db = open_counter_table(&dsn, 3, "true");
    db.execute("PRAGMA SNAPSHOT", ()).unwrap();
    db.execute("PRAGMA RESTORE", ()).unwrap();
    assert_eq!(query_i64(&db, "SELECT COUNT(*) FROM t"), 0);
    assert_eq!(insert_next(&db, "after-restore"), 4);
}

#[test]
fn a_restore_after_a_checkpoint_keeps_gaps_and_the_next_id() {
    #[cfg(feature = "test-failpoints")]
    let _failpoints = stoolap::test_failpoints::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}/counter_gaps", dir.path().display());
    let db = open_counter_table(&dsn, 1000, "id IN (3, 10, 1000)");
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db.execute("PRAGMA SNAPSHOT", ()).unwrap();
    db.execute("PRAGMA RESTORE", ()).unwrap();
    assert_eq!(query_i64(&db, "SELECT COUNT(*) FROM t"), 997);
    assert_eq!(
        query_i64(&db, "SELECT COUNT(*) FROM t WHERE id IN (3, 10, 1000)"),
        0
    );
    assert_eq!(insert_next(&db, "after-restore"), 1001);
}

#[test]
fn a_restore_of_a_snapshot_without_a_counter_starts_after_the_rows() {
    #[cfg(feature = "test-failpoints")]
    let _failpoints = stoolap::test_failpoints::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}/counter_old", dir.path().display());
    let db = open_counter_table(&dsn, 7, "id IN (3, 4, 5, 7)");
    db.execute("PRAGMA SNAPSHOT", ()).unwrap();
    // An older build leaves the counter's footer bytes zero
    let table_dir = dir.path().join("counter_old/snapshots/t");
    let snapshot = std::fs::read_dir(&table_dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| path.extension().is_some_and(|ext| ext == "bin"))
        .unwrap();
    let mut bytes = std::fs::read(&snapshot).unwrap();
    let footer = bytes.len() - 4 - 64;
    assert_eq!(bytes[footer + 52], 1, "the snapshot carries its counter");
    bytes[footer + 44..footer + 53].fill(0);
    let crc = crc32fast::hash(&bytes[..bytes.len() - 4]);
    let at = bytes.len() - 4;
    bytes[at..].copy_from_slice(&crc.to_le_bytes());
    std::fs::write(&snapshot, &bytes).unwrap();

    db.execute("PRAGMA RESTORE", ()).unwrap();
    assert_eq!(query_i64(&db, "SELECT COUNT(*) FROM t"), 3);
    assert_eq!(insert_next(&db, "after-restore"), 7);
}

#[test]
fn a_restore_past_16_mib_keeps_the_counter_past_a_deleted_top_id() {
    #[cfg(feature = "test-failpoints")]
    let _failpoints = stoolap::test_failpoints::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!("file://{}", dir.path().display())).unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY AUTO_INCREMENT, v TEXT)",
        (),
    )
    .unwrap();
    let insert = db.prepare("INSERT INTO t (v) VALUES ($1)").unwrap();
    let mut tx = db.begin().unwrap();
    for id in 1..=100_000i64 {
        insert.execute_in(&mut tx, (payload(id),)).unwrap();
    }
    tx.commit().unwrap();
    db.execute("DELETE FROM t WHERE id = 100000", ()).unwrap();
    db.execute("PRAGMA SNAPSHOT", ()).unwrap();
    db.execute("PRAGMA RESTORE", ()).unwrap();
    assert_eq!(query_i64(&db, "SELECT COUNT(*) FROM t"), 99_999);
    assert_eq!(insert_next(&db, "after-restore"), 100_001);
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_restore_skips_an_id_given_out_between_the_cutoff_and_the_counter_read() {
    let _failpoints = stoolap::test_failpoints::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}/counter_window", dir.path().display());
    let db = open_counter_table(&dsn, 7, "id = 7");
    let writer = db.clone();
    let (done, written) = std::sync::mpsc::channel();
    stoolap::test_failpoints::after_snapshot_cutoff_taken(move || {
        let (sent, inserted) = std::sync::mpsc::channel();
        let insert = std::thread::spawn(move || {
            let _ = sent.send(insert_next(&writer, "in-window"));
        });
        // The snapshot holds its locks here: a writer stuck on one gives up
        // the wait instead of hanging the snapshot
        let id = inserted.recv_timeout(std::time::Duration::from_secs(5));
        if id.is_ok() {
            insert.join().unwrap();
        }
        let _ = done.send(id);
    });
    db.execute("PRAGMA SNAPSHOT", ()).unwrap();
    let in_window = written
        .try_recv()
        .expect("the snapshot ran its hook")
        .expect("the insert in the window committed within 5 s");
    assert_eq!(in_window, 8);
    assert_eq!(insert_next(&db, "after-snapshot"), 9);
    db.execute("PRAGMA RESTORE", ()).unwrap();

    assert_eq!(
        query_i64(&db, "SELECT COUNT(*) FROM t WHERE id >= 7"),
        0,
        "a row the cutoff left out came back"
    );
    assert_eq!(insert_next(&db, "after-restore"), 9);
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_snapshot_takes_each_counter_from_the_table_it_takes_the_rows_from() {
    use std::time::Duration;
    let _failpoints = stoolap::test_failpoints::FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}/counter_table", dir.path().display());
    // Rows 1-6, counter 7
    let db = open_counter_table(&dsn, 7, "id = 7");
    let engine = db.engine().clone();
    let (done, hooked) = std::sync::mpsc::channel();
    stoolap::test_failpoints::after_snapshot_counters_read(move || {
        let (sent, swapped) = std::sync::mpsc::channel();
        // The storage calls skip the DDL lock the snapshot holds: only the
        // table maps it reads keep a new, empty `t` out of it
        let swap = std::thread::spawn(move || {
            engine.drop_table_internal("t").unwrap();
            let schema = stoolap::core::SchemaBuilder::new("t")
                .add_with_constraints(
                    "id",
                    stoolap::core::DataType::Integer,
                    false,
                    true,
                    true,
                    None,
                    None,
                )
                .add_nullable("v", stoolap::core::DataType::Text)
                .build();
            engine.create_table(schema).unwrap();
            let _ = sent.send(());
        });
        let in_hook = swapped.recv_timeout(Duration::from_millis(500));
        let _ = done.send((in_hook, swapped, swap));
    });
    db.execute("PRAGMA SNAPSHOT", ()).unwrap();
    let (in_hook, swapped, swap) = hooked.try_recv().expect("the snapshot ran its hook");
    if in_hook.is_err() {
        swapped
            .recv_timeout(Duration::from_secs(5))
            .expect("the swap ran once the snapshot ended");
    }
    swap.join().unwrap();
    assert_eq!(query_i64(&db, "SELECT COUNT(*) FROM t"), 0);

    db.execute("PRAGMA RESTORE", ()).unwrap();
    assert_eq!(
        query_i64(&db, "SELECT COUNT(*) FROM t"),
        6,
        "the snapshot took the swapped-in table's rows"
    );
    assert_eq!(insert_next(&db, "after-restore"), 8);
}
