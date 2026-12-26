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

//! An older snapshot's statements over a row another transaction deleted
//! or changed and committed since: the row is still the snapshot's, so a
//! write by its key matches it and conflicts, as a write by any other
//! column does

use stoolap::core::IsolationLevel;
use stoolap::{ApiTransaction as Transaction, Database, Error};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Place {
    /// An in-memory database's hot store
    Memory,
    /// A persistent database's hot store
    Hot,
    /// A persistent database's volume
    Sealed,
}

const PLACES: [Place; 3] = [Place::Memory, Place::Hot, Place::Sealed];

/// What another transaction commits over row 1 after the snapshot
const BETWEEN: [&str; 2] = [
    "DELETE FROM t WHERE id = 1",
    "UPDATE t SET v = 11 WHERE id = 1",
];

/// t holds (1, 10, 1), (2, 20, 2) with `k` unique and no table referencing
/// it, so a write by its key takes the compiled key path
fn open(place: Place) -> (Database, Option<tempfile::TempDir>) {
    open_with(place, &[])
}

/// `open` with `more` run before a checkpoint seals the rows
fn open_with(place: Place, more: &[&str]) -> (Database, Option<tempfile::TempDir>) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = match place {
        Place::Memory => None,
        Place::Hot | Place::Sealed => Some(tempfile::tempdir().unwrap()),
    };
    let db = match &dir {
        None => Database::open(&format!(
            "memory://snapshot_key_read_{}",
            NEXT.fetch_add(1, Ordering::Relaxed)
        )),
        Some(dir) => Database::open(&format!(
            "file://{}?checkpoint_interval=3600&sync_mode=none&checkpoint_on_close=off",
            dir.path().display()
        )),
    }
    .unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER, k INTEGER UNIQUE)",
        "INSERT INTO t VALUES (1, 10, 1), (2, 20, 2)",
    ]
    .iter()
    .chain(more)
    {
        db.execute(sql, ()).unwrap();
    }
    if place == Place::Sealed {
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    (db, dir)
}

/// A transaction at `isolation` that has read t, then each statement of
/// `between` committed in turn
fn after_a_commit(db: &Database, isolation: IsolationLevel, between: &str) -> Transaction {
    let mut old = db.begin_with_isolation(isolation).unwrap();
    let _: i64 = old.query_one("SELECT v FROM t WHERE id = 2", ()).unwrap();
    for sql in between.split("; ") {
        db.execute(sql, ()).unwrap();
    }
    old
}

fn values(db: &Database) -> Vec<(i64, i64)> {
    db.query("SELECT id, v FROM t ORDER BY id", ())
        .unwrap()
        .map(|row| {
            let row = row.unwrap();
            (row.get::<i64>(0).unwrap(), row.get::<i64>(1).unwrap())
        })
        .collect()
}

fn is_conflict<T: std::fmt::Debug>(result: &Result<T, Error>) -> bool {
    matches!(result, Err(Error::WriteConflict { .. }))
}

#[test]
fn an_older_snapshot_writing_a_row_by_its_key_matches_it_and_conflicts() {
    let writes: [(&str, Option<i64>); 8] = [
        ("UPDATE t SET v = v + 100 WHERE id = 1", None),
        ("UPDATE t SET v = v + 100 WHERE id = $1", Some(1)),
        ("UPDATE t SET v = v + 100 WHERE id = 1 AND v > 0", None),
        ("UPDATE t SET v = v + 100 WHERE k = 1", None),
        ("UPDATE t SET v = v + 100 WHERE id IN (1, 2)", None),
        ("DELETE FROM t WHERE id = 1", None),
        ("DELETE FROM t WHERE id = $1", Some(1)),
        ("DELETE FROM t WHERE k = 1", None),
    ];
    for place in PLACES {
        for between in BETWEEN {
            for (sql, param) in writes {
                let case = format!("{place:?}, {between}, then {sql}");
                let (db, _dir) = open(place);
                let mut old = after_a_commit(&db, IsolationLevel::SnapshotIsolation, between);
                let after = values(&db);
                let written = match param {
                    Some(id) => old.execute(sql, (id,)),
                    None => old.execute(sql, ()),
                };
                match place {
                    // A volume row's write checks its read at the statement
                    Place::Sealed => assert!(is_conflict(&written), "{case}: {written:?}"),
                    Place::Memory | Place::Hot => {
                        let matched = if sql.contains("IN (1, 2)") { 2 } else { 1 };
                        assert_eq!(written.as_ref().ok(), Some(&matched), "{case}");
                        let committed = old.commit();
                        assert!(is_conflict(&committed), "{case}: {committed:?}");
                    }
                }
                let _ = old.rollback();
                assert_eq!(values(&db), after, "{case}: the commit stands");
            }
        }
    }
}

#[test]
fn an_older_snapshot_reads_a_row_deleted_or_changed_since_as_it_was() {
    let reads: [(&str, &[i64]); 11] = [
        ("SELECT v FROM t WHERE id = 1", &[10]),
        ("SELECT v FROM t WHERE id = 1 AND v > 0", &[10]),
        ("SELECT v FROM t WHERE id IN (1, 2) ORDER BY id", &[10, 20]),
        ("SELECT v FROM t WHERE k = 1", &[10]),
        ("SELECT id FROM t ORDER BY id LIMIT 1", &[1]),
        ("SELECT id FROM t ORDER BY k LIMIT 1", &[1]),
        ("SELECT id FROM t WHERE k > 0 ORDER BY k LIMIT 1", &[1]),
        (
            "SELECT id FROM t WHERE id > 0 ORDER BY id DESC LIMIT 2",
            &[2, 1],
        ),
        ("SELECT id FROM t ORDER BY v DESC LIMIT 2", &[2, 1]),
        ("SELECT COUNT(*) FROM t", &[2]),
        ("SELECT k FROM t GROUP BY k ORDER BY k", &[1, 2]),
    ];
    for place in PLACES {
        for between in BETWEEN {
            let (db, _dir) = open(place);
            let mut old = after_a_commit(&db, IsolationLevel::SnapshotIsolation, between);
            for (sql, want) in reads {
                let seen: Vec<i64> = old
                    .query(sql, ())
                    .unwrap()
                    .map(|row| row.unwrap().get::<i64>(0).unwrap())
                    .collect();
                assert_eq!(seen, want, "{place:?}, {between}, then {sql}");
            }
            old.commit().unwrap();
        }
    }
}

/// How `sql` in `old` ends: its error, or its count and its commit's end
fn ended(old: &mut Transaction, sql: &str) -> String {
    match old.execute(sql, ()) {
        Err(e) => e.kind().to_string(),
        Ok(n) => match old.commit() {
            Ok(()) => format!("{n}, committed"),
            Err(e) => format!("{n}, {} at commit", e.kind()),
        },
    }
}

/// An older snapshot's INSERT of a key and its upserts: the key check
/// judges the key's newest write, the same for every key. Key 1 is found by
/// the hot store's arena lookup, key 42 by its version chain
#[test]
fn an_older_snapshot_inserting_the_key_judges_its_newest_write() {
    let between = [
        ("deleted", "DELETE FROM t WHERE id = {k}"),
        ("changed", "UPDATE t SET v = 11 WHERE id = {k}"),
        (
            "inserted again",
            "DELETE FROM t WHERE id = {k}; INSERT INTO t VALUES ({k}, 50, 5)",
        ),
        (
            "changed, then deleted",
            "UPDATE t SET v = 11 WHERE id = {k}; DELETE FROM t WHERE id = {k}",
        ),
    ];
    let inserts = [
        ("insert", String::new()),
        (
            "do update",
            " ON CONFLICT (id) DO UPDATE SET v = v + 100".into(),
        ),
        ("do nothing (id)", " ON CONFLICT (id) DO NOTHING".into()),
        ("do nothing", " ON CONFLICT DO NOTHING".into()),
    ];
    let mut seen = Vec::new();
    for place in PLACES {
        for k in [1, 42] {
            for (name, sql) in between {
                let sql = sql.replace("{k}", &k.to_string());
                for (kind, clause) in &inserts {
                    let (db, _dir) = open_with(place, &["INSERT INTO t VALUES (42, 420, 42)"]);
                    let mut old = after_a_commit(&db, IsolationLevel::SnapshotIsolation, &sql);
                    let insert = format!("INSERT INTO t VALUES ({k}, 0, 9){clause}");
                    let end = ended(&mut old, &insert);
                    let _ = old.rollback();
                    seen.push(format!("{place:?} {k} {name}, {kind}: {end}"));
                }
            }
        }
    }
    let conflict = "1, write_conflict at commit";
    let taken = "primary_key_constraint";
    let taken_at_commit = "1, primary_key_constraint at commit";
    let skipped = "0, committed";
    let committed = "1, committed";
    // Each case's ends, then its ends at 209c0fa3 where they differ: there a
    // delete committed since the snapshot refused the INSERT and skipped DO
    // NOTHING when the key's version chain found the row, and freed the key
    // when the arena lookup found it
    let by_chain = Some([taken, conflict, skipped, skipped]);
    let hot = [
        ("1 deleted", [conflict; 4], None),
        ("1 changed", [taken, conflict, skipped, skipped], None),
        (
            "1 inserted again",
            [taken, conflict, skipped, skipped],
            None,
        ),
        ("1 changed, then deleted", [conflict; 4], by_chain),
        ("42 deleted", [conflict; 4], by_chain),
        ("42 changed", [taken, conflict, skipped, skipped], None),
        (
            "42 inserted again",
            [taken, conflict, skipped, skipped],
            None,
        ),
        ("42 changed, then deleted", [conflict; 4], by_chain),
    ];
    // A volume row the snapshot still sees holds its key at the statement,
    // as an UPDATE or DELETE of it conflicts there: a row deleted since is a
    // write conflict, one written again is taken. Before #1442 the key was
    // judged at COMMIT: a row deleted since freed it with no conflict
    let written_since = [taken, "write_conflict", skipped, skipped];
    let by_commit = Some([committed; 4]);
    let taken_by_commit = Some([taken_at_commit; 4]);
    let sealed = [
        ("1 deleted", ["write_conflict"; 4], by_commit),
        ("1 changed", written_since, taken_by_commit),
        ("1 inserted again", written_since, taken_by_commit),
        ("1 changed, then deleted", ["write_conflict"; 4], by_commit),
        ("42 deleted", ["write_conflict"; 4], by_commit),
        ("42 changed", written_since, taken_by_commit),
        ("42 inserted again", written_since, taken_by_commit),
        ("42 changed, then deleted", ["write_conflict"; 4], by_commit),
    ];
    let cases = (hot.iter().map(|case| ("Memory", case)))
        .chain(hot.iter().map(|case| ("Hot", case)))
        .chain(sealed.iter().map(|case| ("Sealed", case)));
    let want: Vec<String> = cases
        .flat_map(|(place, (case, ends, _before))| {
            (inserts.iter().zip(ends))
                .map(move |((kind, _), end)| format!("{place} {case}, {kind}: {end}"))
        })
        .collect();
    assert_eq!(seen, want);
}

/// A child row naming a key ends as before: the parent's newest write
/// decides, not the snapshot's row
#[test]
fn an_older_snapshot_naming_the_key_from_a_child_ends_as_before() {
    let more = [
        "INSERT INTO t VALUES (42, 420, 42)",
        "CREATE TABLE c (id INTEGER PRIMARY KEY, p INTEGER REFERENCES t (id))",
    ];
    for place in PLACES {
        for k in [1, 42] {
            // As at 209c0fa3: the parent's delete refuses the child
            for (between, want) in [
                ("DELETE FROM t WHERE id = {k}", "foreign_key_violation"),
                ("UPDATE t SET v = 11 WHERE id = {k}", "1, committed"),
            ] {
                let between = between.replace("{k}", &k.to_string());
                let (db, _dir) = open_with(place, &more);
                let mut old = after_a_commit(&db, IsolationLevel::SnapshotIsolation, &between);
                let end = ended(&mut old, &format!("INSERT INTO c VALUES (1, {k})"));
                let _ = old.rollback();
                assert_eq!(end, want, "{place:?}, {between}");
            }
        }
    }
}

/// A read committed transaction sees the delete, so its writes by the key
/// find no row
#[test]
fn a_read_committed_write_by_key_finds_no_row_deleted_before_it() {
    for place in PLACES {
        for sql in [
            "UPDATE t SET v = v + 100 WHERE id = 1",
            "UPDATE t SET v = v + 100 WHERE id = 1 AND v > 0",
            "DELETE FROM t WHERE id = 1",
        ] {
            let (db, _dir) = open(place);
            let mut txn = after_a_commit(&db, IsolationLevel::ReadCommitted, BETWEEN[0]);
            assert_eq!(txn.execute(sql, ()).unwrap(), 0, "{place:?}, {sql}");
            txn.commit().unwrap();
            assert_eq!(values(&db), [(2, 20)], "{place:?}, {sql}");
        }
    }
}

/// A raw handle of transaction `txn_id` on t, whose writes its store
/// publishes before the transaction commits
fn raw_handle(db: &Database, txn_id: i64) -> stoolap::storage::mvcc::MVCCTable {
    use stoolap::storage::mvcc::version_store::TransactionVersionStore;
    let store = db.engine().get_version_store("t").unwrap();
    let local = TransactionVersionStore::new(std::sync::Arc::clone(&store), txn_id);
    stoolap::storage::mvcc::MVCCTable::new(txn_id, store, local)
}

/// Publishes row (5, 50, 5) by `txn`'s raw handle, deleted again after
/// when `deleted`
fn publish_early(db: &Database, txn: &Transaction, deleted: bool) {
    use stoolap::core::{Row, Value};
    use stoolap::storage::traits::Table;
    let mut raw = raw_handle(db, txn.id());
    let row = Row::from(vec![
        Value::Integer(5),
        Value::Integer(50),
        Value::Integer(5),
    ]);
    raw.insert(row).unwrap();
    (raw.txn_versions().unwrap().write_store().commit()).unwrap();
    if deleted {
        assert_eq!(raw.delete_by_row_ids(&[5]).unwrap(), 1);
        (raw.txn_versions().unwrap().write_store().commit()).unwrap();
    }
}

/// A row a transaction published before its commit holds its key against
/// the transaction's own INSERT, as a row it wrote and has not published
/// does; a key it deleted, published or not, is free to it again
#[test]
fn a_transaction_inserting_a_key_it_holds_or_deleted() {
    const INSERT: &str = "INSERT INTO t VALUES (5, 0, 9)";
    for place in PLACES {
        let (db, _dir) = open(place);
        let mut txn = db.begin().unwrap();
        publish_early(&db, &txn, false);
        let again = txn.execute(INSERT, ());
        assert!(
            matches!(again, Err(Error::PrimaryKeyConstraint { row_id: 5 })),
            "{place:?}, published: {again:?}"
        );
        txn.rollback().unwrap();

        let mut txn = db.begin().unwrap();
        publish_early(&db, &txn, false);
        txn.execute("DELETE FROM t WHERE id = 5", ()).unwrap();
        assert_eq!(txn.execute(INSERT, ()).unwrap(), 1, "{place:?}");
        txn.rollback().unwrap();

        let mut txn = db.begin().unwrap();
        publish_early(&db, &txn, true);
        assert_eq!(txn.execute(INSERT, ()).unwrap(), 1, "{place:?}");
        txn.rollback().unwrap();

        let mut txn = db.begin().unwrap();
        txn.execute("DELETE FROM t WHERE id = 1", ()).unwrap();
        assert_eq!(
            txn.execute("INSERT INTO t VALUES (1, 0, 9)", ()).unwrap(),
            1
        );
        txn.commit().unwrap();
        assert_eq!(values(&db), [(1, 0), (2, 20)], "{place:?}");
    }
}

/// The other statements that write a new key end over a volume row as over
/// a hot one, but for a key the snapshot sees deleted since, which conflicts
/// at the statement there (#1442). A unique key a row deleted or changed
/// since held is free to an older snapshot in both places. COPY runs in no
/// open transaction, so it writes with no older snapshot
#[test]
fn an_older_snapshot_writing_a_key_by_any_statement_ends_as_an_insert() {
    let writes = [
        "INSERT INTO t SELECT 1, 0, 9",
        "INSERT INTO t SELECT 1, 0, 9 ON CONFLICT DO NOTHING",
        "UPDATE t SET id = 1 WHERE id = 2",
        "INSERT INTO t VALUES (7, 0, 1)",
        "INSERT INTO t VALUES (7, 0, 1) ON CONFLICT (k) DO NOTHING",
        "UPDATE t SET k = 1 WHERE id = 2",
    ];
    let (taken, unique) = ("primary_key_constraint", "unique_constraint");
    let (skipped, committed) = ("0, committed", "1, committed");
    let conflict = "1, write_conflict at commit";
    let held = [taken, skipped, taken, unique, skipped, unique];
    let key_moved = [taken, skipped, taken, committed, committed, committed];
    // "open" deletes row 1 in a transaction left open until the write ends
    let cases = [
        ("", held, held),
        (
            "DELETE FROM t WHERE id = 1",
            [
                conflict, conflict, conflict, committed, committed, committed,
            ],
            [committed; 6],
        ),
        ("UPDATE t SET v = 11 WHERE id = 1", held, held),
        ("UPDATE t SET k = 5 WHERE id = 1", key_moved, key_moved),
        ("open", held, held),
    ];
    let isolations = [
        IsolationLevel::SnapshotIsolation,
        IsolationLevel::ReadCommitted,
    ];
    let mut seen = Vec::new();
    let mut want = Vec::new();
    for place in PLACES {
        for isolation in isolations {
            for (between, snapshot, read_committed) in cases {
                let ends = match isolation {
                    IsolationLevel::ReadCommitted => read_committed,
                    _ => snapshot,
                };
                for (write, end) in writes.iter().zip(ends) {
                    let (db, _dir) = open(place);
                    let mut old = db.begin_with_isolation(isolation).unwrap();
                    let _: i64 = old.query_one("SELECT v FROM t WHERE id = 2", ()).unwrap();
                    let mut open = None;
                    match between {
                        "" => {}
                        "open" => {
                            let mut other = db.begin().unwrap();
                            other.execute("DELETE FROM t WHERE id = 1", ()).unwrap();
                            open = Some(other);
                        }
                        sql => {
                            db.execute(sql, ()).unwrap();
                        }
                    }
                    let case = format!("{place:?} {isolation:?} {between}, {write}");
                    seen.push(format!("{case}: {}", ended(&mut old, write)));
                    let _ = old.rollback();
                    if let Some(mut other) = open {
                        other.rollback().unwrap();
                    }
                    let end = match end {
                        conflict_at_commit if conflict_at_commit == conflict => {
                            if place == Place::Sealed {
                                "write_conflict"
                            } else {
                                conflict
                            }
                        }
                        end => end,
                    };
                    want.push(format!("{case}: {end}"));
                }
            }
        }
    }
    assert_eq!(seen, want);
}

/// A key the transaction deleted itself is free to it, and a statement
/// with no older snapshot takes a key deleted before it
#[test]
fn a_key_deleted_by_the_transaction_or_before_it_is_free() {
    for place in PLACES {
        let (db, _dir) = open(place);
        let mut old = db
            .begin_with_isolation(IsolationLevel::SnapshotIsolation)
            .unwrap();
        let _: i64 = old.query_one("SELECT v FROM t WHERE id = 2", ()).unwrap();
        old.execute("DELETE FROM t WHERE id = 1", ()).unwrap();
        let end = ended(&mut old, "INSERT INTO t VALUES (1, 0, 9)");
        assert_eq!(end, "1, committed", "{place:?}, its own delete");

        let (db, _dir) = open(place);
        db.execute("DELETE FROM t WHERE id = 1", ()).unwrap();
        let inserted = db.execute("INSERT INTO t VALUES (1, 0, 9)", ());
        assert_eq!(inserted.unwrap(), 1, "{place:?}, autocommit");
    }
}

/// A volume row deleted since the snapshot conflicts with its key's INSERT
/// after collection and a checkpoint have run: the older snapshot keeps the
/// delete's hot version, and the tombstone decides alone
#[test]
fn an_older_snapshot_inserting_a_volume_key_conflicts_after_collection() {
    let (db, _dir) = open(Place::Sealed);
    let store = db.engine().get_version_store("t").unwrap();
    let mut old = after_a_commit(
        &db,
        IsolationLevel::SnapshotIsolation,
        "DELETE FROM t WHERE id = 1",
    );
    db.engine().registry().run_gc();
    store.cleanup_deleted_rows(std::time::Duration::ZERO);
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    assert!(store.has_committed_row(1), "kept for the older snapshot");
    let end = ended(&mut old, "INSERT INTO t VALUES (1, 0, 9)");
    assert_eq!(end, "write_conflict");
}

/// A snapshot begun while a delete's commit is in flight, with a later
/// commit complete, still sees the row after the delete completes: the cut
/// leaves out the delete's sequence though it is below the cut's own
#[cfg(feature = "test-failpoints")]
#[test]
fn a_snapshot_begun_while_a_delete_commits_inserts_its_key_as_a_seen_row() {
    use std::sync::mpsc;
    use std::time::Duration;
    const WATCHDOG: Duration = Duration::from_secs(15);

    for place in PLACES {
        let (db, _dir) = open(place);
        let (published_tx, published_rx) = mpsc::channel();
        let (finish, finish_rx) = mpsc::channel::<()>();
        let writer = db.clone();
        let commit = std::thread::spawn(move || {
            let mut tx = writer.begin().unwrap();
            tx.execute("DELETE FROM t WHERE id = 1", ()).unwrap();
            stoolap::test_failpoints::before_commit_visible(move || {
                published_tx.send(()).unwrap();
                finish_rx.recv_timeout(WATCHDOG).unwrap();
            });
            tx.commit().unwrap();
        });
        published_rx.recv_timeout(WATCHDOG).unwrap();
        db.execute("INSERT INTO t VALUES (3, 30, 3)", ()).unwrap();
        let mut old = db
            .begin_with_isolation(IsolationLevel::SnapshotIsolation)
            .unwrap();
        let _: i64 = old.query_one("SELECT v FROM t WHERE id = 2", ()).unwrap();
        finish.send(()).unwrap();
        commit.join().unwrap();
        let seen: i64 = old.query_one("SELECT v FROM t WHERE id = 1", ()).unwrap();
        assert_eq!(seen, 10, "{place:?}: the snapshot sees the row");
        let end = ended(&mut old, "INSERT INTO t VALUES (1, 0, 9)");
        let want = match place {
            Place::Sealed => "write_conflict",
            _ => "1, write_conflict at commit",
        };
        assert_eq!(end, want, "{place:?}");
    }
}

/// An older snapshot's UPDATE of a parent key whose ON UPDATE CASCADE moves
/// a child's primary key to one a row deleted since held ends as the
/// child's INSERT of that key, and its conflict leaves parent and child as
/// they were
#[test]
fn an_older_snapshot_moving_a_child_key_by_its_parent_ends_as_an_insert() {
    for place in PLACES {
        let (db, _dir) = open_with(
            place,
            &[
                "CREATE TABLE p (id INTEGER PRIMARY KEY, code INTEGER UNIQUE)",
                "INSERT INTO p VALUES (1, 1), (2, 2)",
                "CREATE TABLE c (id INTEGER PRIMARY KEY REFERENCES p (code) ON UPDATE CASCADE)",
                "INSERT INTO c VALUES (1), (2)",
            ],
        );
        let mut old = after_a_commit(
            &db,
            IsolationLevel::SnapshotIsolation,
            "DELETE FROM c WHERE id = 1; UPDATE p SET code = 5 WHERE id = 1",
        );
        let end = ended(&mut old, "UPDATE p SET code = 1 WHERE id = 2");
        let want = match place {
            Place::Sealed => "write_conflict",
            _ => "1, write_conflict at commit",
        };
        assert_eq!(end, want, "{place:?}");
        if place == Place::Sealed {
            // The statement is undone and the transaction reads as before it
            let code: i64 = old
                .query_one("SELECT code FROM p WHERE id = 2", ())
                .unwrap();
            let child: i64 = old
                .query_one("SELECT COUNT(*) FROM c WHERE id = 2", ())
                .unwrap();
            assert_eq!((code, child), (2, 1), "{place:?}, in the transaction");
        }
        let _ = old.rollback();
        let parent: Vec<(i64, i64)> = db
            .query("SELECT id, code FROM p ORDER BY id", ())
            .unwrap()
            .map(|row| {
                let row = row.unwrap();
                (row.get(0).unwrap(), row.get(1).unwrap())
            })
            .collect();
        let child: Vec<i64> = db
            .query("SELECT id FROM c ORDER BY id", ())
            .unwrap()
            .map(|row| row.unwrap().get(0).unwrap())
            .collect();
        assert_eq!(parent, [(1, 5), (2, 2)], "{place:?}");
        assert_eq!(child, [2], "{place:?}");
    }
}
