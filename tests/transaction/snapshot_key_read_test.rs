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
            "file://{}?checkpoint_interval=3600&sync_mode=full",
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

/// An older snapshot's INSERT of key 1 and its upserts end as they did
/// before key writes saw the snapshot's row, also over a row deleted and
/// inserted again since: the key check judges the key's newest write
#[test]
fn an_older_snapshot_inserting_the_key_ends_as_before() {
    let between = [
        ("deleted", BETWEEN[0]),
        ("changed", BETWEEN[1]),
        (
            "inserted again",
            "DELETE FROM t WHERE id = 1; INSERT INTO t VALUES (1, 50, 5)",
        ),
    ];
    const INSERT: &str = "INSERT INTO t VALUES (1, 0, 9)";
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
        for (name, sql) in between {
            for (kind, clause) in &inserts {
                let (db, _dir) = open(place);
                let mut old = after_a_commit(&db, IsolationLevel::SnapshotIsolation, sql);
                let end = ended(&mut old, &format!("{INSERT}{clause}"));
                let _ = old.rollback();
                seen.push(format!("{place:?} {name}, {kind}: {end}"));
            }
        }
    }
    // As at 209c0fa3, before the change
    let conflict = "1, write_conflict at commit";
    let taken = "primary_key_constraint";
    let taken_at_commit = "1, primary_key_constraint at commit";
    let skipped = "0, committed";
    let want = [
        ("Memory deleted", [conflict, conflict, conflict, conflict]),
        ("Memory changed", [taken, conflict, skipped, skipped]),
        ("Memory inserted again", [taken, conflict, skipped, skipped]),
        ("Hot deleted", [conflict, conflict, conflict, conflict]),
        ("Hot changed", [taken, conflict, skipped, skipped]),
        ("Hot inserted again", [taken, conflict, skipped, skipped]),
        ("Sealed deleted", ["1, committed"; 4]),
        ("Sealed changed", [taken_at_commit; 4]),
        ("Sealed inserted again", [taken_at_commit; 4]),
    ];
    let want: Vec<String> = want
        .iter()
        .flat_map(|(case, ends)| {
            (inserts.iter().zip(ends)).map(move |((kind, _), end)| format!("{case}, {kind}: {end}"))
        })
        .collect();
    assert_eq!(seen, want);
}

/// A child row naming key 1 ends as before: the parent's newest write
/// decides, not the snapshot's row
#[test]
fn an_older_snapshot_naming_the_key_from_a_child_ends_as_before() {
    let child = ["CREATE TABLE c (id INTEGER PRIMARY KEY, p INTEGER REFERENCES t (id))"];
    for place in PLACES {
        // As at 209c0fa3: the parent's delete refuses the child
        for (between, want) in BETWEEN
            .iter()
            .zip(["foreign_key_violation", "1, committed"])
        {
            let (db, _dir) = open_with(place, &child);
            let mut old = after_a_commit(&db, IsolationLevel::SnapshotIsolation, between);
            let end = ended(&mut old, "INSERT INTO c VALUES (1, 1)");
            let _ = old.rollback();
            assert_eq!(end, want, "{place:?}, {between}");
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
