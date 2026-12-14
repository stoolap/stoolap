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

//! A row inserted again with the same id while deleted-row GC runs is seen
//! by keyed reads as soon as it commits, not only once GC finishes

use std::rc::Rc;
use std::time::Duration;

use stoolap::test_failpoints as fp;
use stoolap::Database;

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    BTree,
    Unique,
    Hash,
}

impl Kind {
    fn ddl(self) -> &'static str {
        match self {
            Kind::BTree => "CREATE INDEX ok ON o(k)",
            Kind::Unique => "CREATE UNIQUE INDEX ok ON o(k)",
            Kind::Hash => "CREATE INDEX ok ON o(k) USING HASH",
        }
    }

    /// The key read path a point read on k takes
    fn get(self) -> &'static str {
        match self {
            Kind::Unique => "unique_get",
            Kind::BTree | Kind::Hash => "index_get",
        }
    }

    /// The path that answers the correlated count: on a file table (the
    /// memory DSN under test-filedb) a hash index leaves it to a scan
    fn correlated_count(self) -> Path {
        match self {
            Kind::Hash if cfg!(feature = "test-filedb") => Path::Aggregate("prepared_block"),
            _ => Path::Aggregate("index_count"),
        }
    }
}

/// How a read must be answered
#[derive(Clone, Copy)]
enum Path {
    Pk,
    Key(&'static str),
    Scan(&'static str),
    Aggregate(&'static str),
}

fn ints(db: &Database, sql: &str) -> Vec<i64> {
    db.query(sql, ())
        .unwrap()
        .map(|row| row.unwrap().get::<i64>(0).unwrap())
        .collect()
}

fn read(db: &Database, sql: &str, path: Path, expected: &[i64], when: &str) {
    fp::reset_scan_paths();
    fp::reset_key_read_paths();
    fp::reset_aggregate_paths();
    assert_eq!(ints(db, sql), expected, "{when}: {sql}");
    match path {
        Path::Pk => assert_eq!(
            fp::key_read_paths_taken(),
            ["pk_get"],
            "{when}: {sql}: {:?}",
            fp::scan_paths_taken()
        ),
        // A statement's first run reads through the index scan its plan
        // falls back to, later runs by the key
        Path::Key(name) => {
            let taken = (fp::key_read_paths_taken(), fp::scan_paths_taken());
            let by_key = taken.0 == [name] && !taken.1.contains(&"seq");
            let by_index_scan = taken.0.is_empty() && taken.1 == ["index"];
            assert!(by_key || by_index_scan, "{when}: {sql}: {taken:?}");
        }
        Path::Scan(name) => assert_eq!(fp::scan_paths_taken(), [name], "{when}: {sql}"),
        Path::Aggregate(name) => {
            let taken = (fp::aggregate_paths_taken(), fp::scan_paths_taken());
            assert!(taken.0.contains(&name), "{when}: {sql}: {taken:?}")
        }
    }
}

/// Every keyed read of row 1 next to the same read forced to a full scan
fn read_row_1(db: &Database, kind: Kind, when: &str) {
    let get = Path::Key(kind.get());
    let seq = Path::Scan("seq");
    let reads = [
        ("SELECT v FROM o WHERE k = 7", get, "k + 0 = 7", &[77][..]),
        (
            "SELECT v FROM o WHERE k = 7 LIMIT 1",
            get,
            "k + 0 = 7 LIMIT 1",
            &[77],
        ),
        (
            "SELECT COUNT(*) FROM o WHERE k = 7",
            Path::Scan("index"),
            "",
            &[1],
        ),
        (
            "SELECT v FROM o WHERE id = 1",
            Path::Pk,
            "id + 0 = 1",
            &[77],
        ),
        (
            "SELECT (SELECT COUNT(*) FROM o WHERE o.k = p.k) FROM p",
            kind.correlated_count(),
            "",
            &[1],
        ),
    ];
    for (sql, path, scanned, expected) in reads {
        read(db, sql, path, expected, when);
        if !scanned.is_empty() {
            let scan = format!("SELECT v FROM o WHERE {scanned}");
            read(db, &scan, seq, expected, when);
        }
    }
    read(
        db,
        "SELECT COUNT(*) FROM o WHERE k + 0 = 7",
        seq,
        &[1],
        when,
    );
    let scanned = "SELECT (SELECT COUNT(*) FROM o WHERE o.k + 0 = p.k) FROM p";
    read(db, scanned, seq, &[1], when);
    // The outer scan of p takes seq too, so the inner count is checked apart
    let taken = fp::aggregate_paths_taken();
    assert!(
        taken.contains(&"prepared_block") && !taken.contains(&"index_count"),
        "{when}: {scanned}: {taken:?}"
    );
}

/// A transaction that began before the reinsert sees no row 1
fn snapshot_misses_row_1(snapshot: &Database, when: &str) {
    for sql in [
        "SELECT v FROM o WHERE k = 7",
        "SELECT v FROM o WHERE k + 0 = 7",
        "SELECT v FROM o WHERE id = 1",
        "SELECT v FROM o WHERE id + 0 = 1",
    ] {
        assert_eq!(ints(snapshot, sql), [0; 0], "{when}: {sql}");
    }
    let count = "SELECT COUNT(*) FROM o WHERE k = 7";
    assert_eq!(ints(snapshot, count), [0], "{when}: {count}");
}

fn reinsert_during_gc(kind: Kind, delete: &str, deleted: i32, old_k: i64) {
    let _guard = fp::FailpointGuard::new();
    let dsn = format!(
        "memory://gc_reinsert_visibility_{}_{deleted}_{old_k}",
        kind as u8
    );
    let db = Database::open(&dsn).unwrap();
    db.execute(
        "CREATE TABLE o (id INTEGER PRIMARY KEY, k INTEGER, v INTEGER)",
        (),
    )
    .unwrap();
    db.execute(kind.ddl(), ()).unwrap();
    db.execute("CREATE TABLE p (k INTEGER)", ()).unwrap();
    db.execute("INSERT INTO p VALUES (7)", ()).unwrap();
    let rows = format!("INSERT INTO o VALUES (1, {old_k}, 10), (2, 8, 20), (3, 9, 30)");
    db.execute(&rows, ()).unwrap();
    // Enough other keys that the correlated count asks the index
    let filler: Vec<String> = (100..2100).map(|i| format!("({i}, {i}, 0)")).collect();
    db.execute(&format!("INSERT INTO o VALUES {}", filler.join(", ")), ())
        .unwrap();
    db.execute("ANALYZE o", ()).unwrap();
    assert_eq!(db.execute(delete, ()).unwrap(), deleted as i64);

    // Begun after the delete, so it does not hold the deleted rows
    // (a clone is another session, so the hook shares this one)
    let snapshot = Rc::new(db.clone());
    snapshot
        .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
        .unwrap();
    snapshot_misses_row_1(&snapshot, "before the reinsert");

    let writer = db.clone();
    let (reader, paused) = (db.clone(), Rc::clone(&snapshot));
    fp::after_gc_rows_removed(move || {
        let insert = "INSERT INTO o VALUES (1, 7, 77)";
        assert_eq!(writer.execute(insert, ()).unwrap(), 1);
        read_row_1(&reader, kind, "while GC is paused");
        snapshot_misses_row_1(&paused, "while GC is paused");
    });
    let reclaimed = db
        .engine()
        .get_version_store("o")
        .unwrap()
        .cleanup_deleted_rows(Duration::ZERO);
    assert_eq!(reclaimed, deleted);

    read_row_1(&db, kind, "after GC");
    snapshot_misses_row_1(&snapshot, "after GC");
    snapshot.execute("COMMIT", ()).unwrap();
}

fn all_deletes(kind: Kind) {
    for old_k in [5, 7] {
        reinsert_during_gc(kind, "DELETE FROM o WHERE id = 1", 1, old_k);
        reinsert_during_gc(kind, "DELETE FROM o WHERE id >= 1 AND id <= 2", 2, old_k);
    }
}

#[test]
fn a_row_reinserted_during_gc_is_seen_through_a_btree_index() {
    all_deletes(Kind::BTree);
}

#[test]
fn a_row_reinserted_during_gc_is_seen_through_a_unique_index() {
    all_deletes(Kind::Unique);
}

#[test]
fn a_row_reinserted_during_gc_is_seen_through_a_hash_index() {
    all_deletes(Kind::Hash);
}
