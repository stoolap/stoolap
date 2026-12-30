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

//! The decoded row-group column cache keeps a warm volume's decoded columns
//! between queries within its byte budget, answers the same rows as a fresh
//! decode, and steps aside when its budget is zero.

use std::sync::{Mutex, MutexGuard};
use stoolap::storage::volume::group_cache::{DECODED_GROUPS, DEFAULT_BUDGET_BYTES};
use stoolap::Database;

// The cache is one per process and `cargo test` runs these tests in one
// process, so each test takes this lock, starts from an empty cache and
// hands the default budget back when it is done.
static SERIAL: Mutex<()> = Mutex::new(());

struct Serial(#[allow(dead_code)] MutexGuard<'static, ()>);

fn serial() -> Serial {
    let guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    DECODED_GROUPS.set_budget_bytes(0);
    Serial(guard)
}

impl Drop for Serial {
    fn drop(&mut self) {
        DECODED_GROUPS.set_budget_bytes(0);
        DECODED_GROUPS.set_budget_bytes(DEFAULT_BUDGET_BYTES);
    }
}

fn ts(secs: i64) -> String {
    chrono::DateTime::from_timestamp(secs, 0)
        .unwrap()
        .format("%Y-%m-%d %H:%M:%S")
        .to_string()
}

fn stats(db: &Database) -> (i64, i64, i64, i64, i64) {
    let row = db
        .query("PRAGMA GROUP_CACHE_STATS", ())
        .unwrap()
        .next()
        .unwrap()
        .unwrap();
    (
        row.get::<i64>(0).unwrap(),
        row.get::<i64>(1).unwrap(),
        row.get::<i64>(2).unwrap(),
        row.get::<i64>(3).unwrap(),
        row.get::<i64>(4).unwrap(),
    )
}

fn ids(db: &Database, sql: &str) -> Vec<i64> {
    db.query(sql, ())
        .unwrap()
        .map(|r| r.unwrap().get::<i64>(0).unwrap())
        .collect()
}

/// A sealed table of 20 keys over 5,000 minutes, reopened so its columns are
/// compressed in memory
fn warm_table(dir: &tempfile::TempDir, name: &str) -> Database {
    let dsn = format!("file://{}/{name}", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    db.execute(
        "CREATE TABLE c (id INTEGER PRIMARY KEY AUTO_INCREMENT, t TIMESTAMP NOT NULL, \
         k TEXT NOT NULL, v INTEGER)",
        (),
    )
    .unwrap();
    let base = 1_709_251_200;
    let mut stmt = String::from("INSERT INTO c (t, k, v) VALUES ");
    for s in 0..5_000i64 {
        for k in 0..20 {
            if s > 0 || k > 0 {
                stmt.push(',');
            }
            stmt.push_str(&format!(
                "('{}', 'k{k}', {})",
                ts(base + s * 60),
                (s + k) % 100
            ));
        }
    }
    db.execute(&stmt, ()).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    drop(db);
    Database::open(&dsn).unwrap()
}

const LATEST: &str = "SELECT id FROM c WHERE k = 'k7' ORDER BY t DESC LIMIT 50";
/// Its filter is one the storage cannot run whole, so the rows are read
const SUMMARY: &str = "SELECT k, MAX(v), MIN(v) FROM c WHERE t >= '2024-03-03 00:00:00' \
     AND COALESCE(v, v) + 0 >= 0 GROUP BY k ORDER BY k";

#[test]
fn test_cache_keeps_decoded_groups_and_answers_the_same_rows() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = warm_table(&dir, "keeps");
    db.execute("PRAGMA GROUP_CACHE_MB = 64", ()).unwrap();
    let (_, bytes0, entries0, _, _) = stats(&db);

    let first = ids(&db, LATEST);
    let (_, bytes1, entries1, hits1, misses1) = stats(&db);
    assert!(entries1 > entries0 && bytes1 > bytes0, "nothing cached");
    assert!(misses1 > 0);

    let second = ids(&db, LATEST);
    let (_, bytes2, entries2, hits2, misses2) = stats(&db);
    assert_eq!(first, second);
    assert!(hits2 > hits1, "second run did not hit the cache");
    assert_eq!(misses2, misses1, "second run decoded again");
    assert_eq!((bytes2, entries2), (bytes1, entries1));

    // Another shape over the same groups reads them from the cache too
    let summary = db.query(SUMMARY, ()).unwrap().count();
    assert_eq!(summary, 20);
    let (_, _, _, hits3, _) = stats(&db);
    assert!(hits3 > hits2);
}

#[test]
fn test_cache_budget_bounds_the_bytes_and_zero_disables_it() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = warm_table(&dir, "budget");

    db.execute("PRAGMA GROUP_CACHE_MB = 1", ()).unwrap();
    let reference = ids(&db, LATEST);
    db.query(SUMMARY, ()).unwrap().count();
    let (budget, bytes, _, _, _) = stats(&db);
    assert_eq!(budget, 1024 * 1024);
    assert!(
        bytes <= budget + 4 * 1024 * 1024,
        "bytes {bytes} far past the budget"
    );
    assert_eq!(ids(&db, LATEST), reference);

    db.execute("PRAGMA GROUP_CACHE_MB = 0", ()).unwrap();
    let (budget, bytes, entries, _, _) = stats(&db);
    assert_eq!((budget, bytes, entries), (0, 0, 0));
    assert_eq!(ids(&db, LATEST), reference);
    let (_, _, entries, _, _) = stats(&db);
    assert_eq!(entries, 0, "a zero budget must not cache");

    db.execute("PRAGMA GROUP_CACHE_MB = 32", ()).unwrap();
    assert_eq!(ids(&db, "PRAGMA GROUP_CACHE_MB"), [32]);
}

/// The groups of one column share their dictionary, so the cache counts it
/// once and two groups fit a budget the dictionary alone nearly fills
#[test]
fn a_dictionary_shared_by_the_groups_is_counted_once() {
    use std::sync::Arc;
    use stoolap::common::SmartString;
    use stoolap::core::DataType;
    use stoolap::storage::volume::column::{ColumnData, ROW_GROUP_SIZE};
    use stoolap::storage::volume::writer::{CompressedBlockStore, LazyColumns};
    let _serial = serial();
    let rows = 2 * ROW_GROUP_SIZE;
    let dictionary: Arc<[SmartString]> = (0..10_000)
        .map(|i| SmartString::from(format!("{i:010}{}", "x".repeat(90))))
        .collect::<Vec<_>>()
        .into();
    let column = ColumnData::Dictionary {
        ids: (0..rows).map(|i| (i % 10_000) as u32).collect(),
        nulls: vec![false; rows],
        dictionary,
    };
    assert!(column.memory_size() < 2 * 1024 * 1024);
    let columns = LazyColumns::eager(vec![column], vec![DataType::Text]);
    let store = CompressedBlockStore::compress_columns(&columns, rows).unwrap();
    DECODED_GROUPS.set_budget_bytes(2 * 1024 * 1024);
    let first = store.group_column(0, 0).unwrap();
    let _second = store.group_column(0, 1).unwrap();
    let again = store.group_column(0, 0).unwrap();
    assert!(Arc::ptr_eq(&first, &again), "the first group was evicted");
}

/// A scan through a column mapping holds a group's columns across its
/// rows like a scan of the volume's own columns does, so two wide columns
/// that do not fit the cache together are decoded once per group
#[test]
fn a_scan_through_a_column_mapping_decodes_each_group_once() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}/mapped", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER, a JSON, b JSON)",
        (),
    )
    .unwrap();
    let mut stmt = String::from("INSERT INTO t VALUES ");
    for i in 1..=64 {
        if i > 1 {
            stmt.push(',');
        }
        let doc = format!("{{\"payload\":\"{i}{}\"}}", "x".repeat(10_000));
        stmt.push_str(&format!("({i}, 0, '{doc}', '{doc}')"));
    }
    db.execute(&stmt, ()).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    drop(db);
    let db = Database::open(&dsn).unwrap();
    db.execute("ALTER TABLE t ADD COLUMN z INTEGER DEFAULT 4", ())
        .unwrap();
    DECODED_GROUPS.set_budget_bytes(1 << 20);
    let before = DECODED_GROUPS.stats().misses;
    let mut rows = 0;
    for row in db.query("SELECT * FROM t WHERE id > 0", ()).unwrap() {
        let row = row.unwrap();
        rows += 1;
        assert_eq!(row.get::<i64>(4).unwrap(), 4);
        assert!(row
            .get::<String>(2)
            .unwrap()
            .contains(&format!("{rows}xxxx")));
    }
    assert_eq!(rows, 64);
    let misses = DECODED_GROUPS.stats().misses - before;
    // One group, four volume columns
    assert_eq!(misses, 4, "groups decoded {misses} times");
}

/// The columns of a sealed row the cache holds are taken under one lock, the
/// others decoded one by one, in either row group and beside an added column
#[cfg(feature = "test-failpoints")]
#[test]
fn a_sealed_row_takes_the_columns_held_under_one_lock() {
    use stoolap::test_failpoints::group_cache_locks;
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}/one_lock", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, a INTEGER, b TEXT, c FLOAT, d INTEGER, e TEXT)",
        (),
    )
    .unwrap();
    // Two row groups of 65,536
    db.execute(
        "INSERT INTO t SELECT value, value, 'b' || value, value / 2.0, value % 7, \
         'e' || (value % 11) FROM generate_series(1, 70000)",
        (),
    )
    .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    drop(db);
    let db = Database::open(&dsn).unwrap();
    db.execute("ALTER TABLE t ADD COLUMN z INTEGER DEFAULT 4", ())
        .unwrap();
    DECODED_GROUPS.set_budget_bytes(DEFAULT_BUDGET_BYTES);
    // The locks, hits and misses of `run`
    let cost = |run: &dyn Fn()| {
        let stats = DECODED_GROUPS.stats();
        let locks = group_cache_locks();
        run();
        let taken = group_cache_locks() - locks;
        let now = DECODED_GROUPS.stats();
        (taken, now.hits - stats.hits, now.misses - stats.misses)
    };
    let update = |id: i64| {
        cost(&|| {
            let changed = db.execute("UPDATE t SET a = a + 1 WHERE id = $1", (id,));
            assert_eq!(changed.unwrap(), 1);
        })
    };
    let row = |id: i64| {
        let sql = "SELECT a, b, c, d, e, z FROM t WHERE id = $1";
        let row = db.query(sql, (id,)).unwrap().next().unwrap().unwrap();
        (
            row.get::<i64>(0).unwrap(),
            row.get::<String>(1).unwrap(),
            row.get::<f64>(2).unwrap(),
            row.get::<i64>(3).unwrap(),
            row.get::<String>(4).unwrap(),
            row.get::<i64>(5).unwrap(),
        )
    };
    for (first, second, a, b, c, d, e) in [
        (5, 6, 7, "b6", 3.0, 6, "e6"),
        (69_999, 70_000, 70_001, "b70000", 35_000.0, 0, "e7"),
    ] {
        let (_, hits, misses) = update(first);
        assert_eq!((hits, misses), (0, 5), "row {first}");
        // A key SELECT of the sealed row, then its UPDATE
        let sealed = (a - 1, b.to_string(), c, d, e.to_string(), 4);
        let read = cost(&|| assert_eq!(row(second), sealed));
        assert_eq!(read, (1, 5, 0), "row {second}");
        assert_eq!(update(second), (1, 5, 0), "row {second}");
        assert_eq!(row(second), (a, b.to_string(), c, d, e.to_string(), 4));
    }
    // Only b is held: the row takes it and decodes the other four
    DECODED_GROUPS.set_budget_bytes(0);
    DECODED_GROUPS.set_budget_bytes(DEFAULT_BUDGET_BYTES);
    let b: String = db.query_one("SELECT b FROM t WHERE id = 7", ()).unwrap();
    assert_eq!(b, "b7");
    let (_, hits, misses) = update(7);
    assert_eq!((hits, misses), (1, 4));
    assert_eq!(row(7), (8, "b7".to_string(), 3.5, 0, "e7".to_string(), 4));
}

/// A key read of a row wider than 32 columns takes one lock for each 32 of
/// them, and every column its own value
#[cfg(feature = "test-failpoints")]
#[test]
fn a_sealed_row_of_seventy_columns_takes_three_locks() {
    use stoolap::test_failpoints::group_cache_locks;
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}/seventy", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    let columns: String = (1..70).map(|c| format!(", c{c} INTEGER")).collect();
    let values: String = (1..70).map(|c| format!(", value * {c}")).collect();
    db.execute(
        &format!("CREATE TABLE t (id INTEGER PRIMARY KEY{columns})"),
        (),
    )
    .unwrap();
    db.execute(
        &format!("INSERT INTO t SELECT value{values} FROM generate_series(1, 100)"),
        (),
    )
    .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    drop(db);
    let db = Database::open(&dsn).unwrap();
    db.execute("ALTER TABLE t ADD COLUMN z INTEGER DEFAULT 4", ())
        .unwrap();
    DECODED_GROUPS.set_budget_bytes(DEFAULT_BUDGET_BYTES);
    let read = |id: i64| {
        let mut rows = db.query("SELECT * FROM t WHERE id = $1", (id,)).unwrap();
        let row = rows.next().unwrap().unwrap();
        for c in 1..70 {
            assert_eq!(row.get::<i64>(c as usize).unwrap(), id * c, "column c{c}");
        }
        assert_eq!(
            (row.get::<i64>(0).unwrap(), row.get::<i64>(70).unwrap()),
            (id, 4)
        );
    };
    read(5);
    let locks = group_cache_locks();
    read(6);
    assert_eq!(group_cache_locks() - locks, 3);
}

/// A cold table of wide columns, sealed and reopened, under a cache too
/// small for a group of them
fn wide_table(dir: &tempfile::TempDir) -> (Database, String) {
    let dsn = format!("file://{}/wide", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER, a JSON, b JSON, c JSON)",
        (),
    )
    .unwrap();
    let mut stmt = String::from("INSERT INTO t VALUES ");
    for i in 1..=64 {
        if i > 1 {
            stmt.push(',');
        }
        let doc = format!("{{\"payload\":\"{i}{}\"}}", "x".repeat(10_000));
        stmt.push_str(&format!("({i}, {}, '{doc}', '{doc}', '{doc}')", i % 3));
    }
    db.execute(&stmt, ()).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    drop(db);
    (Database::open(&dsn).unwrap(), dsn)
}

/// A projection over a cold table decodes the columns it reads and the
/// filter's, not the volume's every column
#[test]
fn a_projected_scan_decodes_only_the_columns_it_reads() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let (db, _) = wide_table(&dir);
    DECODED_GROUPS.set_budget_bytes(1 << 20);
    let before = DECODED_GROUPS.stats().misses;
    let mut rows = 0;
    let mut sum = 0;
    for row in db.query("SELECT id, a FROM t WHERE k >= 1", ()).unwrap() {
        let row = row.unwrap();
        rows += 1;
        let id = row.get::<i64>(0).unwrap();
        sum += id;
        assert!(row.get::<String>(1).unwrap().contains(&format!("{id}xxxx")));
    }
    assert_eq!(rows, 43);
    assert_eq!(sum, (1..=64).filter(|i| i % 3 >= 1).sum::<i64>());
    let misses = DECODED_GROUPS.stats().misses - before;
    // One group: id, a and the filter's k
    assert_eq!(misses, 3, "groups decoded {misses} times");

    // A column added after the seal comes from its default, the filter's
    // column and the projected one from the volume
    db.execute("ALTER TABLE t ADD COLUMN z INTEGER DEFAULT 4", ())
        .unwrap();
    DECODED_GROUPS.set_budget_bytes(0);
    DECODED_GROUPS.set_budget_bytes(1 << 20);
    let before = DECODED_GROUPS.stats().misses;
    let mut rows = 0;
    for row in db.query("SELECT id, z FROM t WHERE k = 0", ()).unwrap() {
        let row = row.unwrap();
        rows += 1;
        assert_eq!(row.get::<i64>(1).unwrap(), 4);
    }
    assert_eq!(rows, 21);
    let misses = DECODED_GROUPS.stats().misses - before;
    assert_eq!(misses, 2, "groups decoded {misses} times");

    // A filter the storage cannot take whole reads every column it needs
    let count: i64 = db
        .query_one(
            "SELECT COUNT(*) FROM (SELECT id, a FROM t WHERE k >= 1 AND LENGTH(b) > 5)",
            (),
        )
        .unwrap();
    assert_eq!(count, 43);
}

/// An aggregate, a grouped or an ordered statement over a cold table
/// decodes the columns its expressions and its filter name; one that
/// reads something a name cannot stand for decodes every column
#[test]
fn a_statement_with_expressions_decodes_only_the_columns_it_names() {
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let (db, _) = wide_table(&dir);
    let expect = |sql: &str, blocks: u64| {
        DECODED_GROUPS.set_budget_bytes(0);
        DECODED_GROUPS.set_budget_bytes(1 << 20);
        let before = DECODED_GROUPS.stats().misses;
        let rows: Vec<Vec<String>> = db
            .query(sql, ())
            .unwrap()
            .map(|r| {
                let r = r.unwrap();
                (0..r.len())
                    .map(|i| r.get::<String>(i).unwrap_or_default())
                    .collect()
            })
            .collect();
        let misses = DECODED_GROUPS.stats().misses - before;
        assert_eq!(misses, blocks, "{sql}: groups decoded {misses} times");
        rows
    };
    // COUNT(*) and a sum under FILTER, which the scan reads: the filter's k,
    // the sum's id and k
    let rows = expect(
        "SELECT COUNT(*), SUM(ABS(id * k)) FILTER (WHERE id > 0) FROM t WHERE k >= 1",
        2,
    );
    assert_eq!(rows[0][0], "43");
    let sum: i64 = (1..=64i64)
        .filter(|i| i % 3 >= 1)
        .map(|i| i * (i % 3))
        .sum();
    assert_eq!(rows[0][1], sum.to_string());
    // COUNT(*) alone takes the deferred aggregation over the volume's own
    // arrays, outside the group cache
    let count: i64 = db
        .query_one("SELECT COUNT(*) FROM t WHERE k >= 1", ())
        .unwrap();
    assert_eq!(count, 43);
    // So does a grouped count under a filter the storage runs whole
    let rows = expect(
        "SELECT k, COUNT(*) FROM t WHERE k >= 0 GROUP BY k ORDER BY k",
        0,
    );
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0], vec!["0".to_string(), "21".to_string()]);
    // ORDER BY names its columns
    let rows = expect("SELECT id * 2 AS d FROM t WHERE k = 2 ORDER BY d DESC", 2);
    assert_eq!(rows.len(), 21);
    assert_eq!(rows[0][0], "124");
    // An uncorrelated subquery in the SELECT list is read as a value, and
    // the count beside it takes the volume's arrays as it does alone
    let rows = expect(
        "SELECT COUNT(*), (SELECT MAX(k) FROM t) FROM t WHERE k >= 1",
        0,
    );
    assert_eq!(rows[0], vec!["43".to_string(), "2".to_string()]);
    // A correlated subquery in the filter reads every column
    let rows = expect(
        "SELECT COUNT(*) FROM t WHERE k >= 1 AND EXISTS (SELECT 1 FROM t AS s WHERE s.id = t.id + 100)",
        5,
    );
    assert_eq!(rows[0][0], "0");
    // A GROUPING SETS key absent from the SELECT list is read all the same
    let rows = expect(
        "SELECT SUM(id) FROM t WHERE id > 0 GROUP BY GROUPING SETS ((k)) HAVING SUM(id) > 0 ORDER BY 1",
        2,
    );
    let mut sums: Vec<i64> = (0..3)
        .map(|g| (1..=64i64).filter(|i| i % 3 == g).sum())
        .collect();
    sums.sort();
    assert_eq!(
        rows.iter().map(|r| r[0].clone()).collect::<Vec<_>>(),
        sums.iter().map(|s| s.to_string()).collect::<Vec<_>>()
    );
    // A JSON column the expression reads is decoded with it
    let rows = expect("SELECT COUNT(*) FROM t WHERE k >= 1 AND LENGTH(a) > 5", 2);
    assert_eq!(rows[0][0], "43");
}
