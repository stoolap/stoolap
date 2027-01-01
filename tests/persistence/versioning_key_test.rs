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

//! One key of a system-versioned table read AS OF TIMESTAMP: the one
//! version its history is asked for, and the order of the versions, which
//! that read rests on

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::Ordering;

use stoolap::core::Value;
use stoolap::executor::DeadlineSite;
use stoolap::storage::traits::Engine;
use stoolap::storage::volume::{manifest::table_dir_named, secondary::INDEX_PAGES};
use stoolap::test_failpoints::{self as fp, FailpointGuard};
use stoolap::{Database, Error};

use crate::oracle;

const RECORDED: oracle::Answers = crate::answers!("versioning_key");

const HOUR: i64 = 3_600_000_000_000;

const CREATE: &str = "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER) WITH SYSTEM VERSIONING";

/// Two small volumes are merged
fn open(dir: &Path) -> Database {
    let dsn = format!(
        "file://{}?checkpoint_interval=0&checkpoint_on_close=off&compact_threshold=2",
        dir.display()
    );
    Database::open(&dsn).unwrap_or_else(|e| panic!("the open failed: {e}"))
}

fn run(db: &Database, sql: &str) {
    db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
}

/// The numbers of `sql`, a TIMESTAMP as nanoseconds, `$1` a key and `$2` a
/// time
fn numbers(db: &Database, sql: &str, params: Vec<Value>) -> Result<Vec<i64>, Error> {
    let mut numbers = Vec::new();
    for row in db.query(sql, params)? {
        let row = row?;
        numbers.extend((0..row.len()).map(|at| match row.get_value(at) {
            Some(Value::Integer(n)) => *n,
            Some(Value::Timestamp(at)) => at.timestamp_nanos_opt().unwrap(),
            other => panic!("{sql}: {other:?}"),
        }));
    }
    Ok(numbers)
}

const READ: &str = "SELECT id, n, valid_from FROM t AS OF TIMESTAMP $2 WHERE id = $1";

fn read(db: &Database, key: i64, time: i64) -> Result<Vec<i64>, Error> {
    numbers(db, READ, vec![Value::Integer(key), Value::Integer(time)])
}

fn check_index_reads<T>(db: &Database, expected: &[(&str, u64)], query: impl FnOnce() -> T) -> T {
    let snapshot = || {
        let rows = db.query("PRAGMA index_read_stats", ()).unwrap();
        let names = rows.columns().to_vec();
        let row = rows.into_iter().next().unwrap().unwrap();
        names
            .into_iter()
            .enumerate()
            .map(|(at, name)| (name, row.get::<i64>(at).unwrap()))
            .collect::<BTreeMap<_, _>>()
    };
    let before = snapshot();
    let thread = fp::thread_index_reads();
    let result = query();
    let after = snapshot();
    for (name, now) in fp::thread_index_reads() {
        let count = expected
            .iter()
            .find(|&&(key, _)| key == name)
            .map_or(0, |&(_, n)| n);
        assert_eq!(now - thread[name], count, "{name}: {expected:?}");
        assert!(
            after[name] - before[name] >= count as i64,
            "PRAGMA {name}: {expected:?}"
        );
    }
    result
}

#[test]
fn keyed_history_counts_side_file_reads_and_each_fallback() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    run(&db, CREATE);
    run(
        &db,
        "INSERT INTO t SELECT value * 2, value FROM generate_series(1, 2000)",
    );
    let since = numbers(&db, "SELECT MAX(valid_from) FROM t", Vec::new()).unwrap()[0];
    run(&db, "DELETE FROM t");
    run(&db, "PRAGMA CHECKPOINT");
    assert_eq!(db.engine().cold_volumes_for_test("t_history"), (1, 1));

    let loads = fp::volume_loads();
    check_index_reads(&db, &[("probes", 1), ("misses", 1)], || {
        let misses = fp::thread_index_reads()["misses"];
        for key in (3..4000).step_by(2) {
            assert!(read(&db, key, since).unwrap().is_empty());
            if fp::thread_index_reads()["misses"] > misses {
                return;
            }
        }
        panic!("no absent key passed the history volume's Bloom filter");
    });
    assert_eq!(
        fp::volume_loads(),
        loads,
        "a side file miss loaded the history"
    );

    let hit = |db: &Database| assert_eq!(read(db, 2, since).unwrap(), [2, 1, since]);
    let side = [
        ("probes", 1),
        ("candidates", 1),
        ("rows", 1),
        ("windows", 1),
    ];
    let mut cold = side.to_vec();
    cold.push(("reloads", 1));
    check_index_reads(&db, &cold, || hit(&db));
    assert_eq!(
        fp::volume_loads().0,
        loads.0 + 1,
        "a side file hit loads the history"
    );
    check_index_reads(&db, &side, || hit(&db));
    {
        let _restore = RestoreSideCache(INDEX_PAGES.stats().budget_bytes);
        run(&db, "PRAGMA INDEX_CACHE_MB = 0");
        check_index_reads(&db, &[("refused", 1)], || hit(&db));
    }
    db.close().unwrap();
    drop(db);
    remove_history_side_file(dir.path());
    let db = open(dir.path());
    check_index_reads(&db, &[("ineligible", 1)], || hit(&db));
}

fn remove_history_side_file(dir: &Path) {
    let history = table_dir_named(&dir.join("volumes"), "t_history").unwrap();
    let file = std::fs::read_dir(history)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| path.extension().is_some_and(|ext| ext == "sidx"))
        .unwrap();
    std::fs::remove_file(file).unwrap();
}

struct RestoreSideCache(u64);

impl Drop for RestoreSideCache {
    fn drop(&mut self) {
        INDEX_PAGES.set_budget_bytes(self.0);
    }
}

#[test]
fn a_history_walk_does_not_ask_for_a_version_after_the_time_range() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    run(&db, CREATE);
    run(&db, "INSERT INTO t VALUES (1, 0)");
    let from = numbers(&db, "SELECT valid_from FROM t WHERE id = 1", Vec::new()).unwrap()[0];
    run(&db, "DELETE FROM t WHERE id = 1");
    let to = numbers(
        &db,
        "SELECT valid_to FROM t_history WHERE id = 1",
        Vec::new(),
    )
    .unwrap()[0];
    let time = from + (to - from) / 2;
    run(&db, "INSERT INTO t VALUES (2, 0)");
    run(&db, "DELETE FROM t WHERE id = 2");
    run(&db, "PRAGMA CHECKPOINT");

    let asked = |db: &Database| {
        fp::take_key_versions_asked();
        let before = fp::thread_index_reads();
        assert!(read(db, 2, time).unwrap().is_empty());
        let after = fp::thread_index_reads();
        (
            fp::take_key_versions_asked(),
            after["probes"] - before["probes"],
            after["refused"] - before["refused"],
        )
    };
    let side = check_index_reads(&db, &[("probes", 1)], || asked(&db));
    let refused = {
        let _restore = RestoreSideCache(INDEX_PAGES.stats().budget_bytes);
        run(&db, "PRAGMA INDEX_CACHE_MB = 0");
        asked(&db)
    };
    db.close().unwrap();
    drop(db);
    remove_history_side_file(dir.path());
    let without = asked(&open(dir.path()));
    assert_eq!([side, refused, without], [(0, 1, 0), (0, 0, 1), (0, 0, 0)]);
}

/// `READ`, written by hand from the two tables
const UNION: &str = "SELECT id, n, valid_from FROM t WHERE id = $1 AND valid_from <= $2 \
                     UNION ALL SELECT id, n, valid_from FROM t_history \
                     WHERE id = $1 AND valid_from <= $2 AND valid_to > $2";

/// `READ` and the aggregates of its rows, each with the same written by hand
fn reads() -> Vec<(String, String)> {
    let mut reads = vec![(READ.to_string(), UNION.to_string())];
    for asked in ["COUNT(*)", "SUM(n)", "MIN(n)"] {
        reads.push((
            format!("SELECT {asked} AS a FROM t AS OF TIMESTAMP $2 WHERE id = $1"),
            format!("SELECT {asked} AS a FROM ({UNION}) AS u"),
        ));
    }
    reads
}

/// The answer of `sql`: the column names, then each row's types and values,
/// with a time as the place of its commit among `commits`
fn answer(db: &Database, sql: &str, key: i64, time: i64, commits: &[i64]) -> String {
    let time = Value::Timestamp(chrono::DateTime::from_timestamp_nanos(time));
    let rows = db.query(sql, vec![Value::Integer(key), time]).unwrap();
    let mut answer = rows.columns().join("|");
    for row in rows {
        for value in row.unwrap().as_row().iter() {
            let kind = value.data_type();
            answer += &match value {
                Value::Timestamp(at) => {
                    let at = at.timestamp_nanos_opt().unwrap();
                    format!(" {kind}:commit {}", commits.binary_search(&at).unwrap())
                }
                value => format!(" {kind}:{value}"),
            };
        }
    }
    answer
}

/// Reads keys 1 to 4 at each time a version of theirs begins or ends and
/// just before it; one read asks no more than `most` versions
fn check(db: &Database, since: i64, most: usize, when: &str) {
    let mut times = numbers(
        db,
        "SELECT valid_from, valid_to FROM t_history UNION ALL SELECT valid_from, valid_from FROM t",
        Vec::new(),
    )
    .unwrap();
    times.sort_unstable();
    times.dedup();
    // Every one of the last, where the small keys changed, some of the others
    let (step, last) = (times.len() / 40 + 1, times.len() - times.len().min(20));
    let kept = |at: usize| at >= last || at.is_multiple_of(step);
    let asked_at: Vec<(String, i64)> = (times.iter().enumerate())
        .filter(|(at, _)| kept(*at))
        .flat_map(|(at, &time)| {
            [
                (format!("before commit {at}"), time - 1),
                (format!("commit {at}"), time),
            ]
        })
        .filter(|(_, time)| *time >= since)
        .collect();
    for (read, union) in reads() {
        for key in 1..=4 {
            let answers = |sql: &str, most: usize| -> Vec<String> {
                let answer = |(at, time): &(String, i64)| {
                    fp::take_key_versions_asked();
                    let answer = answer(db, sql, key, *time, &times);
                    let asked = fp::take_key_versions_asked();
                    assert!(asked <= most, "{when}: key {key} asked {asked} versions");
                    format!("{at}: {answer}")
                };
                asked_at.iter().map(answer).collect()
            };
            let given = Ok(answers(&read, most));
            let name = format!("{read}, key {key}, {when}");
            let confirm = || Ok(answers(&union, usize::MAX));
            let wrong = oracle::check_confirmed(&RECORDED, &name, &given, confirm);
            assert_eq!(wrong, None);
        }
        let sql = format!("EXPLAIN ANALYZE {read}");
        let params = vec![Value::Integer(1), Value::Integer(since)];
        let plan: Vec<String> = (db.query(&sql, params).unwrap())
            .map(|line| line.unwrap().get(0).unwrap())
            .collect();
        let taken = plan.iter().any(|line| line.contains("as_of.key_version"));
        assert!(taken, "{when}: {plan:?}");
    }
}

/// Key 1 with many versions, key 2 with a few, key 3 deleted and back, and
/// key 4 never there
#[test]
fn a_key_at_a_time_is_one_version_wherever_its_history_stands() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let mut db = open(dir.path());
    run(&db, CREATE);
    run(&db, "INSERT INTO t VALUES (1, 0), (2, 0), (3, 0)");
    let since = numbers(&db, "SELECT MAX(valid_from) FROM t", Vec::new()).unwrap()[0];
    let change = |db: &Database| {
        for round in 0..150 {
            run(db, "UPDATE t SET n = n + 1 WHERE id = 1");
            if round == 50 {
                run(db, "UPDATE t SET n = n + 1 WHERE id <> 1");
            }
        }
        run(db, "DELETE FROM t WHERE id = 3");
        run(db, "UPDATE t SET n = n + 1 WHERE id = 1");
        run(db, "INSERT INTO t VALUES (3, 7)");
    };
    // A binary search over a few hundred versions
    let hot = 16;
    change(&db);
    check(&db, since, hot, "hot");
    let ids = fp::hot_index_ids_read();
    let lookups = fp::view_index_lookups();
    assert_eq!(read(&db, 1, since).unwrap(), [1, 0, since]);
    assert!(
        fp::hot_index_ids_read() > ids,
        "hot history did not read index ids"
    );
    assert!(
        fp::view_index_lookups() > lookups,
        "hot history did not use the statement view's index"
    );

    run(&db, "PRAGMA CHECKPOINT");
    // The side file and the order name the one
    check(&db, since, 1, "sealed");
    let side = fp::thread_index_reads();
    assert_eq!(read(&db, 1, since).unwrap(), [1, 0, since]);
    let sealed = fp::thread_index_reads();
    assert_eq!(
        sealed["probes"] - side["probes"],
        1,
        "sealed history did not probe the side file"
    );
    assert!(
        sealed["candidates"] > side["candidates"],
        "sealed history did not walk side candidates"
    );
    assert_eq!(
        sealed["rows"] - side["rows"],
        1,
        "the side file did not yield the sealed version"
    );

    change(&db);
    check(&db, since, hot + 1, "sealed and hot");
    run(&db, "PRAGMA CHECKPOINT");
    change(&db);
    run(&db, "PRAGMA CHECKPOINT");
    check(&db, since, 2, "sealed again and merged");
    db.close().unwrap();
    db = open(dir.path());
    check(&db, since, 2, "reopened");
    change(&db);
    check(&db, since, hot + 2, "reopened and changed");
}

/// The other conditions of the statement are asked of the version of the
/// time, and choose no other
#[test]
fn a_condition_does_not_choose_another_version_of_the_key() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    run(&db, CREATE);
    run(&db, "INSERT INTO t VALUES (1, 0)");
    let since = numbers(&db, "SELECT MAX(valid_from) FROM t", Vec::new()).unwrap()[0];
    for _ in 0..5 {
        run(&db, "UPDATE t SET n = n + 1");
    }
    for sealed in [false, true] {
        if sealed {
            run(&db, "PRAGMA CHECKPOINT");
        }
        let version: &[i64] = &[1, 0, since];
        for (condition, want) in [
            ("n = 0", version),
            ("n = 1", &[]),
            ("n > 0", &[]),
            ("n < 9", version),
        ] {
            let sql = format!("{READ} AND {condition}");
            let params = vec![Value::Integer(1), Value::Integer(since)];
            let found = numbers(&db, &sql, params).unwrap();
            assert_eq!(found, want, "{condition}, sealed: {sealed}");
        }
    }
}

/// A seal and a commit that land between the hot rows and the volumes of a
/// read leave its answer alone
#[test]
fn a_seal_or_a_commit_inside_the_read_does_not_change_it() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    run(&db, CREATE);
    run(&db, "INSERT INTO t VALUES (1, 0)");
    let last = || numbers(&db, "SELECT MAX(valid_from) FROM t", Vec::new()).unwrap()[0];
    let since = last();
    run(&db, "UPDATE t SET n = 1");
    let first = last();
    run(&db, "PRAGMA CHECKPOINT");
    run(&db, "UPDATE t SET n = 2");
    let middle = last() - 1;
    for (time, want) in [(since, [1, 0, since]), (middle, [1, 1, first])] {
        for change in ["PRAGMA CHECKPOINT", "UPDATE t SET n = n + 1"] {
            run(&db, "UPDATE t SET n = n + 1");
            let other = db.clone();
            let ran = std::rc::Rc::new(std::cell::Cell::new(false));
            let seen = std::rc::Rc::clone(&ran);
            fp::after_hot_rows_taken(move || {
                std::thread::spawn(move || run(&other, change))
                    .join()
                    .unwrap();
                seen.set(true);
            });
            assert_eq!(read(&db, 1, time).unwrap(), want, "{change}");
            assert!(ran.get(), "{change} did not run inside the read");
        }
    }
}

/// An index keeps the ids of a key in pages of 512: of 2,000 hot versions a
/// read takes the ids of about one page
#[test]
fn a_long_hot_history_is_read_by_a_page_of_its_ids() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    run(&db, CREATE);
    run(&db, "INSERT INTO t VALUES (1, 0), (2, 0)");
    for _ in 0..2_000 {
        run(&db, "UPDATE t SET n = n + 1 WHERE id = 1");
    }
    run(&db, "DELETE FROM t WHERE id = 1");
    let versions = versions(&db).remove(&1).unwrap();
    assert_eq!(versions.len(), 2_001);
    for (n, &(_, from, to)) in (0..).zip(&versions) {
        let (ids, lookups) = (fp::hot_index_ids_read(), fp::view_index_lookups());
        assert_eq!(read(&db, 1, from).unwrap(), [1, n, from]);
        assert!(
            fp::view_index_lookups() > lookups,
            "version {n}: the view's index did not answer"
        );
        let ids = fp::hot_index_ids_read() - ids;
        assert!((1..=2 * 512).contains(&ids), "version {n} took {ids} ids");
        if n == 2_000 {
            assert!(read(&db, 1, to).unwrap().is_empty(), "after the delete");
        }
    }
    let before = versions[0].1 - 1;
    assert!(read(&db, 1, before).unwrap().is_empty());
}

fn change_key_one(db: &Database, times: usize) {
    for _ in 0..times {
        run(db, "UPDATE t SET n = n + 1 WHERE id = 1");
    }
}

/// A history of several pages gives the recorded answers
#[test]
fn a_key_of_several_id_pages_gives_the_recorded_answers() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    run(&db, CREATE);
    run(&db, "INSERT INTO t VALUES (1, 0), (2, 0), (3, 0)");
    let since = numbers(&db, "SELECT MAX(valid_from) FROM t", Vec::new()).unwrap()[0];
    change_key_one(&db, 1_300);
    run(&db, "UPDATE t SET n = n + 1 WHERE id <> 1");
    run(&db, "DELETE FROM t WHERE id = 3");
    run(&db, "INSERT INTO t VALUES (3, 7)");
    let paged = std::rc::Rc::new(std::cell::Cell::new(false));
    let seen = std::rc::Rc::clone(&paged);
    fp::before_key_page_read(move || seen.set(true));
    // The bounds of three pages, then one page
    check(&db, since, 16, "hot in pages");
    assert!(paged.get(), "no read took a page of the key's ids");
}

/// A seal that takes the key's hot versions away inside the index lookup,
/// between its two reads of the ids or after them, leaves the answer alone
#[test]
fn a_seal_inside_the_index_lookup_does_not_change_the_read() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    run(&db, CREATE);
    run(&db, "INSERT INTO t VALUES (1, 0), (2, 0)");
    // While the history has no volume a read holds its seal fence
    run(&db, "DELETE FROM t WHERE id = 2");
    run(&db, "PRAGMA CHECKPOINT");
    let history = db.engine().get_version_store("t_history").unwrap();
    for (round, between_reads) in [true, false].into_iter().enumerate() {
        change_key_one(&db, 1_100);
        let n = round * 1_100 + 700;
        let from = versions(&db)[&1][n].1;
        let left = std::rc::Rc::new(std::cell::Cell::new(None));
        let (other, seen, store) = (db.clone(), left.clone(), history.clone());
        let seal = move || {
            let before = store.committed_row_count();
            std::thread::spawn(move || run(&other, "PRAGMA CHECKPOINT"))
                .join()
                .unwrap();
            seen.set(Some((before, store.committed_row_count())));
        };
        match between_reads {
            true => fp::before_key_page_read(seal),
            false => fp::before_removal_history_read(seal),
        }
        assert_eq!(read(&db, 1, from).unwrap(), [1, n as i64, from]);
        assert_eq!(left.get(), Some((1_100, 0)), "hot before and after");
    }
}

/// Commits that add a page of versions of the key after its page bounds are
/// read and before its ids are leave the answer alone
#[test]
fn commits_between_the_reads_of_a_keys_ids_do_not_change_it() {
    const MORE: usize = 600;
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    run(&db, CREATE);
    run(&db, "INSERT INTO t VALUES (1, 0)");
    change_key_one(&db, 1_100);
    // The last page's first version answers from its bound; past it the read
    // takes every id to the end, the new ones too
    for place in ["before the bound", "the bound", "after the bound", "newest"] {
        let held = versions(&db).remove(&1).unwrap();
        let bound = (held.len() - 1) / 512 * 512;
        let (n, added) = match place {
            "before the bound" => (bound - 1, 0),
            "the bound" => (bound, 0),
            "after the bound" => (bound + 1, MORE),
            _ => (held.len() - 1, MORE),
        };
        let from = held[n].1;
        let ids_read = |more: usize| {
            let ran = std::rc::Rc::new(std::cell::Cell::new(false));
            let (other, seen) = (db.clone(), ran.clone());
            fp::before_key_page_read(move || {
                std::thread::spawn(move || change_key_one(&other, more))
                    .join()
                    .unwrap();
                seen.set(true);
            });
            let (ids, lookups) = (fp::hot_index_ids_read(), fp::view_index_lookups());
            assert_eq!(read(&db, 1, from).unwrap(), [1, n as i64, from], "{place}");
            assert!(ran.get(), "{place}: nothing ran between the reads");
            assert!(
                fp::view_index_lookups() > lookups,
                "{place}: the view's index did not answer"
            );
            fp::hot_index_ids_read() - ids
        };
        let quiet = ids_read(0);
        assert_eq!(ids_read(MORE), quiet + added, "{place}: ids read");
    }
}

/// Versions committed after the read began stand among the hot ones it
/// searches, and it steps past them
#[test]
fn commits_after_the_read_began_leave_its_search_alone() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    run(&db, CREATE);
    run(&db, "INSERT INTO t VALUES (1, 0)");
    for _ in 0..3 {
        run(&db, "UPDATE t SET n = n + 1");
    }
    let mut times = numbers(&db, "SELECT valid_from FROM t_history", Vec::new()).unwrap();
    times.sort_unstable();
    assert_eq!(times.len(), 3);
    for (n, time) in (0..).zip(times) {
        let want = [1, n, time];
        let other = db.clone();
        let ran = std::rc::Rc::new(std::cell::Cell::new(false));
        let seen = std::rc::Rc::clone(&ran);
        fp::before_history_read(move || {
            std::thread::spawn(move || (0..20).for_each(|_| run(&other, "UPDATE t SET n = n + 1")))
                .join()
                .unwrap();
            seen.set(true);
        });
        assert_eq!(read(&db, 1, time).unwrap(), want);
        assert!(ran.get(), "no commit landed inside the read");
    }
}

/// A read of a key's history ends at its deadline, hot and sealed
#[test]
fn a_read_of_a_key_ends_at_its_deadline() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    run(&db, CREATE);
    run(&db, "INSERT INTO t VALUES (1, 0)");
    let since = numbers(&db, "SELECT MAX(valid_from) FROM t", Vec::new()).unwrap()[0];
    let sql = format!("SELECT n FROM t AS OF TIMESTAMP {since} WHERE id = 1");
    let timed = |sql: &str| -> Result<usize, Error> {
        let rows = db.query_with_timeout(sql, (), 3_600_000)?;
        rows.map(|row| row.map(|_| 1)).sum()
    };
    for (more, sealed) in [(20, false), (1_200, false), (0, true)] {
        for _ in 0..more {
            run(&db, "UPDATE t SET n = n + 1");
        }
        if sealed {
            run(&db, "PRAGMA CHECKPOINT");
        }
        assert_eq!(timed(&sql), Ok(1));
        let taken = sql.clone();
        fp::before_history_read(|| fp::pass_deadline_at_here(DeadlineSite::StorageRead));
        let stopped = timed(&taken);
        fp::keep_deadlines();
        assert_eq!(stopped, Err(Error::QueryCancelled), "sealed: {sealed}");
    }
}

/// The history's rows as (key, row id, valid_from, valid_to)
fn versions(db: &Database) -> BTreeMap<i64, Vec<(i64, i64, i64)>> {
    let tx = db.engine().begin_transaction().unwrap();
    let rows = (tx.get_table("t_history").unwrap())
        .collect_all_rows(None)
        .unwrap();
    let nanos = |value: Option<&Value>| match value {
        Some(Value::Timestamp(at)) => at.timestamp_nanos_opt().unwrap(),
        other => panic!("{other:?}"),
    };
    let mut versions: BTreeMap<i64, Vec<_>> = BTreeMap::new();
    for (row_id, row) in rows.iter() {
        let Some(&Value::Integer(key)) = row.get(0) else {
            panic!("{row:?}");
        };
        let version = (*row_id, nanos(row.get(2)), nanos(row.get(3)));
        versions.entry(key).or_default().push(version);
    }
    versions.values_mut().for_each(|held| held.sort_unstable());
    versions
}

/// The rule a read of one key rests on: among a key's versions the end
/// rises with the row id, and no version begins before the one before it
/// ended
fn in_order(db: &Database, count: usize, when: &str) {
    let versions = versions(db);
    let held: usize = versions.values().map(Vec::len).sum();
    assert_eq!(held, count, "{when}");
    for (key, versions) in versions {
        for (row_id, from, to) in &versions {
            assert!(from < to, "{when}: row {row_id} of key {key} is of no time");
        }
        for pair in versions.windows(2) {
            let ((_, _, ended), (_, from, to)) = (pair[0], pair[1]);
            assert!(ended < to && ended <= from, "{when}: key {key}: {pair:?}");
        }
    }
}

#[test]
fn a_keys_versions_end_in_the_order_of_their_row_ids() {
    const WRITERS: i64 = 4;
    const EACH: usize = 40;
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let mut db = open(dir.path());
    run(&db, CREATE);
    run(&db, "INSERT INTO t VALUES (1, 0), (2, 0), (3, 0)");
    // Every writer changes every key; one that lost a row to another tries
    // again
    let write = |db: &Database| {
        std::thread::scope(|scope| {
            for writer in 0..WRITERS {
                let db = db.clone();
                scope.spawn(move || {
                    for round in 0..EACH as i64 {
                        let key = (writer + round) % 3 + 1;
                        let sql = format!("UPDATE t SET n = n + 1 WHERE id = {key}");
                        while let Err(error) = db.execute(&sql, ()) {
                            let conflict = matches!(error, Error::WriteConflict { .. });
                            assert!(conflict, "{sql}: {error}");
                        }
                    }
                });
            }
        });
        WRITERS as usize * EACH
    };
    let mut count = write(&db);
    in_order(&db, count, "after concurrent commits");

    run(&db, "BEGIN");
    run(&db, "UPDATE t SET n = -1");
    run(&db, "ROLLBACK");
    fp::before_commit_marker(|| fp::WAL_WRITE_FAIL.store(true, Ordering::Release));
    assert!(db.execute("UPDATE t SET n = -1", ()).is_err());
    fp::WAL_WRITE_FAIL.store(false, Ordering::Release);
    // A log whose write failed takes no more until it is opened again
    let _ = db.close();
    db = open(dir.path());
    count += write(&db);
    in_order(&db, count, "after commits that were undone");

    run(&db, "PRAGMA CHECKPOINT");
    count += write(&db);
    db.close().unwrap();
    fp::COMMIT_CLOCK_SHIFT.store(-HOUR, Ordering::Release);
    db = open(dir.path());
    in_order(&db, count, "reopened with the clock set back");
    count += write(&db);
    in_order(&db, count, "after commits with the clock set back");

    let merged = std::rc::Rc::new(std::cell::Cell::new(false));
    let seen = std::rc::Rc::clone(&merged);
    fp::after_compaction_published(move || seen.set(true));
    run(&db, "PRAGMA CHECKPOINT");
    count += write(&db);
    run(&db, "PRAGMA CHECKPOINT");
    assert!(merged.get(), "no volumes were merged");
    in_order(&db, count, "after a compaction");
    db.close().unwrap();
    fp::COMMIT_CLOCK_SHIFT.store(0, Ordering::Release);
}
