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

//! AS OF TIMESTAMP on a system-versioned table beside open transactions and
//! commits still completing: a read never shows half of a commit, and one
//! that also reads a table without system versioning is refused where the
//! two have no single answer

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::atomic::Ordering;
use std::sync::{mpsc, Arc, Once};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use stoolap::core::{Operator, Result as CoreResult, Value};
use stoolap::executor::DeadlineSite;
use stoolap::functions::{
    global_registry, FunctionDataType, FunctionInfo, FunctionSignature, FunctionType,
    ScalarFunction,
};
use stoolap::storage::expression::{
    AndExpr, ComparisonExpr, Expression, FunctionArg, FunctionExpr,
};
use stoolap::storage::traits::ScanAccess;
use stoolap::storage::Engine;
use stoolap::test_failpoints::{self as fp, FailpointGuard};
use stoolap::{Database, Error};

const WATCHDOG: Duration = Duration::from_secs(20);

/// Past every commit: a statement reads it as its own start
const NOW: i64 = i64::MAX;

fn run(db: &Database, sql: &str) {
    db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
}

fn read(db: &Database, sql: &str, params: Vec<Value>) -> Result<Vec<String>, Error> {
    db.query(sql, params)?
        .map(|row| {
            let row = row?;
            let cells = (0..row.len()).map(|at| row.get_value(at).unwrap().to_string());
            Ok(cells.collect::<Vec<_>>().join("|"))
        })
        .collect()
}

/// The rows of `sql`, whose every `$1` is `time`
fn at(db: &Database, sql: &str, time: i64) -> Result<Vec<String>, String> {
    read(db, sql, vec![Value::Integer(time)]).map_err(|e| e.to_string())
}

fn rows(db: &Database, sql: &str) -> Vec<String> {
    read(db, sql, Vec::new()).unwrap_or_else(|e| panic!("{sql}: {e}"))
}

fn nanos(db: &Database, sql: &str) -> i64 {
    let row = db.query(sql, ()).unwrap().next().unwrap().unwrap();
    match row.get_value(0) {
        Some(Value::Timestamp(at)) => at.timestamp_nanos_opt().unwrap(),
        other => panic!("{sql}: {other:?}"),
    }
}

/// The time row 1 of `v` began at
fn stamp(db: &Database) -> i64 {
    nanos(db, "SELECT valid_from FROM v WHERE id = 1")
}

const MIXED: &str = "SELECT v.n, d.n FROM v AS OF TIMESTAMP $1 \
                     JOIN d AS OF TIMESTAMP $1 ON v.id = d.id";
const VERSIONED: &str = "SELECT n FROM v AS OF TIMESTAMP $1";

/// `v`, system-versioned, and `d`, not: row (1, 0) in both
fn tables(db: &Database) {
    run(
        db,
        "CREATE TABLE v (id INTEGER PRIMARY KEY, n INTEGER) WITH SYSTEM VERSIONING",
    );
    run(db, "CREATE TABLE d (id INTEGER PRIMARY KEY, n INTEGER)");
    run(db, "INSERT INTO v VALUES (1, 0)");
    run(db, "INSERT INTO d VALUES (1, 0)");
}

/// The bounds a refused mixed read names, as the statement can be given
/// them: at or before the first, at or after the second once there is one
fn bounds(error: &str) -> (String, Option<String>) {
    let begins = "read at or before ";
    let rest = &error[error.find(begins).unwrap_or_else(|| panic!("{error}")) + begins.len()..];
    let (first, rest) = rest.split_once(", or ").unwrap();
    let last = rest.strip_prefix("at or after ").map(|last| {
        let (last, _) = last.split_once(": AS OF").unwrap();
        last.to_string()
    });
    (first.to_string(), last)
}

/// Runs `writes` on another thread, their COMMIT stopped between its stamp
/// and its visibility while `during` runs. `fails` breaks its marker
fn held_commit(db: &Database, writes: &[&str], fails: bool, during: impl FnOnce()) {
    let (stopped, reached) = mpsc::channel();
    // Dropped when `during` fails too, and the commit goes on
    let (go_on, resumed) = mpsc::channel::<()>();
    std::thread::scope(move |scope| {
        let writer = db.clone();
        let commit = scope.spawn(move || {
            run(&writer, "BEGIN");
            writes.iter().for_each(|sql| run(&writer, sql));
            fp::after_versioned_stamp(move || {
                stopped.send(()).unwrap();
                let _ = resumed.recv_timeout(WATCHDOG);
            });
            if fails {
                fp::before_commit_marker(|| fp::WAL_WRITE_FAIL.store(true, Ordering::Release));
            }
            let committed = writer.execute("COMMIT", ());
            fp::WAL_WRITE_FAIL.store(false, Ordering::Release);
            assert_eq!(committed.is_err(), fails, "{committed:?}");
        });
        reached.recv_timeout(WATCHDOG).unwrap();
        // The commit's completion gets a later time than its stamp
        std::thread::sleep(Duration::from_millis(2));
        during();
        drop(go_on);
        commit.join().unwrap();
    });
}

fn refuses_waits(what: &'static str) {
    fp::before_stamp_wait(move || panic!("{what} waited"));
}

#[test]
fn a_mixed_read_never_shows_half_of_a_commit() {
    let _guard = FailpointGuard::new();
    let db = Database::open("memory://versioning_as_of_overlap").unwrap();
    tables(&db);
    let first = RefCell::new(String::new());
    let writes = ["UPDATE v SET n = 1", "UPDATE d SET n = 1"];
    held_commit(&db, &writes, false, || {
        refuses_waits("a mixed read inside a commit");
        let error = read(&db, MIXED, vec![Value::Integer(NOW)]).unwrap_err();
        assert!(!error.is_retryable(), "{error}");
        let (before, after) = bounds(&error.to_string());
        assert_eq!(after, None, "{error}");
        // The bound as the message shows it
        let sql = MIXED.replace("$1", &format!("'{before}'"));
        assert_eq!(rows(&db, &sql), ["0|0"]);
        // Two values written differently are one time
        let values = vec![Value::Integer(NOW), Value::text("9999-12-31")];
        let two = MIXED.replacen("$1", "$2", 1);
        assert!(read(&db, &two, values).is_err());
        // The versioned table alone has an answer before the commit
        let sql = VERSIONED.replace("$1", &format!("'{before}'"));
        assert_eq!(rows(&db, &sql), ["0"]);
        *first.borrow_mut() = before;
    });
    let stamp = stamp(&db);
    refuses_waits("a read after every commit");
    let error = at(&db, MIXED, stamp).unwrap_err();
    let (before, after) = bounds(&error);
    assert_eq!(before, *first.borrow());
    let after = after.unwrap();
    let end = nanos(&db, &format!("SELECT CAST('{after}' AS TIMESTAMP)"));
    assert!(end > stamp);
    assert_eq!(at(&db, MIXED, stamp - 1).unwrap(), ["0|0"]);
    for time in [stamp, stamp + 1, end - 1] {
        assert_eq!(bounds(&at(&db, MIXED, time).unwrap_err()).0, before);
        assert_eq!(at(&db, VERSIONED, time).unwrap(), ["1"]);
    }
    assert_eq!(at(&db, MIXED, end).unwrap(), ["1|1"]);
    assert_eq!(at(&db, MIXED, NOW).unwrap(), ["1|1"]);
}

/// A writes only the versioned table; B, only the other, becomes visible
/// inside A: at no time does a reader see A without B
#[test]
fn two_independent_commits_never_show_an_order_that_never_was() {
    let _guard = FailpointGuard::new();
    let db = Database::open("memory://versioning_as_of_two_writers").unwrap();
    tables(&db);
    held_commit(&db, &["UPDATE v SET n = 1"], false, || {
        let other = db.clone();
        run(&other, "UPDATE d SET n = 1");
        std::thread::sleep(Duration::from_millis(2));
        refuses_waits("a mixed read inside a commit");
        assert!(at(&db, MIXED, NOW).is_err());
    });
    let stamp = stamp(&db);
    let after = bounds(&at(&db, MIXED, stamp).unwrap_err()).1.unwrap();
    let end = nanos(&db, &format!("SELECT CAST('{after}' AS TIMESTAMP)"));
    assert_eq!(at(&db, MIXED, stamp - 1).unwrap(), ["0|0"]);
    for step in 0..64 {
        let time = stamp + (end - stamp) * step / 64;
        assert!(at(&db, MIXED, time).is_err(), "{time} in {stamp}..{end}");
    }
    assert_eq!(at(&db, MIXED, end).unwrap(), ["1|1"]);
}

#[test]
fn a_commit_undone_by_its_marker_leaves_no_time_refused() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!(
        "file://{}?sync_mode=full&checkpoint_interval=0&checkpoint_on_close=off",
        dir.path().display()
    );
    let db = Database::open(&dsn).unwrap();
    tables(&db);
    let writes = ["UPDATE v SET n = 1", "UPDATE d SET n = 1"];
    let before = RefCell::new(String::new());
    held_commit(&db, &writes, true, || {
        *before.borrow_mut() = bounds(&at(&db, MIXED, NOW).unwrap_err()).0;
    });
    refuses_waits("a read after an undone commit");
    let stamp = 1 + nanos(
        &db,
        &format!("SELECT CAST('{}' AS TIMESTAMP)", before.borrow()),
    );
    for time in [stamp - 1, stamp, stamp + 1, NOW] {
        assert_eq!(at(&db, MIXED, time).unwrap(), ["0|0"]);
        assert_eq!(at(&db, VERSIONED, time).unwrap(), ["0"]);
    }
}

/// A read of versioned tables alone waits for the commit in flight, then
/// shows what it wrote to both the table and its history
#[test]
fn a_versioned_read_waits_for_the_commit_its_time_includes() {
    let _guard = FailpointGuard::new();
    let db = Database::open("memory://versioning_as_of_wait").unwrap();
    tables(&db);
    run(&db, "INSERT INTO v VALUES (2, 0)");
    let (waits, waiting) = mpsc::channel();
    let sql = "SELECT id, n FROM v AS OF TIMESTAMP $1";
    let mut readers = Vec::new();
    let writes = [
        "UPDATE v SET n = 1 WHERE id = 1",
        "DELETE FROM v WHERE id = 2",
    ];
    held_commit(&db, &writes, false, || {
        for _ in 0..2 {
            let (reader, waits) = (db.clone(), waits.clone());
            readers.push(std::thread::spawn(move || {
                fp::before_stamp_wait(move || waits.send(()).unwrap());
                at(&reader, sql, NOW)
            }));
        }
        for _ in 0..2 {
            waiting.recv_timeout(WATCHDOG).unwrap();
        }
    });
    for reader in readers {
        assert_eq!(reader.join().unwrap().unwrap(), ["1|1"]);
    }
    let mut before = at(&db, sql, stamp(&db) - 1).unwrap();
    before.sort_unstable();
    assert_eq!(before, ["1|0", "2|0"]);
}

#[test]
fn a_waiting_read_ends_at_its_deadline() {
    let _guard = FailpointGuard::new();
    let db = Database::open("memory://versioning_as_of_deadline").unwrap();
    tables(&db);
    held_commit(&db, &["UPDATE v SET n = 1"], false, || {
        let read = db.query_with_timeout(VERSIONED, (NOW,), 50);
        let error = read.map(|_| ()).unwrap_err();
        assert!(matches!(error, Error::QueryCancelled), "{error:?}");
    });
    assert_eq!(at(&db, VERSIONED, NOW).unwrap(), ["1"]);
}

/// The history rows are added to the table's within the deadline: time used
/// up as they were read stops the read, and so does time used up among them
#[test]
fn a_read_adding_its_history_ends_at_its_deadline() {
    let _guard = FailpointGuard::new();
    let db = Database::open("memory://versioning_as_of_merge_deadline").unwrap();
    tables(&db);
    run(
        &db,
        "INSERT INTO v SELECT value, 0 FROM generate_series(2, 5000)",
    );
    let time = nanos(&db, "SELECT valid_from FROM v WHERE id = 2");
    run(&db, "UPDATE v SET n = 1");
    let read = |stop: Option<fn()>| {
        if let Some(stop) = stop {
            fp::before_history_merge(stop);
        }
        let read = db.query_with_timeout(VERSIONED, (time,), 3_600_000);
        let count = read.and_then(|rows| rows.collect::<Result<Vec<_>, _>>().map(|r| r.len()));
        fp::keep_deadlines();
        count
    };
    assert_eq!(
        read(Some(fp::pass_deadline_checks_here)),
        Err(Error::QueryCancelled)
    );
    // Every check passes: only a charge between two rows stops this one
    let among = || fp::pass_deadline_at_here(DeadlineSite::StorageRead);
    assert_eq!(read(Some(among)), Err(Error::QueryCancelled));
    assert_eq!(read(None), Ok(5000));
}

/// The commits a statement's own time falls among may be let go while its
/// AS OF value is computed: it is refused, not answered
#[test]
fn a_mixed_read_whose_commits_were_let_go_is_refused() {
    let _guard = FailpointGuard::new();
    fp::COMMIT_LOG_CAPACITY.store(4, Ordering::Release);
    let db = Database::open("memory://versioning_as_of_wrap").unwrap();
    tables(&db);
    held_commit(&db, &["UPDATE v SET n = 1"], false, || {
        run(&db.clone(), "UPDATE d SET n = 1");
        std::thread::sleep(Duration::from_millis(2));
    });
    let stamp = stamp(&db);
    assert!(at(&db, MIXED, stamp).is_err());
    let sql = MIXED.replace("$1", "AS_OF_ASKED($1)");
    let other = db.clone();
    let run_between = move || {
        for n in 2..4096 {
            other.execute("UPDATE v SET n = $1", (n,)).unwrap();
        }
    };
    let answer = asked(Some(Box::new(run_between)), || at(&db, &sql, stamp));
    assert_eq!(answer.1, 1);
    let error = answer.0.unwrap_err();
    assert!(error.contains("AS OF"), "{error}");
    let alone = VERSIONED.replace("$1", "AS_OF_ASKED($1)");
    assert_eq!(asked(None, || at(&db, &alone, stamp)).0.unwrap(), ["1"]);
}

#[test]
fn a_transaction_reads_what_was_committed_and_never_its_own_writes() {
    let _guard = FailpointGuard::new();
    for isolation in ["READ COMMITTED", "SNAPSHOT"] {
        let name = format!("memory://versioning_as_of_own_{}", isolation.len());
        let db = Database::open(&name).unwrap();
        run(
            &db,
            "CREATE TABLE v (id INTEGER PRIMARY KEY, n INTEGER) WITH SYSTEM VERSIONING",
        );
        run(&db, "INSERT INTO v VALUES (1, 10), (2, 20), (3, 30)");
        let first = stamp(&db);
        run(&db, "UPDATE v SET n = 11 WHERE id = 1");
        let second = stamp(&db);
        let other = db.clone();
        run(
            &db,
            &format!("BEGIN TRANSACTION ISOLATION LEVEL {isolation}"),
        );
        for sql in [
            "UPDATE v SET n = 99 WHERE id = 1",
            "DELETE FROM v WHERE id = 2",
            "INSERT INTO v VALUES (4, 40)",
        ] {
            run(&db, sql);
        }
        assert_eq!(
            rows(&db, "SELECT id, n FROM v ORDER BY id"),
            ["1|99", "3|30", "4|40"]
        );
        run(&other, "INSERT INTO v VALUES (5, 50)");
        let all = "SELECT id, n FROM v AS OF TIMESTAMP $1";
        let check = |db: &Database| {
            for (time, expected) in [
                (first, &["1|10", "2|20", "3|30"][..]),
                (second, &["1|11", "2|20", "3|30"]),
                (NOW, &["1|11", "2|20", "3|30", "5|50"]),
            ] {
                let mut got = at(db, all, time).unwrap();
                got.sort_unstable();
                assert_eq!(got, expected, "{isolation} at {time}");
            }
            let of_key = |id: i64, time: i64| {
                let sql = format!("SELECT n FROM v AS OF TIMESTAMP $1 WHERE id = {id}");
                at(db, &sql, time).unwrap()
            };
            assert_eq!(of_key(1, first), ["10"]);
            assert_eq!(of_key(1, NOW), ["11"]);
            assert_eq!(of_key(2, NOW), ["20"]);
            assert!(of_key(4, NOW).is_empty());
        };
        check(&db);
        run(&db, "ROLLBACK");
        check(&db);
    }
}

/// The current row of a key ends the search: an old image of it that passes
/// the statement's other conditions is not the row of that time
#[test]
fn an_old_image_does_not_stand_in_for_the_row_of_its_time() {
    let _guard = FailpointGuard::new();
    let db = Database::open("memory://versioning_as_of_old_image").unwrap();
    tables(&db);
    run(&db, "UPDATE v SET n = 2");
    let changed = stamp(&db);
    for sql in [
        "SELECT id FROM v AS OF TIMESTAMP $1 WHERE id = 1 AND n = 0",
        "SELECT id FROM v AS OF TIMESTAMP $1 WHERE n = 0",
        "SELECT v.id FROM d JOIN v AS OF TIMESTAMP $1 ON v.id = d.id WHERE v.id = 1 AND v.n = 0",
        "SELECT id FROM d WHERE EXISTS (SELECT 1 FROM v AS OF TIMESTAMP $1 WHERE id = 1 AND n = 0)",
    ] {
        assert!(at(&db, sql, changed).unwrap().is_empty(), "{sql}");
        assert!(at(&db, sql, NOW).unwrap().is_empty(), "{sql}");
        assert_eq!(at(&db, sql, changed - 1).unwrap(), ["1"], "{sql}");
    }
}

#[test]
fn a_time_before_the_history_began_names_when_it_did() {
    let _guard = FailpointGuard::new();
    let db = Database::open("memory://versioning_as_of_since").unwrap();
    run(&db, "CREATE TABLE v (id INTEGER PRIMARY KEY, n INTEGER)");
    run(&db, "INSERT INTO v VALUES (1, 0)");
    run(&db, "ALTER TABLE v ADD SYSTEM VERSIONING");
    let since = stamp(&db);
    assert_eq!(at(&db, VERSIONED, since).unwrap(), ["0"]);
    let error = at(&db, VERSIONED, since - 1).unwrap_err();
    let shown = Value::Timestamp(chrono::DateTime::from_timestamp_nanos(since)).to_string();
    assert!(error.contains(&shown), "{error} without {shown}");
    // Its history alone is read as any table is, by the commits it holds
    let history = "SELECT n FROM v_history AS OF TIMESTAMP $1";
    assert!(at(&db, history, NOW).unwrap().is_empty());
    // A transaction's number names a commit, not a time
    let error = at(&db, "SELECT n FROM v AS OF TRANSACTION $1", NOW).unwrap_err();
    assert!(error.contains("AS OF TRANSACTION"), "{error}");
}

/// AS OF names the table, never a view of it: beside an AS OF read of the
/// table, the view shows the present
#[test]
fn a_view_of_the_table_is_read_as_it_is_now() {
    let _guard = FailpointGuard::new();
    let db = Database::open("memory://versioning_as_of_view").unwrap();
    tables(&db);
    let first = stamp(&db);
    run(&db, "UPDATE v SET n = 1");
    run(&db, "CREATE VIEW w AS SELECT id, n FROM v");
    for sql in [
        "SELECT n FROM w AS OF TIMESTAMP $1",
        "SELECT w.n FROM v AS OF TIMESTAMP $1 JOIN w AS OF TIMESTAMP $1 ON w.id = v.id",
    ] {
        let error = at(&db, sql, first).unwrap_err();
        assert!(error.contains("AS OF"), "{sql}: {error}");
    }
    let body = "CREATE VIEW x AS SELECT n FROM v AS OF TIMESTAMP '9999-12-31'";
    let error = db.execute(body, ()).unwrap_err().to_string();
    assert!(error.contains("AS OF"), "{error}");
    let beside = "SELECT v.n, w.n FROM v AS OF TIMESTAMP $1 JOIN w ON v.id = w.id";
    assert_eq!(at(&db, beside, first).unwrap(), ["0|1"]);
}

/// A named window's subquery is a read of the statement as far as a window
/// reads the definition: elsewhere it makes no mixed read
#[test]
fn a_definition_no_window_reads_is_no_read_of_the_statement() {
    let _guard = FailpointGuard::new();
    let db = Database::open("memory://versioning_as_of_windows").unwrap();
    tables(&db);
    let sql = |window: &str| {
        format!(
            "SELECT d.n, {window} FROM d AS OF TIMESTAMP $1 \
             WINDOW w AS (ORDER BY (SELECT MAX(v.n) FROM v AS OF TIMESTAMP $1))"
        )
    };
    let used = ["RANK() OVER w", "SUM(d.n) OVER (w) + 1"].map(sql);
    let unused = [
        "1",
        "RANK() OVER (ORDER BY d.n)",
        "RANK() OVER (w ORDER BY d.n)",
    ]
    .map(sql);
    held_commit(&db, &["UPDATE v SET n = 1"], false, || {
        refuses_waits("a mixed read by a window");
        for sql in &used {
            let error = at(&db, sql, NOW).unwrap_err();
            assert!(error.contains("no single answer"), "{sql}: {error}");
        }
        for sql in &unused {
            assert_eq!(at(&db, sql, NOW).unwrap(), ["0|1"], "{sql}");
        }
    });
    for sql in used.iter().chain(&unused) {
        assert_eq!(at(&db, sql, NOW).unwrap(), ["0|1"], "{sql}");
    }
}

/// A star of a subquery over the table read AS OF stands for the columns it
/// stands for of the table now: not for `valid_from`, which its name reads
#[test]
fn a_star_in_a_subquery_leaves_the_hidden_column_out() {
    let _guard = FailpointGuard::new();
    let db = Database::open("memory://versioning_as_of_star").unwrap();
    tables(&db);
    run(
        &db,
        "CREATE TABLE k (id INTEGER PRIMARY KEY) WITH SYSTEM VERSIONING",
    );
    run(&db, "INSERT INTO k VALUES (7)");
    let time = nanos(&db, "SELECT valid_from FROM k");
    run(&db, "UPDATE v SET n = 1");
    run(&db, "DELETE FROM k");
    for (sql, answer) in [
        ("SELECT (SELECT * FROM k AS OF TIMESTAMP $1)", "7"),
        ("SELECT (SELECT k.* FROM k AS OF TIMESTAMP $1)", "7"),
        ("SELECT (SELECT a.* FROM k AS OF TIMESTAMP $1 a)", "7"),
        ("SELECT 7 IN (SELECT * FROM k AS OF TIMESTAMP $1)", "true"),
        ("SELECT 8 IN (SELECT * FROM k AS OF TIMESTAMP $1)", "false"),
        (
            "SELECT (1, 0) IN (SELECT * FROM v AS OF TIMESTAMP $1)",
            "true",
        ),
        (
            "SELECT (SELECT valid_from FROM k AS OF TIMESTAMP $1) IS NULL",
            "false",
        ),
    ] {
        assert_eq!(
            at(&db, sql, time).as_deref(),
            Ok(&[answer.to_string()][..]),
            "{sql}"
        );
        let prepared = db.prepare(sql).unwrap();
        for _ in 0..2 {
            let row = prepared.query((time,)).unwrap().next().unwrap().unwrap();
            assert_eq!(row.get_value(0).unwrap().to_string(), answer, "{sql}");
        }
    }
    let two = "SELECT (SELECT * FROM v AS OF TIMESTAMP $1)";
    let error = at(&db, two, time).unwrap_err();
    assert!(error.contains('2') && !error.contains('3'), "{error}");
}

thread_local! {
    static ASKED: Cell<i64> = const { Cell::new(0) };
    static WHEN_ASKED: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
}

/// Counts its calls on this thread, runs what was armed, and answers its
/// argument; the text 'fail' is an error that shows the count. AS_OF_ASKED
/// may answer otherwise at each call; storage may ask AS_OF_PURE of a row
#[derive(Default)]
struct Asked<const PURE: bool>;

impl<const PURE: bool> ScalarFunction for Asked<PURE> {
    fn name(&self) -> &str {
        match PURE {
            true => "AS_OF_PURE",
            false => "AS_OF_ASKED",
        }
    }

    fn info(&self) -> FunctionInfo {
        let info = FunctionInfo::new(
            self.name(),
            FunctionType::Scalar,
            "counts its calls",
            FunctionSignature::new(FunctionDataType::Any, vec![FunctionDataType::Any], 1, 1),
        );
        match PURE {
            true => info,
            false => info.non_deterministic(),
        }
    }

    fn evaluate(&self, args: &[Value]) -> CoreResult<Value> {
        ASKED.with(|asked| asked.set(asked.get() + 1));
        if let Some(run) = WHEN_ASKED.with(|slot| slot.borrow_mut().take()) {
            run();
        }
        match &args[0] {
            Value::Text(text) if text.as_str() == "fail" => Err(Error::invalid_argument(format!(
                "refused at call {}",
                ASKED.with(Cell::get)
            ))),
            value => Ok(value.clone()),
        }
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(Self)
    }
}

/// What `read` answers and how many times it asked [`Asked`], whose first
/// call runs `when_asked`
fn asked<T>(when_asked: Option<Box<dyn FnOnce()>>, read: impl FnOnce() -> T) -> (T, i64) {
    static REGISTER: Once = Once::new();
    REGISTER.call_once(|| {
        global_registry().register_scalar::<Asked<true>>().unwrap();
        global_registry().register_scalar::<Asked<false>>().unwrap();
    });
    ASKED.with(|asked| asked.set(0));
    WHEN_ASKED.with(|slot| *slot.borrow_mut() = when_asked);
    let answer = read();
    (answer, ASKED.with(Cell::get))
}

#[test]
fn a_value_written_alike_is_computed_once_as_the_statement_starts() {
    let _guard = FailpointGuard::new();
    let db = Database::open("memory://versioning_as_of_once").unwrap();
    tables(&db);
    run(&db, "INSERT INTO v VALUES (2, 5), (3, 6)");
    let first = nanos(&db, "SELECT valid_from FROM v WHERE id = 2");
    run(&db, "UPDATE v SET n = n + 1");
    run(&db, "CREATE TABLE c (n INTEGER)");
    let v = "v AS OF TIMESTAMP AS_OF_ASKED($1)";
    let reads = [
        format!("SELECT SUM(n) FROM {v}"),
        format!("SELECT SUM(a.n) FROM {v} a JOIN {v} b ON a.id = b.id"),
        format!("SELECT SUM((SELECT a.n FROM {v} a WHERE a.id = b.id)) FROM {v} b"),
        format!("WITH w AS (SELECT n FROM {v}) SELECT SUM(n) FROM w"),
        format!("SELECT SUM(n) FROM (SELECT n FROM {v} WHERE id = 1 UNION ALL SELECT n FROM {v} WHERE id > 1) u"),
        format!("SELECT n + 11 - n FROM d WHERE EXISTS (SELECT 1 FROM {v} WHERE v.id = d.id)"),
    ];
    for begun in [false, true] {
        if begun {
            run(&db, "BEGIN");
        }
        for sql in &reads {
            let (plain, calls) = asked(None, || at(&db, sql, first));
            assert_eq!((plain.unwrap(), calls), (vec!["11".into()], 1), "{sql}");
            let prepared = db.prepare(sql).unwrap();
            for _ in 0..2 {
                let (sum, calls) = asked(None, || {
                    let row = prepared.query((first,)).unwrap().next().unwrap().unwrap();
                    row.get::<i64>(0).unwrap()
                });
                assert_eq!((sum, calls), (11, 1), "{sql}");
            }
            let explained = format!("EXPLAIN ANALYZE {sql}");
            let (plan, calls) = asked(None, || at(&db, &explained, first));
            assert!(plan.is_ok(), "{plan:?}");
            assert_eq!(calls, 1, "{explained}");
        }
        let copy = format!("INSERT INTO c SELECT n FROM {v} WHERE n > (SELECT MIN(n) FROM {v})");
        let (written, calls) = asked(None, || db.execute(&copy, (first,)));
        assert_eq!((written.unwrap(), calls), (2, 1));
        assert_eq!(rows(&db, "SELECT n FROM c ORDER BY n"), ["5", "6"]);
        run(&db, "DELETE FROM c");
        // Written otherwise, a value is one more
        let two = format!("SELECT COUNT(*) FROM {v} a, v AS OF TIMESTAMP AS_OF_ASKED(0 + $1) b");
        let (count, calls) = asked(None, || at(&db, &two, first));
        assert_eq!((count.unwrap(), calls), (vec!["9".into()], 2));
        if begun {
            run(&db, "COMMIT");
        }
    }
}

#[test]
fn a_value_that_fails_does_so_once_and_only_where_it_is_read() {
    let _guard = FailpointGuard::new();
    let db = Database::open("memory://versioning_as_of_failing").unwrap();
    tables(&db);
    let v = "v AS OF TIMESTAMP AS_OF_ASKED('fail')";
    for sql in [
        format!("SELECT n FROM {v}"),
        format!("SELECT a.n FROM {v} a JOIN {v} b ON a.id = b.id"),
        format!("SELECT (SELECT n FROM {v} a WHERE a.id = d.id) FROM d"),
    ] {
        let (answer, calls) = asked(None, || read(&db, &sql, Vec::new()));
        let error = answer.unwrap_err().to_string();
        assert!(error.contains("refused at call 1"), "{sql}: {error}");
        assert_eq!(calls, 1, "{sql}");
    }
    let unread =
        format!("SELECT n FROM d WHERE n = 7 AND EXISTS (SELECT 1 FROM {v} WHERE v.id = d.id)");
    let (answer, calls) = asked(None, || read(&db, &unread, Vec::new()));
    assert!(answer.unwrap().is_empty(), "no row of d asks it");
    assert!(calls <= 1);
}

/// The value is computed in the open transaction, whose number it may read
#[test]
fn a_value_reads_the_open_transactions_number() {
    let _guard = FailpointGuard::new();
    let db = Database::open("memory://versioning_as_of_transaction_id").unwrap();
    tables(&db);
    let sql = "SELECT n FROM v AS OF TIMESTAMP \
               CASE WHEN CURRENT_TRANSACTION_ID() > 0 THEN $1 END";
    run(&db, "BEGIN");
    assert_eq!(at(&db, sql, NOW).unwrap(), ["0"]);
    let prepared = db.prepare(sql).unwrap();
    assert_eq!(prepared.query((NOW,)).unwrap().count(), 1);
    run(&db, "COMMIT");
}

/// Beside a read of the system-versioned table at a time, AS OF TRANSACTION
/// reads by its number as it does alone, though both are given one value
#[test]
fn a_transactions_number_beside_a_time_is_read_as_it_is_alone() {
    let _guard = FailpointGuard::new();
    let db = Database::open("memory://versioning_as_of_number_beside").unwrap();
    tables(&db);
    let first = stamp(&db);
    run(&db, "BEGIN");
    let number = rows(&db, "SELECT CURRENT_TRANSACTION_ID()")[0]
        .parse::<i64>()
        .unwrap();
    run(&db, "UPDATE v SET n = 1");
    run(&db, "UPDATE d SET n = 1");
    run(&db, "COMMIT");
    run(&db, "UPDATE v SET n = 2");
    run(&db, "UPDATE d SET n = 2");
    for table in ["v", "d"] {
        let alone = format!("SELECT n FROM {table} AS OF TRANSACTION $1");
        assert_eq!(at(&db, &alone, number).unwrap(), ["1"]);
        let refused = at(&db, &alone, NOW).unwrap_err();
        let numbered = format!("{table} AS OF TRANSACTION $2 y");
        for sql in [
            format!("SELECT x.n, y.n FROM v AS OF TIMESTAMP $1 x JOIN {numbered} ON x.id = y.id"),
            format!("SELECT x.n, y.n FROM {numbered} JOIN v AS OF TIMESTAMP $1 x ON x.id = y.id"),
            format!(
                "SELECT x.n, (SELECT y.n FROM {numbered} WHERE y.id = x.id) \
                 FROM v AS OF TIMESTAMP $1 x"
            ),
        ] {
            let prepared = db.prepare(&sql).unwrap();
            for (time, expected) in [(first, "0|1"), (NOW, "2|1")] {
                let values = vec![Value::Integer(time), Value::Integer(number)];
                assert_eq!(read(&db, &sql, values).unwrap(), [expected], "{sql}");
                let row = (prepared.query((time, number)).unwrap().next().unwrap()).unwrap();
                let cells = [0, 1].map(|at| row.get::<i64>(at).unwrap().to_string());
                assert_eq!(cells.join("|"), expected, "{sql}");
            }
            let one_value = sql.replace("$2", "$1");
            assert_eq!(at(&db, &one_value, NOW).unwrap_err(), refused, "{sql}");
        }
    }
}

/// Two texts that differ in their time alone share one plan, each with the
/// answer of its own
#[test]
fn texts_that_share_a_plan_read_their_own_times() {
    let _guard = FailpointGuard::new();
    let db = Database::open("memory://versioning_as_of_shared_plan").unwrap();
    tables(&db);
    let mut stamps = vec![stamp(&db)];
    for n in 1..5 {
        run(&db, &format!("UPDATE v SET n = {n}"));
        stamps.push(stamp(&db));
    }
    for _ in 0..3 {
        for (n, time) in stamps.iter().enumerate() {
            for sql in [
                format!("SELECT n FROM v AS OF TIMESTAMP {time}"),
                format!("SELECT n FROM v AS OF TIMESTAMP {time} WHERE id = 1"),
                format!("SELECT v.n FROM d JOIN v AS OF TIMESTAMP {time} ON v.id = d.id"),
                format!("SELECT (SELECT n FROM v AS OF TIMESTAMP {time} WHERE id = 1)"),
            ] {
                assert_eq!(rows(&db, &sql), [n.to_string()], "{sql}");
            }
        }
    }
}

/// Two values that read the clock alike are one time, so a commit in
/// flight refuses them as a mixed read
#[test]
fn values_that_read_the_clock_alike_are_one_time() {
    let _guard = FailpointGuard::new();
    let db = Database::open("memory://versioning_as_of_clock").unwrap();
    tables(&db);
    let sql = MIXED.replace("$1", "NOW() - INTERVAL '0 seconds'");
    assert_eq!(rows(&db, &sql), ["0|0"]);
    held_commit(&db, &["UPDATE v SET n = 1"], false, || {
        refuses_waits("a mixed read of the clock");
        let error = read(&db, &sql, Vec::new()).unwrap_err().to_string();
        assert!(error.contains("no single answer"), "{error}");
    });
    std::thread::sleep(Duration::from_millis(2));
    assert_eq!(rows(&db, &sql), ["1|0"]);
}

/// The error a read of `v` now gives on another session of `db`, which must
/// not wait for the commit in flight
fn nested_read(db: &Database) -> Option<Error> {
    db.query_with_timeout(VERSIONED, (NOW,), 2_000).err()
}

/// What a read refused under a lock of storage's ran inside
const STATEMENT: &str = "another statement";

/// What the nested read that was refused with `error` ran inside
fn refused_inside(error: Option<Error>) -> &'static str {
    let error = error.expect("the nested read answered");
    match error {
        Error::CommitInFlight { inside } if error.is_retryable() => inside,
        error => panic!("{error:?}"),
    }
}

/// Every call of storage that runs its caller's closure with a lock held,
/// and a write through a handle
#[test]
fn a_read_from_a_storage_callback_does_not_wait_under_its_locks() {
    let _guard = FailpointGuard::new();
    let db = Database::open("memory://versioning_as_of_raw_callback").unwrap();
    tables(&db);
    run(&db, "CREATE UNIQUE INDEX by_n ON v (n)");
    run(&db, "CREATE INDEX by_both ON v (n, id)");
    held_commit(&db, &["UPDATE v SET n = 1 WHERE id = 1"], false, || {
        let store = |table| db.engine().get_version_store(table).unwrap();
        let v = store("v");
        let txn = db.engine().begin_transaction().unwrap();
        // The calls whose closure's read was refused and what it ran inside;
        // one that was not refused waited until its deadline
        let refused = RefCell::new(BTreeMap::new());
        let reads_in = |call: &str| {
            if let Some(Error::CommitInFlight { inside }) = nested_read(&db) {
                refused.borrow_mut().insert(call.to_string(), inside);
            }
        };
        v.for_each_visible(&[1], txn.id().into(), Default::default(), |_, _| {
            reads_in("each visible row");
            true
        })
        .unwrap();
        let reader = || {
            reads_in("a row's reader");
            txn.id().into()
        };
        assert!(v.has_decided_row(reader, 1, true));
        v.for_each_unique_index(|_, _| {
            reads_in("each unique index");
            Ok(())
        })
        .unwrap();
        let mut indexes = Vec::new();
        v.for_each_index(|index, _| {
            reads_in("each index");
            indexes.push(Arc::clone(index));
            Ok(())
        })
        .unwrap();
        for index in indexes {
            let kind = index.index_type();
            let groups = index.for_each_group(&mut |_, _| {
                reads_in(&format!("{kind:?} groups"));
                Ok(false)
            });
            assert!(groups.is_none_or(|walked| walked.is_ok()));
            let n = [Value::Integer(0)];
            index.walk_prefix_ordered(&n, None, None, true, &mut |_, _| {
                reads_in(&format!("{kind:?} prefix"));
                false
            });
            index.walk_keys_ordered(true, &[true], usize::MAX, &mut |_, _| {
                reads_in(&format!("{kind:?} keys"));
                false
            });
        }
        let mut set = |_, row| {
            reads_in("an update's setter");
            Ok((row, false))
        };
        let mut d = txn.get_table("d").unwrap();
        d.update(ScanAccess::Seq, None, &mut set, Default::default())
            .unwrap();
        let truncated = store("d").truncate_all_then(|| reads_in("a truncate's check"));
        assert_eq!(truncated, Ok(1));
        let under_locks = [
            "BTree groups",
            "MultiColumn keys",
            "MultiColumn prefix",
            "PrimaryKey groups",
            "a row's reader",
            "a truncate's check",
            "each index",
            "each unique index",
            "each visible row",
        ];
        let mut expected = BTreeMap::from(under_locks.map(|call| (call.into(), STATEMENT)));
        expected.insert("an update's setter".into(), "a write");
        assert_eq!(refused.into_inner(), expected);
    });
    assert_eq!(at(&db, VERSIONED, NOW).unwrap(), ["1"]);
}

/// `v` with three more rows, all 7 in the index of `n`
fn indexed_tables(db: &Database) {
    tables(db);
    run(db, "INSERT INTO v VALUES (2, 7), (3, 7), (4, 7)");
    run(db, "CREATE INDEX by_n ON v (n)");
}

/// The first row of `v` that storage finds, by an index when `by_index`,
/// with `n` 7 and AS_OF_PURE of its id `id`
fn asked_by_storage(db: &Database, id: i64, by_index: bool) -> Vec<i64> {
    let function = global_registry().get_scalar("AS_OF_PURE").unwrap();
    let mut filter = AndExpr::new(vec![
        Box::new(ComparisonExpr::eq("n", Value::Integer(7))),
        Box::new(FunctionExpr::new(
            function.into(),
            vec![FunctionArg::Column("id".into())],
            Operator::Eq,
            Value::Integer(id),
        )),
    ]);
    let txn = db.engine().begin_transaction().unwrap();
    let table = txn.get_table("v").unwrap();
    filter.prepare_for_schema(table.schema());
    let plan = table.index_plan(&filter);
    assert_eq!(plan.is_some(), by_index);
    let access = plan.as_ref().map_or(ScanAccess::Seq, ScanAccess::Index);
    let deadline = Default::default();
    let rows = table
        .collect_access_rows_with_limit_unordered(access, Some(&filter), 1, 0, deadline)
        .unwrap();
    rows.iter().map(|(id, _)| *id).collect()
}

/// An index read under a LIMIT asks its filter, a registered function's
/// too, with the store's locks held
#[test]
fn a_read_from_a_filter_storage_asks_does_not_wait_under_its_locks() {
    let _guard = FailpointGuard::new();
    let db = Database::open("memory://versioning_as_of_storage_filter").unwrap();
    indexed_tables(&db);
    held_commit(&db, &["UPDATE v SET n = 1 WHERE id = 1"], false, || {
        let error = Rc::new(RefCell::new(None));
        let (noted, reader) = (Rc::clone(&error), db.clone());
        let nested = Box::new(move || *noted.borrow_mut() = nested_read(&reader));
        let (ids, _) = asked(Some(nested), || asked_by_storage(&db, 3, true));
        assert_eq!(ids, [3]);
        assert_eq!(refused_inside(error.take()), STATEMENT);
    });
}

/// A function a statement calls outside the storage's locks may wait for
/// the commit, which goes on; no statement holds it up until its deadline
#[test]
fn a_read_from_a_function_a_statement_calls_never_holds_the_commit_up() {
    let _guard = FailpointGuard::new();
    let db = Database::open("memory://versioning_as_of_function").unwrap();
    indexed_tables(&db);
    for (sql, expected) in [
        (
            "SELECT id FROM v WHERE n = 7 AND AS_OF_PURE(id) = 3 LIMIT 1",
            &["3"][..],
        ),
        (
            "SELECT id FROM v WHERE n > 5 AND n < 8 AND AS_OF_PURE(id) = 3 LIMIT 1",
            &["3"],
        ),
        (
            "SELECT id FROM v WHERE AS_OF_PURE(id) = 3 ORDER BY n LIMIT 1",
            &["3"],
        ),
        ("SELECT id FROM v WHERE AS_OF_PURE(id) = 3", &["3"]),
        (
            "SELECT n, SUM(AS_OF_PURE(id)) FROM v WHERE id > 1 GROUP BY n",
            &["7|9"],
        ),
        (
            "SELECT SUM(AS_OF_PURE(id)) OVER (ORDER BY id) FROM v WHERE id = 2",
            &["2"],
        ),
    ] {
        let (goes_on, may_go_on) = mpsc::channel();
        let mut outer = None;
        let write = ["UPDATE v SET n = 0 - n - 1 WHERE id = 1"];
        held_commit(&db, &write, false, || {
            let (reader, nested) = (db.clone(), db.clone());
            outer = Some(std::thread::spawn(move || {
                let error = Rc::new(RefCell::new(None));
                let noted = Rc::clone(&error);
                let read = Box::new(move || {
                    let waits = goes_on.clone();
                    fp::before_stamp_wait(move || waits.send(()).unwrap());
                    *noted.borrow_mut() = nested_read(&nested);
                    let _ = goes_on.send(());
                });
                let (answer, _) = asked(Some(read), || rows(&reader, sql));
                (answer, error.take())
            }));
            may_go_on.recv_timeout(WATCHDOG).unwrap();
        });
        let (answer, error) = outer.unwrap().join().unwrap();
        assert_eq!(answer, expected, "{sql}");
        if error.is_some() {
            refused_inside(error);
        }
    }
}

/// `v` with a second row, in a file, for a seal to take
fn file_tables(dir: &tempfile::TempDir) -> Database {
    let dsn = format!(
        "file://{}?checkpoint_interval=0&checkpoint_on_close=off",
        dir.path().display()
    );
    let db = Database::open(&dsn).unwrap();
    tables(&db);
    run(&db, "INSERT INTO v VALUES (2, 7)");
    db
}

/// The error a read of `v` gives on this thread, inside a call that holds
/// the seal fence of `v`, once a seal waits for that fence; and that seal
fn nested_read_beside_a_seal(db: &Database) -> (Option<Error>, JoinHandle<Result<i64, Error>>) {
    assert!(fp::under_seal_fence());
    let sealer = db.clone();
    let seal = std::thread::spawn(move || sealer.execute("PRAGMA CHECKPOINT", ()));
    let begun = Instant::now();
    while !db.engine().seal_at_fence_for_test("v") {
        assert!(!seal.is_finished() && begun.elapsed() < WATCHDOG);
        std::thread::yield_now();
    }
    (nested_read(db), seal)
}

/// The update's subquery reads under the seal fence, a seal waits for the
/// fence and the commit for the seal: the read cannot wait for the commit
#[test]
fn a_read_from_a_function_an_update_calls_does_not_wait_beside_a_seal() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = file_tables(&dir);
    let (mut update, mut seal) = (None, None);
    held_commit(&db, &["UPDATE v SET n = 1 WHERE id = 1"], false, || {
        let (answered, answer) = mpsc::channel();
        let (writer, reader) = (db.clone(), db.clone());
        update = Some(std::thread::spawn(move || {
            let nested = Box::new(move || {
                answered.send(nested_read_beside_a_seal(&reader)).unwrap();
            });
            let sql = "UPDATE v SET n = (SELECT AS_OF_ASKED(v.n) + 1) WHERE id = 2";
            asked(Some(nested), || writer.execute(sql, ())).0
        }));
        let (error, waiting) = answer.recv_timeout(WATCHDOG).unwrap();
        assert_eq!(refused_inside(error), STATEMENT);
        seal = Some(waiting);
    });
    assert_eq!(update.unwrap().join().unwrap(), Ok(1));
    assert!(seal.unwrap().join().unwrap().is_ok());
    assert_eq!(rows(&db, "SELECT n FROM v ORDER BY id"), ["1", "8"]);
}

/// So for a read whose filter storage asks with that fence alone held
#[test]
fn a_read_from_a_filter_asked_under_the_fence_does_not_wait_beside_a_seal() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = file_tables(&dir);
    let mut seal = None;
    held_commit(&db, &["UPDATE v SET n = 1 WHERE id = 1"], false, || {
        let answer = Rc::new(RefCell::new(None));
        let (noted, reader) = (Rc::clone(&answer), db.clone());
        let nested = Box::new(move || {
            *noted.borrow_mut() = Some(nested_read_beside_a_seal(&reader));
        });
        let (ids, _) = asked(Some(nested), || asked_by_storage(&db, 2, false));
        assert_eq!(ids, [2]);
        let (error, waiting) = answer.take().unwrap();
        assert_eq!(refused_inside(error), STATEMENT);
        seal = Some(waiting);
    });
    assert!(seal.unwrap().join().unwrap().is_ok());
    let mut got = at(&db, VERSIONED, NOW).unwrap();
    got.sort_unstable();
    assert_eq!(got, ["1", "7"]);
}

/// An update's own AS OF waits before the update takes a lock: a seal moves
/// the rows of its table meanwhile
#[test]
fn an_update_waits_for_the_commit_before_it_takes_a_lock() {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = file_tables(&dir);
    // Leaves `v` alone with rows to seal
    run(&db, "DROP TABLE d");
    let (mut update, mut seal) = (None, None);
    held_commit(&db, &["UPDATE v SET n = 1 WHERE id = 1"], false, || {
        let (writer, sealer) = (db.clone(), db.clone());
        let (waits, waiting) = mpsc::channel();
        update = Some(std::thread::spawn(move || {
            fp::before_stamp_wait(move || {
                assert!(!fp::under_seal_fence());
                waits.send(()).unwrap();
            });
            let sql = "UPDATE v SET n = (SELECT SUM(a.n) FROM v AS OF TIMESTAMP $1 a) + 1 \
                       WHERE id = 2";
            writer.execute(sql, (NOW,))
        }));
        waiting.recv_timeout(WATCHDOG).unwrap();
        let (moved, moves) = mpsc::channel();
        seal = Some(std::thread::spawn(move || {
            fp::in_seal_after_rows_removed(move || moved.send(()).unwrap());
            sealer.execute("PRAGMA CHECKPOINT", ())
        }));
        moves.recv_timeout(WATCHDOG).unwrap();
    });
    assert_eq!(update.unwrap().join().unwrap(), Ok(1));
    assert!(seal.unwrap().join().unwrap().is_ok());
    assert_eq!(rows(&db, "SELECT n FROM v ORDER BY id"), ["1", "9"]);
}
