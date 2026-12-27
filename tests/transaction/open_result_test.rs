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

//! A result still being read while something else happens: a statement whose
//! WHERE tests the set of a subquery gives its first row, then another
//! connection or its own writes, changes or drops a table, ends the
//! transaction, or the deadline passes. Once the set of `u` is read, what
//! happens to `u` alone never shows in the rest. An autocommit statement
//! reads it when a row first needs it, so until then a table taken away and
//! a change of `u`'s columns end the result at that row. No statement waits
//! for an open result.

#![cfg(feature = "test-failpoints")]

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::{mpsc, Arc};
use std::time::Duration;

use stoolap::executor::DeadlineSite;
use stoolap::test_failpoints as fp;
use stoolap::{Database, Error, IsolationLevel, Rows};

/// How a statement's rows are read
#[derive(Clone, Copy, Debug, PartialEq)]
enum Path {
    /// From the scan as the caller asks for them; the second needs the set
    Unread,
    /// From the scan as the caller asks for them; the first needs the set
    Streamed,
    /// All before the call returns
    Called,
}

pub(super) const UNREAD: &str = "SELECT id FROM t WHERE v = 1 OR id IN (SELECT x FROM u)";
pub(super) const STREAMED: &str = "SELECT id FROM t WHERE id IN (SELECT x FROM u) OR v = 1";
const IN_THE_CALL: &str = "SELECT id FROM t WHERE v = 1 OR id IN (SELECT x FROM u) LIMIT 1000";

const PATHS: [(&str, Path); 3] = [
    (UNREAD, Path::Unread),
    (STREAMED, Path::Streamed),
    (IN_THE_CALL, Path::Called),
];

/// 3,000 rows of `t`, past a hot scan's first steps, of which the statements
/// answer the first and the two `u` names, in memory or sealed in a file
pub(super) fn open(name: &str, sealed: bool, dir: &tempfile::TempDir) -> Database {
    let dsn = match sealed {
        true => file_dsn(dir),
        false => format!("memory://open_result_{name}"),
    };
    open_at(&dsn, sealed)
}

pub(super) fn file_dsn(dir: &tempfile::TempDir) -> String {
    format!(
        "file://{}?checkpoint_interval=3600&sync_mode=none",
        dir.path().display()
    )
}

/// [`open`] at `dsn`, which holds nothing yet
pub(super) fn open_at(dsn: &str, sealed: bool) -> Database {
    let db = Database::open(dsn).unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER, one INTEGER DEFAULT 1)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, x INTEGER)",
        "CREATE TABLE other (id INTEGER PRIMARY KEY)",
        "CREATE TABLE one (id INTEGER PRIMARY KEY, n INTEGER)",
        "CREATE VIEW tv AS SELECT id, v FROM t",
        "INSERT INTO t (id, v) SELECT g.value, g.value FROM generate_series(1, 3000) g",
        "INSERT INTO u VALUES (1, 2800), (2, 2900)",
        "INSERT INTO one VALUES (1, 1)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    if sealed {
        db.engine().seal_for_test().unwrap();
    }
    db
}

pub(super) fn next(rows: &mut Rows) -> Option<Result<i64, Error>> {
    rows.next().map(|row| row.and_then(|row| row.get(0)))
}

/// The ids still to come and the error that ends them
pub(super) fn rest(mut rows: Rows) -> (Vec<i64>, Option<Error>) {
    let mut ids = Vec::new();
    while let Some(id) = next(&mut rows) {
        match id {
            Ok(id) => ids.push(id),
            Err(error) => return (ids, Some(error)),
        }
    }
    (ids, None)
}

/// Notes in `missed` when what is left of `rows` is not `ids` and then `end`
pub(super) fn note_rest(
    missed: &mut Vec<String>,
    rows: Rows,
    (ids, end): (&[i64], Option<Error>),
    case: &str,
) {
    let got = rest(rows);
    if got != (ids.to_vec(), end.clone()) {
        missed.push(format!("{case}: {got:?}, not {ids:?} and {end:?}"));
    }
}

/// The error of a set not read before `table` changed
pub(super) fn changed(table: &str) -> Error {
    Error::SchemaChanged {
        table: table.to_string(),
    }
}

/// `rows`' first id, and whether a view is registered behind it
fn first(db: &Database, rows: &mut Rows) -> (i64, bool) {
    let id = next(rows).unwrap().unwrap();
    (id, db.engine().registry().min_reader_seq().is_some())
}

/// That `rows` go on with `want`, reading hot rows for them when
/// `hot_stream`, and end with a lost view when `lost`, else without an error
fn assert_rest(rows: Rows, want: &[i64], hot_stream: bool, lost: bool, case: &str) {
    let stepped = fp::hot_scan_step_rows();
    let (ids, error) = rest(rows);
    assert_eq!(ids, want, "{case}");
    match error {
        Some(Error::ViewOvertaken) if lost => {}
        None if !lost => {}
        error => panic!("{case}: {error:?}, a lost view {lost}"),
    }
    let read_on = fp::hot_scan_step_rows() > stepped;
    assert_eq!(read_on, hot_stream, "{case}: hot rows were left to read");
}

/// Runs `work` on a thread of its own, which must end by itself and wait
/// for no lock that has a hook
pub(super) fn without_waiting<T: Send + 'static>(
    what: &str,
    work: impl FnOnce() -> T + Send + 'static,
) -> T {
    let (done, finished) = mpsc::channel();
    std::thread::spawn(move || {
        let waits = Rc::new(RefCell::new(Vec::new()));
        let on = |lock: &'static str| {
            let waits = Rc::clone(&waits);
            move || waits.borrow_mut().push(lock)
        };
        fp::on_ddl_guard_waiting(on("DDL guard"));
        fp::on_statement_gate_blocked(on("statement gate"));
        fp::on_txn_gate_wait(on("transaction gate"));
        let out = work();
        let _ = done.send((out, waits.take()));
    });
    let (out, waits) = finished
        .recv_timeout(Duration::from_secs(30))
        .unwrap_or_else(|_| panic!("{what}: fails or waits for the open result"));
    assert!(waits.is_empty(), "{what}: waits for {waits:?}");
    out
}

/// What an event is to a result still open
#[derive(Clone, Copy, PartialEq)]
enum Does {
    Nothing,
    /// Takes rows away from every view, as a truncate or a drop does
    /// whichever its table
    TakesRows,
    /// Changes the columns of `u` or what its name stands for
    ChangesU,
}

/// What another connection does
const EVENTS: &[(Does, &[&str])] = &[
    (Does::Nothing, &[]),
    (
        Does::Nothing,
        &[
            "DELETE FROM t WHERE id = 2800",
            "UPDATE t SET v = 1 WHERE id = 2700",
            "INSERT INTO t (id, v) VALUES (4000, 1)",
        ],
    ),
    (
        Does::Nothing,
        &[
            "DELETE FROM u WHERE id = 1",
            "INSERT INTO u VALUES (3, 2700)",
        ],
    ),
    (
        Does::Nothing,
        &[
            "DELETE FROM u WHERE id = 1",
            "UPDATE u SET x = 2700 WHERE id = 2",
            "PRAGMA CHECKPOINT",
            "VACUUM",
        ],
    ),
    (Does::TakesRows, &["TRUNCATE TABLE t"]),
    (Does::TakesRows, &["TRUNCATE TABLE u"]),
    (Does::TakesRows, &["TRUNCATE TABLE other"]),
    (Does::TakesRows, &["DROP TABLE t"]),
    (Does::TakesRows, &["DROP TABLE u"]),
    (
        Does::TakesRows,
        &[
            "DROP TABLE t",
            "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)",
            "INSERT INTO t VALUES (7, 1)",
        ],
    ),
    (
        Does::TakesRows,
        &[
            "DROP TABLE u",
            "CREATE TABLE u (id INTEGER PRIMARY KEY, x INTEGER)",
            "INSERT INTO u VALUES (1, 2700)",
        ],
    ),
    (
        Does::Nothing,
        &["ALTER TABLE t ADD COLUMN w INTEGER DEFAULT 5"],
    ),
    (
        Does::ChangesU,
        &["ALTER TABLE u ADD COLUMN w INTEGER DEFAULT 5"],
    ),
    (Does::Nothing, &["ALTER TABLE t DROP COLUMN v"]),
    (Does::ChangesU, &["ALTER TABLE u DROP COLUMN x"]),
    // The column is back under its name and type, without its values
    (
        Does::ChangesU,
        &[
            "ALTER TABLE u DROP COLUMN x",
            "ALTER TABLE u ADD COLUMN x INTEGER",
        ],
    ),
    (Does::ChangesU, &["ALTER TABLE u RENAME COLUMN x TO y"]),
    (Does::Nothing, &["ALTER TABLE t RENAME TO t2"]),
    (Does::ChangesU, &["ALTER TABLE u RENAME TO u2"]),
    (
        Does::ChangesU,
        &[
            "ALTER TABLE u RENAME TO u2",
            "CREATE TABLE u (id INTEGER PRIMARY KEY, x INTEGER)",
        ],
    ),
    (
        Does::Nothing,
        &["CREATE TABLE fresh (id INTEGER PRIMARY KEY)"],
    ),
    (Does::Nothing, &["CREATE INDEX t_v ON t (v)"]),
    (Does::Nothing, &["CREATE INDEX u_x ON u (x)"]),
    (Does::Nothing, &["PRAGMA CHECKPOINT"]),
    (Does::Nothing, &["VACUUM"]),
];

/// Only a scan of sealed rows notices that rows were taken away, and it does
/// at its end: each row still comes, then the error. A set not read yet
/// notices at once, and also that `u` changed
#[test]
fn what_another_connection_does_shows_as_a_lost_view_or_an_unread_set() {
    let mut missed = Vec::new();
    let mut n = 0;
    for sealed in [false, true] {
        for (sql, path) in PATHS {
            let streamed = path != Path::Called;
            for begin in [false, true] {
                for (does, others) in EVENTS {
                    n += 1;
                    let case = format!("sealed {sealed}, BEGIN {begin}: {sql}; others: {others:?}");
                    let dir = tempfile::tempdir().unwrap();
                    let db = open(&format!("other_{n}"), sealed, &dir);
                    let reader = db.clone();
                    if begin {
                        reader.execute("BEGIN", ()).unwrap();
                    }
                    let mut rows = reader.query(sql, ()).unwrap();
                    assert_eq!(first(&db, &mut rows), (1, streamed), "{case}");
                    let other = db.clone();
                    without_waiting(&case, move || {
                        for sql in *others {
                            other.execute(sql, ()).unwrap();
                        }
                    });
                    // A transaction's statement read the set in its call
                    let unread = path == Path::Unread && !begin;
                    match does {
                        Does::TakesRows if unread => {
                            let want = (&[][..], Some(Error::ViewOvertaken));
                            note_rest(&mut missed, rows, want, &case);
                        }
                        Does::ChangesU if unread => {
                            note_rest(&mut missed, rows, (&[], Some(changed("u"))), &case);
                        }
                        _ => {
                            let lost = sealed && streamed && *does == Does::TakesRows;
                            assert_rest(rows, &[2800, 2900], streamed && !sealed, lost, &case);
                        }
                    }
                    assert_eq!(db.engine().registry().min_reader_seq(), None, "{case}");
                }
            }
        }
    }
    assert!(missed.is_empty(), "{}", missed.join("\n"));
}

/// Where the reading session runs its statement
#[derive(Clone, Copy, Debug, PartialEq)]
enum Reader {
    Alone,
    /// After a `BEGIN` of the session
    Session,
    /// In a transaction handle
    Handle,
}

/// What the transaction wrote before its statement, in `t` or not, and the
/// ids the statement then gives after the first
type Written = (&'static [&'static str], bool, &'static [i64]);

const NOTHING_WRITTEN: Written = (&[], false, &[2800, 2900]);

const WRITTEN: [Written; 3] = [
    NOTHING_WRITTEN,
    (
        &["INSERT INTO u VALUES (3, 2700)"],
        false,
        &[2700, 2800, 2900],
    ),
    (
        &[
            "INSERT INTO t (id, v) VALUES (4000, 1)",
            "INSERT INTO u VALUES (3, 2700)",
            "DELETE FROM u WHERE id = 1",
        ],
        true,
        &[2700, 2900, 4000],
    ),
];

const TRUNCATE: &str = "TRUNCATE TABLE u";

/// What the reading session does next, in its transaction
const LATER: &[&[&str]] = &[
    &["COMMIT"],
    &["ROLLBACK"],
    &["INSERT INTO u VALUES (4, 2600)"],
    &["DELETE FROM u"],
    &["DELETE FROM t WHERE id = 2900"],
    &["INSERT INTO t (id, v) VALUES (5000, 1)"],
    &["DELETE FROM t WHERE id = 2900", "ROLLBACK"],
    &["COMMIT", TRUNCATE],
    &["ROLLBACK", TRUNCATE],
];

/// What it does next with none open
const LATER_ALONE: &[&[&str]] = &[
    &["BEGIN"],
    &["BEGIN", "DELETE FROM u", "DELETE FROM t", "COMMIT"],
    &["BEGIN", "DELETE FROM u", "DELETE FROM t", "ROLLBACK"],
    &["DELETE FROM t WHERE id = 2900"],
    &[TRUNCATE],
];

/// One statement of `reader` on `db`, after `written` and before `later`
fn own_session(
    db: &Database,
    (sql, path, sealed): (&str, Path, bool),
    (reader, level): (Reader, IsolationLevel),
    (writes, in_t, want): Written,
    later: &'static [&'static str],
    (missed, case): (&mut Vec<String>, &str),
) {
    let streamed = path != Path::Called;
    let snapshot = level == IsolationLevel::SnapshotIsolation;
    let session = db.clone();
    session
        .execute(
            match snapshot {
                true => "SET isolation_level = 'SNAPSHOT'",
                false => "SET isolation_level = 'READ COMMITTED'",
            },
            (),
        )
        .unwrap();
    if reader == Reader::Session {
        session.execute("BEGIN", ()).unwrap();
    }
    let mut handle =
        (reader == Reader::Handle).then(|| session.begin_with_isolation(level).unwrap());
    for sql in writes {
        match &mut handle {
            Some(tx) => tx.execute(sql, ()).unwrap(),
            None => session.execute(sql, ()).unwrap(),
        };
    }
    let mut rows = match &mut handle {
        Some(tx) => tx.query(sql, ()).unwrap(),
        None => session.query(sql, ()).unwrap(),
    };
    // A statement under a snapshot has no view of its own, only the one its
    // transaction registers. Without one the scan's hot rows are read in the
    // call, as those of a table its transaction wrote, and its sealed rows
    // end unchecked
    let own_view = streamed && !snapshot && (sealed || !in_t);
    let view = own_view || (snapshot && reader != Reader::Alone);
    assert_eq!(first(db, &mut rows), (1, view), "{case}");
    // Both stay open unless `later` ends them
    let _ended = without_waiting(case, move || {
        for &sql in later {
            match (&mut handle, sql) {
                (Some(tx), "COMMIT") => tx.commit().unwrap(),
                (Some(tx), "ROLLBACK") => tx.rollback().unwrap(),
                (Some(tx), sql) if sql != TRUNCATE => {
                    tx.execute(sql, ()).unwrap();
                }
                (_, sql) => {
                    session.execute(sql, ()).unwrap();
                }
            }
        }
        (session, handle)
    });
    let truncated = later.contains(&TRUNCATE);
    if truncated && path == Path::Unread && reader == Reader::Alone && !snapshot {
        note_rest(missed, rows, (&[], Some(Error::ViewOvertaken)), case);
        return;
    }
    let lost = sealed && own_view && truncated;
    // The error comes after the sealed rows and before the hot one
    let want = match lost && in_t {
        true => &want[..want.len() - 1],
        false => want,
    };
    assert_rest(rows, want, own_view && !sealed, lost, case);
}

/// The result keeps what its transaction saw, its own rows included, also
/// once that has ended, and one of no transaction what its statement saw:
/// only a truncate is met, as above, and not under a snapshot
#[test]
fn what_its_own_session_does_leaves_an_open_result_as_it_was() {
    let mut missed = Vec::new();
    let mut n = 0;
    for sealed in [false, true] {
        for (sql, path) in PATHS {
            for level in [
                IsolationLevel::ReadCommitted,
                IsolationLevel::SnapshotIsolation,
            ] {
                for reader in [Reader::Alone, Reader::Session, Reader::Handle] {
                    let (written, later) = match reader {
                        Reader::Alone => (&WRITTEN[..1], LATER_ALONE),
                        _ => (&WRITTEN[..], LATER),
                    };
                    for own in written {
                        for next in later {
                            n += 1;
                            let case = format!(
                                "{reader:?}, {level:?}, sealed {sealed}: {:?}; {sql}; {next:?}",
                                own.0
                            );
                            let dir = tempfile::tempdir().unwrap();
                            let db = open(&format!("own_{n}"), sealed, &dir);
                            let read = (sql, path, sealed);
                            let note = (&mut missed, &*case);
                            own_session(&db, read, (reader, level), *own, next, note);
                        }
                    }
                }
            }
        }
    }
    assert!(missed.is_empty(), "{}", missed.join("\n"));
}

/// What an open result can hold: the engine, by its owners, and `t` and `u`,
/// by the owners of their stores, a transaction and a registered view
pub(super) fn held(db: &Database) -> (usize, (usize, usize, usize, bool)) {
    let [t, u] = ["t", "u"].map(|name| {
        let store = db.engine().get_version_store(name).unwrap();
        Arc::strong_count(&store)
    });
    let registry = db.engine().registry();
    let view = registry.min_reader_seq().is_some();
    let engine = Arc::strong_count(db.engine());
    (engine, (t, u, registry.active_count(), view))
}

/// Drops the sets this thread kept from earlier runs, which a call takes in
/// place of a read: a session that ends clears them
pub(super) fn forget_kept_sets(db: &Database) {
    drop(db.clone());
}

#[test]
fn an_open_result_moves_between_threads_and_ends_with_nothing_held() {
    // An hour: only the hook passes it
    const TIMEOUT: u64 = 3_600_000;
    for sealed in [false, true] {
        for (sql, path) in PATHS {
            let streamed = path != Path::Called;
            let case = format!("sealed {sealed}: {sql}");
            let dir = tempfile::tempdir().unwrap();
            let db = open(&format!("held_{path:?}"), sealed, &dir);
            let idle = held(&db);
            let (engine, (t, u, active, view)) = idle;
            assert_eq!((active, view), (0, false), "{case}");
            // A hot scan holds its store beside the view, and `u` is let go
            let hot = usize::from(streamed && !sealed);
            let open = (t + hot, u, 0, streamed);
            let start = |sql: &str| {
                forget_kept_sets(&db);
                let mut rows = db.query_with_timeout(sql, (), TIMEOUT).unwrap();
                assert_eq!(next(&mut rows).unwrap().unwrap(), 1, "{case}");
                let (owners, now) = held(&db);
                assert_eq!(now, open, "{case}: open");
                // An unread set is read through the engine
                assert_eq!(owners > engine, path == Path::Unread, "{case}: the engine");
                rows
            };

            // Once the set is read nothing holds the engine
            let mut rows = start(sql);
            assert_eq!(next(&mut rows).unwrap().unwrap(), 2800, "{case}");
            assert_eq!(held(&db), (engine, open), "{case}: the set read");
            drop(rows);
            // Nor when the call takes the set an earlier run kept
            let mut rows = db.query(sql, ()).unwrap();
            assert_eq!(next(&mut rows).unwrap().unwrap(), 1, "{case}");
            assert_eq!(held(&db), (engine, open), "{case}: a kept set");
            drop(rows);

            // Read to its end on another thread
            let rows = start(sql);
            let (ids, error) = without_waiting(&case, move || rest(rows));
            assert_eq!(ids, [2800, 2900], "{case}");
            assert!(error.is_none(), "{case}: {error:?}");
            assert_eq!(held(&db), idle, "{case}: read to its end");

            // Dropped with rows still to come, here and on another thread
            drop(start(sql));
            assert_eq!(held(&db), idle, "{case}: dropped");
            let rows = start(sql);
            without_waiting(&case, move || drop(rows));
            assert_eq!(held(&db), idle, "{case}: dropped elsewhere");

            // Ended by the error of row 2900, and not dropped yet
            let fails = "CAST(CASE WHEN id = 2900 THEN 'bad' ELSE '1' END AS INTEGER) = 1";
            let failing = sql.replace("FROM u)", &format!("FROM u) AND {fails}"));
            if streamed {
                let mut rows = start(&failing);
                assert_eq!(next(&mut rows).unwrap().unwrap(), 2800, "{case}");
                let error = next(&mut rows).unwrap().unwrap_err();
                assert!(matches!(error, Error::Type(_)), "{case}: {error:?}");
                assert_eq!(held(&db), idle, "{case}: failed, not dropped");
                assert!(next(&mut rows).is_none(), "{case}");
            } else {
                let error = db.query(&failing, ()).err().unwrap();
                assert!(matches!(error, Error::Type(_)), "{case}: {error:?}");
                assert_eq!(held(&db), idle, "{case}: failed in the call");
            }

            // Past its deadline: rows read in the call still come
            let mut rows = start(sql);
            let (read, mut rows) = without_waiting(&case, move || {
                // The hook is this thread's alone and ends with it
                fp::pass_deadline_after_here(DeadlineSite::Result, 0);
                let read: Vec<_> = std::iter::from_fn(|| next(&mut rows)).take(2).collect();
                (read, rows)
            });
            if streamed {
                assert!(
                    matches!(read[..], [Err(Error::QueryCancelled)]),
                    "{case}: {read:?}"
                );
                assert_eq!(held(&db), idle, "{case}: cancelled, not dropped");
            } else {
                assert!(matches!(read[..], [Ok(2800), Ok(2900)]), "{case}: {read:?}");
            }
            assert!(next(&mut rows).is_none(), "{case}");
        }
    }
}

/// The reads that join, sort or read a view have all their rows when the
/// call returns: the tables may be gone by then
#[test]
fn joined_sorted_and_view_rows_are_all_read_in_the_call() {
    const SET: &str = "WHERE t.v = 1 OR t.id IN (SELECT x FROM u)";
    let mut n = 0;
    for sealed in [false, true] {
        for (from, after, streaming_join) in [
            ("t JOIN one ON one.id = t.one", "", false),
            ("one JOIN t ON one.id = t.one", "", false),
            ("t JOIN one ON one.id < t.id + 5", "", false),
            ("t LEFT JOIN one ON one.id = t.one", "", false),
            ("t JOIN one ON one.n = t.one", " LIMIT 100", true),
            ("t", " ORDER BY t.id", false),
            ("tv AS t", "", false),
        ] {
            n += 1;
            let sql = format!("SELECT t.id FROM {from} {SET}{after}");
            let case = format!("sealed {sealed}: {sql}");
            let dir = tempfile::tempdir().unwrap();
            let db = open(&format!("in_call_{n}"), sealed, &dir);
            let joins = fp::streaming_joins_streamed();
            let mut rows = db.query(&sql, ()).unwrap();
            let streamed = fp::streaming_joins_streamed() > joins;
            assert_eq!(streamed, streaming_join, "{case}");
            assert_eq!(first(&db, &mut rows), (1, false), "{case}");
            let other = db.clone();
            without_waiting(&case, move || {
                for sql in ["DROP VIEW tv", "DROP TABLE t", "DROP TABLE u"] {
                    other.execute(sql, ()).unwrap();
                }
            });
            assert_rest(rows, &[2800, 2900], false, false, &case);
        }
    }
}
