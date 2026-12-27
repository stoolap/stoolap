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

//! The set of an autocommit statement's `IN` subquery, read after its call
//! returned, when a row first needs it: it is the set the statement's own
//! view gives, or the row that needs it ends the result with an error, and
//! what one result reads or fails to read is no other statement's answer.

#![cfg(feature = "test-failpoints")]

use std::cell::Cell;
use std::rc::Rc;
use std::sync::Arc;

use stoolap::executor::DeadlineSite;
use stoolap::test_failpoints as fp;
use stoolap::{Database, Error};

use super::open_result_test::{
    changed, file_dsn, forget_kept_sets, held, next, note_rest, open, open_at, rest,
    without_waiting, STREAMED, UNREAD,
};

const LOST: Option<Error> = Some(Error::ViewOvertaken);

/// `UNREAD` with a block that runs as a statement of its own
const GROUPED: &str = "SELECT id FROM t WHERE v = 1 OR id IN (SELECT MAX(x) FROM u GROUP BY id)";

/// `UNREAD` with a set in the set, whose tables are opened together
const NESTED: &str = "SELECT id FROM t WHERE v = 1 \
                      OR id IN (SELECT x FROM u WHERE x IN (SELECT x FROM u))";

/// `x` is then the column of the ids, and what it was once run again
const SWAP: &[&str] = &[
    "ALTER TABLE u RENAME COLUMN id TO was",
    "ALTER TABLE u RENAME COLUMN x TO id",
    "ALTER TABLE u RENAME COLUMN was TO x",
];

fn run(db: &Database, sqls: &[&str]) {
    for sql in sqls {
        db.execute(sql, ()).unwrap();
    }
}

fn answer(db: &Database, sql: &str) -> (Vec<i64>, Option<Error>) {
    rest(db.query(sql, ()).unwrap())
}

/// `sql` on a new database after `setup`, hot and sealed: its rows up to
/// `last`, `events` on another connection, and the rest, noted in `missed`
/// where it is not `want`
fn after_events(
    missed: &mut Vec<String>,
    (setup, sql): (&[&str], &str),
    last: Option<i64>,
    events: &'static [&'static str],
    want: (&[i64], Option<Error>),
) {
    for sealed in [false, true] {
        let case = format!("sealed {sealed}: {sql}; after {last:?}: {events:?}");
        let dir = tempfile::tempdir().unwrap();
        let db = open("late_set", sealed, &dir);
        run(&db, setup);
        if sealed {
            db.engine().seal_for_test().unwrap();
        }
        let mut rows = db.query(sql, ()).unwrap();
        while last.is_some() && next(&mut rows).unwrap().unwrap() != last.unwrap() {}
        let other = db.clone();
        without_waiting(&case, move || run(&other, events));
        note_rest(missed, rows, want.clone(), &case);
    }
}

/// Between the call and the first row nothing is read yet
#[test]
fn an_event_before_the_first_row_meets_the_row_that_needs_the_set() {
    const TRUNCATE: &[&str] = &["TRUNCATE TABLE other"];
    const ADD: &[&str] = &["ALTER TABLE u ADD COLUMN w INTEGER DEFAULT 5"];
    let missed = &mut Vec::new();
    for (events, error) in [(TRUNCATE, LOST), (ADD, Some(changed("u")))] {
        after_events(missed, (&[], UNREAD), None, events, (&[1], error.clone()));
        after_events(missed, (&[], STREAMED), None, events, (&[], error));
    }
    assert!(missed.is_empty(), "{}", missed.join("\n"));
}

/// A set the result can no longer give is not read for its error
#[test]
fn a_set_lost_before_the_row_that_needs_it_is_not_read() {
    for sql in [UNREAD, GROUPED] {
        for (event, error) in [
            ("TRUNCATE TABLE other", Error::ViewOvertaken),
            ("ALTER TABLE u ADD COLUMN w INTEGER", changed("u")),
        ] {
            let db = Database::open_in_memory().unwrap();
            run(&db, &["CREATE TABLE other (id INTEGER PRIMARY KEY)"]);
            run(&db, &["CREATE TABLE u (id INTEGER PRIMARY KEY, x INTEGER)"]);
            run(&db, &["CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)"]);
            run(&db, &["INSERT INTO t VALUES (1, 1), (2, 2)"]);
            let mut rows = db.query(sql, ()).unwrap();
            assert_eq!(next(&mut rows), Some(Ok(1)));
            run(&db, &[event]);
            let opened = Rc::new(Cell::new(false));
            let seen = Rc::clone(&opened);
            fp::after_select_table_opened(move || seen.set(true));
            assert_eq!(rest(rows), (vec![], Some(error)), "{event}: {sql}");
            assert!(!opened.get(), "{event}: {sql}");
        }
    }
}

/// Of two sets, each is read when a row needs it and checked by itself
#[test]
fn each_of_two_sets_meets_what_came_before_its_own_read() {
    const BOTH: &str = "SELECT id FROM t WHERE v = 1 OR id IN (SELECT x FROM u) \
                        OR id > 2950 AND id IN (SELECT id + 2959 FROM other)";
    const SECOND_UNNEEDED: &str = "SELECT id FROM t WHERE v = 1 OR id IN (SELECT x FROM u) \
                                   OR id > 5000 AND id IN (SELECT id + 2959 FROM other)";
    const SETUP: &[&str] = &["INSERT INTO other VALUES (1)"];
    const TRUNCATE: &[&str] = &["TRUNCATE TABLE one"];
    const ADD: &[&str] = &["ALTER TABLE other ADD COLUMN w INTEGER DEFAULT 5"];
    const ADD_U: &[&str] = &["ALTER TABLE u ADD COLUMN w INTEGER DEFAULT 5"];
    let missed = &mut Vec::new();
    let both = (SETUP, BOTH);
    let all = (&[2800, 2900, 2960][..], None);
    after_events(missed, both, Some(1), &[], all);
    after_events(missed, both, Some(2800), TRUNCATE, (&[2900], LOST));
    let lost = Some(changed("other"));
    after_events(missed, both, Some(1), ADD, (&[2800, 2900], lost.clone()));
    after_events(missed, both, Some(2800), ADD, (&[2900], lost));
    // The set of `u` is read by then
    after_events(missed, both, Some(2800), ADD_U, (&[2900, 2960], None));
    let unneeded = (SETUP, SECOND_UNNEEDED);
    after_events(missed, unneeded, Some(1), ADD, (&[2800, 2900], None));
    assert!(missed.is_empty(), "{}", missed.join("\n"));
}

/// A block that runs as a statement of its own, and one over a view
#[test]
fn a_set_found_by_name_is_the_one_its_statement_named() {
    const VIEWED: &str = "SELECT id FROM t WHERE v = 1 OR id IN (SELECT x FROM ux)";
    const SETUP: &[&str] = &["CREATE VIEW ux AS SELECT x FROM u"];
    const OTHER_U: &[&str] = &[
        "ALTER TABLE u RENAME TO u2",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, x INTEGER)",
        "INSERT INTO u VALUES (1, 2700)",
    ];
    const OTHER_VIEW: &[&str] = &["DROP VIEW ux", "CREATE VIEW ux AS SELECT id AS x FROM u"];
    const SAME_VIEW: &[&str] = &["DROP VIEW ux", "CREATE VIEW ux AS SELECT x FROM u"];
    let missed = &mut Vec::new();
    let whole = (&[2800, 2900][..], None);
    for sql in [UNREAD, GROUPED, VIEWED] {
        let read = (SETUP, sql);
        after_events(missed, read, Some(1), &[], whole.clone());
        for events in [SWAP, OTHER_U] {
            after_events(missed, read, Some(1), events, (&[], Some(changed("u"))));
        }
        after_events(missed, read, Some(1), &["DROP TABLE u"], (&[], LOST));
    }
    let view = (SETUP, VIEWED);
    for events in [&["DROP VIEW ux"], OTHER_VIEW] {
        after_events(missed, view, Some(1), events, (&[], Some(changed("ux"))));
    }
    after_events(missed, view, Some(1), SAME_VIEW, whole);
    assert!(missed.is_empty(), "{}", missed.join("\n"));
}

/// The sets one thread keeps from run to run: an open result takes none that
/// is newer than its view, and keeps none a later statement would take
#[test]
fn an_open_result_and_later_statements_do_not_share_a_set() {
    let missed = &mut Vec::new();
    let dir = tempfile::tempdir().unwrap();
    let hot = "memory://late_set_kept".to_string();
    for (sealed, dsn) in [(false, hot), (true, file_dsn(&dir))] {
        let db = open_at(&dsn, sealed);
        let start = || {
            forget_kept_sets(&db);
            let mut rows = db.query(UNREAD, ()).unwrap();
            assert_eq!(next(&mut rows).unwrap().unwrap(), 1);
            rows
        };
        let runs = |want: &[i64], case: &str| {
            for run in ["first", "second"] {
                let got = answer(&db, UNREAD);
                assert_eq!(got, (want.to_vec(), None), "sealed {sealed}: {run} {case}");
            }
        };

        // Another statement has kept the set of the newer rows
        let rows = start();
        run(&db, &["UPDATE u SET x = 2700 WHERE id = 1"]);
        runs(&[1, 2700, 2900], "after the update");
        let older = (&[2800, 2900][..], None);
        note_rest(missed, rows, older, &format!("sealed {sealed}: update"));
        runs(&[1, 2700, 2900], "after the older set was read");

        // The empty set is the answer of the statements after the truncate
        let rows = start();
        run(&db, &["TRUNCATE TABLE u"]);
        runs(&[1], "after the truncate");
        let lost = (&[][..], LOST);
        note_rest(missed, rows, lost, &format!("sealed {sealed}: truncate"));
        runs(&[1], "after the lost set");

        // The set that failed is read anew
        run(&db, &["INSERT INTO u VALUES (1, 2600)"]);
        let rows = start();
        run(&db, &["ALTER TABLE u ADD COLUMN w INTEGER"]);
        let lost = (&[][..], Some(changed("u")));
        note_rest(missed, rows, lost, &format!("sealed {sealed}: alter"));
        runs(&[1, 2600], "after the changed table");
    }
    assert!(missed.is_empty(), "{}", missed.join("\n"));
}

/// What comes while the set is read is met by the same row, once the read is
/// over, and the set read by then is kept for no other statement
#[test]
fn an_event_while_the_set_is_read_ends_the_result() {
    type Event = fn(&Database);
    const EVENTS: [(Event, Option<Error>, &[i64]); 6] = [
        (|db| run(db, &["TRUNCATE TABLE u"]), LOST, &[1]),
        // The view has neither the rows that went nor the one that came
        (
            |db| run(db, &["TRUNCATE TABLE u", "INSERT INTO u VALUES (3, 2700)"]),
            LOST,
            &[1, 2700],
        ),
        (|db| run(db, &["DROP TABLE other"]), LOST, &[1, 2800, 2900]),
        (
            |db| run(db, &["ALTER TABLE u ADD COLUMN w INTEGER"]),
            None,
            &[1, 2800, 2900],
        ),
        // `x` is then the ids of `u`, 1 and 2
        (|db| run(db, SWAP), None, &[1, 2]),
        (|db| db.close().unwrap(), Some(Error::EngineNotOpen), &[]),
    ];
    let missed = &mut Vec::new();
    for sealed in [false, true] {
        for sql in [UNREAD, GROUPED, NESTED] {
            for (at, (event, error, after)) in EVENTS.into_iter().enumerate() {
                let case = format!("sealed {sealed}, event {at}: {sql}");
                let dir = tempfile::tempdir().unwrap();
                let db = open("during_the_read", sealed, &dir);
                let mut rows = db.query(sql, ()).unwrap();
                assert_eq!(next(&mut rows).unwrap().unwrap(), 1, "{case}");
                let other = db.clone();
                let met = case.clone();
                let come = move || without_waiting(&met, move || event(&other));
                match sql {
                    // Once both tables are open
                    NESTED => fp::after_select_table_opened(|| fp::after_select_table_opened(come)),
                    _ => fp::after_select_table_opened(come),
                }
                let error = error.or_else(|| Some(changed("u")));
                note_rest(missed, rows, (&[], error), &case);
                let runs = if after.is_empty() { 0 } else { 2 };
                for _ in 0..runs {
                    let run = format!("{case}, run again");
                    note_rest(missed, db.query(sql, ()).unwrap(), (after, None), &run);
                }
            }
        }
    }
    assert!(missed.is_empty(), "{}", missed.join("\n"));
}

/// A set found by name is read again when a name stood for something else
/// under its read, even if it stands for the same again by the end
#[test]
fn a_set_read_while_its_names_changed_and_changed_back_is_read_again() {
    for sealed in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let db = open("names_and_back", sealed, &dir);
        let mut rows = db.query(GROUPED, ()).unwrap();
        assert_eq!(next(&mut rows).unwrap().unwrap(), 1);
        let (there, back) = (db.clone(), db.clone());
        // As the read begins, and once it opened the table by those names
        fp::after_cache_stamp_publish_read(move || {
            without_waiting("the swap", move || run(&there, SWAP));
            fp::after_select_table_opened(move || {
                without_waiting("the swap back", move || run(&back, SWAP));
            });
        });
        assert_eq!(rest(rows), (vec![2800, 2900], None), "sealed {sealed}");
        assert_eq!(answer(&db, GROUPED), (vec![1, 2800, 2900], None));
    }
}

/// The read of the set is inside the statement's deadline
#[test]
fn a_deadline_passed_while_the_set_is_read_ends_the_result() {
    for sealed in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let db = open("set_past_deadline", sealed, &dir);
        let idle = held(&db);
        let mut rows = db.query_with_timeout(UNREAD, (), 3_600_000).unwrap();
        assert_eq!(next(&mut rows).unwrap().unwrap(), 1);
        let (read, mut rows) = without_waiting("the set's read", move || {
            // The hook is this thread's alone and ends with it
            fp::pass_deadline_after_here(DeadlineSite::Block, 0);
            (next(&mut rows), rows)
        });
        let cancelled = Some(Err(Error::QueryCancelled));
        assert_eq!(read, cancelled, "sealed {sealed}");
        assert_eq!(held(&db), idle, "sealed {sealed}: cancelled, not dropped");
        assert!(next(&mut rows).is_none(), "sealed {sealed}");
        assert_eq!(answer(&db, UNREAD), (vec![1, 2800, 2900], None));
    }
}

/// Which statements leave their sets to the result, by what it holds of the
/// engine when the call returns, before any row
#[test]
fn a_statement_whose_call_needs_its_rows_or_versions_reads_its_sets_there() {
    const WHERE: &str = "WHERE v = 1 OR id IN (SELECT x FROM u)";
    let late = |from: &str| format!("SELECT id FROM {from} {WHERE}");
    let set = |set: &str| format!("SELECT id FROM t WHERE v = 1 OR id IN ({set})");
    let left_to_the_result = [
        late("t"),
        format!("SELECT DISTINCT id FROM t {WHERE}"),
        format!("SELECT * FROM t {WHERE}"),
        "SELECT id FROM t WHERE v = 1 OR id = ANY (SELECT x FROM u)".to_string(),
        set("SELECT x FROM ux"),
        set("SELECT x FROM (SELECT x FROM u) AS d"),
        set("SELECT MAX(x) FROM u GROUP BY id"),
        set("SELECT x FROM u WHERE x IN (SELECT x FROM ux)"),
        set("SELECT x FROM u UNION SELECT x FROM ux"),
    ];
    let read_in_the_call = [
        // The call reads the rows of what is no table
        late("tv"),
        late("(SELECT * FROM t) AS d"),
        format!("WITH d AS (SELECT id, v FROM t) {}", late("d")),
        // The call sorts, merges, counts or skips the rows
        format!("SELECT id FROM t {WHERE} ORDER BY id"),
        format!("SELECT DISTINCT id FROM t {WHERE} ORDER BY id"),
        format!("SELECT id FROM t {WHERE} LIMIT 1000"),
        format!("SELECT DISTINCT id FROM t {WHERE} LIMIT 1000"),
        format!("SELECT id FROM t {WHERE} OFFSET 0"),
        format!("SELECT id FROM t {WHERE} UNION ALL SELECT id FROM other"),
        format!("SELECT id FROM t {WHERE} GROUP BY id"),
        format!("SELECT DISTINCT ON (id) id FROM t {WHERE}"),
        // or computes an item over them
        format!("SELECT id + 0 FROM t {WHERE}"),
        "SELECT t.id FROM t JOIN one ON one.id = t.one WHERE t.v = 1 OR t.id IN (SELECT x FROM u)"
            .to_string(),
        // The set belongs to a statement inside this one
        "SELECT id FROM picked".to_string(),
        format!("SELECT id FROM (SELECT id FROM t {WHERE} LIMIT 1000) AS d"),
        // The versions of a point in time outlive no call
        set("SELECT x FROM u AS OF TIMESTAMP '2200-01-01 00:00:00'"),
        late("t AS OF TIMESTAMP '2200-01-01 00:00:00'"),
        // A name of the set's own WITH may hide a table
        set("WITH c AS (SELECT x FROM u) SELECT x FROM c"),
    ];
    let missed = &mut Vec::new();
    let dir = tempfile::tempdir().unwrap();
    for sealed in [false, true] {
        let path = tempfile::tempdir_in(&dir).unwrap();
        let db = open("which_statements", sealed, &path);
        let views = [
            "CREATE VIEW ux AS SELECT x FROM u".to_string(),
            format!("CREATE VIEW picked AS SELECT id FROM t {WHERE}"),
        ];
        for view in &views {
            run(&db, &[view]);
        }
        let (idle, _) = held(&db);
        let late = left_to_the_result.iter().map(|sql| (sql, true));
        let called = read_in_the_call.iter().map(|sql| (sql, false));
        for (sql, late) in late.chain(called) {
            forget_kept_sets(&db);
            let rows = db.query(sql, ()).unwrap();
            if (held(&db).0 > idle) != late {
                missed.push(format!("sealed {sealed}: late is not {late}: {sql}"));
            }
            note_rest(missed, rows, (&[1, 2800, 2900], None), sql);
        }
        // In a transaction, and in autocommit under SNAPSHOT
        for (before, after) in [
            ("BEGIN", "ROLLBACK"),
            (
                "SET isolation_level = 'SNAPSHOT'",
                "SET isolation_level = 'READ COMMITTED'",
            ),
        ] {
            run(&db, &[before]);
            forget_kept_sets(&db);
            let rows = db.query(UNREAD, ()).unwrap();
            if held(&db).0 > idle {
                missed.push(format!("sealed {sealed}: late after {before}"));
            }
            note_rest(missed, rows, (&[1, 2800, 2900], None), before);
            run(&db, &[after]);
        }
    }
    assert!(missed.is_empty(), "{}", missed.join("\n"));
}

/// The set holds what the snapshot the caller gave has written and not
/// committed, which no later read finds without it
#[test]
fn a_set_read_through_a_snapshot_the_caller_gives_holds_its_writes() {
    use stoolap::core::{IsolationLevel, Row, Value};
    use stoolap::executor::context::StatementSnapshot;
    use stoolap::storage::traits::Engine;
    use stoolap::{ExecutionContext, Executor};
    let missed = &mut Vec::new();
    for sealed in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let db = open("callers_snapshot", sealed, &dir);
        let engine = db.engine();
        let executor = Executor::new(Arc::clone(engine));
        let snapshot = StatementSnapshot::new(
            engine.begin_transaction().unwrap(),
            IsolationLevel::ReadCommitted,
            None,
        );
        let written = Row::from_values(vec![Value::Integer(50), Value::Integer(2700)]);
        let mut u = snapshot.get_table("u").unwrap();
        u.insert(written).unwrap();
        let given = ExecutionContext::new().with_statement_snapshot(snapshot);
        let own = ExecutionContext::new();
        for sql in [UNREAD, GROUPED] {
            for (ctx, want) in [
                (&own, &[1, 2800, 2900][..]),
                (&given, &[1, 2700, 2800, 2900]),
                (&own, &[1, 2800, 2900]),
            ] {
                let mut result = executor.execute_with_context(sql, ctx).unwrap();
                let mut got = Vec::new();
                while result.next() {
                    got.push(result.row().get(0).and_then(|id| id.as_int64()).unwrap());
                }
                if got != want {
                    missed.push(format!("sealed {sealed}: {got:?}, not {want:?}: {sql}"));
                }
            }
        }
    }
    assert!(missed.is_empty(), "{}", missed.join("\n"));
}

/// A set whose table changes while the call runs is left to the result only by
/// a statement prepared for the table as it is by then
#[test]
fn a_set_whose_table_changes_in_the_call_is_read_there() {
    const ADD: &str = "ALTER TABLE u ADD COLUMN w INTEGER DEFAULT 5";
    let missed = &mut Vec::new();
    for sealed in [false, true] {
        for (sql, opened, want) in [
            // Changed before the call opens it: the statement is prepared anew
            (UNREAD, false, Ok(true)),
            // or after, which the read in the call raises
            (UNREAD, true, Err(changed("u"))),
            // The block finds its table by name as it runs
            (GROUPED, false, Ok(false)),
        ] {
            let case = format!("sealed {sealed}, u opened {opened}: {sql}");
            let dir = tempfile::tempdir().unwrap();
            let db = open("changes_in_the_call", sealed, &dir);
            let (idle, _) = held(&db);
            let other = db.clone();
            let met = case.clone();
            let add = move || without_waiting(&met, move || run(&other, &[ADD]));
            fp::after_prepared_plan_taken(move || match opened {
                true => fp::after_select_table_opened(add),
                false => add(),
            });
            let rows = db.query(sql, ());
            let late = rows.as_ref().map(|_| held(&db).0 > idle);
            if late != want.as_ref().copied() {
                missed.push(format!("{case}: {late:?}, not {want:?}"));
            }
            if let Ok(rows) = rows {
                note_rest(missed, rows, (&[1, 2800, 2900], None), &case);
            }
        }
    }
    assert!(missed.is_empty(), "{}", missed.join("\n"));
}

/// A set with a member that fails is asked row by row to the end, read once
#[test]
fn a_set_with_a_failed_member_is_read_once_and_let_go() {
    const SQL: &str = "SELECT id FROM t WHERE v = 1 \
                       OR id IN (2800, 2900) AND id IN (SELECT CAST(note AS INTEGER) FROM notes)";
    for sealed in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let db = open("failed_member", sealed, &dir);
        run(
            &db,
            &[
                "CREATE TABLE notes (note TEXT)",
                "INSERT INTO notes VALUES ('2800'), ('bad'), ('2900')",
            ],
        );
        let (idle, _) = held(&db);
        let mut rows = db.query(SQL, ()).unwrap();
        assert_eq!(next(&mut rows).unwrap().unwrap(), 1);
        assert!(held(&db).0 > idle, "sealed {sealed}: the set is not read");
        assert_eq!(next(&mut rows).unwrap().unwrap(), 2800);
        assert_eq!(held(&db).0, idle, "sealed {sealed}: the set is read");
        run(&db, &["TRUNCATE TABLE notes"]);
        // A scan of sealed rows meets the truncate at its end
        let end = sealed.then_some(Error::ViewOvertaken);
        assert_eq!(rest(rows), (vec![2900], end), "sealed {sealed}");
    }
}

/// A result whose set is not read counts as a handle on its database, as an
/// open transaction does, until the set is read
#[test]
fn a_result_with_an_unread_set_keeps_its_database_open() {
    let missed = &mut Vec::new();
    let dir = tempfile::tempdir().unwrap();
    for sealed in [false, true] {
        for (sql, unread) in [(UNREAD, true), (STREAMED, false)] {
            let case = format!("sealed {sealed}: {sql}");
            let path = tempfile::tempdir_in(&dir).unwrap();
            let db = open_at(&file_dsn(&path), sealed);
            let engine = Arc::downgrade(db.engine());
            let is_open = move || engine.upgrade().is_some_and(|engine| engine.is_open());
            let mut rows = db.query(sql, ()).unwrap();
            assert_eq!(next(&mut rows).unwrap().unwrap(), 1, "{case}");
            drop(db);
            if is_open() != unread {
                missed.push(format!("{case}: open {}, not {unread}", !unread));
            }
            let (read, open, rows) = without_waiting(&case, move || {
                let read = next(&mut rows).unwrap();
                (read, is_open(), rows)
            });
            assert_eq!(read, Ok(2800), "{case}");
            assert!(!open, "{case}: the set is read");
            assert_eq!(rest(rows), (vec![2900], None), "{case}");
        }
        // Dropped with the set unread, it closes the database too
        let path = tempfile::tempdir_in(&dir).unwrap();
        let db = open_at(&file_dsn(&path), sealed);
        let mut rows = db.query(UNREAD, ()).unwrap();
        assert_eq!(next(&mut rows).unwrap().unwrap(), 1);
        drop(db);
        drop(rows);
        let again = Database::open(&file_dsn(&path)).unwrap();
        assert_eq!(answer(&again, UNREAD), (vec![1, 2800, 2900], None));
    }
    assert!(missed.is_empty(), "{}", missed.join("\n"));
}

/// An explicit close and a restore end it at the row that needs the set
#[test]
fn a_close_and_a_restore_meet_an_unread_set() {
    let missed = &mut Vec::new();
    let dir = tempfile::tempdir().unwrap();
    for sealed in [false, true] {
        for (sql, unread) in [(UNREAD, true), (STREAMED, false)] {
            for restores in [false, true] {
                let case = format!("sealed {sealed}, restores {restores}: {sql}");
                let path = tempfile::tempdir_in(&dir).unwrap();
                let db = open_at(&file_dsn(&path), sealed);
                run(&db, &["PRAGMA SNAPSHOT"]);
                let mut rows = db.query(sql, ()).unwrap();
                assert_eq!(next(&mut rows).unwrap().unwrap(), 1, "{case}");
                let other = db.clone();
                without_waiting(&case, move || match restores {
                    true => run(&other, &["PRAGMA RESTORE"]),
                    false => other.close().unwrap(),
                });
                let want = match (unread, restores) {
                    (false, _) => (&[2800, 2900][..], None),
                    (true, true) => (&[][..], Some(changed("u"))),
                    (true, false) => (&[][..], Some(Error::EngineNotOpen)),
                };
                note_rest(missed, rows, want, &case);
                if restores {
                    assert_eq!(answer(&db, sql), (vec![1, 2800, 2900], None), "{case}");
                }
            }
        }
    }
    assert!(missed.is_empty(), "{}", missed.join("\n"));
}
