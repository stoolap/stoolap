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

//! When a statement reads the set of an `IN`, `ANY` or `ALL` subquery that
//! reads no enclosing query. The rule: once, when a row first needs it, and
//! never when none does. [`SHAPES`] holds each answer by the rule, and
//! [`WHOLE_SOURCES`] the reads that ask the WHERE of every row before LIMIT.
//! [`IN_THE_CALL`] holds what a caller that takes only
//! the first row has paid for.

use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Once;

use stoolap::core::{Result, Value};
use stoolap::functions::scalar::SleepFunction;
use stoolap::functions::{global_registry, FunctionInfo, ScalarFunction};
use stoolap::{Database, Rows};

use super::limit_subquery_volatile_test::{both, counter, CALLS};

static SET_CALLS: AtomicI64 = AtomicI64::new(0);
static REGISTER: Once = Once::new();

/// `NEXT_COUNT()` for a subquery's own rows: the same counter, its calls
/// also counted apart
#[derive(Default)]
struct SetCount;

impl ScalarFunction for SetCount {
    fn name(&self) -> &str {
        "SET_COUNT"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo {
            name: "SET_COUNT".into(),
            ..SleepFunction.info()
        }
    }

    fn evaluate(&self, _args: &[Value]) -> Result<Value> {
        SET_CALLS.fetch_add(1, Ordering::Relaxed);
        Ok(Value::Integer(CALLS.fetch_add(1, Ordering::Relaxed) + 1))
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(Self)
    }
}

const SETUP: [&str; 9] = [
    "CREATE TABLE t (id INTEGER PRIMARY KEY, note TEXT, one INTEGER)",
    "CREATE TABLE r (k INTEGER PRIMARY KEY)",
    "CREATE TABLE u (id INTEGER PRIMARY KEY)",
    "CREATE TABLE bad (note TEXT)",
    "INSERT INTO t VALUES (1, '1', 1), (2, '1', 1), (3, 'bad', 1)",
    "INSERT INTO r VALUES (1)",
    "INSERT INTO u VALUES (1)",
    "INSERT INTO bad VALUES ('bad')",
    "CREATE VIEW v AS SELECT id, note, one FROM t",
];

/// The sources a statement reads its rows `t` from
const READS: [(&str, &str); 10] = [
    ("table", "t"),
    ("view", "v AS t"),
    ("derived", "(SELECT id, note FROM t) AS t"),
    ("sorted", "(SELECT id, note FROM t ORDER BY id) AS t"),
    ("function", "generate_series(1, (SELECT 3)) AS t(id)"),
    ("join left", "t JOIN r ON r.k = t.one"),
    ("join right", "r JOIN t ON r.k = t.one"),
    ("join view", "v AS t JOIN r ON r.k = t.one"),
    ("loop left", "t JOIN r ON r.k <= t.one"),
    ("left join", "t LEFT JOIN r ON r.k = t.one"),
];

/// Where a statement runs
#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Autocommit,
    /// After a `BEGIN` of the session
    Session,
    /// In a transaction handle
    Handle,
    /// After a `BEGIN`, a row of `t` and the row of `u` written in it
    Wrote,
}

const MODES: [Mode; 4] = [Mode::Autocommit, Mode::Session, Mode::Handle, Mode::Wrote];

/// The ids a statement gives, or a part of its error with the calls of
/// `NEXT_COUNT()` when it was raised, one for each row the WHERE had asked;
/// and the calls of `SET_COUNT()`
type Answer = (
    std::result::Result<&'static [i64], (&'static str, i64)>,
    i64,
);

/// As [`Answer`], of a run
type Got = (std::result::Result<Vec<i64>, (String, i64)>, i64);

fn is(got: &Got, want: &Answer) -> bool {
    got.1 == want.1
        && match (&got.0, want.0) {
            (Ok(got), Ok(want)) => got == want,
            (Err((got, asked)), Err((want, rows))) => got.contains(want) && *asked == rows,
            _ => false,
        }
}

fn read(rows: Result<Rows>) -> std::result::Result<Vec<i64>, String> {
    rows.and_then(|rows| rows.map(|row| row?.get(0)).collect())
        .map_err(|error| error.to_string())
}

/// `sql`'s answer in `mode`, both counters from zero
fn run(db: &Database, mode: Mode, sql: &str, params: &[i64]) -> Got {
    let rows = run_with(db, mode, sql, params, read);
    let (asked, set_calls) = calls();
    (rows.map_err(|error| (error, asked)), set_calls)
}

/// The calls of `NEXT_COUNT()` and of `SET_COUNT()`
type Asked = (i64, i64);

/// The calls since a statement began
fn calls() -> Asked {
    let set_calls = SET_CALLS.load(Ordering::Relaxed);
    (CALLS.load(Ordering::Relaxed) - set_calls, set_calls)
}

/// What `take` makes of `sql`'s result in `mode`, both counters from zero
fn run_with<T>(
    db: &Database,
    mode: Mode,
    sql: &str,
    params: &[i64],
    take: impl FnOnce(Result<Rows>) -> T,
) -> T {
    let params: Vec<Value> = params.iter().map(|&n| Value::Integer(n)).collect();
    let reset = || {
        CALLS.store(0, Ordering::Relaxed);
        SET_CALLS.store(0, Ordering::Relaxed);
    };
    match mode {
        Mode::Autocommit => {
            reset();
            take(db.query(sql, params))
        }
        Mode::Session | Mode::Wrote => {
            db.execute("BEGIN", ()).unwrap();
            if mode == Mode::Wrote {
                for write in [
                    "DELETE FROM t WHERE id = 3",
                    "INSERT INTO t VALUES (3, 'bad', 1)",
                    "DELETE FROM u",
                    "INSERT INTO u VALUES (1)",
                ] {
                    db.execute(write, ()).unwrap();
                }
            }
            reset();
            let taken = take(db.query(sql, params));
            db.execute("ROLLBACK", ()).unwrap();
            taken
        }
        Mode::Handle => {
            let mut tx = db.begin().unwrap();
            reset();
            let taken = take(tx.query(sql, params));
            tx.rollback().unwrap();
            taken
        }
    }
}

/// A database in memory and one sealed in a file, `SET_COUNT()` registered
fn databases(name: &str, dir: &tempfile::TempDir) -> [Database; 2] {
    databases_with(name, &[], dir)
}

/// [`databases`] with what the statements of `more` make
fn databases_with(name: &str, more: &[&str], dir: &tempfile::TempDir) -> [Database; 2] {
    REGISTER.call_once(|| global_registry().register_scalar::<SetCount>().unwrap());
    both(name, &[&SETUP, more].concat(), dir)
}

/// A name, a WHERE with what follows it, `{set}` standing for a subquery of
/// one `SET_COUNT() + 1000`, the values it is given and its answer by the rule
type Shape = (&'static str, &'static str, &'static [i64], Answer);

const ALL: Answer = (Ok(&[1, 2, 3]), 0);

const SHAPES: &[Shape] = &[
    // No row reaches the set
    ("or in", "NEXT_COUNT() <= 3 OR t.id IN {set}", &[], ALL),
    (
        "or not in",
        "NEXT_COUNT() <= 3 OR t.id + 1000 NOT IN (SELECT SET_COUNT() + id * 1002 FROM u)",
        &[],
        ALL,
    ),
    ("or any", "NEXT_COUNT() <= 3 OR t.id > ANY {set}", &[], ALL),
    ("or all", "NEXT_COUNT() <= 3 OR t.id > ALL {set}", &[], ALL),
    ("or plain", "t.id <= 3 OR t.id IN {set}", &[], ALL),
    (
        "not and",
        "NOT (NEXT_COUNT() > 3 AND t.id NOT IN {set})",
        &[],
        ALL,
    ),
    // `t.id + 0` is no column, whose test would read the set before the scan
    (
        "and computed",
        "NEXT_COUNT() > 3 AND t.id + 0 NOT IN {set}",
        &[],
        (Ok(&[]), 0),
    ),
    (
        "case",
        "CASE WHEN NEXT_COUNT() <= 3 THEN TRUE ELSE t.id IN {set} END",
        &[],
        ALL,
    ),
    (
        "coalesce",
        "COALESCE(NEXT_COUNT() <= 3, t.id IN {set})",
        &[],
        ALL,
    ),
    (
        "limit",
        "NEXT_COUNT() <= 3 OR t.id IN {set} LIMIT 2",
        &[],
        (Ok(&[1, 2]), 0),
    ),
    (
        "offset",
        "NEXT_COUNT() <= 3 OR t.id IN {set} OFFSET 1",
        &[],
        (Ok(&[2, 3]), 0),
    ),
    // The third row, past the limit, fails its cast
    (
        "distinct limit",
        "CAST(t.note AS INTEGER) = 1 OR t.id IN {set} LIMIT 1 OFFSET 1",
        &[],
        (Ok(&[2]), 0),
    ),
    (
        "parameter",
        "NEXT_COUNT() <= $1 OR t.id IN (SELECT SET_COUNT() + $2 FROM u WHERE id = $3)",
        &[3, 1000, 1],
        ALL,
    ),
    (
        "nested",
        "NEXT_COUNT() <= 3 OR t.id IN \
         (SELECT id + 1000 FROM u WHERE id < (SELECT SET_COUNT() + 1 FROM u))",
        &[],
        ALL,
    ),
    (
        "statement",
        "NEXT_COUNT() <= 3 OR t.id IN (SELECT COUNT(*) + SET_COUNT() + 1000 \
         FROM u GROUP BY id ORDER BY id LIMIT 1)",
        &[],
        ALL,
    ),
    (
        "error unneeded",
        "t.id <= 3 OR t.id IN (SELECT SET_COUNT() + CAST(note AS INTEGER) FROM bad)",
        &[],
        ALL,
    ),
    // The first row reaches it: its left operand is 1, then the set's call 2
    (
        "each row in",
        "NEXT_COUNT() IN (SELECT SET_COUNT() + 1 FROM u)",
        &[],
        (Ok(&[2]), 1),
    ),
    (
        "each row any",
        "NEXT_COUNT() > ANY (SELECT SET_COUNT() FROM u)",
        &[],
        (Ok(&[2, 3]), 1),
    ),
    (
        "each row all",
        "NEXT_COUNT() > ALL (SELECT SET_COUNT() FROM u)",
        &[],
        (Ok(&[2, 3]), 1),
    ),
    (
        "offset each row",
        "NEXT_COUNT() > ALL (SELECT SET_COUNT() FROM u) OFFSET 1",
        &[],
        (Ok(&[3]), 1),
    ),
    // The second row reaches it, with the counter at 2, so the set holds 3
    (
        "later row",
        "NEXT_COUNT() <= 1 OR t.id IN (SELECT SET_COUNT() FROM u)",
        &[],
        (Ok(&[1, 3]), 1),
    ),
    (
        "parameter, later row",
        "NEXT_COUNT() <= $1 OR t.id IN (SELECT SET_COUNT() + $2 FROM u WHERE id = $3)",
        &[1, 0, 1],
        (Ok(&[1, 3]), 1),
    ),
    (
        "nested, later row",
        "NEXT_COUNT() <= 1 OR t.id IN \
         (SELECT SET_COUNT() - 1 FROM u WHERE id < (SELECT SET_COUNT() FROM u))",
        &[],
        (Ok(&[1, 3]), 2),
    ),
    (
        "statement, later row",
        "NEXT_COUNT() <= 1 OR t.id IN (SELECT COUNT(*) + SET_COUNT() - 1 \
         FROM u GROUP BY id ORDER BY id LIMIT 1)",
        &[],
        (Ok(&[1, 3]), 1),
    ),
    // The third row needs the set, whose row fails
    (
        "error needed",
        "t.id <= 2 OR t.id IN (SELECT SET_COUNT() + CAST(note AS INTEGER) FROM bad)",
        &[],
        (Err((BAD_CAST, 0)), 1),
    ),
    (
        "error, third row",
        "NEXT_COUNT() <= 2 OR t.id IN (SELECT SET_COUNT() + CAST(note AS INTEGER) FROM bad)",
        &[],
        (Err((BAD_CAST, 3)), 1),
    ),
];

const BAD_CAST: &str = "cannot cast TEXT 'bad' to INTEGER";

const SIDES: &[&str] = &[
    "join left",
    "join right",
    "join view",
    "loop left",
    "left join",
];

/// What reads more rows than the rule needs by design: a source's rows are
/// all read, and asked the WHERE, before a DISTINCT's LIMIT counts them. The
/// set itself is not read
const WHOLE_SOURCES: &[(&[&str], &[&str], Answer)] = &[
    (
        &["distinct limit"],
        &["view", "derived", "sorted"],
        (Err((BAD_CAST, 0)), 0),
    ),
    (&["distinct limit"], SIDES, (Err((BAD_CAST, 0)), 0)),
];

/// Where `sql`, run twice in each mode on each of `dbs`, does not answer `want`
fn misses(dbs: &[Database; 2], sql: &str, params: &[i64], want: &Answer) -> Vec<String> {
    let mut missed = Vec::new();
    for (db, storage) in dbs.iter().zip(["memory", "sealed"]) {
        for mode in MODES {
            for pass in ["first", "second"] {
                let got = run(db, mode, sql, params);
                if !is(&got, want) {
                    missed.push(format!(
                        "{storage}, {mode:?}, {pass} run: {got:?}, not {want:?}: {sql}"
                    ));
                }
            }
        }
    }
    missed
}

#[test]
fn a_set_is_read_when_a_row_first_needs_it() {
    let _guard = counter();
    let dir = tempfile::tempdir().unwrap();
    let dbs = databases("set_first_use", &dir);
    let mut missed = Vec::new();
    let mut whole = 0;
    for (shape, clause, params, rule) in SHAPES {
        for (read, from) in READS {
            // A function's rows have no such column
            if read == "function" && clause.contains("t.note") {
                continue;
            }
            let by_design = WHOLE_SOURCES
                .iter()
                .find(|(shapes, reads, _)| shapes.contains(shape) && reads.contains(&read));
            whole += by_design.iter().count();
            let distinct = match shape.starts_with("distinct") {
                true => "DISTINCT ",
                false => "",
            };
            let clause = clause.replace("{set}", "(SELECT SET_COUNT() + 1000 FROM u)");
            let sql = format!("SELECT {distinct}t.id FROM {from} WHERE {clause}");
            let want = by_design.map_or(rule, |(.., answer)| answer);
            missed.extend(misses(&dbs, &sql, params, want));
        }
    }
    assert!(missed.is_empty(), "{}", missed.join("\n"));
    let listed: usize = WHOLE_SOURCES
        .iter()
        .map(|(s, r, _)| s.len() * r.len())
        .sum();
    assert_eq!(whole, listed, "a listed shape or read is not in the matrix");
}

/// 1,000 rows, and a table whose set has a row that fails
const MORE: [&str; 4] = [
    "CREATE TABLE many (id INTEGER PRIMARY KEY)",
    "INSERT INTO many SELECT value FROM generate_series(1, 1000)",
    "CREATE TABLE mixed (note TEXT)",
    "INSERT INTO mixed VALUES ('2'), ('bad'), ('902')",
];

/// What a statement whose caller drops it after its first row had asked by
/// then: the rows its WHERE was asked of and the calls of `SET_COUNT()`, in a
/// transaction and in autocommit. In a transaction the call reads on until
/// the sets the WHERE asks are read, so where no row needs one it reads every
/// row. In autocommit the call reads nothing, and the reader pays for the
/// rows it takes
const IN_THE_CALL: &[(&str, Asked, Asked)] = &[
    (
        "NEXT_COUNT() <= 1000 OR t.id IN (SELECT SET_COUNT() FROM u)",
        (1000, 0),
        (1, 0),
    ),
    // The row that reads the set is the last one the call reads
    (
        "NEXT_COUNT() <= 7 OR t.id IN (SELECT SET_COUNT() + 5000 FROM u)",
        (8, 1),
        (1, 0),
    ),
    (EACH_ROW, (1, 1), (1, 1)),
    // Of two sets the later one ends it
    (
        "NEXT_COUNT() <= 3 OR t.id IN (SELECT SET_COUNT() + 5000 FROM u) \
         OR t.id > 9 AND t.id IN (SELECT SET_COUNT() + 5000 FROM u WHERE id = 1)",
        (10, 2),
        (1, 0),
    ),
    // The last row alone passes, by the set it alone needs
    (
        "CASE WHEN NEXT_COUNT() = 1000 THEN t.id IN (SELECT SET_COUNT() - 1 FROM u) \
         ELSE FALSE END",
        (1000, 1),
        (1000, 1),
    ),
];

/// A WHERE every row passes by the set
const EACH_ROW: &str = "NEXT_COUNT() < ALL (SELECT SET_COUNT() + 5000 FROM u)";

#[test]
fn a_reader_that_stops_has_paid_for_the_rows_its_transaction_reads_ahead() {
    let _guard = counter();
    let dir = tempfile::tempdir().unwrap();
    let dbs = databases_with("set_first_use_front", &MORE, &dir);
    let function = "generate_series(1, (SELECT 1000)) AS t(id)";
    for (db, from) in dbs
        .iter()
        .flat_map(|db| [(db, "many AS t"), (db, function)])
    {
        // Past the call each row is asked as it is read
        let sql = format!("SELECT t.id FROM {from} WHERE {EACH_ROW}");
        for mode in MODES {
            let asked = run_with(db, mode, &sql, &[], |rows| {
                rows.unwrap().take(20).for_each(|row| drop(row.unwrap()));
                calls()
            });
            assert_eq!(asked, (20, 1), "{mode:?}: {sql}");
        }
        for &(clause, ahead, alone) in IN_THE_CALL {
            for item in ["t.id", "t.*", "DISTINCT t.id"] {
                let sql = format!("SELECT {item} FROM {from} WHERE {clause}");
                for mode in MODES {
                    let case = format!("{mode:?}: {sql}");
                    let (in_the_call, want) = match mode {
                        Mode::Autocommit => ((0, 0), alone),
                        _ => (ahead, ahead),
                    };
                    let first = run_with(db, mode, &sql, &[], |rows| {
                        let mut rows = rows.unwrap();
                        assert_eq!(calls(), in_the_call, "the call, {case}");
                        rows.next().unwrap().unwrap().get::<i64>(0).unwrap()
                    });
                    let last = clause.starts_with("CASE");
                    assert_eq!(first, if last { 1000 } else { 1 }, "{case}");
                    assert_eq!(calls(), want, "dropped, {case}");
                }
            }
        }
    }
}

/// A set an earlier run kept is taken before the first row, so the rest of
/// the read is not made in the call; a run that may not keep one reads on.
/// The call of a DISTINCT with a LIMIT reads its sets in autocommit too
#[test]
fn a_set_kept_by_an_earlier_run_ends_the_reading_ahead() {
    let _guard = counter();
    let dir = tempfile::tempdir().unwrap();
    let dbs = databases_with("set_first_use_kept", &MORE, &dir);
    let sql = "SELECT DISTINCT t.id FROM many AS t \
               WHERE NEXT_COUNT() <= $1 OR t.id IN (SELECT id + 5000 FROM u) LIMIT 2000";
    for db in &dbs {
        let asked = |passing: i64| {
            MODES.map(|mode| {
                run_with(db, mode, sql, &[passing], |rows| {
                    let first = rows.unwrap().next().unwrap().unwrap();
                    assert_eq!(first.get::<i64>(0).unwrap(), 1);
                    calls().0
                })
            })
        };
        // No run reads the set, so none keeps it
        assert_eq!(asked(1000), [1000; 4]);
        assert_eq!(asked(1000), [1000; 4]);
        // The second row reads it, and only an autocommit run keeps it
        assert_eq!(asked(1), [2; 4]);
        assert_eq!(asked(1000), [1, 1000, 1000, 1000]);
        db.execute("INSERT INTO u VALUES (2)", ()).unwrap();
        assert_eq!(asked(1000), [1000; 4]);
    }
}

/// An error a row raises comes after the rows before it, in the rows the
/// call read and past them, and ends the read
#[test]
fn a_rows_error_comes_after_the_rows_before_it() {
    let _guard = counter();
    let dir = tempfile::tempdir().unwrap();
    let dbs = databases_with("set_first_use_error", &MORE, &dir);
    let mut missed = Vec::new();
    for (clause, want) in [
        // The third row's own cast, before any row needs the set
        (
            "CAST(t.note AS INTEGER) = 1 OR t.id IN (SELECT SET_COUNT() FROM u)",
            ("bad", 0),
        ),
        // Past the row that read the set, in the stream
        (
            "t.id = 1 AND t.id + 0 NOT IN (SELECT SET_COUNT() + 5 FROM u) \
             OR CAST(t.note AS INTEGER) = 1",
            ("bad", 1),
        ),
        // The set's own
        (
            "t.id <= 2 OR t.id IN (SELECT SET_COUNT() + CAST(note AS INTEGER) FROM bad)",
            ("bad", 1),
        ),
        // A failed candidate of a set that is read once, and does not match
        (
            "t.id <= 2 AND NEXT_COUNT() > 0 \
             OR t.id IN (SELECT 0 * SET_COUNT() + CAST(note AS INTEGER) FROM mixed)",
            ("bad", 3),
        ),
    ] {
        for item in ["t.id", "t.*", "DISTINCT t.id"] {
            let sql = format!("SELECT {item} FROM t WHERE {clause}");
            for (db, mode) in dbs.iter().flat_map(|db| MODES.map(|mode| (db, mode))) {
                let got = run_with(db, mode, &sql, &[], |rows| {
                    let mut rows = match rows {
                        Ok(rows) => rows,
                        Err(error) => return Err(format!("the call: {error}")),
                    };
                    let mut ids = Vec::new();
                    let error = loop {
                        match rows.next() {
                            Some(Ok(row)) => ids.push(row.get::<i64>(0).unwrap()),
                            Some(Err(error)) => break error.to_string(),
                            None => break "none".to_string(),
                        }
                    };
                    Ok((ids, error, rows.next().is_none(), calls().1))
                });
                let as_wanted = matches!(&got, Ok((ids, error, true, set_calls))
                    if *ids == [1, 2] && error.contains(want.0) && *set_calls == want.1);
                if !as_wanted {
                    missed.push(format!("{mode:?}: {got:?}, not {want:?}: {sql}"));
                }
            }
        }
    }
    assert!(missed.is_empty(), "{}", missed.join("\n"));
}

/// A DISTINCT gives each value once over the rows the call judged and those
/// after them, and its LIMIT ends the reading in both. Each answer comes with
/// the rows its WHERE was asked of and the calls of `SET_COUNT()`
#[test]
fn a_distinct_tells_the_rows_of_the_call_and_those_after_it_apart_once() {
    let _guard = counter();
    let dir = tempfile::tempdir().unwrap();
    // The fourth row reads the set: 1 and 2 come before it, 3 after it
    let twins = [
        "CREATE TABLE twins (n INTEGER, k INTEGER)",
        "INSERT INTO twins VALUES (0, 1), (0, 1), (0, 2), (0, 1), (0, 2), (0, 3), (0, 1), (0, 3)",
        "CREATE TABLE alone (k INTEGER)",
        "INSERT INTO alone SELECT k FROM twins",
    ];
    let dbs = databases_with("set_first_use_twins", &twins, &dir);
    let clause = "NEXT_COUNT() < 4 OR t.k < ANY (SELECT SET_COUNT() + 90 FROM u)";
    let mut missed = Vec::new();
    for (tail, want, asked) in [
        ("", &[1, 2, 3][..], (8, 1)),
        ("LIMIT 1", &[1], (1, 0)),
        // The third row is the second value's first
        ("LIMIT 2", &[1, 2], (3, 0)),
        ("LIMIT 1 OFFSET 1", &[2], (3, 0)),
        // The sixth is the third value's
        ("LIMIT 3", &[1, 2, 3], (6, 1)),
        ("LIMIT 1 OFFSET 2", &[3], (6, 1)),
        ("LIMIT 9", &[1, 2, 3], (8, 1)),
        ("UNION SELECT 1", &[1, 2, 3], (8, 1)),
    ] {
        for select in [
            "t.k FROM twins",
            "t.k, t.n, t.k FROM twins",
            "* FROM alone",
            "t.k FROM alone",
        ] {
            if tail.starts_with("UNION") && select.contains("t.n") {
                continue;
            }
            let sql = format!("SELECT DISTINCT {select} AS t WHERE {clause} {tail}");
            for (db, mode) in dbs.iter().flat_map(|db| MODES.map(|mode| (db, mode))) {
                let got = run_with(db, mode, &sql, &[], |rows| (read(rows), calls()));
                if got != (Ok(want.to_vec()), asked) {
                    missed.push(format!("{mode:?}: {got:?}, not {want:?}, {asked:?}: {sql}"));
                }
            }
        }
    }
    assert!(missed.is_empty(), "{}", missed.join("\n"));
}

#[test]
fn a_join_side_reads_scalar_and_exists_blocks_only_when_a_row_needs_them() {
    let _guard = counter();
    let dir = tempfile::tempdir().unwrap();
    let dbs = databases("join_value_first_use", &dir);
    let mut missed = Vec::new();
    for (name, from) in READS {
        if !SIDES.contains(&name) {
            continue;
        }
        for block in [
            "t.id = (SELECT SET_COUNT() + CAST(note AS INTEGER) FROM bad)",
            "EXISTS (SELECT 1 FROM bad WHERE SET_COUNT() > 0 AND CAST(note AS INTEGER) = 1)",
        ] {
            for (test, answer) in [("t.id <= 3", ALL), ("t.id <= 2", (Err((BAD_CAST, 0)), 1))] {
                let sql = format!("SELECT t.id FROM {from} WHERE {test} OR {block}");
                missed.extend(misses(&dbs, &sql, &[], &answer));
            }
        }
    }
    assert!(missed.is_empty(), "{}", missed.join("\n"));
}

/// A set one of whose candidates failed never answers for the run, so each
/// row is judged by itself, once, and the set is read once: a match decides,
/// and the error is the first row's that has none
#[test]
fn a_failed_candidate_is_the_error_of_a_row_no_match_decides() {
    let _guard = counter();
    let dir = tempfile::tempdir().unwrap();
    let dbs = databases_with("set_first_use_failed", &MORE, &dir);
    let set = "(SELECT 0 * SET_COUNT() + CAST(note AS INTEGER) FROM mixed)";
    let mut missed = Vec::new();
    for (clause, want) in [
        // The second row's is a match, the others pass before it
        (
            "NEXT_COUNT() <> 2 OR t.id IN {set}",
            (Ok(&[1, 2, 3][..]), 3),
        ),
        (
            "NEXT_COUNT() < 3 AND t.id + 0 IN {set}",
            (Err((BAD_CAST, 1)), 3),
        ),
        (
            "NEXT_COUNT() <> 3 OR t.id IN {set}",
            (Err((BAD_CAST, 3)), 3),
        ),
    ] {
        for item in ["t.id", "DISTINCT t.id"] {
            let sql = format!("SELECT {item} FROM t WHERE {clause}").replace("{set}", set);
            missed.extend(misses(&dbs, &sql, &[], &want));
        }
        let sql = format!("SELECT COUNT(*) FROM t WHERE {clause}").replace("{set}", set);
        let count = want.0.map(|ids| [ids.len() as i64]);
        let count = (
            count.as_ref().map(|count| &count[..]).map_err(|e| *e),
            want.1,
        );
        for (db, mode) in dbs.iter().flat_map(|db| MODES.map(|mode| (db, mode))) {
            let got = run(db, mode, &sql, &[]);
            let same = match (&got.0, &count.0) {
                (Ok(got), Ok(want)) => got == want,
                (Err((got, asked)), Err((want, rows))) => got.contains(want) && asked == rows,
                _ => false,
            };
            if !same || got.1 != count.1 {
                missed.push(format!("{mode:?}: {got:?}, not {count:?}: {sql}"));
            }
        }
    }
    assert!(missed.is_empty(), "{}", missed.join("\n"));
}

/// The order of the calls of a WHERE and of a drawing SELECT item: an item is
/// computed once every row is judged, since the statement asks a subquery,
/// and row by row under a DISTINCT, as without a subquery
#[test]
fn an_item_draws_after_the_where_of_its_row() {
    let _guard = counter();
    let dir = tempfile::tempdir().unwrap();
    let dbs = databases("set_first_use_draws", &dir);
    let mut missed = Vec::new();
    for (sql, want) in [
        (
            "SELECT NEXT_COUNT() FROM t WHERE NEXT_COUNT() < 100",
            (Ok(&[2, 4, 6][..]), 0),
        ),
        (
            "SELECT NEXT_COUNT() FROM t \
             WHERE NEXT_COUNT() < 100 OR t.id IN (SELECT SET_COUNT() FROM u)",
            (Ok(&[4, 5, 6]), 0),
        ),
        // The first row reads the set, with the counter at 1
        (
            "SELECT NEXT_COUNT() FROM t WHERE NEXT_COUNT() < ALL (SELECT SET_COUNT() + 90 FROM u)",
            (Ok(&[5, 6, 7]), 1),
        ),
        (
            "SELECT DISTINCT NEXT_COUNT() FROM t \
             WHERE NEXT_COUNT() < 100 OR t.id IN (SELECT SET_COUNT() FROM u)",
            (Ok(&[2, 4, 6]), 0),
        ),
        // The second row reads it, with the counter at 3
        (
            "SELECT DISTINCT NEXT_COUNT() FROM t \
             WHERE NEXT_COUNT() < 3 OR t.id < ANY (SELECT SET_COUNT() + 90 FROM u)",
            (Ok(&[2, 5, 7]), 1),
        ),
    ] {
        missed.extend(misses(&dbs, sql, &[], &want));
    }
    assert!(missed.is_empty(), "{}", missed.join("\n"));
}

/// A WHERE that also asks a scalar subquery, an EXISTS or a row of values
/// is judged in the call row by row, whatever its other sets
#[test]
fn a_where_that_asks_another_kind_of_subquery_is_judged_in_the_call() {
    let _guard = counter();
    let dir = tempfile::tempdir().unwrap();
    let dbs = databases_with("set_first_use_kinds", &MORE, &dir);
    let single = "t.id IN (SELECT SET_COUNT() + 5000 FROM u)";
    for (other, own_calls) in [
        ("t.id + 0 = (SELECT 0 * SET_COUNT() + 5000 FROM u)", 1),
        ("EXISTS (SELECT 1 FROM u WHERE SET_COUNT() < 0)", 1),
        (
            "(t.id, t.id) IN (SELECT 0 * SET_COUNT() + 5000, 5000 FROM u)",
            1,
        ),
        // Asked of each row
        ("t.id IN (SELECT u.id + 5000 FROM u WHERE u.id = t.id)", 0),
    ] {
        for (clause, want) in [
            // No row reaches either, then the ninth row reaches both
            (format!("NEXT_COUNT() <= 1000 OR {other}"), (1000, 0)),
            (
                format!("NEXT_COUNT() <= 1000 OR {single} OR {other}"),
                (1000, 0),
            ),
            (format!("NEXT_COUNT() <= 8 OR {other}"), (1000, own_calls)),
            (
                format!("NEXT_COUNT() <= 8 OR {single} OR {other}"),
                (1000, own_calls + 1),
            ),
        ] {
            let sql = format!("SELECT t.id FROM many AS t WHERE {clause}");
            for (db, mode) in dbs.iter().flat_map(|db| MODES.map(|mode| (db, mode))) {
                let rows = run_with(db, mode, &sql, &[], |rows| {
                    let rows = rows.unwrap();
                    assert_eq!(calls(), want, "{mode:?}: {sql}");
                    rows.count()
                });
                assert_eq!(
                    rows,
                    if want.1 == 0 && clause.contains("1000 OR") {
                        1000
                    } else {
                        8
                    }
                );
            }
        }
    }
}

/// The WHERE of a read that ends in the call follows the rule too: an
/// aggregate's, a sort's, a window's and the nearest rows'
#[test]
fn a_read_that_ends_in_the_call_reads_its_set_when_a_row_first_needs_it() {
    let _guard = counter();
    let dir = tempfile::tempdir().unwrap();
    let near = [
        "CREATE TABLE near (id INTEGER, e VECTOR(1))",
        "INSERT INTO near VALUES (1, '[1]'), (2, '[2]'), (3, '[3]')",
    ];
    let dbs = databases_with("set_first_use_whole", &near, &dir);
    let sources = ["t", "v AS t", "(SELECT id, note FROM t) AS t"];
    let function = "generate_series(1, (SELECT 3)) AS t(id)";
    // Each read over every row, then over the first and the third
    let reads: [(&str, &[i64], &[i64]); 6] = [
        ("SELECT COUNT(*) FROM {from} WHERE {where}", &[3], &[2]),
        ("SELECT SUM(t.id) FROM {from} WHERE {where}", &[6], &[4]),
        (
            "SELECT t.id FROM {from} WHERE {where} ORDER BY 0 - t.id",
            &[3, 2, 1],
            &[3, 1],
        ),
        (
            "SELECT t.id FROM {from} WHERE {where} ORDER BY 0 - t.id LIMIT 2",
            &[3, 2],
            &[3, 1],
        ),
        (
            "SELECT SUM(t.id) OVER () FROM {from} WHERE {where}",
            &[6, 6, 6],
            &[4, 4],
        ),
        (
            "SELECT t.id FROM near AS t WHERE {where} \
             ORDER BY VEC_DISTANCE_L2(t.e, '[9]') LIMIT 2",
            &[3, 2],
            &[3, 1],
        ),
    ];
    let mut missed = Vec::new();
    for (read, every, first_and_third) in reads {
        let cases: [(&str, Answer); 6] = [
            (
                "NEXT_COUNT() <= 3 OR t.id IN (SELECT SET_COUNT() + 1000 FROM u)",
                (Ok(every), 0),
            ),
            (
                "NEXT_COUNT() <= 3 OR t.id > ALL (SELECT SET_COUNT() + 1000 FROM u)",
                (Ok(every), 0),
            ),
            (
                "t.id <= 3 OR t.id IN (SELECT SET_COUNT() + CAST(note AS INTEGER) FROM bad)",
                (Ok(every), 0),
            ),
            (
                "NEXT_COUNT() <= 1 OR t.id IN (SELECT SET_COUNT() FROM u)",
                (Ok(first_and_third), 1),
            ),
            (
                "NEXT_COUNT() <= 1 OR t.id >= ANY (SELECT SET_COUNT() FROM u)",
                (Ok(first_and_third), 1),
            ),
            (
                "NEXT_COUNT() <= 2 OR t.id IN (SELECT SET_COUNT() + CAST(note AS INTEGER) FROM bad)",
                (Err((BAD_CAST, 3)), 1),
            ),
        ];
        let from_none = !read.contains("{from}");
        for from in sources.into_iter().chain([function]) {
            for (clause, want) in &cases {
                let sql = read.replace("{from}", from).replace("{where}", clause);
                missed.extend(misses(&dbs, &sql, &[], want));
            }
            if from_none {
                break;
            }
        }
    }
    assert!(missed.is_empty(), "{}", missed.join("\n"));
}

/// Rows enough for the thread pool: those before the set is read are judged
/// one at a time, the rest on the pool, and all of them one at a time when
/// no row needs it
#[cfg(feature = "test-failpoints")]
#[test]
fn the_pool_judges_the_rows_after_the_set_is_read() {
    use stoolap::test_failpoints::{reset_scan_paths, scan_paths_taken};
    let _guard = counter();
    let dir = tempfile::tempdir().unwrap();
    let big = [
        "CREATE TABLE big (id INTEGER PRIMARY KEY)",
        "INSERT INTO big SELECT value FROM generate_series(1, 30000)",
    ];
    let dbs = databases_with("set_first_use_pool", &big, &dir);
    // The set holds 20001
    let set = "b.id IN (SELECT SET_COUNT() + 20000 FROM u)";
    for (db, sealed) in dbs.iter().zip([false, true]) {
        for (clause, want, calls, pooled) in [
            // Of the first ten rows the odd ones pass; the eleventh reads the set
            (
                "CASE WHEN b.id <= 10 THEN b.id % 2 = 1 ELSE {set} END",
                &[1, 3, 5, 7, 9, 20001][..],
                1,
                true,
            ),
            // The set is read by a row past which too few are left for the pool
            (
                "CASE WHEN b.id <= 20000 THEN b.id IN (7, 8) ELSE {set} END",
                &[7, 8, 20001],
                1,
                false,
            ),
            (
                "CASE WHEN b.id <= 30000 THEN b.id IN (7, 8) ELSE {set} END",
                &[7, 8],
                0,
                false,
            ),
        ] {
            let clause = clause.replace("{set}", set);
            for (sql, want, pooled) in [
                (
                    format!(
                        "SELECT SUM(b.id) OVER (PARTITION BY b.id) FROM big AS b \
                         WHERE {clause} ORDER BY 1"
                    ),
                    want,
                    pooled,
                ),
                // Sealed rows are fed to an aggregate as they are decoded
                (
                    format!("SELECT COUNT(*) FROM big AS b WHERE {clause}"),
                    &[want.len() as i64],
                    pooled && !sealed,
                ),
            ] {
                reset_scan_paths();
                let got = run(db, Mode::Autocommit, &sql, &[]);
                let on_the_pool = scan_paths_taken().contains(&"parallel_filter");
                let answered = got.0.as_deref() == Ok(want) && got.1 == calls;
                assert!(answered, "{got:?}, not {want:?}: {sql}");
                // Without the pool every row is judged one at a time
                assert_eq!(on_the_pool, pooled && cfg!(feature = "parallel"), "{sql}");
            }
        }
    }
}

#[test]
fn a_join_keeps_a_subquery_test_after_its_volatile_guard() {
    let db = Database::open("memory://join_subquery_volatile_guard").unwrap();
    for sql in SETUP {
        db.execute(sql, ()).unwrap();
    }
    for (where_clause, at_join) in [
        ("RANDOM() < 2 AND t.id + 0 IN (SELECT u.id FROM u)", true),
        ("t.id + 0 IN (SELECT u.id FROM u) AND RANDOM() < 2", false),
        (
            "RANDOM() < 2 AND t.id + 0 IN (SELECT u.id FROM u WHERE u.id = t.id)",
            true,
        ),
        ("RANDOM() < 2 AND t.id IN (SELECT u.id FROM u)", false),
        ("RANDOM() < 2 AND t.id = (SELECT u.id FROM u)", false),
    ] {
        let sql = format!("SELECT t.id FROM t JOIN r ON r.k = t.one WHERE {where_clause}");
        assert_eq!(read(db.query(&sql, ())).unwrap(), [1], "{sql}");
        let plan: Vec<_> = db
            .query(&format!("EXPLAIN {sql}"), ())
            .unwrap()
            .map(|row| row.unwrap().get::<String>(0).unwrap())
            .collect();
        let filter = if at_join { "Join Filter:" } else { "Filter:" };
        assert!(
            plan.iter().any(|line| {
                let line = line.trim_start();
                line.starts_with(filter)
                    && line.contains("SELECT u.id FROM u")
                    && (!at_join || line.contains("(RANDOM() < 2) AND"))
            }),
            "{sql}: {plan:?}"
        );
    }
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_limit_hash_join_does_not_ask_a_probe_condition_past_its_limit() {
    use stoolap::test_failpoints::{
        hot_scan_step_rows, join_paths_taken, reset_join_paths, reset_scan_paths, scan_paths_taken,
    };

    let _guard = counter();
    REGISTER.call_once(|| global_registry().register_scalar::<SetCount>().unwrap());
    let dir = tempfile::tempdir().unwrap();
    let setup = [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER, one INTEGER, note TEXT)",
        "CREATE TABLE r (k INTEGER PRIMARY KEY, one INTEGER)",
        "CREATE TABLE u (id INTEGER PRIMARY KEY)",
        "CREATE INDEX t_v ON t (v)",
        "INSERT INTO t SELECT value, value, 1, CASE WHEN value = 401 THEN '1' ELSE 'bad' END \
         FROM generate_series(1, 3000)",
        "INSERT INTO r VALUES (1, 1)",
        "INSERT INTO u VALUES (1)",
    ];
    let sql = "SELECT r.k FROM t JOIN r ON r.one = t.one \
               WHERE t.v BETWEEN 401 AND 600 AND (CAST(t.note AS INTEGER) = 1 OR t.id IN \
               (SELECT SET_COUNT() + 1000 FROM u)) LIMIT 1";
    for (db, hot) in both("join_probe_first_use", &setup, &dir)
        .into_iter()
        .zip([true, false])
    {
        reset_join_paths();
        reset_scan_paths();
        let stepped = hot_scan_step_rows();
        let got = run(&db, Mode::Autocommit, sql, &[]);
        let paths = join_paths_taken();
        assert!(paths.contains(&"limit_hash"), "{paths:?}");
        assert!(is(&got, &(Ok(&[1]), 0)), "{got:?}");
        if hot {
            let scans = scan_paths_taken();
            assert!(scans.contains(&"index_streamed"), "{scans:?}");
            let read = hot_scan_step_rows() - stepped;
            assert!((1..=65).contains(&read), "{read} rows: {scans:?}");
        }
    }
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_join_probe_reads_its_own_table_in_a_set_while_its_index_scan_is_open() {
    use std::cell::Cell;
    use std::rc::Rc;
    use std::sync::mpsc;
    use std::time::Duration;
    use stoolap::test_failpoints::{before_join_side_opened, join_paths_taken, scan_paths_taken};

    let _guard = counter();
    REGISTER.call_once(|| global_registry().register_scalar::<SetCount>().unwrap());
    let (done, finished) = mpsc::channel();
    std::thread::spawn(move || {
        let db = Database::open("memory://join_probe_set_own_table").unwrap();
        for sql in [
            "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER, one INTEGER)",
            "CREATE TABLE r (k INTEGER PRIMARY KEY, one INTEGER)",
            "CREATE INDEX t_v ON t (v)",
            "INSERT INTO t SELECT value, value, 1 FROM generate_series(1, 3000)",
            "INSERT INTO r VALUES (1, 1)",
        ] {
            db.execute(sql, ()).unwrap();
        }
        let build_opened = Rc::new(Cell::new(None));
        let calls_at_open = Rc::clone(&build_opened);
        before_join_side_opened(move || {
            before_join_side_opened(move || {
                calls_at_open.set(Some(SET_CALLS.load(Ordering::Relaxed)))
            });
        });
        let got = run(
            &db,
            Mode::Autocommit,
            "SELECT t.id FROM t JOIN r ON r.one = t.one \
             WHERE t.v BETWEEN 401 AND 420 AND (t.v < 0 OR t.id + 0 IN \
               (SELECT id + SET_COUNT() - 1 FROM t WHERE v = 401)) LIMIT 1",
            &[],
        );
        done.send((
            got,
            join_paths_taken(),
            scan_paths_taken(),
            build_opened.get(),
        ))
        .unwrap();
    });
    let (got, joins, scans, build_opened) = finished.recv_timeout(Duration::from_secs(30)).unwrap();
    assert!(joins.contains(&"limit_hash"), "{joins:?}");
    assert!(scans.contains(&"index_streamed"), "{scans:?}");
    assert!(is(&got, &(Ok(&[401]), 1)), "{got:?}");
    assert_eq!(build_opened, Some(0));
}

/// The set a SELECT item, an aggregate's or a window's programs test, and the
/// one a top-level AND tests a column against, is read before the first row,
/// which finds the counter at 1, so the third row's own count is 4
#[test]
fn these_sets_are_read_before_the_first_row() {
    let _guard = counter();
    let dir = tempfile::tempdir().unwrap();
    let dbs = databases("set_read_ahead", &dir);
    let case = "CASE WHEN NEXT_COUNT() <= 3 THEN 1 \
                WHEN t.id IN (SELECT SET_COUNT() + 1000 FROM u) THEN 2 ELSE 3 END";
    let mut missed = Vec::new();
    for (sql, want) in [
        // An item over the rows
        ("SELECT {case} FROM t", &[1, 1, 3][..]),
        // An aggregate's input
        ("SELECT SUM({case}) FROM t", &[5]),
        ("SELECT SUM({case}) FROM t GROUP BY t.one", &[5]),
        ("SELECT SUM({case}) FROM v AS t", &[5]),
        ("SELECT SUM({case}) FROM t JOIN r ON r.k = t.one", &[5]),
        // An item over the groups
        (
            "SELECT {case} FROM t GROUP BY t.id ORDER BY t.id",
            &[1, 1, 3],
        ),
        // A window's input, and an item over the windows
        ("SELECT SUM({case}) OVER () FROM t", &[5, 5, 5]),
        ("SELECT {case} + ROW_NUMBER() OVER () FROM t", &[2, 3, 6]),
        // A column's test in a top-level AND
        (
            "SELECT t.id FROM t WHERE NEXT_COUNT() > 3 AND t.one IN (SELECT SET_COUNT() FROM u)",
            &[3],
        ),
        (
            "SELECT t.id FROM t JOIN r ON r.k = t.one WHERE NEXT_COUNT() > 3 \
             AND t.one IN (SELECT SET_COUNT() FROM u)",
            &[3],
        ),
        (
            "SELECT t.id FROM t WHERE NEXT_COUNT() > 3 \
             AND t.one NOT IN (SELECT SET_COUNT() + 1000 FROM u)",
            &[3],
        ),
        (
            "SELECT t.id FROM t WHERE NEXT_COUNT() > 3 \
             AND t.one < ANY (SELECT SET_COUNT() + 1000 FROM u)",
            &[3],
        ),
        (
            "SELECT t.id FROM t WHERE NEXT_COUNT() > 3 \
             AND t.one < ALL (SELECT SET_COUNT() + 1000 FROM u)",
            &[3],
        ),
    ] {
        let sql = sql.replace("{case}", case);
        missed.extend(misses(&dbs, &sql, &[], &(Ok(want), 1)));
    }
    assert!(missed.is_empty(), "{}", missed.join("\n"));
}
