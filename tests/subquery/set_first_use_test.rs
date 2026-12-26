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
//! [`AHEAD`] the reads that bind the set before their first row instead, with
//! the answer they give.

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
    let params: Vec<Value> = params.iter().map(|&n| Value::Integer(n)).collect();
    let reset = || {
        CALLS.store(0, Ordering::Relaxed);
        SET_CALLS.store(0, Ordering::Relaxed);
    };
    let rows = match mode {
        Mode::Autocommit => {
            reset();
            read(db.query(sql, params))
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
            let rows = read(db.query(sql, params));
            db.execute("ROLLBACK", ()).unwrap();
            rows
        }
        Mode::Handle => {
            let mut tx = db.begin().unwrap();
            reset();
            let rows = read(tx.query(sql, params));
            tx.rollback().unwrap();
            rows
        }
    };
    let set_calls = SET_CALLS.load(Ordering::Relaxed);
    let asked = CALLS.load(Ordering::Relaxed) - set_calls;
    (rows.map_err(|error| (error, asked)), set_calls)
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

const SCANS: &[&str] = &["table", "function"];

const SIDES: &[&str] = &[
    "join left",
    "join right",
    "join view",
    "loop left",
    "left join",
];

/// What does not follow the rule today: shapes over reads, and the answer
/// they give. A change that makes one follow the rule takes it off
const AHEAD: &[(&[&str], &[&str], Answer)] = &[
    // The set is read before the first row
    (
        &[
            "or in",
            "or not in",
            "or any",
            "or all",
            "not and",
            "case",
            "coalesce",
            "parameter",
            "nested",
            "statement",
        ],
        SCANS,
        (Ok(&[1, 2]), 1),
    ),
    (&["or plain", "error unneeded"], SCANS, (Ok(&[1, 2, 3]), 1)),
    (&["and computed"], SCANS, (Ok(&[3]), 1)),
    (&["distinct limit"], &["table"], (Ok(&[2]), 1)),
    (&["each row in"], SCANS, (Ok(&[1]), 1)),
    (
        &["each row any", "each row all"],
        SCANS,
        (Ok(&[1, 2, 3]), 1),
    ),
    (
        &["later row", "parameter, later row", "statement, later row"],
        SCANS,
        (Ok(&[1]), 1),
    ),
    (&["nested, later row"], SCANS, (Ok(&[]), 1)),
    // The read ahead took the counter's 1, so the second row needs the set
    (&["error, third row"], SCANS, (Err((BAD_CAST, 2)), 1)),
    (&["or plain", "error unneeded"], SIDES, (Ok(&[1, 2, 3]), 1)),
    (&["and computed"], SIDES, (Ok(&[3]), 1)),
    (&["distinct limit"], SIDES, (Err((BAD_CAST, 0)), 1)),
    // The set is not read, but the source's rows are, all before the LIMIT
    (
        &["distinct limit"],
        &["view", "derived", "sorted"],
        (Err((BAD_CAST, 0)), 0),
    ),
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
    let mut ahead = 0;
    for (shape, clause, params, rule) in SHAPES {
        for (read, from) in READS {
            // A function's rows have no such column
            if read == "function" && clause.contains("t.note") {
                continue;
            }
            let today = AHEAD
                .iter()
                .find(|(shapes, reads, _)| shapes.contains(shape) && reads.contains(&read));
            ahead += today.iter().count();
            let distinct = match shape.starts_with("distinct") {
                true => "DISTINCT ",
                false => "",
            };
            let clause = clause.replace("{set}", "(SELECT SET_COUNT() + 1000 FROM u)");
            let sql = format!("SELECT {distinct}t.id FROM {from} WHERE {clause}");
            let want = today.map_or(rule, |(.., answer)| answer);
            missed.extend(misses(&dbs, &sql, params, want));
        }
    }
    assert!(missed.is_empty(), "{}", missed.join("\n"));
    let listed: usize = AHEAD.iter().map(|(s, r, _)| s.len() * r.len()).sum();
    assert_eq!(ahead, listed, "a listed shape or read is not in the matrix");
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
                assert_eq!(on_the_pool, pooled, "{sql}");
            }
        }
    }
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
