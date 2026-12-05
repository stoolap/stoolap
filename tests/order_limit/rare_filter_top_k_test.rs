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

//! A sealed top-k read under an equality another index reads, which keeps
//! rows only far along the order, leaves the walk once it passes its budget
//! for the statement's read of that index; a common filter, or one that can
//! fail, keeps the walk. Either way the rows, ties broken by row id, are the
//! ones the general path's sort by the same keys and then the id gives,
//! recorded only when that path agrees

#![cfg(feature = "test-failpoints")]

use stoolap::test_failpoints::top_k_index_reads;
use stoolap::{Database, Rows};

use crate::oracle;

const RECORDED: oracle::Answers = answers!("rare_filter_top_k");

/// (statement, its twin over the general path, whether the sealed read
/// leaves its walk for the index read). A twin's computed key takes the
/// general path; its `id` names the tie order the top-k read keeps (the
/// oldest row first on ASC, the newest on DESC), which a sort by the key
/// alone leaves to the order the rows arrive in
const CASES: &[(&str, &str, bool)] = &[
    // Far along the order: the index of u answers
    (
        "SELECT id, v FROM t WHERE u = 500 ORDER BY v LIMIT 3",
        "SELECT id, v FROM t WHERE u = 500 ORDER BY v + 0, id LIMIT 3",
        true,
    ),
    (
        "SELECT id, v FROM t WHERE u = 500 ORDER BY v LIMIT 2 OFFSET 2",
        "SELECT id, v FROM t WHERE u = 500 ORDER BY v + 0, id LIMIT 2 OFFSET 2",
        true,
    ),
    // More rows than the WHERE keeps, the NULL keys last
    (
        "SELECT id, v FROM t WHERE u = 500 ORDER BY v LIMIT 600 OFFSET 495",
        "SELECT id, v FROM t WHERE u = 500 ORDER BY v + 0, id LIMIT 600 OFFSET 495",
        true,
    ),
    // At the start of a descending order the walk meets them first
    (
        "SELECT id, v FROM t WHERE u = 500 ORDER BY v DESC NULLS LAST LIMIT 2",
        "SELECT id, v FROM t WHERE u = 500 ORDER BY v + 0 DESC NULLS LAST, id DESC LIMIT 2",
        false,
    ),
    // A common filter fills the walk before its budget
    (
        "SELECT id, v FROM t WHERE w = 5 ORDER BY v LIMIT 3",
        "SELECT id, v FROM t WHERE w = 5 ORDER BY v + 0, id LIMIT 3",
        false,
    ),
    // A range has no equality another index reads
    (
        "SELECT id, v FROM t WHERE u > 499 ORDER BY v LIMIT 2",
        "SELECT id, v FROM t WHERE u > 499 ORDER BY v + 0, id LIMIT 2",
        false,
    ),
    // A WHERE that can fail keeps the walk, whose order finds its errors
    (
        "SELECT id, v FROM t WHERE u = 500 AND ABS(w) >= 0 ORDER BY v LIMIT 2",
        "SELECT id, v FROM t WHERE u = 500 AND ABS(w) >= 0 ORDER BY v + 0, id LIMIT 2",
        false,
    ),
];

/// Equal keys, NULLs among them, as `CASES`, where sealed rows are read:
/// the hot rows' own top-k read breaks their ties another way
const TIES: &[(&str, &str, bool)] = &[
    (
        "SELECT id, v FROM t WHERE u = 500 ORDER BY w LIMIT 3",
        "SELECT id, v FROM t WHERE u = 500 ORDER BY w + 0, id LIMIT 3",
        true,
    ),
    (
        "SELECT id, v FROM t WHERE u = 500 ORDER BY w DESC LIMIT 3",
        "SELECT id, v FROM t WHERE u = 500 ORDER BY w + 0 DESC, id DESC LIMIT 3",
        true,
    ),
    // The NULL keys first: their row groups are read first, which fills it
    (
        "SELECT id, v FROM t WHERE u = 500 ORDER BY v NULLS FIRST LIMIT 3",
        "SELECT id, v FROM t WHERE u = 500 ORDER BY v + 0 NULLS FIRST, id LIMIT 3",
        false,
    ),
    (
        "SELECT id, v FROM t WHERE u = 500 ORDER BY v DESC LIMIT 2 OFFSET 1",
        "SELECT id, v FROM t WHERE u = 500 ORDER BY v + 0 DESC, id DESC LIMIT 2 OFFSET 1",
        false,
    ),
];

/// A prepared statement, decided on each run's value, and its twin
const PREPARED: (&str, &str) = (
    "SELECT id, v FROM t WHERE u = $1 ORDER BY v LIMIT 2",
    "SELECT id, v FROM t WHERE u = $1 ORDER BY v + 0, id LIMIT 2",
);

/// t: 100,000 rows, v = id but NULL on two rows of u = 500, u = 500 for
/// the last 500 rows and id % 97 before them, w = id % 37; each of v, u
/// and w indexed
fn setup(db: &Database) {
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER, u INTEGER, w INTEGER)",
        "CREATE INDEX iv ON t(v)",
        "CREATE INDEX iu ON t(u)",
        "CREATE INDEX iw ON t(w)",
        "INSERT INTO t SELECT value, \
         CASE WHEN value IN (99600, 99700) THEN NULL ELSE value END, \
         CASE WHEN value > 99500 THEN 500 ELSE value % 97 END, value % 37 \
         FROM generate_series(1, 100000)",
    ] {
        db.execute(sql, ()).unwrap();
    }
}

/// Each row's values with their types, or the error
fn answer(rows: stoolap::Result<Rows>) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    for row in rows.map_err(|e| e.to_string())? {
        let row = row.map_err(|e| e.to_string())?;
        out.push(format!(
            "{:?}",
            (0..row.len()).map(|i| row.get_value(i)).collect::<Vec<_>>()
        ));
    }
    Ok(out)
}

/// Checks `sql` against its record under `key`, confirmed by `twin`; with
/// the index reads it took
fn check(
    wrong: &mut Vec<String>,
    key: &str,
    run: &mut dyn FnMut(&str) -> Result<Vec<String>, String>,
    (sql, twin): (&str, &str),
) -> bool {
    let before = top_k_index_reads();
    let given = run(sql);
    let by_index = top_k_index_reads() > before;
    if let Some(error) = oracle::check_confirmed(&RECORDED, key, &given, || run(twin)) {
        wrong.push(error);
    }
    by_index
}

#[test]
fn a_rare_filter_far_along_the_order_reads_its_rows_by_its_index() {
    let memory = Database::open("memory://rare_filter_top_k").unwrap();
    setup(&memory);
    let dir = tempfile::tempdir().unwrap();
    let sealed = Database::open(&format!(
        "file://{}?checkpoint_interval=0",
        dir.path().display()
    ))
    .unwrap();
    setup(&sealed);
    sealed.execute("PRAGMA CHECKPOINT", ()).unwrap();

    let mut wrong = Vec::new();
    // Hot rows alone are never read by the index this way; both answer
    // the same, so they share their record
    for (ctx, db) in [("memory", &memory), ("sealed", &sealed)] {
        let mut run = |sql: &str| answer(db.query(sql, ()));
        for &(sql, twin, by_index) in CASES {
            let took = check(&mut wrong, sql, &mut run, (sql, twin));
            assert_eq!(took, by_index && ctx == "sealed", "{ctx}: {sql}");
        }
        for (value, by_index) in [(500, true), (5, false), (500, true)] {
            let mut run = |sql: &str| answer(db.query(sql, (value,)));
            let key = format!("{} [{value}]", PREPARED.0);
            let took = check(&mut wrong, &key, &mut run, PREPARED);
            assert_eq!(took, by_index && ctx == "sealed", "{ctx}: {key}");
        }
    }
    let mut run = |sql: &str| answer(sealed.query(sql, ()));
    for &(sql, twin, by_index) in TIES {
        let took = check(&mut wrong, sql, &mut run, (sql, twin));
        assert_eq!(took, by_index, "{sql}");
    }

    // Hot rows beside the sealed ones: a new row and a moved one before
    // every sealed one, a sealed one deleted
    for sql in [
        "INSERT INTO t VALUES (100001, 0, 500, 1)",
        "UPDATE t SET v = -1 WHERE id = 99800",
        "DELETE FROM t WHERE id = 99501",
    ] {
        sealed.execute(sql, ()).unwrap();
    }
    let mut run = |sql: &str| answer(sealed.query(sql, ()));
    for &(sql, twin, by_index) in CASES.iter().chain(TIES) {
        let key = format!("sealed+hot: {sql}");
        let took = check(&mut wrong, &key, &mut run, (sql, twin));
        assert_eq!(took, by_index, "{key}");
    }

    // A transaction's own rows: one written among the sealed ones, the first
    // sealed one deleted, both seen only by it
    let mut tx = sealed.begin().unwrap();
    tx.execute("INSERT INTO t VALUES (100002, 99550, 500, 1)", ())
        .unwrap();
    tx.execute("DELETE FROM t WHERE id = 99502", ()).unwrap();
    let mut run = |sql: &str| answer(tx.query(sql, ()));
    for &(sql, twin, by_index) in CASES.iter().chain(TIES) {
        let key = format!("tx: {sql}");
        let took = check(&mut wrong, &key, &mut run, (sql, twin));
        assert_eq!(took, by_index, "{key}");
    }
    drop(run);
    tx.rollback().unwrap();

    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}
