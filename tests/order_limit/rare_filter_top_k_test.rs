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

use stoolap::test_failpoints::{
    bloom_filter_reads, side_decisions, top_k_index_reads, top_k_walk_judgments,
};
use stoolap::{Database, Rows};

use crate::oracle;

const RECORDED: oracle::Answers = answers!("rare_filter_top_k");

const STOPPED: oracle::Answers = answers!("rare_filter_top_k_stopped");

/// The side index build budget is process-wide: a test building its side
/// files beside another may have one refused, so the tests run one at a
/// time whatever the runner does
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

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
    // A NOT over a BETWEEN of a NULL is UNKNOWN, which keeps the row out
    // of the rows the index read checks as of the walk's
    (
        "SELECT id, v FROM t WHERE u = 500 AND NOT (w BETWEEN 0 AND 10) ORDER BY v LIMIT 3",
        "SELECT id, v FROM t WHERE u = 500 AND NOT (w BETWEEN 0 AND 10) \
         ORDER BY v + 0, id LIMIT 3",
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
        "SELECT id, v FROM t WHERE u = 500 ORDER BY w DESC NULLS LAST LIMIT 3",
        "SELECT id, v FROM t WHERE u = 500 ORDER BY w + 0 DESC NULLS LAST, id DESC LIMIT 3",
        true,
    ),
    // The NULL keys first: their row groups are read first, which fills it
    (
        "SELECT id, v FROM t WHERE u = 500 ORDER BY v NULLS FIRST LIMIT 3",
        "SELECT id, v FROM t WHERE u = 500 ORDER BY v + 0 NULLS FIRST, id LIMIT 3",
        false,
    ),
    // An equality no index reads for the plan (a BOOLEAN one) keeps the
    // walk past its budget, and the walk's tie order
    (
        "SELECT id, v FROM t WHERE f = TRUE ORDER BY w LIMIT 2",
        "SELECT id, v FROM t WHERE f = TRUE ORDER BY w + 0, id LIMIT 2",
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
/// the last 500 rows and id % 997 before them but 501 for 500, so every
/// row group's zone holds 500; w = id % 37 but NULL on one row of u = 500,
/// f true where u = 500; each of v, u, w and f indexed
fn setup(db: &Database) {
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER, u INTEGER, w INTEGER, f BOOLEAN)",
        "CREATE INDEX iv ON t(v)",
        "CREATE INDEX iu ON t(u)",
        "CREATE INDEX iw ON t(w)",
        "CREATE INDEX i_f ON t(f)",
        "INSERT INTO t SELECT value, \
         CASE WHEN value IN (99600, 99700) THEN NULL ELSE value END, \
         CASE WHEN value > 99500 THEN 500 WHEN value % 997 = 500 THEN 501 \
         ELSE value % 997 END, \
         CASE WHEN value = 99503 THEN NULL ELSE value % 37 END, value > 99500 \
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
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    // A memory DSN opens a file database with a background checkpoint
    // under test-filedb, which could seal the 100,000 rows mid-test
    #[cfg(not(feature = "test-filedb"))]
    let memory = Database::open("memory://rare_filter_top_k").unwrap();
    #[cfg(feature = "test-filedb")]
    let memory_dir = tempfile::tempdir().unwrap();
    #[cfg(feature = "test-filedb")]
    let memory = Database::open(&format!(
        "file://{}?checkpoint_interval=0",
        memory_dir.path().display()
    ))
    .unwrap();
    setup(&memory);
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

    // Hot rows beside the sealed ones: new rows before every sealed one,
    // one with a NULL w and one tying the best w, a moved one among them,
    // a sealed one deleted
    for sql in [
        "INSERT INTO t VALUES (100001, 0, 500, 36, TRUE)",
        "INSERT INTO t VALUES (100003, -2, 500, NULL, TRUE)",
        "UPDATE t SET v = 99560 WHERE id = 99800",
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
    tx.execute("INSERT INTO t VALUES (100002, 99550, 500, 1, TRUE)", ())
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

#[test]
fn a_walk_counts_only_the_work_it_did_and_has_left() {
    let _serial = serial();
    // (what the walk meets, s's setup after its CREATE TABLE, the
    // statement, whether a side file decides a volume's read for its
    // price): s holds sealed rows in v's order, v = id; none of these
    // walks leaves for the index read
    let shapes: &[(&str, &[&str], &str, bool)] = &[
        (
            "a hot row holds the best v: the first row group's walk stops at its \
             second row, past the hot row's key",
            &[
                "CREATE INDEX su ON s(u)",
                "INSERT INTO s SELECT value, value, \
                 CASE WHEN value % 1000 = 2 THEN 1 ELSE 2 + value % 97 END \
                 FROM generate_series(1, 200000)",
                "PRAGMA CHECKPOINT",
                "INSERT INTO s VALUES (200001, 1, 1)",
            ],
            "SELECT id, v FROM s WHERE u = 1 ORDER BY v LIMIT 1",
            false,
        ),
        (
            "the zone maps rule out the first row group, passed without a row read",
            &[
                "CREATE INDEX su ON s(u)",
                "INSERT INTO s SELECT value, value, \
                 CASE WHEN value > 65536 AND value % 2 = 0 THEN 7 ELSE 0 END \
                 FROM generate_series(1, 200000)",
                "PRAGMA CHECKPOINT",
            ],
            "SELECT id, v FROM s WHERE u = 7 ORDER BY v LIMIT 1",
            false,
        ),
        (
            "one row group, walked whole: no row is left to walk",
            &[
                "CREATE INDEX su ON s(u)",
                "INSERT INTO s SELECT value, value, value % 8 \
                 FROM generate_series(1, 65536)",
                "PRAGMA CHECKPOINT",
            ],
            "SELECT id, v FROM s WHERE u = 1 ORDER BY v LIMIT 20000 OFFSET 8190",
            false,
        ),
        (
            "one row group, walked whole with every match found: no side file is read",
            &[
                "CREATE INDEX su ON s(u)",
                "INSERT INTO s SELECT value, value, value % 997 \
                 FROM generate_series(1, 65536)",
                "PRAGMA CHECKPOINT",
            ],
            "SELECT id, v FROM s WHERE u = 1 ORDER BY v LIMIT 100",
            false,
        ),
        (
            "an INTEGER hash index, the first volume walked whole and the second's \
             zone maps ruling it out: no row is left to walk",
            &[
                "CREATE INDEX su ON s(u) USING HASH",
                "INSERT INTO s SELECT value, value, \
                 CASE WHEN value = 40000 THEN 1 ELSE 2 + value % 997 END \
                 FROM generate_series(1, 65536)",
                "PRAGMA CHECKPOINT",
                "INSERT INTO s SELECT value, value, 0 FROM generate_series(65537, 196608)",
                "PRAGMA CHECKPOINT",
            ],
            "SELECT id, v FROM s WHERE u = 1 ORDER BY v LIMIT 10",
            false,
        ),
        (
            "the first volume walked whole and the second's sorted v narrowing it \
             to one row: once priced, one row is left to walk",
            &[
                "CREATE INDEX su ON s(u)",
                "INSERT INTO s SELECT value, value, \
                 CASE WHEN value = 40000 THEN 1 ELSE 2 + value % 997 END \
                 FROM generate_series(1, 65536)",
                "PRAGMA CHECKPOINT",
                "INSERT INTO s SELECT value, value, 1 FROM generate_series(65537, 196608)",
                "PRAGMA CHECKPOINT",
            ],
            "SELECT id, v FROM s WHERE u = 1 AND v <= 65537 ORDER BY v LIMIT 10",
            true,
        ),
        (
            "an INTEGER hash index, the first volume walked whole and the second's \
             sorted v narrowing it to one row: the read scans the first volume again",
            &[
                "CREATE INDEX su ON s(u) USING HASH",
                "INSERT INTO s SELECT value, value, \
                 CASE WHEN value = 40000 THEN 1 ELSE 2 + value % 997 END \
                 FROM generate_series(1, 65536)",
                "PRAGMA CHECKPOINT",
                "INSERT INTO s SELECT value, value, 1 FROM generate_series(65537, 196608)",
                "PRAGMA CHECKPOINT",
            ],
            "SELECT id, v FROM s WHERE u = 1 AND v <= 65537 ORDER BY v LIMIT 10",
            true,
        ),
        (
            "the zone maps rule out every row group after the first, walked whole: \
             no row is left to walk",
            &[
                "CREATE INDEX su ON s(u)",
                "INSERT INTO s SELECT value, value, \
                 CASE WHEN value = 40000 THEN 7 ELSE 1000 + value % 997 END \
                 FROM generate_series(1, 262144)",
                "PRAGMA CHECKPOINT",
            ],
            "SELECT id, v FROM s WHERE u = 7 ORDER BY v LIMIT 10",
            false,
        ),
        (
            "an INTEGER hash index, which no side file holds: the volumes' read \
             scans them whole",
            &[
                "CREATE INDEX su ON s(u) USING HASH",
                "INSERT INTO s SELECT value, value, \
                 CASE WHEN value = 65537 THEN 500 WHEN value % 1001 = 500 THEN 0 \
                 ELSE value % 1001 END \
                 FROM generate_series(1, 200000)",
                "PRAGMA CHECKPOINT",
            ],
            "SELECT id, v FROM s WHERE u = 500 ORDER BY v LIMIT 1",
            false,
        ),
        (
            "a key the side file holds for more than the volumes' read takes by it: \
             the read scans them whole",
            &[
                "CREATE INDEX su ON s(u)",
                "INSERT INTO s SELECT value, value, \
                 CASE WHEN value <= 65536 THEN 2 * (value % 2) ELSE value % 2 END \
                 FROM generate_series(1, 200000)",
                "PRAGMA CHECKPOINT",
            ],
            "SELECT id, v FROM s WHERE u = 1 ORDER BY v LIMIT 1",
            true,
        ),
        (
            "the zone maps rule out the first three of four row groups and the last \
             is walked whole: no row is left to walk",
            &[
                "CREATE INDEX su ON s(u)",
                "INSERT INTO s SELECT value, value, \
                 CASE WHEN value > 196608 AND value % 128 = 0 THEN 7 \
                 ELSE 1000 + value % 997 END \
                 FROM generate_series(1, 262144)",
                "PRAGMA CHECKPOINT",
            ],
            "SELECT id, v FROM s WHERE u = 7 ORDER BY v LIMIT 1 OFFSET 9999",
            false,
        ),
        (
            "1,000 matches in a first volume and one in a second, each walked whole: \
             once the walk is in the second volume, it is no longer ahead",
            &[
                "CREATE INDEX su ON s(u)",
                "INSERT INTO s SELECT value, value, \
                 CASE WHEN value % 65 = 0 AND value <= 65000 THEN 7 \
                 ELSE 1000 + value % 997 END \
                 FROM generate_series(1, 65536)",
                "PRAGMA CHECKPOINT",
                "INSERT INTO s SELECT value, value, \
                 CASE WHEN value = 100000 THEN 7 ELSE 1000 + value % 997 END \
                 FROM generate_series(65537, 131072)",
                "PRAGMA CHECKPOINT",
            ],
            "SELECT id, v FROM s WHERE u = 7 ORDER BY v LIMIT 1100",
            true,
        ),
    ];
    for &(meets, setup, sql, priced) in shapes {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(&format!(
            "file://{}?checkpoint_interval=0",
            dir.path().display()
        ))
        .unwrap();
        db.execute(
            "CREATE TABLE s (id INTEGER PRIMARY KEY, v INTEGER, u INTEGER)",
            (),
        )
        .unwrap();
        db.execute("CREATE INDEX sv ON s(v)", ()).unwrap();
        for sql in setup {
            db.execute(sql, ()).unwrap();
        }
        let run = |sql: &str| answer(db.query(sql, ()));
        let twin = sql.replace("ORDER BY v", "ORDER BY v + 0, id");
        let (before, decided) = (top_k_index_reads(), side_decisions());
        let given = run(sql);
        let took = top_k_index_reads() > before;
        let decided = side_decisions() != decided;
        let key = format!(
            "{sql} [{}]",
            &meets[..meets.find(':').unwrap_or(meets.len())]
        );
        let error = oracle::check_confirmed(&STOPPED, &key, &given, || run(&twin));
        assert!(error.is_none(), "{meets}: {error:?}");
        assert!(!took, "{meets}: {sql} left for the index read");
        assert_eq!(decided, priced, "{meets}: {sql} side file decisions");
    }

    // The walk finds its answer on the last row of its first volume, reopened
    // so its blooms are in its file; the second volume's zone holds the key,
    // and its bloom, which only a read of that volume asks, stays unread
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}?checkpoint_interval=0", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    for sql in [
        "CREATE TABLE s (id INTEGER PRIMARY KEY, v INTEGER, u INTEGER)",
        "CREATE INDEX sv ON s(v)",
        "CREATE INDEX su ON s(u)",
        "INSERT INTO s SELECT value, value, \
         CASE WHEN value = 65536 THEN 500 ELSE value % 499 END \
         FROM generate_series(1, 65536)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO s SELECT value, value, value % 1000 FROM generate_series(65537, 131072)",
        "PRAGMA CHECKPOINT",
    ] {
        db.execute(sql, ()).unwrap();
    }
    db.close().unwrap();
    let db = Database::open(&dsn).unwrap();
    let sql = "SELECT id, v FROM s WHERE u = 500 ORDER BY v LIMIT 1";
    let before = bloom_filter_reads();
    let given = answer(db.query(sql, ()));
    let read = bloom_filter_reads() - before;
    let error = oracle::check_confirmed(&STOPPED, &format!("{sql} [blooms]"), &given, || {
        answer(db.query(
            "SELECT id, v FROM s WHERE u = 500 ORDER BY v + 0, id LIMIT 1",
            (),
        ))
    });
    assert!(error.is_none(), "{error:?}");
    assert_eq!(read, 1, "blooms read: the first volume's alone");
}

#[test]
fn a_walk_judges_what_it_has_left_only_as_its_rows_double() {
    // Six row groups of 65,536 rows walked whole under an INTEGER hash
    // index, which no side file holds, the matches fewer than the OFFSET:
    // judged at 65,536, 131,072 and 262,144 rows walked, not on each group
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=0",
        dir.path().display()
    ))
    .unwrap();
    for sql in [
        "CREATE TABLE s (id INTEGER PRIMARY KEY, v INTEGER, u INTEGER)",
        "CREATE INDEX sv ON s(v)",
        "CREATE INDEX su ON s(u) USING HASH",
        "INSERT INTO s SELECT value, value, value % 1001 FROM generate_series(1, 393216)",
        "PRAGMA CHECKPOINT",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let sql = "SELECT id, v FROM s WHERE u = 500 ORDER BY v LIMIT 1 OFFSET 100000";
    let (before, reads) = (top_k_walk_judgments(), top_k_index_reads());
    let given = answer(db.query(sql, ()));
    let judged = top_k_walk_judgments() - before;
    assert_eq!(given, Ok(Vec::new()));
    assert_eq!(top_k_index_reads(), reads, "{sql} left for the index read");
    assert_eq!(judged, 3, "{sql} judgments");
}

#[test]
fn a_descending_walk_its_stop_key_ends_counts_the_rows_before_the_stop() {
    // One row group of 65,536 rows, v = 2 * id, walked from its end, its
    // one match on the first row, v = 2; a hot row of v = 3 fills the heap,
    // so the walk stops at the first row, having passed the 65,535 after
    // it: short of the budget, it judges nothing
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=0",
        dir.path().display()
    ))
    .unwrap();
    for sql in [
        "CREATE TABLE s (id INTEGER PRIMARY KEY, v INTEGER, u INTEGER)",
        "CREATE INDEX sv ON s(v)",
        "CREATE INDEX su ON s(u)",
        "INSERT INTO s SELECT value, 2 * value, \
         CASE WHEN value = 1 THEN 7 ELSE 1000 + value % 997 END \
         FROM generate_series(1, 65536)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO s VALUES (70000, 3, 7)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let sql = "SELECT id, v FROM s WHERE u = 7 ORDER BY v DESC LIMIT 1";
    let before = top_k_walk_judgments();
    let given = answer(db.query(sql, ()));
    let judged = top_k_walk_judgments() - before;
    let error = oracle::check_confirmed(&STOPPED, &format!("{sql} [desc stop]"), &given, || {
        answer(db.query(
            "SELECT id, v FROM s WHERE u = 7 ORDER BY v + 0 DESC, id DESC LIMIT 1",
            (),
        ))
    });
    assert!(error.is_none(), "{error:?}");
    assert_eq!(judged, 0, "{sql} judgments");
}

#[test]
fn a_volume_ahead_whose_zone_maps_leave_no_group_is_neither_priced_nor_read() {
    // One match in the first volume and one on the last row of the third.
    // The second's zone holds u = 500 and w >= 1, but neither of its groups
    // does: the first holds u = 500 with w = 0, the second u below 500. Its
    // side file holds u = 500 for half its rows, which a read would scan;
    // the walk opens none of its groups, so the third's one candidate is
    // read by the index
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=0",
        dir.path().display()
    ))
    .unwrap();
    for sql in [
        "CREATE TABLE s (id INTEGER PRIMARY KEY, v INTEGER, u INTEGER, w INTEGER)",
        "CREATE INDEX sv ON s(v)",
        "CREATE INDEX su ON s(u)",
        "INSERT INTO s SELECT value, value, \
         CASE WHEN value = 30000 THEN 500 ELSE 1000 + value % 997 END, 1 \
         FROM generate_series(1, 65536)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO s SELECT value, value, \
         CASE WHEN value <= 131072 THEN 500 ELSE value % 499 END, \
         CASE WHEN value <= 131072 THEN 0 ELSE 1 + value % 2 END \
         FROM generate_series(65537, 196608)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO s SELECT value, value, \
         CASE WHEN value = 262144 THEN 500 ELSE 1000 + value % 997 END, 1 \
         FROM generate_series(196609, 262144)",
        "PRAGMA CHECKPOINT",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let sql = "SELECT id, v FROM s WHERE u = 500 AND w >= 1 ORDER BY v LIMIT 2";
    let before = top_k_index_reads();
    let given = answer(db.query(sql, ()));
    let took = top_k_index_reads() > before;
    let error = oracle::check_confirmed(&STOPPED, &format!("{sql} [no group]"), &given, || {
        answer(db.query(
            "SELECT id, v FROM s WHERE u = 500 AND w >= 1 ORDER BY v + 0, id LIMIT 2",
            (),
        ))
    });
    assert!(error.is_none(), "{error:?}");
    assert!(took, "{sql} kept its walk");
}

#[test]
fn a_volume_passed_whose_zone_maps_leave_no_group_is_neither_priced_nor_read() {
    // The volume above with no group for the walk, now first in v: the walk
    // passes it without a row, then the volume with one match, and judges.
    // Priced as a read, its side file would scan its 131,072 rows, more
    // than the walk left; it holds no row the heap could keep, so the last
    // volume's one candidate is read by the index
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=0",
        dir.path().display()
    ))
    .unwrap();
    for sql in [
        "CREATE TABLE s (id INTEGER PRIMARY KEY, v INTEGER, u INTEGER, w INTEGER)",
        "CREATE INDEX sv ON s(v)",
        "CREATE INDEX su ON s(u)",
        "INSERT INTO s SELECT value, value + 131072, \
         CASE WHEN value = 30000 THEN 500 ELSE 1000 + value % 997 END, 1 \
         FROM generate_series(1, 65536)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO s SELECT value, value - 65536, \
         CASE WHEN value <= 131072 THEN 500 ELSE value % 499 END, \
         CASE WHEN value <= 131072 THEN 0 ELSE 1 + value % 2 END \
         FROM generate_series(65537, 196608)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO s SELECT value, value, \
         CASE WHEN value = 262144 THEN 500 ELSE 1000 + value % 997 END, 1 \
         FROM generate_series(196609, 262144)",
        "PRAGMA CHECKPOINT",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let sql = "SELECT id, v FROM s WHERE u = 500 AND w >= 1 ORDER BY v LIMIT 2";
    let before = top_k_index_reads();
    let given = answer(db.query(sql, ()));
    let took = top_k_index_reads() > before;
    let error = oracle::check_confirmed(
        &STOPPED,
        &format!("{sql} [no group passed]"),
        &given,
        || {
            answer(db.query(
                "SELECT id, v FROM s WHERE u = 500 AND w >= 1 ORDER BY v + 0, id LIMIT 2",
                (),
            ))
        },
    );
    assert!(error.is_none(), "{error:?}");
    assert!(took, "{sql} kept its walk");
}

#[test]
fn a_volume_its_read_narrows_to_no_group_is_neither_priced_nor_read() {
    // One match in the first volume and one on the last row of the third.
    // The second's zone holds u = 500 and x = 0, its x sorted: its first
    // group holds x = 0 with u past 500, its second u = 500 with x = 1. Its
    // read narrows to the first group by x, which the zone maps rule out,
    // so its side file is not asked and the third's one candidate is read
    // by the index
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=0",
        dir.path().display()
    ))
    .unwrap();
    for sql in [
        "CREATE TABLE s (id INTEGER PRIMARY KEY, v INTEGER, u INTEGER, x INTEGER)",
        "CREATE INDEX sv ON s(v)",
        "CREATE INDEX su ON s(u)",
        "INSERT INTO s SELECT value, value, \
         CASE WHEN value = 30000 THEN 500 ELSE 1000 + value % 997 END, 0 \
         FROM generate_series(1, 65536)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO s SELECT value, value, \
         CASE WHEN value <= 131072 THEN 501 + value % 499 ELSE 500 END, \
         CASE WHEN value <= 131072 THEN 0 ELSE 1 END \
         FROM generate_series(65537, 196608)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO s SELECT value, value, \
         CASE WHEN value = 262144 THEN 500 ELSE 1000 + value % 997 END, 0 \
         FROM generate_series(196609, 262144)",
        "PRAGMA CHECKPOINT",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let sql = "SELECT id, v FROM s WHERE u = 500 AND x < 1 ORDER BY v LIMIT 2";
    let (before, (named, scans)) = (top_k_index_reads(), side_decisions());
    let given = answer(db.query(sql, ()));
    let took = top_k_index_reads() > before;
    let decided = (side_decisions().0 - named, side_decisions().1 - scans);
    let error = oracle::check_confirmed(&STOPPED, &format!("{sql} [narrowed]"), &given, || {
        answer(db.query(
            "SELECT id, v FROM s WHERE u = 500 AND x < 1 ORDER BY v + 0, id LIMIT 2",
            (),
        ))
    });
    assert!(error.is_none(), "{error:?}");
    assert!(took, "{sql} kept its walk");
    assert_eq!(
        decided,
        (2, 0),
        "{sql}: side decisions (candidates named, scans), the first and third volumes' alone"
    );
}

#[test]
fn a_cold_volume_its_loaded_read_narrows_to_no_group_is_not_opened() {
    // The volumes above, sealed metadata-only, the second's second group
    // holding u = 500 on one row: priced cold, its sorted x unsearched, its
    // side file names that row. Loaded by the index read, its x narrows
    // the read to the first group, which the zone maps rule out, so only
    // the first and third volumes are opened
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?sync_mode=none&checkpoint_on_close=off&checkpoint_interval=0",
        dir.path().display()
    ))
    .unwrap();
    for sql in [
        "CREATE TABLE s (id INTEGER PRIMARY KEY, v INTEGER, u INTEGER, x INTEGER)",
        "CREATE INDEX sv ON s(v)",
        "CREATE INDEX su ON s(u)",
        "INSERT INTO s SELECT value, value, \
             CASE WHEN value = 30000 THEN 500 ELSE 1000 + value % 997 END, 0 \
             FROM generate_series(1, 65536)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO s SELECT value, value, \
             CASE WHEN value = 150000 THEN 500 ELSE 501 + value % 499 END, \
             CASE WHEN value <= 131072 THEN 0 ELSE 1 END \
             FROM generate_series(65537, 196608)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO s SELECT value, value, \
             CASE WHEN value = 262144 THEN 500 ELSE 1000 + value % 997 END, 0 \
             FROM generate_series(196609, 262144)",
        "PRAGMA CHECKPOINT",
    ] {
        db.execute(sql, ()).unwrap();
    }
    assert_eq!(
        db.engine().cold_volumes_for_test("s"),
        (3, 3),
        "the volumes are metadata-only"
    );
    let sql = "SELECT id, v FROM s WHERE u = 500 AND x < 1 ORDER BY v LIMIT 2";
    let (before, opened) = (
        top_k_index_reads(),
        stoolap::test_failpoints::top_k_index_volumes(),
    );
    let given = answer(db.query(sql, ()));
    let took = top_k_index_reads() > before;
    let opened = stoolap::test_failpoints::top_k_index_volumes() - opened;
    let error =
        oracle::check_confirmed(&STOPPED, &format!("{sql} [narrowed cold]"), &given, || {
            answer(db.query(
                "SELECT id, v FROM s WHERE u = 500 AND x < 1 ORDER BY v + 0, id LIMIT 2",
                (),
            ))
        });
    assert!(error.is_none(), "{error:?}");
    assert!(took, "{sql} kept its walk");
    assert_eq!(
        opened, 2,
        "{sql}: volumes opened, the first and third alone"
    );
}

#[test]
fn a_walks_judgment_reads_no_block_of_a_volume_ahead() {
    // The first volume holds one match; the second's zone holds u = 500,
    // which its bloom rules out, and its sorted v crosses 200,000. Reopened
    // and read once by u alone, so the second volume is loaded with its
    // v unread. The walk passes the first volume and judges what is left;
    // its own read of the second stops at the bloom, and so does the
    // judgment: the only v block it reads is the first volume's
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}?checkpoint_interval=0", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    for sql in [
        "CREATE TABLE s (id INTEGER PRIMARY KEY, v INTEGER, u INTEGER)",
        "CREATE INDEX sv ON s(v)",
        "CREATE INDEX su ON s(u)",
        "INSERT INTO s SELECT value, value, \
         CASE WHEN value = 30000 THEN 500 ELSE 1000 + value % 997 END \
         FROM generate_series(1, 65536)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO s SELECT value, 2 * value, \
         CASE WHEN value % 1000 = 500 THEN 499 ELSE value % 1000 END \
         FROM generate_series(65537, 131072)",
        "PRAGMA CHECKPOINT",
    ] {
        db.execute(sql, ()).unwrap();
    }
    db.close().unwrap();
    let db = Database::open(&dsn).unwrap();
    answer(db.query("SELECT COUNT(*) FROM s WHERE u + 0 = 1", ())).unwrap();
    let sql = "SELECT id, v FROM s WHERE u = 500 AND v <= 200000 ORDER BY v LIMIT 10";
    stoolap::test_failpoints::take_group_column_decodes();
    let given = answer(db.query(sql, ()));
    let v_blocks = stoolap::test_failpoints::take_group_column_decodes()
        .into_iter()
        .filter(|&(column, _)| column == 1)
        .count();
    let error = oracle::check_confirmed(&STOPPED, &format!("{sql} [blocks]"), &given, || {
        answer(db.query(
            "SELECT id, v FROM s WHERE u = 500 AND v <= 200000 ORDER BY v + 0, id LIMIT 10",
            (),
        ))
    });
    assert!(error.is_none(), "{error:?}");
    assert_eq!(
        v_blocks, 1,
        "{sql}: v blocks read, the first volume's alone"
    );
}

#[test]
fn a_volume_the_heaps_cut_rules_out_is_neither_priced_nor_read() {
    // Two hot rows fill the heap, the worse at v = 100,000. The walk passes
    // the first volume whole, its one match keyed past the cut; the second,
    // from 65,537, holds two and the third, from 131,073, five, which no
    // key of it can place
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=0",
        dir.path().display()
    ))
    .unwrap();
    for sql in [
        "CREATE TABLE s (id INTEGER PRIMARY KEY, v INTEGER, u INTEGER)",
        "CREATE INDEX sv ON s(v)",
        "CREATE INDEX su ON s(u)",
        "INSERT INTO s SELECT value, \
         CASE WHEN value = 30000 THEN 150000 ELSE value END, \
         CASE WHEN value = 30000 THEN 500 ELSE 1000 + value % 997 END \
         FROM generate_series(1, 65536)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO s SELECT value, value, \
         CASE WHEN value IN (120001, 120002) THEN 500 ELSE 1000 + value % 997 END \
         FROM generate_series(65537, 131072)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO s SELECT value, value, \
         CASE WHEN value % 1000 = 0 AND value <= 136000 THEN 500 \
         ELSE 1000 + value % 997 END \
         FROM generate_series(131073, 196608)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO s VALUES (200001, 0, 500), (200002, 100000, 500)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let sql = "SELECT id, v FROM s WHERE u = 500 ORDER BY v LIMIT 2";
    let (before, named) = (top_k_index_reads(), side_decisions().0);
    let given = answer(db.query(sql, ()));
    let took = top_k_index_reads() > before;
    let named = side_decisions().0 - named;
    let error = oracle::check_confirmed(&STOPPED, &format!("{sql} [cut]"), &given, || {
        answer(db.query(
            "SELECT id, v FROM s WHERE u = 500 ORDER BY v + 0, id LIMIT 2",
            (),
        ))
    });
    assert!(error.is_none(), "{error:?}");
    assert!(took, "{sql} kept its walk");
    assert_eq!(named, 3, "{sql}: candidates named, the third volume's none");
}

/// `sql` on a file database reopened so its volumes' blooms are in their
/// files, after `setup`
fn reopened(dir: &tempfile::TempDir, setup: &[&str]) -> Database {
    let dsn = format!("file://{}?checkpoint_interval=0", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    for sql in setup {
        db.execute(sql, ()).unwrap();
    }
    db.close().unwrap();
    Database::open(&dsn).unwrap()
}

#[test]
fn pricing_stops_once_the_volumes_priced_cost_more_than_the_walk_left() {
    // An INTEGER hash index, which no side file holds: the first volume's
    // read scans it whole, 65,536 rows, more than the 32,768 the walk
    // judges left after one match in it. The second volume's first row is
    // the other match, and the third's zone holds the key, its v beyond
    // both: neither the walk nor the pricing reads the third's bloom
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = reopened(
        &dir,
        &[
            "CREATE TABLE s (id INTEGER PRIMARY KEY, v INTEGER, u INTEGER)",
            "CREATE INDEX sv ON s(v)",
            "CREATE INDEX su ON s(u) USING HASH",
            "INSERT INTO s SELECT value, value, \
             CASE WHEN value = 30000 THEN 500 ELSE value % 499 END \
             FROM generate_series(1, 65536)",
            "PRAGMA CHECKPOINT",
            "INSERT INTO s SELECT value, value, \
             CASE WHEN value = 65537 THEN 500 ELSE value % 499 END \
             FROM generate_series(65537, 131072)",
            "PRAGMA CHECKPOINT",
            "INSERT INTO s SELECT value, value, value % 1000 \
             FROM generate_series(131073, 196608)",
            "PRAGMA CHECKPOINT",
        ],
    );
    let sql = "SELECT id, v FROM s WHERE u = 500 ORDER BY v LIMIT 2";
    let (blooms, reads) = (bloom_filter_reads(), top_k_index_reads());
    let given = answer(db.query(sql, ()));
    let blooms = bloom_filter_reads() - blooms;
    let took = top_k_index_reads() > reads;
    let error = oracle::check_confirmed(&STOPPED, &format!("{sql} [priced]"), &given, || {
        answer(db.query(
            "SELECT id, v FROM s WHERE u = 500 ORDER BY v + 0, id LIMIT 2",
            (),
        ))
    });
    assert!(error.is_none(), "{error:?}");
    assert!(!took, "{sql} left for the index read");
    assert_eq!(
        blooms, 2,
        "{sql}: blooms read, the first two volumes' alone"
    );
}

#[test]
fn a_deadline_passing_while_a_volume_is_priced_ends_the_read_before_the_next() {
    use stoolap::test_failpoints::{
        after_top_k_volume_priced, keep_deadlines, pass_deadlines, FailpointGuard,
    };
    let _serial = serial();
    let _guard = FailpointGuard::new();
    // Four volumes, each with 13 matches spread along it, fewer than the
    // LIMIT: past the first volume the walk prices them one by one, each
    // side file naming its candidates
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=0",
        dir.path().display()
    ))
    .unwrap();
    for sql in [
        "CREATE TABLE s (id INTEGER PRIMARY KEY, v INTEGER, u INTEGER)",
        "CREATE INDEX sv ON s(v)",
        "CREATE INDEX su ON s(u)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    for at in 0..4 {
        let (first, last) = (at * 65536 + 1, at * 65536 + 65536);
        db.execute(
            &format!(
                "INSERT INTO s SELECT value, value, \
                 CASE WHEN value % 5000 = 0 THEN 500 ELSE 1000 + value % 997 END \
                 FROM generate_series({first}, {last})"
            ),
            (),
        )
        .unwrap();
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    let sql = "SELECT id, v FROM s WHERE u = 500 ORDER BY v LIMIT 100";
    let named = side_decisions().0;
    // The deadline passes once the first volume is priced
    after_top_k_volume_priced(pass_deadlines);
    let found = db
        .query_with_timeout(sql, (), 3_600_000)
        .and_then(|rows| rows.collect::<Result<Vec<_>, _>>());
    keep_deadlines();
    assert!(
        matches!(found, Err(stoolap::Error::QueryCancelled)),
        "{found:?}"
    );
    assert_eq!(
        side_decisions().0 - named,
        13,
        "a side file was read after the deadline passed: the first volume's alone"
    );
}

/// The volume and side file reads this thread has made
fn file_reads() -> usize {
    let (side, side_fenced) = stoolap::test_failpoints::side_file_reads();
    let (whole, whole_fenced) = stoolap::test_failpoints::volume_file_reads_by_fence();
    side + side_fenced + whole + whole_fenced
}

/// `sql` on `db` with the deadline passed by `arm`'s hook, which notes the
/// file reads made by then: cancelled, with no file read after
fn cancelled_with_no_read_after(db: &Database, sql: &str, arm: impl FnOnce(Box<dyn FnOnce()>)) {
    use std::{cell::Cell, rc::Rc};
    use stoolap::test_failpoints::{keep_deadlines, pass_deadlines, FailpointGuard};
    let _guard = FailpointGuard::new();
    let at = Rc::new(Cell::new(None));
    let noted = Rc::clone(&at);
    arm(Box::new(move || {
        pass_deadlines();
        noted.set(Some(file_reads()));
    }));
    let found = db
        .query_with_timeout(sql, (), 3_600_000)
        .and_then(|rows| rows.collect::<Result<Vec<_>, _>>());
    keep_deadlines();
    assert!(
        matches!(found, Err(stoolap::Error::QueryCancelled)),
        "{sql}: {found:?}"
    );
    assert_eq!(
        Some(file_reads()),
        at.get(),
        "{sql}: a file was read after the deadline passed"
    );
}

#[test]
fn a_deadline_passing_at_the_last_price_ends_the_read_before_its_index() {
    // One volume of two row groups, a match in each, fewer than the LIMIT,
    // reopened so its side file is read from its file: past the first
    // group the walk prices its one volume and leaves for the index read,
    // which never starts once the deadline passed at the price
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = reopened(
        &dir,
        &[
            "CREATE TABLE s (id INTEGER PRIMARY KEY, v INTEGER, u INTEGER)",
            "CREATE INDEX sv ON s(v)",
            "CREATE INDEX su ON s(u)",
            "INSERT INTO s SELECT value, value, \
             CASE WHEN value IN (30000, 100000) THEN 500 ELSE 1000 + value % 997 END \
             FROM generate_series(1, 131072)",
            "PRAGMA CHECKPOINT",
        ],
    );
    let reads = top_k_index_reads();
    cancelled_with_no_read_after(
        &db,
        "SELECT id, v FROM s WHERE u = 500 ORDER BY v LIMIT 5",
        stoolap::test_failpoints::after_top_k_volume_priced,
    );
    // Nor are the rows held gathered for it
    assert_eq!(top_k_index_reads(), reads, "the index read started");
}

#[test]
fn a_deadline_passing_as_the_index_read_ends_a_volume_reads_no_next() {
    // Two volumes with 13 matches each, fewer than the LIMIT, reopened so
    // their files are read from disk: the walk passes the first, prices
    // both and leaves for the index read, which opens neither the second
    // volume nor its side file once the deadline passed at the first's end
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let mut setup = vec![
        "CREATE TABLE s (id INTEGER PRIMARY KEY, v INTEGER, u INTEGER)".to_string(),
        "CREATE INDEX sv ON s(v)".to_string(),
        "CREATE INDEX su ON s(u)".to_string(),
    ];
    for at in 0..2 {
        let (first, last) = (at * 65536 + 1, at * 65536 + 65536);
        setup.push(format!(
            "INSERT INTO s SELECT value, value, \
             CASE WHEN value % 5000 = 0 THEN 500 ELSE 1000 + value % 997 END \
             FROM generate_series({first}, {last})"
        ));
        setup.push("PRAGMA CHECKPOINT".to_string());
    }
    let setup: Vec<&str> = setup.iter().map(String::as_str).collect();
    let db = reopened(&dir, &setup);
    cancelled_with_no_read_after(
        &db,
        "SELECT id, v FROM s WHERE u = 500 ORDER BY v LIMIT 100",
        stoolap::test_failpoints::after_top_k_volume_index_read,
    );
}

#[test]
fn a_volume_priced_whose_groups_the_heaps_cut_closed_since_costs_nothing() {
    // Hot rows at v = 0 and 2,000,000 and the first volume's match at
    // v = 100 fill the heap. In bound order the volumes are the first,
    // from v = 1, then one from v = 3 by tens with its match on its last
    // row, v = 655,353, one from v = 4 with its match at v = 60, and one
    // from v = 500,000 whose first group holds no u = 500 and whose other
    // two hold it on every row from v = 1,065,537. Judged after the first,
    // that last prices as a scan of its 196,608 rows, more than the walk
    // left: the walk goes on. Judged again after the second, the heap's
    // worst row is 655,353, which leaves the last volume no group, so
    // only the third's one match is left to read and the walk leaves for
    // the index read
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=0",
        dir.path().display()
    ))
    .unwrap();
    for sql in [
        "CREATE TABLE s (id INTEGER PRIMARY KEY, v INTEGER, u INTEGER)",
        "CREATE INDEX sv ON s(v)",
        "CREATE INDEX su ON s(u)",
        "INSERT INTO s SELECT value, value, \
         CASE WHEN value = 100 THEN 500 ELSE 1000 + value % 997 END \
         FROM generate_series(1, 65536)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO s SELECT value, \
         CASE WHEN value <= 131072 THEN value + 434463 ELSE value + 1000000 END, \
         CASE WHEN value <= 131072 THEN 1000 + value % 997 ELSE 500 END \
         FROM generate_series(65537, 262144)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO s SELECT value, 3 + (value - 262145) * 10, \
         CASE WHEN value = 327680 THEN 500 ELSE 1000 + value % 997 END \
         FROM generate_series(262145, 327680)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO s SELECT value, value - 327677, \
         CASE WHEN value - 327677 = 60 THEN 500 ELSE 1000 + value % 997 END \
         FROM generate_series(327681, 393216)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO s VALUES (400000, 0, 500), (400001, 2000000, 500)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let sql = "SELECT id, v FROM s WHERE u = 500 ORDER BY v LIMIT 3";
    let (before, judged) = (top_k_index_reads(), top_k_walk_judgments());
    let given = answer(db.query(sql, ()));
    let took = top_k_index_reads() > before;
    let judged = top_k_walk_judgments() - judged;
    let error = oracle::check_confirmed(&STOPPED, &format!("{sql} [cut since]"), &given, || {
        answer(db.query(
            "SELECT id, v FROM s WHERE u = 500 ORDER BY v + 0, id LIMIT 3",
            (),
        ))
    });
    assert!(error.is_none(), "{error:?}");
    assert_eq!(judged, 2, "{sql} judgments");
    assert!(took, "{sql} kept its walk");
}

#[test]
fn a_volume_whose_open_groups_the_rows_read_before_it_cut_is_not_read() {
    use std::{cell::Cell, rc::Rc};
    use stoolap::test_failpoints::after_top_k_volume_index_read;
    // The walk passes a first volume with one match, v = 60,000, and
    // judges; the second, from v = 5, holds three at v = 10, 11 and 12,
    // the third, from v = 6, its one in its second group, from v =
    // 100,000, its first holding no u = 500. Once the index read has taken
    // the second, the third's bound beats the heap's worst row, but no
    // group of it the WHERE can pass does: its side file is not read
    let _serial = serial();
    let dir = tempfile::tempdir().unwrap();
    let db = reopened(
        &dir,
        &[
            "CREATE TABLE s (id INTEGER PRIMARY KEY, v INTEGER, u INTEGER)",
            "CREATE INDEX sv ON s(v)",
            "CREATE INDEX su ON s(u)",
            "INSERT INTO s SELECT value, value, \
             CASE WHEN value = 60000 THEN 500 ELSE 1000 + value % 997 END \
             FROM generate_series(1, 65536)",
            "PRAGMA CHECKPOINT",
            "INSERT INTO s SELECT value, value - 65532, \
             CASE WHEN value - 65532 IN (10, 11, 12) THEN 500 ELSE 1000 + value % 997 END \
             FROM generate_series(65537, 131072)",
            "PRAGMA CHECKPOINT",
            "INSERT INTO s SELECT value, \
             CASE WHEN value <= 196608 THEN value - 131067 ELSE value - 96608 END, \
             CASE WHEN value <= 196608 THEN 1000 + value % 997 \
             WHEN value = 200000 THEN 500 ELSE value % 499 END \
             FROM generate_series(131073, 262144)",
            "PRAGMA CHECKPOINT",
        ],
    );
    let sql = "SELECT id, v FROM s WHERE u = 500 ORDER BY v LIMIT 3";
    let at = Rc::new(Cell::new(None));
    let noted = Rc::clone(&at);
    // Noted once the index read has taken the first two volumes
    after_top_k_volume_index_read(move || {
        after_top_k_volume_index_read(move || noted.set(Some(file_reads())));
    });
    let before = top_k_index_reads();
    let given = answer(db.query(sql, ()));
    let (took, after) = (top_k_index_reads() > before, file_reads());
    let error = oracle::check_confirmed(&STOPPED, &format!("{sql} [read cut]"), &given, || {
        answer(db.query(
            "SELECT id, v FROM s WHERE u = 500 ORDER BY v + 0, id LIMIT 3",
            (),
        ))
    });
    assert!(error.is_none(), "{error:?}");
    assert!(took, "{sql} kept its walk");
    assert!(
        at.get().is_some(),
        "{sql}: the index read took no second volume"
    );
    assert_eq!(
        Some(after),
        at.get(),
        "{sql}: the third volume's side file was read"
    );
}
