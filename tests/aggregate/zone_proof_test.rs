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

//! A storage aggregate leaves out a condition a zone map shows every row
//! passes, and answers from a volume's statistics when none is left: the
//! answers stay those of the rows, tested one by one

#![cfg(feature = "test-failpoints")]

use stoolap::test_failpoints::{
    aggregate_paths_taken, proof_paths, reset_aggregate_paths, take_group_column_decodes,
    take_proof_paths,
};
use stoolap::{Database, Value};

use crate::oracle;

/// Each statement's answer, recorded when its twin, which the volumes do
/// not aggregate, gave the same
const RECORDED: oracle::Answers = answers!("zone_proof");

const CONDITION: &str = "condition_proved";
const STATISTICS: &str = "statistics";
/// In place of the proofs of a statement the volumes do not aggregate
const GENERAL: &str = "general";

/// A SELECT list, its WHERE, what follows, and the proofs it takes over
/// volumes that hide no row. The first volume holds ids 1 to 100000 in two
/// row groups, the second ids 100001 to 100100
const CASES: &[(&str, &str, &str, &[&str])] = &[
    (
        "COUNT(*), COUNT(n), SUM(a), AVG(a), MIN(a), MAX(a), COUNT(x), MIN(x), MAX(x), MIN(ts), MAX(ts)",
        "id >= 1",
        "",
        &[CONDITION, STATISTICS],
    ),
    (
        "COUNT(*), SUM(n), MIN(n), AVG(n)",
        "ts >= TIMESTAMP '2024-01-01 00:00:00' AND x <= 1000000",
        "",
        &[CONDITION, STATISTICS],
    ),
    // A FLOAT sum adds the rows
    ("COUNT(*), SUM(x), AVG(x)", "id >= 1", "", &[CONDITION]),
    // Equal bounds prove an equality, a text's included
    ("COUNT(*), SUM(a)", "k = 7", "", &[CONDITION, STATISTICS]),
    ("COUNT(*), SUM(a)", "s = 'one'", "", &[CONDITION, STATISTICS]),
    // Every value passes, and a NULL does not: `n` has one in the first
    // volume alone, `m` in both
    ("COUNT(*), SUM(a)", "n <= 1000", "", &[CONDITION, STATISTICS]),
    ("COUNT(*), SUM(a)", "m <= 1000", "", &[]),
    // A NaN passes >= and not <=; the bounds leave it out
    ("COUNT(*), SUM(a)", "f <= 1000", "", &[]),
    ("COUNT(*), SUM(a)", "f >= 0", "", &[]),
    // The first volume passes whole, half of the second
    ("COUNT(*), SUM(a), MAX(id)", "id <= 100050", "", &[CONDITION, STATISTICS]),
    // The first volume's first row group passes whole, a part of its second
    ("COUNT(*), SUM(a), MIN(x)", "id <= 70000", "", &[]),
    ("g, COUNT(*), SUM(a)", "id <= 70000", " GROUP BY g ORDER BY g", &[]),
    // One condition of two is left to test
    ("COUNT(*), SUM(a)", "id >= 1 AND a < 50", "", &[CONDITION]),
    ("COUNT(*), SUM(a)", "a < 50 AND s = 'one'", "", &[CONDITION]),
    // An operator the bounds do not prove, though every row passes
    ("COUNT(*), SUM(a)", "id <> 0", "", &[]),
    // What the statistics do not answer reads the rows
    ("g, COUNT(*), SUM(a)", "id >= 1", " GROUP BY g ORDER BY g", &[CONDITION]),
    ("MIN(f), MAX(f)", "id >= 1", "", &[CONDITION]),
    ("SUM(a + 1)", "id >= 1", "", &[CONDITION]),
    ("g, FIRST(a ORDER BY id), LAST(a ORDER BY id)", "id >= 1", " GROUP BY g ORDER BY g", &[CONDITION]),
    // The volumes' read hands a sum with a NaN to the general path
    ("COUNT(f), SUM(f)", "id >= 1", "", &[GENERAL]),
    // Conditions no zone map judges are tested on every row
    ("COUNT(*), SUM(a)", "id >= 1 AND a < k", "", &[CONDITION]),
    ("COUNT(*), SUM(a)", "id >= 1 AND a * 2 < 50", "", &[CONDITION]),
    // Neither volume passes whole
    ("COUNT(*), SUM(a)", "a < 50", "", &[]),
];

/// The column names, then each row's typed values in the statement's order
fn answer(db: &Database, sql: &str) -> Result<Vec<String>, String> {
    let rows = db.query(sql, ()).map_err(|e| e.to_string())?;
    let mut out = vec![rows.columns().join(", ")];
    for row in rows {
        let row = row.map_err(|e| e.to_string())?;
        let values: Vec<String> = (0..row.len())
            .map(|i| format!("{:?}", row.get_value(i)))
            .collect();
        out.push(values.join(", "));
    }
    Ok(out)
}

fn run(db: &Database, statements: &[&str]) {
    for sql in statements {
        db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
}

/// The answers of the cases in `context`, and the proofs they took;
/// `hides` when each volume hides a row, whose statistics count it
fn check(db: &Database, context: &str, hides: bool, wrong: &mut Vec<String>) {
    for (list, condition, rest, proofs) in CASES {
        let sql = format!("SELECT {list} FROM z WHERE {condition}{rest}");
        reset_aggregate_paths();
        take_proof_paths();
        let given = answer(db, &sql);
        let (paths, taken) = (aggregate_paths_taken(), take_proof_paths());
        let expected: Vec<&str> = proofs
            .iter()
            .copied()
            .filter(|&proof| proof != GENERAL && !(hides && proof == STATISTICS))
            .collect();
        let by_volumes = paths.iter().any(|path| path.starts_with("storage"));
        if by_volumes == proofs.contains(&GENERAL) {
            wrong.push(format!("{context}: {sql}: took {paths:?}"));
        }
        if taken != expected {
            wrong.push(format!(
                "{context}: {sql}: proofs {taken:?}, expected {expected:?}"
            ));
        }
        let twin = format!("SELECT {list} FROM z WHERE {condition} AND RANDOM() >= 0{rest}");
        let confirm = || {
            reset_aggregate_paths();
            let answer = answer(db, &twin);
            let taken = aggregate_paths_taken();
            assert!(
                !taken.iter().any(|path| path.starts_with("storage")),
                "{twin}: the twin took {taken:?}"
            );
            answer
        };
        let key = format!("{context}: {sql}");
        wrong.extend(oracle::check_confirmed(&RECORDED, &key, &given, confirm));
    }
}

#[test]
fn a_proved_condition_answers_as_its_rows_do() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!("file://{}/zone_proof", dir.path().display())).unwrap();
    db.execute(
        "CREATE TABLE z (id INTEGER PRIMARY KEY, a INTEGER, k INTEGER, n INTEGER, m INTEGER, \
         x FLOAT, f FLOAT, ts TIMESTAMP, s TEXT, g TEXT)",
        (),
    )
    .unwrap();
    // Rows `from` to `to` but `nan`, whose `f` is NaN; `n` is NULL in id
    // 90000 and `m` in every seventh
    let fill = |from: i64, to: i64, nan: i64| {
        let columns = "value % 100, 7, CASE WHEN value = 90000 THEN NULL ELSE value % 10 END, \
             CASE WHEN value % 7 = 0 THEN NULL ELSE value % 10 END, value * 0.25";
        // Days are added to a time as an INTEGER
        let times = "TIMESTAMP '2024-01-01 00:00:00' + value % 1000";
        let tail = "'one', 'g' || CAST(value % 3 AS TEXT)";
        db.execute(
            &format!(
                "INSERT INTO z SELECT value, {columns}, value % 10 * 1.0, {times}, {tail} \
                 FROM generate_series({from}, {to}) WHERE value <> {nan}"
            ),
            (),
        )
        .unwrap();
        db.execute(
            &format!(
                "INSERT INTO z SELECT value, {columns}, $1, {times}, {tail} \
                 FROM generate_series({nan}, {nan})"
            ),
            vec![Value::Float(f64::NAN)],
        )
        .unwrap();
    };
    fill(1, 100_000, 50);
    run(&db, &["PRAGMA CHECKPOINT"]);
    fill(100_001, 100_100, 100_002);
    run(&db, &["PRAGMA CHECKPOINT"]);
    assert_eq!(db.query("PRAGMA volume_stats", ()).unwrap().count(), 2);
    let mut wrong = Vec::new();
    check(&db, "sealed", false, &mut wrong);

    // Hot rows beside the volumes, whose sealed copies nothing hides
    run(
        &db,
        &["INSERT INTO z SELECT value, -5, 8, NULL, 3, -1.5, 2000.0, \
             TIMESTAMP '2020-01-01 00:00:00', 'two', 'g9' FROM generate_series(200001, 200010)"],
    );
    check(&db, "sealed and hot", false, &mut wrong);

    // A transaction's own writes hide a row of each volume
    run(
        &db,
        &[
            "BEGIN",
            "DELETE FROM z WHERE id IN (1, 100001)",
            "UPDATE z SET a = 5000, x = -9.5 WHERE id = 2",
        ],
    );
    check(&db, "transaction", true, &mut wrong);
    run(&db, &["ROLLBACK"]);

    // Committed deletes and updates of the rows the statistics take their
    // sums and bounds from
    run(
        &db,
        &[
            "DELETE FROM z WHERE id IN (1, 99999, 100100)",
            "UPDATE z SET a = -7, k = 9, s = 'three' WHERE id IN (3, 100003)",
        ],
    );
    check(&db, "hidden", true, &mut wrong);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn every_proof_has_a_case() {
    let missing: Vec<_> = proof_paths()
        .into_iter()
        .filter(|path| !CASES.iter().any(|(.., proofs)| proofs.contains(path)))
        .collect();
    assert!(missing.is_empty(), "proofs without a case: {missing:?}");
}

/// A table of `rows` values of `kind` for each volume, from id 1 on
fn of_volumes(name: &str, dir: &std::path::Path, kind: &str, volumes: &[&[&str]]) -> Database {
    let db = Database::open(&format!("file://{}/{name}", dir.display())).unwrap();
    run(
        &db,
        &[&format!(
            "CREATE TABLE t (id INTEGER PRIMARY KEY, v {kind})"
        )],
    );
    let mut id = 0;
    for values in volumes {
        for value in *values {
            id += 1;
            run(&db, &[&format!("INSERT INTO t VALUES ({id}, {value})")]);
        }
        run(&db, &["PRAGMA CHECKPOINT"]);
    }
    db
}

/// Two volumes whose sizes stay in the range the storage read sums in,
/// where their counts times their greatest values do not
#[test]
fn a_float_sum_of_two_volumes_merges_by_the_sizes_of_their_rows() {
    let dir = tempfile::tempdir().unwrap();
    let cases: [(&str, [&[&str]; 2], &str); 3] = [
        (
            "cancels",
            [&["4e307"], &["-4e307", "1.0"]],
            "Some(Float(0.0)), Some(Float(0.0))",
        ),
        (
            "cancels_first",
            [&["-4e307", "1.0"], &["4e307"]],
            "Some(Float(0.0)), Some(Float(0.0))",
        ),
        (
            "rounds",
            [&["5e307"], &["3e307", "3e291"]],
            "Some(Float(8.000000000000001e307)), Some(Float(2.666666666666667e307))",
        ),
    ];
    let mut wrong = Vec::new();
    for (name, volumes, expected) in cases {
        let db = of_volumes(name, dir.path(), "FLOAT", &volumes);
        reset_aggregate_paths();
        take_proof_paths();
        let given = answer(&db, "SELECT SUM(v), AVG(v) FROM t WHERE id >= 1").unwrap();
        let (paths, proofs) = (aggregate_paths_taken(), take_proof_paths());
        if given[1] != expected || paths != ["storage_filtered"] || proofs != [CONDITION] {
            wrong.push(format!("{name}: {given:?}, {paths:?}, proofs {proofs:?}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The volumes prove the condition, and the general path then answers
#[test]
fn a_sum_the_executor_declines_names_no_proof() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!("file://{}/declined", dir.path().display())).unwrap();
    run(
        &db,
        &[
            "CREATE TABLE t (id INTEGER PRIMARY KEY, v FLOAT, g INTEGER)",
            "INSERT INTO t VALUES (1, 4e307, 5), (2, -4e307, 5)",
            "PRAGMA CHECKPOINT",
            "INSERT INTO t VALUES (3, 4e307, 5), (4, -4e307, 5)",
            "PRAGMA CHECKPOINT",
        ],
    );
    let mut wrong = Vec::new();
    for (sql, expected, storage, proofs) in [
        (
            "SELECT SUM(v) FROM t WHERE id >= 1",
            &["Some(Float(0.0))"][..],
            false,
            &[][..],
        ),
        (
            "SELECT g, SUM(v) FROM t WHERE id >= 1 GROUP BY g",
            &["Some(Integer(5)), Some(Float(0.0))"],
            false,
            &[],
        ),
        (
            "SELECT MAX(v) FROM t WHERE id >= 1",
            &["Some(Float(4e307))"],
            true,
            &[CONDITION, STATISTICS],
        ),
        (
            "SELECT g, MAX(v) FROM t WHERE id >= 1 GROUP BY g",
            &["Some(Integer(5)), Some(Float(4e307))"],
            true,
            &[CONDITION],
        ),
    ] {
        reset_aggregate_paths();
        take_proof_paths();
        let given = answer(&db, sql).unwrap();
        let (paths, taken) = (aggregate_paths_taken(), take_proof_paths());
        let by_volumes = paths.iter().any(|path| path.starts_with("storage"));
        if given[1..] != *expected || by_volumes != storage || taken != proofs {
            wrong.push(format!("{sql}: {given:?}, {paths:?}, proofs {taken:?}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Four row groups of a sorted column that holds one value, none decoded yet
#[test]
fn a_proved_condition_decodes_no_block_of_its_sorted_column() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!(
        "file://{}?checkpoint_on_close=off&checkpoint_interval=0&compact_threshold=100",
        dir.path().display()
    );
    let db = Database::open(&dsn).unwrap();
    run(
        &db,
        &[
            "CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER, v INTEGER)",
            "INSERT INTO t SELECT value, 7, value % 10 FROM generate_series(1, 200000)",
            "PRAGMA CHECKPOINT",
        ],
    );
    db.close().unwrap();
    let mut wrong = Vec::new();
    for condition in ["k <= 7", "k >= 7", "k < 8", "k >= 0"] {
        let db = Database::open(&dsn).unwrap();
        take_proof_paths();
        take_group_column_decodes();
        let sql = format!("SELECT COUNT(*), SUM(v) FROM t WHERE {condition}");
        let given = answer(&db, &sql).unwrap();
        let (decodes, proofs) = (take_group_column_decodes(), take_proof_paths());
        db.close().unwrap();
        if given[1] != "Some(Integer(200000)), Some(Integer(900000))"
            || proofs != [CONDITION, STATISTICS]
            || !decodes.is_empty()
        {
            wrong.push(format!("{sql}: {given:?}, {proofs:?}, decoded {decodes:?}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The answers, written out, of sums whose order or size decides them: a
/// volume's rows are added in order, then the volumes' sums
#[test]
fn a_sum_of_a_proved_volume_rounds_and_overflows_as_its_rows_do() {
    let dir = tempfile::tempdir().unwrap();
    let rows: &[&str] = &[CONDITION];
    let both: &[&str] = &[CONDITION, STATISTICS];
    let max = i64::MAX.to_string();
    let too_far = "Integer overflow in SUM: 18446744073709551614 is outside the INTEGER range";
    // The name, the type, each volume's values, SUM's answer, the proofs
    #[allow(clippy::type_complexity)]
    let cases: [(&str, &str, &[&[&str]], &str, &[&str]); 8] = [
        (
            "one",
            "FLOAT",
            &[&["1e16", "1.0", "-1e16", "2.5"]],
            "2.5",
            rows,
        ),
        (
            "two",
            "FLOAT",
            &[&["1e16", "3.0"], &["-1e16", "1.0"]],
            "4.0",
            rows,
        ),
        ("zeros", "FLOAT", &[&["-0.0", "-0.0"]], "0.0", rows),
        // The sum passes the range on the way: the general path adds the rows
        (
            "far",
            "FLOAT",
            &[&["1e308", "1e308", "-1e308"]],
            "error",
            &[],
        ),
        // Three times the greatest passes the range, the sizes do not
        ("wide", "FLOAT", &[&["8e307", "1.0", "1.0"]], "8e307", rows),
        (
            "edge",
            "INTEGER",
            &[&[&max, "1", "-5"]],
            "9223372036854775803",
            both,
        ),
        ("over", "INTEGER", &[&[&max], &[&max]], "error", both),
        (
            "back",
            "INTEGER",
            &[&[&max, "5"], &["-5"]],
            "9223372036854775807",
            both,
        ),
    ];
    let mut wrong = Vec::new();
    for (name, kind, volumes, sum, proofs) in cases {
        let db = of_volumes(name, dir.path(), kind, volumes);
        reset_aggregate_paths();
        take_proof_paths();
        let given = answer(&db, "SELECT SUM(v) FROM t WHERE id >= 1");
        let taken = take_proof_paths();
        let right = match (&given, sum) {
            (Err(e), "error") if kind == "INTEGER" => e.contains(too_far),
            (Err(e), "error") => e.contains("Float overflow in SUM"),
            (Ok(rows), _) => rows[1] == format!("Some({}({sum}))", value_name(kind)),
            _ => false,
        };
        if !right || taken != proofs {
            wrong.push(format!("{name}: {given:?}, proofs {taken:?}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

fn value_name(kind: &str) -> &'static str {
    match kind {
        "FLOAT" => "Float",
        _ => "Integer",
    }
}

/// The least and greatest of values that compare equal is the first one's
/// own bits, from the statistics too
#[test]
fn a_bound_from_statistics_is_the_first_of_its_equals() {
    let dir = tempfile::tempdir().unwrap();
    for (name, values, first) in [
        ("plus", ["0.0", "-0.0"], "0.0"),
        ("minus", ["-0.0", "0.0"], "-0.0"),
    ] {
        let db = of_volumes(name, dir.path(), "FLOAT", &[&values]);
        take_proof_paths();
        let given = answer(&db, "SELECT MIN(v), MAX(v) FROM t WHERE id >= 1").unwrap();
        assert_eq!(take_proof_paths(), [CONDITION, STATISTICS]);
        assert_eq!(
            given[1],
            format!("Some(Float({first})), Some(Float({first}))")
        );
    }
}

/// A column the volume does not hold reads as its default, which no
/// statistics count; a condition on it is answered once for the volume
#[test]
fn a_column_added_later_is_not_read_from_statistics() {
    let dir = tempfile::tempdir().unwrap();
    let db = of_volumes("added", dir.path(), "INTEGER", &[&["1", "2", "3"]]);
    run(&db, &["ALTER TABLE t ADD COLUMN d INTEGER DEFAULT 7"]);
    for (sql, expected, proofs) in [
        (
            "SELECT COUNT(d), SUM(d) FROM t WHERE id >= 1",
            "Some(Integer(3)), Some(Integer(21))",
            &[CONDITION][..],
        ),
        (
            "SELECT COUNT(*), SUM(v) FROM t WHERE d = 7",
            "Some(Integer(3)), Some(Integer(6))",
            &[STATISTICS][..],
        ),
    ] {
        take_proof_paths();
        let given = answer(&db, sql).unwrap();
        assert_eq!(take_proof_paths(), proofs, "{sql}");
        assert_eq!(given[1], expected, "{sql}");
    }
}
