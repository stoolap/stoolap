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

//! An aggregate of numbers skips NULL, takes INTEGER and FLOAT, and answers
//! any other value, a BOOLEAN or a TEXT holding digits included, with an
//! error, on every path

use stoolap::Database;

const NUMBER_AGGREGATES: [&str; 9] = [
    "SUM",
    "AVG",
    "STDDEV",
    "STDDEV_POP",
    "STDDEV_SAMP",
    "VARIANCE",
    "VAR_POP",
    "VAR_SAMP",
    "MEDIAN",
];

/// An input of each type the aggregates refuse, with the type it names
const REFUSED: [(&str, &str); 5] = [
    ("s", "TEXT"),
    ("b", "BOOLEAN"),
    ("ts", "TIMESTAMP"),
    ("j", "JSON"),
    ("CASE WHEN id = 1 THEN 1 ELSE 'a' END", "TEXT"),
];

/// The forms each call is read in; `{agg}` is the call, `{arg}` its input
const FORMS: [&str; 8] = [
    "SELECT {agg} FROM n",
    "SELECT {agg} FROM n WHERE id > 0",
    "SELECT g, {agg} FROM n GROUP BY g",
    "SELECT g FROM n GROUP BY g HAVING {agg} IS NULL",
    "SELECT {agg} FROM (SELECT * FROM n) d",
    "SELECT id, {agg} OVER (ORDER BY id) FROM n",
    "SELECT id, {agg} OVER (PARTITION BY g) FROM n",
    "SELECT COUNT(*), {agg} FROM n",
];

fn create(db: &Database, seal: bool) {
    for sql in [
        "CREATE TABLE n (id INTEGER PRIMARY KEY, g INTEGER, i INTEGER, f FLOAT, s TEXT, \
         b BOOLEAN, ts TIMESTAMP, j JSON, e TEXT)",
        "INSERT INTO n VALUES \
         (1, 1, 1, 1.5, '42', TRUE, '2024-01-01 00:00:00', '{\"a\":1}', NULL), \
         (2, 1, 2, 2.5, '8', FALSE, '2024-01-02 00:00:00', '[1]', NULL), \
         (3, 2, 3, NULL, NULL, NULL, NULL, NULL, NULL)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    if seal {
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
}

/// The rows of `sql` sorted, each its values joined by `|`, or the error
fn answer(db: &Database, sql: &str) -> Result<Vec<String>, String> {
    let rows = db.query(sql, ()).map_err(|e| e.to_string())?;
    let mut out = Vec::new();
    for row in rows {
        let row = row.map_err(|e| e.to_string())?;
        out.push(
            (0..row.len())
                .map(|i| format!("{:?}", row.get_value(i).unwrap()))
                .collect::<Vec<_>>()
                .join("|"),
        );
    }
    out.sort();
    Ok(out)
}

fn databases() -> Vec<(String, Database, Option<tempfile::TempDir>)> {
    let memory = Database::open("memory://aggregate_number_input").unwrap();
    create(&memory, false);
    let mut out = vec![("memory".to_string(), memory, None)];
    for seal in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(&format!(
            "file://{}?checkpoint_interval=0",
            dir.path().display()
        ))
        .unwrap();
        create(&db, seal);
        out.push((format!("file sealed {seal}"), db, Some(dir)));
    }
    out
}

#[test]
fn a_value_that_is_not_a_number_is_an_error_of_every_number_aggregate() {
    let mut wrong = Vec::new();
    for (ctx, db, _dir) in databases() {
        for function in NUMBER_AGGREGATES {
            for (arg, type_name) in REFUSED {
                let want = Err(format!(
                    "type error: {function} needs INTEGER or FLOAT, got {type_name}"
                ));
                for distinct in ["", "DISTINCT "] {
                    let call = format!("{function}({distinct}{arg})");
                    for form in FORMS {
                        let sql = form.replace("{agg}", &call);
                        let got = answer(&db, &sql);
                        if got != want {
                            wrong.push(format!("{ctx}: {sql}: got {got:?}"));
                        }
                    }
                }
                let stmt = db
                    .prepare(&format!("SELECT {function}({arg}) FROM n WHERE id > $1"))
                    .unwrap();
                let got = stmt
                    .query((0,))
                    .and_then(|rows| rows.collect::<Result<Vec<_>, _>>())
                    .map(|rows| rows.len())
                    .map_err(|e| e.to_string());
                if got.as_ref().err() != want.as_ref().err() {
                    wrong.push(format!(
                        "{ctx}: prepared {function}({arg}), $1 = 0: {got:?}"
                    ));
                }
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

#[test]
fn an_aggregate_of_numbers_over_no_value_is_null_and_over_numbers_answers() {
    let mut wrong = Vec::new();
    for (ctx, db, _dir) in databases() {
        for function in NUMBER_AGGREGATES {
            for sql in [
                format!("SELECT {function}(e) FROM n"),
                format!("SELECT {function}(s) FROM n WHERE id > 100"),
                format!("SELECT {function}(b) FROM n WHERE id = 3"),
            ] {
                let got = answer(&db, &sql);
                if !matches!(&got, Ok(rows) if rows.len() == 1 && rows[0].starts_with("Null(")) {
                    wrong.push(format!("{ctx}: {sql}: got {got:?}"));
                }
            }
        }
        for (sql, want) in [
            ("SELECT SUM(i), SUM(f) FROM n", "Integer(6)|Float(4.0)"),
            ("SELECT AVG(i), AVG(f) FROM n", "Float(2.0)|Float(2.0)"),
            (
                "SELECT MEDIAN(i), VAR_POP(f) FROM n",
                "Float(2.0)|Float(0.25)",
            ),
            (
                "SELECT COUNT(*) FILTER (WHERE b), SUM(CAST(b AS INTEGER)) FROM n",
                "Integer(1)|Integer(1)",
            ),
        ] {
            let got = answer(&db, sql);
            if got != Ok(vec![want.to_string()]) {
                wrong.push(format!("{ctx}: {sql}: got {got:?}, want {want}"));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

#[test]
fn a_boolean_is_refused_over_many_rows_on_the_scanning_path_too() {
    let db = Database::open("memory://aggregate_number_input_many").unwrap();
    db.execute(
        "CREATE TABLE m (id INTEGER PRIMARY KEY, k INTEGER, b BOOLEAN)",
        (),
    )
    .unwrap();
    db.execute(
        "INSERT INTO m SELECT value, value % 4, CASE WHEN value % 7 = 0 THEN NULL \
         ELSE value % 3 = 0 END FROM generate_series(1, 20000)",
        (),
    )
    .unwrap();
    let refused = "type error: SUM needs INTEGER or FLOAT, got BOOLEAN";
    let check = |when: &str| {
        for sql in [
            "SELECT SUM(b) FROM m",
            "SELECT SUM(b) FROM m WHERE k = 1",
            "SELECT k, SUM(b) FROM m GROUP BY k",
        ] {
            assert_eq!(answer(&db, sql), Err(refused.to_string()), "{when}: {sql}");
        }
        let counts = answer(
            &db,
            "SELECT k, COUNT(*) FILTER (WHERE b), SUM(CAST(b AS INTEGER)) FROM m GROUP BY k",
        )
        .unwrap();
        for row in counts {
            let parts: Vec<&str> = row.split('|').collect();
            assert_eq!(parts[1], parts[2], "{when}: {row}");
        }
    };
    check("before a delete");
    db.execute("DELETE FROM m WHERE id % 5 = 0", ()).unwrap();
    check("after a delete");
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_sum_over_volumes_of_a_column_that_is_not_a_number_reads_no_hot_row_first() {
    use stoolap::test_failpoints::take_read_paths;
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=0",
        dir.path().display()
    ))
    .unwrap();
    create(&db, true);
    db.execute(
        "INSERT INTO n VALUES (4, 2, 4, 4.5, '7', TRUE, NULL, NULL, NULL)",
        (),
    )
    .unwrap();
    take_read_paths();
    assert_eq!(
        answer(&db, "SELECT SUM(s) FROM n"),
        Err("type error: SUM needs INTEGER or FLOAT, got TEXT".to_string())
    );
    let paths = take_read_paths();
    assert!(paths.contains(&"seg.sum_column"), "{paths:?}");
    assert!(!paths.contains(&"vs.sum_column"), "{paths:?}");
}
