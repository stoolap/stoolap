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

//! A text reads as one TIMESTAMP whenever and wherever it is read: a time of
//! day alone is that time on 1970-01-01, a date alone is its midnight in any
//! of the documented forms, a year is written with four digits, a text
//! with a zone reads only when its UTC time lies in years 0000 to 9999, and
//! second 60 reads as the next minute.

use stoolap::core::Value;
use stoolap::Database;

const NOON: &str = "1970-01-01T12:00:00Z";

fn open(name: &str, sealed: bool, dir: &tempfile::TempDir) -> Database {
    let db = match sealed {
        false => Database::open(&format!("memory://{name}")).unwrap(),
        true => Database::open(&format!("file://{}/{name}", dir.path().display())).unwrap(),
    };
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, ts TIMESTAMP, tm TIME, txt TEXT)",
        "INSERT INTO t VALUES (1, '12:00:00', '12:00', '12:00:00'), \
         (2, '2024-01-15 12:00:00', '13:30:00', '2024/01/15')",
        "CREATE TABLE u (id INTEGER PRIMARY KEY, txt TEXT)",
        "INSERT INTO u VALUES (1, '12:00:00')",
    ] {
        db.execute(sql, ()).unwrap();
    }
    if sealed {
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    db
}

/// The first column of every row, as its text form, sorted
fn texts(db: &Database, sql: &str, params: Vec<Value>) -> Vec<String> {
    answer(db, sql, params).unwrap_or_else(|e| panic!("{sql}: {e}"))
}

/// `texts`, or the error the statement fails with
fn answer(db: &Database, sql: &str, params: Vec<Value>) -> Result<Vec<String>, String> {
    sorted_texts(db.query(sql, params))
}

/// `answer` through a prepared statement
fn prepared_answer(db: &Database, sql: &str, params: Vec<Value>) -> Result<Vec<String>, String> {
    sorted_texts(db.prepare(sql).and_then(|stmt| stmt.query(params)))
}

fn sorted_texts(rows: stoolap::Result<stoolap::Rows>) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    for row in rows.map_err(|e| e.to_string())? {
        let row = row.map_err(|e| e.to_string())?;
        out.push(match row.get_value(0).cloned() {
            Some(Value::Timestamp(ts)) => ts.to_rfc3339_opts(chrono::SecondsFormat::AutoSi, true),
            Some(value) => value.to_string(),
            None => "NULL".into(),
        });
    }
    out.sort();
    Ok(out)
}

#[test]
fn a_time_of_day_alone_is_that_time_on_1970_01_01_everywhere() {
    let dir = tempfile::tempdir().unwrap();
    let mut wrong = Vec::new();
    for sealed in [false, true] {
        let db = open(
            &format!("timestamp_text_time_of_day_{sealed}"),
            sealed,
            &dir,
        );
        let noon = || vec![NOON.to_string()];
        let one = || vec!["1".to_string()];
        let text = |s: &str| vec![Value::text(s)];
        for (sql, params, want) in [
            ("SELECT ts FROM t WHERE id = 1", vec![], noon()),
            ("SELECT tm FROM t WHERE id = 1", vec![], noon()),
            ("SELECT CAST('12:00:00' AS TIMESTAMP)", vec![], noon()),
            ("SELECT TIMESTAMP '12:00:00'", vec![], noon()),
            ("SELECT CAST('12' || ':00' AS TIMESTAMP)", vec![], noon()),
            (
                "SELECT CAST(txt AS TIMESTAMP) FROM t WHERE id = 1",
                vec![],
                noon(),
            ),
            ("SELECT CAST($1 AS TIMESTAMP)", text("12:00"), noon()),
            ("SELECT id FROM t WHERE ts = '12:00:00'", vec![], one()),
            ("SELECT id FROM t WHERE ts = $1", text("12:00:00"), one()),
            ("SELECT id FROM t WHERE tm = '12:00:00'", vec![], one()),
            ("SELECT id FROM t WHERE tm < '13:00'", vec![], one()),
            (
                "SELECT id FROM t WHERE ts IN ('12:00:00', '09:00')",
                vec![],
                one(),
            ),
            (
                "SELECT id FROM t WHERE ts IN (SELECT txt FROM u)",
                vec![],
                one(),
            ),
            (
                "SELECT id FROM t WHERE ts = (SELECT txt FROM u)",
                vec![],
                one(),
            ),
            (
                "SELECT id FROM t WHERE ts IN (SELECT CAST(txt AS TIMESTAMP) FROM u)",
                vec![],
                one(),
            ),
            (
                "SELECT id FROM t WHERE CASE WHEN ts = '12:00:00' THEN 1 ELSE 0 END = 1",
                vec![],
                one(),
            ),
            (
                "SELECT id FROM t GROUP BY id, ts HAVING ts = '12:00:00'",
                vec![],
                one(),
            ),
        ] {
            // Twice, so a statement's kept plan or answer reads as the first run did
            for run in 0..2 {
                let got = texts(&db, sql, params.clone());
                if got != want {
                    wrong.push(format!(
                        "sealed {sealed}, run {run}: {sql} {params:?} gave {got:?}, want {want:?}"
                    ));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_date_alone_reads_in_every_documented_form_with_a_four_digit_year() {
    let dir = tempfile::tempdir().unwrap();
    let db = open("timestamp_text_dates", false, &dir);
    let mut wrong = Vec::new();
    for (text, want) in [
        ("2024-03-04", "2024-03-04T00:00:00Z"),
        ("2024/03/04", "2024-03-04T00:00:00Z"),
        ("03/04/2024", "2024-03-04T00:00:00Z"),
        ("15/05/2023", "2023-05-15T00:00:00Z"),
        ("2024/03/04 05:06:07", "2024-03-04T05:06:07Z"),
        ("0024-03-04", "0024-03-04T00:00:00Z"),
    ] {
        let got = texts(&db, "SELECT CAST($1 AS TIMESTAMP)", vec![Value::text(text)]);
        if got != [want] {
            wrong.push(format!("{text:?} read as {got:?}, want {want}"));
        }
    }
    // A two-digit year reads as no timestamp, which a CAST refuses
    for text in ["24-03-04", "3/4/24"] {
        let got = db
            .query("SELECT CAST($1 AS TIMESTAMP)", vec![Value::text(text)])
            .and_then(|rows| rows.collect::<Result<Vec<_>, _>>())
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default();
        if !got.contains(&format!("cannot cast TEXT '{text}' to TIMESTAMP")) {
            wrong.push(format!("{text:?}: {got:?}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_zoned_text_outside_years_0000_to_9999_in_utc_reads_as_no_timestamp() {
    let dir = tempfile::tempdir().unwrap();
    let mut wrong = Vec::new();
    for sealed in [false, true] {
        let db = open(
            &format!("timestamp_text_zoned_range_{sealed}"),
            sealed,
            &dir,
        );
        // 10000-01-01 00:00:00 and -0001-12-31 23:30:00 in UTC
        for far in ["9999-12-31T23:00:00-01:00", "0000-01-01T00:30:00+01:00"] {
            let none = || Ok(Vec::new());
            let null = || Ok(vec!["NULL".to_string()]);
            let refused = |needle: &str| Err(needle.to_string());
            let text = || vec![Value::text(far)];
            for (sql, params, want) in [
                (
                    format!("SELECT id FROM t WHERE ts <> '{far}'"),
                    vec![],
                    none(),
                ),
                ("SELECT id FROM t WHERE ts <> $1".into(), text(), none()),
                (
                    format!("SELECT id FROM t WHERE CASE WHEN ts <> '{far}' THEN 1 ELSE 0 END = 1"),
                    vec![],
                    none(),
                ),
                (
                    format!("SELECT id FROM t GROUP BY id, ts HAVING ts <> '{far}'"),
                    vec![],
                    none(),
                ),
                (
                    format!("SELECT ts <> '{far}' FROM t WHERE id = 2"),
                    vec![],
                    null(),
                ),
                (
                    format!("SELECT CAST('{far}' AS TIMESTAMP)"),
                    vec![],
                    refused("cannot cast TEXT"),
                ),
                (
                    "SELECT CAST($1 AS TIMESTAMP)".into(),
                    text(),
                    refused("cannot cast TEXT"),
                ),
                (
                    format!("SELECT TIMESTAMP '{far}'"),
                    vec![],
                    refused("invalid TIMESTAMP literal"),
                ),
                (
                    format!("SELECT EXTRACT(YEAR FROM '{far}')"),
                    vec![],
                    refused("could not parse timestamp"),
                ),
                (
                    format!("SELECT DATE_TRUNC('day', '{far}')"),
                    vec![],
                    refused("could not parse timestamp"),
                ),
                (
                    "SELECT DATE_ADD($1, 0, 'day')".into(),
                    text(),
                    refused("could not parse timestamp"),
                ),
                (
                    format!("INSERT INTO t (id, ts) VALUES (9, '{far}')"),
                    vec![],
                    refused("cannot convert value"),
                ),
            ] {
                let got = match answer(&db, &sql, params.clone()) {
                    Err(e) => match &want {
                        Err(needle) if e.contains(needle.as_str()) => continue,
                        _ => Err(e),
                    },
                    rows => rows,
                };
                if got != want {
                    wrong.push(format!(
                        "sealed {sealed}: {sql} {params:?} gave {got:?}, want {want:?}"
                    ));
                }
            }
        }
        // The same texts one hour inside the range read in full
        for (text, want) in [
            ("9999-12-31T23:00:00+01:00", "9999-12-31T22:00:00Z"),
            ("0000-01-01T00:30:00-01:00", "0000-01-01T01:30:00Z"),
        ] {
            let got = texts(&db, "SELECT CAST($1 AS TIMESTAMP)", vec![Value::text(text)]);
            if got != [want] {
                wrong.push(format!(
                    "sealed {sealed}: {text:?} read as {got:?}, want {want}"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_leap_second_reads_and_stores_as_the_next_minute_plus_its_fraction() {
    const LEAP: &str = "2016-12-31 23:59:60.5";
    const NEXT: &str = "2017-01-01T00:00:00.500Z";
    let dir = tempfile::tempdir().unwrap();
    let mut wrong = Vec::new();
    for sealed in [false, true] {
        let db = open(
            &format!("timestamp_text_leap_second_{sealed}"),
            sealed,
            &dir,
        );
        let bound = chrono::NaiveDate::from_ymd_opt(2015, 6, 30)
            .unwrap()
            .and_hms_nano_opt(23, 59, 59, 1_250_000_000)
            .unwrap()
            .and_utc();
        for (sql, params) in [
            (
                "CREATE TABLE lp (id INTEGER PRIMARY KEY, ts TIMESTAMP UNIQUE)",
                vec![],
            ),
            ("INSERT INTO lp VALUES (1, '2016-12-31 23:59:60.5')", vec![]),
            (
                "INSERT INTO lp VALUES (2, $1)",
                vec![Value::Timestamp(bound)],
            ),
        ] {
            db.execute(sql, params).unwrap();
        }
        if sealed {
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        }
        let next = || Ok(vec![NEXT.to_string()]);
        let one = || Ok(vec!["1".to_string()]);
        let text = || vec![Value::text(LEAP)];
        for (sql, params, want) in [
            ("SELECT ts FROM lp WHERE id = 1".to_string(), vec![], next()),
            (
                "SELECT ts FROM lp WHERE id = 2".into(),
                vec![],
                Ok(vec!["2015-07-01T00:00:00.250Z".to_string()]),
            ),
            (format!("SELECT TIMESTAMP '{LEAP}'"), vec![], next()),
            (
                format!("SELECT CAST('{LEAP}' AS TIMESTAMP)"),
                vec![],
                next(),
            ),
            ("SELECT CAST($1 AS TIMESTAMP)".into(), text(), next()),
            (
                format!("SELECT id FROM lp WHERE ts = '{LEAP}'"),
                vec![],
                one(),
            ),
            ("SELECT id FROM lp WHERE ts = $1".into(), text(), one()),
            (
                "SELECT id FROM lp WHERE ts = '2017-01-01 00:00:00.5'".into(),
                vec![],
                one(),
            ),
            (
                format!("SELECT id FROM lp WHERE CASE WHEN ts = '{LEAP}' THEN 1 ELSE 0 END = 1"),
                vec![],
                one(),
            ),
            (
                format!("SELECT id FROM lp GROUP BY id, ts HAVING ts = '{LEAP}'"),
                vec![],
                one(),
            ),
            (
                format!("SELECT ts = '{LEAP}' FROM lp WHERE id = 1"),
                vec![],
                Ok(vec!["true".to_string()]),
            ),
            (
                format!("SELECT DATE_TRUNC('minute', '{LEAP}')"),
                vec![],
                Ok(vec!["2017-01-01T00:00:00Z".to_string()]),
            ),
            // With a zone, and as a time of day alone
            (
                "SELECT CAST('2016-12-31T23:59:60.5-02:00' AS TIMESTAMP)".into(),
                vec![],
                Ok(vec!["2017-01-01T02:00:00.500Z".to_string()]),
            ),
            (
                "SELECT CAST('23:59:60' AS TIMESTAMP)".into(),
                vec![],
                Ok(vec!["1970-01-02T00:00:00Z".to_string()]),
            ),
            // 10000-01-01 00:00:00 lies past the range
            (
                "SELECT CAST('9999-12-31 23:59:60' AS TIMESTAMP)".into(),
                vec![],
                Err("cannot cast TEXT".to_string()),
            ),
            (
                "SELECT CAST('9999-12-31T23:59:60Z' AS TIMESTAMP)".into(),
                vec![],
                Err("cannot cast TEXT".to_string()),
            ),
            (
                "INSERT INTO lp VALUES (3, '2017-01-01 00:00:00.5')".into(),
                vec![],
                Err("unique constraint failed".to_string()),
            ),
        ] {
            for prepared in [false, true] {
                let run = match prepared {
                    false => answer,
                    true => prepared_answer,
                };
                let got = match run(&db, &sql, params.clone()) {
                    Err(e) => match &want {
                        Err(needle) if e.contains(needle.as_str()) => continue,
                        _ => Err(e),
                    },
                    rows => rows,
                };
                if got != want {
                    wrong.push(format!(
                        "sealed {sealed}, prepared {prepared}: {sql} {params:?} gave {got:?}, \
                         want {want:?}"
                    ));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_leap_second_given_as_a_value_is_folded_before_its_row_is_checked() {
    const NEXT: &str = "2017-01-01T00:00:00.500Z";
    let leap = chrono::NaiveDate::from_ymd_opt(2016, 12, 31)
        .unwrap()
        .and_hms_nano_opt(23, 59, 59, 1_500_000_000)
        .unwrap()
        .and_utc();
    let dir = tempfile::tempdir().unwrap();
    let mut wrong = Vec::new();
    for (sealed, prepared) in [(false, false), (false, true), (true, false), (true, true)] {
        let name = format!("timestamp_text_leap_value_{sealed}_{prepared}");
        let db = open(&name, sealed, &dir);
        for sql in [
            "CREATE TABLE lu (id INTEGER PRIMARY KEY, ts TIMESTAMP UNIQUE, note TEXT)",
            "INSERT INTO lu VALUES (1, '2017-01-01 00:00:00.5', 'first')",
            "CREATE TABLE lc (id INTEGER PRIMARY KEY, \
             ts TIMESTAMP CHECK (EXTRACT(YEAR FROM ts) = 2016))",
            "CREATE TABLE ln (id INTEGER PRIMARY KEY, \
             ts TIMESTAMP CHECK (EXTRACT(YEAR FROM ts) = 2017))",
            "INSERT INTO ln VALUES (1, '2017-06-01'), (2, '2017-06-02')",
        ] {
            db.execute(sql, ()).unwrap();
        }
        if sealed {
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        }
        let run = match prepared {
            false => answer,
            true => prepared_answer,
        };
        let value = || vec![Value::Timestamp(leap)];
        let next = || Ok(vec![NEXT.to_string()]);
        let none = || Ok(Vec::new());
        let refused = |needle: &str| Err(needle.to_string());
        for (sql, params, want) in [
            // Row 1 of lu holds the instant the value folds to
            (
                "INSERT INTO lu VALUES (2, $1, 'second')",
                value(),
                refused("unique constraint failed"),
            ),
            (
                "INSERT INTO lu VALUES (2, $1, 'second') \
                 ON CONFLICT (ts) DO UPDATE SET note = 'hit'",
                value(),
                none(),
            ),
            (
                "SELECT id || ' ' || note FROM lu",
                vec![],
                Ok(vec!["1 hit".to_string()]),
            ),
            // A CHECK sees the year the row is stored with
            (
                "INSERT INTO lc VALUES (1, $1)",
                value(),
                refused("CHECK constraint failed"),
            ),
            (
                "INSERT INTO lc SELECT 2, $1",
                value(),
                refused("CHECK constraint failed"),
            ),
            ("SELECT COUNT(*) FROM lc", vec![], Ok(vec!["0".to_string()])),
            (
                "INSERT INTO ln VALUES (3, $1) RETURNING ts",
                value(),
                next(),
            ),
            (
                "UPDATE ln SET ts = $1 WHERE id = 1 RETURNING ts",
                value(),
                next(),
            ),
            (
                "UPDATE ln SET ts = $1 WHERE id = 2 RETURNING EXTRACT(YEAR FROM ts)",
                value(),
                Ok(vec!["2017".to_string()]),
            ),
            (
                "SELECT ts FROM ln",
                vec![],
                Ok(vec![NEXT.to_string(), NEXT.to_string(), NEXT.to_string()]),
            ),
        ] {
            let got = match run(&db, sql, params.clone()) {
                Err(e) => match &want {
                    Err(needle) if e.contains(needle.as_str()) => continue,
                    _ => Err(e),
                },
                rows => rows,
            };
            if got != want {
                wrong.push(format!(
                    "sealed {sealed}, prepared {prepared}: {sql} {params:?} gave {got:?}, \
                     want {want:?}"
                ));
            }
        }
        // A column added with the value as its default gives it to the rows
        let added = db.engine().create_column_with_default(
            "lu",
            "d",
            stoolap::core::DataType::Timestamp,
            true,
            (None, Some(Value::Timestamp(leap)), None),
            0,
        );
        let default = added
            .map_err(|e| e.to_string())
            .and_then(|()| answer(&db, "SELECT d FROM lu", vec![]));
        if default != next() {
            wrong.push(format!(
                "sealed {sealed}, prepared {prepared}: the default reads {default:?}"
            ));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
