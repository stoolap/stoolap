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

//! A TIMESTAMP is computed with from year 0000 to 9999. A table stores one
//! of those years when, outside 1680-01-01 to 2254-01-01, it is a whole
//! number of microseconds, and reads it back as written. Storing any other
//! is an error, never a value moved to another time. TIME_TRUNC and AS OF
//! take every time in years 0000 to 9999.

use stoolap::core::Value;
use stoolap::Database;

/// t holds one row in 2024 and one NULL, hot or sealed
fn open(name: &str, sealed: bool, dir: &tempfile::TempDir) -> (Database, String) {
    let dsn = match sealed {
        false => format!("memory://{name}"),
        true => format!("file://{}/{name}", dir.path().display()),
    };
    let db = Database::open(&dsn).unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, ts TIMESTAMP)",
        "INSERT INTO t VALUES (1, '2024-01-01 00:00:00'), (2, NULL)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    if sealed {
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    (db, dsn)
}

/// Each row's values with their types, one string per row
fn rows(db: &Database, sql: &str) -> Result<Vec<String>, String> {
    db.query(sql, ())
        .and_then(|rows| {
            rows.map(|row| {
                row.map(|row| {
                    (0..row.len())
                        .map(|i| match row.get_value(i) {
                            Some(Value::Timestamp(ts)) => ts.to_rfc3339(),
                            Some(value) => format!("{value:?}"),
                            None => "missing".into(),
                        })
                        .collect::<Vec<_>>()
                        .join(" ")
                })
            })
            .collect()
        })
        .map_err(|e| e.to_string())
}

const STORED: &str = "SELECT id, ts FROM t ORDER BY id";

#[test]
fn a_timestamp_far_from_the_rows_is_computed_with() {
    let dir = tempfile::tempdir().unwrap();
    let mut wrong = Vec::new();
    for sealed in [false, true] {
        let (db, _) = open(&format!("timestamp_range_computed_{sealed}"), sealed, &dir);
        for (sql, want) in [
            (
                "SELECT id FROM t WHERE ts < '9999-12-31'",
                vec!["Integer(1)"],
            ),
            (
                "SELECT id FROM t WHERE ts > '1600-01-01'",
                vec!["Integer(1)"],
            ),
            (
                "SELECT id FROM t WHERE ts BETWEEN '1000-01-01' AND '9999-12-31'",
                vec!["Integer(1)"],
            ),
            (
                "SELECT id FROM t WHERE ts < TIMESTAMP '3000-01-01'",
                vec!["Integer(1)"],
            ),
            ("SELECT id FROM t WHERE ts >= '3000-01-01'", vec![]),
            (
                "SELECT CAST('9999-12-31' AS TIMESTAMP)",
                vec!["9999-12-31T00:00:00+00:00"],
            ),
            (
                "SELECT TIMESTAMP '2262-01-01' + INTERVAL '200 years'",
                vec!["2462-01-01T00:00:00+00:00"],
            ),
        ] {
            let got = rows(&db, sql);
            if got.as_deref() != Ok(&want.iter().map(|s| s.to_string()).collect::<Vec<_>>()[..]) {
                wrong.push(format!(
                    "sealed {sealed}: {sql} gave {got:?}, want {want:?}"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The times at both ends of the stored years and on both sides of each
/// edge of the nanosecond window, in time order
const STORABLE: [&str; 10] = [
    "0000-01-01T00:00:00+00:00",
    "1453-05-29T10:00:00.123456+00:00",
    "1677-09-21T00:12:43.145224+00:00",
    "1679-12-31T23:59:59.999999+00:00",
    "1680-01-01T00:00:00.000000001+00:00",
    "2253-12-31T23:59:59.999999999+00:00",
    "2254-01-01T00:00:00.000001+00:00",
    "2262-04-11T23:47:16.854775+00:00",
    "9999-12-31T00:00:00+00:00",
    "9999-12-31T23:59:59.999999+00:00",
];

#[test]
fn a_table_stores_years_0000_to_9999_and_reads_each_time_back_as_written() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}/timestamp_range_far", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    db.execute(
        "CREATE TABLE f (id INTEGER PRIMARY KEY, ts TIMESTAMP UNIQUE)",
        (),
    )
    .unwrap();
    // Text, a bound text, a bound value and a computed time
    for (i, at) in STORABLE.iter().enumerate() {
        let id = Value::Integer(i as i64);
        let (sql, params) = match i % 3 {
            0 => (format!("INSERT INTO f VALUES ($1, '{at}')"), vec![id]),
            1 => (
                "INSERT INTO f VALUES ($1, $2)".to_string(),
                vec![id, Value::text(*at)],
            ),
            _ => {
                let value = chrono::DateTime::parse_from_rfc3339(at).unwrap();
                let value = Value::Timestamp(value.with_timezone(&chrono::Utc));
                ("INSERT INTO f VALUES ($1, $2)".to_string(), vec![id, value])
            }
        };
        db.execute(&sql, params)
            .unwrap_or_else(|e| panic!("{at}: {e}"));
    }
    for sql in [
        "CREATE TABLE near (id INTEGER PRIMARY KEY, ts TIMESTAMP)",
        "INSERT INTO near VALUES (1, '2024-01-01 00:00:00.5')",
        "INSERT INTO f SELECT 100, ts + INTERVAL '500 years' FROM near",
    ] {
        db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
    let mut wrong = Vec::new();
    far_rows_read_as_written(&db, "hot", &mut wrong);
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    far_rows_read_as_written(&db, "sealed", &mut wrong);
    db.close().unwrap();
    let db = Database::open(&dsn).unwrap();
    far_rows_read_as_written(&db, "reopened", &mut wrong);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// f holds row `i` at `STORABLE[i]` and row 100 at 2524-01-01 00:00:00.5
fn far_rows_read_as_written(db: &Database, state: &str, wrong: &mut Vec<String>) {
    let mut expect = |sql: &str, want: Result<&[String], &str>| {
        let got = rows(db, sql);
        let met = match (&got, want) {
            (Ok(got), Ok(want)) => got == want,
            (Err(e), Err(needle)) => e.contains(needle),
            _ => false,
        };
        if !met {
            wrong.push(format!("{state}: {sql} gave {got:?}, want {want:?}"));
        }
    };
    let mut in_order: Vec<String> = STORABLE
        .iter()
        .enumerate()
        .map(|(i, at)| format!("Integer({i}) {at}"))
        .collect();
    in_order.insert(8, "Integer(100) 2524-01-01T00:00:00.500+00:00".into());
    expect("SELECT id, ts FROM f ORDER BY ts", Ok(&in_order));
    in_order.reverse();
    expect("SELECT id, ts FROM f ORDER BY ts DESC", Ok(&in_order));
    expect(
        "SELECT MIN(ts), MAX(ts), COUNT(DISTINCT ts) FROM f",
        Ok(&[format!("{} {} Integer(11)", STORABLE[0], STORABLE[9])]),
    );
    for (i, at) in STORABLE.iter().enumerate() {
        expect(
            &format!("SELECT id FROM f WHERE ts = '{at}'"),
            Ok(&[format!("Integer({i})")]),
        );
        // Row 100 lies before the last two
        expect(
            &format!("SELECT COUNT(*) FROM f WHERE ts < '{at}'"),
            Ok(&[format!("Integer({})", i + usize::from(i >= 8))]),
        );
        expect(
            &format!("INSERT INTO f VALUES (200, '{at}')"),
            Err("unique constraint"),
        );
    }
    expect(
        "SELECT COUNT(*) FROM f WHERE ts >= '1679-12-31 23:59:59.999999' \
         AND ts <= '2254-01-01 00:00:00.000001'",
        Ok(&["Integer(4)".to_string()]),
    );
    expect(
        "SELECT ts, COUNT(*) FROM f WHERE id < 2 GROUP BY ts ORDER BY ts",
        Ok(&[
            format!("{} Integer(1)", STORABLE[0]),
            format!("{} Integer(1)", STORABLE[1]),
        ]),
    );
}

/// Rows on both sides of 1453-05-29 10:00:00.1234565 and of each edge of
/// the nanosecond window, their groups alternating, and a NULL
const BESIDE: &str = "INSERT INTO b VALUES \
    (1, '0001-01-01', 1), (2, '1453-05-29 10:00:00.123456', 1), \
    (3, '1453-05-29 10:00:00.123457', 2), (4, '1679-12-31 23:59:59.999999', 2), \
    (5, '1680-01-01 00:00:00.000000001', 1), (6, '2024-01-01 00:00:00.123456789', 2), \
    (7, '2253-12-31 23:59:59.999999999', 1), (8, '2254-01-01', 2), \
    (9, '2254-01-01 00:00:00.000001', 1), (10, '9999-12-31 23:59:59.999999', 2), \
    (11, NULL, 1)";

/// The rows as one line, each value by its text, or the error
fn line(result: stoolap::Result<stoolap::Rows>) -> String {
    let rows: stoolap::Result<Vec<String>> = result.and_then(|rows| {
        rows.map(|row| {
            row.map(|row| {
                (0..row.len())
                    .map(|i| match row.get_value(i) {
                        Some(Value::Timestamp(ts)) => ts.to_rfc3339(),
                        Some(value) => value.to_string(),
                        None => "missing".into(),
                    })
                    .collect::<Vec<_>>()
                    .join(" ")
            })
        })
        .collect()
    });
    match rows {
        Ok(rows) => rows.join(", "),
        Err(e) => format!("error: {e}"),
    }
}

#[test]
fn a_time_no_table_stores_is_compared_as_the_time_it_is() {
    let dir = tempfile::tempdir().unwrap();
    let mut wrong = Vec::new();
    for (sealed, indexed) in [(false, false), (false, true), (true, false), (true, true)] {
        let state = format!("sealed {sealed} indexed {indexed}");
        let dsn = match sealed {
            false => format!("memory://timestamp_range_bound_{indexed}"),
            true => format!("file://{}/bound_{indexed}", dir.path().display()),
        };
        let db = Database::open(&dsn).unwrap();
        let index = indexed.then_some("CREATE INDEX b_ts ON b (ts)");
        let seal = sealed.then_some("PRAGMA CHECKPOINT");
        for sql in [
            "CREATE TABLE b (id INTEGER PRIMARY KEY, ts TIMESTAMP, g INTEGER)",
            BESIDE,
        ]
        .into_iter()
        .chain(index)
        .chain(seal)
        {
            db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
        }
        let mut expect = |sql: &str, got: String, want: &str| {
            if got != want {
                wrong.push(format!("{state}: {sql} gave {got:?}, want {want:?}"));
            }
        };
        for (predicate, want) in [
            ("ts < '1453-05-29 10:00:00.1234565'", "1, 2"),
            ("ts <= '1453-05-29 10:00:00.1234565'", "1, 2"),
            (
                "ts > '1453-05-29 10:00:00.1234565'",
                "3, 4, 5, 6, 7, 8, 9, 10",
            ),
            (
                "ts >= '1453-05-29 10:00:00.1234565'",
                "3, 4, 5, 6, 7, 8, 9, 10",
            ),
            ("ts = '1453-05-29 10:00:00.1234565'", ""),
            (
                "ts <> '1453-05-29 10:00:00.1234565'",
                "1, 2, 3, 4, 5, 6, 7, 8, 9, 10",
            ),
            (
                "ts BETWEEN '1453-05-29 10:00:00.1234561' AND '1453-05-29 10:00:00.1234569'",
                "",
            ),
            (
                "ts NOT BETWEEN '1453-05-29 10:00:00.1234561' AND '2254-01-01 00:00:00.0000005'",
                "1, 2, 9, 10",
            ),
            (
                "ts IN ('1453-05-29 10:00:00.1234565', '2254-01-01 00:00:00.000001')",
                "9",
            ),
            (
                "ts NOT IN ('1453-05-29 10:00:00.1234565', '2254-01-01 00:00:00.000001')",
                "1, 2, 3, 4, 5, 6, 7, 8, 10",
            ),
            ("ts > '2254-01-01 00:00:00.0000005'", "9, 10"),
            (
                "ts < '2254-01-01 00:00:00.0000005'",
                "1, 2, 3, 4, 5, 6, 7, 8",
            ),
            (
                "ts >= '2253-12-31 23:59:59.999999999' AND ts < '2254-01-01 00:00:00.0000001'",
                "7, 8",
            ),
            ("ts > '1679-12-31 23:59:59.9999995'", "5, 6, 7, 8, 9, 10"),
            ("ts < '1679-12-31 23:59:59.9999995'", "1, 2, 3, 4"),
        ] {
            let sql = format!("SELECT id FROM b WHERE {predicate} ORDER BY id");
            expect(&sql, line(db.query(&sql, ())), want);
        }
        for (sql, want) in [
            (
                "SELECT COUNT(*), MIN(ts), MAX(ts) FROM b WHERE ts > '1453-05-29 10:00:00.1234565'",
                "8 1453-05-29T10:00:00.123457+00:00 9999-12-31T23:59:59.999999+00:00",
            ),
            (
                "SELECT g, COUNT(*) FROM b WHERE ts > '1453-05-29 10:00:00.1234565' \
                 GROUP BY g ORDER BY g",
                "1 3, 2 5",
            ),
            (
                "SELECT g, COUNT(*) FROM b GROUP BY g \
                 HAVING MIN(ts) < '1453-05-29 10:00:00.1234565' ORDER BY g",
                "1 6",
            ),
            (
                "SELECT id, CASE WHEN ts < '1453-05-29 10:00:00.1234565' THEN 'before' \
                 ELSE 'after' END FROM b WHERE id < 4 ORDER BY id",
                "1 before, 2 before, 3 after",
            ),
            (
                "SELECT id, ts < '1453-05-29 10:00:00.1234565' FROM b WHERE id IN (2, 3, 11) \
                 ORDER BY id",
                "2 true, 3 false, 11 NULL",
            ),
            (
                "SELECT id FROM b WHERE ts > '1453-05-29 10:00:00.1234565' ORDER BY ts LIMIT 2",
                "3, 4",
            ),
            // An INTEGER is no time, whatever a volume's word for one is
            (
                "SELECT g, COUNT(*) FROM b WHERE ts > 1704067200123456788 GROUP BY g ORDER BY g",
                "",
            ),
            // The hours of the rows TIME_TRUNC takes, in a volume of far times
            (
                "SELECT TIME_TRUNC('1h', ts), COUNT(*) FROM b WHERE id IN (5, 6, 7) \
                 GROUP BY TIME_TRUNC('1h', ts) ORDER BY 1",
                "1680-01-01T00:00:00+00:00 1, 2024-01-01T00:00:00+00:00 1, \
                 2253-12-31T23:00:00+00:00 1",
            ),
        ] {
            expect(sql, line(db.query(sql, ())), want);
        }
        let sql = "SELECT id FROM b WHERE ts < $1 ORDER BY id";
        let got = line(db.query(sql, ("1453-05-29 10:00:00.1234565",)));
        expect(sql, got, "1, 2");
        let sql = "SELECT id FROM b WHERE ts > $1 ORDER BY id";
        let prepared = db.prepare(sql).unwrap();
        let bound = chrono::DateTime::parse_from_rfc3339("2254-01-01T00:00:00.0000005Z").unwrap();
        for _ in 0..2 {
            let got = line(prepared.query((Value::Timestamp(bound.with_timezone(&chrono::Utc)),)));
            expect(sql, got, "9, 10");
        }
        let sql = "SELECT TIME_TRUNC('1h', ts), COUNT(*) FROM b WHERE ts IS NOT NULL \
                   GROUP BY TIME_TRUNC('1h', ts) ORDER BY 1";
        let got = line(db.query(sql, ()));
        expect(
            sql,
            got,
            "0001-01-01T00:00:00+00:00 1, 1453-05-29T10:00:00+00:00 2, \
             1679-12-31T23:00:00+00:00 1, 1680-01-01T00:00:00+00:00 1, \
             2024-01-01T00:00:00+00:00 1, 2253-12-31T23:00:00+00:00 1, \
             2254-01-01T00:00:00+00:00 2, 9999-12-31T23:00:00+00:00 1",
        );
        for (sql, changed, read, want) in [
            (
                "UPDATE b SET g = g + 10 WHERE ts > '2254-01-01 00:00:00.0000005'",
                2,
                "SELECT id FROM b WHERE g > 10 ORDER BY id",
                "9, 10",
            ),
            (
                "DELETE FROM b WHERE ts < '1453-05-29 10:00:00.1234565'",
                2,
                "SELECT id FROM b ORDER BY id",
                "3, 4, 5, 6, 7, 8, 9, 10, 11",
            ),
        ] {
            let got = db.execute(sql, ()).map_err(|e| e.to_string());
            expect(sql, format!("{got:?}"), &format!("Ok({changed})"));
            expect(read, line(db.query(read, ())), want);
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn storing_a_timestamp_no_table_stores_is_an_error_and_writes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let mut wrong = Vec::new();
    for sealed in [false, true] {
        let (db, dsn) = open(&format!("timestamp_range_stored_{sealed}"), sealed, &dir);
        let before = rows(&db, STORED).unwrap();
        let past = chrono::NaiveDate::from_ymd_opt(10000, 1, 1)
            .unwrap()
            .and_hms_opt(0, 0, 0)
            .unwrap()
            .and_utc();
        let digits = "below a microsecond";
        for (sql, params, needle) in [
            (
                "INSERT INTO t VALUES (3, '1453-05-29 10:00:00.1234567')",
                vec![],
                digits,
            ),
            (
                "INSERT INTO t VALUES (3, TIMESTAMP '9999-12-31 23:59:59.999999999')",
                vec![],
                digits,
            ),
            (
                "INSERT INTO t VALUES (3, '1679-12-31 23:59:59.999999999')",
                vec![],
                digits,
            ),
            (
                "INSERT INTO t VALUES (3, $1)",
                vec![Value::text("2254-01-01 00:00:00.000000001")],
                digits,
            ),
            (
                "INSERT INTO t VALUES (3, $1)",
                vec![Value::Timestamp(past)],
                "outside the range",
            ),
            (
                "UPDATE t SET ts = '2262-04-11 23:47:16.854775807' WHERE id = 1",
                vec![],
                digits,
            ),
            (
                "UPDATE t SET ts = TIMESTAMP '2024-01-01 00:00:00.000000001' \
                 + INTERVAL '300 years' WHERE id = 1",
                vec![],
                digits,
            ),
            (
                "UPDATE t SET ts = TIMESTAMP '2024-01-01 00:00:00.000000001' \
                 - INTERVAL '400 years' WHERE id = 1",
                vec![],
                digits,
            ),
            (
                "INSERT INTO t SELECT 3, TIMESTAMP '1000-01-01 00:00:00.0000005' FROM t \
                 WHERE id = 1",
                vec![],
                digits,
            ),
            (
                "INSERT INTO t VALUES (1, '2024-01-01') \
                 ON CONFLICT (id) DO UPDATE SET ts = '9999-12-31 00:00:00.0000001'",
                vec![],
                digits,
            ),
        ] {
            match db.execute(sql, params.clone()) {
                Err(e) if e.to_string().contains(needle) => {}
                other => wrong.push(format!("sealed {sealed}: {sql} {params:?} gave {other:?}")),
            }
            let now = rows(&db, STORED).unwrap();
            if now != before {
                wrong.push(format!(
                    "sealed {sealed}: {sql} left {now:?}, was {before:?}"
                ));
            }
        }
        db.close().unwrap();
        if sealed {
            let db = Database::open(&dsn).unwrap();
            let reopened = rows(&db, STORED).unwrap();
            if reopened != before {
                wrong.push(format!("reopened {reopened:?}, was {before:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn time_trunc_and_as_of_take_a_time_past_the_nanosecond_range() {
    let dir = tempfile::tempdir().unwrap();
    let mut wrong = Vec::new();
    for sealed in [false, true] {
        let (db, _) = open(
            &format!("timestamp_range_nanoseconds_{sealed}"),
            sealed,
            &dir,
        );
        db.execute(
            "INSERT INTO t VALUES (3, '1453-05-29 10:20:30.123456'), \
             (4, '9999-12-31 23:59:59.999999')",
            (),
        )
        .unwrap();
        if sealed {
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        }
        let ids = |ids: &[i64]| Ok(ids.iter().map(|id| format!("Integer({id})")).collect());
        for (sql, want) in [
            (
                "SELECT id, TIME_TRUNC('1h', ts) FROM t WHERE id > 2 ORDER BY id",
                Ok(vec![
                    "Integer(3) 1453-05-29T10:00:00+00:00".to_string(),
                    "Integer(4) 9999-12-31T23:00:00+00:00".to_string(),
                ]),
            ),
            (
                "SELECT id FROM t WHERE TIME_TRUNC('15m', ts) = '1453-05-29 10:15:00'",
                ids(&[3]),
            ),
            (
                "SELECT TIME_TRUNC('1h', ts), COUNT(*) FROM t GROUP BY TIME_TRUNC('1h', ts) \
                 HAVING TIME_TRUNC('1h', ts) > '9000-01-01'",
                Ok(vec!["9999-12-31T23:00:00+00:00 Integer(1)".to_string()]),
            ),
            (
                "SELECT id FROM t WHERE \
                 CASE WHEN TIME_TRUNC('1h', ts) < '1500-01-01' THEN 1 ELSE 0 END = 1",
                ids(&[3]),
            ),
            (
                "SELECT id FROM t AS OF TIMESTAMP '9999-12-31' ORDER BY id",
                ids(&[1, 2, 3, 4]),
            ),
            (
                "SELECT TIME_TRUNC('168h', TIMESTAMP '0000-01-01 00:30:00')",
                Err(
                    "type error: 0000-01-01 00:30:00 UTC truncated to its bucket is out of range"
                        .to_string(),
                ),
            ),
            (
                "SELECT DATE_TRUNC('week', TIMESTAMP '0000-01-01')",
                Err(
                    "type error: 0000-01-01 00:00:00 UTC truncated to its bucket is out of range"
                        .to_string(),
                ),
            ),
        ] {
            let got = rows(&db, sql);
            if got != want {
                wrong.push(format!(
                    "sealed {sealed}: {sql} gave {got:?}, want {want:?}"
                ));
            }
        }
        match rows(&db, "SELECT id FROM t AS OF TIMESTAMP '1453-01-01'") {
            Err(e) if e.contains("before the oldest point the database keeps") => {}
            other => wrong.push(format!("sealed {sealed}: AS OF 1453 gave {other:?}")),
        }
        let sql = "SELECT TIME_TRUNC('1h', $1)";
        let got: Vec<String> = db
            .query(sql, ("0000-01-01 00:30:00",))
            .unwrap()
            .map(|row| row.unwrap().get::<String>(0).unwrap())
            .collect();
        if got != ["0000-01-01T00:00:00Z"] {
            wrong.push(format!("sealed {sealed}: {sql} gave {got:?}"));
        }
        let sql = "SELECT TIME_TRUNC('15m', ts) FROM t WHERE id = $1";
        let prepared = db.prepare(sql).unwrap();
        for _ in 0..2 {
            let got: Vec<String> = prepared
                .query((4,))
                .unwrap()
                .map(|row| row.unwrap().get::<String>(0).unwrap())
                .collect();
            if got != ["9999-12-31T23:45:00Z"] {
                wrong.push(format!("sealed {sealed}: prepared {sql} gave {got:?}"));
            }
        }
        let year_10000 = chrono::NaiveDate::from_ymd_opt(10000, 1, 1)
            .unwrap()
            .and_hms_opt(0, 0, 0)
            .unwrap()
            .and_utc();
        let leap = |year| {
            chrono::NaiveDate::from_ymd_opt(year, 12, 31)
                .unwrap()
                .and_hms_nano_opt(23, 59, 59, 1_500_000_000)
                .unwrap()
                .and_utc()
        };
        let got: Vec<String> = db
            .query(
                "SELECT DATE_TRUNC('year', $1)",
                (Value::Timestamp(leap(2016)),),
            )
            .unwrap()
            .map(|row| row.unwrap().get::<String>(0).unwrap())
            .collect();
        if got != ["2017-01-01T00:00:00Z"] {
            wrong.push(format!(
                "sealed {sealed}: the year of a 2016 leap second gave {got:?}"
            ));
        }
        for (sql, at, needle) in [
            (
                "SELECT DATE_TRUNC('week', $1)",
                year_10000,
                "truncated to its bucket is out of range",
            ),
            (
                "SELECT DATE_TRUNC('day', $1)",
                leap(9999),
                "truncated to its bucket is out of range",
            ),
            (
                "SELECT TIME_TRUNC('168h', $1)",
                leap(9999),
                "truncated to its bucket is out of range",
            ),
            (
                "SELECT id FROM t AS OF TIMESTAMP $1",
                leap(9999),
                "outside years 0000 to 9999",
            ),
            (
                "SELECT TIME_TRUNC('24h1ns', $1)",
                chrono::DateTime::<chrono::Utc>::MIN_UTC,
                "truncated to its bucket is out of range",
            ),
            (
                "SELECT TIME_TRUNC('1h', $1)",
                chrono::DateTime::<chrono::Utc>::MAX_UTC,
                "truncated to its bucket is out of range",
            ),
            (
                "SELECT DATE_TRUNC('week', $1)",
                chrono::DateTime::<chrono::Utc>::MIN_UTC,
                "truncated to its bucket is out of range",
            ),
            (
                "SELECT id FROM t AS OF TIMESTAMP $1",
                year_10000,
                "outside years 0000 to 9999",
            ),
        ] {
            let got = db
                .query(sql, (Value::Timestamp(at),))
                .and_then(|rows| rows.collect::<Result<Vec<_>, _>>());
            match got {
                Err(e) if e.to_string().contains(needle) => {}
                other => wrong.push(format!("sealed {sealed}: {sql} with {at} gave {other:?}")),
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_schema_change_that_would_store_a_timestamp_no_table_stores_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let mut wrong = Vec::new();
    for sealed in [false, true] {
        let (db, dsn) = open(&format!("timestamp_range_schema_{sealed}"), sealed, &dir);
        for sql in [
            "CREATE TABLE u (id INTEGER PRIMARY KEY, s TEXT)",
            "INSERT INTO u VALUES (1, '1453-05-29 10:00:00.1234567'), (2, '2024-01-01')",
            // d's default is what a volume sealed before d was added reads
            "ALTER TABLE u ADD COLUMN d TEXT DEFAULT '1453-05-29 10:00:00.1234567'",
            "UPDATE u SET d = '2024-01-01'",
        ] {
            db.execute(sql, ()).unwrap();
        }
        if sealed {
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        }
        let before = [
            rows(&db, STORED).unwrap(),
            rows(&db, "SELECT * FROM u ORDER BY id").unwrap(),
        ];
        for sql in [
            "ALTER TABLE t ADD COLUMN far TIMESTAMP DEFAULT '1453-05-29 10:00:00.1234567'",
            "ALTER TABLE t ADD COLUMN far TIMESTAMP \
             DEFAULT TIMESTAMP '9999-12-31 23:59:59.999999999'",
            "ALTER TABLE u MODIFY COLUMN s TIMESTAMP",
            "ALTER TABLE u MODIFY COLUMN d TIMESTAMP",
        ] {
            match db.execute(sql, ()) {
                Err(e) if e.to_string().contains("below a microsecond") => {}
                other => wrong.push(format!("sealed {sealed}: {sql} gave {other:?}")),
            }
            let now = [
                rows(&db, STORED).unwrap(),
                rows(&db, "SELECT * FROM u ORDER BY id").unwrap(),
            ];
            if now != before {
                wrong.push(format!(
                    "sealed {sealed}: {sql} left {now:?}, was {before:?}"
                ));
            }
        }
        if let Err(e) = db.execute("PRAGMA CHECKPOINT", ()) {
            wrong.push(format!(
                "sealed {sealed}: the checkpoint after the refusals gave {e}"
            ));
        }
        db.close().unwrap();
        if sealed {
            let db = Database::open(&dsn).unwrap();
            let reopened = [
                rows(&db, STORED).unwrap(),
                rows(&db, "SELECT * FROM u ORDER BY id").unwrap(),
            ];
            if reopened != before {
                wrong.push(format!("reopened {reopened:?}, was {before:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn the_engine_refuses_an_added_column_whose_default_no_table_stores() {
    let dir = tempfile::tempdir().unwrap();
    let (db, _) = open("timestamp_range_engine_add_column", true, &dir);
    let before = rows(&db, STORED).unwrap();
    let far = stoolap::core::parse_timestamp("1453-05-29 10:00:00.1234567").unwrap();
    for default in [
        (None, Some(Value::Timestamp(far)), None),
        (
            Some("'1453-05-29 10:00:00.1234567'".to_string()),
            None,
            None,
        ),
    ] {
        let added = db.engine().create_column_with_default(
            "t",
            "far",
            stoolap::core::DataType::Timestamp,
            true,
            default.clone(),
            0,
        );
        assert!(
            added
                .as_ref()
                .is_err_and(|e| e.to_string().contains("below a microsecond")),
            "{default:?} gave {added:?}"
        );
        assert_eq!(rows(&db, STORED).unwrap(), before, "{default:?} changed t");
    }
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
}

#[test]
fn a_copy_no_current_row_reads_takes_null_when_its_column_becomes_a_timestamp() {
    for sealed in [false, true] {
        hidden_copies_take_null(sealed);
    }
}

fn hidden_copies_take_null(sealed: bool) {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}/hidden_copies_{sealed}", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    for sql in [
        "CREATE TABLE u (id INTEGER PRIMARY KEY, s TEXT)",
        "INSERT INTO u VALUES (1, '1453-05-29 10:00:00.1234567'), \
         (2, '1453-05-29 10:00:00.1234567'), (3, '2024-01-01')",
    ] {
        db.execute(sql, ()).unwrap();
    }
    if sealed {
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    let other = db.clone();
    let mut old = other
        .begin_with_isolation(stoolap::IsolationLevel::SnapshotIsolation)
        .unwrap();
    let read_old = |tx: &mut stoolap::api::Transaction| -> Vec<String> {
        tx.query("SELECT id, s FROM u ORDER BY id", ())
            .unwrap()
            .map(|row| {
                let row = row.unwrap();
                (0..row.len())
                    .map(|i| match row.get_value(i) {
                        Some(Value::Timestamp(ts)) => ts.to_rfc3339(),
                        Some(value) => format!("{value:?}"),
                        None => "missing".into(),
                    })
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect()
    };
    assert_eq!(read_old(&mut old).len(), 3);
    for sql in [
        "UPDATE u SET s = '2024-01-02' WHERE id = 1",
        "DELETE FROM u WHERE id = 2",
    ] {
        db.execute(sql, ()).unwrap();
    }
    db.execute("ALTER TABLE u MODIFY COLUMN s TIMESTAMP", ())
        .unwrap_or_else(|e| panic!("sealed {sealed}: no current row holds a far time: {e}"));
    let current = vec![
        "Integer(1) 2024-01-02T00:00:00+00:00".to_string(),
        "Integer(3) 2024-01-01T00:00:00+00:00".to_string(),
    ];
    assert_eq!(
        rows(&db, "SELECT id, s FROM u ORDER BY id").unwrap(),
        current
    );
    assert_eq!(
        read_old(&mut old),
        vec![
            "Integer(1) Null(Timestamp)",
            "Integer(2) Null(Timestamp)",
            "Integer(3) 2024-01-01T00:00:00+00:00",
        ],
        "sealed {sealed}: a snapshot from before the change reads the hidden copies as NULL"
    );
    old.rollback().unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db.close().unwrap();
    let db = Database::open(&dsn).unwrap();
    assert_eq!(
        rows(&db, "SELECT id, s FROM u ORDER BY id").unwrap(),
        current
    );
}
