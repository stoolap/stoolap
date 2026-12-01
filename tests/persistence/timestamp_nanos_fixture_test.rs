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

//! A database written before a table stored years 0000 to 9999 holds its
//! TIMESTAMP columns as nanoseconds since the epoch. It opens, and a time
//! outside 1680-01-01 to 2254-01-01 reads as its whole microseconds, from a
//! volume and from the log alike. The fixtures and how they were written
//! are in tests/fixtures/timestamp_nanos

use std::path::Path;

use stoolap::core::Value;
use stoolap::Database;

fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

/// A copy of the fixture `name` in a directory of its own, and its DSN
fn copied(name: &str) -> (tempfile::TempDir, String) {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/timestamp_nanos")
        .join(name);
    let dir = tempfile::tempdir().unwrap();
    copy_tree(&fixture, dir.path());
    let dsn = format!("file://{}?compact_threshold=2", dir.path().display());
    (dir, dsn)
}

/// The row counts of table e's volumes
fn volumes_of_e(db: &Database) -> Vec<i64> {
    db.query("PRAGMA VOLUME_STATS", ())
        .unwrap()
        .map(|row| row.unwrap())
        .filter(|row| row.get::<String>(0).unwrap() == "e")
        .map(|row| row.get::<i64>(3).unwrap())
        .collect()
}

/// Each row's values, one string per row, or the error
fn rows(db: &Database, sql: &str) -> Result<Vec<String>, String> {
    db.query(sql, ())
        .and_then(|rows| {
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
        })
        .map_err(|e| e.to_string())
}

/// Table e's rows in time order, each with its id and what it reads as:
/// the two strips keep whole microseconds
const E: [(i64, &str); 7] = [
    (2, "1677-09-21T00:12:43.145224+00:00"),
    (4, "1678-06-01T12:00:00+00:00"),
    (6, "1679-12-31T23:59:59.999999+00:00"),
    (1, "2024-01-01T00:00:00.123456789+00:00"),
    (7, "2254-01-01T00:00:00+00:00"),
    (5, "2261-12-31T00:00:00+00:00"),
    (3, "2262-04-11T23:47:16.854775+00:00"),
];

/// Table n's rows, which lie in the window and read as they were written
const N: [(i64, &str); 3] = [
    (2, "1680-01-01T00:00:00.000000001+00:00"),
    (1, "2024-01-01T00:00:00.123456789+00:00"),
    (3, "2253-12-31T23:59:59.999999999+00:00"),
];

/// Rows 9 and 10, written by this build before and after every older row
const FAR: [&str; 2] = [
    "1453-05-29T00:00:00+00:00",
    "9999-12-31T23:59:59.999999+00:00",
];

/// Checks both tables; `far` says table e holds the `FAR` rows too
fn the_tables_read(db: &Database, state: &str, far: bool, wrong: &mut Vec<String>) {
    let mut expect = |sql: &str, want: &[String]| {
        let got = rows(db, sql);
        if got.as_deref() != Ok(want) {
            wrong.push(format!("{state}: {sql} gave {got:?}, want {want:?}"));
        }
    };
    for (table, times) in [("e", &E[..]), ("n", &N[..])] {
        let far = far && table == "e";
        let mut all: Vec<String> = times.iter().map(|(id, at)| format!("{id} {at}")).collect();
        let mut ends = [times[0].1, times[times.len() - 1].1];
        if far {
            all.insert(0, format!("9 {}", FAR[0]));
            all.push(format!("10 {}", FAR[1]));
            ends = FAR;
        }
        expect(
            &format!("SELECT id, ts FROM {table} WHERE ts IS NOT NULL ORDER BY ts"),
            &all,
        );
        for (earlier, (id, at)) in times.iter().enumerate() {
            expect(
                &format!("SELECT id FROM {table} WHERE ts = '{at}'"),
                &[id.to_string()],
            );
            expect(
                &format!("SELECT COUNT(*) FROM {table} WHERE ts <= '{at}'"),
                &[(earlier + 1 + usize::from(far)).to_string()],
            );
        }
        expect(
            &format!("SELECT MIN(ts), MAX(ts) FROM {table}"),
            &[format!("{} {}", ends[0], ends[1])],
        );
        // The distinct times of a sealed table are its side file's keys
        let mut distinct: Vec<String> = all
            .iter()
            .filter_map(|row| row.split_once(' '))
            .map(|(_, at)| at.to_string())
            .collect();
        if table == "e" {
            distinct.push("NULL".into());
        }
        expect(
            &format!("SELECT DISTINCT ts FROM {table} ORDER BY ts"),
            &distinct,
        );
    }
    let ids = |ids: &[i64]| -> Vec<String> { ids.iter().map(i64::to_string).collect() };
    let (before, after) = match far {
        true => (ids(&[2, 4, 6, 9]), ids(&[3, 5, 7, 10])),
        false => (ids(&[2, 4, 6]), ids(&[3, 5, 7])),
    };
    expect(
        "SELECT id FROM e WHERE ts < '1680-01-01' ORDER BY id",
        &before,
    );
    expect(
        "SELECT id FROM e WHERE ts >= '2254-01-01' ORDER BY id",
        &after,
    );
    // The nanoseconds a strip row was written with are no longer its value
    expect(
        "SELECT id FROM e WHERE ts = '2262-04-11 23:47:16.854775807'",
        &[],
    );
    expect("SELECT id FROM e WHERE ts IS NULL", &ids(&[8]));
}

#[test]
fn an_older_database_reads_its_strip_times_as_whole_microseconds() {
    let mut wrong = Vec::new();
    for fixture in ["strips_sealed", "strips_logged"] {
        let (_dir, dsn) = copied(fixture);
        let db = Database::open(&dsn).unwrap_or_else(|e| panic!("{fixture}: {e}"));
        the_tables_read(&db, &format!("{fixture} opened"), false, &mut wrong);
        // The older rows seal, and far times are written beside them
        for sql in [
            "PRAGMA CHECKPOINT",
            "INSERT INTO e VALUES (9, '1453-05-29'), (10, '9999-12-31 23:59:59.999999')",
        ] {
            db.execute(sql, ())
                .unwrap_or_else(|e| panic!("{fixture}: {sql}: {e}"));
        }
        the_tables_read(&db, &format!("{fixture} written"), true, &mut wrong);
        db.execute("PRAGMA CHECKPOINT", ())
            .unwrap_or_else(|e| panic!("{fixture}: sealing the far rows: {e}"));
        the_tables_read(&db, &format!("{fixture} sealed"), true, &mut wrong);
        // A third volume takes e past the threshold, and the older rows are
        // written again beside the far ones
        for sql in ["UPDATE e SET ts = ts WHERE id = 9", "PRAGMA CHECKPOINT"] {
            db.execute(sql, ())
                .unwrap_or_else(|e| panic!("{fixture}: {sql}: {e}"));
        }
        assert_eq!(volumes_of_e(&db), [10], "{fixture}: e was not compacted");
        the_tables_read(&db, &format!("{fixture} compacted"), true, &mut wrong);
        db.close().unwrap();
        let db = Database::open(&dsn).unwrap_or_else(|e| panic!("{fixture} reopened: {e}"));
        the_tables_read(&db, &format!("{fixture} reopened"), true, &mut wrong);
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
