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
//! TIMESTAMP columns as nanoseconds since the epoch. This build changes no
//! value of it: a time it stores reads as it was written, from a volume and
//! from the log, and a time it does not store, one outside 1680-01-01 to
//! 2254-01-01 with digits below a microsecond, refuses the open before a
//! file is written. The fixtures and the releases that wrote them are in
//! tests/fixtures/timestamp_nanos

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

/// Every file under `dir` but the lock, with its bytes, in path order
fn files(dir: &Path) -> Vec<(std::path::PathBuf, Vec<u8>)> {
    let mut found = Vec::new();
    let mut pending = vec![dir.to_path_buf()];
    while let Some(next) = pending.pop() {
        for entry in std::fs::read_dir(next).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                pending.push(path);
            } else if path.file_name().is_some_and(|name| name != "db.lock") {
                found.push((path.clone(), std::fs::read(&path).unwrap()));
            }
        }
    }
    found.sort();
    found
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

fn lines(lines: &[&str]) -> Result<Vec<String>, String> {
    Ok(lines.iter().map(|line| line.to_string()).collect())
}

/// The row counts of table t's volumes
fn volumes_of_t(db: &Database) -> Vec<i64> {
    db.query("PRAGMA VOLUME_STATS", ())
        .unwrap()
        .map(|row| row.unwrap())
        .filter(|row| row.get::<String>(0).unwrap() == "t")
        .map(|row| row.get::<i64>(3).unwrap())
        .collect()
}

/// The whole_* fixtures' rows in time order, each with its id
const WHOLE: [(i64, &str); 7] = [
    (2, "1677-09-21T00:12:43.145225+00:00"),
    (4, "1678-06-01T12:00:00+00:00"),
    (6, "1679-12-31T23:59:59.999999+00:00"),
    (1, "2024-01-01T00:00:00.123456789+00:00"),
    (7, "2254-01-01T00:00:00+00:00"),
    (5, "2261-12-31T00:00:00+00:00"),
    (3, "2262-04-11T23:47:16.854775+00:00"),
];

/// Rows 9 and 10, written by this build before and after every older row
const FAR: [&str; 2] = [
    "1453-05-29T00:00:00+00:00",
    "9999-12-31T23:59:59.999999+00:00",
];

/// Checks table t of a whole_* fixture; `far` says it holds the `FAR` rows
fn the_older_rows_read(db: &Database, state: &str, far: bool, wrong: &mut Vec<String>) {
    let mut expect = |sql: &str, want: &[String]| {
        let got = rows(db, sql);
        if got.as_deref() != Ok(want) {
            wrong.push(format!("{state}: {sql} gave {got:?}, want {want:?}"));
        }
    };
    let mut all: Vec<String> = WHOLE.iter().map(|(id, at)| format!("{id} {at}")).collect();
    let mut ends = [WHOLE[0].1, WHOLE[WHOLE.len() - 1].1];
    if far {
        all.insert(0, format!("9 {}", FAR[0]));
        all.push(format!("10 {}", FAR[1]));
        ends = FAR;
    }
    expect(
        "SELECT id, ts FROM t WHERE ts IS NOT NULL ORDER BY ts",
        &all,
    );
    for (earlier, (id, at)) in WHOLE.iter().enumerate() {
        expect(
            &format!("SELECT id FROM t WHERE ts = '{at}'"),
            &[id.to_string()],
        );
        expect(
            &format!("SELECT COUNT(*) FROM t WHERE ts <= '{at}'"),
            &[(earlier + 1 + usize::from(far)).to_string()],
        );
    }
    expect(
        "SELECT MIN(ts), MAX(ts) FROM t",
        &[format!("{} {}", ends[0], ends[1])],
    );
    let mut distinct: Vec<String> = all
        .iter()
        .filter_map(|row| row.split_once(' '))
        .map(|(_, at)| at.to_string())
        .collect();
    distinct.push("NULL".into());
    expect("SELECT DISTINCT ts FROM t ORDER BY ts", &distinct);
    let ids = |ids: &[i64]| -> Vec<String> { ids.iter().map(i64::to_string).collect() };
    let (before, after) = match far {
        true => (ids(&[2, 4, 6, 9]), ids(&[3, 5, 7, 10])),
        false => (ids(&[2, 4, 6]), ids(&[3, 5, 7])),
    };
    expect(
        "SELECT id FROM t WHERE ts < '1680-01-01' ORDER BY id",
        &before,
    );
    expect(
        "SELECT id FROM t WHERE ts >= '2254-01-01' ORDER BY id",
        &after,
    );
    expect("SELECT id FROM t WHERE ts IS NULL", &ids(&[8]));
}

#[test]
fn an_older_databases_whole_microseconds_outside_the_window_read_as_written() {
    let mut wrong = Vec::new();
    for fixture in ["v051/whole_sealed", "v051/whole_logged"] {
        let (_dir, dsn) = copied(fixture);
        let db = Database::open(&dsn).unwrap_or_else(|e| panic!("{fixture}: {e}"));
        the_older_rows_read(&db, &format!("{fixture} opened"), false, &mut wrong);
        // The older rows seal, and far times are written beside them
        for sql in [
            "PRAGMA CHECKPOINT",
            "INSERT INTO t VALUES (9, '1453-05-29'), (10, '9999-12-31 23:59:59.999999')",
        ] {
            db.execute(sql, ())
                .unwrap_or_else(|e| panic!("{fixture}: {sql}: {e}"));
        }
        the_older_rows_read(&db, &format!("{fixture} written"), true, &mut wrong);
        db.execute("PRAGMA CHECKPOINT", ())
            .unwrap_or_else(|e| panic!("{fixture}: sealing the far rows: {e}"));
        the_older_rows_read(&db, &format!("{fixture} sealed"), true, &mut wrong);
        // A third volume takes t past the threshold, and the older rows are
        // written again beside the far ones
        for sql in ["UPDATE t SET ts = ts WHERE id = 9", "PRAGMA CHECKPOINT"] {
            db.execute(sql, ())
                .unwrap_or_else(|e| panic!("{fixture}: {sql}: {e}"));
        }
        assert_eq!(volumes_of_t(&db), [10], "{fixture}: t was not compacted");
        the_older_rows_read(&db, &format!("{fixture} compacted"), true, &mut wrong);
        db.close().unwrap();
        let db = Database::open(&dsn).unwrap_or_else(|e| panic!("{fixture} reopened: {e}"));
        the_older_rows_read(&db, &format!("{fixture} reopened"), true, &mut wrong);
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_time_this_build_does_not_store_refuses_the_open_with_every_file_kept() {
    for (fixture, row) in [
        ("v051/digits_sealed", "row 1"),
        ("v051/digits_logged", "row 1"),
        ("v051/default_digits", "row 1"),
        ("v051/leap_edge_logged", "row 1"),
        ("v042/v4_digits", "row 2"),
    ] {
        let (dir, dsn) = copied(fixture);
        let before = files(dir.path());
        let refused = Database::open(&dsn).map(|_| "opened");
        let said = refused.as_ref().err().map(|e| e.to_string());
        let said = said.as_deref().unwrap_or("opened");
        for part in [
            "table 't' cannot open",
            row,
            "column 'ts'",
            "below a microsecond",
            "UPDATE t SET ts = TIME_TRUNC('1us', ts)",
        ] {
            assert!(said.contains(part), "{fixture}: no {part:?} in {said}");
        }
        assert!(files(dir.path()) == before, "{fixture}: a file changed");
    }
}

#[test]
fn a_time_the_older_version_rounded_or_deleted_no_longer_refuses_the_open() {
    let rounded = [
        "1 2262-04-11T23:47:16.854775+00:00",
        "2 2024-01-01T00:00:00+00:00",
        "3 1677-09-21T00:12:43.145225+00:00",
    ];
    for (fixture, held) in [
        ("v051/digits_rounded", &rounded[..]),
        ("v051/digits_rounded_logged", &rounded),
        ("v051/digits_deleted", &rounded[1..2]),
    ] {
        let (_dir, dsn) = copied(fixture);
        for state in ["opened", "reopened"] {
            let db = Database::open(&dsn).unwrap_or_else(|e| panic!("{fixture} {state}: {e}"));
            assert_eq!(
                rows(&db, "SELECT id, ts FROM t ORDER BY id"),
                lines(held),
                "{fixture} {state}"
            );
            db.close().unwrap();
        }
    }
}

#[test]
fn a_default_an_older_build_gave_reads_the_same_from_the_schema_and_from_a_cell() {
    let (_dir, dsn) = copied("v051/default_whole");
    let db = Database::open(&dsn).unwrap();
    let mut held = vec![
        "1 2254-01-01T00:00:00.000001+00:00",
        "2 2254-01-01T00:00:00.000001+00:00",
    ];
    assert_eq!(rows(&db, "SELECT id, ts FROM t ORDER BY id"), lines(&held));
    assert_eq!(
        rows(
            &db,
            "SELECT id FROM t WHERE ts = '2254-01-01 00:00:00.000001' ORDER BY id"
        ),
        lines(&["1", "2"])
    );
    // Two more volumes take t past the threshold, and row 1's default is
    // written as a cell
    for sql in [
        "INSERT INTO t (id) VALUES (3)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO t VALUES (4, '2024-01-02')",
        "PRAGMA CHECKPOINT",
    ] {
        db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
    held.extend([
        "3 2254-01-01T00:00:00.000001+00:00",
        "4 2024-01-02T00:00:00+00:00",
    ]);
    assert_eq!(rows(&db, "SELECT id, ts FROM t ORDER BY id"), lines(&held));
    db.close().unwrap();
    let db = Database::open(&dsn).unwrap();
    assert_eq!(rows(&db, "SELECT id, ts FROM t ORDER BY id"), lines(&held));
}

#[test]
fn a_leap_second_an_older_build_logged_on_the_last_second_of_2253_is_stored_in_2254() {
    let (_dir, dsn) = copied("v051/leap_logged");
    for state in ["opened", "reopened"] {
        let db = Database::open(&dsn).unwrap_or_else(|e| panic!("{state}: {e}"));
        assert_eq!(
            rows(&db, "SELECT id, ts FROM t ORDER BY id"),
            lines(&[
                "1 2254-01-01T00:00:00.500+00:00",
                "2 2017-01-01T00:00:00.500+00:00",
            ]),
            "{state}"
        );
        db.close().unwrap();
    }
}

#[test]
fn a_v4_volume_reads_its_cells_as_nanoseconds_whatever_its_bounds_say() {
    let (_dir, dsn) = copied("v042/v4_whole");
    for state in ["opened", "reopened"] {
        let db = Database::open(&dsn).unwrap_or_else(|e| panic!("{state}: {e}"));
        assert_eq!(
            rows(&db, "SELECT id, ts FROM t WHERE id > 1 ORDER BY id"),
            lines(&[
                "2 1679-01-01T00:00:00+00:00",
                "3 2200-01-01T00:00:00+00:00",
                "4 1679-06-01T00:00:00+00:00",
            ]),
            "{state}"
        );
        // Two days of 1679 stay two groups: their words are not nanoseconds
        assert_eq!(
            rows(
                &db,
                "SELECT DATE_TRUNC('day', ts), COUNT(*) FROM t WHERE id > 1 \
                 GROUP BY DATE_TRUNC('day', ts) ORDER BY 1"
            ),
            lines(&[
                "1679-01-01T00:00:00+00:00 1",
                "1679-06-01T00:00:00+00:00 1",
                "2200-01-01T00:00:00+00:00 1",
            ]),
            "{state}"
        );
        db.close().unwrap();
    }
}

/// Row 1's k and whether it is held as a TEXT
fn first_k(db: &Database) -> (String, bool) {
    let mut found = db.query("SELECT k FROM t WHERE id = 1", ()).unwrap();
    let row = found.next().unwrap().unwrap();
    match row.get_value(0) {
        Some(Value::Text(text)) => (text.to_string(), true),
        Some(Value::Timestamp(ts)) => (ts.to_rfc3339(), false),
        other => panic!("row 1 holds {other:?}"),
    }
}

#[test]
fn a_type_change_an_older_build_left_unwritten_changes_no_value_either() {
    // To TEXT: the text of every digit the volume holds
    let (_dir, dsn) = copied("v042/v4_timestamp_now_text");
    let text = ("2254-01-01T00:00:00.000000001+00:00".to_string(), true);
    for state in ["opened", "reopened"] {
        let db = Database::open(&dsn).unwrap_or_else(|e| panic!("{state}: {e}"));
        assert_eq!(first_k(&db), text, "{state}");
        db.close().unwrap();
    }

    // To TIMESTAMP: the text is a time this build does not store
    let (dir, dsn) = copied("v042/v4_text_now_timestamp");
    let before = files(dir.path());
    let refused = Database::open(&dsn).map(|_| "opened");
    assert!(
        matches!(&refused, Err(e) if e.to_string().contains("table 't' cannot open")
            && e.to_string().contains("below a microsecond")
            && e.to_string().ends_with("as in ALTER TABLE t MODIFY COLUMN k TEXT")),
        "{refused:?}"
    );
    assert!(files(dir.path()) == before, "a file changed");

    // What the refusal names, done by the version that wrote the rows, opens
    let (_dir, dsn) = copied("v042/v4_text_changed_back");
    let db = Database::open(&dsn).unwrap();
    let texts = lines(&["1 2254-01-01 00:00:00.000000001", "2 2024-01-01"]);
    assert_eq!(rows(&db, "SELECT id, k FROM t ORDER BY id"), texts);
    db.close().unwrap();
    let (_dir, dsn) = copied("v042/v4_text_row_deleted");
    let db = Database::open(&dsn).unwrap();
    let left = lines(&["2 2024-01-01T00:00:00+00:00"]);
    assert_eq!(rows(&db, "SELECT id, k FROM t ORDER BY id"), left);
    db.close().unwrap();

    // Both in one database: neither table is rewritten before the refusal
    let (dir, dsn) = copied("v042/v4_two_tables");
    let before = files(dir.path());
    let refused = Database::open(&dsn).map(|_| "opened");
    assert!(
        matches!(&refused, Err(e) if e.to_string().contains("table 'b' cannot open")),
        "{refused:?}"
    );
    assert!(files(dir.path()) == before, "a file of two tables changed");
}

#[test]
fn no_side_file_is_built_beside_a_volume_in_the_older_form() {
    use stoolap::storage::volume::io::read_volume_from_disk;
    let (dir, dsn) = copied("v051/whole_sealed");
    let db = Database::open(&dsn).unwrap();
    db.execute("PRAGMA INDEX_BACKFILL", ()).unwrap();
    assert_eq!(
        rows(&db, "SELECT id FROM t WHERE ts = '2261-12-31'"),
        lines(&["5"])
    );
    let table_dir =
        stoolap::storage::volume::manifest::table_dir_named(&dir.path().join("volumes"), "t")
            .unwrap();
    let names: Vec<String> = std::fs::read_dir(&table_dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    let mut older = 0;
    for name in names.iter().filter(|name| name.ends_with(".vol")) {
        let volume = read_volume_from_disk(&table_dir.join(name)).unwrap();
        if !volume.meta.legacy_timestamps.is_empty() {
            older += 1;
            // A side file is named after its volume, with or without a generation
            let stem = name.trim_end_matches("vol");
            let sides: Vec<&String> = names
                .iter()
                .filter(|side| side.starts_with(stem) && side.ends_with(".sidx"))
                .collect();
            assert!(sides.is_empty(), "{sides:?} hold keys in another form");
        }
    }
    assert_eq!(
        older, 1,
        "the fixture's volume is no longer in the older form"
    );
}

#[test]
fn a_backup_with_a_time_this_build_does_not_store_is_refused_before_the_live_rows_go() {
    for (fixture, mend) in [
        (
            "v051/backup_digits",
            "UPDATE t SET ts = TIME_TRUNC('1us', ts)",
        ),
        (
            "v042/backup_text_now_timestamp",
            "ALTER TABLE t MODIFY COLUMN k TEXT",
        ),
        (
            "v042/backup_wrapped_vol",
            "UPDATE t SET ts = TIME_TRUNC('1us', ts)",
        ),
    ] {
        let (_dir, dsn) = copied(fixture);
        let db = Database::open(&dsn).unwrap_or_else(|e| panic!("{fixture}: {e}"));
        db.execute("INSERT INTO t VALUES (10, '2024-07-01')", ())
            .unwrap();
        let restored = db.execute("PRAGMA RESTORE", ());
        let live = lines(&["9", "10"]);
        assert_eq!(rows(&db, "SELECT id FROM t ORDER BY id"), live, "{fixture}");
        db.close().unwrap();
        let db = Database::open(&dsn).unwrap_or_else(|e| panic!("{fixture} reopened: {e}"));
        assert_eq!(
            rows(&db, "SELECT id FROM t ORDER BY id"),
            live,
            "{fixture} reopened"
        );
        assert!(
            matches!(&restored, Err(e) if e.to_string().contains("row 1")
                && e.to_string().contains("earlier version")
                && e.to_string().contains(mend)),
            "{fixture}: {restored:?}"
        );
    }

    // A backup of times it stores is restored as written
    let (_dir, dsn) = copied("v051/backup_whole");
    let db = Database::open(&dsn).unwrap();
    db.execute("PRAGMA RESTORE", ()).unwrap();
    let mut wrong = Vec::new();
    the_older_rows_read(&db, "restored", false, &mut wrong);
    db.close().unwrap();
    let db = Database::open(&dsn).unwrap();
    the_older_rows_read(&db, "restored and reopened", false, &mut wrong);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
