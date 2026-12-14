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
//! 2254-01-01 with digits below a microsecond, refuses the open or the
//! restore before table data is written. The fixtures and the releases that
//! wrote them are in tests/fixtures/timestamp_nanos

use std::path::Path;

use stoolap::core::Value;
use stoolap::Database;

/// Writes below `to` the files of directory `dir` of the ustar `archive`
fn unpack(archive: &[u8], dir: &str, to: &Path) {
    let mut at = 0;
    while at + 512 <= archive.len() && archive[at] != 0 {
        let header = &archive[at..at + 512];
        let field = |from: usize, len: usize| {
            let bytes = &header[from..from + len];
            let end = bytes.iter().position(|&b| b == 0).unwrap_or(len);
            std::str::from_utf8(&bytes[..end])
                .unwrap()
                .trim()
                .to_string()
        };
        let name = field(0, 100);
        let size = usize::from_str_radix(&field(124, 12), 8).unwrap();
        let body = at + 512;
        let inside = name.strip_prefix("./").and_then(|n| n.strip_prefix(dir));
        if let Some(path) = inside.and_then(|n| n.strip_prefix('/')) {
            let target = to.join(path.trim_end_matches('/'));
            match header[156] {
                b'5' => std::fs::create_dir_all(&target).unwrap(),
                _ => {
                    std::fs::create_dir_all(target.parent().unwrap()).unwrap();
                    std::fs::write(&target, &archive[body..body + size]).unwrap();
                }
            }
        }
        at = body + size.div_ceil(512) * 512;
    }
}

/// A copy of the fixture `name`, `<release>/<database>`, in a directory of
/// its own, and its DSN
fn copied(name: &str) -> (tempfile::TempDir, String) {
    let (release, database) = name.split_once('/').unwrap();
    let archive = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/timestamp_nanos")
        .join(format!("{release}.tar"));
    let dir = tempfile::tempdir().unwrap();
    unpack(&std::fs::read(archive).unwrap(), database, dir.path());
    assert!(
        dir.path().read_dir().unwrap().next().is_some(),
        "{name} is not in its archive"
    );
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
        // written again beside the far ones. Row 9 is changed and changed
        // back: an UPDATE that leaves it as it is writes nothing
        for sql in [
            "UPDATE t SET ts = '1453-05-30' WHERE id = 9",
            "UPDATE t SET ts = '1453-05-29' WHERE id = 9",
            "PRAGMA CHECKPOINT",
        ] {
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

/// Where an older build's row comes into this build
#[derive(Clone, Copy, PartialEq, Debug)]
enum Entrance {
    Volume,
    Log,
    /// A snapshot an older build kept the table in, not a backup
    Snapshot,
    Backup,
    /// The volume file beside a backup's snapshot
    BackupVolume,
}

/// What the row holds for its TIMESTAMP column
#[derive(Clone, Copy, PartialEq, Debug)]
enum Cell {
    Own,
    /// A value of another type, from before a type change
    Cast,
    /// Nothing, the row being older than the column and its default
    Absent,
    Null,
}

/// What the older build did with the row afterwards
#[derive(Clone, Copy, PartialEq, Debug)]
enum Later {
    Kept,
    Deleted,
    Updated,
}

enum Outcome {
    /// Refused at this row, with this statement as the advice
    Refused(&'static str, &'static str),
    /// Table t reads these rows, ordered by id
    Reads(&'static [&'static str]),
}

struct Case {
    fixture: &'static str,
    entrance: Entrance,
    cell: Cell,
    later: Later,
    outcome: Outcome,
}

const ROUND: &str = "give the row a value of its own for the column: what that version reads";
const BACK: &str = "ALTER TABLE t MODIFY COLUMN k TEXT";
const WHOLE_ROWS: &[&str] = &[
    "1 2024-01-01T00:00:00.123456789+00:00",
    "2 1677-09-21T00:12:43.145225+00:00",
    "3 2262-04-11T23:47:16.854775+00:00",
    "4 1678-06-01T12:00:00+00:00",
    "5 2261-12-31T00:00:00+00:00",
    "6 1679-12-31T23:59:59.999999+00:00",
    "7 2254-01-01T00:00:00+00:00",
    "8 NULL",
];
const ROUNDED: &[&str] = &[
    "1 2262-04-11T23:47:16.854775+00:00",
    "2 2024-01-01T00:00:00+00:00",
    "3 1677-09-21T00:12:43.145225+00:00",
];
const ABSENT_WHOLE: &[&str] = &[
    "1 before the column 2300-01-01T00:00:00+00:00",
    "2 a NULL of its own NULL",
];

const CASES: &[Case] = &[
    Case {
        fixture: "v051/digits_sealed",
        entrance: Entrance::Volume,
        cell: Cell::Own,
        later: Later::Kept,
        outcome: Outcome::Refused("row 1", ROUND),
    },
    Case {
        fixture: "v042/v4_digits",
        entrance: Entrance::Volume,
        cell: Cell::Own,
        later: Later::Kept,
        outcome: Outcome::Refused("row 2", ROUND),
    },
    Case {
        fixture: "v051/whole_sealed",
        entrance: Entrance::Volume,
        cell: Cell::Own,
        later: Later::Kept,
        outcome: Outcome::Reads(WHOLE_ROWS),
    },
    Case {
        fixture: "v051/whole_sealed",
        entrance: Entrance::Volume,
        cell: Cell::Null,
        later: Later::Kept,
        outcome: Outcome::Reads(WHOLE_ROWS),
    },
    Case {
        fixture: "v051/digits_deleted",
        entrance: Entrance::Volume,
        cell: Cell::Own,
        later: Later::Deleted,
        outcome: Outcome::Reads(&["2 2024-01-01T00:00:00+00:00"]),
    },
    Case {
        fixture: "v051/digits_deleted_logged",
        entrance: Entrance::Volume,
        cell: Cell::Own,
        later: Later::Deleted,
        outcome: Outcome::Reads(&["2 2024-01-01T00:00:00+00:00"]),
    },
    Case {
        fixture: "v051/digits_rounded",
        entrance: Entrance::Volume,
        cell: Cell::Own,
        later: Later::Updated,
        outcome: Outcome::Reads(ROUNDED),
    },
    Case {
        fixture: "v051/digits_rounded_logged",
        entrance: Entrance::Volume,
        cell: Cell::Own,
        later: Later::Updated,
        outcome: Outcome::Reads(ROUNDED),
    },
    Case {
        fixture: "v042/v4_text_now_timestamp",
        entrance: Entrance::Volume,
        cell: Cell::Cast,
        later: Later::Kept,
        outcome: Outcome::Refused("row 1", BACK),
    },
    Case {
        fixture: "v042/v4_text_row_deleted",
        entrance: Entrance::Volume,
        cell: Cell::Cast,
        later: Later::Deleted,
        outcome: Outcome::Reads(&["2 2024-01-01T00:00:00+00:00"]),
    },
    Case {
        fixture: "v042/v4_text_changed_back",
        entrance: Entrance::Volume,
        cell: Cell::Cast,
        later: Later::Updated,
        outcome: Outcome::Reads(&["1 2254-01-01 00:00:00.000000001", "2 2024-01-01"]),
    },
    Case {
        fixture: "v051/default_digits",
        entrance: Entrance::Volume,
        cell: Cell::Absent,
        later: Later::Kept,
        outcome: Outcome::Refused("row 1", ROUND),
    },
    Case {
        fixture: "v051/default_whole",
        entrance: Entrance::Volume,
        cell: Cell::Absent,
        later: Later::Kept,
        outcome: Outcome::Reads(&[
            "1 2254-01-01T00:00:00.000001+00:00",
            "2 2254-01-01T00:00:00.000001+00:00",
        ]),
    },
    Case {
        fixture: "v042/v4_default_hidden",
        entrance: Entrance::Volume,
        cell: Cell::Absent,
        later: Later::Updated,
        outcome: Outcome::Reads(&["1 before the column 2024-01-01T00:00:00+00:00"]),
    },
    Case {
        fixture: "v042/v4_default_hidden_apart",
        entrance: Entrance::Volume,
        cell: Cell::Absent,
        later: Later::Updated,
        outcome: Outcome::Reads(&[
            "1 before the column 2024-01-01T00:00:00+00:00",
            "2 b 2024-01-02T00:00:00+00:00",
            "3 c 2024-01-03T00:00:00+00:00",
            "4 d 2024-01-04T00:00:00+00:00",
            "5 e 2024-01-05T00:00:00+00:00",
        ]),
    },
    Case {
        fixture: "v042/v4_default_deleted_logged",
        entrance: Entrance::Volume,
        cell: Cell::Absent,
        later: Later::Deleted,
        outcome: Outcome::Reads(&["2 2 2024-01-01T00:00:00+00:00"]),
    },
    Case {
        fixture: "v051/digits_logged",
        entrance: Entrance::Log,
        cell: Cell::Own,
        later: Later::Kept,
        outcome: Outcome::Refused("row 1", ROUND),
    },
    Case {
        fixture: "v051/leap_edge_logged",
        entrance: Entrance::Log,
        cell: Cell::Own,
        later: Later::Kept,
        outcome: Outcome::Refused("row 1", ROUND),
    },
    Case {
        fixture: "v051/whole_logged",
        entrance: Entrance::Log,
        cell: Cell::Own,
        later: Later::Kept,
        outcome: Outcome::Reads(WHOLE_ROWS),
    },
    Case {
        fixture: "v051/whole_logged",
        entrance: Entrance::Log,
        cell: Cell::Null,
        later: Later::Kept,
        outcome: Outcome::Reads(WHOLE_ROWS),
    },
    Case {
        fixture: "v051/leap_logged",
        entrance: Entrance::Log,
        cell: Cell::Own,
        later: Later::Kept,
        outcome: Outcome::Reads(&[
            "1 2254-01-01T00:00:00.500+00:00",
            "2 2017-01-01T00:00:00.500+00:00",
        ]),
    },
    Case {
        fixture: "v040/absent_digits_logged",
        entrance: Entrance::Log,
        cell: Cell::Absent,
        later: Later::Kept,
        outcome: Outcome::Refused("row 1", ROUND),
    },
    Case {
        fixture: "v040/absent_whole_logged",
        entrance: Entrance::Log,
        cell: Cell::Absent,
        later: Later::Kept,
        outcome: Outcome::Reads(ABSENT_WHOLE),
    },
    Case {
        fixture: "v051/backup_digits",
        entrance: Entrance::Backup,
        cell: Cell::Own,
        later: Later::Kept,
        outcome: Outcome::Refused("row 1", ROUND),
    },
    Case {
        fixture: "v051/backup_whole",
        entrance: Entrance::Backup,
        cell: Cell::Own,
        later: Later::Kept,
        outcome: Outcome::Reads(WHOLE_ROWS),
    },
    Case {
        fixture: "v051/backup_whole",
        entrance: Entrance::Backup,
        cell: Cell::Null,
        later: Later::Kept,
        outcome: Outcome::Reads(WHOLE_ROWS),
    },
    Case {
        fixture: "v042/backup_text_now_timestamp",
        entrance: Entrance::Backup,
        cell: Cell::Cast,
        later: Later::Kept,
        outcome: Outcome::Refused("row 1", BACK),
    },
    Case {
        fixture: "v035/digits_snapshot",
        entrance: Entrance::Snapshot,
        cell: Cell::Own,
        later: Later::Kept,
        outcome: Outcome::Refused("row 1", ROUND),
    },
    Case {
        fixture: "v040/backup_absent_digits",
        entrance: Entrance::Backup,
        cell: Cell::Absent,
        later: Later::Kept,
        outcome: Outcome::Refused("row 1", ROUND),
    },
    Case {
        fixture: "v040/backup_absent_spaced",
        entrance: Entrance::Backup,
        cell: Cell::Absent,
        later: Later::Kept,
        outcome: Outcome::Refused("row 1", ROUND),
    },
    Case {
        fixture: "v040/backup_absent_whole",
        entrance: Entrance::Backup,
        cell: Cell::Absent,
        later: Later::Kept,
        outcome: Outcome::Reads(ABSENT_WHOLE),
    },
    Case {
        fixture: "v042/backup_wrapped_vol",
        entrance: Entrance::BackupVolume,
        cell: Cell::Own,
        later: Later::Kept,
        outcome: Outcome::Refused("row 1", ROUND),
    },
];

/// Each place an older build's row can come in by and the row as it is
/// there, which `CASES` must cover. A backup above 16 MiB without a volume
/// file beside it is converted to one, tested in the engine's unit tests
const COVERED: &[(Entrance, Cell, Later)] = &[
    (Entrance::Volume, Cell::Own, Later::Kept),
    (Entrance::Volume, Cell::Own, Later::Deleted),
    (Entrance::Volume, Cell::Own, Later::Updated),
    (Entrance::Volume, Cell::Cast, Later::Kept),
    (Entrance::Volume, Cell::Cast, Later::Deleted),
    (Entrance::Volume, Cell::Cast, Later::Updated),
    (Entrance::Volume, Cell::Absent, Later::Kept),
    (Entrance::Volume, Cell::Absent, Later::Deleted),
    (Entrance::Volume, Cell::Absent, Later::Updated),
    (Entrance::Volume, Cell::Null, Later::Kept),
    (Entrance::Log, Cell::Own, Later::Kept),
    (Entrance::Log, Cell::Absent, Later::Kept),
    (Entrance::Log, Cell::Null, Later::Kept),
    (Entrance::Backup, Cell::Own, Later::Kept),
    (Entrance::Backup, Cell::Cast, Later::Kept),
    (Entrance::Backup, Cell::Absent, Later::Kept),
    (Entrance::Backup, Cell::Null, Later::Kept),
    (Entrance::BackupVolume, Cell::Own, Later::Kept),
    (Entrance::Snapshot, Cell::Own, Later::Kept),
];

/// What opening `case`'s fixture, or restoring its backup, did otherwise
/// than `case` says
fn deviation(case: &Case) -> Option<String> {
    let all = "SELECT * FROM t ORDER BY id";
    let (dir, dsn) = copied(case.fixture);
    let before = files(dir.path());
    let restore = matches!(case.entrance, Entrance::Backup | Entrance::BackupVolume);
    let db = Database::open(&dsn);
    let tried = match (&db, restore) {
        (Ok(db), true) => db.execute("PRAGMA RESTORE", ()).map(|_| ()),
        (Ok(_), false) => Ok(()),
        (Err(e), _) => Err(e.clone()),
    };
    let reads = |db: &Database| rows(db, all);
    match (&case.outcome, tried) {
        (Outcome::Refused(row, mend), Err(e)) => {
            let said = e.to_string();
            let parts = match restore {
                true => [*row, "the backup was taken from", mend, "take a new backup"],
                false => [*row, "table 't' cannot open", mend, "below a microsecond"],
            };
            if let Some(part) = parts.iter().find(|part| !said.contains(*part)) {
                return Some(format!("no {part:?} in {said}"));
            }
            // A refused restore keeps row 9, which the backup does not hold
            if restore {
                let db = db.unwrap();
                let kept = lines(&["9"]);
                let ids = rows(&db, "SELECT id FROM t ORDER BY id");
                db.close().unwrap();
                let db = Database::open(&dsn).unwrap();
                let reopened = rows(&db, "SELECT id FROM t ORDER BY id");
                return (ids != kept || reopened != kept)
                    .then(|| format!("rows {ids:?}, reopened {reopened:?}"));
            }
            (files(dir.path()) != before).then(|| "a file changed".to_string())
        }
        (Outcome::Reads(want), Ok(())) => {
            let db = db.unwrap();
            let read = reads(&db);
            let sealed = db.execute("PRAGMA CHECKPOINT", ()).map(|_| ());
            db.close().unwrap();
            let reopened = Database::open(&dsn).map_err(|e| e.to_string());
            let reread = reopened.and_then(|db| reads(&db));
            let want = lines(want);
            (read != want || sealed.is_err() || reread != want).then(|| {
                format!("read {read:?}, checkpoint {sealed:?}, reopened {reread:?}, want {want:?}")
            })
        }
        (_, tried) => Some(format!("gave {tried:?}")),
    }
}

#[test]
fn every_row_an_older_build_left_opens_or_is_refused_as_recorded() {
    for &(entrance, cell, later) in COVERED {
        let covered = CASES
            .iter()
            .any(|c| (c.entrance, c.cell, c.later) == (entrance, cell, later));
        assert!(covered, "no case of {entrance:?} {cell:?} {later:?}");
    }
    let wrong: Vec<String> = CASES
        .iter()
        .filter_map(|case| {
            let place = (case.entrance, case.cell, case.later);
            deviation(case).map(|why| format!("{} {place:?}: {why}", case.fixture))
        })
        .collect();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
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

#[test]
fn a_v4_bound_an_older_build_wrapped_still_takes_in_the_row_it_bounds() {
    let (_dir, dsn) = copied("v042/v4_wrapped_bound");
    for state in ["opened", "reopened"] {
        let db = Database::open(&dsn).unwrap_or_else(|e| panic!("{state}: {e}"));
        assert_eq!(
            rows(
                &db,
                "SELECT id FROM t WHERE ts >= '2255-06-13 00:25:26.290448384'"
            ),
            lines(&["2"]),
            "{state}"
        );
        db.close().unwrap();
    }
}

#[test]
fn a_default_no_row_reads_is_dropped_whatever_its_time() {
    let (_dir, dsn) = copied("v051/default_unused");
    let db = Database::open(&dsn).unwrap();
    for sql in [
        "ALTER TABLE t ALTER COLUMN ts DROP DEFAULT",
        "INSERT INTO t (id) VALUES (2)",
    ] {
        db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
    let held = lines(&["1 2024-01-01T00:00:00+00:00", "2 NULL"]);
    assert_eq!(rows(&db, "SELECT id, ts FROM t ORDER BY id"), held);
    db.close().unwrap();
    let db = Database::open(&dsn).unwrap();
    assert_eq!(rows(&db, "SELECT id, ts FROM t ORDER BY id"), held);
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
fn a_backup_of_times_this_build_stores_reads_as_written_once_restored() {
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

#[test]
fn an_older_volume_with_a_time_no_table_stores_is_not_written_again_rounded() {
    use stoolap::storage::volume::io::{
        read_volume_from_disk, write_volume_to_disk, write_volume_to_disk_v4,
    };
    let (dir, _dsn) = copied("v042/v4_digits");
    let table_dir =
        stoolap::storage::volume::manifest::table_dir_named(&dir.path().join("volumes"), "t")
            .unwrap();
    let file = std::fs::read_dir(&table_dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .find(|path| path.extension().is_some_and(|e| e == "vol"))
        .unwrap();
    let volume = read_volume_from_disk(&file).unwrap();
    let out = tempfile::tempdir().unwrap();
    let v5 = write_volume_to_disk(out.path(), "t", 1, &volume).map(|_| ());
    assert!(
        matches!(&v5, Err(e) if e.to_string().contains("row 2")
            && e.to_string().contains("an earlier version stored")),
        "{v5:?}"
    );
    let v4 = write_volume_to_disk_v4(out.path(), "t", 2, &volume).map(|_| ());
    assert!(v4.is_err(), "{v4:?}");
}

#[test]
fn a_compaction_writes_no_null_for_a_time_it_cannot_store() {
    let (_dir, dsn) = copied("v040/renamed_once");
    let db = Database::open(&dsn).unwrap();
    assert_eq!(
        rows(&db, "SELECT id, b FROM t"),
        lines(&["1 2024-01-01T00:00:00+00:00"])
    );
    db.execute("ALTER TABLE t RENAME COLUMN b TO c", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (2, '2024-02-02')", ())
        .unwrap();
    let compacted = db.execute("PRAGMA CHECKPOINT", ()).map(|_| ());
    assert!(compacted.is_ok(), "{compacted:?}");
    assert_eq!(
        rows(&db, "SELECT id FROM t WHERE c IS NULL"),
        lines(&[]),
        "the compaction wrote a value in place of the row's own time"
    );
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_second_rename_after_the_open_keeps_the_row_s_time_and_its_compaction_publishes() {
    use std::{cell::Cell, rc::Rc};
    use stoolap::test_failpoints as fp;
    let (_dir, dsn) = copied("v040/renamed_once");
    let db = Database::open(&dsn).unwrap();
    db.execute("ALTER TABLE t RENAME COLUMN b TO c", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (2, '2024-02-02')", ())
        .unwrap();
    let (read, published) = (Rc::new(Cell::new(false)), Rc::new(Cell::new(false)));
    let (r, p) = (Rc::clone(&read), Rc::clone(&published));
    fp::after_compaction_dedup(move |_| r.set(true));
    fp::after_compaction_published(move || p.set(true));
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    assert_eq!(
        (read.get(), published.get()),
        (true, true),
        "(batch read, compaction published): the row holds its own time, not the DEFAULT"
    );
    assert_eq!(
        rows(&db, "SELECT id FROM t WHERE c = '2024-01-01' ORDER BY id"),
        lines(&["1"])
    );
    assert_eq!(
        rows(&db, "SELECT id FROM t ORDER BY id"),
        lines(&["1", "2"])
    );
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_batch_whose_time_no_table_stores_is_read_is_left_until_a_delete_applies() {
    use std::{cell::Cell, rc::Rc};
    use stoolap::test_failpoints as fp;
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!(
        "file://{}/db?checkpoint_interval=3600&compact_threshold=2",
        dir.path().display()
    );
    let db = Database::open(&dsn).unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, note TEXT)",
        "INSERT INTO t VALUES (1, 'a')",
        "PRAGMA CHECKPOINT",
        "ALTER TABLE t ADD COLUMN ts TIMESTAMP DEFAULT '2024-01-01'",
        "INSERT INTO t VALUES (2, 'b', '2024-02-02')",
        "PRAGMA CHECKPOINT",
        "INSERT INTO t VALUES (3, 'c', '2024-03-03')",
    ] {
        db.execute(sql, ()).unwrap();
    }
    fp::treat_default_time_as_unstored(&[1]);
    let checkpoint = || {
        let (read, published) = (Rc::new(Cell::new(false)), Rc::new(Cell::new(false)));
        let (r, p) = (Rc::clone(&read), Rc::clone(&published));
        fp::after_compaction_dedup(move |_| r.set(true));
        fp::after_compaction_published(move || p.set(true));
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        (read.get(), published.get())
    };
    let mut seen = vec![checkpoint(), checkpoint()];
    let reader = db.clone();
    reader
        .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
        .unwrap();
    let _: i64 = reader.query_one("SELECT COUNT(*) FROM t", ()).unwrap();
    db.execute("DELETE FROM t WHERE id = 1", ()).unwrap();
    seen.push(checkpoint());
    reader.execute("COMMIT", ()).unwrap();
    seen.push(checkpoint());
    fp::treat_default_time_as_unstored(&[]);
    assert_eq!(
        seen,
        [(true, false), (true, false), (true, false), (true, true)],
        "(batch read, compaction published) at each checkpoint"
    );
    assert_eq!(
        rows(&db, "SELECT id FROM t ORDER BY id"),
        lines(&["2", "3"])
    );
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_volume_whose_time_no_table_stores_a_newer_copy_hides_converts_at_once() {
    use std::{cell::Cell, rc::Rc};
    use stoolap::test_failpoints as fp;
    let (dir, dsn) = copied("v042/v4_default_hidden_second");
    let db = Database::open(&format!("{dsn}&target_volume_rows=65536")).unwrap();
    let v4_files = || {
        let table_dir =
            stoolap::storage::volume::manifest::table_dir_named(&dir.path().join("volumes"), "t")
                .unwrap();
        std::fs::read_dir(table_dir)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.extension().is_some_and(|e| e == "vol"))
            .filter(|path| std::fs::read(path).unwrap().starts_with(b"STV4"))
            .count()
    };
    assert_eq!(v4_files(), 2, "the fixture's two older volumes");
    let mut seen = Vec::new();
    for _ in 0..4 {
        let (read, published) = (Rc::new(Cell::new(false)), Rc::new(Cell::new(false)));
        let (r, p) = (Rc::clone(&read), Rc::clone(&published));
        fp::after_compaction_dedup(move |_| r.set(true));
        fp::after_compaction_published(move || p.set(true));
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        seen.push((read.get(), published.get()));
    }
    assert_eq!(
        seen,
        [(true, true), (true, true), (false, false), (false, false)],
        "(batch read, compaction published) at each checkpoint"
    );
    assert_eq!(
        v4_files(),
        0,
        "an older volume is left in its format with no write to the table"
    );
    assert_eq!(
        rows(&db, "SELECT COUNT(*), MIN(ts) FROM t"),
        lines(&["65541 2024-01-01T00:00:00+00:00"])
    );
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_truncate_while_a_hidden_time_no_table_stores_is_rewritten_leaves_the_table_empty() {
    use std::{cell::Cell, rc::Rc};
    use stoolap::test_failpoints as fp;
    let (_dir, dsn) = copied("v042/v4_default_hidden_second");
    let dsn = format!("{dsn}&target_volume_rows=65536");
    let db = Database::open(&dsn).unwrap();
    let (other, ran, published) = (
        db.clone(),
        Rc::new(Cell::new(false)),
        Rc::new(Cell::new(false)),
    );
    let (r, p) = (Rc::clone(&ran), Rc::clone(&published));
    fp::after_compaction_outputs_built(move || {
        std::thread::spawn(move || other.execute("TRUNCATE TABLE t", ()).unwrap())
            .join()
            .unwrap();
        r.set(true);
    });
    fp::after_compaction_published(move || p.set(true));
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    fp::after_compaction_outputs_built(|| {});
    fp::after_compaction_published(|| {});
    assert_eq!(
        (ran.get(), published.get()),
        (true, false),
        "(outputs built, published)"
    );
    assert_eq!(rows(&db, "SELECT COUNT(*) FROM t"), lines(&["0"]));
    db.close().unwrap();
    let db = Database::open(&dsn).unwrap();
    assert_eq!(
        rows(&db, "SELECT COUNT(*) FROM t"),
        lines(&["0"]),
        "reopened"
    );
}

#[test]
fn a_checkpoint_that_publishes_nothing_keeps_its_table_history() {
    let (_dir, dsn) = copied("v040/renamed_once");
    let db = Database::open(&dsn).unwrap();
    for sql in [
        "ALTER TABLE t RENAME COLUMN b TO c",
        "INSERT INTO t VALUES (2, '2024-02-02')",
        "PRAGMA CHECKPOINT",
        "CREATE TABLE u (id INTEGER PRIMARY KEY)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let mut tx = db.begin().unwrap();
    let a = tx.id();
    tx.execute("INSERT INTO u VALUES (1)", ()).unwrap();
    tx.commit().unwrap();
    db.execute("INSERT INTO u VALUES (2)", ()).unwrap();
    let sql = format!("SELECT id FROM t AS OF TRANSACTION {a} ORDER BY id");
    assert_eq!(rows(&db, &sql), lines(&["1", "2"]));
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    assert_eq!(
        rows(&db, &sql),
        lines(&["1", "2"]),
        "a checkpoint that left the table as it was dropped its history"
    );
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_volume_batched_with_a_hidden_time_no_table_stores_is_rewritten_with_it() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!(
        "file://{}/db?checkpoint_interval=3600&compact_threshold=1000",
        dir.path().display()
    );
    let db = Database::open(&dsn).unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, note TEXT)",
        "INSERT INTO t VALUES (1, 'a'), (2, 'b'), (3, 'c')",
        "PRAGMA CHECKPOINT",
        "ALTER TABLE t ADD COLUMN ts TIMESTAMP DEFAULT '2024-01-01'",
        "INSERT INTO t VALUES (11, 'k', '2024-02-01'), (12, 'l', '2024-02-01'), \
         (13, 'm', '2024-02-01')",
        "PRAGMA CHECKPOINT",
        "UPDATE t SET note = 'z' WHERE id = 1",
        "INSERT INTO t SELECT value, 'n', '2024-03-01' FROM generate_series(100, 2099)",
        "PRAGMA CHECKPOINT",
        "DELETE FROM t WHERE id IN (2, 12)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let volume_ids = || {
        let mut ids: Vec<i64> = db
            .query("PRAGMA VOLUME_STATS", ())
            .unwrap()
            .map(|row| row.unwrap().get::<i64>(1).unwrap())
            .collect();
        ids.sort_unstable();
        ids
    };
    let before = volume_ids();
    stoolap::test_failpoints::treat_default_time_as_unstored(&[1]);
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    stoolap::test_failpoints::treat_default_time_as_unstored(&[]);
    let after = volume_ids();
    assert!(
        !after.contains(&before[0]) && !after.contains(&before[1]),
        "the volumes of rows 1 to 3 and 11 to 13 were not rewritten: {before:?} then {after:?}"
    );
    assert!(
        after.contains(&before[2]),
        "the volume of row 1's newer copy joined the batch: {before:?} then {after:?}"
    );
    assert_eq!(
        rows(&db, "SELECT id, note, ts FROM t WHERE id < 100 ORDER BY id"),
        lines(&[
            "1 z 2024-01-01T00:00:00+00:00",
            "3 c 2024-01-01T00:00:00+00:00",
            "11 k 2024-02-01T00:00:00+00:00",
            "13 m 2024-02-01T00:00:00+00:00",
        ])
    );
}

#[cfg(feature = "test-failpoints")]
#[test]
fn an_output_with_a_key_written_null_is_put_in_the_key_order_again() {
    use stoolap::storage::volume::io::read_volume_from_disk;
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!(
        "file://{}/db?checkpoint_interval=3600&compact_threshold=1000",
        dir.path().display()
    );
    let db = Database::open(&dsn).unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, note TEXT)",
        "INSERT INTO t VALUES (1, 'a'), (2, 'b'), (3, 'c')",
        "PRAGMA CHECKPOINT",
        "ALTER TABLE t ADD COLUMN ts TIMESTAMP DEFAULT '2024-01-01'",
        "INSERT INTO t VALUES (11, 'k', '2023-12-01'), (12, 'l', '2023-12-01'), \
         (13, 'm', '2023-12-01')",
        "PRAGMA CHECKPOINT",
        "UPDATE t SET note = 'z' WHERE id = 1",
        "INSERT INTO t SELECT value, 'n', '2024-03-01' FROM generate_series(100, 2099)",
        "PRAGMA CHECKPOINT",
        "DELETE FROM t WHERE id IN (2, 12)",
        "ALTER TABLE t CLUSTER BY (ts)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    stoolap::test_failpoints::treat_default_time_as_unstored(&[1]);
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    stoolap::test_failpoints::treat_default_time_as_unstored(&[]);
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let table_dir =
        stoolap::storage::volume::manifest::table_dir_named(&dir.path().join("db/volumes"), "t")
            .unwrap();
    let live: Vec<i64> = db
        .query("PRAGMA VOLUME_STATS", ())
        .unwrap()
        .map(|row| row.unwrap().get::<i64>(1).unwrap())
        .collect();
    let mut unordered = Vec::new();
    for id in &live {
        let path = table_dir.join(format!("vol_{id:016x}.vol"));
        let volume = read_volume_from_disk(&path).unwrap();
        if !volume.in_key_order(&[2]).unwrap() {
            unordered.push(*id);
        }
    }
    assert!(
        unordered.is_empty(),
        "volumes {unordered:?} of {live:?} are not in the key's order"
    );
    assert_eq!(
        rows(&db, "SELECT id, note, ts FROM t WHERE id < 100 ORDER BY id"),
        lines(&[
            "1 z 2024-01-01T00:00:00+00:00",
            "3 c 2024-01-01T00:00:00+00:00",
            "11 k 2023-12-01T00:00:00+00:00",
            "13 m 2023-12-01T00:00:00+00:00",
        ])
    );
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_snapshot_begun_before_the_newer_copy_reads_its_own_time() {
    use std::{cell::Cell, rc::Rc};
    use stoolap::test_failpoints as fp;
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!(
        "file://{}/db?checkpoint_interval=3600&compact_threshold=1000",
        dir.path().display()
    );
    let db = Database::open(&dsn).unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, note TEXT)",
        "INSERT INTO t VALUES (1, 'a'), (2, 'b'), (3, 'c')",
        "PRAGMA CHECKPOINT",
        "ALTER TABLE t ADD COLUMN ts TIMESTAMP DEFAULT '2024-01-01'",
        "DELETE FROM t WHERE id = 2",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let reader = db.clone();
    reader
        .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
        .unwrap();
    let _: i64 = reader.query_one("SELECT COUNT(*) FROM t", ()).unwrap();
    db.execute(
        "UPDATE t SET note = 'z', ts = '2024-03-01' WHERE id = 1",
        (),
    )
    .unwrap();
    fp::treat_default_time_as_unstored(&[1]);
    let checkpoint = || {
        let (read, published) = (Rc::new(Cell::new(false)), Rc::new(Cell::new(false)));
        let (r, p) = (Rc::clone(&read), Rc::clone(&published));
        fp::after_compaction_dedup(move |_| r.set(true));
        fp::after_compaction_published(move || p.set(true));
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        (read.get(), published.get())
    };
    let mut seen = vec![checkpoint()];
    assert_eq!(
        rows(&reader, "SELECT id, note, ts FROM t ORDER BY id"),
        lines(&[
            "1 a 2024-01-01T00:00:00+00:00",
            "3 c 2024-01-01T00:00:00+00:00"
        ]),
        "the snapshot reads the copy the newer volume hides from others"
    );
    reader.execute("COMMIT", ()).unwrap();
    seen.push(checkpoint());
    fp::treat_default_time_as_unstored(&[]);
    assert_eq!(
        seen,
        [(false, false), (true, true)],
        "(batch read, compaction published) at each checkpoint, the first behind the snapshot"
    );
    assert_eq!(
        rows(&db, "SELECT id, note, ts FROM t ORDER BY id"),
        lines(&[
            "1 z 2024-03-01T00:00:00+00:00",
            "3 c 2024-01-01T00:00:00+00:00"
        ])
    );
}
