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

//! Every path that reads rows by the keys or row ids a statement names
//! gives the recorded answer, recorded when a twin that scans gave the
//! same, and every path is exercised: one added without a case here fails

#![cfg(feature = "test-failpoints")]

use stoolap::test_failpoints::{key_read_paths, key_read_paths_taken, reset_key_read_paths};
use stoolap::Database;

use crate::oracle;

const RECORDED: oracle::Answers = answers!("key_read_paths");

/// A statement on `path`, and its twin, which selects the same list and
/// compares the key computed, and so reads by a scan
const CASES: &[(&str, &str, &str)] = &[
    (
        "pk_get",
        "SELECT a, b FROM k WHERE id = 20",
        "SELECT a, b FROM k WHERE id + 0 = 20",
    ),
    (
        "pk_get",
        "SELECT a, b, _rowid_ FROM k WHERE _rowid_ = 30",
        "SELECT a, b, _rowid_ FROM k WHERE _rowid_ + 0 = 30",
    ),
    (
        "unique_get",
        "SELECT a, b FROM k WHERE u = 200",
        "SELECT a, b FROM k WHERE u + 0 = 200",
    ),
    (
        "key_members",
        "SELECT a FROM k WHERE id IN (10, 30, 40)",
        "SELECT a FROM k WHERE id + 0 IN (10, 30, 40)",
    ),
    (
        "key_members",
        "SELECT a, _rowid_ FROM k WHERE _rowid_ IN (30, 10)",
        "SELECT a, _rowid_ FROM k WHERE _rowid_ + 0 IN (30, 10)",
    ),
    (
        "row_ids",
        "SELECT b FROM n WHERE _rowid_ IN (1, 3, 9)",
        "SELECT b FROM n WHERE _rowid_ + 0 IN (1, 3, 9)",
    ),
    (
        "row_ids",
        "SELECT b, _rowid_ FROM n WHERE _rowid_ = 2",
        "SELECT b, _rowid_ FROM n WHERE _rowid_ + 0 = 2",
    ),
    (
        "block_point_rows",
        "SELECT o.a, (SELECT i.b FROM k i WHERE i.id = o.id AND i.a > 1) AS v FROM k o",
        "SELECT o.a, (SELECT i.b FROM k i WHERE i.id + 0 = o.id AND i.a > 1) AS v FROM k o",
    ),
    (
        "block_point_rows",
        "SELECT a FROM n WHERE a IN (SELECT i.a FROM k i WHERE i.id = n.a * 10)",
        "SELECT a FROM n WHERE a IN (SELECT i.a FROM k i WHERE i.id + 0 = n.a * 10)",
    ),
    // An ordered call with a LIMIT reads its one row by the key, not by the
    // top-k read over every hot row
    (
        "block_point_rows",
        "SELECT o.id, (SELECT i.b FROM h i WHERE i.id = o.id ORDER BY i.a LIMIT 1) AS v FROM h o",
        "SELECT o.id, (SELECT i.b FROM h i WHERE i.id + 0 = o.id ORDER BY i.a LIMIT 1) AS v FROM h o",
    ),
    (
        "block_point_value",
        "SELECT o.a, (SELECT i.b FROM k i WHERE i.id = o.id) AS v FROM k o",
        "SELECT o.a, (SELECT i.b FROM k i WHERE i.id + 0 = o.id) AS v FROM k o",
    ),
    (
        "index_get",
        "SELECT id, b FROM m WHERE g = 1",
        "SELECT id, b FROM m WHERE g + 0 = 1",
    ),
    (
        "index_get",
        "SELECT b FROM m WHERE g = 2 AND b <> 'q'",
        "SELECT b FROM m WHERE g + 0 = 2 AND b <> 'q'",
    ),
    (
        "index_get",
        "SELECT b FROM m WHERE g = 9",
        "SELECT b FROM m WHERE g + 0 = 9",
    ),
];

/// The paths that read hot rows alone: a sealed table's run reads as its
/// plan would without them
const HOT_ONLY: &[&str] = &["index_get"];

fn open(dsn: &str, sealed: bool) -> Database {
    let db = Database::open(dsn).unwrap();
    for sql in [
        "CREATE TABLE k (id INTEGER PRIMARY KEY, a INTEGER, b TEXT, u INTEGER)",
        "CREATE UNIQUE INDEX ku ON k (u)",
        "CREATE TABLE n (a INTEGER, b TEXT)",
        "CREATE TABLE m (id INTEGER PRIMARY KEY, g INTEGER, b TEXT)",
        "CREATE INDEX mg ON m (g)",
        "CREATE TABLE h (id INTEGER PRIMARY KEY, a INTEGER, b TEXT)",
        // Its top-k read could walk this, so the key read is chosen first
        "CREATE INDEX h_ia ON h (id, a)",
        "INSERT INTO h VALUES (1, 10, 'a'), (2, 20, 'b'), (3, 30, 'c')",
        "INSERT INTO k VALUES (10, 1, 'x', 100), (20, 2, 'y', 200), (30, 3, 'z', 300)",
        "INSERT INTO n VALUES (1, 'x'), (2, 'y'), (3, 'z')",
        "INSERT INTO m VALUES (1, 1, 'p'), (2, 2, 'q'), (3, 1, 'r'), (4, 1, 's'), (5, 2, 't')",
    ] {
        db.execute(sql, ()).unwrap();
    }
    if sealed {
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    // Hot rows beside the sealed ones, an updated sealed row among them
    for sql in [
        "INSERT INTO h VALUES (4, 40, 'd'), (5, 50, 'e')",
        "UPDATE h SET b = 'bb' WHERE id = 2",
    ] {
        db.execute(sql, ()).unwrap();
    }
    db
}

/// The column names, then the rows, sorted: no case orders them
fn answer(db: &Database, sql: &str) -> Result<Vec<String>, String> {
    let rows = db.query(sql, ()).map_err(|e| e.to_string())?;
    let names = format!("{:?}", rows.columns());
    let mut found = rows
        .map(|row| {
            let row = row.map_err(|e| e.to_string())?;
            Ok(format!(
                "{:?}",
                (0..row.len()).map(|i| row.get_value(i)).collect::<Vec<_>>()
            ))
        })
        .collect::<Result<Vec<_>, String>>()?;
    found.sort();
    found.insert(0, names);
    Ok(found)
}

#[test]
fn every_key_read_path_answers_as_a_scan_does() {
    let mut wrong = Vec::new();
    let dir = tempfile::tempdir().unwrap();
    let layouts = [
        ("hot", open("memory://key_read_paths", false)),
        (
            "sealed",
            open(&format!("file://{}", dir.path().display()), true),
        ),
    ];
    for (layout, db) in &layouts {
        for (path, sql, twin) in CASES {
            // The first run plans the statement, and one naming `_rowid_` is
            // read by its entry's scan; the second runs the plan held
            for run in ["first", "held"] {
                reset_key_read_paths();
                let got = answer(db, sql);
                let expected = *layout == "hot" || !HOT_ONLY.contains(path);
                if run == "held" && key_read_paths_taken().contains(path) != expected {
                    wrong.push(format!(
                        "{layout} {run}: {sql} took {:?}",
                        key_read_paths_taken()
                    ));
                }
                let key = format!("{layout}: {sql}");
                if let Some(why) =
                    oracle::check_confirmed(&RECORDED, &key, &got, || answer(db, twin))
                {
                    wrong.push(format!("{run} {why}"));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn every_key_read_path_has_a_case() {
    let missing: Vec<_> = key_read_paths()
        .into_iter()
        .filter(|path| !CASES.iter().any(|(case, _, _)| case == path))
        .collect();
    assert!(
        missing.is_empty(),
        "key read paths without a case: {missing:?}"
    );
}
