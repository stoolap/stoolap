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

//! A DEFAULT an older release kept as text without its value gives the
//! rows from before the column the value ADD COLUMN computes from that
//! text, unless the value depends on when it is computed

use std::path::Path;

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

/// A copy of fixture `name` with its DSN
fn fixture(name: &str) -> (tempfile::TempDir, String) {
    let dir = tempfile::tempdir().unwrap();
    let from = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/default_text")
        .join(name);
    copy_tree(&from, dir.path());
    let dsn = format!(
        "file://{}?checkpoint_interval=3600&compact_threshold=2",
        dir.path().display()
    );
    (dir, dsn)
}

/// Each row's columns as text, NULL as `-`, joined by `|`
fn texts(db: &Database, sql: &str) -> Vec<String> {
    db.query(sql, ())
        .unwrap_or_else(|e| panic!("{sql}: {e}"))
        .map(|row| {
            let row = row.unwrap();
            (0..row.len())
                .map(|i| row.get::<Option<String>>(i).unwrap().unwrap_or("-".into()))
                .collect::<Vec<_>>()
                .join("|")
        })
        .collect()
}

const ROWS: &str = "SELECT CAST(id AS TEXT), CAST(a AS TEXT), CAST(b AS TEXT), c, \
                    CAST(d AS TEXT), CAST(e AS TEXT), CAST(f AS TEXT) FROM t ORDER BY id";

/// Every context the rows' DEFAULTs are read in: the select list, WHERE,
/// HAVING, CASE and a parameter
fn assert_computed(db: &Database, when: &str) {
    let row = |id| format!("{id}|5|2200-01-01T00:00:00+00:00|A|2|7|-");
    assert_eq!(texts(db, ROWS), [row(1), row(2)], "{when}: select list");
    let ids = |sql: &str| texts(db, sql);
    assert_eq!(
        ids("SELECT CAST(id AS TEXT) FROM t WHERE a = 5 AND c = 'A' AND d = 2.0 ORDER BY id"),
        ["1", "2"],
        "{when}: WHERE"
    );
    assert_eq!(
        ids("SELECT CAST(id AS TEXT) FROM t WHERE b = '2200-01-01' ORDER BY id"),
        ["1", "2"],
        "{when}: WHERE on the time"
    );
    assert_eq!(
        ids("SELECT c FROM t GROUP BY c HAVING SUM(a) = 10"),
        ["A"],
        "{when}: HAVING"
    );
    assert_eq!(
        ids("SELECT CASE WHEN a = 5 THEN 'five' ELSE 'other' END FROM t ORDER BY id"),
        ["five", "five"],
        "{when}: CASE"
    );
    let bound: Vec<i64> = db
        .query("SELECT id FROM t WHERE a = $1 ORDER BY id", (5,))
        .unwrap()
        .map(|row| row.unwrap().get(0).unwrap())
        .collect();
    assert_eq!(bound, [1, 2], "{when}: parameter");
    assert_eq!(
        ids("SELECT CAST(COUNT(*) AS TEXT) FROM t WHERE f IS NULL"),
        ["2"],
        "{when}: NOW() is not computed again"
    );
}

#[test]
fn a_default_kept_as_text_gives_the_value_add_column_computes() {
    for name in [
        "v0_3_5_snapshot",
        "v0_3_7_logged",
        "v0_3_7_closed",
        "v0_4_2_logged",
    ] {
        let (_dir, dsn) = fixture(name);
        let db = Database::open(&dsn).unwrap();
        assert_computed(&db, &format!("{name}, first open"));
        db.close().unwrap();

        let db = Database::open(&dsn).unwrap();
        assert_computed(&db, &format!("{name}, second open"));
        // A compaction writes the rows with the value
        for id in 10..14 {
            db.execute(&format!("INSERT INTO t (id) VALUES ({id})"), ())
                .unwrap();
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        }
        db.execute("DELETE FROM t WHERE id >= 10", ()).unwrap();
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        assert_computed(&db, &format!("{name}, after a compaction"));
        db.close().unwrap();

        let db = Database::open(&dsn).unwrap();
        assert_computed(&db, &format!("{name}, after a reopen"));
    }
}

#[test]
fn a_null_the_older_release_wrote_into_the_rows_stays() {
    let (_dir, dsn) = fixture("v0_4_2_reopened");
    let db = Database::open(&dsn).unwrap();
    let row = |id| format!("{id}|-|-|-|-|7|-");
    assert_eq!(texts(&db, ROWS), [row(1), row(2)]);
    // A row added now takes the DEFAULT, computed when it is written
    db.execute("INSERT INTO t (id) VALUES (3)", ()).unwrap();
    let added = "SELECT CAST(a AS TEXT), c, CAST((f IS NULL) AS TEXT) FROM t WHERE id = 3";
    assert_eq!(texts(&db, added), ["5|A|false"]);
}
