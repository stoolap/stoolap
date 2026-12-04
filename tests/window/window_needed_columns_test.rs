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

//! A window reads from a sealed table only the columns its functions,
//! PARTITION BY, ORDER BY and the statement name, and answers as the same
//! window over a derived table of those columns does.

#![cfg(feature = "test-failpoints")]

use stoolap::test_failpoints::take_group_column_decodes;
use stoolap::Database;

use crate::oracle;

/// Each statement's answer, recorded when its narrowed form gave the same
const RECORDED: oracle::Answers = answers!("window_needed_columns");

/// The column of `e` no window statement below names
const PAYLOAD: usize = 4;

fn sealed_table(dir: &std::path::Path) -> Database {
    let dsn = format!("file://{}/window_needed_columns", dir.display());
    let db = Database::open(&dsn).unwrap();
    db.execute(
        "CREATE TABLE e (id INTEGER PRIMARY KEY, k INTEGER, ts INTEGER, note TEXT, payload TEXT)",
        (),
    )
    .unwrap();
    db.execute("CREATE INDEX e_k ON e (k)", ()).unwrap();
    db.execute("BEGIN", ()).unwrap();
    for i in 0..2_000 {
        db.execute(
            &format!(
                "INSERT INTO e VALUES ({i}, {}, {}, 'n{}', 'payload {i}')",
                i % 20,
                (i * 7) % 2_000,
                i % 7
            ),
            (),
        )
        .unwrap();
    }
    db.execute("COMMIT", ()).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    drop(db);
    // Reopened, the volumes are read group by group through the group cache
    Database::open(&dsn).unwrap()
}

/// The column names, then each row's typed values, the rows sorted
fn answer(db: &Database, sql: &str) -> Result<Vec<String>, String> {
    let rows = db.query(sql, ()).map_err(|e| e.to_string())?;
    let columns = rows.columns().join(", ");
    let mut out = Vec::new();
    for row in rows {
        let row = row.map_err(|e| e.to_string())?;
        let values: Vec<String> = (0..row.len())
            .map(|i| format!("{:?}", row.get_value(i)))
            .collect();
        out.push(values.join(", "));
    }
    out.sort();
    out.insert(0, columns);
    Ok(out)
}

/// `sql`'s answer checked against the one recorded under `case`, which
/// `narrowed` confirms when it is recorded
fn check(db: &Database, case: &str, (sql, narrowed): (&str, &str)) -> Vec<String> {
    let given = answer(db, sql);
    let key = format!("{case}: {sql}");
    if let Some(wrong) = oracle::check_confirmed(&RECORDED, &key, &given, || answer(db, narrowed)) {
        panic!("{wrong}");
    }
    let given = given.unwrap();
    assert!(given.len() > 1, "{sql}: no row");
    given
}

/// Each window statement, and the same window over a derived table that
/// selects only the columns it names, which confirms its recorded answer
const SHAPES: [(&str, &str); 8] = [
    (
        "SELECT id, ROW_NUMBER() OVER (PARTITION BY k ORDER BY ts) AS r FROM e",
        "SELECT id, ROW_NUMBER() OVER (PARTITION BY k ORDER BY ts) AS r \
         FROM (SELECT id, k, ts FROM e) x",
    ),
    (
        "SELECT id, LAG(ts) OVER (ORDER BY id) AS p FROM e",
        "SELECT id, LAG(ts) OVER (ORDER BY id) AS p FROM (SELECT id, ts FROM e) x",
    ),
    (
        "SELECT ROW_NUMBER() OVER (ORDER BY ts) AS r FROM e",
        "SELECT ROW_NUMBER() OVER (ORDER BY ts) AS r FROM (SELECT ts FROM e) x",
    ),
    (
        "SELECT id, ROW_NUMBER() OVER (ORDER BY ts) AS r FROM e WHERE k = 3",
        "SELECT id, ROW_NUMBER() OVER (ORDER BY ts) AS r FROM (SELECT id, ts FROM e WHERE k = 3) x",
    ),
    (
        "SELECT id, ts - LAG(ts) OVER (PARTITION BY k ORDER BY id) AS d FROM e WHERE note = 'n3'",
        "SELECT id, ts - LAG(ts) OVER (PARTITION BY k ORDER BY id) AS d \
         FROM (SELECT id, k, ts FROM e WHERE note = 'n3') x",
    ),
    (
        "SELECT COUNT(*), SUM(r) FROM (SELECT ROW_NUMBER() OVER (ORDER BY ts) AS r FROM e \
         WHERE id BETWEEN 100 AND 1500) q",
        "SELECT COUNT(*), SUM(r) FROM (SELECT ROW_NUMBER() OVER (ORDER BY ts) AS r \
         FROM (SELECT ts FROM e WHERE id BETWEEN 100 AND 1500) x) q",
    ),
    (
        "SELECT note, SUM(ts) OVER w AS s FROM e WINDOW w AS (PARTITION BY note ORDER BY id)",
        "SELECT note, SUM(ts) OVER w AS s FROM (SELECT id, ts, note FROM e) x \
         WINDOW w AS (PARTITION BY note ORDER BY id)",
    ),
    (
        "SELECT id, r FROM (SELECT id, RANK() OVER (ORDER BY note) AS r FROM e) q WHERE r = 1",
        "SELECT id, r FROM (SELECT id, RANK() OVER (ORDER BY note) AS r \
         FROM (SELECT id, note FROM e) x) q WHERE r = 1",
    ),
];

#[test]
fn test_window_decodes_no_column_of_a_sealed_table_it_does_not_name() {
    let dir = tempfile::tempdir().unwrap();
    let db = sealed_table(dir.path());
    // With no budget every block a read asks for decodes again
    db.execute("PRAGMA GROUP_CACHE_MB = 0", ()).unwrap();
    for (sql, narrowed) in SHAPES {
        take_group_column_decodes();
        check(&db, "sealed", (sql, narrowed));
        let decodes = take_group_column_decodes();
        assert!(!decodes.is_empty(), "{sql}: decoded no block");
        assert!(
            decodes.iter().all(|&(column, _)| column != PAYLOAD),
            "{sql}: decoded e.payload: {decodes:?}"
        );
    }
    take_group_column_decodes();
    let sql = "SELECT LAG(payload) OVER (ORDER BY id) FROM e";
    assert_eq!(answer(&db, sql).unwrap().len(), 2_001);
    assert!(
        take_group_column_decodes()
            .iter()
            .any(|&(column, _)| column == PAYLOAD),
        "{sql}: the window that names e.payload decoded no block of it"
    );
}

#[test]
fn test_window_over_sealed_and_hot_rows_answers_as_over_its_columns() {
    let dir = tempfile::tempdir().unwrap();
    let db = sealed_table(dir.path());
    // Rows not yet sealed, one changing a sealed row and one deleting another
    for i in 2_000..2_100 {
        db.execute(
            &format!(
                "INSERT INTO e VALUES ({i}, {}, {}, 'n{}', 'payload {i}')",
                i % 20,
                i,
                i % 7
            ),
            (),
        )
        .unwrap();
    }
    db.execute("UPDATE e SET ts = 5000, note = 'n3' WHERE id = 3", ())
        .unwrap();
    db.execute("DELETE FROM e WHERE id = 10", ()).unwrap();
    for shape in SHAPES {
        check(&db, "sealed and hot", shape);
    }
}
