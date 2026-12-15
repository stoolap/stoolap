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

use stoolap::{Database, Result};

const FILTERED: &str = "SELECT * FROM t WHERE CAST(note AS INTEGER) <= 1000";
const DERIVED: &str = "(SELECT * FROM t WHERE CAST(note AS INTEGER) <= 1000 OFFSET 0) d";

fn notes(db: &Database, sql: &str) -> Result<Vec<String>> {
    db.query(sql, ())
        .and_then(|rows| rows.map(|row| row?.get::<String>(0)).collect())
}

/// 110,000 rows of `t`, the 300th of which no CAST reads as an integer;
/// `q` holds the one note the joins below match
fn open(dsn: &str, seal: bool) -> Database {
    let db = Database::open(dsn).unwrap();
    db.execute("CREATE TABLE t (note TEXT)", ()).unwrap();
    db.execute(
        "INSERT INTO t SELECT CASE WHEN value = 300 THEN 'bad' \
         ELSE CAST(value AS TEXT) END FROM generate_series(1, 110000)",
        (),
    )
    .unwrap();
    db.execute("CREATE TABLE q (note TEXT)", ()).unwrap();
    db.execute("INSERT INTO q VALUES ('1')", ()).unwrap();
    if seal {
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    db
}

fn check_partial_sources(dsn: &str, seal: bool) {
    let db = open(dsn, seal);
    let one = |sql: &str| {
        let answer = notes(&db, sql);
        assert!(
            matches!(answer.as_deref(), Ok([note]) if note == "1"),
            "{sql}, file {seal}: {answer:?}"
        );
    };
    one(&format!("SELECT * FROM {DERIVED} LIMIT 1"));
    one(&format!(
        "SELECT d.note FROM {DERIVED} JOIN q ON d.note = q.note LIMIT 1"
    ));
    one(&format!("WITH c AS ({FILTERED}) SELECT * FROM c LIMIT 1"));
    one("SELECT t.note FROM t CROSS JOIN q WHERE CAST(t.note AS INTEGER) <= 1000 LIMIT 1");
    // The derived side is the build side, read only to the limit
    one(&format!(
        "SELECT d.note FROM (SELECT * FROM q OFFSET 0) a CROSS JOIN {DERIVED} LIMIT 1"
    ));
    db.execute(&format!("CREATE VIEW v AS {FILTERED}"), ())
        .unwrap();
    one("SELECT * FROM v LIMIT 1");

    let sql = format!("SELECT EXISTS (WITH c AS (SELECT 1) SELECT * FROM {DERIVED})");
    let exists = db.query(&sql, ()).and_then(|rows| {
        rows.map(|row| row?.get::<bool>(0))
            .collect::<Result<Vec<_>>>()
    });
    assert!(
        matches!(exists.as_deref(), Ok([true])),
        "{sql}, file {seal}: {exists:?}"
    );
    let sql = format!("SELECT (WITH c AS (SELECT 1) SELECT * FROM {DERIVED})");
    let scalar = notes(&db, &sql);
    assert!(
        matches!(&scalar, Err(e) if e.to_string().contains("more than one row")),
        "{sql}, file {seal}: {scalar:?}"
    );
}

#[test]
fn partial_sources_do_not_read_past_their_answer() {
    check_partial_sources("memory://semantic_partial_sources", false);
}

#[test]
fn partial_sources_do_not_read_past_their_sealed_answer() {
    let dir = tempfile::tempdir().unwrap();
    check_partial_sources(&format!("file://{}", dir.path().display()), true);
}

#[test]
fn partial_sources_can_use_a_cached_answer() {
    let db = Database::open("memory://semantic_partial_source_hit").unwrap();
    db.execute("CREATE TABLE t (v INTEGER)", ()).unwrap();
    db.execute("INSERT INTO t VALUES (1), (2), (3)", ())
        .unwrap();
    db.execute("CREATE TABLE q (v INTEGER)", ()).unwrap();
    db.execute("INSERT INTO q VALUES (2)", ()).unwrap();
    let read = "SELECT * FROM t WHERE v >= 2";
    db.execute(&format!("CREATE VIEW v AS {read}"), ()).unwrap();
    assert_eq!(db.query(read, ()).unwrap().count(), 2);

    let hits = || db.semantic_cache_stats().unwrap().hits;
    let missed: Vec<String> = [
        format!("SELECT * FROM ({read}) d LIMIT 1"),
        format!("SELECT EXISTS (SELECT * FROM ({read} OFFSET 0) d)"),
        "SELECT * FROM v LIMIT 1".to_string(),
        format!("WITH c AS ({read}) SELECT * FROM c LIMIT 1"),
        "SELECT t.v FROM t CROSS JOIN q WHERE t.v >= 2 LIMIT 1".to_string(),
    ]
    .into_iter()
    .filter(|sql| {
        let before = hits();
        assert_eq!(db.query(sql, ()).unwrap().count(), 1, "{sql}");
        hits() != before + 1
    })
    .collect();
    assert!(missed.is_empty(), "no hit: {missed:?}");
}
