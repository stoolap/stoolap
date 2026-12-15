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

const FILTERED: &str = "WITH c AS (SELECT 1) SELECT * FROM t WHERE CAST(note AS INTEGER) <= 1000";

fn check_partial_subqueries(dsn: &str, seal: bool) {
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

    let exists = db
        .query(&format!("SELECT EXISTS ({FILTERED})"), ())
        .and_then(|rows| {
            rows.map(|row| row?.get::<bool>(0))
                .collect::<Result<Vec<_>>>()
        });
    let members = db
        .query(
            "SELECT note FROM q WHERE note IN (WITH c AS (SELECT q.note) \
         SELECT * FROM t WHERE CAST(note AS INTEGER) <= 1000)",
            (),
        )
        .and_then(|rows| {
            rows.map(|row| row?.get::<String>(0))
                .collect::<Result<Vec<_>>>()
        });
    let scalar = db
        .query(&format!("SELECT ({FILTERED})"), ())
        .and_then(|rows| {
            rows.map(|row| row?.get::<String>(0))
                .collect::<Result<Vec<_>>>()
        });
    assert!(
        matches!(exists.as_deref(), Ok([true]))
            && matches!(members.as_deref(), Ok([value]) if value == "1")
            && matches!(&scalar, Err(e) if e.to_string().contains("more than one row")),
        "EXISTS: {exists:?}; correlated IN: {members:?}; scalar: {scalar:?}"
    );
}

#[test]
fn partial_statement_subqueries_do_not_read_past_their_answer() {
    check_partial_subqueries("memory://semantic_partial_statement_subqueries", false);
}

#[test]
fn partial_statement_subqueries_do_not_read_past_their_sealed_answer() {
    let dir = tempfile::tempdir().unwrap();
    check_partial_subqueries(&format!("file://{}", dir.path().display()), true);
}

#[test]
fn partial_statement_subqueries_can_use_a_cached_answer() {
    let db = Database::open("memory://semantic_partial_statement_subquery_hit").unwrap();
    db.execute("CREATE TABLE t (v INTEGER)", ()).unwrap();
    db.execute("INSERT INTO t VALUES (1), (2)", ()).unwrap();
    let read = "SELECT * FROM t WHERE v = 1";
    assert_eq!(db.query(read, ()).unwrap().count(), 1);

    let before = db.semantic_cache_stats().unwrap().exact_hits;
    let result = db
        .query(&format!("SELECT (WITH c AS (SELECT 1) {read})"), ())
        .unwrap()
        .map(|row| row.unwrap().get::<i64>(0).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(result, [1]);
    assert_eq!(db.semantic_cache_stats().unwrap().exact_hits, before + 1);
}
