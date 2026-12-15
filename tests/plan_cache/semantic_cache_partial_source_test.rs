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

use stoolap::{Database, Result, Value};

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

/// A wider answer kept for `t`, which a narrower WHERE's partial readers
/// then filter: no row past their last is judged
fn check_narrowed_hits(dsn: &str, seal: bool) {
    let db = Database::open(dsn).unwrap();
    db.execute("CREATE TABLE t (v INTEGER, note TEXT)", ())
        .unwrap();
    db.execute(
        "INSERT INTO t SELECT value, CASE WHEN value = 300 THEN 'bad' \
         ELSE CAST(value AS TEXT) END FROM generate_series(1, 110000)",
        (),
    )
    .unwrap();
    if seal {
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    assert_eq!(
        db.query("SELECT * FROM t WHERE v <= 1000", ())
            .unwrap()
            .count(),
        1000
    );
    let subsumed = || db.semantic_cache_stats().unwrap().subsumption_hits;
    let narrow = "SELECT * FROM t WHERE v <= 1000 AND CAST(note AS INTEGER) <= 1000";
    for (sql, expected) in [
        (
            format!("SELECT 0, '0' UNION ALL {narrow} LIMIT 2"),
            vec![Value::Integer(0), Value::Integer(1)],
        ),
        (
            format!("SELECT EXISTS (WITH c AS (SELECT 1) SELECT * FROM ({narrow} OFFSET 0) d)"),
            vec![Value::Boolean(true)],
        ),
        (
            format!("SELECT * FROM ({narrow} OFFSET 0) d LIMIT 1"),
            vec![Value::Integer(1)],
        ),
        // A reader of the whole narrowed answer
        (
            "SELECT * FROM t WHERE v <= 1000 AND v % 7 = 0".to_string(),
            (1_i64..=142).map(|i| Value::Integer(i * 7)).collect(),
        ),
    ] {
        let before = subsumed();
        let answer = db.query(&sql, ()).and_then(|rows| {
            rows.map(|row| row.and_then(|row| row.get::<Value>(0)))
                .collect::<Result<Vec<_>>>()
        });
        match answer {
            Ok(read) => assert_eq!(read, expected, "{sql}, file {seal}"),
            Err(error) => panic!("{sql}, file {seal}: {error:?}"),
        }
        assert_eq!(subsumed(), before + 1, "{sql}, file {seal}: a narrowed hit");
    }
}

#[test]
fn a_narrowed_hit_judges_no_row_past_a_partial_reader() {
    check_narrowed_hits("memory://semantic_narrowed_hits", false);
}

#[test]
fn a_narrowed_sealed_hit_judges_no_row_past_a_partial_reader() {
    let dir = tempfile::tempdir().unwrap();
    check_narrowed_hits(&format!("file://{}", dir.path().display()), true);
}

fn check_pruned_source(dsn: &str, seal: bool) {
    let db = open(dsn, seal);
    let outcomes = [
        (
            format!("SELECT COUNT(*) FROM {DERIVED} WHERE FALSE"),
            &[vec![0]][..],
        ),
        (
            format!("SELECT ROW_NUMBER() OVER () FROM {DERIVED} WHERE FALSE"),
            &[][..],
        ),
        (
            format!("SELECT COUNT(*) FROM {DERIVED} WHERE FALSE GROUP BY note"),
            &[][..],
        ),
        (
            format!("SELECT COUNT(*), (SELECT 1) FROM {DERIVED} WHERE FALSE"),
            &[vec![0, 1]][..],
        ),
    ];
    let failures: Vec<_> = outcomes
        .into_iter()
        .filter_map(|(sql, expected)| {
            let answer = db.query(&sql, ()).and_then(|rows| {
                let width = rows.columns().len();
                rows.map(|row| {
                    let row = row?;
                    (0..width)
                        .map(|i| row.get::<i64>(i))
                        .collect::<Result<Vec<_>>>()
                })
                .collect::<Result<Vec<_>>>()
            });
            (answer.as_deref().ok() != Some(expected)).then(|| format!("{sql}: {answer:?}"))
        })
        .collect();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn pruned_aggregate_and_window_sources_are_not_read_ahead() {
    check_pruned_source(
        "memory://semantic_pruned_aggregate_and_window_sources",
        false,
    );
}

#[test]
fn pruned_aggregate_and_window_sources_are_not_read_ahead_when_sealed() {
    let dir = tempfile::tempdir().unwrap();
    check_pruned_source(&format!("file://{}", dir.path().display()), true);
}

/// A statement that reads its whole narrowed answer stops its call at the
/// filter's error, hit or miss: a write after it in the same call is not made
fn check_whole_narrowed_reads(dsn: &str, seal: bool) {
    let db = Database::open(dsn).unwrap();
    db.execute("CREATE TABLE t (v INTEGER, note TEXT)", ())
        .unwrap();
    db.execute("CREATE TABLE effects (v INTEGER)", ()).unwrap();
    db.execute(
        "INSERT INTO t SELECT value, CASE WHEN value = 300 THEN 'bad' \
         ELSE CAST(value AS TEXT) END FROM generate_series(1, 1000)",
        (),
    )
    .unwrap();
    if seal {
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    let call = "SELECT * FROM t WHERE note <> '' AND CAST(note AS INTEGER) = 1; \
                INSERT INTO effects VALUES (1)";
    let subsumed = || db.semantic_cache_stats().unwrap().subsumption_hits;
    let mut errors = Vec::new();
    for warm in [false, true] {
        db.clear_semantic_cache().unwrap();
        if warm {
            let wide = db.query("SELECT * FROM t WHERE note <> ''", ()).unwrap();
            assert_eq!(wide.count(), 1000);
        }
        let before = subsumed();
        let stopped = db.execute(call, ());
        assert_eq!(
            subsumed(),
            before + u64::from(warm),
            "warm {warm}, file {seal}"
        );
        match stopped {
            Err(error) => errors.push(error.to_string()),
            Ok(_) => panic!("warm {warm}, file {seal}: the call ran past the CAST"),
        }
        let effects: i64 = db.query_one("SELECT COUNT(*) FROM effects", ()).unwrap();
        assert_eq!(effects, 0, "warm {warm}, file {seal}: the INSERT was made");
    }
    assert_eq!(
        errors[0], errors[1],
        "file {seal}: a hit's error is a miss's"
    );
}

#[test]
fn a_whole_narrowed_hit_stops_its_call_at_the_filter_error() {
    check_whole_narrowed_reads("memory://semantic_whole_narrowed", false);
}

#[test]
fn a_whole_narrowed_sealed_hit_stops_its_call_at_the_filter_error() {
    let dir = tempfile::tempdir().unwrap();
    check_whole_narrowed_reads(&format!("file://{}", dir.path().display()), true);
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
