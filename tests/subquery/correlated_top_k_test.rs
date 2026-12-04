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

//! A correlated block ordered by one column with a LIMIT reads each call's
//! first rows through the table's top-k read; it gives its recorded answer,
//! recorded only when the block cut over every row its conditions pass
//! gives the same, a transaction's own rows, deletes and updates included

use stoolap::api::Transaction;
use stoolap::Database;

use crate::oracle;

const RECORDED: oracle::Answers = answers!("correlated_top_k");

/// The latest value per key, by the top-k read and by a second key that
/// keeps the block's own cut
const TOP: &str = "SELECT q.k, (SELECT e.v FROM ev e WHERE e.k = q.k ORDER BY e.ts DESC LIMIT 1) AS latest, \
     (SELECT e.id FROM ev e WHERE e.k = q.k ORDER BY e.ts LIMIT 1 OFFSET 2) AS third FROM keys q ORDER BY q.id";
const CUT: &str = "SELECT q.k, (SELECT e.v FROM ev e WHERE e.k = q.k ORDER BY e.ts DESC, e.id LIMIT 1) AS latest, \
     (SELECT e.id FROM ev e WHERE e.k = q.k ORDER BY e.ts, e.id LIMIT 1 OFFSET 2) AS third FROM keys q ORDER BY q.id";

fn setup(db: &Database) {
    for sql in [
        "CREATE TABLE ev (id INTEGER PRIMARY KEY, k TEXT NOT NULL, ts TIMESTAMP NOT NULL, \
         v FLOAT NOT NULL, UNIQUE (k, ts))",
        "INSERT INTO ev SELECT value, 'k' || CAST(value % 10 AS TEXT), \
         TIMESTAMP '2026-01-01 00:00:00' + INTERVAL '1 hour' * (value / 10), \
         (value % 97) * 1.0 FROM generate_series(0, 999)",
        "CREATE TABLE keys (id INTEGER PRIMARY KEY, k TEXT)",
        "INSERT INTO keys VALUES (1, 'k0'), (2, 'k3'), (3, 'k7'), (4, 'none'), (5, NULL), (6, 'k9')",
    ] {
        db.execute(sql, ()).unwrap();
    }
}

/// The column names, then each row's values with their types
fn rows(tx: &mut Transaction, sql: &str) -> Vec<String> {
    let rows = tx.query(sql, ()).unwrap();
    let names = format!("columns: {}", rows.columns().join("|"));
    std::iter::once(names)
        .chain(rows.map(|row| {
            let row = row.unwrap();
            format!(
                "{:?}",
                (0..row.len()).map(|i| row.get_value(i)).collect::<Vec<_>>()
            )
        }))
        .collect()
}

/// The top-k form's answer in `ctx`, checked against the one recorded,
/// which the block cut confirms
fn answer(tx: &mut Transaction, ctx: &str) -> Vec<String> {
    let got = rows(tx, TOP);
    let confirm = || Ok(rows(tx, CUT));
    if let Some(error) = oracle::check_confirmed(&RECORDED, ctx, &Ok(got.clone()), confirm) {
        panic!("{error}");
    }
    got
}

/// The answers before and inside a transaction that writes the rows the
/// calls read
fn check(db: &Database, ctx: &str) {
    let mut tx = db.begin().unwrap();
    let before = answer(&mut tx, &format!("{ctx} before"));
    for sql in [
        // A newer row for k0, the latest row of k3 gone, k7's latest valued anew
        "INSERT INTO ev VALUES (5000, 'k0', TIMESTAMP '2030-01-01 00:00:00', 12345.0)",
        "DELETE FROM ev WHERE k = 'k3' AND ts = (SELECT MAX(ts) FROM ev WHERE k = 'k3')",
        "UPDATE ev SET v = 777.0 WHERE k = 'k7' AND ts = (SELECT MAX(ts) FROM ev WHERE k = 'k7')",
        // k9's earliest rows gone, so its third row is another
        "DELETE FROM ev WHERE k = 'k9' AND id < 30",
    ] {
        tx.execute(sql, ()).unwrap();
    }
    let inside = answer(&mut tx, &format!("{ctx} inside"));
    assert_ne!(inside, before);
    tx.rollback().unwrap();
}

#[test]
fn correlated_top_k_gives_its_recorded_answers_in_memory_and_over_sealed_rows() {
    let db = Database::open("memory://correlated_top_k_memory").unwrap();
    setup(&db);
    check(&db, "memory");

    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!("file://{}", dir.path().display())).unwrap();
    setup(&db);
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    // Hot rows beside the sealed ones, a newer one for k7 among them
    db.execute(
        "INSERT INTO ev VALUES (4000, 'k7', TIMESTAMP '2029-01-01 00:00:00', 1.5)",
        (),
    )
    .unwrap();
    check(&db, "sealed");
}

/// Whether the top-k read answered `sql`'s calls
#[cfg(feature = "test-failpoints")]
fn took_top_k(tx: &mut Transaction, sql: &str) -> bool {
    use stoolap::test_failpoints::{order_limit_paths_taken, reset_order_limit_paths};
    reset_order_limit_paths();
    rows(tx, sql);
    order_limit_paths_taken().contains(&"prepared_block_top_k")
}

/// Each outer row's id and its call's value, by `sql`
#[cfg(feature = "test-failpoints")]
fn pairs(tx: &mut Transaction, sql: &str) -> Vec<(i64, i64)> {
    let rows = tx.query(sql, ()).unwrap();
    rows.map(|row| {
        let row = row.unwrap();
        (row.get(0).unwrap(), row.get(1).unwrap())
    })
    .collect()
}

/// The top-k read takes a call only where an index walks its rows in
/// order, else the WHERE's own index picks them, and beside hot rows only
/// where the walk reads them and the transaction wrote none, else every
/// call would read every hot row; with no hot row left, the volumes answer
/// a walk the hot rows' index cannot take
#[cfg(feature = "test-failpoints")]
#[test]
fn correlated_top_k_reads_hot_rows_only_by_an_index_walk() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!("file://{}", dir.path().display())).unwrap();
    setup(&db);
    for sql in [
        "CREATE TABLE ek (id INTEGER PRIMARY KEY, k TEXT NOT NULL, ts INTEGER NOT NULL)",
        "CREATE INDEX ek_k ON ek (k)",
        "INSERT INTO ek SELECT value, 'k' || CAST(value % 10 AS TEXT), value \
         FROM generate_series(0, 999)",
        "CREATE TABLE ef (id INTEGER PRIMARY KEY, k TEXT NOT NULL, v FLOAT NOT NULL)",
        "CREATE INDEX ef_kv ON ef (k, v)",
        "INSERT INTO ef SELECT value, 'k' || CAST(value % 10 AS TEXT), value * 0.5 \
         FROM generate_series(0, 999)",
        // Even ids only, so a hot row can fall inside a range
        "CREATE TABLE ez (id INTEGER PRIMARY KEY, v INTEGER NOT NULL)",
        "INSERT INTO ez SELECT value * 2, value * 20 FROM generate_series(0, 499)",
        // Outer rows whose lower bound on `ts` is NULL
        "CREATE TABLE qn (id INTEGER PRIMARY KEY, k TEXT NOT NULL, since TIMESTAMP)",
        "INSERT INTO qn VALUES (1, 'k0', NULL), (2, 'k3', NULL)",
        "PRAGMA CHECKPOINT",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let by_k = "SELECT q.k, (SELECT e.id FROM ek e WHERE e.k = q.k ORDER BY e.ts DESC LIMIT 1) \
                FROM keys q ORDER BY q.id";
    // The index walks a FLOAT column, whose NaN its key order does not place
    let by_float = "SELECT q.k, (SELECT e.id FROM ef e WHERE e.k = q.k ORDER BY e.v DESC LIMIT 1) \
                    FROM keys q ORDER BY q.id";
    // A primary key range, whose index has no ordered walk
    let by_range = "SELECT q.id, (SELECT e.v FROM ez e WHERE e.id >= q.id * 100 \
                    AND e.id <= q.id * 100 + 51 ORDER BY e.id DESC LIMIT 1) FROM keys q ORDER BY q.id";
    // A NULL key the index cannot walk
    let by_null = "SELECT q.k, (SELECT e.v FROM ev e WHERE e.k = q.k ORDER BY e.ts DESC LIMIT 1) \
                   FROM keys q WHERE q.k IS NULL";
    let mut wrong = Vec::new();
    let mut check = |tx: &mut Transaction, context: &str, cases: &[(&str, bool)]| {
        for &(sql, expected) in cases {
            if took_top_k(tx, sql) != expected {
                wrong.push(format!("{context}: {sql}: top-k read {}", !expected));
            }
        }
    };

    // Every row sealed: the volumes answer the walks, the range's last even
    // id each; the index on `k` picks its rows
    let mut tx = db.begin().unwrap();
    let sealed: Vec<(i64, i64)> = (1..=6).map(|q| (q, (q * 100 + 50) * 10)).collect();
    assert_eq!(pairs(&mut tx, by_range), sealed, "{by_range}");
    let all = [
        (TOP, true),
        (by_k, false),
        (by_float, false),
        (by_range, true),
    ];
    check(&mut tx, "sealed", &all);
    // A NULL bound the walk cannot take: the WHERE's read answers, and the
    // top-k read scans no row group for it
    let null_bound = "SELECT q.k, (SELECT e.v FROM ev e WHERE e.k = q.k AND e.ts >= q.since \
                      ORDER BY e.ts DESC LIMIT 1) FROM qn q ORDER BY q.id";
    let groups = stoolap::test_failpoints::top_k_groups();
    check(&mut tx, "sealed, a NULL bound", &[(null_bound, false)]);
    assert_eq!(
        stoolap::test_failpoints::top_k_groups() - groups,
        0,
        "row groups the top-k read scanned for {null_bound}"
    );
    assert_eq!(
        rows(&mut tx, null_bound)[1..],
        [
            "[Some(Text(\"k0\")), Some(Null(Null))]",
            "[Some(Text(\"k3\")), Some(Null(Null))]"
        ],
        "{null_bound}"
    );
    tx.rollback().unwrap();

    // Hot rows beside them, one inside the first range
    for sql in [
        "INSERT INTO ek SELECT value, 'k' || CAST(value % 10 AS TEXT), value \
         FROM generate_series(1000, 1999)",
        "INSERT INTO ef SELECT value, 'k' || CAST(value % 10 AS TEXT), value * 0.5 \
         FROM generate_series(1000, 1999)",
        "INSERT INTO ev VALUES (4000, 'k7', TIMESTAMP '2029-01-01 00:00:00', 1.5)",
        "INSERT INTO ez VALUES (151, 9999)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let mut tx = db.begin().unwrap();
    let mut mixed = sealed.clone();
    mixed[0].1 = 9999;
    assert_eq!(
        pairs(&mut tx, by_range),
        mixed,
        "{by_range} beside a hot row"
    );
    let hot = [
        (TOP, true),
        (by_k, false),
        (by_float, false),
        (by_null, false),
        (by_range, false),
    ];
    check(&mut tx, "sealed and hot", &hot);
    tx.execute("DELETE FROM ev WHERE id = 3", ()).unwrap();
    check(&mut tx, "after a write", &[(TOP, false)]);
    tx.rollback().unwrap();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
