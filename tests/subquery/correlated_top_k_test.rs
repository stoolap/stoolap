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
//! first rows through the table's top-k read; it answers as the block cut
//! over every row its conditions pass does, a transaction's own rows,
//! deletes and updates included

use stoolap::api::Transaction;
use stoolap::Database;

/// The latest value per key, by the top-k read and by a second key that
/// keeps the block's own cut, as rows of text
const TOP: &str = "SELECT q.k, (SELECT e.v FROM ev e WHERE e.k = q.k ORDER BY e.ts DESC LIMIT 1), \
     (SELECT e.id FROM ev e WHERE e.k = q.k ORDER BY e.ts LIMIT 1 OFFSET 2) FROM keys q ORDER BY q.id";
const CUT: &str = "SELECT q.k, (SELECT e.v FROM ev e WHERE e.k = q.k ORDER BY e.ts DESC, e.id LIMIT 1), \
     (SELECT e.id FROM ev e WHERE e.k = q.k ORDER BY e.ts, e.id LIMIT 1 OFFSET 2) FROM keys q ORDER BY q.id";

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

fn rows(tx: &mut Transaction, sql: &str) -> Vec<String> {
    tx.query(sql, ())
        .unwrap()
        .map(|row| {
            let row = row.unwrap();
            format!(
                "{:?}",
                (0..row.len()).map(|i| row.get_value(i)).collect::<Vec<_>>()
            )
        })
        .collect()
}

/// The two forms agree before and inside a transaction that writes the
/// rows the calls read
fn check(db: &Database) {
    let mut tx = db.begin().unwrap();
    let before = rows(&mut tx, TOP);
    assert_eq!(before, rows(&mut tx, CUT));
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
    let inside = rows(&mut tx, TOP);
    assert_eq!(inside, rows(&mut tx, CUT));
    assert_ne!(inside, before);
    tx.rollback().unwrap();
}

#[test]
fn correlated_top_k_answers_as_the_block_cut_in_memory() {
    let db = Database::open("memory://correlated_top_k_memory").unwrap();
    setup(&db);
    check(&db);
}

#[test]
fn correlated_top_k_answers_as_the_block_cut_over_sealed_rows() {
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
    check(&db);
}
