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

//! The LIKE prefix read is a B-tree's: a Hash or Bitmap index reads no range

use stoolap::Database;

fn open(name: &str, using: &str) -> Database {
    let db = Database::open(&format!("memory://{name}")).unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT, v INTEGER)".to_string(),
        format!("CREATE INDEX t_name ON t (name) {using}"),
        "CREATE INDEX t_v ON t (v)".to_string(),
        "INSERT INTO t SELECT value, 'n' || CAST(value AS TEXT) || 'son', value FROM generate_series(1, 1000)".to_string(),
    ] {
        db.execute(&sql, ()).unwrap();
    }
    db
}

/// The lines of `EXPLAIN ANALYZE sql`, its `$1` bound to `'n1%'`, that
/// name an index or the paths taken
fn plan(db: &Database, sql: &str) -> Vec<String> {
    let sql = format!("EXPLAIN ANALYZE {sql}");
    let rows = match sql.contains("$1") {
        true => db.query(&sql, ("n1%",)),
        false => db.query(&sql, ()),
    };
    rows.unwrap()
        .map(|row| row.unwrap().get::<String>(0).unwrap())
        .map(|line| line.trim().to_string())
        .filter(|line| line.starts_with("Index ") || line.starts_with("Paths:"))
        .collect()
}

#[test]
fn a_like_on_a_hash_or_bitmap_index_shows_no_prefix_read() {
    for (name, using) in [
        ("like_index_kind_hash", "USING HASH"),
        ("like_index_kind_bitmap", "USING BITMAP"),
    ] {
        let db = open(name, using);
        for sql in [
            "SELECT id FROM t WHERE name LIKE 'n1%'",
            "SELECT id FROM t WHERE name LIKE $1",
        ] {
            assert_eq!(plan(&db, sql), ["Paths: scan.seq"], "{using}: {sql}");
        }
        for sql in [
            "SELECT id FROM t WHERE name LIKE 'n1%' AND v > 990",
            "SELECT id FROM t WHERE name LIKE $1 AND v > 990",
        ] {
            assert_eq!(
                plan(&db, sql),
                ["Index t_v (v range)", "Paths: scan.index"],
                "{using}: {sql}"
            );
        }
        let kept: i64 = db
            .query_one("SELECT COUNT(*) FROM t WHERE name LIKE 'n1%'", ())
            .unwrap();
        assert_eq!(kept, 112, "{using}");
    }
}

#[test]
fn a_like_on_a_btree_index_reads_its_prefix() {
    let db = open("like_index_kind_btree", "");
    assert_eq!(
        plan(&db, "SELECT id FROM t WHERE name LIKE 'n1%'"),
        ["Index t_name (name LIKE prefix)", "Paths: scan.index"]
    );
}
