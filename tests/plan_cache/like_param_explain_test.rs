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

//! The index read EXPLAIN shows for a LIKE whose pattern is a parameter

use stoolap::Database;

fn open(name: &str) -> Database {
    let db = Database::open(&format!("memory://{name}")).unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT, v INTEGER)",
        "CREATE INDEX t_name ON t (name)",
        "CREATE INDEX t_v ON t (v)",
        "INSERT INTO t SELECT value, 'n' || CAST(value AS TEXT) || 'son', value FROM generate_series(1, 100)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    db
}

/// The plan's lines that name the index `t_name`
fn name_reads(db: &Database, sql: &str, pattern: &str) -> Vec<String> {
    db.query(sql, (pattern,))
        .unwrap()
        .map(|row| row.unwrap().get::<String>(0).unwrap())
        .filter(|line| line.contains("t_name"))
        .map(|line| line.trim().to_string())
        .collect()
}

#[test]
fn a_like_parameter_reads_the_prefix_only_when_its_pattern_has_one() {
    let db = open("like_param_explain_bound");
    let bound = "Index t_name (name LIKE prefix, if the bound pattern has one)";
    for statement in [
        "SELECT id FROM t WHERE name LIKE $1",
        "SELECT id FROM t WHERE name LIKE $1 AND v > 10",
        "SELECT id FROM t WHERE name LIKE $1 OR v = 3",
        "UPDATE t SET v = v WHERE name LIKE $1",
        "DELETE FROM t WHERE name LIKE $1 AND id < 0",
    ] {
        for explain in ["EXPLAIN", "EXPLAIN ANALYZE"] {
            for pattern in ["%son", "n1%"] {
                let sql = format!("{explain} {statement}");
                assert_eq!(
                    name_reads(&db, &sql, pattern),
                    [bound],
                    "{sql} with {pattern}"
                );
            }
        }
    }
}

#[test]
fn a_like_literal_with_a_prefix_reads_it() {
    let db = open("like_param_explain_literal");
    for sql in [
        "EXPLAIN SELECT id FROM t WHERE name LIKE 'n1%' AND $1 = $1",
        "EXPLAIN ANALYZE SELECT id FROM t WHERE name LIKE 'n1%' AND $1 = $1",
        "EXPLAIN SELECT id FROM t WHERE name LIKE 'n1%' AND name LIKE $1",
    ] {
        assert_eq!(
            name_reads(&db, sql, "%son"),
            ["Index t_name (name LIKE prefix)"],
            "{sql}"
        );
    }
}

/// The paths EXPLAIN ANALYZE says the run of `sql` took
fn paths(db: &Database, sql: &str, pattern: &str) -> String {
    db.query(&format!("EXPLAIN ANALYZE {sql}"), (pattern,))
        .unwrap()
        .map(|row| row.unwrap().get::<String>(0).unwrap())
        .find(|line| line.trim_start().starts_with("Paths:"))
        .unwrap_or_default()
}

#[test]
fn a_like_literal_beside_a_parameter_without_a_range_is_read() {
    let db = open("like_param_explain_unbounded");
    let sql = "SELECT id FROM t WHERE name LIKE $1 AND name LIKE 'n1%'";
    let read = paths(&db, sql, "n1\u{10FFFF}%");
    assert!(read.contains("scan.index"), "{read}");
}

#[test]
fn a_parameter_without_a_prefix_leaves_the_other_reads() {
    let db = open("like_param_explain_other_reads");
    let sql = "SELECT id FROM t WHERE name LIKE $1 AND v > 98";
    let read = paths(&db, sql, "%son");
    assert!(read.contains("scan.index"), "{read}");
}
