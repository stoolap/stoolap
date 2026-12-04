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

//! `column <> value` on an indexed column: the two ranges around the value
//! are read when it holds most of the rows, a scan reads them otherwise

use stoolap::Database;

const READ: &str = "Index t_status (status <> as two ranges, if the value holds most rows)";

/// `t` with an index on `status`, and `u` with the same rows and none, the
/// answers' oracle: 'done' holds 90 rows, 'open' 8, NULL 2
fn open(dsn: &str) -> Database {
    let db = Database::open(dsn).unwrap();
    for table in ["t", "u"] {
        db.execute(
            &format!("CREATE TABLE {table} (id INTEGER PRIMARY KEY, status TEXT, v INTEGER)"),
            (),
        )
        .unwrap();
        db.execute(
            &format!(
                "INSERT INTO {table} SELECT value, CASE WHEN value % 50 = 0 THEN NULL \
                 WHEN value % 10 = 0 THEN 'open' ELSE 'done' END, value % 7 \
                 FROM generate_series(1, 100)"
            ),
            (),
        )
        .unwrap();
    }
    db.execute("CREATE INDEX t_status ON t (status)", ())
        .unwrap();
    db
}

fn ids(db: &Database, sql: &str, value: &str) -> Vec<i64> {
    db.query(sql, (value,))
        .unwrap()
        .map(|row| row.unwrap().get::<i64>(0).unwrap())
        .collect()
}

fn lines(db: &Database, sql: &str, value: &str) -> Vec<String> {
    db.query(sql, (value,))
        .unwrap()
        .map(|row| row.unwrap().get::<String>(0).unwrap())
        .map(|line| line.trim().to_string())
        .collect()
}

const STATEMENTS: [&str; 6] = [
    "SELECT id FROM {t} WHERE status <> $1 ORDER BY id",
    "SELECT id FROM {t} WHERE status <> $1 AND v = 3 ORDER BY id",
    "SELECT id FROM {t} WHERE status <> $1 AND status > 'a' ORDER BY id",
    "SELECT id FROM {t} WHERE status <> $1 OR id = 7 ORDER BY id",
    "SELECT id FROM {t} WHERE $1 <> status ORDER BY id",
    "SELECT id FROM {t} WHERE status <> 'done' AND status <> $1 ORDER BY id",
];

fn assert_answers_as_a_scan(db: &Database) {
    for statement in STATEMENTS {
        for value in ["done", "open", "absent", ""] {
            let read = ids(db, &statement.replace("{t}", "t"), value);
            let scanned = ids(db, &statement.replace("{t}", "u"), value);
            assert_eq!(read, scanned, "{statement} with {value:?}");
        }
    }
}

#[test]
fn a_not_equal_answers_as_a_scan_does() {
    let db = open("memory://not_equal_answers");
    assert_answers_as_a_scan(&db);
    let null: Vec<i64> = db
        .query("SELECT id FROM t WHERE status <> NULL", ())
        .unwrap()
        .map(|row| row.unwrap().get::<i64>(0).unwrap())
        .collect();
    assert!(null.is_empty());
}

#[test]
fn a_not_equal_answers_as_a_scan_does_over_sealed_rows() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(&format!("file://{}", dir.path().display()));
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    // Hot rows beside the sealed ones, one of them a sealed row's new version
    for table in ["t", "u"] {
        db.execute(
            &format!("UPDATE {table} SET status = 'open' WHERE id = 1"),
            (),
        )
        .unwrap();
        db.execute(
            &format!("INSERT INTO {table} VALUES (101, 'done', 3), (102, 'late', 3)"),
            (),
        )
        .unwrap();
    }
    assert_answers_as_a_scan(&db);
}

#[test]
fn a_transaction_reads_its_own_rows_beside_the_ranges() {
    let db = open("memory://not_equal_own_rows");
    db.execute("BEGIN", ()).unwrap();
    for table in ["t", "u"] {
        db.execute(
            &format!("INSERT INTO {table} VALUES (200, 'late', 1), (201, 'done', 1)"),
            (),
        )
        .unwrap();
        db.execute(
            &format!("UPDATE {table} SET status = 'done' WHERE id = 10"),
            (),
        )
        .unwrap();
        db.execute(&format!("DELETE FROM {table} WHERE id = 20"), ())
            .unwrap();
    }
    assert_answers_as_a_scan(&db);
    db.execute("ROLLBACK", ()).unwrap();
}

#[test]
fn a_write_by_a_not_equal_changes_the_rows_a_scan_would() {
    let db = open("memory://not_equal_writes");
    for value in ["done", "open"] {
        for table in ["t", "u"] {
            db.execute(
                &format!("UPDATE {table} SET v = v + 1 WHERE status <> $1"),
                (value,),
            )
            .unwrap();
        }
        let sql = "SELECT id FROM {t} WHERE $1 = $1 ORDER BY v, id";
        assert_eq!(
            ids(&db, &sql.replace("{t}", "t"), value),
            ids(&db, &sql.replace("{t}", "u"), value)
        );
    }
    for table in ["t", "u"] {
        db.execute(
            &format!("DELETE FROM {table} WHERE status <> $1"),
            ("done",),
        )
        .unwrap();
    }
    let sql = "SELECT id FROM {t} WHERE $1 = $1 ORDER BY id";
    assert_eq!(
        ids(&db, &sql.replace("{t}", "t"), ""),
        ids(&db, &sql.replace("{t}", "u"), "")
    );
}

#[test]
fn explain_shows_the_read_and_the_run_takes_it_only_for_the_common_value() {
    let db = open("memory://not_equal_explain");
    for sql in [
        "EXPLAIN SELECT id FROM t WHERE status <> $1",
        "EXPLAIN UPDATE t SET v = v WHERE status <> $1",
    ] {
        let plan = lines(&db, sql, "done");
        assert!(plan.iter().any(|line| line == READ), "{sql}: {plan:?}");
    }
    let paths = |value: &str| {
        lines(
            &db,
            "EXPLAIN ANALYZE SELECT id FROM t WHERE status <> $1",
            value,
        )
        .into_iter()
        .find(|line| line.starts_with("Paths:"))
        .unwrap_or_default()
    };
    // 'done' holds 90 of the 98 keyed rows: the 8 around it are read
    assert!(paths("done").contains("scan.index"), "{}", paths("done"));
    // 'open' holds 8: the 90 around it are a scan's
    assert!(paths("open").contains("scan.seq"), "{}", paths("open"));
}

#[test]
fn a_hash_or_boolean_index_is_not_read_for_a_not_equal() {
    let db = Database::open("memory://not_equal_kinds").unwrap();
    for sql in [
        "CREATE TABLE k (id INTEGER PRIMARY KEY, h TEXT, b BOOLEAN)",
        "CREATE INDEX k_h ON k (h) USING HASH",
        "CREATE INDEX k_b ON k (b)",
        "INSERT INTO k SELECT value, 'x', value % 10 = 0 FROM generate_series(1, 50)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    for sql in [
        "EXPLAIN SELECT id FROM k WHERE h <> 'x'",
        "EXPLAIN SELECT id FROM k WHERE b <> TRUE",
    ] {
        let plan = lines(&db, sql, "");
        assert!(
            plan.iter().any(|line| line.starts_with("SeqScan")),
            "{sql}: {plan:?}"
        );
    }
}
