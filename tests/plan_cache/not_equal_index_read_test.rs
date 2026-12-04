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

use crate::oracle;

const RECORDED: oracle::Answers = answers!("not_equal_index_read");
const RECORDED_WRITES: oracle::Answers = answers!("not_equal_index_writes");

const READ: &str = "Index t_status (status <> as two ranges, if the value holds most rows)";

/// `t` with an index on `status`, and `u` with the same rows and none, whose
/// scan confirms an answer before it is recorded: 'done' holds 90 rows,
/// 'open' 8, NULL 2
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

/// The column names, then the rows in the statement's order
fn answer(db: &Database, sql: &str, value: &str) -> Result<Vec<String>, String> {
    let rows = db.query(sql, (value,)).map_err(|e| e.to_string())?;
    let mut found = vec![format!("{:?}", rows.columns())];
    for row in rows {
        let row = row.map_err(|e| e.to_string())?;
        let values: Vec<_> = (0..row.len()).map(|i| row.get_value(i)).collect();
        found.push(format!("{values:?}"));
    }
    Ok(found)
}

fn lines(db: &Database, sql: &str, value: &str) -> Vec<String> {
    db.query(sql, (value,))
        .unwrap()
        .map(|row| row.unwrap().get::<String>(0).unwrap())
        .map(|line| line.trim().to_string())
        .collect()
}

const STATEMENTS: [&str; 6] = [
    "SELECT id, status FROM {t} WHERE status <> $1 ORDER BY id",
    "SELECT id, status FROM {t} WHERE status <> $1 AND v = 3 ORDER BY id",
    "SELECT id, status FROM {t} WHERE status <> $1 AND status > 'a' ORDER BY id",
    "SELECT id, status FROM {t} WHERE status <> $1 OR id = 7 ORDER BY id",
    "SELECT id, status FROM {t} WHERE $1 <> status ORDER BY id",
    "SELECT id, status FROM {t} WHERE status <> 'done' AND status <> $1 ORDER BY id",
];

/// What is wrong with `db`'s answers to the statements in `context`
fn check_answers(db: &Database, context: &str, wrong: &mut Vec<String>) {
    for statement in STATEMENTS {
        for value in ["done", "open", "absent", ""] {
            let sql = statement.replace("{t}", "t");
            let key = format!("{context}: {sql} with {value:?}");
            let got = answer(db, &sql, value);
            let twin = || answer(db, &statement.replace("{t}", "u"), value);
            wrong.extend(oracle::check_confirmed(&RECORDED, &key, &got, twin));
        }
    }
}

#[test]
fn a_not_equal_gives_its_recorded_answers() {
    let mut wrong = Vec::new();

    let db = open("memory://not_equal_answers");
    check_answers(&db, "memory", &mut wrong);
    let sql = "SELECT id FROM t WHERE status <> NULL AND $1 = $1";
    let got = answer(&db, sql, "");
    wrong.extend(oracle::check_confirmed(&RECORDED, sql, &got, || {
        answer(&db, &sql.replace(" t ", " u "), "")
    }));

    // Hot rows beside sealed ones, one of them a sealed row's new version
    let dir = tempfile::tempdir().unwrap();
    let db = open(&format!("file://{}", dir.path().display()));
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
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
    check_answers(&db, "sealed", &mut wrong);

    // A transaction's own rows beside the ranges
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
    check_answers(&db, "transaction", &mut wrong);
    db.execute("ROLLBACK", ()).unwrap();

    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_write_by_a_not_equal_leaves_its_recorded_rows() {
    let db = open("memory://not_equal_writes");
    let mut wrong = Vec::new();
    let state = "SELECT id, status, v FROM {t} WHERE $1 = $1 ORDER BY id";
    let mut check = |step: &str| {
        let got = answer(&db, &state.replace("{t}", "t"), "");
        let key = format!("after {step}");
        let twin = || answer(&db, &state.replace("{t}", "u"), "");
        wrong.extend(oracle::check_confirmed(&RECORDED_WRITES, &key, &got, twin));
    };
    for value in ["done", "open"] {
        for table in ["t", "u"] {
            db.execute(
                &format!("UPDATE {table} SET v = v + 1 WHERE status <> $1"),
                (value,),
            )
            .unwrap();
        }
        check(&format!("UPDATE WHERE status <> {value:?}"));
    }
    for table in ["t", "u"] {
        db.execute(
            &format!("DELETE FROM {table} WHERE status <> $1"),
            ("done",),
        )
        .unwrap();
    }
    check("DELETE WHERE status <> \"done\"");
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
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
