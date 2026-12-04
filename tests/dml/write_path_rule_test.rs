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

//! A write never stores a row a constraint would refuse: a constraint is
//! kept and enforced or refused when it is declared, and an evaluation
//! error is the statement's error on every write path

use stoolap::{Database, Value};

fn count(db: &Database, sql: &str) -> i64 {
    db.query_one(sql, ()).unwrap()
}

#[test]
fn add_column_refuses_the_constraints_it_cannot_keep() {
    let db = Database::open("memory://write_path_add_column").unwrap();
    db.execute("CREATE TABLE p (id INTEGER PRIMARY KEY)", ())
        .unwrap();
    db.execute("CREATE TABLE c (id INTEGER PRIMARY KEY, v INTEGER)", ())
        .unwrap();
    db.execute("INSERT INTO c VALUES (1, 1)", ()).unwrap();
    let mut wrong = Vec::new();
    for constraint in [
        "UNIQUE",
        "PRIMARY KEY",
        "AUTO_INCREMENT",
        "REFERENCES p(id)",
    ] {
        let sql = format!("ALTER TABLE c ADD COLUMN w INTEGER {constraint}");
        if db.execute(&sql, ()).is_ok() {
            wrong.push(format!("{sql}: accepted"));
            db.execute("ALTER TABLE c DROP COLUMN w", ()).unwrap();
        }
    }
    // Nothing changed: the table still takes rows of two columns
    db.execute("INSERT INTO c VALUES (2, 1)", ()).unwrap();
    db.execute("ALTER TABLE c ADD COLUMN w INTEGER NOT NULL DEFAULT 2", ())
        .unwrap();
    assert_eq!(count(&db, "SELECT SUM(w) FROM c"), 4);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_check_that_fails_to_evaluate_fails_the_update() {
    let db = Database::open("memory://write_path_check_error").unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER CHECK (v * 9223372036854775807 < 10))",
        (),
    )
    .unwrap();
    db.execute("INSERT INTO t VALUES (1, 0)", ()).unwrap();
    assert!(
        db.execute("INSERT INTO t VALUES (2, 2)", ()).is_err(),
        "INSERT raises the CHECK's overflow"
    );
    assert!(
        db.execute("UPDATE t SET v = 2 WHERE id = 1", ()).is_err(),
        "UPDATE raises the CHECK's overflow"
    );
    assert_eq!(count(&db, "SELECT SUM(v) FROM t"), 0, "no row took 2");
}

#[test]
fn copy_raises_a_default_error_only_for_rows_that_take_it() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open("memory://write_path_copy_default").unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER DEFAULT (9223372036854775807 + 1))",
        (),
    )
    .unwrap();
    let with_v = dir.path().join("with_v.csv");
    std::fs::write(&with_v, "id,v\n1,5\n").unwrap();
    db.execute(
        &format!(
            "COPY t FROM '{}' WITH (FORMAT CSV, HEADER TRUE)",
            with_v.display()
        ),
        (),
    )
    .unwrap();
    let without_v = dir.path().join("without_v.csv");
    std::fs::write(&without_v, "id\n2\n").unwrap();
    let result = db.execute(
        &format!(
            "COPY t (id) FROM '{}' WITH (FORMAT CSV, HEADER TRUE)",
            without_v.display()
        ),
        (),
    );
    assert!(result.is_err(), "a row taking the failing default fails");
    assert_eq!(count(&db, "SELECT COUNT(*) FROM t"), 1);
    assert_eq!(
        count(&db, "SELECT COUNT(*) FROM t WHERE v IS NULL"),
        0,
        "no row stored the failing default as NULL"
    );
}

#[test]
fn copy_runs_a_volatile_default_for_each_row() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open("memory://write_path_copy_volatile").unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, r FLOAT DEFAULT (RANDOM()))",
        (),
    )
    .unwrap();
    let path = dir.path().join("ids.csv");
    let ids: Vec<String> = (1..=50).map(|i| i.to_string()).collect();
    std::fs::write(&path, format!("id\n{}\n", ids.join("\n"))).unwrap();
    db.execute(
        &format!(
            "COPY t (id) FROM '{}' WITH (FORMAT CSV, HEADER TRUE)",
            path.display()
        ),
        (),
    )
    .unwrap();
    assert!(
        count(&db, "SELECT COUNT(DISTINCT r) FROM t") > 1,
        "each row runs RANDOM() as INSERT does"
    );
}

#[test]
fn a_check_runs_on_a_null_value_and_only_a_null_result_passes() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open("memory://write_path_check_null").unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER CHECK (v IS NOT NULL), \
         w INTEGER CHECK (w > 0))",
        (),
    )
    .unwrap();
    db.execute("INSERT INTO t VALUES (1, 1, 1)", ()).unwrap();
    let mut wrong = Vec::new();
    for sql in [
        "INSERT INTO t VALUES (2, NULL, 1)",
        "INSERT INTO t (id, w) VALUES (3, 1)",
        "UPDATE t SET v = NULL WHERE id = 1",
        "INSERT INTO t VALUES (1, 1, 1) ON DUPLICATE KEY UPDATE v = NULL",
        "INSERT INTO t VALUES (6, NULL, 1) ON DUPLICATE KEY UPDATE v = 1",
    ] {
        if db.execute(sql, ()).is_ok() {
            wrong.push(format!("{sql}: accepted a NULL v"));
        }
    }
    let path = dir.path().join("null_v.csv");
    std::fs::write(&path, "id,v,w\n4,,1\n").unwrap();
    let copy = format!(
        "COPY t FROM '{}' WITH (FORMAT CSV, HEADER TRUE)",
        path.display()
    );
    if db.execute(&copy, ()).is_ok() {
        wrong.push("COPY: accepted a NULL v".to_string());
    }
    // A NULL w makes w > 0 NULL, which passes
    db.execute("INSERT INTO t VALUES (5, 5, NULL)", ()).unwrap();
    db.execute("UPDATE t SET w = NULL WHERE id = 1", ())
        .unwrap();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert_eq!(count(&db, "SELECT COUNT(*) FROM t WHERE v IS NULL"), 0);
}

#[test]
fn not_null_refuses_an_update_on_hot_and_sealed_rows() {
    let statements = [
        "UPDATE t SET v = NULL WHERE id = 1",
        "UPDATE t SET v = NULL WHERE k = 1",
        "UPDATE t SET v = NULLIF(v, 9) WHERE id = 1",
        "UPDATE t SET v = NULL",
        "UPDATE t SET v = CASE WHEN id = 2 THEN NULL ELSE 5 END",
        "UPDATE t SET v = NULL WHERE id IN (SELECT id FROM t WHERE k = 2)",
        "INSERT INTO t VALUES (1, 1, 1) ON CONFLICT (id) DO UPDATE SET v = NULL",
    ];
    let mut wrong = Vec::new();
    for sealed in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let dsn = format!("file://{}?checkpoint_on_close=off", dir.path().display());
        let db = Database::open(&dsn).unwrap();
        db.execute(
            "CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER, v INTEGER NOT NULL)",
            (),
        )
        .unwrap();
        db.execute("INSERT INTO t VALUES (1, 1, 9), (2, 2, 9)", ())
            .unwrap();
        if sealed {
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        }
        for sql in statements {
            if db.execute(sql, ()).is_ok() {
                wrong.push(format!("sealed={sealed} {sql}: accepted"));
            }
            if count(&db, "SELECT COUNT(*) FROM t WHERE v = 9") != 2 {
                wrong.push(format!("sealed={sealed} {sql}: changed a row"));
            }
        }
        let mut tx = db.begin().unwrap();
        tx.execute("UPDATE t SET v = 7 WHERE id = 1", ()).unwrap();
        for sql in [
            "UPDATE t SET v = NULL WHERE k = 1",
            "UPDATE t SET v = NULL WHERE k = 2",
        ] {
            if tx.execute(sql, ()).is_ok() {
                wrong.push(format!("sealed={sealed} in a transaction {sql}: accepted"));
            }
            let kept: i64 = tx
                .query_one(
                    "SELECT COUNT(*) FROM t WHERE v = 7 OR (id = 2 AND v = 9)",
                    (),
                )
                .unwrap();
            if kept != 2 {
                wrong.push(format!(
                    "sealed={sealed} in a transaction {sql}: changed a row"
                ));
            }
        }
        tx.commit().unwrap();
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_null_in_a_not_null_column_fails_with_the_not_null_error() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}?checkpoint_on_close=off", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, u TEXT UNIQUE, v TEXT NOT NULL)",
        (),
    )
    .unwrap();
    db.execute("INSERT INTO t VALUES (1, 'a', 'x')", ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db.execute("INSERT INTO t VALUES (2, 'b', 'y')", ())
        .unwrap();
    let path = dir.path().join("null_v.csv");
    std::fs::write(&path, "id,u,v\n5,e,\n").unwrap();
    let copy = format!(
        "COPY t FROM '{}' WITH (FORMAT CSV, HEADER TRUE)",
        path.display()
    );
    let statements = [
        ("INSERT INTO t VALUES (3, 'c', NULL)", "v"),
        ("INSERT INTO t (id, u) VALUES (3, 'c')", "v"),
        ("INSERT INTO t SELECT 3, 'c', NULL", "v"),
        ("UPDATE t SET v = NULL WHERE id = 1", "v"),
        ("UPDATE t SET v = NULL WHERE id = 2", "v"),
        (
            "INSERT INTO t VALUES (1, 'a', 'z') ON CONFLICT (id) DO UPDATE SET v = NULL",
            "v",
        ),
        (
            "INSERT INTO t VALUES (2, 'b', 'z') ON DUPLICATE KEY UPDATE v = NULL",
            "v",
        ),
        (copy.as_str(), "v"),
        ("INSERT INTO t VALUES (NULL, 'c', 'z')", "id"),
        ("INSERT INTO t (u, v) VALUES ('c', 'z')", "id"),
        ("UPDATE t SET id = NULL WHERE id = 1", "id"),
        ("UPDATE t SET id = NULL WHERE id = 2", "id"),
    ];
    let kept = ["1|a|x", "2|b|y"];
    let mut wrong = Vec::new();
    for (sql, refused) in statements {
        match db.execute(sql, ()) {
            Err(stoolap::Error::NotNullConstraint { column }) if column == refused => {}
            other => wrong.push(format!("{sql}: {other:?}")),
        }
    }
    assert_eq!(
        table_rows(db.query("SELECT * FROM t ORDER BY id", ())),
        kept
    );
    let mut tx = db.begin().unwrap();
    // COPY does not run inside a transaction
    for (sql, refused) in statements
        .iter()
        .filter(|(sql, _)| !sql.starts_with("COPY"))
    {
        match tx.execute(sql, ()) {
            Err(stoolap::Error::NotNullConstraint { column }) if column == *refused => {}
            other => wrong.push(format!("in a transaction {sql}: {other:?}")),
        }
    }
    assert_eq!(
        table_rows(tx.query("SELECT * FROM t ORDER BY id", ())),
        kept
    );
    tx.rollback().unwrap();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    db.execute(
        "CREATE TABLE a (id INTEGER PRIMARY KEY AUTO_INCREMENT, v TEXT)",
        (),
    )
    .unwrap();
    db.execute("INSERT INTO a VALUES (NULL, 'x')", ()).unwrap();
    assert_eq!(table_rows(db.query("SELECT * FROM a", ())), ["1|x"]);
}

fn table_rows(rows: stoolap::Result<stoolap::Rows>) -> Vec<String> {
    rows.unwrap()
        .map(|row| {
            let row = row.unwrap();
            (0..row.len())
                .map(|i| row.get_value(i).unwrap().to_string())
                .collect::<Vec<_>>()
                .join("|")
        })
        .collect()
}

#[test]
fn a_refused_row_fails_alike_whichever_layer_holds_the_key_it_repeats() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}?checkpoint_on_close=off", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    db.execute(
        "CREATE TABLE p (id INTEGER PRIMARY KEY, u TEXT UNIQUE, v TEXT NOT NULL)",
        (),
    )
    .unwrap();
    db.execute(
        "INSERT INTO p VALUES (1, 'a1', 'x'), (2, 'a2', 'x'), (3, 'a3', 'x'), (4, 'a4', 'x'), (5, 'a5', 'x')",
        (),
    )
    .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db.execute(
        "INSERT INTO p VALUES (11, 'b1', 'x'), (12, 'b2', 'x'), (13, 'b3', 'x'), (14, 'b4', 'x'), (15, 'b5', 'x')",
        (),
    )
    .unwrap();
    let before = table_rows(db.query("SELECT * FROM p ORDER BY id", ()));
    let mut wrong = Vec::new();
    for (sealed, hot) in [(1, 11), (2, 12), (3, 13), (4, 14), (5, 15)] {
        for key in [sealed, hot] {
            let sql = match key % 10 {
                1 => format!("INSERT INTO p VALUES ({key}, 'n', NULL) ON CONFLICT (id) DO UPDATE SET v = 'y'"),
                2 => format!("INSERT INTO p VALUES ({key}, 'n', NULL) ON DUPLICATE KEY UPDATE v = 'y'"),
                3 => format!("INSERT INTO p VALUES ({key}, 'n', NULL) ON CONFLICT (id) DO NOTHING"),
                4 => format!(
                    "INSERT INTO p VALUES (30, '{}{}', NULL) ON CONFLICT (u) DO UPDATE SET v = 'y'",
                    if key < 10 { 'a' } else { 'b' },
                    key % 10
                ),
                _ => format!("INSERT INTO p VALUES ({key}, 'n', NULL)"),
            };
            match db.execute(&sql, ()) {
                Err(stoolap::Error::NotNullConstraint { column }) if column == "v" => {}
                other => wrong.push(format!("{sql}: {other:?}")),
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    assert_eq!(
        table_rows(db.query("SELECT * FROM p ORDER BY id", ())),
        before
    );
    db.execute(
        "CREATE TABLE a (id INTEGER PRIMARY KEY AUTO_INCREMENT, v TEXT NOT NULL)",
        (),
    )
    .unwrap();
    db.execute("INSERT INTO a (v) VALUES ('x')", ()).unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db.execute(
        "INSERT INTO a VALUES (NULL, 'y') ON CONFLICT (id) DO UPDATE SET v = 'z'",
        (),
    )
    .unwrap();
    assert_eq!(
        table_rows(db.query("SELECT * FROM a ORDER BY id", ())),
        ["1|x", "2|y"]
    );
}

#[test]
fn a_reserved_key_fails_alike_whichever_layer_holds_the_value_it_repeats() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}?checkpoint_on_close=off", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    db.execute(
        "CREATE TABLE q (id INTEGER PRIMARY KEY, u TEXT UNIQUE, v TEXT)",
        (),
    )
    .unwrap();
    db.execute("INSERT INTO q VALUES (1, 'sealed', 'x')", ())
        .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db.execute("INSERT INTO q VALUES (2, 'hot', 'x')", ())
        .unwrap();
    let mut answers = Vec::new();
    for taken in ["sealed", "hot"] {
        for arm in ["DO UPDATE SET v = 'changed'", "DO NOTHING"] {
            let sql = format!("INSERT INTO q VALUES ($1, '{taken}', 'y') ON CONFLICT (u) {arm}");
            let answer = match db.execute(&sql, vec![Value::Integer(i64::MIN)]) {
                Ok(changed) => format!("changed {changed}"),
                Err(error) => format!("error {error}"),
            };
            answers.push((arm, answer));
        }
    }
    assert!(
        answers
            .iter()
            .all(|(_, answer)| answer.contains("reserved")),
        "{answers:?}"
    );
    assert_eq!(answers[0], answers[2], "{answers:?}");
    assert_eq!(answers[1], answers[3], "{answers:?}");
    assert_eq!(
        table_rows(db.query("SELECT * FROM q ORDER BY id", ())),
        ["1|sealed|x", "2|hot|x"]
    );
}

#[test]
fn the_last_auto_increment_id_is_taken_alike_whichever_layer_holds_the_conflict() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}?checkpoint_on_close=off", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    let mut answers = Vec::new();
    for (table, sealed) in [("ts", true), ("th", false)] {
        db.execute(
            &format!(
                "CREATE TABLE {table} (id INTEGER PRIMARY KEY AUTO_INCREMENT, u TEXT UNIQUE, v INTEGER)"
            ),
            (),
        )
        .unwrap();
        db.execute(
            &format!("INSERT INTO {table} VALUES (1, 'a', 0), (2, 'b', 0)"),
            (),
        )
        .unwrap();
        if sealed {
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        }
        db.execute(
            &format!("ALTER TABLE {table} AUTO_INCREMENT = 9223372036854775807"),
            (),
        )
        .unwrap();
        let upsert = db.execute(
            &format!(
                "INSERT INTO {table} (u, v) VALUES ('a', 1), ('b', 1) ON CONFLICT (u) DO UPDATE SET v = 1"
            ),
            (),
        );
        let answer = match upsert {
            Ok(changed) => format!("changed {changed}"),
            Err(error) => format!("error {error}"),
        };
        let rows = table_rows(db.query(&format!("SELECT * FROM {table} ORDER BY id"), ()));
        answers.push((answer, rows));
    }
    let left = (
        "error invalid argument: AUTO_INCREMENT counter exhausted for column 'id'".to_string(),
        vec!["1|a|0".to_string(), "2|b|0".to_string()],
    );
    assert_eq!(answers, [left.clone(), left], "sealed, then hot");
}

#[test]
fn a_refused_row_takes_an_id_alike_in_memory_and_in_a_file_without_volumes() {
    let dir = tempfile::tempdir().unwrap();
    let mut ids = Vec::new();
    for dsn in [
        "memory://write_path_refused_row_id".to_string(),
        format!("file://{}", dir.path().display()),
    ] {
        let db = Database::open(&dsn).unwrap();
        db.execute(
            "CREATE TABLE r (id INTEGER PRIMARY KEY AUTO_INCREMENT, v TEXT NOT NULL)",
            (),
        )
        .unwrap();
        assert!(db.execute("INSERT INTO r VALUES (NULL, NULL)", ()).is_err());
        db.execute("INSERT INTO r (v) VALUES ('x')", ()).unwrap();
        ids.push(table_rows(db.query("SELECT id FROM r", ())));
    }
    assert_eq!(ids, [["2"], ["2"]], "memory, then file");
}

#[test]
fn a_cascade_stores_the_parent_value_in_the_child_type_or_fails() {
    let db = Database::open("memory://write_path_cascade_type").unwrap();
    db.execute(
        "CREATE TABLE p (id INTEGER PRIMARY KEY, k FLOAT UNIQUE)",
        (),
    )
    .unwrap();
    db.execute(
        "CREATE TABLE c (id INTEGER PRIMARY KEY, \
         k INTEGER CHECK (k > 0) REFERENCES p(k) ON UPDATE CASCADE)",
        (),
    )
    .unwrap();
    db.execute("INSERT INTO p VALUES (1, 1.0), (2, 2.0)", ())
        .unwrap();
    db.execute("INSERT INTO c VALUES (1, 1), (2, 2)", ())
        .unwrap();
    let mut wrong = Vec::new();
    for sql in [
        "UPDATE p SET k = 1.5 WHERE id = 1",
        "UPDATE p SET k = 0.5 WHERE id = 2",
        "UPDATE p SET k = -1.0 WHERE id = 2",
    ] {
        if db.execute(sql, ()).is_ok() {
            wrong.push(format!("{sql}: accepted"));
        }
        let kept = count(
            &db,
            "SELECT COUNT(*) FROM p JOIN c ON c.id = p.id WHERE p.k = p.id AND c.k = c.id",
        );
        if kept != 2 {
            wrong.push(format!("{sql}: changed a row"));
        }
    }
    db.execute("UPDATE p SET k = 3.0 WHERE id = 1", ()).unwrap();
    let child: String = db
        .query_one("SELECT k || ' ' || TYPEOF(k) FROM c WHERE id = 1", ())
        .unwrap();
    assert_eq!(child, "3 INTEGER");
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
