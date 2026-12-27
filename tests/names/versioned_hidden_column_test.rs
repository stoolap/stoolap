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

//! A system-versioned table answers every statement that does not name its
//! hidden `valid_from` column as the same table without it does: the same
//! column names, the same rows and the same errors

use stoolap::Database;

const ROWS: [&str; 3] = [
    "INSERT INTO t VALUES (1, 'a', 10), (2, 'b', 20), (3, NULL, 30)",
    "INSERT INTO p VALUES (1, 10, 'x'), (2, 21, 'y'), (4, 40, 'z')",
    "INSERT INTO q VALUES (1, 'a', TRUE), (3, 'c', FALSE)",
];

/// Tables `t`, `p` and `q` and the views over them; `versioned` keeps the
/// history of `t` from its creation on and of `p` once it holds its rows
fn tables(db: &Database, versioned: bool, sealed: bool) {
    let mut setup = vec![format!(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT, n INTEGER){}",
        if versioned {
            " WITH SYSTEM VERSIONING"
        } else {
            ""
        }
    )];
    if !versioned {
        setup.push(
            "CREATE TABLE t_history (id INTEGER, name TEXT, n INTEGER, valid_from TIMESTAMP, \
             valid_to TIMESTAMP)"
                .to_string(),
        );
    }
    setup.extend(
        [
            "CREATE TABLE p (id INTEGER PRIMARY KEY, n INTEGER, kind TEXT)",
            "CREATE TABLE q (id INTEGER PRIMARY KEY, name TEXT, ok BOOLEAN)",
            "CREATE VIEW before_add AS SELECT * FROM p",
        ]
        .map(String::from),
    );
    setup.extend(ROWS.map(String::from));
    if sealed {
        setup.push("PRAGMA CHECKPOINT".to_string());
    }
    if versioned {
        setup.push("ALTER TABLE p ADD SYSTEM VERSIONING".to_string());
    }
    setup.push("CREATE VIEW after_add AS SELECT * FROM p JOIN q USING (id)".to_string());
    for sql in setup {
        db.execute(&sql, ())
            .unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
}

/// The names and the rows of a query, sorted unless it orders them, or its
/// error
fn answer(db: &Database, sql: &str) -> Result<(Vec<String>, Vec<String>), String> {
    let rows = db.query(sql, ()).map_err(|e| e.to_string())?;
    let names = rows.columns().to_vec();
    let mut answered = Vec::new();
    for row in rows {
        let row = row.map_err(|e| e.to_string())?;
        let cells = (0..row.len()).map(|at| format!("{:?}", row.get_value(at)));
        answered.push(cells.collect::<Vec<_>>().join(" | "));
    }
    if !sql.contains("ORDER BY") {
        answered.sort();
    }
    Ok((names, answered))
}

/// `check` over the versioned and the plain tables: in memory, in files and
/// with the rows sealed
fn each_layout(name: &str, check: impl Fn(&Database, &Database, &str)) {
    for layout in ["memory", "file", "sealed"] {
        let dirs = [(); 2].map(|_| tempfile::tempdir().unwrap());
        let [versioned, plain] =
            [(true, "versioned"), (false, "plain")].map(|(versioned, kind)| {
                let dsn = match layout {
                    "memory" => format!("memory://hidden_{name}_{kind}"),
                    _ => format!("file://{}", dirs[usize::from(versioned)].path().display()),
                };
                let db = Database::open(&dsn).unwrap();
                tables(&db, versioned, layout == "sealed");
                db
            });
        check(&versioned, &plain, layout);
    }
}

const STARS: &[&str] = &[
    "SELECT * FROM t",
    "SELECT * FROM t ORDER BY id DESC",
    "SELECT * FROM t WHERE id = 2",
    "SELECT * FROM t WHERE n > 10 LIMIT 1",
    "SELECT t.* FROM t",
    "SELECT x.*, x.id + 1 AS next FROM t x",
    "SELECT *, id FROM t",
    "SELECT * FROM p",
    "SELECT * FROM p WHERE n > 10",
    "SELECT * FROM p WHERE n > 10 AND kind <> 'x'",
    "SELECT * FROM (SELECT * FROM p WHERE n > 15) s WHERE kind = 'y'",
    "SELECT * FROM p WHERE n > 15",
    "SELECT id FROM q WHERE EXISTS (SELECT * FROM p WHERE n > 16)",
    "SELECT * FROM p WHERE n > 16",
    "WITH c AS (SELECT * FROM p WHERE n > 17) SELECT COUNT(*) FROM c",
    "SELECT * FROM q JOIN (SELECT * FROM p WHERE n > 17) s ON s.id > q.id",
    "SELECT * FROM p WHERE n > 17",
    "SELECT * FROM p WHERE n > 18 UNION ALL SELECT * FROM p WHERE n > 18",
    "SELECT * FROM p WHERE n > 18",
    "SELECT DISTINCT * FROM p",
    "SELECT DISTINCT ON (n) * FROM p ORDER BY n, id",
    "SELECT * FROM p ORDER BY 2",
    "SELECT * FROM p ORDER BY 4",
    "SELECT *, ROW_NUMBER() OVER (ORDER BY id) AS r FROM p",
    "SELECT *, SUM(n) OVER (PARTITION BY kind) AS s FROM p ORDER BY id",
    "SELECT * FROM p GROUP BY id, n, kind",
    "SELECT p.*, COUNT(*) FROM p GROUP BY id, n, kind",
    "SELECT *, COUNT(*) FROM p",
    "SELECT *, COUNT(*) OVER () FROM p GROUP BY id",
    "SELECT * FROM p HAVING COUNT(*) > 0",
    "SELECT * FROM p HAVING id > 1",
    "SELECT * FROM t JOIN p USING (id) GROUP BY id",
    "SELECT * FROM t NATURAL JOIN p GROUP BY id",
    "SELECT id, COUNT(*) FROM t NATURAL JOIN p GROUP BY id",
    "SELECT n, MAX(id) FROM t x NATURAL JOIN t y GROUP BY n HAVING COUNT(*) = 1",
    "SELECT id FROM q WHERE EXISTS (SELECT * FROM p WHERE p.id = q.id GROUP BY id)",
    "SELECT * FROM (SELECT * FROM p) s GROUP BY id",
    "SELECT kind, COUNT(*) FROM (SELECT * FROM p) s GROUP BY kind",
    "SELECT COUNT(*) FROM p",
    "SELECT * FROM t JOIN p ON t.id = p.id",
    "SELECT * FROM t x JOIN t y ON x.id = y.id",
    "SELECT * FROM t x JOIN t y USING (id)",
    "SELECT * FROM t LEFT JOIN p ON t.id = p.id ORDER BY t.id",
    "SELECT * FROM t RIGHT JOIN p ON t.id = p.id",
    "SELECT * FROM t FULL JOIN p ON t.id = p.id",
    "SELECT * FROM t CROSS JOIN q",
    "SELECT * FROM t, p WHERE t.id = p.id",
    "SELECT p.* FROM t JOIN p ON t.id = p.id",
    "SELECT p.*, t.* FROM t JOIN p ON t.id = p.id ORDER BY p.id",
    "SELECT * FROM t JOIN p USING (id)",
    "SELECT * FROM t JOIN p USING (id, n)",
    "SELECT * FROM t LEFT JOIN p USING (id) ORDER BY id",
    "SELECT * FROM t FULL JOIN p USING (id)",
    "SELECT t.*, p.* FROM t FULL JOIN p USING (id)",
    "SELECT * FROM t NATURAL JOIN p",
    "SELECT * FROM t NATURAL LEFT JOIN p",
    "SELECT * FROM t NATURAL FULL JOIN p",
    "SELECT * FROM p NATURAL JOIN q",
    "SELECT * FROM t x NATURAL JOIN t y",
    "SELECT * FROM t NATURAL JOIN t_history",
    "SELECT * FROM t NATURAL LEFT JOIN t_history",
    "SELECT * FROM t_history NATURAL RIGHT JOIN t",
    "SELECT COUNT(*) FROM t NATURAL JOIN p",
    "SELECT id FROM t NATURAL JOIN p",
    "SELECT * FROM (SELECT id AS a FROM t) d NATURAL JOIN p",
    "SELECT * FROM t JOIN p ON t.id = p.id JOIN q ON q.id = p.id",
    "SELECT * FROM t JOIN p USING (id) JOIN q USING (id)",
    "SELECT * FROM t NATURAL JOIN q NATURAL JOIN p",
    "SELECT * FROM t NATURAL FULL JOIN p NATURAL FULL JOIN q",
    "SELECT * FROM q LEFT JOIN (t JOIN p ON t.id = p.id) ON q.id = t.id",
    "SELECT * FROM (SELECT * FROM t) s",
    "SELECT s.*, 1 AS one FROM (SELECT * FROM t WHERE id < 3) s",
    "SELECT * FROM (SELECT * FROM t JOIN p USING (id)) s",
    "SELECT * FROM (SELECT * FROM t LIMIT 2) s JOIN p ON p.id = s.id",
    "WITH c AS (SELECT * FROM p) SELECT * FROM c",
    "WITH c AS (SELECT * FROM p) SELECT * FROM c JOIN t USING (id)",
    "WITH c (a, b, d) AS (SELECT * FROM p) SELECT * FROM c",
    "WITH RECURSIVE c AS (SELECT * FROM p WHERE id = 1 UNION ALL \
     SELECT p.* FROM p JOIN c ON p.id = c.id + 1) SELECT * FROM c",
    "SELECT * FROM before_add",
    "SELECT * FROM before_add NATURAL JOIN t",
    "SELECT * FROM after_add",
    "SELECT * FROM after_add a JOIN before_add b ON a.id = b.id",
    "SELECT id FROM q WHERE EXISTS (SELECT * FROM t WHERE t.id = q.id)",
    "SELECT id FROM q WHERE (id, name) IN (SELECT id, name FROM t)",
    "SELECT id FROM q WHERE id IN (SELECT * FROM t)",
    "SELECT (SELECT * FROM t WHERE id = 1) AS one",
    "SELECT * FROM p UNION SELECT * FROM p ORDER BY id",
    "SELECT * FROM t UNION ALL SELECT id, kind, n FROM p",
    "SELECT * FROM t UNION SELECT * FROM q",
    "SELECT * FROM p EXCEPT SELECT * FROM p WHERE id = 1",
    "SELECT * FROM p INTERSECT SELECT * FROM p WHERE id = 1",
    "SELECT * FROM t WHERE id = 1 AND name = 'a' ORDER BY n LIMIT 1 OFFSET 0",
    "SELECT * FROM p AS OF TIMESTAMP '2200-01-01 00:00:00'",
    "SELECT * FROM p AS OF TIMESTAMP '2200-01-01 00:00:00' o JOIN t ON t.id = o.id",
    "SELECT rowid, * FROM p",
    "SELECT * FROM t_history",
    "SELECT * FROM nowhere",
    "SELECT nowhere.* FROM t",
    "DESCRIBE p",
    "DESCRIBE q",
];

#[test]
fn a_star_and_a_natural_join_answer_as_over_the_table_without_the_column() {
    let wrong = std::cell::RefCell::new(Vec::new());
    each_layout("stars", |versioned, plain, layout| {
        let mut wrong = wrong.borrow_mut();
        for sql in STARS {
            let expected = answer(plain, sql);
            for turn in ["first", "second", "third"] {
                let answered = answer(versioned, sql);
                if answered != expected {
                    wrong.push(format!(
                        "{layout}, {turn} {sql}\n  {answered:?}\n  instead of\n  {expected:?}"
                    ));
                    break;
                }
            }
        }
    });
    let wrong = wrong.into_inner();
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_prepared_star_shows_the_column_neither_before_nor_after_the_table_takes_it() {
    let db = Database::open("memory://hidden_prepared").unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1, 10), (2, 20)", ())
        .unwrap();
    let stars = [
        "SELECT * FROM t WHERE id >= $1",
        "SELECT * FROM t WHERE id = $1 OR id = 2",
        "SELECT * FROM t x JOIN t y USING (id) WHERE id >= $1",
        "SELECT * FROM (SELECT * FROM t) s WHERE id >= $1",
        "SELECT * FROM t x NATURAL JOIN t y WHERE id >= $1",
    ];
    let prepared = stars.map(|sql| (sql, db.prepare(sql).unwrap()));
    let shown = |when: &str, table_has_it: bool| {
        for (sql, statement) in &prepared {
            for _ in 0..3 {
                let rows = statement.query((1i64,)).unwrap();
                assert!(
                    !rows
                        .columns()
                        .iter()
                        .any(|name| name.contains("valid_from")),
                    "{when}: {sql} names {:?}",
                    rows.columns()
                );
                let width = rows.columns().len();
                let rows: Vec<_> = rows.map(|row| row.unwrap()).collect();
                assert_eq!(rows.len(), 2, "{when}: {sql}");
                assert!(rows.iter().all(|row| row.len() == width), "{when}: {sql}");
            }
        }
        let named = db.query("SELECT valid_from FROM t", ()).map(|_| ());
        assert_eq!(named.is_ok(), table_has_it, "{when}: {named:?}");
    };
    shown("before", false);
    db.execute("ALTER TABLE t ADD SYSTEM VERSIONING", ())
        .unwrap();
    shown("while versioned", true);
    db.execute("ALTER TABLE t DROP SYSTEM VERSIONING", ())
        .unwrap();
    shown("after", false);
}

#[test]
fn the_column_is_read_by_its_name() {
    each_layout("named", |versioned, _, layout| {
        for (sql, names) in [
            ("SELECT *, valid_from FROM p", "id n kind valid_from"),
            ("SELECT valid_from, p.* FROM p", "valid_from id n kind"),
            (
                "SELECT * FROM (SELECT id, valid_from FROM p) s",
                "id valid_from",
            ),
            (
                "WITH c AS (SELECT id, valid_from FROM p) SELECT * FROM c",
                "id valid_from",
            ),
            (
                "SELECT t.id, p.valid_from FROM t JOIN p ON t.id = p.id",
                "id valid_from",
            ),
        ] {
            let (answered, rows) = answer(versioned, sql).unwrap();
            assert_eq!(answered.join(" "), names, "{layout}: {sql}");
            assert!(
                rows.iter().all(|row| row.contains("Timestamp(")),
                "{layout}: {sql} gives {rows:?}"
            );
        }
        // Every row the table held when its history began, from one stamp
        for (sql, expected) in [
            ("SELECT COUNT(DISTINCT valid_from) FROM p", 1),
            (
                "SELECT COUNT(*) FROM p WHERE valid_from <= NOW() AND valid_from > \
                 NOW() - INTERVAL '1 hour'",
                3,
            ),
            ("SELECT COUNT(*) FROM p WHERE valid_from IS NULL", 0),
            (
                "SELECT COUNT(*) FROM p x JOIN p y ON x.valid_from = y.valid_from",
                9,
            ),
        ] {
            let count: i64 = versioned.query_one(sql, ()).unwrap();
            assert_eq!(count, expected, "{layout}: {sql}");
        }
        let both = "SELECT valid_from FROM t JOIN p ON t.id = p.id";
        let error = answer(versioned, both).unwrap_err();
        assert!(error.contains("ambiguous"), "{layout}: {both}: {error}");
    });
}

#[test]
fn a_write_without_a_column_list_takes_the_shown_columns() {
    each_layout("writes", |versioned, plain, layout| {
        let steps = [
            "INSERT INTO p VALUES (5, 50, 'v')",
            "INSERT INTO p VALUES (6, 60)",
            "INSERT INTO p VALUES (7, 70, 'v', NULL)",
            "INSERT INTO p SELECT id + 10, n, name FROM t",
            "INSERT INTO p SELECT * FROM t_history",
            "INSERT INTO t SELECT * FROM t WHERE id > 100",
            "INSERT INTO p VALUES (1, 11, 'u') ON DUPLICATE KEY UPDATE n = n + 1",
            "INSERT INTO p VALUES (2, 11, 'u') ON CONFLICT (id) DO UPDATE SET n = excluded.n",
            "CREATE TABLE made AS SELECT * FROM p",
            "INSERT INTO made SELECT * FROM p",
        ];
        for sql in steps {
            let outcome = |db: &Database| db.execute(sql, ()).map_err(|e| e.to_string());
            assert_eq!(outcome(versioned), outcome(plain), "{layout}: {sql}");
        }
        for sql in [
            "SELECT * FROM p",
            "SELECT * FROM made",
            "DESCRIBE made",
            "INSERT INTO p VALUES (8, 80, 'r') RETURNING *",
            "INSERT INTO p SELECT id + 20, n, name FROM t RETURNING *, id + 1 AS next",
            "UPDATE p SET n = 0 WHERE id = 8 RETURNING *",
            "UPDATE p SET id = 9 WHERE id = 8 RETURNING *",
            "DELETE FROM p WHERE id > 8 RETURNING *",
            "SELECT * FROM p",
        ] {
            assert_eq!(
                answer(versioned, sql),
                answer(plain, sql),
                "{layout}: {sql}"
            );
        }
    });
}

#[test]
fn a_write_and_returning_cannot_name_the_column() {
    each_layout("refused", |versioned, _, layout| {
        let before = answer(versioned, "SELECT *, valid_from FROM p").unwrap();
        for sql in [
            "INSERT INTO p (id, valid_from) VALUES (9, NOW())",
            "INSERT INTO p (id, VALID_FROM) SELECT id + 50, NOW() FROM t",
            "INSERT INTO p (id) VALUES (1) ON DUPLICATE KEY UPDATE valid_from = NOW()",
            "INSERT INTO p (id) VALUES (1) ON CONFLICT (id) DO UPDATE SET valid_from = NOW()",
            "UPDATE p SET valid_from = NOW()",
            "UPDATE p SET n = 1, valid_from = NULL WHERE id = 1",
            "INSERT INTO p VALUES (9, 1, 'a') RETURNING valid_from",
            "INSERT INTO p VALUES (9, 1, 'a') RETURNING id, p.valid_from",
            "INSERT INTO p SELECT id + 50, n, name FROM t RETURNING valid_from IS NULL",
            "UPDATE p SET n = 1 RETURNING COALESCE(valid_from, NOW())",
            "DELETE FROM p RETURNING *, valid_from",
        ] {
            let error = versioned
                .query(sql, ())
                .map(|_| ())
                .expect_err(sql)
                .to_string();
            assert!(
                error.contains("'valid_from'") && error.contains("system versioning"),
                "{layout}: {sql}: {error}"
            );
        }
        let after = answer(versioned, "SELECT *, valid_from FROM p").unwrap();
        assert_eq!(after, before, "{layout}");
    });
}

#[test]
fn a_row_its_transaction_wrote_has_no_time_yet() {
    each_layout("own_rows", |db, _, layout| {
        let null = |id: i64| -> bool {
            db.query_one("SELECT valid_from IS NULL FROM p WHERE id = $1", (id,))
                .unwrap()
        };
        db.execute("BEGIN", ()).unwrap();
        assert!(!null(1), "{layout}");
        db.execute("UPDATE p SET n = n + 1 WHERE id = 1", ())
            .unwrap();
        db.execute("INSERT INTO p VALUES (9, 90, 'new')", ())
            .unwrap();
        assert_eq!([1, 2, 9].map(null), [true, false, true], "{layout}");
        db.execute("ROLLBACK", ()).unwrap();
        assert!(!null(1), "{layout}");

        db.execute("BEGIN", ()).unwrap();
        // Each row moves to the other's key: its old time stays behind
        db.execute("UPDATE p SET id = 3 - id WHERE id IN (1, 2)", ())
            .unwrap();
        assert_eq!([1, 2, 4].map(null), [true, true, false], "{layout}");
        let moved: i64 = db.query_one("SELECT n FROM p WHERE id = 1", ()).unwrap();
        assert_eq!(moved, 21, "{layout}");
        db.execute("ROLLBACK", ()).unwrap();
    });
}

/// Every other write that starts from the row as it was: the update arm of
/// an upsert, also one that changes the key, and a foreign key's action
#[test]
fn a_row_an_upsert_or_a_foreign_key_changed_has_no_time_yet() {
    for sealed in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(&format!("file://{}", dir.path().display())).unwrap();
        let mut setup = vec![
            "CREATE TABLE parent (id INTEGER PRIMARY KEY, code INTEGER UNIQUE)",
            "INSERT INTO parent VALUES (1, 10), (2, 20), (3, 30)",
            "CREATE TABLE c (id INTEGER PRIMARY KEY, code INTEGER REFERENCES parent(code) \
             ON UPDATE CASCADE ON DELETE SET NULL)",
            "INSERT INTO c VALUES (1, 10), (2, 20), (3, 30)",
            "CREATE TABLE k (id INTEGER PRIMARY KEY REFERENCES parent(id) ON UPDATE CASCADE)",
            "INSERT INTO k VALUES (1), (2)",
        ];
        if sealed {
            setup.push("PRAGMA CHECKPOINT");
        }
        setup.extend([
            "ALTER TABLE c ADD SYSTEM VERSIONING",
            "ALTER TABLE k ADD SYSTEM VERSIONING",
        ]);
        for sql in setup {
            db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
        }
        for (write, table, begun) in [
            ("UPDATE parent SET code = 11 WHERE id = 1", "c", &[2, 3][..]),
            ("DELETE FROM parent WHERE id = 3", "c", &[1, 2]),
            ("UPDATE parent SET id = 7 WHERE id = 1", "k", &[2]),
            (
                "INSERT INTO c VALUES (1, 20) ON DUPLICATE KEY UPDATE code = 20",
                "c",
                &[2, 3],
            ),
            (
                "INSERT INTO c VALUES (2, 10) ON CONFLICT (id) DO UPDATE SET code = \
                 excluded.code",
                "c",
                &[1, 3],
            ),
            (
                "INSERT INTO c VALUES (2, 10) ON CONFLICT (id) DO UPDATE SET id = 8",
                "c",
                &[1, 3],
            ),
        ] {
            db.execute("BEGIN", ()).unwrap();
            db.execute(write, ())
                .unwrap_or_else(|e| panic!("{write}: {e}"));
            let read = |has: &str| -> Vec<i64> {
                let sql = format!("SELECT id FROM {table} WHERE valid_from IS {has} ORDER BY id");
                let rows = db.query(&sql, ()).unwrap();
                rows.map(|row| row.unwrap().get(0).unwrap()).collect()
            };
            assert_eq!(read("NOT NULL"), begun, "{write}, sealed: {sealed}");
            assert_eq!(read("NULL").len(), 1, "{write}, sealed: {sealed}");
            db.execute("ROLLBACK", ()).unwrap();
        }
    }
}

#[test]
fn copy_reads_and_describes_the_shown_columns() {
    let dir = tempfile::tempdir().unwrap();
    let file = |name: &str, content: &str| {
        let path = dir.path().join(name);
        std::fs::write(&path, content).unwrap();
        path.display().to_string()
    };
    let bare = file("bare.csv", "10,1,a\n11,2,b\n");
    let headed = file("headed.csv", "kind,id,n\nc,12,3\n");
    let naming = file("naming.csv", "id,valid_from\n13,2020-01-01 00:00:00\n");
    let wide = file("wide.csv", "14,1,a,2020-01-01 00:00:00\n");
    let json = file("rows.json", "{\"id\": 15, \"n\": 4, \"kind\": \"j\"}\n");
    let json_naming = file(
        "naming.json",
        "{\"id\": 16, \"valid_from\": \"2020-01-01 00:00:00\"}\n",
    );
    each_layout("copy", |versioned, plain, layout| {
        for sql in [
            format!("COPY p FROM '{bare}' WITH (FORMAT CSV, HEADER false)"),
            format!("COPY p FROM '{headed}' WITH (FORMAT CSV, HEADER true)"),
            format!("COPY p FROM '{json}' WITH (FORMAT JSON)"),
            format!("COPY p FROM '{wide}' WITH (FORMAT CSV, HEADER false)"),
        ] {
            let outcome = |db: &Database| db.execute(&sql, ()).map_err(|e| e.to_string());
            assert_eq!(outcome(versioned), outcome(plain), "{layout}: {sql}");
        }
        for sql in [
            format!("COPY p FROM '{naming}' WITH (FORMAT CSV, HEADER true)"),
            format!("COPY p (id, valid_from) FROM '{naming}' WITH (FORMAT CSV, HEADER true)"),
            format!("COPY p FROM '{json_naming}' WITH (FORMAT JSON)"),
        ] {
            let error = versioned.execute(&sql, ()).unwrap_err().to_string();
            assert!(
                error.contains("'valid_from'") && error.contains("system versioning"),
                "{layout}: {sql}: {error}"
            );
        }
        let sql = "SELECT * FROM p";
        assert_eq!(answer(versioned, sql), answer(plain, sql), "{layout}");
    });
}

#[test]
fn show_create_table_shows_the_versioning_and_not_the_column() {
    each_layout("show", |versioned, plain, layout| {
        for table in ["t", "p"] {
            let sql = format!("SHOW CREATE TABLE {table}");
            let text = |db: &Database| -> String {
                let row = db.query(&sql, ()).unwrap().next().unwrap().unwrap();
                row.get(1).unwrap()
            };
            let expected = format!("{} WITH SYSTEM VERSIONING", text(plain));
            assert_eq!(text(versioned), expected, "{layout}: {table}");

            let again = Database::open_in_memory().unwrap();
            again.execute(&expected, ()).unwrap();
            let shown: String = again
                .query(&sql, ())
                .unwrap()
                .next()
                .unwrap()
                .unwrap()
                .get(1)
                .unwrap();
            assert_eq!(shown, expected, "{layout}: {table}");
        }
    });
}
