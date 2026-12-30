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
//! column names, the same rows and the same errors, as recorded

use crate::oracle;
use stoolap::parser::ast::{Expression, Statement};
use stoolap::parser::Parser;
use stoolap::Database;

/// What the queries of [`STARS`] and [`REPEATED_NAMES`] answer
const RECORDED_STARS: oracle::Answers = answers!("versioned_stars");

/// What each write without a column list does, and what is read after it
const RECORDED_WRITES: oracle::Answers = answers!("versioned_writes");

/// What each COPY of the shown columns does, and what is read after them
const RECORDED_COPIES: oracle::Answers = answers!("versioned_copies");

const ROWS: [&str; 3] = [
    "INSERT INTO t VALUES (1, 'a', 10), (2, 'b', 20), (3, NULL, 30)",
    "INSERT INTO p VALUES (1, 10, 'x'), (2, 21, 'y'), (4, 40, 'z')",
    "INSERT INTO q VALUES (1, 'a', TRUE), (3, 'c', FALSE)",
];

/// Tables `t`, `p` and `q` and the views over them; `versioned` keeps the
/// history of `t` from its creation on and of `p` once it holds its rows.
/// An `added` layout gives `p` its last column after that, so the hidden
/// one is in the middle; a view made before it would ask to be made again
fn tables(db: &Database, versioned: bool, layout: &str) {
    let (added, sealed) = (layout.starts_with("added"), layout.ends_with("sealed"));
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
    let (p, p_rows) = match added {
        true => (
            "CREATE TABLE p (id INTEGER PRIMARY KEY, n INTEGER)",
            "INSERT INTO p VALUES (1, 10), (2, 21), (4, 40)",
        ),
        false => (
            "CREATE TABLE p (id INTEGER PRIMARY KEY, n INTEGER, kind TEXT)",
            ROWS[1],
        ),
    };
    setup.extend(
        [
            p,
            "CREATE TABLE q (id INTEGER PRIMARY KEY, name TEXT, ok BOOLEAN)",
            ROWS[0],
            p_rows,
            ROWS[2],
        ]
        .map(String::from),
    );
    let before_add = "CREATE VIEW before_add AS SELECT * FROM p".to_string();
    if !added {
        setup.push(before_add.clone());
    }
    if sealed {
        setup.push("PRAGMA CHECKPOINT".to_string());
    }
    if versioned {
        setup.push("ALTER TABLE p ADD SYSTEM VERSIONING".to_string());
    }
    if added {
        setup.extend(
            [
                "ALTER TABLE p ADD COLUMN kind TEXT",
                "UPDATE p SET kind = CASE id WHEN 1 THEN 'x' WHEN 2 THEN 'y' ELSE 'z' END",
            ]
            .map(String::from),
        );
        setup.push(before_add);
    }
    if added && sealed {
        setup.push("PRAGMA CHECKPOINT".to_string());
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

/// What is wrong with the names, types and rows `db` gives `sql`, or its
/// error, against those `answers` records under `key`
fn wrong_answer(answers: &oracle::Answers, db: &Database, key: &str, sql: &str) -> Option<String> {
    let answered = answer(db, sql).map(|(names, mut rows)| {
        rows.insert(0, names.join(" | "));
        rows
    });
    oracle::check_answer(answers, key, &answered)
}

/// What is wrong with the count of rows `sql` writes to `db`, or its error,
/// against what `answers` records under `key`
fn wrong_write(answers: &oracle::Answers, db: &Database, key: &str, sql: &str) -> Option<String> {
    let written = db.execute(sql, ()).map_err(|e| e.to_string());
    oracle::check_answer(answers, key, &written.map(|count| vec![count.to_string()]))
}

/// `check` over the versioned and the plain tables: in memory, in files and
/// with the rows sealed, with the hidden column last and in the middle
fn each_layout(name: &str, check: impl Fn(&Database, &Database, &str)) {
    for layout in ["memory", "file", "sealed", "added", "added sealed"] {
        let dirs = [(); 2].map(|_| tempfile::tempdir().unwrap());
        let [versioned, plain] =
            [(true, "versioned"), (false, "plain")].map(|(versioned, kind)| {
                let dsn = match layout {
                    "memory" => format!("memory://hidden_{name}_{kind}"),
                    _ => format!("file://{}", dirs[usize::from(versioned)].path().display()),
                };
                let db = Database::open(&dsn).unwrap();
                tables(&db, versioned, layout);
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

/// Stars over two columns that one name reads: a source's own two, two
/// sources', a merged column and another table's, a source's without a name;
/// and keys that name such a column, which no star makes an alias of
const REPEATED_NAMES: &[&str] = &[
    "SELECT b.* FROM p CROSS JOIN (SELECT 1 AS x, 2 AS x) b",
    "SELECT * FROM p CROSS JOIN (SELECT 1 AS x, 2 AS x) b",
    "SELECT p.* FROM p CROSS JOIN (SELECT 1 AS x, 2 AS x) b",
    "SELECT *, b.*, p.n + 1 AS m FROM p CROSS JOIN (SELECT 1 AS x, 2 AS x) b",
    "SELECT * FROM p CROSS JOIN (SELECT 1 AS \"X\", 2 AS x) b",
    "SELECT * FROM p CROSS JOIN (SELECT id, id FROM q ORDER BY id DESC LIMIT 1) b",
    "SELECT * FROM p CROSS JOIN (SELECT 1 AS x, 2 AS x UNION ALL SELECT 3, 4) b",
    "SELECT * FROM p CROSS JOIN (VALUES (1, 2)) AS b(x, x)",
    "SELECT * FROM p JOIN (SELECT 1 AS id, 5 AS x, 6 AS x) b USING (id)",
    "SELECT b.* FROM p JOIN (SELECT 1 AS id, 5 AS x, 6 AS x) b USING (id)",
    "SELECT * FROM p NATURAL JOIN (SELECT 1 AS id, 5 AS x, 6 AS x) b",
    "SELECT * FROM p NATURAL FULL JOIN (SELECT 1 AS id, 5 AS x, 6 AS x) b",
    "SELECT * FROM p LEFT JOIN (SELECT 1 AS id, 5 AS x, 6 AS x) b ON p.id = b.id ORDER BY p.id",
    "SELECT * FROM p x JOIN p y ON x.id = y.id CROSS JOIN (SELECT 1 AS x, 2 AS x) c",
    "WITH c AS (SELECT 1 AS x, 2 AS x) SELECT * FROM p CROSS JOIN c",
    "WITH c AS (SELECT 1 AS x, 2 AS x) SELECT c.* FROM p CROSS JOIN c",
    "WITH c AS (SELECT id AS x, n AS x FROM p) SELECT * FROM p CROSS JOIN c CROSS JOIN c e",
    "SELECT * FROM (SELECT * FROM p CROSS JOIN (SELECT 1 AS x, 2 AS x) b) s",
    "SELECT DISTINCT * FROM p CROSS JOIN (SELECT 1 AS x, 2 AS x) b",
    "SELECT DISTINCT ON (p.id) * FROM p CROSS JOIN (SELECT 1 AS x, 2 AS x) b ORDER BY p.id",
    "SELECT *, COUNT(*) OVER () AS c FROM p CROSS JOIN (SELECT 1 AS x, 2 AS x) b",
    "SELECT b.* FROM p CROSS JOIN (SELECT 1 AS x, 2 AS x) b UNION ALL SELECT 7, 8",
    "SELECT id FROM q WHERE EXISTS (SELECT * FROM p CROSS JOIN (SELECT q.id AS x, 2 AS x) b \
     WHERE p.id = q.id)",
    "SELECT * FROM p CROSS JOIN (SELECT 5 AS n)",
    "SELECT * FROM p CROSS JOIN (SELECT 1 AS x) CROSS JOIN (SELECT 2 AS x)",
    "SELECT * FROM (SELECT 1 AS x, 2 AS x) CROSS JOIN p",
    "SELECT * FROM p FULL JOIN (SELECT 2 AS id, 9 AS n) USING (id)",
    "SELECT * FROM p JOIN q USING (id) JOIN t ON t.id = p.id",
    "SELECT * FROM p LEFT JOIN q USING (id) JOIN t ON t.id < 2",
    "SELECT * FROM p RIGHT JOIN q USING (id) JOIN t ON t.id = q.id",
    "SELECT * FROM p FULL JOIN q USING (id) JOIN t ON t.id = 1",
    "SELECT * FROM p FULL JOIN (SELECT 1.5 AS id) f USING (id) JOIN t ON t.id = 1",
    "SELECT * FROM (SELECT 1 AS id) a FULL JOIN p USING (id) FULL JOIN q USING (id) \
     JOIN t ON t.id = 1",
    "SELECT * FROM p JOIN q USING (id) JOIN t ON t.id = p.id ORDER BY id",
    "SELECT * FROM p FULL JOIN q USING (id) JOIN t ON t.id = 1 ORDER BY id",
    "SELECT * FROM p FULL JOIN q USING (id) JOIN t ON t.id = 1 ORDER BY 1 DESC",
    "SELECT b.x FROM p CROSS JOIN (SELECT 1 AS x, 2 AS x) b",
    "SELECT * FROM p CROSS JOIN (SELECT 1 AS x, 2 AS x) b WHERE b.x = 1",
    "SELECT * FROM p CROSS JOIN (SELECT 1 AS x, 2 AS x) WHERE x = 1",
    "SELECT * FROM p JOIN (SELECT 1 AS x, 2 AS x) ON x = 1",
    "SELECT * FROM p CROSS JOIN (SELECT 5 AS n) WHERE n = 5",
    "SELECT * FROM p CROSS JOIN (SELECT 5 AS n) ORDER BY n",
    "SELECT b.* FROM p CROSS JOIN (SELECT 1 AS x, 2 AS x) b ORDER BY x",
    "SELECT b.* FROM p CROSS JOIN (SELECT 1 AS x, 2 AS x) b ORDER BY b.x",
    "SELECT b.* FROM p CROSS JOIN (SELECT 1 AS x, 2 AS x) b ORDER BY x + 1",
    "SELECT b.*, p.n AS x FROM p CROSS JOIN (SELECT 1 AS x, 2 AS x) b ORDER BY x DESC",
    "SELECT DISTINCT ON (x) b.* FROM p CROSS JOIN (SELECT 1 AS x, 2 AS x) b",
    "SELECT * FROM p JOIN t ON t.id = p.id ORDER BY \"p.id\"",
    "SELECT x FROM (SELECT * FROM p CROSS JOIN (SELECT 1 AS x, 2 AS x) b) s",
];

#[test]
fn a_star_and_a_natural_join_answer_as_over_the_table_without_the_column() {
    let wrong = std::cell::RefCell::new(Vec::new());
    each_layout("stars", |versioned, plain, layout| {
        let mut wrong = wrong.borrow_mut();
        for sql in STARS.iter().chain(REPEATED_NAMES) {
            let turns = [
                ("plain", plain),
                ("first", versioned),
                ("second", versioned),
                ("third", versioned),
            ];
            let failed = turns.iter().find_map(|(turn, db)| {
                let failure = wrong_answer(&RECORDED_STARS, db, sql, sql)?;
                Some(format!("{layout}, {turn}: {failure}"))
            });
            wrong.extend(failed);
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

/// The columns a view was made with are its own, whichever the table takes
/// later: a star that now gives one more asks for the view again, with a
/// history as without one
#[test]
fn a_view_made_before_a_column_was_added_answers_as_over_a_plain_table() {
    for (kind, history) in [("plain", ""), ("versioned", " WITH SYSTEM VERSIONING")] {
        let db = Database::open(&format!("memory://hidden_older_view_{kind}")).unwrap();
        for sql in [
            &format!("CREATE TABLE v (id INTEGER PRIMARY KEY, n INTEGER){history}"),
            "INSERT INTO v VALUES (1, 10), (2, 20)",
            "CREATE VIEW starred AS SELECT * FROM v",
            "CREATE VIEW named AS SELECT n, id FROM v",
            "ALTER TABLE v ADD COLUMN c INTEGER DEFAULT 5",
        ] {
            db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
        }
        let named = answer(&db, "SELECT * FROM named NATURAL JOIN v ORDER BY id").unwrap();
        assert_eq!(named.0, ["n", "id", "v.c"], "{kind}");
        assert_eq!(
            named.1,
            [
                "Some(Integer(10)) | Some(Integer(1)) | Some(Integer(5))",
                "Some(Integer(20)) | Some(Integer(2)) | Some(Integer(5))",
            ],
            "{kind}"
        );
        let error = answer(&db, "SELECT * FROM starred").unwrap_err();
        assert!(
            error.contains("'starred' has 2 columns but its query now gives 3"),
            "{kind}: {error}"
        );
        for sql in [
            "DROP VIEW starred",
            "CREATE VIEW starred AS SELECT * FROM v",
        ] {
            db.execute(sql, ()).unwrap();
        }
        let (names, rows) = answer(&db, "SELECT * FROM starred").unwrap();
        assert_eq!((names.join(" ").as_str(), rows.len()), ("id n c", 2));
    }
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
            for (kind, db) in [("plain", plain), ("versioned", versioned)] {
                let wrong = wrong_write(&RECORDED_WRITES, db, sql, sql);
                assert_eq!(wrong, None, "{layout}, {kind}");
            }
        }
        for (at, sql) in [
            "SELECT * FROM p",
            "SELECT * FROM made",
            "DESCRIBE made",
            "INSERT INTO p VALUES (8, 80, 'r') RETURNING *",
            "INSERT INTO p SELECT id + 20, n, name FROM t RETURNING *, id + 1 AS next",
            "UPDATE p SET n = 0 WHERE id = 8 RETURNING *",
            "UPDATE p SET id = 9 WHERE id = 8 RETURNING *",
            "DELETE FROM p WHERE id > 8 RETURNING *",
            "SELECT * FROM p",
        ]
        .into_iter()
        .enumerate()
        {
            for (kind, db) in [("plain", plain), ("versioned", versioned)] {
                let wrong = wrong_answer(&RECORDED_WRITES, db, &format!("{at}: {sql}"), sql);
                assert_eq!(wrong, None, "{layout}, {kind}");
            }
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
fn returning_cannot_read_the_written_rows_time_through_a_subquery() {
    each_layout("returning_outer_time", |db, _, layout| {
        let state = "SELECT *, valid_from FROM p ORDER BY id";
        let before = answer(db, state).unwrap();
        let mut failures = Vec::new();
        for prepared in [false, true] {
            for write in [
                "INSERT INTO p VALUES (9, 90, 'n')",
                "UPDATE p SET n = 90 WHERE id = 1",
                "DELETE FROM p WHERE id = 1",
            ] {
                for expr in [
                    "(SELECT p.valid_from)",
                    "(SELECT valid_from)",
                    "(SELECT (SELECT valid_from))",
                    "EXISTS (SELECT p.valid_from)",
                ] {
                    let sql = format!("{write} RETURNING {expr}");
                    db.execute("BEGIN", ()).unwrap();
                    let result = if prepared {
                        db.prepare(&sql).and_then(|stmt| stmt.query(()).map(|_| ()))
                    } else {
                        db.query(&sql, ()).map(|_| ())
                    };
                    let same = answer(db, state).unwrap() == before;
                    db.execute("ROLLBACK", ()).unwrap();
                    if !same
                        || !result.is_err_and(|e| {
                            let e = e.to_string();
                            e.contains("'valid_from'") && e.contains("system versioning")
                        })
                    {
                        failures.push(format!("{sql} (prepared={prepared}, unchanged={same})"));
                    }
                }
            }
        }
        assert!(failures.is_empty(), "{layout}: {failures:#?}");
    });
}

/// The parser refuses a qualifier that names no table; a statement whose
/// tree the application changed reaches the RETURNING with one
#[test]
fn returning_cannot_read_the_written_rows_time_under_an_unknown_qualifier() {
    each_layout("returning_qualifier", |db, plain, layout| {
        let state = "SELECT *, valid_from FROM p ORDER BY id";
        let before = answer(db, state).unwrap();
        for (write, ids) in [
            ("INSERT INTO p VALUES (9, 90, 'n')", Some("9")),
            (
                "INSERT INTO p SELECT id + 50, n, kind FROM p",
                Some("51 52 54"),
            ),
            (
                "INSERT INTO p VALUES (1, 90, 'n') ON CONFLICT (id) DO UPDATE SET n = 90",
                Some("1"),
            ),
            ("UPDATE p SET n = 90 WHERE id = 1", None),
            ("DELETE FROM p WHERE id = 1", None),
        ] {
            let sql = format!("{write} RETURNING bogus.valid_from");
            for refused in [
                db.query(&sql, ()).map(|_| ()),
                db.prepare(&sql).and_then(|stmt| stmt.query(()).map(|_| ())),
            ] {
                let error = refused.expect_err(&sql).to_string();
                assert!(error.contains("unknown table or alias 'bogus'"), "{error}");
            }
            let returned = |db: &Database, column: &str| {
                let sql = format!("{write} RETURNING p.id");
                let mut program = Parser::new(&sql).parse_program().unwrap();
                let items = match &mut program.statements[0] {
                    Statement::Insert(insert) => &mut insert.returning,
                    Statement::Update(update) => &mut update.returning,
                    Statement::Delete(delete) => &mut delete.returning,
                    other => panic!("{other}"),
                };
                let Expression::QualifiedIdentifier(name) = &mut items[0] else {
                    panic!("{sql}");
                };
                name.qualifier.value = "bogus".into();
                name.qualifier.value_lower = "bogus".into();
                name.name.value = column.into();
                name.name.value_lower = column.into();
                let mut tx = db.begin().unwrap();
                let rows = |rows: stoolap::Rows| {
                    rows.map(|row| {
                        let row = row.unwrap();
                        let cells = (0..row.len()).map(|at| row.get_value(at).unwrap().to_string());
                        cells.collect::<Vec<_>>().join(",")
                    })
                    .collect::<Vec<_>>()
                    .join(" ")
                };
                let state = "SELECT * FROM p ORDER BY id";
                let before = rows(tx.query(state, ()).unwrap());
                let answered = tx.query_prepared(&program.statements[0], ()).map(rows);
                let unchanged = rows(tx.query(state, ()).unwrap()) == before;
                tx.rollback().unwrap();
                (answered.map_err(|e| e.to_string()), unchanged)
            };
            for column in ["valid_from", "VALID_FROM"] {
                let (time, unchanged) = returned(db, column);
                let error = time.expect_err(&format!("{layout}: {write}: {column}"));
                assert!(
                    error.contains("'valid_from'") && error.contains("system versioning"),
                    "{layout}: {write}: {error}"
                );
                assert!(unchanged, "{layout}: {write}: {column}");
            }
            let shown = match ids {
                Some(ids) => (Ok(ids.to_string()), false),
                None => (
                    Err("invalid argument: unknown table or alias 'bogus'".to_string()),
                    true,
                ),
            };
            for db in [db, plain] {
                assert_eq!(returned(db, "id"), shown, "{layout}: {write}");
            }
        }
        assert_eq!(answer(db, state).unwrap(), before, "{layout}");
    });
}

#[test]
fn returning_can_read_the_time_of_a_subquerys_own_row() {
    each_layout("returning_inner_time", |db, _, layout| {
        for prepared in [false, true] {
            for write in [
                "INSERT INTO p VALUES (9, 90, 'n')",
                "UPDATE p SET n = 90 WHERE id = 1",
                "DELETE FROM p WHERE id = 1",
            ] {
                let sql = format!("{write} RETURNING (SELECT MAX(valid_from) FROM p) IS NOT NULL");
                db.execute("BEGIN", ()).unwrap();
                let result: bool = if prepared {
                    db.prepare(&sql).unwrap().query_one(()).unwrap()
                } else {
                    db.query_one(&sql, ()).unwrap()
                };
                db.execute("ROLLBACK", ()).unwrap();
                assert!(result, "{layout}: {sql} (prepared={prepared})");
            }
        }
    });
}

#[test]
fn only_returning_cannot_read_the_written_rows_time() {
    each_layout("returning_scope", |db, _, layout| {
        let statement = db
            .prepare(
                "UPDATE p SET n = CASE WHEN valid_from IS NOT NULL THEN 11 ELSE 12 END \
                 WHERE id = $1 AND valid_from IS NOT NULL RETURNING n",
            )
            .unwrap();
        assert_eq!(
            statement.query_one::<i64, _>((1_i64,)).unwrap(),
            11,
            "{layout}"
        );

        for expr in ["target.valid_from", "(SELECT target.valid_from)"] {
            let sql = format!("DELETE FROM p AS target WHERE target.id = 1 RETURNING {expr}");
            let error = db.query(&sql, ()).map(|_| ()).expect_err(&sql).to_string();
            assert!(
                error.contains("system versioning"),
                "{layout}: {sql}: {error}"
            );
        }
        assert_eq!(
            db.query_one::<i64, _>("SELECT n FROM p WHERE id = 1", ())
                .unwrap(),
            11
        );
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
            // The files' directory is another one in every run
            let key = sql.replace(&dir.path().display().to_string(), "");
            for (kind, db) in [("plain", plain), ("versioned", versioned)] {
                let wrong = wrong_write(&RECORDED_COPIES, db, &key, &sql);
                assert_eq!(wrong, None, "{layout}, {kind}");
            }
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
        for (kind, db) in [("plain", plain), ("versioned", versioned)] {
            let wrong = wrong_answer(&RECORDED_COPIES, db, sql, sql);
            assert_eq!(wrong, None, "{layout}, {kind}");
        }
    });
}

#[test]
fn show_create_table_shows_the_versioning_and_not_the_column() {
    each_layout("show", |versioned, _, layout| {
        for (table, expected) in [
            (
                "t",
                "CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT, n INTEGER) \
                 WITH SYSTEM VERSIONING",
            ),
            (
                "p",
                "CREATE TABLE p (id INTEGER PRIMARY KEY, n INTEGER, kind TEXT) \
                 WITH SYSTEM VERSIONING",
            ),
        ] {
            let text = |db: &Database| -> String {
                let sql = format!("SHOW CREATE TABLE {table}");
                let row = db.query(&sql, ()).unwrap().next().unwrap().unwrap();
                row.get(1).unwrap()
            };
            assert_eq!(text(versioned), expected, "{layout}: {table}");
            let again = Database::open_in_memory().unwrap();
            again.execute(expected, ()).unwrap();
            assert_eq!(text(&again), expected, "{layout}: {table}");
        }
    });
}
