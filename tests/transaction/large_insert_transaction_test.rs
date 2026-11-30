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

//! A transaction that inserts hundreds of new rows reads, changes, deletes
//! and undoes them as it does a few

use stoolap::Database;

const TABLE: &str = "CREATE TABLE t (id INTEGER PRIMARY KEY, n INTEGER, k TEXT)";

fn open(name: &str) -> Database {
    let db = Database::open(&format!("memory://{name}")).unwrap();
    db.execute(TABLE, ()).unwrap();
    db
}

fn insert(db: &Database, from: i64, to: i64) {
    db.execute(
        &format!(
            "INSERT INTO t SELECT value, value, 'k_' || CAST(value AS TEXT) \
             FROM generate_series({from}, {to})"
        ),
        (),
    )
    .unwrap();
}

fn scalar(db: &Database, sql: &str) -> i64 {
    db.query_one(sql, ())
        .unwrap_or_else(|e| panic!("{sql}: {e}"))
}

fn ids(db: &Database, sql: &str) -> Vec<i64> {
    db.query(sql, ())
        .unwrap_or_else(|e| panic!("{sql}: {e}"))
        .map(|row| row.unwrap().get(0).unwrap())
        .collect()
}

#[test]
fn new_rows_updated_and_deleted_in_the_transaction_commit_as_changed() {
    let db = open("large_insert_changed");
    db.execute("CREATE INDEX t_n ON t (n)", ()).unwrap();
    db.execute("BEGIN", ()).unwrap();
    insert(&db, 1, 600);
    db.execute("UPDATE t SET n = n * 10 WHERE id IN (5, 400, 599)", ())
        .unwrap();
    db.execute("DELETE FROM t WHERE id IN (300, 550)", ())
        .unwrap();
    for at in ["before", "after"] {
        assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t"), 598, "{at} commit");
        assert_eq!(scalar(&db, "SELECT SUM(n) FROM t"), 188_486, "{at} commit");
        assert_eq!(ids(&db, "SELECT id FROM t WHERE n = 4000"), [400], "{at}");
        assert_eq!(ids(&db, "SELECT id FROM t WHERE n = 450"), [450], "{at}");
        assert_eq!(ids(&db, "SELECT id FROM t WHERE n = 400"), [] as [i64; 0]);
        assert_eq!(ids(&db, "SELECT id FROM t WHERE id = 550"), [] as [i64; 0]);
        if at == "before" {
            db.execute("COMMIT", ()).unwrap();
        }
    }
}

#[test]
fn an_index_read_in_the_transaction_finds_its_new_rows() {
    let db = open("large_insert_index_read");
    db.execute("CREATE INDEX t_n ON t (n)", ()).unwrap();
    db.execute("BEGIN", ()).unwrap();
    insert(&db, 1, 600);
    assert_eq!(ids(&db, "SELECT id FROM t WHERE n = 500"), [500]);
    db.execute("UPDATE t SET n = 9999 WHERE id = 450", ())
        .unwrap();
    assert_eq!(ids(&db, "SELECT id FROM t WHERE n = 9999"), [450]);
    assert_eq!(ids(&db, "SELECT id FROM t WHERE n = 450"), [] as [i64; 0]);
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t WHERE n > 590"), 11);
    db.execute("COMMIT", ()).unwrap();
}

#[test]
fn a_savepoint_rollback_takes_back_the_new_rows_and_changes_after_it() {
    let db = open("large_insert_savepoint");
    db.execute("BEGIN", ()).unwrap();
    insert(&db, 1, 400);
    db.execute("SAVEPOINT s", ()).unwrap();
    insert(&db, 401, 800);
    db.execute("UPDATE t SET n = -1 WHERE id IN (350, 700)", ())
        .unwrap();
    db.execute("DELETE FROM t WHERE id = 390", ()).unwrap();
    db.execute("ROLLBACK TO SAVEPOINT s", ()).unwrap();
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t"), 400);
    assert_eq!(scalar(&db, "SELECT n FROM t WHERE id = 350"), 350);
    assert_eq!(scalar(&db, "SELECT n FROM t WHERE id = 390"), 390);
    insert(&db, 401, 450);
    db.execute("COMMIT", ()).unwrap();
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t"), 450);
    assert_eq!(scalar(&db, "SELECT SUM(n) FROM t"), 101_475);
}

#[test]
fn a_rolled_back_transaction_leaves_its_new_rows_and_their_ids_free() {
    let db = open("large_insert_rollback");
    db.execute("BEGIN", ()).unwrap();
    insert(&db, 1, 600);
    db.execute("ROLLBACK", ()).unwrap();
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t"), 0);
    insert(&db, 1, 600);
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t"), 600);
}

#[test]
fn a_new_row_deleted_and_inserted_again_keeps_the_last_insert() {
    let db = open("large_insert_reinsert");
    db.execute("BEGIN", ()).unwrap();
    insert(&db, 1, 600);
    db.execute("DELETE FROM t WHERE id = 500", ()).unwrap();
    db.execute("INSERT INTO t VALUES (500, -5, 'again')", ())
        .unwrap();
    assert!(db
        .execute("INSERT INTO t VALUES (501, 0, 'x')", ())
        .is_err());
    db.execute("COMMIT", ()).unwrap();
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t"), 600);
    assert_eq!(scalar(&db, "SELECT n FROM t WHERE id = 500"), -5);
}

#[test]
fn a_unique_key_a_new_row_holds_refuses_another_row() {
    let db = open("large_insert_unique");
    db.execute("CREATE UNIQUE INDEX t_k ON t (k)", ()).unwrap();
    db.execute("BEGIN", ()).unwrap();
    insert(&db, 1, 600);
    assert!(db
        .execute("INSERT INTO t VALUES (1000, 0, 'k_500')", ())
        .is_err());
    db.execute("UPDATE t SET k = 'moved' WHERE id = 500", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1000, 0, 'k_500')", ())
        .unwrap();
    db.execute("COMMIT", ()).unwrap();
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t"), 601);
    assert_eq!(ids(&db, "SELECT id FROM t WHERE k = 'k_500'"), [1000]);
}

#[test]
fn an_id_another_session_commits_first_fails_the_large_insert() {
    let db = open("large_insert_conflict");
    let other = db.clone();
    db.execute("BEGIN", ()).unwrap();
    insert(&db, 1, 600);
    other
        .execute("INSERT INTO t VALUES (500, 0, 'other')", ())
        .unwrap();
    assert!(db.execute("COMMIT", ()).is_err());
    assert_eq!(scalar(&other, "SELECT COUNT(*) FROM t"), 1);
    assert_eq!(scalar(&other, "SELECT n FROM t WHERE id = 500"), 0);
}

#[test]
fn an_updated_new_row_whose_id_another_session_commits_first_fails_the_commit() {
    let db = open("large_insert_updated_conflict");
    let other = db.clone();
    db.execute("BEGIN", ()).unwrap();
    insert(&db, 1, 600);
    db.execute("UPDATE t SET n = -1 WHERE id = 500", ())
        .unwrap();
    other
        .execute("INSERT INTO t VALUES (500, 0, 'other')", ())
        .unwrap();
    assert!(db.execute("COMMIT", ()).is_err());
    assert_eq!(scalar(&other, "SELECT COUNT(*) FROM t"), 1);
}

#[test]
fn an_updated_new_row_a_savepoint_took_back_leaves_its_id_to_another_session() {
    let db = open("large_insert_updated_taken_back");
    let other = db.clone();
    db.execute("BEGIN", ()).unwrap();
    insert(&db, 1, 300);
    db.execute("SAVEPOINT s", ()).unwrap();
    insert(&db, 301, 600);
    db.execute("UPDATE t SET n = -1 WHERE id = 500", ())
        .unwrap();
    db.execute("ROLLBACK TO SAVEPOINT s", ()).unwrap();
    other
        .execute("INSERT INTO t VALUES (500, 0, 'other')", ())
        .unwrap();
    db.execute("COMMIT", ())
        .unwrap_or_else(|e| panic!("the commit met a row it took back: {e}"));
    assert_eq!(scalar(&db, "SELECT COUNT(*) FROM t"), 301);
    assert_eq!(scalar(&db, "SELECT n FROM t WHERE id = 500"), 0);
}
