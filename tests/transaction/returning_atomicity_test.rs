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

use std::sync::{Mutex, MutexGuard};

use stoolap::api::Transaction;
use stoolap::core::{Error, Result, Value};
use stoolap::functions::scalar::SleepFunction;
use stoolap::functions::{global_registry, FunctionInfo, ScalarFunction};
use stoolap::Database;

fn setup(name: &str) -> Database {
    let db = Database::open(&format!("memory://{name}")).unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1, 10), (2, 20)", ())
        .unwrap();
    db
}

fn values(db: &Database) -> Vec<(i64, i64)> {
    db.query("SELECT id, v FROM t ORDER BY id", ())
        .unwrap()
        .map(|row| {
            let row = row.unwrap();
            (row.get(0).unwrap(), row.get(1).unwrap())
        })
        .collect()
}

fn check_rollback(db: &Database, sql: &str) {
    let error = db.query(sql, ()).err().unwrap();
    assert!(
        error.to_string().contains("Invalid regular expression"),
        "{error}"
    );
    assert_eq!(values(db), [(1, 10), (2, 20)], "{sql}");
    let other = db.clone();
    assert_eq!(other.execute("UPDATE t SET v = v + 1", ()).unwrap(), 2);
    assert_eq!(values(db), [(1, 11), (2, 21)]);
}

#[test]
fn autocommit_insert_returning_error_rolls_back() {
    let db = setup("autocommit_insert_returning_error_rolls_back");
    check_rollback(&db, "INSERT INTO t VALUES (3, 30), (4, 40) RETURNING 'x' REGEXP CASE WHEN id = 4 THEN '[' ELSE 'x' END");
}

#[test]
fn autocommit_insert_select_returning_error_rolls_back() {
    let db = setup("autocommit_insert_select_returning_error_rolls_back");
    check_rollback(&db, "INSERT INTO t SELECT id + 2, v FROM t ORDER BY id RETURNING 'x' REGEXP CASE WHEN id = 4 THEN '[' ELSE 'x' END");
}

#[test]
fn autocommit_upsert_returning_error_rolls_back() {
    let db = setup("autocommit_upsert_returning_error_rolls_back");
    check_rollback(&db, "INSERT INTO t VALUES (1, 30), (2, 40) ON CONFLICT (id) DO UPDATE SET v = EXCLUDED.v RETURNING 'x' REGEXP CASE WHEN id = 2 THEN '[' ELSE 'x' END");
}

#[test]
fn autocommit_upsert_select_returning_error_rolls_back() {
    let db = setup("autocommit_upsert_select_returning_error_rolls_back");
    check_rollback(&db, "INSERT INTO t SELECT id, v + 20 FROM t ORDER BY id ON CONFLICT (id) DO UPDATE SET v = EXCLUDED.v RETURNING 'x' REGEXP CASE WHEN id = 2 THEN '[' ELSE 'x' END");
}

#[test]
fn autocommit_update_returning_error_rolls_back() {
    let db = setup("autocommit_update_returning_error_rolls_back");
    check_rollback(
        &db,
        "UPDATE t SET v = v + 20 RETURNING 'x' REGEXP CASE WHEN id = 2 THEN '[' ELSE 'x' END",
    );
}

#[test]
fn autocommit_delete_returning_error_rolls_back() {
    let db = setup("autocommit_delete_returning_error_rolls_back");
    check_rollback(
        &db,
        "DELETE FROM t RETURNING 'x' REGEXP CASE WHEN id = 2 THEN '[' ELSE 'x' END",
    );
}

#[test]
fn prepared_returning_error_leaves_autocommit_reusable() {
    let db = setup("prepared_returning_error_leaves_autocommit_reusable");
    let insert = db
        .prepare("INSERT INTO t VALUES ($1, $2) RETURNING id, v, 'x' REGEXP $3")
        .unwrap();
    for id in [3, 4] {
        let error = insert.query((id, id * 10, "[")).err().unwrap();
        assert!(
            error.to_string().contains("Invalid regular expression"),
            "{error}"
        );
        assert_eq!(values(&db), [(1, 10), (2, 20)]);
    }
    for id in [3, 4] {
        let mut rows = insert.query((id, id * 10, "x")).unwrap();
        let row = rows.next().unwrap().unwrap();
        assert_eq!(row.get::<i64>(0).unwrap(), id);
        assert_eq!(row.get::<i64>(1).unwrap(), id * 10);
        assert!(row.get::<bool>(2).unwrap());
        assert!(rows.next().is_none());
    }
    assert_eq!(values(&db), [(1, 10), (2, 20), (3, 30), (4, 40)]);
}

#[test]
fn failed_cold_delete_returning_restores_cascade_after_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}/returning", dir.path().display());
    {
        let db = Database::open(&dsn).unwrap();
        db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)", ())
            .unwrap();
        db.execute("CREATE TABLE children (id INTEGER PRIMARY KEY, parent_id INTEGER REFERENCES t(id) ON DELETE CASCADE)", ()).unwrap();
        db.execute("INSERT INTO t VALUES (1, 10), (2, 20)", ())
            .unwrap();
        db.execute("INSERT INTO children VALUES (1, 1), (2, 2)", ())
            .unwrap();
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        check_rollback(
            &db,
            "DELETE FROM t RETURNING 'x' REGEXP CASE WHEN id = 2 THEN '[' ELSE 'x' END",
        );
        assert_eq!(
            db.query_one::<i64, _>("SELECT COUNT(*) FROM children", ())
                .unwrap(),
            2
        );
    }
    let db = Database::open(&dsn).unwrap();
    assert_eq!(values(&db), [(1, 11), (2, 21)]);
    assert_eq!(
        db.query_one::<i64, _>("SELECT SUM(parent_id) FROM children", ())
            .unwrap(),
        3
    );
}

static HOOK_LOCK: Mutex<()> = Mutex::new(());
static HOOK_STATE: Mutex<(Option<Transaction>, usize)> = Mutex::new((None, 0));
/// A statement the competing transaction runs in the hook before it commits
static HOOK_SQL: Mutex<Option<&'static str>> = Mutex::new(None);

#[derive(Default)]
struct CommitDuringReturning;

impl ScalarFunction for CommitDuringReturning {
    fn name(&self) -> &str {
        "COMMIT_DURING_RETURNING"
    }

    fn info(&self) -> FunctionInfo {
        FunctionInfo {
            name: "COMMIT_DURING_RETURNING".into(),
            ..SleepFunction.info()
        }
    }

    fn evaluate(&self, args: &[Value]) -> Result<Value> {
        let transaction = {
            let mut state = HOOK_STATE.lock().unwrap();
            state.1 += 1;
            state.0.take()
        };
        if let Some(mut transaction) = transaction {
            if let Some(sql) = HOOK_SQL.lock().unwrap().take() {
                transaction.execute(sql, ()).unwrap();
            }
            transaction.commit().unwrap();
        }
        Ok(args[0].clone())
    }

    fn clone_box(&self) -> Box<dyn ScalarFunction> {
        Box::new(Self)
    }
}

struct ReturningHook {
    _serial: MutexGuard<'static, ()>,
}

impl ReturningHook {
    fn new(transaction: Transaction) -> Self {
        Self::running(transaction, None)
    }

    fn running(transaction: Transaction, sql: Option<&'static str>) -> Self {
        let serial = HOOK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        *HOOK_STATE.lock().unwrap() = (Some(transaction), 0);
        *HOOK_SQL.lock().unwrap() = sql;
        global_registry()
            .register_scalar::<CommitDuringReturning>()
            .unwrap();
        Self { _serial: serial }
    }

    fn calls(&self) -> usize {
        HOOK_STATE.lock().unwrap().1
    }
}

impl Drop for ReturningHook {
    fn drop(&mut self) {
        let transaction = HOOK_STATE.lock().unwrap().0.take();
        drop(transaction);
    }
}

/// With a function registered, an upsert refused at commit is not run
/// again, DO UPDATE no more than DO NOTHING: the refusing commit's error
/// is the answer, its RETURNING evaluated once and none of its rows kept
fn check_commit_conflict(name: &str, source: &str, upsert: bool) {
    let db = Database::open(&format!("memory://{name}")).unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, u INTEGER UNIQUE, v INTEGER)",
        (),
    )
    .unwrap();
    let mut competing = db.begin().unwrap();
    competing
        .execute("INSERT INTO t VALUES (1, 7, 50)", ())
        .unwrap();
    let hook = ReturningHook::new(competing);
    let action = if upsert {
        "DO UPDATE SET v = 20"
    } else {
        "DO NOTHING"
    };
    let returned = db.query(
        &format!(
            "INSERT INTO t {source} ON CONFLICT (u) {action} \
             RETURNING id, v, COMMIT_DURING_RETURNING(v)"
        ),
        (),
    );
    assert!(
        matches!(returned, Err(Error::UniqueConstraint { .. })),
        "{:?}",
        returned.err()
    );
    assert_eq!(hook.calls(), 1);
    assert_eq!(values(&db), [(1, 50)]);
}

#[test]
fn do_nothing_discards_prepared_returning_after_commit_conflict() {
    check_commit_conflict(
        "do_nothing_discards_prepared_returning_after_commit_conflict",
        "VALUES (2, 7, 10)",
        false,
    );
}

#[test]
fn select_do_nothing_discards_prepared_returning_after_commit_conflict() {
    check_commit_conflict(
        "select_do_nothing_discards_prepared_returning_after_commit_conflict",
        "SELECT 2, 7, 10",
        false,
    );
}

#[test]
fn upsert_discards_prepared_returning_after_commit_conflict() {
    check_commit_conflict(
        "upsert_discards_prepared_returning_after_commit_conflict",
        "VALUES (2, 7, 10)",
        true,
    );
}

#[test]
fn select_upsert_discards_prepared_returning_after_commit_conflict() {
    check_commit_conflict(
        "select_upsert_discards_prepared_returning_after_commit_conflict",
        "SELECT 2, 7, 10",
        true,
    );
}

/// Runs `sql` while a competing transaction holding `INSERT INTO t VALUES
/// (1, 7, 50)`, and then `hook_sql`, commits during its RETURNING
fn beside_a_competing_insert(
    name: &str,
    hook_sql: Option<&'static str>,
    sql: &str,
) -> (Database, Result<Vec<i64>>) {
    let db = Database::open(&format!("memory://{name}")).unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY AUTO_INCREMENT, u INTEGER UNIQUE, v INTEGER)",
        (),
    )
    .unwrap();
    let mut competing = db.begin().unwrap();
    if hook_sql.is_none() {
        competing
            .execute("INSERT INTO t VALUES (1, 7, 50)", ())
            .unwrap();
    }
    let hook = ReturningHook::running(competing, hook_sql);
    let returned = db.query(sql, ()).and_then(|rows| {
        rows.map(|row| row.and_then(|row| row.get::<i64>(0)))
            .collect::<Result<Vec<i64>>>()
    });
    assert!(
        hook.calls() > 0,
        "{name}: the competing insert did not commit: {returned:?}"
    );
    (db, returned)
}

#[test]
fn do_nothing_refused_at_commit_writes_none_of_its_rows_and_says_so() {
    for source in [
        "VALUES (1, 8, 10), (2, 9, 20)",
        "SELECT 1, 8, 10 UNION ALL SELECT 2, 9, 20",
    ] {
        let (db, returned) = beside_a_competing_insert(
            "do_nothing_refused_at_commit_writes_none_of_its_rows_and_says_so",
            None,
            &format!(
                "INSERT INTO t {source} ON CONFLICT (id) DO NOTHING \
                 RETURNING id, COMMIT_DURING_RETURNING(v)"
            ),
        );
        assert!(
            matches!(returned, Err(Error::PrimaryKeyConstraint { row_id: 1 })),
            "{source}: {returned:?}"
        );
        assert_eq!(values(&db), [(1, 50)], "{source}");
        db.close().unwrap();
    }
}

#[test]
fn an_upsert_refused_at_commit_on_a_key_its_target_does_not_name_is_not_run_again() {
    for source in ["VALUES (8, 10)", "SELECT 8, 10"] {
        let (db, returned) = beside_a_competing_insert(
            "an_upsert_refused_at_commit_on_a_key_its_target_does_not_name_is_not_run_again",
            Some("INSERT INTO t VALUES (1, 7, 50)"),
            &format!(
                "INSERT INTO t (u, v) {source} ON CONFLICT (u) DO UPDATE SET v = 99 \
                 RETURNING id, COMMIT_DURING_RETURNING(v)"
            ),
        );
        assert!(
            matches!(returned, Err(Error::PrimaryKeyConstraint { row_id: 1 })),
            "{source}: {returned:?}"
        );
        assert_eq!(values(&db), [(1, 50)], "{source}");
        db.close().unwrap();
    }
}

/// The two-row upsert of #1349, meeting the competing commit on its first
/// row: run once, so the function runs once per row, and refused with the
/// commit's error, writing nothing. Each source (VALUES, a query) and each
/// way of writing the upsert
#[test]
fn an_upsert_refused_at_commit_is_not_run_again_once_a_function_is_registered() {
    let sources = [
        "VALUES (1, 101, 10), (2, 102, 20)",
        "SELECT id, id + 100, v FROM src",
    ];
    let actions = [
        "ON CONFLICT (id) DO UPDATE SET v = EXCLUDED.v",
        "ON DUPLICATE KEY UPDATE v = EXCLUDED.v",
    ];
    let cases = sources
        .into_iter()
        .flat_map(|source| actions.map(|action| (source, action)));
    for (at, (source, action)) in cases.enumerate() {
        let db = Database::open(&format!(
            "memory://an_upsert_refused_at_commit_is_not_run_again_once_a_function_is_registered_{at}"
        ))
        .unwrap();
        db.execute(
            "CREATE TABLE t (id INTEGER PRIMARY KEY, u INTEGER UNIQUE, v INTEGER)",
            (),
        )
        .unwrap();
        db.execute("CREATE TABLE src (id INTEGER PRIMARY KEY, v INTEGER)", ())
            .unwrap();
        db.execute("INSERT INTO src VALUES (1, 10), (2, 20)", ())
            .unwrap();
        let mut competing = db.begin().unwrap();
        competing
            .execute("INSERT INTO t VALUES (1, 7, 50)", ())
            .unwrap();
        competing
            .execute("UPDATE src SET v = 99 WHERE id = 2", ())
            .unwrap();
        let hook = ReturningHook::new(competing);
        let returned = db.query(
            &format!("INSERT INTO t {source} {action} RETURNING id, COMMIT_DURING_RETURNING(v)"),
            (),
        );
        let case = format!("{source} {action}");
        assert_eq!(hook.calls(), 2, "{case}");
        assert!(
            matches!(returned, Err(Error::PrimaryKeyConstraint { row_id: 1 })),
            "{case}: {:?}",
            returned.err()
        );
        assert_eq!(values(&db), [(1, 50)], "{case}");
        let src: Vec<i64> = db
            .query("SELECT v FROM src ORDER BY id", ())
            .unwrap()
            .map(|row| row.unwrap().get::<i64>(0).unwrap())
            .collect();
        assert_eq!(src, [10, 99], "{case}");
        drop(hook);
    }
}

/// A function registered, used by the statement or not, leaves a commit
/// conflict across a schema change the retryable schema change it is,
/// not the constraint error: whether to run again is asked only of a
/// conflict on the key the target names. Each source
#[cfg(feature = "test-failpoints")]
#[test]
fn an_upsert_meeting_a_key_across_a_schema_change_is_a_schema_change_with_a_function_registered() {
    let _serial = HOOK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    global_registry()
        .register_scalar::<CommitDuringReturning>()
        .unwrap();
    for (at, source) in ["VALUES (2, 7, 0)", "SELECT 2, 7, 0"]
        .into_iter()
        .enumerate()
    {
        let db = Database::open(&format!(
            "memory://an_upsert_meeting_a_key_across_a_schema_change_with_a_function_{at}"
        ))
        .unwrap();
        db.execute(
            "CREATE TABLE t (id INTEGER PRIMARY KEY, u INTEGER UNIQUE, v INTEGER)",
            (),
        )
        .unwrap();
        let other = db.clone();
        // The statement found the key free; another commit takes it, and
        // an index is added to the table
        stoolap::test_failpoints::after_unique_index_found(move || {
            other.execute("INSERT INTO t VALUES (5, 7, 0)", ()).unwrap();
            other.execute("CREATE INDEX tv ON t (v)", ()).unwrap();
        });
        let refused = db.execute(
            &format!("INSERT INTO t {source} ON CONFLICT (u) DO UPDATE SET v = 1"),
            (),
        );
        match refused {
            Err(error @ Error::SchemaChanged { .. }) => assert!(error.is_retryable(), "{source}"),
            other => panic!("{source}: {other:?}"),
        }
        assert_eq!(values(&db), [(5, 0)], "{source}");
    }
}
