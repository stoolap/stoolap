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

//! ORDER BY one column + LIMIT over hot rows, answered by walking the
//! multi-column index whose leading columns the WHERE pins, matches the
//! full sort: ASC and DESC, OFFSET, NULLs where the query puts them, bounds
//! on the order column, a predicate the index does not cover, deleted and
//! updated rows, rows written by the same transaction, duplicate keys in a
//! non-unique index, and hot rows mixed with sealed ones.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;
use stoolap::core::{DataType, IndexEntry, IndexType, Operator, Result, Row, Schema, Value};
use stoolap::storage::expression::{ComparisonExpr, Expression};
use stoolap::storage::index::MultiColumnIndex;
use stoolap::storage::traits::{Engine, Index};
use stoolap::Database;

fn ids(db: &Database, sql: &str) -> Vec<i64> {
    db.query(sql, ())
        .unwrap()
        .map(|r| r.unwrap().get::<i64>(0).unwrap())
        .collect()
}

fn pairs(db: &Database, sql: &str) -> Vec<(i64, Option<i64>)> {
    db.query(sql, ())
        .unwrap()
        .map(|r| {
            let r = r.unwrap();
            (r.get::<i64>(0).unwrap(), r.get::<i64>(1).ok())
        })
        .collect()
}

/// The reference sorts every row by (t, id). The top-k must return the same
/// t sequence; when the t values in the answer are distinct the ids must
/// agree too (ties leave the order among equal keys to the path).
fn check(db: &Database, where_clause: &str, desc: bool, limit: usize, offset: usize) {
    let dir = if desc { "DESC" } else { "ASC" };
    let reference = pairs(
        db,
        &format!("SELECT id, t FROM c {where_clause} ORDER BY t {dir}, id {dir}"),
    );
    let expected: Vec<(i64, Option<i64>)> =
        reference.iter().skip(offset).take(limit).copied().collect();
    let offset_clause = if offset > 0 {
        format!(" OFFSET {offset}")
    } else {
        String::new()
    };
    let query =
        format!("SELECT id, t FROM c {where_clause} ORDER BY t {dir} LIMIT {limit}{offset_clause}");
    let actual = pairs(db, &query);
    let expected_t: Vec<Option<i64>> = expected.iter().map(|(_, t)| *t).collect();
    let actual_t: Vec<Option<i64>> = actual.iter().map(|(_, t)| *t).collect();
    assert_eq!(actual_t, expected_t, "{query}");
    let mut distinct = expected_t.clone();
    distinct.sort_unstable();
    distinct.dedup();
    if distinct.len() == expected_t.len() {
        assert_eq!(actual, expected, "{query}");
    }
}

fn check_shapes(db: &Database) {
    for desc in [true, false] {
        check(db, "WHERE g = 'a' AND k = 'k3'", desc, 5, 0);
        check(db, "WHERE k = 'k3' AND g = 'a'", desc, 5, 3);
        check(db, "WHERE g = 'a' AND k = 'k3' AND t >= 300", desc, 4, 0);
        check(db, "WHERE g = 'a' AND k = 'k3' AND t > 300", desc, 4, 0);
        check(db, "WHERE g = 'a' AND k = 'k3' AND t <= 500", desc, 4, 0);
        check(db, "WHERE g = 'a' AND k = 'k3' AND t < 500", desc, 4, 2);
        check(
            db,
            "WHERE g = 'a' AND k = 'k3' AND t > 200 AND t < 700",
            desc,
            3,
            0,
        );
        // A predicate the index does not cover is checked on each row
        check(db, "WHERE g = 'a' AND k = 'k3' AND v > 50", desc, 6, 0);
        // Only the first index column pinned: the walk is over k, not t
        check(db, "WHERE g = 'b'", desc, 7, 0);
        // Past the end, and an empty group
        check(db, "WHERE g = 'a' AND k = 'k3'", desc, 1000, 0);
        check(db, "WHERE g = 'a' AND k = 'k99'", desc, 3, 0);
    }
}

fn fill(db: &Database) {
    db.execute(
        "CREATE TABLE c (id INTEGER PRIMARY KEY AUTO_INCREMENT, t INTEGER NOT NULL, \
         g TEXT NOT NULL, k TEXT NOT NULL, v INTEGER, UNIQUE(g, k, t))",
        (),
    )
    .unwrap();
    let mut stmt = String::from("INSERT INTO c (t, g, k, v) VALUES ");
    let mut first = true;
    for s in 0..100i64 {
        for k in 0..6 {
            for g in ["a", "b"] {
                if !first {
                    stmt.push(',');
                }
                first = false;
                // Out of time order, so the index order is not the insert order
                let t = (s * 37) % 1000 + 1;
                stmt.push_str(&format!("({t}, '{g}', 'k{k}', {})", (s * 7 + k) % 100));
            }
        }
    }
    db.execute(&stmt, ()).unwrap();
}

#[test]
fn test_hot_top_k_matches_the_full_sort() {
    let db = Database::open("memory://hot_top_k_shapes").unwrap();
    fill(&db);
    check_shapes(&db);

    // Deleted rows leave the walk; an update that moves a row to another
    // key leaves the old group and joins the new one
    db.execute("DELETE FROM c WHERE g = 'a' AND k = 'k3' AND t > 900", ())
        .unwrap();
    db.execute(
        "UPDATE c SET v = v + 1000 WHERE g = 'a' AND k = 'k3' AND t < 100",
        (),
    )
    .unwrap();
    db.execute(
        "UPDATE c SET k = 'k7' WHERE g = 'a' AND k = 'k3' AND t BETWEEN 100 AND 150",
        (),
    )
    .unwrap();
    check_shapes(&db);
}

#[test]
fn test_hot_top_k_inside_a_transaction_sees_its_own_rows() {
    let db = Database::open("memory://hot_top_k_txn").unwrap();
    fill(&db);
    db.execute("BEGIN", ()).unwrap();
    db.execute(
        "INSERT INTO c (t, g, k, v) VALUES (2, 'a', 'k3', 1), (995, 'a', 'k3', 2)",
        (),
    )
    .unwrap();
    db.execute("DELETE FROM c WHERE g = 'a' AND k = 'k3' AND t = 38", ())
        .unwrap();
    check_shapes(&db);
    db.execute("COMMIT", ()).unwrap();
    check_shapes(&db);
}

#[test]
fn test_hot_top_k_over_a_non_unique_index_keeps_the_key_order() {
    let db = Database::open("memory://hot_top_k_dups").unwrap();
    db.execute(
        "CREATE TABLE c (id INTEGER PRIMARY KEY AUTO_INCREMENT, t INTEGER NOT NULL, \
         k TEXT NOT NULL, v INTEGER)",
        (),
    )
    .unwrap();
    db.execute("CREATE INDEX c_k_t ON c (k, t)", ()).unwrap();
    let mut stmt = String::from("INSERT INTO c (t, k, v) VALUES ");
    for i in 0..600i64 {
        if i > 0 {
            stmt.push(',');
        }
        stmt.push_str(&format!("({}, 'k{}', {i})", (i * 13) % 50, i % 3));
    }
    db.execute(&stmt, ()).unwrap();
    // Ties on t: the sequence of t values must match the full sort
    for desc in [true, false] {
        let dir = if desc { "DESC" } else { "ASC" };
        let reference: Vec<i64> = ids(
            &db,
            &format!("SELECT t FROM c WHERE k = 'k1' ORDER BY t {dir}, id {dir}"),
        )
        .into_iter()
        .skip(4)
        .take(25)
        .collect();
        let actual = ids(
            &db,
            &format!("SELECT t FROM c WHERE k = 'k1' ORDER BY t {dir} LIMIT 25 OFFSET 4"),
        );
        assert_eq!(actual, reference, "{dir}");
        let distinct_rows = ids(
            &db,
            &format!("SELECT id FROM c WHERE k = 'k1' ORDER BY t {dir} LIMIT 25 OFFSET 4"),
        );
        let mut sorted = distinct_rows.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), distinct_rows.len(), "duplicate ids in {dir}");
    }
}

/// The t sequence `ORDER BY t {order}` gives over the group's `keys` and
/// `nulls` NULLs: NULLs last ascending and first descending, unless the
/// order says NULLS FIRST or NULLS LAST
fn ordered(order: &str, keys: &[i64], nulls: usize) -> Vec<Option<i64>> {
    let desc = order.starts_with("DESC");
    let nulls_first = match order.rsplit(' ').next() {
        Some("FIRST") => true,
        Some("LAST") => false,
        _ => desc,
    };
    let mut keys = keys.to_vec();
    keys.sort_unstable();
    if desc {
        keys.reverse();
    }
    let keys = keys.into_iter().map(Some);
    let nulls = std::iter::repeat_n(None, nulls);
    if nulls_first {
        nulls.chain(keys).collect()
    } else {
        keys.chain(nulls).collect()
    }
}

/// The t sequence of `ORDER BY t {order} LIMIT .. OFFSET ..` must be the
/// slice of `all`, the whole order; NULLs tie, so only t is compared
fn check_order(
    db: &Database,
    where_clause: &str,
    order: &str,
    limit: usize,
    offset: usize,
    all: &[Option<i64>],
) {
    let query = format!(
        "SELECT id, t FROM c {where_clause} ORDER BY t {order} LIMIT {limit} OFFSET {offset}"
    );
    let actual: Vec<Option<i64>> = pairs(db, &query).into_iter().map(|(_, t)| t).collect();
    let expected: Vec<Option<i64>> = all.iter().skip(offset).take(limit).copied().collect();
    assert_eq!(actual, expected, "{query}");
}

/// The keys `fill_nullable` gives the group k3 of `n` rows, every tenth NULL
fn nullable_keys(n: i64) -> Vec<i64> {
    (1..=n).filter(|t| t % 10 != 0).collect()
}

const NULL_ORDERS: [&str; 6] = [
    "ASC",
    "DESC",
    "ASC NULLS FIRST",
    "ASC NULLS LAST",
    "DESC NULLS FIRST",
    "DESC NULLS LAST",
];

/// `c` with a nullable t, its group (g 'a', k 'k3') holding 1..=n with
/// every tenth t NULL, and a group beside it
fn fill_nullable(db: &Database, n: i64) {
    db.execute(
        "CREATE TABLE c (id INTEGER PRIMARY KEY AUTO_INCREMENT, t INTEGER, g TEXT NOT NULL, \
         k TEXT NOT NULL, v INTEGER)",
        (),
    )
    .unwrap();
    db.execute("CREATE INDEX c_gkt ON c (g, k, t)", ()).unwrap();
    db.execute(
        &format!(
            "INSERT INTO c (t, g, k, v) SELECT CASE WHEN value % 10 = 0 THEN NULL \
             ELSE value END, 'a', 'k3', value FROM generate_series(1, {n})"
        ),
        (),
    )
    .unwrap();
    db.execute(
        &format!(
            "INSERT INTO c (t, g, k, v) SELECT NULL, 'a', 'k4', value FROM generate_series(1, {n})"
        ),
        (),
    )
    .unwrap();
}

#[test]
fn test_hot_top_k_places_the_nulls_of_a_nullable_order_column() {
    let db = Database::open("memory://hot_top_k_nullable").unwrap();
    db.execute(
        "CREATE TABLE c (id INTEGER PRIMARY KEY AUTO_INCREMENT, t INTEGER, g TEXT NOT NULL, \
         k TEXT NOT NULL, v INTEGER, UNIQUE(g, k, t))",
        (),
    )
    .unwrap();
    db.execute(
        "INSERT INTO c (t, g, k, v) VALUES (5, 'a', 'k3', 1), (NULL, 'a', 'k3', 2), \
         (1, 'a', 'k3', 3), (9, 'a', 'k3', 4), (NULL, 'a', 'k3', 5)",
        (),
    )
    .unwrap();
    for desc in [true, false] {
        check(&db, "WHERE g = 'a' AND k = 'k3'", desc, 3, 0);
        check(&db, "WHERE g = 'a' AND k = 'k3'", desc, 3, 2);
        check(&db, "WHERE g = 'a' AND k = 'k3' AND t >= 2", desc, 3, 0);
        check(&db, "WHERE g = 'a' AND k = 'k3' AND t < 9", desc, 3, 0);
        check(&db, "WHERE g = 'a' AND k = 'k3' AND t < 9", desc, 3, 1);
    }
    let all = |order| ordered(order, &[5, 1, 9], 2);
    assert_eq!(
        all("DESC NULLS LAST"),
        vec![Some(9), Some(5), Some(1), None, None]
    );
    for order in NULL_ORDERS {
        for (limit, offset) in [(1, 0), (3, 0), (3, 1), (2, 3), (10, 0), (2, 5)] {
            check_order(
                &db,
                "WHERE g = 'a' AND k = 'k3'",
                order,
                limit,
                offset,
                &all(order),
            );
        }
    }
}

#[test]
fn test_hot_top_k_crosses_from_the_nulls_to_the_keys_at_any_offset() {
    let db = Database::open("memory://hot_top_k_null_boundary").unwrap();
    fill_nullable(&db, 200);
    let keys = nullable_keys(200);
    let above_150: Vec<i64> = keys.iter().copied().filter(|t| *t > 150).collect();
    for order in NULL_ORDERS {
        let all = ordered(order, &keys, 20);
        for offset in [0, 15, 19, 20, 21, 175, 179, 180, 181, 199, 200] {
            check_order(&db, "WHERE g = 'a' AND k = 'k3'", order, 3, offset, &all);
        }
        // A group of NULLs alone, and a bound that keeps NULL out
        let only_nulls = ordered(order, &[], 200);
        check_order(&db, "WHERE g = 'a' AND k = 'k4'", order, 3, 2, &only_nulls);
        let bounded = ordered(order, &above_150, 0);
        check_order(
            &db,
            "WHERE g = 'a' AND k = 'k3' AND t > 150",
            order,
            3,
            0,
            &bounded,
        );
    }
}

#[cfg(feature = "test-failpoints")]
#[test]
fn test_hot_top_k_walks_a_nullable_order_column() {
    use stoolap::test_failpoints::hot_top_k_visits;
    let db = Database::open("memory://hot_top_k_null_walk").unwrap();
    fill_nullable(&db, 1000);
    for order in NULL_ORDERS {
        let query =
            format!("SELECT id FROM c WHERE g = 'a' AND k = 'k3' ORDER BY t {order} LIMIT 3");
        let before = hot_top_k_visits();
        ids(&db, &query);
        let visits = hot_top_k_visits() - before;
        assert!(
            (1..=4).contains(&visits),
            "{query}: the walk visited {visits} rows"
        );
    }
}

#[test]
fn test_hot_top_k_places_the_nulls_over_hot_and_sealed_rows() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!("file://{}/nulls", dir.path().display())).unwrap();
    fill_nullable(&db, 200);
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    db.execute(
        "INSERT INTO c (t, g, k, v) VALUES (NULL, 'a', 'k3', 1), (0, 'a', 'k3', 2), \
         (1000, 'a', 'k3', 3)",
        (),
    )
    .unwrap();
    db.execute(
        "UPDATE c SET t = NULL WHERE g = 'a' AND k = 'k3' AND t = 5",
        (),
    )
    .unwrap();
    // The sealed keys but 5, which went NULL, and the two hot ones
    let mut keys: Vec<i64> = nullable_keys(200).into_iter().filter(|t| *t != 5).collect();
    keys.extend([0, 1000]);
    for order in NULL_ORDERS {
        let all = ordered(order, &keys, 22);
        for offset in [0, 20, 22, 178, 181] {
            check_order(&db, "WHERE g = 'a' AND k = 'k3'", order, 3, offset, &all);
        }
    }
}

#[test]
fn test_top_k_over_hot_and_sealed_rows_of_one_key() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}/mixed", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    fill(&db);
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    // Newer and older hot rows for the same keys, a sealed row deleted, a
    // sealed row updated (its new version is hot, its sealed copy stale)
    db.execute(
        "INSERT INTO c (t, g, k, v) VALUES (1001, 'a', 'k3', 1), (1002, 'a', 'k3', 2), \
         (0, 'a', 'k3', 3), (1003, 'b', 'k0', 4)",
        (),
    )
    .unwrap();
    db.execute("DELETE FROM c WHERE g = 'a' AND k = 'k3' AND t = 38", ())
        .unwrap();
    db.execute(
        "UPDATE c SET v = -1 WHERE g = 'a' AND k = 'k3' AND t = 75",
        (),
    )
    .unwrap();
    check_shapes(&db);
    check(&db, "WHERE g = 'a' AND k = 'k3' AND v = -1", true, 3, 0);

    drop(db);
    let db = Database::open(&dsn).unwrap();
    check_shapes(&db);
    db.execute("INSERT INTO c (t, g, k, v) VALUES (1004, 'a', 'k3', 6)", ())
        .unwrap();
    check_shapes(&db);
}

#[test]
fn test_hot_top_k_with_bounds_that_hold_nothing_is_empty() {
    let db = Database::open("memory://hot_top_k_empty_bounds").unwrap();
    fill(&db);
    for where_clause in [
        "WHERE g = 'a' AND k = 'k3' AND t > 100 AND t < 50",
        "WHERE g = 'a' AND k = 'k3' AND t > 50 AND t < 50",
        "WHERE g = 'a' AND k = 'k3' AND t >= 50 AND t < 50",
        "WHERE g = 'a' AND k = 'k3' AND t > 50 AND t <= 50",
    ] {
        for desc in [true, false] {
            check(&db, where_clause, desc, 3, 0);
        }
    }
    check(
        &db,
        "WHERE g = 'a' AND k = 'k3' AND t >= 50 AND t <= 50",
        true,
        3,
        0,
    );
}

/// A snapshot sees the versions of its start; the index holds the keys of
/// the latest commits, so the walk does not answer for it
#[test]
fn test_snapshot_orders_by_the_values_it_sees() {
    let db = Database::open("memory://hot_top_k_snapshot").unwrap();
    fill(&db);
    let reader = db.clone();
    reader
        .execute("BEGIN TRANSACTION ISOLATION LEVEL SNAPSHOT", ())
        .unwrap();
    check(&reader, "WHERE g = 'a' AND k = 'k3'", true, 3, 0);
    // The newest row of the series moves to the front of time
    db.execute(
        "UPDATE c SET t = 0 WHERE g = 'a' AND k = 'k3' AND t = 1000",
        (),
    )
    .unwrap();
    check(&reader, "WHERE g = 'a' AND k = 'k3'", true, 3, 0);
    check(
        &reader,
        "WHERE g = 'a' AND k = 'k3' AND t > 900",
        false,
        3,
        0,
    );
    reader.execute("ROLLBACK", ()).unwrap();
    check(&db, "WHERE g = 'a' AND k = 'k3'", true, 3, 0);
}

/// Runs the first checkpoint from inside the WHERE, at the point where a
/// concurrent seal can run: after the table saw no volumes, before the hot
/// index is walked
#[derive(Clone)]
struct SealInsideWhere {
    inner: ComparisonExpr,
    db: Database,
    fired: Arc<AtomicBool>,
}

impl std::fmt::Debug for SealInsideWhere {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SealInsideWhere")
    }
}

impl Expression for SealInsideWhere {
    fn evaluate(&self, row: &Row) -> Result<bool> {
        self.inner.evaluate(row)
    }
    fn evaluate_fast(&self, row: &Row) -> bool {
        self.inner.evaluate_fast(row)
    }
    fn with_aliases(&self, _: &stoolap::common::KeyMap<String, String>) -> Box<dyn Expression> {
        self.clone_box()
    }
    fn prepare_for_schema(&mut self, schema: &Schema) {
        self.inner.prepare_for_schema(schema);
    }
    fn is_prepared(&self) -> bool {
        self.inner.is_prepared()
    }
    fn clone_box(&self) -> Box<dyn Expression> {
        Box::new(self.clone())
    }
    fn get_comparison_info(&self) -> Option<(&str, Operator, &Value)> {
        if !self.fired.swap(true, Ordering::SeqCst) {
            self.db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        }
        self.inner.get_comparison_info()
    }
}

#[test]
fn test_first_seal_during_the_hot_top_k_keeps_the_series() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}/seal", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    db.execute(
        "CREATE TABLE c (id INTEGER PRIMARY KEY, k TEXT NOT NULL, t INTEGER NOT NULL, UNIQUE(k, t))",
        (),
    )
    .unwrap();
    db.execute("INSERT INTO c VALUES (1, 'a', 100), (2, 'a', 50)", ())
        .unwrap();
    let mut tx = db.engine().begin_transaction().unwrap();
    let table = tx.get_table("c").unwrap();
    let fired = Arc::new(AtomicBool::new(false));
    let mut expr = SealInsideWhere {
        inner: ComparisonExpr::new("k", Operator::Eq, Value::text("a")),
        db: db.clone(),
        fired: Arc::clone(&fired),
    };
    expr.prepare_for_schema(table.schema());
    let walk = table.top_k_walk(&expr, "t");
    let answer = table
        .scan_top_k(
            walk.as_ref(),
            false,
            Some(&expr),
            "t",
            false,
            true,
            1,
            0,
            None,
            stoolap::executor::Deadline::NONE,
        )
        .unwrap();
    assert!(fired.load(Ordering::SeqCst));
    let got: Option<Vec<i64>> = answer.map(|rows| rows.into_iter().map(|(id, _)| id).collect());
    assert_eq!(got, Some(vec![1]));
    tx.rollback().unwrap();
}

/// Hands every call to the real index and, once, stops the caller right
/// after an add returned: the point in a commit where the index holds the
/// new key and the new version is not visible yet
struct StopAfterIndexAdd {
    inner: Arc<dyn Index>,
    armed: AtomicBool,
    stopped: mpsc::Sender<()>,
    resume: Mutex<mpsc::Receiver<()>>,
}

impl Index for StopAfterIndexAdd {
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn add(&self, values: &[Value], row_id: i64, ref_id: i64) -> Result<()> {
        self.inner.add(values, row_id, ref_id)?;
        if self.armed.swap(false, Ordering::SeqCst) {
            self.stopped.send(()).unwrap();
            self.resume
                .lock()
                .unwrap()
                .recv_timeout(Duration::from_secs(10))
                .unwrap();
        }
        Ok(())
    }
    fn remove(&self, values: &[Value], row_id: i64, ref_id: i64) -> Result<()> {
        self.inner.remove(values, row_id, ref_id)
    }
    fn column_ids(&self) -> &[i32] {
        self.inner.column_ids()
    }
    fn column_names(&self) -> &[String] {
        self.inner.column_names()
    }
    fn data_types(&self) -> &[DataType] {
        self.inner.data_types()
    }
    fn rebound(&self, column_names: &[String], column_ids: &[i32]) -> Arc<dyn Index> {
        self.inner.rebound(column_names, column_ids)
    }
    fn index_type(&self) -> IndexType {
        self.inner.index_type()
    }
    fn is_unique(&self) -> bool {
        self.inner.is_unique()
    }
    fn find(&self, values: &[Value]) -> Result<Vec<IndexEntry>> {
        self.inner.find(values)
    }
    fn find_range(
        &self,
        min: &[Value],
        max: &[Value],
        min_inclusive: bool,
        max_inclusive: bool,
    ) -> Result<Vec<IndexEntry>> {
        self.inner
            .find_range(min, max, min_inclusive, max_inclusive)
    }
    fn find_with_operator(&self, op: Operator, values: &[Value]) -> Result<Vec<IndexEntry>> {
        self.inner.find_with_operator(op, values)
    }
    fn walk_prefix_ordered(
        &self,
        prefix: &[Value],
        lower: Option<(&Value, bool)>,
        upper: Option<(&Value, bool)>,
        ascending: bool,
        visit: &mut dyn FnMut(i64, &Value) -> bool,
    ) -> bool {
        self.inner
            .walk_prefix_ordered(prefix, lower, upper, ascending, visit)
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self.inner.as_any()
    }
}

/// A commit moves the index key of the newest row before its new version
/// is visible; a reader in that window must answer from the visible values,
/// so the walk stands down while a commit publishes
#[test]
fn test_top_k_during_a_commit_answers_from_the_visible_versions() {
    let db = Database::open("memory://hot_top_k_commit_window").unwrap();
    db.execute(
        "CREATE TABLE c (id INTEGER PRIMARY KEY, k TEXT NOT NULL, t INTEGER NOT NULL, UNIQUE(k, t))",
        (),
    )
    .unwrap();
    db.execute("INSERT INTO c VALUES (1, 'a', 100), (2, 'a', 50)", ())
        .unwrap();
    let store = db.engine().get_version_store("c").unwrap();
    let (index, _) = store.get_multi_column_index(&["k"]).unwrap();
    let name = index.name().to_string();
    let (stopped_tx, stopped_rx) = mpsc::channel();
    let (resume_tx, resume_rx) = mpsc::channel();
    store.add_index(
        name,
        Arc::new(StopAfterIndexAdd {
            inner: index,
            armed: AtomicBool::new(true),
            stopped: stopped_tx,
            resume: Mutex::new(resume_rx),
        }),
    );
    let writer_db = db.clone();
    let writer = std::thread::spawn(move || {
        writer_db
            .execute("UPDATE c SET t = 0 WHERE id = 1", ())
            .unwrap();
    });
    stopped_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    let full = ids(
        &db,
        "SELECT id FROM c WHERE k = 'a' ORDER BY t DESC, id DESC LIMIT 1",
    );
    let fast = ids(
        &db,
        "SELECT id FROM c WHERE k = 'a' ORDER BY t DESC LIMIT 1",
    );
    resume_tx.send(()).unwrap();
    writer.join().unwrap();
    assert_eq!(
        full,
        vec![1],
        "the old version stays visible until the commit completes"
    );
    assert_eq!(fast, full);
    assert_eq!(
        ids(
            &db,
            "SELECT id FROM c WHERE k = 'a' ORDER BY t DESC LIMIT 1"
        ),
        vec![2]
    );
}

/// Two built groups are walked at the same time: a reader of one group
/// does not wait for a reader of another
#[test]
fn test_built_groups_are_walked_concurrently() {
    let index = Arc::new(MultiColumnIndex::new(
        "idx".into(),
        "c".into(),
        vec!["k".into(), "t".into()],
        vec![0, 1],
        vec![DataType::Integer; 2],
        false,
        0,
    ));
    for k in [1, 2] {
        index
            .add(&[Value::Integer(k), Value::Integer(100)], k, k)
            .unwrap();
        assert!(index.walk_prefix_ordered(&[Value::Integer(k)], None, None, true, &mut |_, _| true));
    }
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let first_index = Arc::clone(&index);
    let first = std::thread::spawn(move || {
        first_index.walk_prefix_ordered(&[Value::Integer(1)], None, None, true, &mut |_, _| {
            entered_tx.send(()).unwrap();
            release_rx.recv().unwrap();
            false
        });
    });
    entered_rx.recv_timeout(Duration::from_secs(3)).unwrap();
    let (second_tx, second_rx) = mpsc::channel();
    let second_index = Arc::clone(&index);
    let second = std::thread::spawn(move || {
        second_index.walk_prefix_ordered(&[Value::Integer(2)], None, None, true, &mut |_, _| {
            second_tx.send(()).unwrap();
            false
        });
    });
    let overlapped = second_rx.recv_timeout(Duration::from_secs(2)).is_ok();
    release_tx.send(()).unwrap();
    first.join().unwrap();
    second.join().unwrap();
    assert!(
        overlapped,
        "a built group's walk waited for another group's walk"
    );
}

/// A transaction that writes two tables is visible only once the whole
/// commit completes; the first table's index is updated long before that,
/// so its walk must stand down until the transaction is visible
#[test]
fn test_top_k_stands_down_until_a_two_table_commit_is_visible() {
    let db = Database::open("memory://hot_top_k_two_table_commit").unwrap();
    for table in ["c", "d"] {
        db.execute(
            &format!("CREATE TABLE {table} (id INTEGER PRIMARY KEY, k TEXT NOT NULL, t INTEGER NOT NULL, UNIQUE(k, t))"),
            (),
        )
        .unwrap();
        db.execute(
            &format!("INSERT INTO {table} VALUES (1, 'a', 100), (2, 'a', 50)"),
            (),
        )
        .unwrap();
    }
    let second_store = db.engine().get_version_store("d").unwrap();
    let (index, _) = second_store.get_multi_column_index(&["k"]).unwrap();
    let name = index.name().to_string();
    let (stopped_tx, stopped_rx) = mpsc::channel();
    let (resume_tx, resume_rx) = mpsc::channel();
    second_store.add_index(
        name,
        Arc::new(StopAfterIndexAdd {
            inner: index,
            armed: AtomicBool::new(true),
            stopped: stopped_tx,
            resume: Mutex::new(resume_rx),
        }),
    );
    let writer_db = db.clone();
    let writer = std::thread::spawn(move || {
        writer_db.execute("BEGIN", ()).unwrap();
        writer_db
            .execute("UPDATE c SET t = 0 WHERE id = 1", ())
            .unwrap();
        writer_db
            .execute("UPDATE d SET t = 0 WHERE id = 1", ())
            .unwrap();
        writer_db.execute("COMMIT", ()).unwrap();
    });
    stopped_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    // c's table commit is done, d's is stopped, the transaction is not visible
    let full = ids(
        &db,
        "SELECT id FROM c WHERE k = 'a' ORDER BY t DESC, id DESC LIMIT 1",
    );
    let fast = ids(
        &db,
        "SELECT id FROM c WHERE k = 'a' ORDER BY t DESC LIMIT 1",
    );
    resume_tx.send(()).unwrap();
    writer.join().unwrap();
    assert_eq!(
        full,
        vec![1],
        "c's old row stays visible until the whole transaction commits"
    );
    assert_eq!(fast, full);
    assert_eq!(
        ids(
            &db,
            "SELECT id FROM c WHERE k = 'a' ORDER BY t DESC LIMIT 1"
        ),
        vec![2]
    );
}

/// A top-k read over volumes held as metadata only, compacted after the
/// read took their list: it loads each through the file it captured, so
/// the newest row is still found, and its tombstones, taken before the
/// list, keep a deleted one hidden
#[cfg(feature = "test-failpoints")]
#[test]
fn test_top_k_reads_the_volumes_it_took_across_a_compaction() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=0&compact_threshold=1000",
        dir.path().display()
    ))
    .unwrap();
    for sql in [
        "CREATE TABLE e (id INTEGER PRIMARY KEY, ts INTEGER NOT NULL)",
        "INSERT INTO e SELECT value, value FROM generate_series(0, 99)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO e SELECT value, value FROM generate_series(100, 199)",
        "PRAGMA CHECKPOINT",
        "DELETE FROM e WHERE id = 199",
        "PRAGMA COMPACT_THRESHOLD = 2",
    ] {
        db.execute(sql, ()).unwrap();
    }
    assert_eq!(db.engine().cold_volumes_for_test("e"), (2, 2));
    let compactor = db.clone();
    let (done, finished) = mpsc::channel();
    stoolap::test_failpoints::after_top_k_volumes_taken(move || {
        std::thread::spawn(move || {
            let _ = done.send(compactor.engine().compact_for_test().is_ok());
        });
        assert_eq!(finished.recv_timeout(Duration::from_secs(10)), Ok(true));
    });
    let newest = ids(&db, "SELECT id FROM e ORDER BY ts DESC LIMIT 2");
    assert_eq!(
        db.engine().volume_stats().len(),
        1,
        "the volumes were merged"
    );
    assert_eq!(newest, vec![198, 197]);
}
