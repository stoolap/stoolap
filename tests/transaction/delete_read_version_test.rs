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

#![cfg(feature = "test-failpoints")]

use std::cell::Cell;
use std::rc::Rc;
use std::sync::Arc;

use stoolap::common::KeyMap;
use stoolap::core::{Operator, Row, Schema, Value};
use stoolap::executor::{Deadline, DeadlineSite};
use stoolap::storage::expression::{AndExpr, ComparisonExpr, Expression};
use stoolap::storage::traits::ScanAccess;
use stoolap::test_failpoints as fp;
use stoolap::{Database, Executor};

fn ids(db: &Database, sql: &str) -> Vec<i64> {
    db.query(sql, ())
        .unwrap()
        .map(|row| row.unwrap().get(0).unwrap())
        .collect()
}

fn check_delete(indexed: bool, timed: bool, cutoff: i64, finish: Option<&str>) {
    let mode = finish.unwrap_or("auto");
    let dsn = format!("memory://delete_read_version_{indexed}_{timed}_{cutoff}_{mode}");
    let db = Database::open(&dsn).unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER, v INTEGER, u INTEGER UNIQUE)",
        (),
    )
    .unwrap();
    if indexed {
        db.execute("CREATE INDEX t_k ON t(k)", ()).unwrap();
    }
    db.execute(
        "INSERT INTO t SELECT value, CASE WHEN value <= 128 THEN 1 ELSE 2 END, \
         value, 1000 + value FROM generate_series(1, 256)",
        (),
    )
    .unwrap();
    if timed {
        db.execute("PRAGMA query_timeout = 3600000", ()).unwrap();
    }
    if finish.is_some() {
        db.execute("BEGIN", ()).unwrap();
        db.execute("INSERT INTO t VALUES (257, 1, 1, 1257)", ())
            .unwrap();
    }

    fp::reset_scan_paths();
    fp::take_read_paths();
    let touched = db
        .execute(&format!("DELETE FROM t WHERE k = 1 AND v <= {cutoff}"), ())
        .unwrap();
    assert_eq!(touched, cutoff + i64::from(finish.is_some() && cutoff > 0));
    assert_eq!(
        fp::scan_paths_taken(),
        if indexed { ["index"] } else { ["seq"] }
    );
    let reads = fp::take_read_paths();
    assert_eq!(reads.contains(&"vs.read_delete_batch"), indexed && !timed);
    assert_eq!(
        reads.contains(&"vs.read_delete_batch.timed"),
        indexed && timed
    );

    if let Some(finish) = finish {
        assert_eq!(
            ids(&db, "SELECT id FROM t WHERE u = 1257"),
            if cutoff == 0 { vec![257] } else { vec![] },
        );
        db.execute(finish, ()).unwrap();
    }

    let removed = if finish == Some("ROLLBACK") {
        0
    } else {
        cutoff
    };
    let local_kept = finish == Some("COMMIT") && cutoff == 0;
    let all: Vec<_> = (removed + 1..=256)
        .chain(local_kept.then_some(257))
        .collect();
    let group: Vec<_> = (removed + 1..=128)
        .chain(local_kept.then_some(257))
        .collect();
    assert_eq!(ids(&db, "SELECT id FROM t ORDER BY id"), all);
    assert_eq!(ids(&db, "SELECT id FROM t WHERE k = 1 ORDER BY id"), group);
    assert_eq!(ids(&db, "SELECT id FROM t WHERE u = 1256"), [256]);
    assert_eq!(
        ids(&db, "SELECT id FROM t WHERE u = 1001"),
        if removed == 0 { vec![1] } else { vec![] },
    );
}

#[test]
fn delete_read_version_keeps_scan_and_index_results() {
    for indexed in [false, true] {
        for timed in [false, true] {
            for cutoff in [0, 2, 128] {
                for finish in [None, Some("COMMIT"), Some("ROLLBACK")] {
                    check_delete(indexed, timed, cutoff, finish);
                }
            }
        }
    }
}

/// What stops the delete of `k = 1`: a row whose head is not by the writer
/// the delete read, its filter failing on a row, or its deadline passing.
/// No second transaction writes here; `check_race` has another one commit
#[derive(Debug, Clone, Copy)]
enum Fault {
    Writer(i64),
    Filter(i64),
    Deadline,
}

/// Keeps every row but fails on the row whose id it holds
#[derive(Debug, Clone)]
struct FailsOn(i64);

impl Expression for FailsOn {
    fn evaluate(&self, row: &Row) -> stoolap::Result<bool> {
        match row.get(0) {
            Some(Value::Integer(id)) if *id == self.0 => {
                Err(stoolap::Error::internal("the filter fails"))
            }
            _ => Ok(true),
        }
    }

    fn evaluate_fast(&self, row: &Row) -> bool {
        self.evaluate(row).unwrap_or(false)
    }

    fn can_fail(&self) -> bool {
        true
    }

    fn with_aliases(&self, _: &KeyMap<String, String>) -> Box<dyn Expression> {
        Box::new(self.clone())
    }

    fn prepare_for_schema(&mut self, _: &Schema) {}

    fn is_prepared(&self) -> bool {
        true
    }

    fn clone_box(&self) -> Box<dyn Expression> {
        Box::new(self.clone())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Rows 1..4 have `k = 1` and row 5 `k = 2`; the deleting transaction
/// first updates row 1, then deletes `k = 1` through SQL or the table.
/// Whatever stops the delete, the row it stopped at keeps no write and no
/// claim of it. The SQL statement rolls back with its other rows; the
/// table's own delete keeps the rows it deleted before that row, as a
/// refused claim does, and the commit writes them with the update
fn check_failed_delete(indexed: bool, sql: bool, fault: Fault) -> Vec<String> {
    let what = format!("indexed {indexed} sql {sql} {fault:?}");
    let dsn = format!("memory://delete_fails_{indexed}_{sql}_{fault:?}");
    let db = Database::open(&dsn).unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER, v INTEGER, u INTEGER UNIQUE)",
        (),
    )
    .unwrap();
    if indexed {
        db.execute("CREATE INDEX t_k ON t(k)", ()).unwrap();
    }
    db.execute(
        "INSERT INTO t VALUES (1, 1, 1, 1001), (2, 1, 2, 1002), (3, 1, 3, 1003), \
         (4, 1, 4, 1004), (5, 2, 5, 1005)",
        (),
    )
    .unwrap();

    // Armed just before the delete: the writer of one row taken as one that
    // is not its head's, or the deadline passed after three charges
    let arm = || match fault {
        Fault::Writer(row) => fp::misread_delete_writer(row),
        Fault::Filter(_) => {}
        Fault::Deadline => fp::pass_deadline_after_here(DeadlineSite::StorageDelete, 3),
    };

    let session = db.clone();
    let executor = Executor::new(Arc::clone(db.engine()));
    let mut txn = executor.begin_transaction().unwrap();
    let failed = if sql {
        if matches!(fault, Fault::Deadline) {
            session
                .execute("PRAGMA query_timeout = 3600000", ())
                .unwrap();
        }
        session.execute("BEGIN", ()).unwrap();
        session
            .execute("UPDATE t SET v = 10 WHERE id = 1", ())
            .unwrap();
        arm();
        session
            .execute("DELETE FROM t WHERE k = 1", ())
            .map(|n| n as i32)
    } else {
        let mut table = txn.get_table("t").unwrap();
        table
            .update_by_row_ids(&[1], &mut |_, row| {
                let mut values = row.into_values();
                values[2] = Value::Integer(10);
                Ok((Row::from(values), true))
            })
            .unwrap();
        let mut k = ComparisonExpr::new("k", Operator::Eq, Value::Integer(1));
        k.prepare_for_schema(table.schema());
        let condition: Box<dyn Expression> = match fault {
            Fault::Filter(row) => Box::new(AndExpr::new(vec![Box::new(k), Box::new(FailsOn(row))])),
            _ => Box::new(k),
        };
        let plan = match indexed {
            true => table.index_plan(condition.as_ref()),
            false => None,
        };
        let access = plan.as_ref().map_or(ScanAccess::Seq, ScanAccess::Index);
        arm();
        table.delete(access, Some(condition.as_ref()), Deadline::NONE)
    };
    fp::keep_deadlines();

    let mut wrong = Vec::new();
    let kind = match fault {
        Fault::Writer(_) => "write_conflict",
        Fault::Filter(_) => "internal",
        Fault::Deadline => "query_cancelled",
    };
    match failed {
        Err(e) if e.kind() == kind => {}
        other => wrong.push(format!("{what}: delete {other:?}")),
    }
    // The table's delete keeps the rows it wrote before the row it stopped
    // at, in row order on both paths; an index delete's filter fails
    // before it writes any
    let kept_before = match (sql, fault) {
        (true, _) | (false, Fault::Deadline) => 0,
        (false, Fault::Filter(_)) if indexed => 0,
        (false, Fault::Writer(row) | Fault::Filter(row)) => row,
    };
    let deleted = |id: i64| id < kept_before;
    // Row 1 and the rows kept deleted stay the deleting transaction's; the
    // others are free
    for id in 1..=4 {
        let held = id == 1 || deleted(id);
        let sql = format!("UPDATE t SET v = v + 1000 WHERE id = {id}");
        match (held, db.execute(&sql, ())) {
            (true, Err(e)) if e.kind() == "write_conflict" => {}
            (false, Ok(1)) => {}
            (_, other) => wrong.push(format!("{what}: row {id} update {other:?}")),
        }
    }
    let committed = match sql {
        true => session.execute("COMMIT", ()).map(|_| ()),
        false => txn.commit(),
    };
    if let Err(e) = committed {
        wrong.push(format!("{what}: commit {e}"));
    }

    let rows: Vec<(i64, i64)> = db
        .query("SELECT id, v FROM t ORDER BY id", ())
        .unwrap()
        .map(|row| {
            let row = row.unwrap();
            (row.get(0).unwrap(), row.get(1).unwrap())
        })
        .collect();
    let expected: Vec<(i64, i64)> = (1..=5)
        .filter(|&id| !deleted(id))
        .map(|id| {
            let v = match id {
                1 => 10,
                2..=4 => id + 1000,
                _ => id,
            };
            (id, v)
        })
        .collect();
    if rows != expected {
        wrong.push(format!("{what}: rows {rows:?}"));
    }
    let group = ids(&db, "SELECT id FROM t WHERE k = 1 ORDER BY id");
    let kept: Vec<i64> = (1..=4).filter(|&id| !deleted(id)).collect();
    if group != kept {
        wrong.push(format!("{what}: k = 1 reads {group:?}"));
    }
    for id in 1..=5 {
        let found = ids(&db, &format!("SELECT id FROM t WHERE u = {}", 1000 + id));
        let expected: &[i64] = match deleted(id) {
            true => &[],
            false => &[id],
        };
        if found != expected {
            wrong.push(format!("{what}: u = {} reads {found:?}", 1000 + id));
        }
    }
    wrong
}

#[test]
fn a_failed_filtered_delete_leaves_nothing_on_the_row_it_stopped_at() {
    let mut wrong = Vec::new();
    for indexed in [false, true] {
        for sql in [false, true] {
            for fault in [Fault::Writer(2), Fault::Writer(4), Fault::Deadline] {
                // The table's own delete is given no deadline here
                if !sql && matches!(fault, Fault::Deadline) {
                    continue;
                }
                wrong.extend(check_failed_delete(indexed, sql, fault));
            }
            if !sql {
                for row in [2, 4] {
                    wrong.extend(check_failed_delete(indexed, sql, Fault::Filter(row)));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Row 1 has `v = 1`. Once a DELETE of `v = 1` found the row passing its
/// WHERE, another session commits `v = 2` for it. The DELETE fails with a
/// write conflict, on its own or in a transaction finished after it, and
/// the row keeps `v = 2`, found by that value and not by the old one
fn check_race(indexed: bool, finish: Option<&str>) -> Vec<String> {
    let mode = finish.unwrap_or("auto");
    let what = format!("indexed {indexed} {mode}");
    let db = Database::open(&format!("memory://delete_race_{indexed}_{mode}")).unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)", ())
        .unwrap();
    if indexed {
        db.execute("CREATE INDEX t_v ON t(v)", ()).unwrap();
    }
    db.execute("INSERT INTO t VALUES (1, 1), (2, 3)", ())
        .unwrap();
    if finish.is_some() {
        db.execute("BEGIN", ()).unwrap();
    }

    let other = db.clone();
    let fired = Rc::new(Cell::new(false));
    let hook = Rc::clone(&fired);
    fp::after_delete_rows_passed(move || {
        other
            .execute("UPDATE t SET v = 2 WHERE id = 1", ())
            .unwrap();
        hook.set(true);
    });
    fp::reset_scan_paths();
    fp::take_read_paths();
    let deleted = db.execute("DELETE FROM t WHERE v = 1", ());
    let mut wrong = Vec::new();
    if !fired.get() {
        wrong.push(format!("{what}: the commit did not come between"));
    }
    let scanned = fp::scan_paths_taken().contains(&"seq");
    let batched = fp::take_read_paths().contains(&"vs.read_delete_batch");
    if (scanned, batched) != (!indexed, indexed) {
        wrong.push(format!(
            "{what}: read by scan {scanned}, by batch {batched}"
        ));
    }
    match &deleted {
        Err(e) if e.kind() == "write_conflict" => {}
        other => wrong.push(format!("{what}: DELETE gave {other:?}")),
    }
    if let Some(finish) = finish
        && let Err(e) = db.execute(finish, ())
    {
        wrong.push(format!("{what}: {finish} failed: {e}"));
    }

    let rows: Vec<(i64, i64)> = db
        .query("SELECT id, v FROM t ORDER BY id", ())
        .unwrap()
        .map(|row| {
            let row = row.unwrap();
            (row.get(0).unwrap(), row.get(1).unwrap())
        })
        .collect();
    if rows != [(1, 2), (2, 3)] {
        wrong.push(format!("{what}: rows {rows:?}"));
    }
    for (v, want) in [(1, vec![]), (2, vec![1])] {
        let found = ids(&db, &format!("SELECT id FROM t WHERE v = {v}"));
        if found != want {
            wrong.push(format!("{what}: v = {v} finds {found:?}"));
        }
    }
    wrong
}

#[test]
fn a_row_another_session_changed_after_the_delete_read_it_is_a_write_conflict() {
    let mut wrong = Vec::new();
    for indexed in [false, true] {
        for finish in [None, Some("COMMIT"), Some("ROLLBACK")] {
            wrong.extend(check_race(indexed, finish));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A hook and a misread a DELETE matching no row left behind are gone once
/// the failpoints are reset: the next DELETE runs neither
#[test]
fn what_a_delete_matching_nothing_left_is_cleared_by_reset_all() {
    let _guard = fp::FailpointGuard::new();
    for indexed in [false, true] {
        let db = Database::open(&format!("memory://delete_left_reset_{indexed}")).unwrap();
        db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)", ())
            .unwrap();
        if indexed {
            db.execute("CREATE INDEX t_v ON t(v)", ()).unwrap();
        }
        db.execute("INSERT INTO t VALUES (1, 1), (2, 3)", ())
            .unwrap();

        let fired = Rc::new(Cell::new(false));
        let hook = Rc::clone(&fired);
        fp::after_delete_rows_passed(move || hook.set(true));
        fp::misread_delete_writer(1);
        let none = db.execute("DELETE FROM t WHERE v = 99", ()).unwrap();
        assert_eq!(none, 0, "indexed {indexed}");
        fp::reset_all();

        let deleted = db.execute("DELETE FROM t WHERE v = 1", ());
        assert!(matches!(deleted, Ok(1)), "indexed {indexed}: {deleted:?}");
        assert!(!fired.get(), "indexed {indexed}: the hook ran");
        assert_eq!(ids(&db, "SELECT id FROM t ORDER BY id"), [2]);
    }
}
