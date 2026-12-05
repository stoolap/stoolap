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

//! A write through the table refused for a row another open transaction
//! holds leaves the transaction as it was: the same write called again is
//! refused again while the holder is open, and the row stays the holder's

use std::sync::Arc;

use stoolap::core::{Operator, Row, Value};
use stoolap::executor::Deadline;
use stoolap::storage::expression::{AndExpr, ComparisonExpr, Expression};
use stoolap::storage::traits::{ScanAccess, Table, Transaction};
use stoolap::{Database, Executor};

/// The refused writer's write of row 1: by id, of several ids that meet
/// row 1 after row 2, an update by id, and deletes by the key, by a key
/// range and by a condition on another column, read by its index or by a
/// scan
#[derive(Debug, Clone, Copy)]
enum Write {
    Delete,
    DeleteMany,
    Update,
    DeleteKey,
    DeleteRange,
    DeleteWhere,
    DeleteScan,
}

const WRITES: [Write; 7] = [
    Write::Delete,
    Write::DeleteMany,
    Write::Update,
    Write::DeleteKey,
    Write::DeleteRange,
    Write::DeleteWhere,
    Write::DeleteScan,
];

fn write(table: &mut dyn Table, write: Write) -> stoolap::Result<i32> {
    let mut set = |_: i64, row: Row| {
        let mut values = row.into_values();
        values[1] = Value::Integer(5);
        Ok((Row::from(values), true))
    };
    let compare = |table: &dyn Table, column: &str, op: Operator, value: i64| {
        let mut compare = ComparisonExpr::new(column, op, Value::Integer(value));
        compare.prepare_for_schema(table.schema());
        compare
    };
    let condition: Box<dyn Expression> = match write {
        Write::Delete => return table.delete_by_row_ids(&[1]),
        Write::DeleteMany => return table.delete_by_row_ids(&[2, 1]),
        Write::Update => return table.update_by_row_ids(&[1], &mut set),
        Write::DeleteKey => Box::new(compare(table, "id", Operator::Eq, 1)),
        Write::DeleteRange => Box::new(AndExpr::new(vec![
            Box::new(compare(table, "id", Operator::Gte, 1)),
            Box::new(compare(table, "id", Operator::Lte, 2)),
        ])),
        Write::DeleteWhere | Write::DeleteScan => Box::new(compare(table, "v", Operator::Gte, 0)),
    };
    let plan = match write {
        Write::DeleteScan => None,
        _ => table.index_plan(condition.as_ref()),
    };
    let access = plan.as_ref().map_or(ScanAccess::Seq, ScanAccess::Index);
    table.delete(access, Some(condition.as_ref()), Deadline::NONE)
}

/// Table `t` with rows 1 and 2, hot or sealed, and a transaction holding
/// row 1 by an update to v = 1
fn held_row(
    sealed: bool,
    name: &str,
) -> (tempfile::TempDir, Database, Executor, Box<dyn Transaction>) {
    let dir = tempfile::tempdir().unwrap();
    let db = match sealed {
        true => Database::open(&format!("file://{}", dir.path().display())),
        false => Database::open(&format!("memory://{name}")),
    }
    .unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, v INTEGER)",
        "INSERT INTO t VALUES (1, 0), (2, 0)",
        "CREATE INDEX tv ON t (v)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    if sealed {
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    let executor = Executor::new(Arc::clone(db.engine()));
    let holder = executor.begin_transaction().unwrap();
    let mut held = holder.get_table("t").unwrap();
    held.update_by_row_ids(&[1], &mut |_, row| {
        let mut values = row.into_values();
        values[1] = Value::Integer(1);
        Ok((Row::from(values), true))
    })
    .unwrap();
    drop(held);
    (dir, db, executor, holder)
}

#[test]
fn a_refused_claim_is_refused_again_while_its_holder_is_open() {
    let mut wrong = Vec::new();
    for sealed in [false, true] {
        for (refused, holder_commits) in WRITES.into_iter().flat_map(|w| [(w, true), (w, false)]) {
            let (_dir, db, executor, mut holder) = held_row(
                sealed,
                &format!("refused_claim_again_{refused:?}_{holder_commits}"),
            );

            let mut writer = executor.begin_transaction().unwrap();
            let mut table = writer.get_table("t").unwrap();
            for call in ["first", "again"] {
                match write(table.as_mut(), refused) {
                    Err(e) if e.kind() == "write_conflict" => {}
                    other => wrong.push(format!("sealed {sealed} {refused:?} {call}: {other:?}")),
                }
            }
            drop(table);
            // The writer holds nothing of row 1, so its commit writes nothing
            // of it, before or after the holder's
            if let Err(e) = writer.commit() {
                wrong.push(format!("sealed {sealed} {refused:?}: writer commit {e}"));
            }
            // Row 1 is as the holder leaves it: its update, or the row before
            let (ended, held_v) = match holder_commits {
                true => (holder.commit(), 1),
                false => (holder.rollback(), 0),
            };
            let what = format!("sealed {sealed} {refused:?} holder commits {holder_commits}");
            if let Err(e) = ended {
                wrong.push(format!("{what}: holder end {e}"));
            }
            let v = db.query_one::<i64, _>("SELECT v FROM t WHERE id = 1", ());
            if v.as_ref().ok() != Some(&held_v) {
                wrong.push(format!("{what}: row 1 reads {v:?}"));
            }
            // A delete of several hot rows keeps those it wrote before the
            // refused one; one of sealed rows claims them all before it
            // writes any; a write of row 1 alone leaves row 2
            let row_2 = db.query_one::<i64, _>("SELECT COUNT(*) FROM t WHERE id = 2", ());
            let kept = match refused {
                Write::DeleteMany => Some(i64::from(sealed)),
                Write::Delete | Write::Update | Write::DeleteKey => Some(1),
                _ => None,
            };
            if kept.is_some_and(|kept| row_2.as_ref().ok() != Some(&kept)) {
                wrong.push(format!("{what}: row 2 counts {row_2:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A refused write binds the transaction to the table's layout only when it
/// wrote a row before the refusal: a table opened after a column is added
/// is refused for rows held in the old layout, and opens otherwise
#[test]
fn a_refused_claim_binds_the_layout_only_of_rows_written() {
    let mut wrong = Vec::new();
    for sealed in [false, true] {
        for refused in WRITES {
            let (_dir, db, executor, mut holder) =
                held_row(sealed, &format!("refused_claim_layout_{refused:?}"));
            let writer = executor.begin_transaction().unwrap();
            let mut table = writer.get_table("t").unwrap();
            let what = format!("sealed {sealed} {refused:?}");
            match write(table.as_mut(), refused) {
                Err(e) if e.kind() == "write_conflict" => {}
                other => wrong.push(format!("{what}: write {other:?}")),
            }
            // Row 2 gone from the writer's view is a row it wrote
            let wrote = table.row_count(Deadline::NONE).unwrap() == 1;
            drop(table);
            holder.rollback().unwrap();
            db.execute("ALTER TABLE t ADD COLUMN w INTEGER", ())
                .unwrap();
            match (writer.get_table("t"), wrote) {
                (Ok(_), false) => {}
                (Err(e), true) if e.kind() == "schema_changed" => {}
                (other, _) => wrong.push(format!(
                    "{what}: wrote {wrote}, table opens as {:?}",
                    other.map(|_| ())
                )),
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
