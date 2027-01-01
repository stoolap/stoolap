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

//! A statement lets no volume file go under a seal fence, its own or that
//! of the UPDATE whose setter runs it

#![cfg(feature = "test-failpoints")]

use std::cell::Cell;
use std::rc::Rc;

use stoolap::core::{Error, Result, Row, Value};
use stoolap::storage::traits::{Engine, Table};
use stoolap::test_failpoints::{
    after_cold_volumes_taken, after_insert_cold_snapshot, kept_at_fence_ends, under_seal_fence,
    volume_file_drops_by_fence, volume_file_reads_by_fence, FailpointGuard,
};
use stoolap::Database;

use super::delete_cold_rounds_test::{
    compact_twice_after_the_round, delete_and_compact_away_apart, delta, open,
    seal_for_two_compactions, seal_rows,
};

/// What an UPDATE of a hot row of `outer` answered whose setter runs `inner`
/// on `t`, and the volume files let go last as (outside, under) a seal fence
fn in_a_setter_of(
    outer: &str,
    mut inner: impl FnMut(&Database, &mut dyn Table) -> Result<()>,
) -> (Result<i32>, (usize, usize)) {
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    seal_for_two_compactions(&db);
    db.execute("CREATE TABLE u (id INTEGER PRIMARY KEY, x INTEGER)", ())
        .unwrap();
    db.execute("INSERT INTO u VALUES (100, 0)", ()).unwrap();
    db.execute("INSERT INTO t VALUES (100, 0, 0)", ()).unwrap();
    let mut txn = db.engine().begin_transaction().unwrap();
    let mut outer = txn.get_table(outer).unwrap();
    let mut t = txn.get_table("t").unwrap();
    let mut set = |_: i64, row: Row| {
        assert!(under_seal_fence());
        inner(&db, &mut *t)?;
        with_x(row, 9)
    };
    let files = volume_file_drops_by_fence();
    let updated = outer.update_by_row_ids(&[100], &mut set);
    let files = delta(volume_file_drops_by_fence(), files);
    drop((outer, t));
    txn.rollback().unwrap();
    (updated, files)
}

fn with_x(mut row: Row, x: i64) -> Result<(Row, bool)> {
    row.set(1, Value::Integer(x))?;
    Ok((row, true))
}

fn update(t: &mut dyn Table) -> Result<i32> {
    t.update_by_row_ids(&[1, 2], &mut |_, row| with_x(row, 7))
}

fn delete(t: &mut dyn Table) -> Result<i32> {
    t.delete_by_row_ids(&[1, 2])
}

#[test]
fn a_nested_write_lets_its_volumes_go_outside_the_outer_fence() {
    type Write = fn(&mut dyn Table) -> Result<i32>;
    let writes: [(&str, Write); 2] = [("UPDATE", update), ("DELETE", delete)];
    for outer in ["t", "u"] {
        for (name, write) in writes {
            let (mut changed, mut compacted) = (0, false);
            let (updated, files) = in_a_setter_of(outer, |db, t| {
                let done = compact_twice_after_the_round(db);
                changed = write(t)?;
                compacted = done.get();
                Ok(())
            });
            assert_eq!(updated.unwrap(), 1);
            assert_eq!((changed, compacted), (2, true), "{name} in {outer}");
            // Two files of the round and one of the claims
            assert_eq!(files, (3, 0), "{name} in {outer}");
        }
    }
}

#[test]
fn a_nested_insert_or_select_lets_its_volumes_go_outside_the_outer_fence() {
    for outer in ["t", "u"] {
        let compacted = Rc::new(Cell::new(false));
        let (updated, files) = in_a_setter_of(outer, |db, t| {
            let (other, slot) = (db.clone(), Rc::clone(&compacted));
            after_insert_cold_snapshot(move || {
                slot.set(delete_and_compact_away_apart(&other, 3));
            });
            let row = [50, 0, 0].map(Value::Integer).to_vec();
            t.insert(Row::from_values(row)).map(drop)
        });
        assert_eq!(updated.unwrap(), 1);
        assert_eq!((compacted.get(), files), (true, (2, 0)), "INSERT");

        let mut rows = 0;
        let (updated, files) = in_a_setter_of(outer, |db, _| {
            let other = db.clone();
            after_cold_volumes_taken(move || {
                delete_and_compact_away_apart(&other, 3);
            });
            rows = db.query("SELECT v FROM t LIMIT 100", ())?.count();
            Ok(())
        });
        assert_eq!(updated.unwrap(), 1);
        assert_eq!(rows, 41, "row 3 went after the SELECT took its volumes");
        assert_eq!(files, (2, 0), "the two files the SELECT held last");
    }
}

#[test]
fn a_nested_write_two_levels_deep_lets_its_volumes_go_outside_every_fence() {
    let mut compacted = false;
    let (updated, files) = in_a_setter_of("u", |db, t| {
        let mut txn = db.engine().begin_transaction()?;
        let mut middle = txn.get_table("t")?;
        let before = volume_file_drops_by_fence();
        middle.update_by_row_ids(&[100], &mut |_, row| {
            let done = compact_twice_after_the_round(db);
            update(t)?;
            compacted = done.get();
            with_x(row, 8)
        })?;
        let within = delta(volume_file_drops_by_fence(), before);
        assert_eq!(within, (0, 0), "the outermost fence is still held");
        drop(middle);
        txn.rollback()
    });
    assert_eq!(updated.unwrap(), 1);
    assert_eq!((compacted, files), (true, (3, 0)));
}

#[test]
fn a_nested_write_of_a_setter_that_fails_lets_its_volumes_go_outside_the_fence() {
    let mut compacted = false;
    let (updated, files) = in_a_setter_of("u", |db, t| {
        let done = compact_twice_after_the_round(db);
        update(t)?;
        compacted = done.get();
        Err(Error::internal("the setter fails"))
    });
    assert!(updated.is_err());
    assert_eq!((compacted, files), (true, (3, 0)));
}

#[test]
fn a_truncate_lets_its_volumes_go_outside_its_fence() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    seal_for_two_compactions(&db);
    let before = volume_file_drops_by_fence();
    assert_eq!(db.execute("TRUNCATE TABLE t", ()).unwrap(), 40);
    let files = delta(volume_file_drops_by_fence(), before);
    assert_eq!(files, (3, 0));
}

/// A table `t` of `volumes` volumes of one row each, and a hot row 100 of `u`
fn one_row_volumes(dir: &std::path::Path, volumes: i64) -> Database {
    let db = open(dir);
    for id in 1..=volumes {
        seal_rows(&db, &[(id, id)]);
    }
    db.execute("CREATE TABLE u (id INTEGER PRIMARY KEY, x INTEGER)", ())
        .unwrap();
    db.execute("INSERT INTO u VALUES (100, 0)", ()).unwrap();
    db
}

/// Runs `inner` in the setter of an UPDATE of `u`, under its fence
fn nested(db: &Database, mut inner: impl FnMut() -> Result<()>) {
    let mut txn = db.engine().begin_transaction().unwrap();
    let mut u = txn.get_table("u").unwrap();
    let mut set = |_: i64, row: Row| {
        assert!(under_seal_fence());
        inner()?;
        with_x(row, 9)
    };
    assert_eq!(u.update_by_row_ids(&[100], &mut set).unwrap(), 1);
    drop(u);
    txn.rollback().unwrap();
}

#[test]
fn cold_volumes_loaded_under_a_fence_keep_no_map_each() {
    let statements = [
        "ALTER TABLE t ADD COLUMN z INTEGER DEFAULT 1 CHECK (z > 0)",
        "SELECT v FROM t LIMIT 100",
        "UPDATE t SET x = 1 WHERE v > 0",
        "DELETE FROM t WHERE v > 0",
    ];
    let mut found = Vec::new();
    for sql in statements {
        for volumes in [3, 12] {
            let dir = tempfile::tempdir().unwrap();
            let db = one_row_volumes(dir.path(), volumes);
            let all = volumes as usize;
            assert_eq!(db.engine().cold_volumes_for_test("t"), (all, all));
            let (kept, read) = (kept_at_fence_ends(), volume_file_reads_by_fence());
            match &sql[..6] {
                "SELECT" => nested(&db, || {
                    assert_eq!(db.query(sql, ())?.count(), all);
                    Ok(())
                }),
                "UPDATE" | "DELETE" => nested(&db, || {
                    assert_eq!(db.execute(sql, ())?, volumes);
                    Ok(())
                }),
                _ => drop(db.execute(sql, ()).unwrap()),
            }
            let read = delta(volume_file_reads_by_fence(), read);
            assert_eq!(read, (0, all), "{sql}");
            let (maps, files) = delta(kept_at_fence_ends(), kept);
            found.push((sql, volumes, maps, files));
        }
    }
    let few = |&(_, _, maps, files): &(_, _, usize, usize)| (1..=2).contains(&maps) && files == 0;
    assert!(found.iter().all(few), "{found:#?}");
}

#[test]
fn a_statement_that_is_not_nested_keeps_no_segment_map() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    seal_for_two_compactions(&db);
    db.engine().cold_volumes_for_test("t");
    let statements = [
        "INSERT INTO t VALUES (50, 0, 0)",
        "INSERT INTO t VALUES (51, 0, 0), (52, 0, 0)",
        "UPDATE t SET x = 1 WHERE id = 1",
        "UPDATE t SET x = 1 WHERE v <= 20",
        "DELETE FROM t WHERE id = 1",
        "DELETE FROM t WHERE v = 20",
        "SELECT v FROM t WHERE id = 3",
        "SELECT SUM(v) FROM t WHERE v > 20",
    ];
    for sql in statements {
        let kept = kept_at_fence_ends();
        match sql.starts_with("SELECT") {
            true => assert_eq!(db.query(sql, ()).unwrap().count(), 1, "{sql}"),
            false => assert!(db.execute(sql, ()).unwrap() > 0, "{sql}"),
        }
        assert_eq!(kept_at_fence_ends(), kept, "{sql}");
    }
}
