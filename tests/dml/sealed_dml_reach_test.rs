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

//! An UPDATE or DELETE reaches sealed rows as a SELECT of its WHERE reads
//! them, and changes exactly the rows its WHERE passes

use stoolap::Database;

const ROWS: i64 = 3000;

/// A row of `t`: id, k, v
type Model = Vec<(i64, i64, i64)>;

/// What a table holds before a statement runs, and the model of it
enum State {
    Sealed,
    /// Sealed, then some rows changed, their indexed key among them
    Changed,
    /// Sealed, then some rows deleted
    Deleted,
    /// Sealed, then more rows inserted
    Grown,
    /// Sealed, then half the rows changed, so a narrow statement asks the
    /// hot store of each sealed row instead of gathering every hot id
    HalfChanged,
}

const STATES: [State; 5] = [
    State::Sealed,
    State::Changed,
    State::Deleted,
    State::Grown,
    State::HalfChanged,
];

fn open(dir: &std::path::Path, state: &State) -> (Database, Model) {
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=0&sync_mode=none&checkpoint_on_close=off",
        dir.display()
    ))
    .unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER, v INTEGER)".to_string(),
        "CREATE INDEX t_k ON t (k)".to_string(),
        format!("INSERT INTO t SELECT value, value % 50, value FROM generate_series(1, {ROWS})"),
        "PRAGMA CHECKPOINT".to_string(),
    ] {
        db.execute(&sql, ()).unwrap();
    }
    let mut model: Model = (1..=ROWS).map(|id| (id, id % 50, id)).collect();
    match state {
        State::Sealed => {}
        State::Changed => {
            db.execute("UPDATE t SET k = 99, v = v + 100000 WHERE id % 11 = 0", ())
                .unwrap();
            for row in model.iter_mut().filter(|row| row.0 % 11 == 0) {
                row.1 = 99;
                row.2 += 100_000;
            }
        }
        State::Deleted => {
            db.execute("DELETE FROM t WHERE id % 13 = 0", ()).unwrap();
            model.retain(|row| row.0 % 13 != 0);
        }
        State::Grown => {
            db.execute(
                &format!(
                    "INSERT INTO t SELECT value, value % 50, value FROM generate_series({}, {})",
                    ROWS + 1,
                    ROWS + 200
                ),
                (),
            )
            .unwrap();
            model.extend((ROWS + 1..=ROWS + 200).map(|id| (id, id % 50, id)));
        }
        State::HalfChanged => {
            db.execute("UPDATE t SET k = k + 1, v = v + 7 WHERE id % 2 = 0", ())
                .unwrap();
            for row in model.iter_mut().filter(|row| row.0 % 2 == 0) {
                row.1 += 1;
                row.2 += 7;
            }
        }
    }
    (db, model)
}

type Shape = (&'static str, fn(&(i64, i64, i64)) -> bool);

const SHAPES: [Shape; 8] = [
    ("id BETWEEN 100 AND 140", |r| (100..=140).contains(&r.0)),
    ("id IN (5, 77, 1001, 2999, 3100)", |r| {
        [5, 77, 1001, 2999, 3100].contains(&r.0)
    }),
    ("k = 7", |r| r.1 == 7),
    ("k BETWEEN 3 AND 5", |r| (3..=5).contains(&r.1)),
    ("k = 7 AND v > 1500", |r| r.1 == 7 && r.2 > 1500),
    ("v < 30", |r| r.2 < 30),
    ("id IN (5, 77, 1001, 2999, 3100) AND v > 50", |r| {
        [5, 77, 1001, 2999, 3100].contains(&r.0) && r.2 > 50
    }),
    ("id IN (5, NULL, 1001, 1001)", |r| [5, 1001].contains(&r.0)),
];

/// Every row of the table in primary key order
fn rows(db: &Database) -> Model {
    db.query("SELECT id, k, v FROM t ORDER BY id", ())
        .unwrap()
        .map(|row| {
            let row = row.unwrap();
            (
                row.get(0).unwrap(),
                row.get(1).unwrap(),
                row.get(2).unwrap(),
            )
        })
        .collect()
}

#[test]
fn an_update_or_delete_of_sealed_rows_changes_the_rows_its_where_passes() {
    let mut wrong = Vec::new();
    for state in &STATES {
        for (sql_where, passes) in SHAPES {
            // Each statement runs on its own copy of the state
            let dir = tempfile::tempdir().unwrap();
            let (db, mut model) = open(dir.path(), state);
            let sql = format!("UPDATE t SET v = -v WHERE {sql_where}");
            let want = model.iter().filter(|r| passes(r)).count() as i64;
            let got = db.execute(&sql, ()).unwrap();
            for row in model.iter_mut().filter(|r| passes(r)) {
                row.2 = -row.2;
            }
            model.sort_unstable();
            if got != want || rows(&db) != model {
                wrong.push(format!("{sql}: {got} rows, want {want}"));
            }
            let dir = tempfile::tempdir().unwrap();
            let (db, mut model) = open(dir.path(), state);
            let sql = format!("DELETE FROM t WHERE {sql_where}");
            let want = model.iter().filter(|r| passes(r)).count() as i64;
            let got = db.execute(&sql, ()).unwrap();
            model.retain(|r| !passes(r));
            model.sort_unstable();
            if got != want || rows(&db) != model {
                wrong.push(format!("{sql}: {got} rows, want {want}"));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_narrow_update_or_delete_asks_only_the_sealed_rows_a_read_reads() {
    use stoolap::test_failpoints::{cold_delete_rows_walked, cold_update_rows_walked};
    let dir = tempfile::tempdir().unwrap();
    let (db, _) = open(dir.path(), &State::Sealed);
    let mut wrong = Vec::new();
    for (sql_where, rows, most) in [
        ("id BETWEEN 100 AND 109", 10, 10),
        ("id IN (5, 77, 1001)", 3, 3),
        ("k = 7", 60, 60),
        // The key list sits in an AND nested in another
        ("v >= 0 AND id IN (8, 2998) AND k >= 0", 2, 2),
    ] {
        let before = cold_update_rows_walked();
        let sql = format!("UPDATE t SET v = v + 1 WHERE {sql_where}");
        assert_eq!(db.execute(&sql, ()).unwrap(), rows, "{sql}");
        let walked = cold_update_rows_walked() - before;
        if walked > most {
            wrong.push(format!("{sql}: {walked} sealed rows asked, at most {most}"));
        }
    }
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    for (sql_where, rows, most) in [
        ("id BETWEEN 200 AND 209", 10, 10),
        ("id IN (6, 78, 1002)", 3, 3),
        // 208, of the range above, held k = 8
        ("k = 8", 59, 60),
    ] {
        let before = cold_delete_rows_walked();
        let sql = format!("DELETE FROM t WHERE {sql_where}");
        assert_eq!(db.execute(&sql, ()).unwrap(), rows, "{sql}");
        let walked = cold_delete_rows_walked() - before;
        if walked > most {
            wrong.push(format!("{sql}: {walked} sealed rows asked, at most {most}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_narrow_write_beside_many_hot_rows_asks_the_hot_store_row_by_row() {
    use stoolap::test_failpoints::write_hot_id_gathers;
    let dir = tempfile::tempdir().unwrap();
    let (db, model) = open(dir.path(), &State::HalfChanged);
    let count = |passes: &dyn Fn(&(i64, i64, i64)) -> bool| {
        model.iter().filter(|r| passes(r)).count() as i64
    };
    for (sql, want) in [
        (
            "UPDATE t SET v = v + 1 WHERE id BETWEEN 101 AND 110",
            count(&|r| (101..=110).contains(&r.0)),
        ),
        ("DELETE FROM t WHERE k = 7", count(&|r| r.1 == 7)),
    ] {
        let before = write_hot_id_gathers();
        assert_eq!(db.execute(sql, ()).unwrap(), want, "{sql}");
        assert_eq!(
            write_hot_id_gathers() - before,
            0,
            "{sql} gathered the hot ids"
        );
    }
    let before = write_hot_id_gathers();
    db.execute("UPDATE t SET v = v + 1 WHERE v < 1000000", ())
        .unwrap();
    assert!(
        write_hot_id_gathers() > before,
        "a statement reading every sealed row gathers the hot ids once"
    );
}

#[cfg(feature = "test-failpoints")]
#[test]
fn an_update_of_a_sealed_key_list_charges_each_key_against_the_deadline() {
    use stoolap::executor::DeadlineSite;
    use stoolap::test_failpoints::{
        count_deadline_charges, deadline_charges, keep_deadlines, FailpointGuard,
    };
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let (db, _) = open(dir.path(), &State::Sealed);
    db.execute("PRAGMA query_timeout = 3600000", ()).unwrap();
    let ids: Vec<String> = (1..=300).map(|id| (id * 7).to_string()).collect();
    let sql = format!("UPDATE t SET v = v + 1 WHERE id IN ({})", ids.join(", "));
    count_deadline_charges(DeadlineSite::StorageUpdate);
    let changed = db.execute(&sql, ());
    let charges = deadline_charges();
    keep_deadlines();
    assert_eq!(changed.unwrap(), 300);
    // A key is charged as its sealed row is prepared and again as it is written
    assert!(charges >= 600, "{charges} charges for 300 sealed keys");
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_narrow_delete_of_a_reopened_table_decodes_no_column_whole() {
    use stoolap::test_failpoints::columns_decoded_whole;
    let dir = tempfile::tempdir().unwrap();
    let (db, model) = open(dir.path(), &State::Sealed);
    db.close().unwrap();
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=0&sync_mode=none",
        dir.path().display()
    ))
    .unwrap();
    let count = |passes: &dyn Fn(&(i64, i64, i64)) -> bool| {
        model.iter().filter(|r| passes(r)).count() as i64
    };
    for (sql, want) in [
        (
            "DELETE FROM t WHERE id BETWEEN 100 AND 109 AND v > 0",
            count(&|r| (100..=109).contains(&r.0)),
        ),
        // 107, of the range above, held k = 7
        (
            "DELETE FROM t WHERE k = 7 AND v > 0",
            count(&|r| r.1 == 7 && !(100..=109).contains(&r.0)),
        ),
    ] {
        let before = columns_decoded_whole();
        assert_eq!(db.execute(sql, ()).unwrap(), want, "{sql}");
        assert_eq!(
            columns_decoded_whole() - before,
            0,
            "{sql} decoded a column whole"
        );
    }
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_refused_side_walk_over_a_cold_volume_reads_the_narrowed_range() {
    use stoolap::test_failpoints::{cold_delete_rows_walked, refuse_side_walks};
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=3600&compact_threshold=1000",
        dir.path().display()
    ))
    .unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER, v INTEGER)".to_string(),
        "CREATE INDEX t_k ON t (k)".to_string(),
        format!("INSERT INTO t SELECT value, value % 50, value FROM generate_series(1, {ROWS})"),
        "PRAGMA CHECKPOINT".to_string(),
    ] {
        db.execute(&sql, ()).unwrap();
    }
    assert_eq!(
        db.engine().cold_volumes_for_test("t"),
        (1, 1),
        "one cold volume"
    );
    let want = (1..=500).filter(|id| id % 50 == 7).count() as i64;
    refuse_side_walks(1);
    let before = cold_delete_rows_walked();
    let sql = "DELETE FROM t WHERE k = 7 AND id BETWEEN 1 AND 500";
    assert_eq!(db.execute(sql, ()).unwrap(), want, "{sql}");
    refuse_side_walks(0);
    let walked = cold_delete_rows_walked() - before;
    assert!(
        walked <= 500,
        "{walked} sealed rows asked past the key range"
    );
}

/// A table of `volumes` volumes of `rows` rows each, every one cold
#[cfg(feature = "test-failpoints")]
fn cold_volumes(dir: &std::path::Path, volumes: i64, rows: i64) -> Database {
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=3600&compact_threshold=1000",
        dir.display()
    ))
    .unwrap();
    db.execute(
        "CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER, v INTEGER)",
        (),
    )
    .unwrap();
    for b in 0..volumes {
        let sql = format!(
            "INSERT INTO t SELECT value, value % 50, value FROM generate_series({}, {})",
            b * rows + 1,
            (b + 1) * rows
        );
        db.execute(&sql, ()).unwrap();
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    let want = (volumes as usize, volumes as usize);
    assert_eq!(db.engine().cold_volumes_for_test("t"), want, "cold volumes");
    db
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_write_past_its_deadline_loads_no_further_volume() {
    use stoolap::test_failpoints::{keep_deadlines, pass_deadlines, volume_loads, FailpointGuard};
    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let db = cold_volumes(dir.path(), 6, 200);
    db.execute("PRAGMA query_timeout = 3600000", ()).unwrap();
    for sql in [
        "UPDATE t SET v = v + 1 WHERE v >= 0",
        "DELETE FROM t WHERE v >= 0",
    ] {
        let (before, _) = volume_loads();
        pass_deadlines();
        let result = db.execute(sql, ());
        keep_deadlines();
        let (after, _) = volume_loads();
        assert!(result.is_err(), "{sql} ran past its deadline");
        assert_eq!(after - before, 0, "{sql} loaded volumes past its deadline");
    }
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_narrow_write_over_a_cold_volume_asks_the_hot_store_row_by_row() {
    use stoolap::test_failpoints::write_hot_id_gathers;
    let dir = tempfile::tempdir().unwrap();
    let db = cold_volumes(dir.path(), 1, 20_000);
    db.execute(
        "INSERT INTO t SELECT value, value % 50, value FROM generate_series(20001, 25000)",
        (),
    )
    .unwrap();
    for sql in [
        "UPDATE t SET v = v + 1 WHERE id BETWEEN 101 AND 110",
        "DELETE FROM t WHERE id BETWEEN 121 AND 130",
    ] {
        assert_eq!(db.engine().cold_volumes_for_test("t"), (1, 1), "{sql}");
        let before = write_hot_id_gathers();
        assert_eq!(db.execute(sql, ()).unwrap(), 10, "{sql}");
        let gathered = write_hot_id_gathers() - before;
        assert_eq!(
            gathered, 0,
            "{sql} gathered every hot id for ten sealed rows"
        );
    }
}

/// One cold volume of 140,000 rows over three row groups, `k` indexed and
/// held by runs of 1,000 rows, `v` sorted
#[cfg(feature = "test-failpoints")]
fn keyed_groups(dir: &std::path::Path) -> Database {
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=3600&compact_threshold=1000",
        dir.display()
    ))
    .unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER, v INTEGER)",
        "CREATE INDEX t_k ON t (k)",
        "INSERT INTO t SELECT value, value / 1000, value FROM generate_series(1, 140000)",
        "PRAGMA CHECKPOINT",
    ] {
        db.execute(sql, ()).unwrap();
    }
    assert_eq!(
        db.engine().cold_volumes_for_test("t"),
        (1, 1),
        "one cold volume"
    );
    db
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_read_through_an_open_side_walk_searches_no_sorted_column() {
    use stoolap::test_failpoints::take_group_column_decodes;
    let dir = tempfile::tempdir().unwrap();
    let db = keyed_groups(dir.path());
    take_group_column_decodes();
    let sql = "SELECT id FROM t WHERE k = 130 AND v >= 1000 LIMIT 100000";
    assert_eq!(db.query(sql, ()).unwrap().count(), 1000, "{sql}");
    let decodes = take_group_column_decodes();
    assert!(
        decodes.iter().all(|&(_, group)| group == 1),
        "{sql} decoded a group its walk names no row of: {decodes:?}"
    );
}

#[cfg(feature = "test-failpoints")]
#[test]
fn an_ordered_limit_read_refused_its_side_walk_reads_the_narrowed_range() {
    use stoolap::core::{Operator, Value};
    use stoolap::storage::expression::{AndExpr, ComparisonExpr, Expression};
    use stoolap::storage::traits::{Engine, ScanAccess};
    use stoolap::test_failpoints::{refuse_side_walks, take_group_column_decodes};
    let dir = tempfile::tempdir().unwrap();
    let db = keyed_groups(dir.path());
    let tx = db.engine().begin_transaction().unwrap();
    let table = tx.get_table("t").unwrap();
    let mut filter = AndExpr::new(vec![
        Box::new(ComparisonExpr::new("k", Operator::Eq, Value::Integer(130))),
        Box::new(ComparisonExpr::gte("v", Value::Integer(120_000))),
        Box::new(ComparisonExpr::lte("v", Value::Integer(140_000))),
    ]);
    filter.prepare_for_schema(table.schema());
    take_group_column_decodes();
    refuse_side_walks(1);
    let rows = table.collect_access_rows_with_limit(ScanAccess::Seq, Some(&filter), 5, 0);
    refuse_side_walks(0);
    assert_eq!(rows.unwrap().len(), 5, "rows of k = 130");
    let decodes = take_group_column_decodes();
    assert!(
        decodes.iter().all(|&(_, group)| group > 0),
        "the refused walk's scan decoded a group before its range: {decodes:?}"
    );
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_write_whose_where_reaches_no_volume_gathers_no_hot_id() {
    use stoolap::test_failpoints::write_hot_id_gathers;
    let dir = tempfile::tempdir().unwrap();
    let (db, _) = open(dir.path(), &State::Sealed);
    for sql in [
        "UPDATE t SET v = 0 WHERE id > 1000000",
        "DELETE FROM t WHERE id > 1000000",
    ] {
        let before = write_hot_id_gathers();
        assert_eq!(db.execute(sql, ()).unwrap(), 0, "{sql}");
        let gathered = write_hot_id_gathers() - before;
        assert_eq!(
            gathered, 0,
            "{sql} gathered the hot ids with no volume to walk"
        );
    }
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_refused_side_walk_asks_the_hot_store_as_its_range_needs() {
    use stoolap::test_failpoints::{refuse_side_walks, write_hot_id_gathers};
    let dir = tempfile::tempdir().unwrap();
    let (db, _) = open(dir.path(), &State::Sealed);
    db.execute(
        "INSERT INTO t SELECT value, 99, value FROM generate_series(3001, 4000)",
        (),
    )
    .unwrap();
    for (sql, want) in [
        ("UPDATE t SET v = v + 1 WHERE k = 7", 60),
        ("DELETE FROM t WHERE k = 8", 60),
    ] {
        let before = write_hot_id_gathers();
        refuse_side_walks(1);
        let changed = db.execute(sql, ());
        refuse_side_walks(0);
        assert_eq!(changed.unwrap(), want, "{sql}");
        let gathered = write_hot_id_gathers() - before;
        assert_eq!(
            gathered, 1,
            "{sql} walked the whole volume asking each row of the hot store"
        );
    }
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_later_refused_side_walk_decides_over_the_volumes_left() {
    use stoolap::test_failpoints::{refuse_side_walks, write_hot_id_gathers};
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=3600&compact_threshold=1000",
        dir.path().display()
    ))
    .unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, k INTEGER, v INTEGER)",
        "CREATE INDEX t_k ON t (k)",
        "INSERT INTO t SELECT value, value % 50, value FROM generate_series(1, 400)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO t SELECT value, value % 50, value FROM generate_series(401, 600)",
        "PRAGMA CHECKPOINT",
        "INSERT INTO t SELECT value, 99, value FROM generate_series(1001, 5000)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    assert_eq!(db.engine().cold_volumes_for_test("t").0, 2, "two volumes");
    for (sql, want) in [
        ("UPDATE t SET v = v + 1 WHERE k = 7", 12),
        ("DELETE FROM t WHERE k = 8", 12),
    ] {
        let before = write_hot_id_gathers();
        refuse_side_walks(2);
        let changed = db.execute(sql, ());
        refuse_side_walks(0);
        assert_eq!(changed.unwrap(), want, "{sql}");
        let gathered = write_hot_id_gathers() - before;
        assert_eq!(gathered, 0, "{sql} counted a walked volume's rows again");
    }
}

/// Reopened, a sealed volume over several row groups is narrowed by the
/// dictionary of each text equality, so an UPDATE or DELETE of one row
/// through a composite index builds that row alone, in whichever group it
/// lies
#[cfg(feature = "test-failpoints")]
#[test]
fn a_write_by_text_keys_builds_only_the_rows_their_dictionaries_match() {
    use stoolap::test_failpoints::{
        cold_delete_rows_walked, cold_update_rows_walked, dictionary_searches_here,
        write_groups_narrowed,
    };
    // Past two row groups of 65,536 rows
    const ROWS: i64 = 140_000;
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!(
        "file://{}?checkpoint_interval=0&sync_mode=none",
        dir.path().display()
    );
    {
        let db = Database::open(&dsn).unwrap();
        for table in ["t", "u"] {
            let unique = if table == "t" { "UNIQUE " } else { "" };
            for sql in [
                format!("CREATE TABLE {table} (id INTEGER PRIMARY KEY, a TEXT, b TEXT, v INTEGER)"),
                format!("CREATE {unique}INDEX {table}_ab ON {table} (a, b)"),
                format!(
                    "INSERT INTO {table} SELECT value, 's' || (value % 10), 'c' || value, value \
                     FROM generate_series(1, {ROWS})"
                ),
            ] {
                db.execute(&sql, ()).unwrap();
            }
        }
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        db.close().unwrap();
    }
    let db = Database::open(&dsn).unwrap();
    let mut wrong = Vec::new();
    for table in ["t", "u"] {
        // One row in each group
        for id in [7_i64, 100_003, 131_075] {
            let keys = format!("a = 's{}' AND b = 'c{id}'", id % 10);
            let before = cold_update_rows_walked();
            let sql = format!("UPDATE {table} SET v = -v WHERE {keys}");
            assert_eq!(db.execute(&sql, ()).unwrap(), 1, "{sql}");
            let walked = cold_update_rows_walked() - before;
            if walked != 1 {
                wrong.push(format!("{sql}: {walked} sealed rows built, not 1"));
            }
        }
        let changed: Vec<i64> = db
            .query(
                &format!("SELECT id FROM {table} WHERE v < 0 ORDER BY id"),
                (),
            )
            .unwrap()
            .map(|row| row.unwrap().get::<i64>(0).unwrap())
            .collect();
        assert_eq!(changed, [7, 100_003, 131_075], "{table}: the rows changed");
        let before = cold_delete_rows_walked();
        let sql = format!("DELETE FROM {table} WHERE a = 's9' AND b = 'c139999'");
        assert_eq!(db.execute(&sql, ()).unwrap(), 1, "{sql}");
        let walked = cold_delete_rows_walked() - before;
        if walked != 1 {
            wrong.push(format!("{sql}: {walked} sealed rows asked, not 1"));
        }
        let left: i64 = db
            .query_one(&format!("SELECT COUNT(*) FROM {table}"), ())
            .unwrap();
        assert_eq!(left, ROWS - 1, "{table}: one row deleted");
        let (updated, deleted) = (cold_update_rows_walked(), cold_delete_rows_walked());
        // Both keys are in the dictionaries, no row holds the pair
        let mut keys = vec!["a = 's1' AND b = 'c5'".to_string()];
        // A key every bloom lets through and no dictionary holds: the
        // dictionary leaves the volume out, as only a search can tell
        let missing = (0..20_000).find(|k| {
            let searches = dictionary_searches_here();
            let sql = format!("UPDATE {table} SET v = 0 WHERE a = 's1' AND b = 'c5x{k}'");
            assert_eq!(db.execute(&sql, ()).unwrap(), 0, "{sql}");
            dictionary_searches_here() - searches >= 2
        });
        match missing {
            Some(missing) => keys.push(format!("a = 's1' AND b = 'c5x{missing}'")),
            None => wrong.push(format!("{table}: no write searched a dictionary")),
        }
        for keys in &keys {
            for sql in [
                format!("UPDATE {table} SET v = 0 WHERE {keys}"),
                format!("DELETE FROM {table} WHERE {keys}"),
            ] {
                assert_eq!(db.execute(&sql, ()).unwrap(), 0, "{sql}");
            }
        }
        let built = (
            cold_update_rows_walked() - updated,
            cold_delete_rows_walked() - deleted,
        );
        if built != (0, 0) {
            wrong.push(format!(
                "{table}: {built:?} rows no dictionary matched built"
            ));
        }
        // A key range from the middle of the first group to the middle of
        // the second: each group narrowed from its own first row, at the
        // rows' places in the volume
        let range = "id BETWEEN 60001 AND 70000";
        let expected = |r: i64| {
            (60_001..=70_000)
                .filter(|id| id % 10 == r)
                .collect::<Vec<i64>>()
        };
        let (walked, groups) = (cold_update_rows_walked(), write_groups_narrowed());
        let sql = format!("UPDATE {table} SET v = v + {ROWS} WHERE a = 's3' AND {range}");
        assert_eq!(db.execute(&sql, ()).unwrap(), 1000, "{sql}");
        let seen = (
            cold_update_rows_walked() - walked,
            write_groups_narrowed() - groups,
        );
        if seen != (1000, 2) {
            wrong.push(format!(
                "{sql}: (rows built, groups narrowed) {seen:?}, not (1000, 2)"
            ));
        }
        let changed: Vec<i64> = db
            .query(
                &format!("SELECT id FROM {table} WHERE v > {ROWS} ORDER BY id"),
                (),
            )
            .unwrap()
            .map(|row| row.unwrap().get::<i64>(0).unwrap())
            .collect();
        assert_eq!(changed, expected(3), "{table}: the range's rows changed");
        let (walked, groups) = (cold_delete_rows_walked(), write_groups_narrowed());
        let sql = format!("DELETE FROM {table} WHERE a = 's7' AND {range}");
        assert_eq!(db.execute(&sql, ()).unwrap(), 1000, "{sql}");
        let seen = (
            cold_delete_rows_walked() - walked,
            write_groups_narrowed() - groups,
        );
        if seen != (1000, 2) {
            wrong.push(format!(
                "{sql}: (rows asked, groups narrowed) {seen:?}, not (1000, 2)"
            ));
        }
        let gone: Vec<i64> = db
            .query(
                &format!(
                    "SELECT value FROM generate_series(1, {ROWS}) \
                     WHERE value <> 139999 AND value NOT IN (SELECT id FROM {table}) ORDER BY value"
                ),
                (),
            )
            .unwrap()
            .map(|row| row.unwrap().get::<i64>(0).unwrap())
            .collect();
        assert_eq!(gone, expected(7), "{table}: the range's rows deleted");
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_two_row_pk_range_skips_the_text_dictionary() {
    use stoolap::test_failpoints::dictionary_searches_here;

    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}?checkpoint_interval=0", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    for sql in [
        "CREATE TABLE narrow (id INTEGER PRIMARY KEY, tag TEXT, v INTEGER)",
        "INSERT INTO narrow SELECT value, 'tag' || value, 0 FROM generate_series(1, 70000)",
        "PRAGMA CHECKPOINT",
    ] {
        db.execute(sql, ()).unwrap();
    }
    db.close().unwrap();
    let db = Database::open(&dsn).unwrap();
    for sql in [
        "UPDATE narrow SET v = 1 WHERE id BETWEEN 69998 AND 69999 AND tag = 'tag69999'",
        "DELETE FROM narrow WHERE id BETWEEN 69998 AND 69999 AND tag = 'tag69998'",
    ] {
        let before = dictionary_searches_here();
        assert_eq!(db.execute(sql, ()).unwrap(), 1);
        assert_eq!(dictionary_searches_here() - before, 0, "{sql}");
    }
    let mut rows = db
        .query(
            "SELECT id, v FROM narrow WHERE id BETWEEN 69998 AND 69999",
            (),
        )
        .unwrap();
    let row = rows.next().unwrap().unwrap();
    assert_eq!(
        (row.get::<i64>(0).unwrap(), row.get::<i64>(1).unwrap()),
        (69999, 1)
    );
    assert!(rows.next().is_none());
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_sealed_write_reuses_the_text_blocks_without_a_group_cache() {
    use stoolap::test_failpoints::{take_group_column_decodes, FailpointGuard};

    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!("file://{}?checkpoint_interval=0", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    for sql in [
        "CREATE TABLE pins (id INTEGER PRIMARY KEY, tag TEXT, v INTEGER)",
        "INSERT INTO pins SELECT value, CASE value % 65536 WHEN 1 THEN 'hit' WHEN 2 THEN 'zap' ELSE 'miss' END, 0 \
         FROM generate_series(1, 70000)",
        "PRAGMA CHECKPOINT",
    ] {
        db.execute(sql, ()).unwrap();
    }
    db.close().unwrap();
    let db = Database::open(&dsn).unwrap();
    let budget: i64 = db.query_one("PRAGMA GROUP_CACHE_MB", ()).unwrap();
    db.execute("PRAGMA GROUP_CACHE_MB = 0", ()).unwrap();
    let mut actual = Vec::new();
    for sql in [
        "UPDATE pins SET v = 1 WHERE tag = 'hit'",
        "DELETE FROM pins WHERE tag = 'zap'",
    ] {
        take_group_column_decodes();
        let changed = db.execute(sql, ());
        let decoded = take_group_column_decodes()
            .into_iter()
            .filter_map(|(col, group)| (col == 1).then_some(group))
            .collect::<Vec<_>>();
        actual.push((changed, decoded));
    }
    db.execute(&format!("PRAGMA GROUP_CACHE_MB = {budget}"), ())
        .unwrap();
    for (changed, decoded) in actual {
        assert_eq!(changed.unwrap(), 2);
        assert_eq!(decoded, [0, 1]);
    }
    assert_eq!(
        db.query_one::<i64, _>("SELECT COUNT(*) FROM pins WHERE v = 1", ())
            .unwrap(),
        2
    );
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_timed_dictionary_miss_stops_before_the_next_volume() {
    use stoolap::executor::DeadlineSite;
    use stoolap::test_failpoints::{
        dictionary_searches_here, keep_deadlines, pass_deadline_after_here, FailpointGuard,
    };

    let _guard = FailpointGuard::new();
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!(
        "file://{}?checkpoint_interval=0&compact_threshold=1000",
        dir.path().display()
    );
    let db = Database::open(&dsn).unwrap();
    db.execute(
        "CREATE TABLE timed (id INTEGER PRIMARY KEY, tag TEXT, v INTEGER)",
        (),
    )
    .unwrap();
    for offset in [0, 10_000] {
        let sql = format!(
            "INSERT INTO timed SELECT value + {offset}, 'tag' || value, 0 FROM generate_series(1, 10000)"
        );
        db.execute(&sql, ()).unwrap();
        db.engine().seal_for_test().unwrap();
    }

    for evict in [false, true] {
        if evict {
            assert_eq!(db.engine().cold_volumes_for_test("timed"), (2, 2));
        }
        let missing = (0..20_000)
            .find(|suffix| {
                let sql = format!("UPDATE timed SET v = 1 WHERE tag = 'tag5x{suffix}'");
                let before = dictionary_searches_here();
                assert_eq!(db.execute(&sql, ()).unwrap(), 0);
                dictionary_searches_here() - before == 2
            })
            .unwrap_or_else(|| panic!("evict={evict}: no missing key passed both blooms"));
        for (sql, site) in [
            (
                format!("UPDATE timed SET v = 1 WHERE tag = 'tag5x{missing}'"),
                DeadlineSite::StorageUpdate,
            ),
            (
                format!("DELETE FROM timed WHERE tag = 'tag5x{missing}'"),
                DeadlineSite::StorageDelete,
            ),
        ] {
            let before = dictionary_searches_here();
            pass_deadline_after_here(site, 1);
            let result = db.execute_with_timeout(&sql, (), 3_600_000);
            keep_deadlines();
            assert!(
                matches!(result, Err(stoolap::Error::QueryCancelled)),
                "evict={evict}: {sql}: {result:?}"
            );
            assert_eq!(
                dictionary_searches_here() - before,
                1,
                "evict={evict}: {sql}"
            );
        }
        assert_eq!(
            db.query_one::<i64, _>("SELECT COUNT(*) FROM timed WHERE v = 0", ())
                .unwrap(),
            20_000
        );
    }
}

#[cfg(feature = "test-failpoints")]
fn copy_dir(from: &std::path::Path, to: &std::path::Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

/// The first timed search of a just opened volume file's dictionary reads
/// its text and is cancelled before any of its entries are built
#[cfg(feature = "test-failpoints")]
#[test]
fn a_timed_miss_in_an_unread_dictionary_builds_no_entries() {
    use stoolap::executor::DeadlineSite;
    use stoolap::test_failpoints::{
        dictionaries_built_here, dictionary_searches_here, dictionary_texts_visited_here,
        keep_deadlines, pass_deadline_after_here, FailpointGuard,
    };

    let _guard = FailpointGuard::new();
    let root = tempfile::tempdir().unwrap();
    let dsn = |name: &str| {
        format!(
            "file://{}?checkpoint_interval=0",
            root.path().join(name).display()
        )
    };
    let db = Database::open(&dsn("base")).unwrap();
    for sql in [
        "CREATE TABLE unread (id INTEGER PRIMARY KEY, tag TEXT, v INTEGER)",
        "INSERT INTO unread SELECT value, 'tag' || value, 0 FROM generate_series(1, 10000)",
        "PRAGMA CHECKPOINT",
    ] {
        db.execute(sql, ()).unwrap();
    }
    db.close().unwrap();

    // A key the bloom lets through to the dictionary, found on a copy
    copy_dir(&root.path().join("base"), &root.path().join("probe"));
    let db = Database::open(&dsn("probe")).unwrap();
    let missing = (0..20_000)
        .find(|suffix| {
            let sql = format!("UPDATE unread SET v = 1 WHERE tag = 'tag5x{suffix}'");
            let before = dictionary_searches_here();
            assert_eq!(db.execute(&sql, ()).unwrap(), 0);
            dictionary_searches_here() - before == 1
        })
        .expect("no missing key passed the bloom");
    db.close().unwrap();

    let mut visits = Vec::new();
    for (name, timed, hit, site) in [
        (
            "update",
            format!("UPDATE unread SET v = 1 WHERE tag = 'tag5x{missing}'"),
            "UPDATE unread SET v = 1 WHERE tag = 'tag5'",
            DeadlineSite::StorageUpdate,
        ),
        (
            "delete",
            format!("DELETE FROM unread WHERE tag = 'tag5x{missing}'"),
            "DELETE FROM unread WHERE tag = 'tag5'",
            DeadlineSite::StorageDelete,
        ),
    ] {
        copy_dir(&root.path().join("base"), &root.path().join(name));
        let db = Database::open(&dsn(name)).unwrap();
        let (searched, built) = (dictionary_searches_here(), dictionaries_built_here());
        let visited = dictionary_texts_visited_here();
        pass_deadline_after_here(site, 1);
        let result = db.execute_with_timeout(&timed, (), 3_600_000);
        visits.push((name, dictionary_texts_visited_here() - visited));
        keep_deadlines();
        assert!(
            matches!(result, Err(stoolap::Error::QueryCancelled)),
            "{timed}: {result:?}"
        );
        assert_eq!(dictionary_searches_here() - searched, 1, "{timed}");
        assert_eq!(dictionaries_built_here() - built, 0, "{timed}");
        assert_eq!(
            db.query_one::<i64, _>("SELECT COUNT(*) FROM unread WHERE v = 0", ())
                .unwrap(),
            10_000,
            "{timed}"
        );
        assert_eq!(db.execute(&timed, ()).unwrap(), 0, "{timed}");
        assert_eq!(db.execute(hit, ()).unwrap(), 1, "{hit}");
        db.close().unwrap();
    }
    assert!(
        visits.iter().all(|&(_, count)| (1..=8192).contains(&count)),
        "raw dictionary visits before cancellation: {visits:?}"
    );
}

/// A row group whose rows a write sees none of is passed over before its
/// filter blocks are read, so a damaged one fails no write; a group with a
/// row it sees still reads them and fails on the damage
#[cfg(feature = "test-failpoints")]
#[test]
fn a_write_by_text_keys_reads_no_block_of_a_group_it_sees_no_row_of() {
    use stoolap::test_failpoints::{fail_group_decode, FailpointGuard};
    let _guard = FailpointGuard::new();
    // Column b of the volume (id, a, b, v)
    const B: usize = 2;
    let mut wrong = Vec::new();
    let expect = |wrong: &mut Vec<String>, db: &Database, sqls: &[&str], damaged, case| {
        for sql in sqls {
            match db.execute(sql, ()) {
                Err(e) if damaged && e.to_string().contains("damaged group block") => {}
                Ok(1) if !damaged => {}
                other => wrong.push(format!("{case}: {sql} gave {other:?}")),
            }
        }
    };
    for hide in [
        "DELETE FROM t WHERE id <= 65536",
        "UPDATE t SET v = -v WHERE id <= 65536",
    ] {
        let dir = tempfile::tempdir().unwrap();
        let dsn = format!(
            "file://{}?checkpoint_interval=0&sync_mode=none",
            dir.path().display()
        );
        {
            let db = Database::open(&dsn).unwrap();
            for sql in [
                "CREATE TABLE t (id INTEGER PRIMARY KEY, a TEXT, b TEXT, v INTEGER)",
                "INSERT INTO t SELECT value, 's' || (value % 10), 'c' || value, value \
                 FROM generate_series(1, 70000)",
                "PRAGMA CHECKPOINT",
            ] {
                db.execute(sql, ()).unwrap();
            }
            db.close().unwrap();
        }
        let db = Database::open(&dsn).unwrap();
        db.execute(hide, ()).unwrap();
        // The second group holds rows the write sees: its damage fails it
        fail_group_decode(Some((B, 1)));
        let writes = [
            "UPDATE t SET v = 0 WHERE a = 's3' AND b = 'c69993'",
            "DELETE FROM t WHERE a = 's7' AND b = 'c69997'",
        ];
        expect(
            &mut wrong,
            &db,
            &writes,
            true,
            format!("{hide}, group 1 damaged"),
        );
        // The first group's rows are all hidden: its block is never read
        fail_group_decode(Some((B, 0)));
        expect(
            &mut wrong,
            &db,
            &writes,
            false,
            format!("{hide}, group 0 damaged"),
        );
        fail_group_decode(None);
        let left: Vec<(i64, i64)> = db
            .query(
                "SELECT id, v FROM t WHERE id IN (69993, 69997, 69999) ORDER BY id",
                (),
            )
            .unwrap()
            .map(|row| {
                let row = row.unwrap();
                (row.get(0).unwrap(), row.get(1).unwrap())
            })
            .collect();
        if left != [(69_993, 0), (69_999, 69_999)] {
            wrong.push(format!("{hide}: rows left {left:?}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_timed_write_checks_visibility_in_beats_before_decoding_the_filter() {
    use stoolap::executor::DeadlineSite;
    use stoolap::test_failpoints::{
        fail_group_decode, keep_deadlines, pass_deadline_after_here, write_group_visibility_probes,
        FailpointGuard,
    };

    let _guard = FailpointGuard::new();
    let mut wrong = Vec::new();
    for (rows, hidden, charges, probes) in [
        (70_000, 65_536, 1, 4096),
        (70_000, 65_535, 1, 4096),
        (3000, 2999, 2, 3000),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let dsn = format!("file://{}?checkpoint_interval=0", dir.path().display());
        let db = Database::open(&dsn).unwrap();
        db.execute(
            "CREATE TABLE t (id INTEGER PRIMARY KEY, tag TEXT, v INTEGER)",
            (),
        )
        .unwrap();
        db.execute(
            &format!("INSERT INTO t SELECT value, 'hit', 0 FROM generate_series(1, {rows})"),
            (),
        )
        .unwrap();
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        db.close().unwrap();
        let db = Database::open(&dsn).unwrap();
        assert_eq!(
            db.execute("DELETE FROM t WHERE id <= $1", (hidden,))
                .unwrap(),
            hidden
        );
        fail_group_decode(Some((1, 0)));
        for (site, sql) in [
            (
                DeadlineSite::StorageUpdate,
                "UPDATE t SET v = 1 WHERE tag = 'hit'",
            ),
            (
                DeadlineSite::StorageDelete,
                "DELETE FROM t WHERE tag = 'hit'",
            ),
        ] {
            let before = write_group_visibility_probes();
            pass_deadline_after_here(site, charges);
            let result = db.execute_with_timeout(sql, (), 60_000);
            keep_deadlines();
            let actual = write_group_visibility_probes() - before;
            if !matches!(result, Err(stoolap::Error::QueryCancelled)) || actual != probes {
                wrong.push(format!(
                    "{sql}, {hidden}/{rows} hidden: {result:?}, {actual} probes, expected {probes}"
                ));
            }
        }
        fail_group_decode(None);
        assert_eq!(
            db.query_one::<i64, _>("SELECT COUNT(*) FROM t WHERE v = 0", ())
                .unwrap(),
            rows - hidden,
        );
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_write_does_not_list_rows_it_found_hidden_as_candidates() {
    use stoolap::test_failpoints::{write_group_candidates, FailpointGuard};

    let _guard = FailpointGuard::new();
    let mut wrong = Vec::new();
    for (sql, left) in [
        ("UPDATE t SET v = 1 WHERE tag = 'hit'", vec![(65_536, 1)]),
        ("DELETE FROM t WHERE tag = 'hit'", vec![]),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let dsn = format!("file://{}?checkpoint_interval=0", dir.path().display());
        let db = Database::open(&dsn).unwrap();
        for sql in [
            "CREATE TABLE t (id INTEGER PRIMARY KEY, tag TEXT, v INTEGER)",
            "INSERT INTO t SELECT value, 'hit', 0 FROM generate_series(1, 65536)",
            "PRAGMA CHECKPOINT",
        ] {
            db.execute(sql, ()).unwrap();
        }
        db.close().unwrap();
        let db = Database::open(&dsn).unwrap();
        // One row group, every row but its last hidden by a tombstone
        assert_eq!(
            db.execute("DELETE FROM t WHERE id < 65536", ()).unwrap(),
            65_535
        );
        let before = write_group_candidates();
        let affected = db.execute(sql, ()).unwrap();
        let candidates = write_group_candidates() - before;
        let rows: Vec<(i64, i64)> = db
            .query("SELECT id, v FROM t ORDER BY id", ())
            .unwrap()
            .map(|row| {
                let row = row.unwrap();
                (row.get(0).unwrap(), row.get(1).unwrap())
            })
            .collect();
        if (affected, candidates, &rows) != (1, 1, &left) {
            wrong.push(format!(
                "{sql}: {affected} affected, {candidates} candidates, rows {rows:?}"
            ));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[cfg(feature = "test-failpoints")]
#[test]
fn a_fallible_numeric_filter_does_not_recollect_comparisons() {
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    };
    use stoolap::common::KeyMap;
    use stoolap::core::{Operator, Row, Schema, Value};
    use stoolap::executor::Deadline;
    use stoolap::functions::scalar::AbsFunction;
    use stoolap::storage::expression::{
        AndExpr, ComparisonExpr, Expression, FunctionArg, FunctionExpr,
    };
    use stoolap::storage::traits::{Engine, ScanAccess};

    #[derive(Clone, Debug)]
    struct CountedComparison(ComparisonExpr, Arc<AtomicUsize>);

    impl Expression for CountedComparison {
        fn evaluate(&self, row: &Row) -> stoolap::Result<bool> {
            self.0.evaluate(row)
        }

        fn evaluate_fast(&self, row: &Row) -> bool {
            self.0.evaluate_fast(row)
        }

        fn with_aliases(&self, aliases: &KeyMap<String, String>) -> Box<dyn Expression> {
            self.0.with_aliases(aliases)
        }

        fn prepare_for_schema(&mut self, schema: &Schema) {
            self.0.prepare_for_schema(schema);
        }

        fn is_prepared(&self) -> bool {
            self.0.is_prepared()
        }

        fn collect_column_indices(&self, out: &mut Vec<usize>) -> bool {
            self.0.collect_column_indices(out)
        }

        fn collect_comparisons(&self) -> Vec<(&str, Operator, &Value)> {
            self.1.fetch_add(1, Ordering::Relaxed);
            self.0.collect_comparisons()
        }

        fn clone_box(&self) -> Box<dyn Expression> {
            Box::new(self.clone())
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(&format!(
        "file://{}?checkpoint_interval=0",
        dir.path().display()
    ))
    .unwrap();
    for sql in [
        "CREATE TABLE t (id INTEGER PRIMARY KEY, x INTEGER, y INTEGER)",
        "INSERT INTO t VALUES (1, -1, 0), (2, 1, 0)",
        "PRAGMA CHECKPOINT",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let mut counts = Vec::new();
    for update in [true, false] {
        let mut tx = db.engine().begin_transaction().unwrap();
        let mut table = tx.get_table("t").unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let mut filter = AndExpr::new(vec![
            Box::new(CountedComparison(
                ComparisonExpr::new("x", Operator::Gte, Value::Integer(0)),
                Arc::clone(&calls),
            )),
            Box::new(FunctionExpr::new(
                Arc::new(AbsFunction),
                vec![FunctionArg::Column("y".to_string())],
                Operator::Gte,
                Value::Integer(0),
            )),
        ]);
        filter.prepare_for_schema(table.schema());
        let affected = if update {
            table.update(
                ScanAccess::Seq,
                Some(&filter),
                &mut |_, mut row| {
                    row.set(2, Value::Integer(1))?;
                    Ok((row, true))
                },
                Deadline::NONE,
            )
        } else {
            table.delete(ScanAccess::Seq, Some(&filter), Deadline::NONE)
        };
        assert_eq!(affected.unwrap(), 1, "update={update}");
        counts.push(calls.load(Ordering::Relaxed));
        let mut rows: Vec<_> = table
            .collect_all_rows(None)
            .unwrap()
            .iter()
            .map(|(id, row)| (*id, row[2].as_int64().unwrap()))
            .collect();
        rows.sort_unstable();
        let expected: &[(i64, i64)] = if update { &[(1, 0), (2, 1)] } else { &[(1, 0)] };
        assert_eq!(rows, expected, "update={update}");
        drop(table);
        tx.rollback().unwrap();
    }
    assert_eq!(
        counts,
        [1, 1],
        "comparison collections for UPDATE and DELETE"
    );
}
