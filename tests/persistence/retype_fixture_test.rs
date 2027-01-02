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

//! Databases an older build left after a column type change open with every
//! layer in the schema type, or refuse to open with their files kept. The
//! fixtures and how they were written are in tests/fixtures/retype

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use stoolap::Database;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/retype")
        .join(name)
}

fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

/// Every file under `root` with its content, by path relative to `root`;
/// the lock file an open database holds (locked against reads on Windows)
/// is left out
fn contents(root: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
    fn walk(root: &Path, dir: &Path, out: &mut BTreeMap<PathBuf, Vec<u8>>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                walk(root, &path, out);
            } else if path.file_name().is_some_and(|name| name != "db.lock") {
                let content = std::fs::read(&path).unwrap();
                out.insert(path.strip_prefix(root).unwrap().to_path_buf(), content);
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(root, root, &mut out);
    out
}

fn open(name: &str) -> (tempfile::TempDir, stoolap::Result<Database>) {
    let dir = tempfile::tempdir().unwrap();
    copy_tree(&fixture(name), dir.path());
    let db = Database::open(&format!("file://{}", dir.path().display()));
    (dir, db)
}

fn rows(db: &Database, sql: &str) -> Vec<String> {
    db.query(sql, ())
        .unwrap()
        .map(|r| {
            let r = r.unwrap();
            (0..r.len())
                .map(|i| format!("{:?}", r.get_value(i).unwrap()))
                .collect::<Vec<_>>()
                .join(",")
        })
        .collect()
}

fn refused_by(db: &Database, sql: &str) -> Option<i64> {
    match db.execute(sql, ()) {
        Ok(_) => None,
        Err(stoolap::Error::UniqueConstraint { row_id, .. }) => Some(row_id),
        Err(e) => panic!("{sql}: {e:?}"),
    }
}

#[test]
fn old_typed_volumes_open_cast_to_the_schema_type() {
    let (_dir, db) = open("old_typed_volumes");
    let db = db.unwrap();
    assert_eq!(
        rows(&db, "SELECT id, k FROM t ORDER BY id"),
        ["Integer(1),Text(\"7\")", "Integer(2),Text(\"8\")"]
    );
    assert_eq!(rows(&db, "SELECT id FROM t WHERE k = '7'"), ["Integer(1)"]);
    assert_eq!(refused_by(&db, "INSERT INTO t VALUES (3, '7')"), Some(1));
}

/// The first four bytes of every volume file under `root`, its format's name
fn volume_formats(root: &Path) -> Vec<String> {
    contents(root)
        .into_iter()
        .filter(|(path, _)| path.extension().is_some_and(|end| end == "vol"))
        .map(|(_, content)| String::from_utf8_lossy(&content[..4]).into_owned())
        .collect()
}

/// v0.4.2 sealed the 7 and the 7.5 below as 0, and took the volume's bounds
/// and statistics from the 7 and the 7.5
#[test]
fn a_volume_sealed_after_a_type_change_answers_from_its_cells() {
    let dir = tempfile::tempdir().unwrap();
    copy_tree(&fixture("retyped_before_seal"), dir.path());
    let dsn = format!("file://{}?checkpoint_interval=3600", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    assert_eq!(rows(&db, "SELECT x FROM t WHERE id = 1"), ["Float(0.0)"]);
    assert_eq!(rows(&db, "SELECT x FROM f WHERE id = 1"), ["Integer(0)"]);
    for table in ["t", "f"] {
        let add = format!("ALTER TABLE {table} ADD COLUMN d INTEGER DEFAULT 7");
        db.execute(&add, ()).unwrap();
    }
    // The statement, its answer, and the proofs it takes from the volume of
    // the older format and from the one a compaction writes in its place
    let none: &[&str] = &[];
    let proved: &[&str] = &["volume.condition_proved"];
    let statistics: &[&str] = &["volume.statistics"];
    let both: &[&str] = &["volume.condition_proved", "volume.statistics"];
    let cases = [
        ("COUNT(*) FROM t WHERE x >= 6.5", "Integer(2)", [none, none]),
        ("COUNT(*) FROM f WHERE x >= 6", "Integer(2)", [none, none]),
        ("COUNT(*) FROM t WHERE x >= 0", "Integer(3)", [none, both]),
        // No id is zero, so the older volume keeps its bounds
        ("MIN(x) FROM t WHERE id >= 1", "Float(0.0)", [proved, both]),
        ("MIN(x) FROM f WHERE id >= 1", "Integer(0)", [proved, both]),
        (
            "SUM(x), MAX(x) FROM f WHERE id >= 1",
            "Integer(14),Integer(8)",
            [proved, both],
        ),
        // The older volume lacks the added column, whose default is compared
        // once for it: that leaves no condition and proves none
        ("MIN(x) FROM t WHERE d = 7", "Float(0.0)", [none, both]),
        ("SUM(x) FROM f WHERE d = 7", "Integer(14)", [none, both]),
        (
            "COUNT(*), COUNT(x) FROM t WHERE d = 7",
            "Integer(3),Integer(3)",
            [statistics, both],
        ),
        ("MIN(x), MAX(x) FROM t", "Float(0.0),Float(8.5)", [none; 2]),
        ("MIN(x), MAX(x) FROM f", "Integer(0),Integer(8)", [none; 2]),
        ("SUM(x), AVG(x) FROM t", "Float(15.0),Float(5.0)", [none; 2]),
        ("SUM(x) FROM f", "Integer(14)", [none; 2]),
        ("COUNT(*) FROM t WHERE x < 1", "Integer(1)", [none; 2]),
        ("COUNT(*) FROM f WHERE x <= 0", "Integer(1)", [none; 2]),
        ("id FROM t WHERE x < 1", "Integer(1)", [none; 2]),
        ("id FROM f WHERE x = 0", "Integer(1)", [none; 2]),
        ("id FROM t ORDER BY x LIMIT 1", "Integer(1)", [none; 2]),
        ("id FROM f ORDER BY x LIMIT 1", "Integer(1)", [none; 2]),
    ];
    let mut wrong = Vec::new();
    for (at, format) in ["STV4", "STV5"].into_iter().enumerate() {
        assert_eq!(volume_formats(dir.path()), [format; 2]);
        for (sql, expected, proofs) in &cases {
            let given = rows(&db, &format!("SELECT {sql}"));
            let plan = rows(&db, &format!("EXPLAIN ANALYZE SELECT {sql}")).join("\n");
            let words = plan.split([' ', ',', '"']);
            let taken: Vec<_> = words.filter(|word| word.starts_with("volume.")).collect();
            if given != [*expected] || taken != proofs[at] {
                wrong.push(format!("{format}: {sql}: {given:?}, proofs {taken:?}"));
            }
        }
        db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// v0.4.2 sealed the NaN of `t`, whose x became an INTEGER, as 0 and left it
/// out of the statistics' count; that of `f`, still a FLOAT, is a NaN
#[test]
fn a_nan_sealed_after_a_type_change_answers_from_its_cell() {
    let dir = tempfile::tempdir().unwrap();
    copy_tree(&fixture("nan_before_seal"), dir.path());
    let dsn = format!("file://{}?checkpoint_interval=3600", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    let mut wrong = Vec::new();
    for index in [false, true] {
        for (table, cell, float) in [("t", "Integer(0)", "0.0"), ("f", "Float(NaN)", "NaN")] {
            if index {
                let create = format!("CREATE INDEX {table}_x ON {table} (x)");
                db.execute(&create, ()).unwrap();
            }
            let mean = format!("Float({float})");
            for (value, expected) in [
                ("x", cell),
                ("MIN(x)", cell),
                ("MAX(x)", cell),
                ("SUM(x)", cell),
                ("AVG(x)", &mean),
                ("COUNT(x)", "Integer(1)"),
            ] {
                for filter in ["", " WHERE id >= 1"] {
                    let sql = format!("SELECT {value} FROM {table}{filter}");
                    let given = rows(&db, &sql);
                    if given != [expected] {
                        wrong.push(format!("index {index}: {sql}: {given:?}"));
                    }
                }
            }
        }
    }
    assert_eq!(volume_formats(dir.path()), ["STV4"; 2]);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

#[test]
fn a_float_sum_of_a_column_without_bounds_is_taken_from_one_read() {
    let dir = tempfile::tempdir().unwrap();
    copy_tree(&fixture("retyped_before_seal"), dir.path());
    let dsn = format!("file://{}?checkpoint_interval=3600", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    for (deleted, expected) in [
        (false, "Float(15.0),Float(5.0)"),
        (true, "Float(8.5),Float(4.25)"),
    ] {
        if deleted {
            db.execute("DELETE FROM t WHERE id = 2", ()).unwrap();
        }
        let sql = "SELECT SUM(x), AVG(x) FROM t";
        assert_eq!(rows(&db, sql), [expected]);
        let plan = rows(&db, &format!("EXPLAIN ANALYZE {sql}")).join("\n");
        assert!(plan.contains("aggregate.stats"), "{deleted}: {plan}");
    }
    assert_eq!(volume_formats(dir.path()), ["STV4"; 2]);
}

#[test]
fn an_index_on_a_column_sealed_after_a_type_change_answers_from_its_cells() {
    let dir = tempfile::tempdir().unwrap();
    copy_tree(&fixture("retyped_before_seal"), dir.path());
    let dsn = format!("file://{}?checkpoint_interval=3600", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    for (table, least, greatest, added) in [
        ("t", "Float(0.0)", "Float(8.5)", "(4, 0.0)"),
        ("f", "Integer(0)", "Integer(8)", "(4, 0)"),
    ] {
        let index = format!("CREATE UNIQUE INDEX {table}_x ON {table} (x)");
        db.execute(&index, ()).unwrap();
        assert_eq!(rows(&db, &format!("SELECT MIN(x) FROM {table}")), [least]);
        let most = rows(&db, &format!("SELECT MAX(x) FROM {table}"));
        assert_eq!(most, [greatest]);
        // With a bound of its own, the index still leaves the volume's to the rows
        let hot = format!("INSERT INTO {table} VALUES (5, 2)");
        db.execute(&hot, ()).unwrap();
        assert_eq!(rows(&db, &format!("SELECT MIN(x) FROM {table}")), [least]);
        let most = rows(&db, &format!("SELECT MAX(x) FROM {table}"));
        assert_eq!(most, [greatest]);
        let insert = format!("INSERT INTO {table} VALUES {added}");
        assert_eq!(refused_by(&db, &insert), Some(1), "{insert}");
        let change = format!("UPDATE {table} SET x = 1 WHERE x < 1");
        assert_eq!(db.execute(&change, ()).unwrap(), 1, "{change}");
    }
    assert_eq!(volume_formats(dir.path()), ["STV4"; 2]);
}

#[test]
fn volumes_that_collide_once_cast_refuse_to_open_and_keep_their_files() {
    let source = contents(&fixture("colliding_volumes"));
    let (dir, db) = open("colliding_volumes");
    let error = match db {
        Ok(db) => panic!("opened: {:?}", rows(&db, "SELECT id, k FROM t ORDER BY id")),
        Err(error) => error.to_string(),
    };
    assert!(
        error.contains("t") && error.to_lowercase().contains("unique"),
        "{error}"
    );
    let after = contents(dir.path());
    for (path, content) in &source {
        assert_eq!(after.get(path), Some(content), "{} kept", path.display());
    }
}

#[test]
fn a_row_logged_before_a_change_and_marked_after_it_recovers_in_the_new_type() {
    let (_dir, db) = open("row_alter_marker");
    let db = db.unwrap();
    assert_eq!(
        rows(&db, "SELECT id, k FROM t ORDER BY id"),
        ["Integer(1),Text(\"7\")", "Integer(2),Text(\"8\")"]
    );
    assert_eq!(refused_by(&db, "INSERT INTO t VALUES (3, '8')"), Some(2));
}

#[test]
fn a_type_change_whose_replay_fails_stops_the_open_and_keeps_the_log() {
    let source = contents(&fixture("hot_colliding"));
    let (dir, db) = open("hot_colliding");
    let error = match db {
        Ok(db) => panic!("opened: {:?}", rows(&db, "SELECT id, k FROM t ORDER BY id")),
        Err(error) => error.to_string(),
    };
    assert!(error.contains("column type change"), "{error}");
    let after = contents(dir.path());
    for (path, content) in &source {
        assert_eq!(after.get(path), Some(content), "{} kept", path.display());
    }
}

#[test]
fn replay_casts_at_each_change_in_order() {
    let (_dir, db) = open("text_integer_text");
    let db = db.unwrap();
    assert_eq!(
        rows(&db, "SELECT id, k FROM t"),
        ["Integer(1),Text(\"7\")"],
        "'007' became 7, then '7'"
    );
}

#[test]
fn a_type_change_of_a_table_whose_names_the_open_pinned_is_accepted() {
    for (name, column) in [
        ("unversioned_renames", "k"),
        ("sealed_between_renames", "k"),
        ("dropped_before_seal", "k"),
        ("passed_name_added_again", "k"),
        ("dropped_after_reopen", "c"),
    ] {
        let dir = tempfile::tempdir().unwrap();
        copy_tree(&fixture(name), dir.path());
        let dsn = format!("file://{}?checkpoint_interval=3600", dir.path().display());
        let db = Database::open(&dsn).unwrap_or_else(|error| panic!("{name}: {error}"));
        let held = format!("SELECT COUNT(*) FROM t WHERE {column} IS NOT NULL");
        let before = rows(&db, &held);
        db.execute(&format!("ALTER TABLE t MODIFY COLUMN {column} TEXT"), ())
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let texts = format!("SELECT COUNT(*) FROM t WHERE TYPEOF({column}) = 'TEXT'");
        assert_eq!(rows(&db, &texts), before, "{name}: rows held as TEXT");
        db.close().unwrap();
        let db = Database::open(&dsn).unwrap_or_else(|error| panic!("{name} reopened: {error}"));
        assert_eq!(rows(&db, &texts), before, "{name}: after a reopen");
    }
}

#[test]
fn an_old_typed_volume_under_unversioned_renames_refuses_to_open_and_keeps_the_files() {
    let source = contents(&fixture("unversioned_old_typed"));
    let (dir, db) = open("unversioned_old_typed");
    let error = match db {
        Ok(db) => panic!("opened: {:?}", rows(&db, "SELECT id, b, k FROM t")),
        Err(error) => error.to_string(),
    };
    assert!(
        error.contains("table 't'") && error.contains("recreate the table"),
        "{error}"
    );
    let after = contents(dir.path());
    for (path, content) in &source {
        assert_eq!(after.get(path), Some(content), "{} kept", path.display());
    }
}

#[test]
fn a_volume_whose_reading_turns_on_an_old_drop_is_not_rewritten() {
    let dir = tempfile::tempdir().unwrap();
    copy_tree(&fixture("name_dropped_after_reopen"), dir.path());
    let dsn = format!("file://{}?checkpoint_interval=3600", dir.path().display());
    let db = Database::open(&dsn).unwrap();
    let before = contents(dir.path());
    let message = match db.execute("ALTER TABLE t MODIFY COLUMN k TEXT", ()) {
        Err(stoolap::Error::NotSupported(message)) => message,
        other => panic!("{other:?}"),
    };
    assert!(
        message.contains("table 't'")
            && message.contains("'x'")
            && message.contains("recreate the table"),
        "{message}"
    );
    assert_eq!(contents(dir.path()), before, "a file changed");
    db.close().unwrap();
    Database::open(&dsn).unwrap();
}
