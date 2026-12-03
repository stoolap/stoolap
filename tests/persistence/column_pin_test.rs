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

//! A table in which v0.4.0 or v0.4.1 renamed a column is written again at
//! its first open under the names it is read by: it keeps reading what
//! commit 2cee7aee read from it at a first open, through a compaction and
//! a reopen, and every change made after is walked in order

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use stoolap::storage::volume::manifest::table_dir_named;
use stoolap::Database;

type Files = BTreeMap<PathBuf, Vec<u8>>;

fn files(dir: &Path) -> Files {
    let mut found = Files::new();
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            found.extend(files(&path));
        } else {
            found.insert(path.clone(), std::fs::read(&path).unwrap());
        }
    }
    found
}

fn with_extension(files: &Files, extension: &str) -> usize {
    (files.keys())
        .filter(|path| path.extension().is_some_and(|e| e == extension))
        .count()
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

/// A copy of fixture `name` with its DSN, `options` added
fn fixture(name: &str, options: &str) -> (tempfile::TempDir, String) {
    let dir = tempfile::tempdir().unwrap();
    let from = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/column_pin")
        .join(name);
    copy_tree(&from, dir.path());
    let dsn = format!(
        "file://{}?checkpoint_interval=3600{options}",
        dir.path().display()
    );
    (dir, dsn)
}

fn ints(db: &Database, sql: &str) -> Vec<Vec<Option<i64>>> {
    db.query(sql, ())
        .unwrap_or_else(|e| panic!("{sql}: {e}"))
        .map(|row| {
            let row = row.unwrap();
            (0..row.len()).map(|i| row.get(i).unwrap()).collect()
        })
        .collect()
}

/// Each row's columns as text, NULL as `-`, joined by `|`
fn texts(db: &Database, sql: &str) -> Vec<String> {
    db.query(sql, ())
        .unwrap_or_else(|e| panic!("{sql}: {e}"))
        .map(|row| {
            let row = row.unwrap();
            (0..row.len())
                .map(|i| row.get::<Option<String>>(i).unwrap().unwrap_or("-".into()))
                .collect::<Vec<_>>()
                .join("|")
        })
        .collect()
}

fn run(db: &Database, statements: &[&str]) {
    for sql in statements {
        db.execute(sql, ()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
}

const N: Option<i64> = None;

fn row<const W: usize>(values: [i64; W]) -> Vec<Option<i64>> {
    values.iter().map(|&v| Some(v)).collect()
}

/// A fixture, the statement that reads it and its rows
type History = (&'static str, &'static str, Vec<Vec<Option<i64>>>);

/// The three random histories with what 2cee7aee read from each at its
/// first open; its own compaction changed every one of them
fn histories() -> [History; 3] {
    [
        (
            "h004",
            "SELECT id, q, a, y FROM u WHERE id < 1000 ORDER BY id",
            vec![
                vec![Some(1), Some(22), N, N],
                vec![Some(2), N, N, N],
                vec![Some(3), N, N, N],
                vec![Some(4), N, N, N],
            ],
        ),
        (
            "h006",
            "SELECT id, q, a, p, y FROM u WHERE id < 1000 ORDER BY id",
            vec![
                row([1, 22, 11, 78, 73]),
                row([2, 203, 200, 201, 73]),
                row([3, 303, 300, 301, 73]),
            ],
        ),
        (
            "h008",
            "SELECT id, a, x, q FROM u WHERE id < 1000 ORDER BY id",
            vec![
                row([1, 22, 71, 11]),
                row([2, 200, 71, 75]),
                row([3, 300, 71, 75]),
                row([4, 400, 71, 75]),
                row([5, 500, 71, 75]),
            ],
        ),
    ]
}

#[test]
fn a_pinned_table_reads_what_it_read_through_a_compaction_and_a_reopen() {
    for (name, read, expected) in histories() {
        let (dir, dsn) = fixture(name, "&compact_threshold=2");
        let db = Database::open(&dsn).unwrap();
        assert_eq!(ints(&db, read), expected, "{name}: first open");
        db.close().unwrap();

        let db = Database::open(&dsn).unwrap();
        assert_eq!(ints(&db, read), expected, "{name}: second open");
        let volumes = |dir: &Path| with_extension(&files(&dir.join("volumes")), "vol");
        let mut before = volumes(dir.path());
        let mut merged = false;
        for id in 1000..1012 {
            run(
                &db,
                &[
                    &format!("INSERT INTO u (id) VALUES ({id})"),
                    "PRAGMA CHECKPOINT",
                ],
            );
            let now = volumes(dir.path());
            if now < before + 1 {
                merged = true;
                break;
            }
            before = now;
        }
        assert!(merged, "{name}: no checkpoint merged the volumes");
        assert_eq!(ints(&db, read), expected, "{name}: after a compaction");
        db.close().unwrap();

        let db = Database::open(&dsn).unwrap();
        assert_eq!(ints(&db, read), expected, "{name}: after a reopen");
    }
}

#[test]
fn a_rename_made_after_the_pin_keeps_the_row_s_values() {
    let (_dir, dsn) = fixture("twice_int", "");
    let db = Database::open(&dsn).unwrap();
    let before = "SELECT CAST(id AS TEXT), CAST(b AS TEXT), l FROM u";
    assert_eq!(texts(&db, before), ["1|11|own"]);
    run(
        &db,
        &[
            "ALTER TABLE u RENAME COLUMN b TO c",
            "ALTER TABLE u RENAME COLUMN l TO m",
        ],
    );
    let after = "SELECT CAST(id AS TEXT), CAST(c AS TEXT), m FROM u";
    assert_eq!(texts(&db, after), ["1|11|own"], "at once");
    run(&db, &["PRAGMA CHECKPOINT"]);
    db.close().unwrap();

    let db = Database::open(&dsn).unwrap();
    assert_eq!(texts(&db, after), ["1|11|own"], "after a reopen");
}

#[test]
fn a_rename_made_before_the_pin_keeps_the_default_the_row_read() {
    let (_dir, dsn) = fixture("renamed_again", "");
    let db = Database::open(&dsn).unwrap();
    let read = "SELECT CAST(id AS TEXT), CAST(c AS TEXT), m FROM u";
    assert_eq!(texts(&db, read), ["1|9|dflt"], "what 54efcb62 read");
    run(
        &db,
        &[
            "ALTER TABLE u RENAME COLUMN c TO d",
            "INSERT INTO u VALUES (2, 20, 'two')",
            "PRAGMA CHECKPOINT",
        ],
    );
    db.close().unwrap();

    let db = Database::open(&dsn).unwrap();
    let renamed = "SELECT CAST(id AS TEXT), CAST(d AS TEXT), m FROM u ORDER BY id";
    assert_eq!(texts(&db, renamed), ["1|9|dflt", "2|20|two"]);
}

/// A DEFAULT of another type left in the log reads in the column's type at
/// the first open and the second, as commit ad985bec reads it (#1333). The
/// pin leaves the column out of the volume, so the DEFAULT is what is read
#[test]
fn a_default_of_another_type_reads_as_at_the_first_open_after_a_reopen() {
    let (_dir, dsn) = fixture("wal_rename", "");
    let read = "SELECT CAST(s AS TEXT), TYPEOF(s), CAST(n AS TEXT), TYPEOF(n), \
                CAST(s2 AS TEXT), TYPEOF(s2), CAST(nn AS TEXT), CAST(y AS TEXT) FROM u";
    let expected = ["true|TEXT|7|INTEGER|42|TEXT|-|22"];
    let db = Database::open(&dsn).unwrap();
    assert_eq!(texts(&db, read), expected, "first open");
    db.close().unwrap();

    let db = Database::open(&dsn).unwrap();
    assert_eq!(texts(&db, read), expected, "second open");
}

#[test]
fn the_indexes_of_a_pinned_table_stay_as_they_were_listed() {
    let (dir, dsn) = fixture("index", "&cleanup=off");
    let db = Database::open(&dsn).unwrap();
    let mut listed = texts(&db, "SHOW INDEXES FROM i1");
    listed.sort();
    assert_eq!(
        listed,
        [
            "i1|i1_a|a|BTREE|false|",
            "i1|i1_d|d|BTREE|false|",
            "i1|i1_t|t|HASH|false|",
            "i1|i1_x|x|BTREE|false|",
        ]
    );
    let plan = |sql: &str| texts(&db, &format!("EXPLAIN {sql}")).join(" / ");
    let by_y = plan("SELECT id FROM i1 WHERE y = 22");
    assert!(
        by_y.contains("SeqScan") && !by_y.contains("i1_x"),
        "an index on a name the schema no longer has was bound: {by_y}"
    );
    let by_d = plan("SELECT id FROM i1 WHERE d = 5");
    assert!(by_d.contains("Index i1_d"), "{by_d}");
    assert_eq!(
        ints(&db, "SELECT id FROM i1 WHERE d = 5 ORDER BY id"),
        [[Some(1)], [Some(2)], [Some(3)]]
    );
    assert_eq!(ints(&db, "SELECT id FROM i1 WHERE a = 12"), [[Some(2)]]);
    assert_eq!(ints(&db, "SELECT id FROM i1 WHERE y = 23"), [[Some(2)]]);
    // Each volume written again has the side file of the indexes it holds
    let written = files(&dir.path().join("volumes"));
    assert_eq!(with_extension(&written, "vol"), 2);
    assert_eq!(with_extension(&written, "sidx"), 2);
}

#[test]
fn a_second_open_writes_no_volume_again() {
    let (dir, dsn) = fixture("twice_int", "");
    Database::open(&dsn).unwrap().close().unwrap();
    let volumes = |dir: &Path| -> Vec<PathBuf> {
        (files(&dir.join("volumes")).into_keys())
            .filter(|path| path.extension().is_some_and(|e| e == "vol"))
            .collect()
    };
    let pinned = volumes(dir.path());
    assert_eq!(pinned.len(), 1);
    let db = Database::open(&dsn).unwrap();
    assert_eq!(volumes(dir.path()), pinned, "a volume was written again");
    // A table with a history and no volume is pinned too: its type changes
    run(&db, &["ALTER TABLE z MODIFY COLUMN b TEXT"]);
}

#[test]
fn a_column_added_under_a_reused_name_begins_there_in_a_pinned_table() {
    let (_dir, dsn) = fixture("twice_int", "");
    let db = Database::open(&dsn).unwrap();
    run(
        &db,
        &[
            "ALTER TABLE u RENAME COLUMN b TO p",
            "ALTER TABLE u DROP COLUMN p",
            "ALTER TABLE u ADD COLUMN b INTEGER",
            "PRAGMA CHECKPOINT",
        ],
    );
    let read = "SELECT CAST(id AS TEXT), CAST(b AS TEXT), l FROM u";
    assert_eq!(texts(&db, read), ["1|-|own"]);
    db.close().unwrap();

    let db = Database::open(&dsn).unwrap();
    assert_eq!(texts(&db, read), ["1|-|own"], "after a reopen");
}

#[test]
fn the_volumes_written_again_stand_in_their_sources_order() {
    let (_dir, dsn) = fixture("two_volumes", "");
    let db = Database::open(&dsn).unwrap();
    // With no ORDER BY a scan reads the volumes as the manifest lists them
    let read = "SELECT CAST(id AS TEXT), CAST(b AS TEXT), l FROM u";
    assert_eq!(texts(&db, read), ["1|11|own", "2|12|two"]);
}

/// The volume files under `dir`, in the order of their names
fn volume_files(dir: &Path) -> Vec<PathBuf> {
    (files(dir).into_keys())
        .filter(|path| path.extension().is_some_and(|e| e == "vol"))
        .collect()
}

/// Flips the byte at `at` of `volume`: one of a column block, which the
/// open does not read when it loads a volume of the current format
fn damage(volume: &Path, at: usize) {
    let mut bytes = std::fs::read(volume).unwrap();
    bytes[at] ^= 0xFF;
    std::fs::write(volume, &bytes).unwrap();
}

fn dir_of_table(root: &Path, table: &str) -> PathBuf {
    table_dir_named(&root.join("volumes"), table).unwrap()
}

#[test]
fn a_volume_left_with_no_column_reads_the_default_after_a_reopen() {
    let (_dir, dsn) = fixture("no_column", "");
    let read = "SELECT CAST(c AS TEXT), TYPEOF(c) FROM t";
    let db = Database::open(&dsn).unwrap();
    assert_eq!(texts(&db, read), ["7|INTEGER"], "what 54efcb62 read");
    let checked = texts(&db, "PRAGMA VERIFY");
    assert!(
        checked.len() == 1 && checked[0].contains("|ok|"),
        "{checked:?}"
    );
    db.close().unwrap();

    let db = Database::open(&dsn).unwrap();
    assert_eq!(texts(&db, read), ["7|INTEGER"], "after a reopen");
    run(&db, &["INSERT INTO t VALUES (8)", "PRAGMA CHECKPOINT"]);
    let mut all = texts(&db, "SELECT CAST(c AS TEXT) FROM t");
    all.sort();
    assert_eq!(all, ["7", "8"]);
}

#[test]
fn a_table_whose_volume_is_gone_is_not_dropped_while_its_renames_have_no_order() {
    // A volume of v0.4.0's format and one of the current format
    for name in ["twice_int", "renamed_again"] {
        let (dir, dsn) = fixture(name, "");
        for volume in volume_files(&dir_of_table(dir.path(), "u")) {
            std::fs::remove_file(volume).unwrap();
        }
        let before = files(&dir.path().join("volumes"));
        let db = Database::open(&dsn).unwrap();
        for sql in ["SELECT * FROM u", "DROP TABLE u"] {
            let refused = db.execute(sql, ()).unwrap_err().to_string();
            assert!(
                refused.contains("table 'u' is unavailable")
                    && refused.contains("no file of it is removed"),
                "{name}: {sql}: {refused}"
            );
        }
        run(
            &db,
            &[
                "CREATE TABLE ok (id INTEGER PRIMARY KEY)",
                "INSERT INTO ok VALUES (1)",
                "PRAGMA CHECKPOINT",
            ],
        );
        db.close().unwrap();
        let after = files(&dir.path().join("volumes"));
        for (path, bytes) in &before {
            assert_eq!(after.get(path), Some(bytes), "{name}: {path:?} changed");
        }
    }
}

/// Table `damaged` is unavailable, and table ok, which holds (1, 10), is
/// read and written beside it
fn assert_the_other_table_works(db: &Database, damaged: &str, why: &str) {
    let read = format!("SELECT * FROM {damaged}");
    let refused = db.execute(&read, ()).unwrap_err().to_string();
    assert!(
        refused.contains(&format!("table '{damaged}' is unavailable")) && refused.contains(why),
        "{refused}"
    );
    let ok = "SELECT id, n FROM ok ORDER BY id";
    assert_eq!(ints(db, ok), [[Some(1), Some(10)]]);
    run(db, &["INSERT INTO ok VALUES (2, 20)", "PRAGMA CHECKPOINT"]);
    assert_eq!(ints(db, ok), [[Some(1), Some(10)], [Some(2), Some(20)]]);
}

#[test]
fn a_vector_block_that_does_not_read_leaves_the_other_table_open() {
    let (dir, dsn) = fixture("vector", "");
    damage(&volume_files(&dir_of_table(dir.path(), "g"))[0], 60);
    let db = Database::open(&dsn).unwrap();
    assert_the_other_table_works(&db, "g", "not settled");
}

#[test]
fn a_nanosecond_block_that_does_not_read_leaves_the_other_table_open() {
    let (dir, dsn) = fixture("nanos_beside", "");
    damage(&volume_files(&dir_of_table(dir.path(), "t"))[0], 36);
    let db = Database::open(&dsn).unwrap();
    assert_the_other_table_works(&db, "t", "does not read");
}

#[cfg(feature = "test-failpoints")]
mod failures {
    use super::*;
    use std::sync::atomic::Ordering;
    use stoolap::test_failpoints as fp;
    use stoolap::Error;

    /// The failpoints below are the process's: one test holds them at a time
    static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn dir_of(root: &Path, table: &str) -> Files {
        files(&table_dir_named(&root.join("volumes"), table).unwrap())
    }

    const BOTH_ROWS: [[Option<i64>; 3]; 2] =
        [[Some(1), Some(11), Some(22)], [Some(2), Some(12), Some(23)]];
    const READ: &str = "SELECT id, a, y FROM u ORDER BY id";

    #[test]
    fn a_table_whose_volumes_could_not_be_written_is_read_and_takes_no_change() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let (dir, dsn) = fixture("row_in_log", "");
        let before = dir_of(dir.path(), "u");
        fp::PIN_WRITES_BEFORE_FAIL.store(1, Ordering::SeqCst);
        let opened = Database::open(&dsn);
        fp::PIN_WRITES_BEFORE_FAIL.store(0, Ordering::SeqCst);
        let db = opened.unwrap();
        assert_eq!(ints(&db, READ), BOTH_ROWS, "read as before");
        for sql in [
            "INSERT INTO u VALUES (3, 13, 24)",
            "ALTER TABLE u RENAME COLUMN y TO z",
            "DROP TABLE u",
            "PRAGMA RESTORE",
        ] {
            match db.execute(sql, ()) {
                Err(error @ Error::TableReadOnly { .. }) => assert!(
                    error.to_string().contains("could not be written again"),
                    "{sql}: {error}"
                ),
                other => panic!("{sql}: {other:?}"),
            }
        }
        // Another table is written and checkpointed beside it
        run(
            &db,
            &[
                "CREATE TABLE ok (id INTEGER PRIMARY KEY, v INTEGER)",
                "INSERT INTO ok VALUES (1, 1)",
                "PRAGMA CHECKPOINT",
                "VACUUM",
                "PRAGMA CHECKPOINT",
            ],
        );
        assert_eq!(ints(&db, READ), BOTH_ROWS);
        assert_eq!(dir_of(dir.path(), "u"), before, "a file of u changed");
        db.close().unwrap();
        assert_eq!(dir_of(dir.path(), "u"), before, "the close changed a file");

        let db = Database::open(&dsn).unwrap();
        assert_eq!(ints(&db, READ), BOTH_ROWS, "the row the log alone held");
        assert_eq!(ints(&db, "SELECT id FROM ok"), [[Some(1)]]);
        run(&db, &["INSERT INTO u VALUES (3, 13, 24)"]);
    }

    #[test]
    fn a_pin_whose_manifest_was_not_written_leaves_both_sets_of_files() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let (dir, dsn) = fixture("row_in_log", "");
        let before = dir_of(dir.path(), "u");
        fp::PIN_MANIFEST_FAIL.store(true, Ordering::SeqCst);
        let opened = Database::open(&dsn);
        fp::PIN_MANIFEST_FAIL.store(false, Ordering::SeqCst);
        let db = opened.unwrap();
        let unsettled = dir_of(dir.path(), "u");
        assert_eq!(
            with_extension(&unsettled, "vol"),
            2,
            "the source and the output"
        );
        for (path, bytes) in &before {
            assert_eq!(unsettled.get(path), Some(bytes), "{path:?} changed");
        }
        for sql in [READ, "INSERT INTO u VALUES (3, 13, 24)", "DROP TABLE u"] {
            let refused = db.execute(sql, ()).unwrap_err().to_string();
            assert!(
                refused.contains("table 'u' is unavailable") && refused.contains("not settled"),
                "{sql}: {refused}"
            );
        }
        // The files in memory are not the ones the manifest on disk lists
        let checked = texts(&db, "PRAGMA VERIFY");
        let of_u: Vec<&String> = checked.iter().filter(|row| row.starts_with("u|")).collect();
        assert!(
            !of_u.is_empty()
                && (of_u.iter()).all(|row| row.contains("|failed|") && row.contains("not settled")),
            "{checked:?}"
        );
        let store = db.engine().get_version_store("u").unwrap();
        let truncated = store.truncate_all().unwrap_err().to_string();
        assert!(
            truncated.contains("table 'u' is unavailable") && truncated.contains("not settled"),
            "{truncated}"
        );
        run(
            &db,
            &[
                "CREATE TABLE ok (id INTEGER PRIMARY KEY, v INTEGER)",
                "INSERT INTO ok VALUES (1, 1)",
                "PRAGMA CHECKPOINT",
                "PRAGMA CHECKPOINT",
            ],
        );
        assert_eq!(dir_of(dir.path(), "u"), unsettled, "a file of u changed");
        db.close().unwrap();
        assert_eq!(
            dir_of(dir.path(), "u"),
            unsettled,
            "the close changed a file"
        );

        // The manifest that is there lists the sources: the open pins again
        let db = Database::open(&dsn).unwrap();
        assert_eq!(ints(&db, READ), BOTH_ROWS, "the row the log alone held");
        assert_eq!(ints(&db, "SELECT id FROM ok"), [[Some(1)]]);
        run(&db, &["INSERT INTO u VALUES (3, 13, 24)"]);
    }

    #[test]
    fn a_kill_after_the_manifest_is_written_opens_on_the_outputs() {
        let (dir, dsn) = fixture("twice_int", "");
        let image = dir.path().join("image");
        let (from, to) = (dir.path().to_path_buf(), image.clone());
        fp::after_pin_manifest_written(move || {
            for part in ["volumes", "wal"] {
                copy_tree(&from.join(part), &to.join(part));
            }
        });
        Database::open(&dsn).unwrap().close().unwrap();
        assert!(image.exists(), "the open did not reach the step");

        let dsn = format!("file://{}?checkpoint_interval=3600", image.display());
        let db = Database::open(&dsn).unwrap();
        let read = "SELECT CAST(id AS TEXT), CAST(b AS TEXT), l FROM u";
        assert_eq!(texts(&db, read), ["1|11|own"]);
        assert_eq!(
            with_extension(&dir_of(&image, "u"), "vol"),
            1,
            "the source the manifest no longer lists"
        );
        run(&db, &["ALTER TABLE u RENAME COLUMN b TO c"]);
        let renamed = "SELECT CAST(id AS TEXT), CAST(c AS TEXT), l FROM u";
        assert_eq!(texts(&db, renamed), ["1|11|own"]);
    }

    #[test]
    fn a_table_whose_volume_does_not_read_whole_is_left_unavailable_with_its_files() {
        let (dir, dsn) = fixture("renamed_again", "");
        let volume = (files(&dir.path().join("volumes")).into_keys())
            .find(|path| path.extension().is_some_and(|e| e == "vol"))
            .unwrap();
        let mut bytes = std::fs::read(&volume).unwrap();
        // In the first column block: the open loads the volume by its
        // footer and sections, and the pin's check reads every block
        bytes[24] ^= 0xFF;
        std::fs::write(&volume, &bytes).unwrap();
        let before = files(&dir.path().join("volumes"));
        let db = Database::open(&dsn).unwrap();
        for sql in ["SELECT * FROM u", "DROP TABLE u"] {
            let refused = db.execute(sql, ()).unwrap_err().to_string();
            assert!(
                refused.contains("table 'u' is unavailable") && refused.contains("not settled"),
                "{sql}: {refused}"
            );
        }
        run(
            &db,
            &[
                "CREATE TABLE ok (id INTEGER PRIMARY KEY)",
                "INSERT INTO ok VALUES (1)",
                "PRAGMA CHECKPOINT",
            ],
        );
        let after = files(&dir.path().join("volumes"));
        for (path, bytes) in &before {
            assert_eq!(after.get(path), Some(bytes), "{path:?} changed");
        }
    }

    #[test]
    fn the_graph_answers_for_a_pinned_table_s_vectors() {
        let (_dir, dsn) = fixture("index", "");
        let db = Database::open(&dsn).unwrap();
        run(
            &db,
            &[
                "ALTER TABLE i1 ADD COLUMN e2 VECTOR(2) DEFAULT '[1.0, 0.0]'",
                "CREATE INDEX i1_e2 ON i1(e2) USING HNSW",
                "CREATE INDEX i1_w ON i1(w) USING HNSW",
            ],
        );
        for column in ["e2", "w"] {
            let nearest = format!(
                "SELECT id FROM i1 ORDER BY VEC_DISTANCE_L2({column}, '[1.0, 0.0]') LIMIT 3"
            );
            let answered = fp::nearest_index_answers();
            let mut ids = ints(&db, &nearest);
            ids.sort();
            assert_eq!(ids, [[Some(1)], [Some(2)], [Some(3)]], "{column}");
            assert_eq!(
                fp::nearest_index_answers() - answered,
                1,
                "{column}: by a scan"
            );
        }
    }

    #[test]
    fn an_output_that_fails_first_does_not_hide_a_source_that_does_not_read() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let (dir, dsn) = fixture("two_volumes", "");
        let volumes = volume_files(&dir_of_table(dir.path(), "u"));
        assert_eq!(volumes.len(), 2);
        // The second the manifest lists (their names sort in that order):
        // the first output is written before the open comes to it
        damage(&volumes[1], 24);
        fp::PIN_WRITES_BEFORE_FAIL.store(1, Ordering::SeqCst);
        let opened = Database::open(&dsn);
        fp::PIN_WRITES_BEFORE_FAIL.store(0, Ordering::SeqCst);
        let db = opened.unwrap();
        let refused = db.execute("SELECT * FROM u", ()).unwrap_err().to_string();
        assert!(
            refused.contains("table 'u' is unavailable") && refused.contains("not settled"),
            "{refused}"
        );
    }

    #[test]
    fn a_source_damaged_before_its_output_failed_leaves_the_table_unsettled() {
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let (dir, dsn) = fixture("renamed_again", "");
        let volume = volume_files(&dir_of_table(dir.path(), "u"))[0].clone();
        // Every source has read whole, from the cache too, when the file changes
        fp::after_pin_sources_read(move || damage(&volume, 24));
        fp::PIN_WRITES_BEFORE_FAIL.store(1, Ordering::SeqCst);
        let opened = Database::open(&dsn);
        fp::PIN_WRITES_BEFORE_FAIL.store(0, Ordering::SeqCst);
        let db = opened.unwrap();
        let refused = db.execute("SELECT * FROM u", ()).unwrap_err().to_string();
        assert!(
            refused.contains("table 'u' is unavailable") && refused.contains("not settled"),
            "{refused}"
        );
    }

    #[test]
    fn a_checkpoint_begun_before_a_pin_failed_writes_no_manifest_of_the_table() {
        use std::sync::{mpsc, Arc, Mutex};
        use std::time::Duration;
        use stoolap::storage::traits::Engine;
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let (dir, _dsn) = fixture("twice_int", "");
        let manifests = |dir: &Path| -> Files {
            (files(&dir.join("volumes")).into_iter())
                .filter(|(path, _)| path.ends_with("manifest.bin"))
                .collect()
        };
        let before = manifests(dir.path());
        let mut config = stoolap::storage::config::Config::with_path(dir.path().to_str().unwrap());
        config.cleanup.enabled = false;
        let engine = Arc::new(stoolap::storage::mvcc::MVCCEngine::new(config));
        let beside = Arc::clone(&engine);
        let checkpoint = Arc::new(Mutex::new(None));
        let started = Arc::clone(&checkpoint);
        let (taken, managers_taken) = mpsc::channel();
        let (go, pin_holds_guard) = mpsc::channel::<()>();
        // Before the open takes the DDL guard for its pins, a checkpoint
        // runs up to the managers it took and stays there
        fp::before_column_pins(move || {
            let handle = std::thread::spawn(move || {
                fp::after_checkpoint_managers_taken(move || {
                    let _ = taken.send(());
                    let _ = pin_holds_guard.recv_timeout(Duration::from_secs(10));
                });
                beside.force_checkpoint_cycle()
            });
            managers_taken
                .recv_timeout(Duration::from_secs(10))
                .expect("the checkpoint did not come to its managers");
            *started.lock().unwrap() = Some(handle);
        });
        // The pin holds the guard and has not failed yet: the checkpoint
        // goes on to the table and comes to wait for the guard
        fp::before_pin_manifest(move || {
            let _ = go.send(());
            std::thread::sleep(Duration::from_millis(200));
        });
        fp::PIN_MANIFEST_FAIL.store(true, Ordering::SeqCst);
        let opened = engine.open_engine();
        fp::PIN_MANIFEST_FAIL.store(false, Ordering::SeqCst);
        opened.unwrap();
        let handle = checkpoint.lock().unwrap().take();
        let _ = handle.expect("the open pinned nothing").join().unwrap();
        assert_eq!(manifests(dir.path()), before, "a manifest was written");
        engine.close_engine().unwrap();
        assert_eq!(manifests(dir.path()), before, "the close wrote a manifest");
    }

    /// What `beside` answered, run on another thread from the hook `install`
    /// sets, 200 ms before the open of a raw engine on `dir` goes on; the
    /// pin fails at its manifest when `manifest_fails`
    fn beside_the_open<T: Send + 'static>(
        dir: &Path,
        install: impl FnOnce(Box<dyn FnOnce()>),
        manifest_fails: bool,
        beside: impl FnOnce(&stoolap::storage::mvcc::MVCCEngine) -> Result<T, Error> + Send + 'static,
    ) -> Result<T, Error> {
        use std::sync::{Arc, Mutex};
        let mut config = stoolap::storage::config::Config::with_path(dir.to_str().unwrap());
        config.cleanup.enabled = false;
        let engine = Arc::new(stoolap::storage::mvcc::MVCCEngine::new(config));
        let other = Arc::clone(&engine);
        let running = Arc::new(Mutex::new(None));
        let started = Arc::clone(&running);
        install(Box::new(move || {
            let handle = std::thread::spawn(move || beside(&other));
            std::thread::sleep(std::time::Duration::from_millis(200));
            *started.lock().unwrap() = Some(handle);
        }));
        fp::PIN_MANIFEST_FAIL.store(manifest_fails, Ordering::SeqCst);
        let opened = engine.open_engine();
        fp::PIN_MANIFEST_FAIL.store(false, Ordering::SeqCst);
        opened.unwrap();
        let handle = running.lock().unwrap().take();
        let answered = handle.expect("the open came to no hook").join().unwrap();
        engine.close_engine().unwrap();
        answered
    }

    /// A pin that fails at its manifest, with `beside` begun where it holds
    /// the DDL guard
    fn beside_a_failing_pin(
        dir: &Path,
        beside: impl FnOnce(&stoolap::storage::mvcc::MVCCEngine) -> Result<(), Error> + Send + 'static,
    ) -> Result<(), Error> {
        beside_the_open(dir, fp::before_pin_manifest, true, beside)
    }

    #[test]
    fn a_snapshot_begun_before_the_open_mapped_the_volumes_backs_up_no_physical_cell() {
        use stoolap::storage::traits::Engine;
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let (dir, dsn) = fixture("no_column", "");
        let taken = beside_the_open(dir.path(), fp::before_column_pins, false, |engine| {
            engine.create_snapshot()
        });
        match taken {
            Err(Error::EngineNotOpen) => {}
            Err(other) => panic!("{other}"),
            // A backup taken is one of what the table reads
            Ok(()) => {
                let db = Database::open(&dsn).unwrap();
                run(&db, &["PRAGMA RESTORE"]);
                let read = "SELECT CAST(c AS TEXT) FROM t";
                assert_eq!(texts(&db, read), ["7"], "the backup holds the cell");
            }
        }
    }

    #[test]
    fn a_snapshot_begun_before_a_pin_failed_is_refused() {
        use stoolap::storage::traits::Engine;
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let (dir, _dsn) = fixture("twice_int", "");
        let refused = beside_a_failing_pin(dir.path(), |engine| engine.create_snapshot())
            .expect_err("a snapshot was taken of a table left unsettled");
        assert!(matches!(refused, Error::EngineNotOpen), "{refused}");
        assert!(
            files(dir.path())
                .keys()
                .all(|path| !path.starts_with(dir.path().join("snapshots"))),
            "a snapshot file was written"
        );
    }

    #[test]
    fn a_restore_begun_before_a_pin_failed_is_refused() {
        use stoolap::storage::traits::Engine;
        let _one = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let (dir, dsn) = fixture("row_in_log", "");
        // A snapshot to restore from, taken while the table is read-only
        fp::PIN_WRITES_BEFORE_FAIL.store(1, Ordering::SeqCst);
        let opened = Database::open(&dsn);
        fp::PIN_WRITES_BEFORE_FAIL.store(0, Ordering::SeqCst);
        let db = opened.unwrap();
        run(&db, &["PRAGMA SNAPSHOT"]);
        db.close().unwrap();
        drop(db);

        let before = dir_of(dir.path(), "u");
        let restored = beside_a_failing_pin(dir.path(), |engine| {
            engine.restore_snapshot(None).map(|_| ())
        })
        .expect_err("a table left unsettled was restored over");
        assert!(matches!(restored, Error::EngineNotOpen), "{restored}");
        let after = dir_of(dir.path(), "u");
        for (path, bytes) in &before {
            assert_eq!(after.get(path), Some(bytes), "{path:?} changed");
        }
    }

    #[test]
    fn a_table_the_time_check_could_not_read_is_not_mapped_at_open() {
        let (_dir, dsn) = fixture("typed_beside", "");
        fp::fail_next_timestamp_check_read();
        let db = Database::open(&dsn).unwrap();
        assert_the_other_table_works(&db, "t", "does not read");
    }
}
