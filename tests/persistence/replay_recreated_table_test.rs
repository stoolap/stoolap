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

//! A replay puts each row into the table its record names at that point
//! of the log, across a table dropped and created again under its name

use stoolap::Database;

#[test]
fn rows_after_a_table_is_created_again_replay_into_the_new_table() {
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!(
        "file://{}?checkpoint_on_close=off&checkpoint_interval=0",
        dir.path().display()
    );

    let db = Database::open(&dsn).unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (1, 'old')", ()).unwrap();
    db.execute("DROP TABLE t", ()).unwrap();
    db.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)", ())
        .unwrap();
    db.execute("INSERT INTO t VALUES (2, 'new')", ()).unwrap();
    db.close().unwrap();

    let db = Database::open(&dsn).unwrap();
    assert_eq!(
        db.query_one::<i64, _>("SELECT COUNT(*) FROM t", ())
            .unwrap(),
        1,
        "the table created again holds its own row only"
    );
    assert_eq!(
        db.query_one::<String, _>("SELECT v FROM t WHERE id = 2", ())
            .unwrap(),
        "new"
    );
    db.close().unwrap();
}
