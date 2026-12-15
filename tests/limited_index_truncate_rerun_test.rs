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

#![cfg(feature = "test-failpoints")]

use std::cell::Cell;
use std::rc::Rc;
use std::sync::mpsc;
use std::time::Duration;

use stoolap::functions::global_registry;
use stoolap::test_failpoints::{after_hot_ids_step, hot_index_rows_read};
use stoolap::Database;

#[test]
fn a_lazy_join_side_overtaken_by_truncate_reruns_the_select() {
    assert!(!global_registry().has_registered_functions());
    let db = Database::open("memory://limited_index_truncate_rerun").unwrap();
    for sql in [
        "CREATE TABLE p (id INTEGER PRIMARY KEY, v INTEGER)",
        "CREATE INDEX p_v ON p(v)",
        "INSERT INTO p SELECT value, value FROM generate_series(1, 20000)",
        "CREATE TABLE b (id INTEGER PRIMARY KEY, v INTEGER)",
        "INSERT INTO b SELECT value * 200, value FROM generate_series(1, 50)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let writer = db.clone();
    let truncated = Rc::new(Cell::new(false));
    let done = Rc::clone(&truncated);
    let before = hot_index_rows_read();
    after_hot_ids_step(move || {
        assert_eq!(hot_index_rows_read() - before, 64);
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(writer.execute("TRUNCATE TABLE p", ()).is_ok());
        });
        done.set(rx.recv_timeout(Duration::from_secs(5)) == Ok(true));
    });
    let rows = db
        .query(
            "WITH young AS (SELECT * FROM p WHERE v > 0), \
             rich AS (SELECT * FROM b WHERE v > 0) \
             SELECT y.id FROM young y INNER JOIN rich r ON y.id = r.id LIMIT 50",
            (),
        )
        .unwrap()
        .collect::<stoolap::core::Result<Vec<_>>>()
        .unwrap();
    assert!(truncated.get());
    assert!(rows.is_empty());
}
