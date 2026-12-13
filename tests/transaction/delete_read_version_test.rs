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

use stoolap::test_failpoints as fp;
use stoolap::Database;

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
