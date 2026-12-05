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

//! Rows of one table whose ORDER BY keys tie come in row id order, in
//! either direction, whatever path sorts them: a LIMIT answers the first
//! rows of the same ORDER BY without one, whether the rows are hot, sealed,
//! moved by a later version or a transaction's own

use stoolap::Database;

use crate::oracle;

/// Each statement's ids, recorded when the same ORDER BY with the row id
/// written as its last key gave the same
const RECORDED: oracle::Answers = answers!("top_k_tie_order");

/// The sorted volume's answers, recorded as `RECORDED`'s
#[cfg(feature = "test-failpoints")]
const SORTED: oracle::Answers = answers!("top_k_tie_order_sorted");

/// The states the rows are read in
const STATES: [&str; 6] = [
    "memory",
    "hot",
    "sealed",
    "sealed and hot",
    "moved",
    "transaction",
];

/// `s(id, w, u, x)` keyed by `id`, and `n(v, w, u, x)` without a key, whose
/// row ids are given in the order its rows are inserted. Row `v` of
/// 1..=2000 has `w` NULL when `v % 3 = 0` and else `v % 2`, `u = v % 7` and
/// `x = v % 5`; `s` takes them from the highest `id` down, so its row ids
/// run against the order they came in. Each has an index on `w` and one on
/// `u`; `s` one on `(u, w)` and one on `(w, u, x)` too. In memory, hot in
/// a file database, sealed, sealed with the rows from 1801 hot, sealed with
/// a later version of every 50th row, or sealed and hot with a transaction
/// writing some rows again, read through it
fn table(state: &str, dir: &std::path::Path) -> Database {
    let dsn = match state {
        "memory" => format!("memory://top_k_tie_order_{}", dir.display()),
        _ => format!(
            "file://{}?checkpoint_interval=3600&checkpoint_on_close=off",
            dir.display()
        ),
    };
    let db = Database::open(&dsn).unwrap();
    for sql in [
        "CREATE TABLE s (id INTEGER PRIMARY KEY, w INTEGER, u INTEGER, x INTEGER)",
        "CREATE INDEX sw ON s(w)",
        "CREATE INDEX su ON s(u)",
        "CREATE INDEX suw ON s(u, w)",
        "CREATE INDEX swux ON s(w, u, x)",
        "CREATE TABLE n (v INTEGER, w INTEGER, u INTEGER, x INTEGER)",
        "CREATE INDEX nw ON n(w)",
        "CREATE INDEX nu ON n(u)",
        "CREATE VIEW sv AS SELECT id, w FROM s",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let insert = |from: i64, to: i64| {
        let row =
            |v: &str| format!("CASE WHEN {v} % 3 = 0 THEN NULL ELSE {v} % 2 END, {v} % 7, {v} % 5");
        let down = "($2 + $1 - value)";
        let into_s = format!(
            "INSERT INTO s SELECT {down}, {} FROM generate_series($1, $2)",
            row(down)
        );
        db.execute(&into_s, (from, to)).unwrap();
        let into_n = format!(
            "INSERT INTO n SELECT value, {} FROM generate_series($1, $2)",
            row("value")
        );
        db.execute(&into_n, (from, to)).unwrap();
    };
    match state {
        "memory" | "hot" => insert(1, 2000),
        "sealed" | "moved" => {
            insert(1, 2000);
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
        }
        _ => {
            insert(1, 1800);
            db.execute("PRAGMA CHECKPOINT", ()).unwrap();
            insert(1801, 2000);
        }
    }
    if state == "moved" {
        db.execute("UPDATE s SET x = x WHERE id % 50 = 1", ())
            .unwrap();
        db.execute("UPDATE n SET x = x WHERE u = 1 AND x = 1", ())
            .unwrap();
    }
    db
}

/// The ids of `sql`'s rows, or its error
fn ids(run: &mut dyn FnMut(&str) -> stoolap::Result<stoolap::Rows>, sql: &str) -> Vec<String> {
    run(sql)
        .unwrap_or_else(|e| panic!("{sql}: {e}"))
        .map(|row| row.unwrap().get::<i64>(0).unwrap().to_string())
        .collect()
}

/// Checks every statement over `state`'s rows: its answer against the one
/// recorded, and each LIMIT's against the first rows of its ORDER BY
/// without one
fn check_state(state: &str, statements: &[(String, String)], wrong: &mut Vec<String>) {
    let dir = tempfile::tempdir().unwrap();
    let db = table(state, dir.path());
    let mut tx = (state == "transaction").then(|| {
        let mut tx = db.begin().unwrap();
        for sql in [
            "UPDATE s SET x = x WHERE id % 40 = 3",
            "DELETE FROM s WHERE id = 7",
            "INSERT INTO s VALUES (2001, 1, 3, 0), (0, 1, 3, 0)",
            "UPDATE n SET x = x WHERE u = 3 AND x = 2",
        ] {
            tx.execute(sql, ()).unwrap();
        }
        tx
    });
    let mut run = |sql: &str| match tx.as_mut() {
        Some(tx) => tx.query(sql, ()),
        None => db.query(sql, ()),
    };
    let mut whole: Option<Vec<String>> = None;
    for (sql, twin) in statements {
        let given = ids(&mut run, sql);
        let key = format!("{state}: {sql}");
        let confirm = || Ok(ids(&mut run, twin));
        if let Some(why) = oracle::check_confirmed(&RECORDED, &key, &Ok(given.clone()), confirm) {
            wrong.push(why);
        }
        // Each ORDER BY comes first without a LIMIT, then with each one; a
        // subquery's LIMIT is checked by its recorded answer alone
        match sql.rsplit_once(" LIMIT ") {
            Some((_, inner)) if inner.contains(')') => {}
            None => whole = Some(given),
            Some((_, limit)) => {
                let (limit, offset) = match limit.split_once(" OFFSET ") {
                    Some((limit, offset)) => (limit, offset.parse().unwrap()),
                    None => (limit, 0usize),
                };
                let limit: usize = limit.parse().unwrap();
                let all = whole.as_ref().expect("the ORDER BY without a LIMIT first");
                let first: Vec<String> = all.iter().skip(offset).take(limit).cloned().collect();
                if given != first {
                    wrong.push(format!("{key}: not the first rows of its ORDER BY"));
                }
            }
        }
    }
}

/// Each ORDER BY of `w` under each filter, without a LIMIT and then with
/// each one, the column `id` of its rows, beside its twin ordered by
/// `w + 0` and then by `rowid`
fn statements(table: &str, (id, rowid): (&str, &str), filters: &[&str]) -> Vec<(String, String)> {
    let orders = [
        ("w", "w + 0"),
        ("w DESC", "w + 0 DESC"),
        ("w NULLS LAST", "w + 0 NULLS LAST"),
        ("w DESC NULLS LAST", "w + 0 DESC NULLS LAST"),
        ("w, u", "w + 0, u + 0"),
        ("w DESC, u DESC", "w + 0 DESC, u + 0 DESC"),
        // A key the rows do not hold, computed for the sort
        ("w + 0 DESC", "w + 0 DESC"),
    ];
    let mut all = Vec::new();
    for filter in filters {
        for (order, twin) in orders {
            for limit in ["", " LIMIT 3", " LIMIT 700", " LIMIT 4 OFFSET 690"] {
                all.push((
                    format!("SELECT {id} FROM {table} {filter}ORDER BY {order}{limit}"),
                    format!("SELECT {id} FROM {table} {filter}ORDER BY {twin}, {rowid}{limit}"),
                ));
            }
        }
    }
    all
}

/// Each of `sources` without a LIMIT and then with each one, beside its
/// twin ordered by `w + 0` and then by `id`
fn handed(sources: &[&str]) -> Vec<(String, String)> {
    let mut all = Vec::new();
    for sql in sources {
        for limit in ["", " LIMIT 3", " LIMIT 4 OFFSET 690"] {
            let twin = format!("{}, id{limit}", sql.replace("w", "w + 0"));
            all.push((format!("{sql}{limit}"), twin.replace("+ 0 + 0", "+ 0")));
        }
    }
    all
}

#[test]
fn tied_keys_come_in_row_id_order_whether_the_rows_are_hot_or_sealed() {
    let filters = ["", "WHERE u = 3 ", "WHERE w >= 0 "];
    let mut all = statements("s", ("id", "id"), &filters);
    all.extend(statements("n", ("v", "_rowid_"), &filters));
    // A subquery's ORDER BY with a LIMIT keeps the rows its own sort would
    for order in ["w", "w DESC", "w DESC NULLS LAST"] {
        for limit in ["LIMIT 3", "LIMIT 5 OFFSET 690"] {
            let block = |order: &str| {
                format!(
                    "SELECT id FROM s WHERE id IN \
                     (SELECT id FROM s WHERE u = 3 ORDER BY {order} {limit}) ORDER BY id"
                )
            };
            all.push((
                block(order),
                block(&format!("{}, id", order.replace('w', "w + 0"))),
            ));
        }
    }
    // Rows a window step hands the sort, whatever order the window reads
    // them in, and an AS OF read's rows
    let sources = [
        "SELECT id, ROW_NUMBER() OVER () AS r FROM s ORDER BY w + 0 DESC",
        "SELECT id, ROW_NUMBER() OVER (ORDER BY u) AS r FROM s ORDER BY w + 0 DESC",
        "SELECT id, ROW_NUMBER() OVER (PARTITION BY u) AS r FROM s ORDER BY w + 0 DESC",
        "SELECT id FROM s AS OF TIMESTAMP NOW() ORDER BY w DESC",
        "SELECT id FROM s AS OF TIMESTAMP NOW() WHERE u = 3 ORDER BY w",
    ];
    all.extend(handed(&sources));
    let mut wrong = Vec::new();
    for state in STATES {
        check_state(state, &all, &mut wrong);
    }
    // A view's rows keep the order they come in, here the row ids'
    let view = handed(&["SELECT id FROM sv ORDER BY w DESC"]);
    check_state("memory", &view, &mut wrong);
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// A sealed volume sorted on `k`, four runs of 5,000 rows: a DESC top-k
/// reads the run of the heap's worst key from the run's first row, the
/// oldest, and stops at the first row the heap refuses
#[cfg(feature = "test-failpoints")]
#[test]
fn a_sorted_volume_reads_the_tied_run_from_its_oldest_row() {
    use stoolap::test_failpoints::top_k_cold_rows;
    let dir = tempfile::tempdir().unwrap();
    let dsn = format!(
        "file://{}?checkpoint_interval=3600&checkpoint_on_close=off",
        dir.path().display()
    );
    let db = Database::open(&dsn).unwrap();
    db.execute("CREATE TABLE v (id INTEGER PRIMARY KEY, k INTEGER)", ())
        .unwrap();
    db.execute(
        "INSERT INTO v SELECT value, (value - 1) / 5000 FROM generate_series(1, 20000)",
        (),
    )
    .unwrap();
    db.execute("PRAGMA CHECKPOINT", ()).unwrap();
    let mut run = |sql: &str| db.query(sql, ());
    let mut wrong = Vec::new();
    for filter in ["", "WHERE id % 3 = 0 "] {
        for limit in ["3", "5003", "4 OFFSET 4998"] {
            let sql = format!("SELECT id FROM v {filter}ORDER BY k DESC LIMIT {limit}");
            let twin = format!("SELECT id FROM v {filter}ORDER BY k + 0 DESC, id LIMIT {limit}");
            let before = top_k_cold_rows();
            let given = ids(&mut run, &sql);
            let built = top_k_cold_rows() - before;
            let confirm = || Ok(ids(&mut |s| db.query(s, ()), &twin));
            let key = format!("sorted volume: {sql}");
            if let Some(why) = oracle::check_confirmed(&SORTED, &key, &Ok(given), confirm) {
                wrong.push(why);
            }
            if limit == "3" {
                assert!(built <= 16, "{sql}: built {built} sealed rows");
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
