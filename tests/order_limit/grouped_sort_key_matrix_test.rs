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

//! What the ORDER BY and DISTINCT ON keys of a grouped query read, crossed
//! over sources, GROUP BY items, key forms and pipelines. The expected rows
//! are computed here from the documented rule, never by the engine: a bare
//! key names a SELECT alias over anything but that column first, a name inside
//! an expression the FROM's column first, and a column or an expression that
//! GROUP BY lists reads its group's value

use std::fmt;

use stoolap::{Database, Value};

#[derive(Clone, PartialEq)]
enum E {
    Bare(&'static str),
    /// A column qualified by `m`
    Of(&'static str),
    Int(i64),
    /// `(SELECT n)`
    Block(i64),
    /// `$1`, bound to 0
    Param,
    Count,
    Neg(Box<E>),
    Op(Box<E>, char, Box<E>),
}
use E::*;

fn op(left: E, sign: char, right: E) -> E {
    Op(Box::new(left), sign, Box::new(right))
}

fn neg(inner: E) -> E {
    Neg(Box::new(inner))
}

impl fmt::Display for E {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let side = |e: &E| match e {
            Op(..) | Neg(_) => format!("({e})"),
            _ => e.to_string(),
        };
        match self {
            Bare(name) => write!(f, "{name}"),
            Of(name) => write!(f, "m.{name}"),
            Int(n) => write!(f, "{n}"),
            Block(n) => write!(f, "(SELECT {n})"),
            Param => write!(f, "$1"),
            Count => write!(f, "COUNT(*)"),
            Neg(inner) => write!(f, "-{}", side(inner)),
            Op(left, sign, right) => write!(f, "{} {sign} {}", side(left), side(right)),
        }
    }
}

fn holds_count(e: &E) -> bool {
    match e {
        Count => true,
        Neg(inner) => holds_count(inner),
        Op(left, _, right) => holds_count(left) || holds_count(right),
        _ => false,
    }
}

fn holds_block(e: &E) -> bool {
    match e {
        Block(_) => true,
        Neg(inner) => holds_block(inner),
        Op(left, _, right) => holds_block(left) || holds_block(right),
        _ => false,
    }
}

fn bare_names(e: &E, names: &mut Vec<&'static str>) {
    match e {
        Bare(name) => names.push(name),
        Neg(inner) => bare_names(inner, names),
        Op(left, _, right) => {
            bare_names(left, names);
            bare_names(right, names);
        }
        _ => {}
    }
}

struct Source {
    from: &'static str,
    with: &'static str,
    /// Whether a join merges `k`, which is then another column than `m.k`
    merged: bool,
    /// `(k, m.k, m.j)` of each row
    rows: Vec<(Option<i64>, Option<i64>, Option<i64>)>,
}

impl Source {
    /// `e` with each name written the one way its column is known by
    fn bound(&self, e: &E) -> E {
        match e {
            Bare("k") if !self.merged => Of("k"),
            Bare("j") => Of("j"),
            Neg(inner) => neg(self.bound(inner)),
            Op(left, sign, right) => op(self.bound(left), *sign, self.bound(right)),
            other => other.clone(),
        }
    }

    fn shows(name: &str) -> bool {
        matches!(name, "k" | "j")
    }
}

const M: [(i64, i64); 7] = [(1, 4), (1, 4), (1, 3), (2, 3), (3, 1), (3, 1), (4, 2)];

/// The rows of `m` alone, or joined one to one to a table of its keys
fn plain_rows() -> Vec<(Option<i64>, Option<i64>, Option<i64>)> {
    M.iter()
        .map(|&(k, j)| (Some(k), Some(k), Some(j)))
        .collect()
}

fn database(name: &str) -> Database {
    let db = Database::open(&format!("memory://grouped_sort_matrix_{name}")).unwrap();
    for sql in [
        "CREATE TABLE m (id INTEGER PRIMARY KEY, k INTEGER, j INTEGER)",
        "CREATE TABLE n (nid INTEGER PRIMARY KEY)",
        "INSERT INTO n VALUES (1), (2), (3), (4)",
        "CREATE TABLE q (qid INTEGER PRIMARY KEY, k INTEGER)",
        "INSERT INTO q VALUES (1, 1), (2, 2), (3, 3), (4, 4), (5, 9)",
        "CREATE VIEW mv AS SELECT id, k, j FROM m",
    ] {
        db.execute(sql, ()).unwrap();
    }
    for (id, (k, j)) in M.iter().enumerate() {
        db.execute(&format!("INSERT INTO m VALUES ({}, {k}, {j})", id + 1), ())
            .unwrap();
    }
    db
}

/// One statement's parts: its SELECT items with their aliases, its GROUP BY
/// as written, and what each of its items groups by
struct Grouped<'a> {
    source: &'a Source,
    items: &'a [(E, &'static str)],
    written: &'a [E],
    groups: Vec<E>,
}

/// A group: the value of each item, NULL where rolled up, and its row count
struct Group {
    values: Vec<Option<i64>>,
    count: i64,
}

type Shown = Vec<Option<i64>>;

impl Grouped<'_> {
    fn item_named(&self, name: &str) -> Option<&E> {
        self.items
            .iter()
            .find(|(_, alias)| *alias == name)
            .map(|(e, _)| e)
    }

    /// The item of GROUP BY that `e` reads whole: the one written like it,
    /// else the first holding the same
    fn group_of(&self, e: &E) -> Option<usize> {
        if matches!(e, Int(_)) {
            return None;
        }
        // A column is one however it is qualified; an expression is the one written alike
        let held = |at: &usize| match e {
            Bare(_) | Of(_) => self.source.bound(&self.groups[*at]) == self.source.bound(e),
            _ => self.groups[*at] == *e,
        };
        let alias = |at: &usize| match &self.written[*at] {
            Bare(name) => self.item_named(name).is_some_and(|item| !holds_count(item)),
            _ => false,
        };
        let all = 0..self.groups.len();
        (all.clone().filter(held))
            .find(|at| self.written[*at] == *e && !alias(at))
            .or_else(|| all.clone().find(held))
    }

    /// The value `e` has for `group`, or the name it reads outside the groups;
    /// a sort `key` reads a name the FROM lacks from the SELECT list
    fn read(&self, e: &E, group: &Group, key: bool) -> Result<Option<i64>, String> {
        if let Some(at) = self.group_of(e) {
            return Ok(group.values[at]);
        }
        Ok(match e {
            Bare(name) if key && !Source::shows(name) => {
                let item = self
                    .item_named(name)
                    .expect("a key names a column or an alias");
                self.read(item, group, false)?
            }
            Bare(_) | Of(_) => return Err(e.to_string()),
            Int(n) | Block(n) => Some(*n),
            Param => Some(0),
            Count => Some(group.count),
            Neg(inner) => self.read(inner, group, key)?.map(|v| -v),
            Op(left, sign, right) => {
                let (left, right) = (self.read(left, group, key)?, self.read(right, group, key)?);
                left.zip(right).map(|(l, r)| match sign {
                    '+' => l + r,
                    '*' => l * r,
                    _ => l % r,
                })
            }
        })
    }

    fn sort_value(&self, key: &E, group: &Group) -> Result<Option<i64>, String> {
        if let Bare(name) = key
            && let Some(item) = self.item_named(name)
            && self.source.bound(item) != self.source.bound(key)
        {
            return self.read(item, group, false);
        }
        self.read(key, group, true)
    }

    fn groups(&self, rollup: bool) -> Vec<Group> {
        let shortest = if rollup { 0 } else { self.groups.len() };
        let mut groups = Vec::new();
        for kept in (shortest..=self.groups.len()).rev() {
            let from = groups.len();
            for &(k, mk, mj) in &self.source.rows {
                let values: Vec<_> = (self.groups.iter().enumerate())
                    .map(|(at, e)| (at < kept).then(|| of_row(e, (k, mk, mj))).flatten())
                    .collect();
                match groups[from..]
                    .iter_mut()
                    .find(|g: &&mut Group| g.values == values)
                {
                    Some(group) => group.count += 1,
                    None => groups.push(Group { values, count: 1 }),
                }
            }
        }
        groups
    }

    /// The rows the statement shows for each value of `key`, in its order,
    /// or every name it reads outside its groups
    fn expected(
        &self,
        key: &E,
        rollup: bool,
        window: bool,
    ) -> Result<Vec<Vec<Shown>>, Vec<String>> {
        let groups = self.groups(rollup);
        let total: i64 = groups.iter().map(|g| g.count).sum();
        let mut wrong = Vec::new();
        let mut rows: Vec<(Option<i64>, Shown)> = Vec::new();
        for group in &groups {
            let mut shown = Vec::new();
            for (item, _) in self.items {
                match self.read(item, group, false) {
                    Ok(value) => shown.push(value),
                    Err(name) => wrong.push(name),
                }
            }
            if window {
                shown.push(Some(total));
            }
            match self.sort_value(key, group) {
                Ok(value) => rows.push((value, shown)),
                Err(name) => wrong.push(name),
            }
        }
        if !wrong.is_empty() {
            return Err(wrong);
        }
        // NULL comes last
        rows.sort_by_key(|(value, _)| (value.is_none(), *value));
        let mut classes: Vec<Vec<Shown>> = Vec::new();
        let mut last = None;
        for (value, shown) in rows {
            if last != Some(value) {
                classes.push(Vec::new());
                last = Some(value);
            }
            classes.last_mut().unwrap().push(shown);
        }
        Ok(classes)
    }
}

fn same(source: &Source, a: &E, b: &E) -> bool {
    source.bound(a) == source.bound(b)
}

/// `e`, a GROUP BY item, over a row's `(k, m.k, m.j)`
fn of_row(e: &E, row: (Option<i64>, Option<i64>, Option<i64>)) -> Option<i64> {
    match e {
        Bare("k") => row.0,
        Of("k") => row.1,
        Of("j") => row.2,
        Int(n) => Some(*n),
        Neg(inner) => of_row(inner, row).map(|v| -v),
        Op(left, sign, right) => {
            let (l, r) = (of_row(left, row)?, of_row(right, row)?);
            Some(match sign {
                '+' => l + r,
                '*' => l * r,
                _ => l % r,
            })
        }
        _ => unreachable!("{e} in GROUP BY"),
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Pipeline {
    Plain,
    Window,
    Limit,
    Rollup,
    RollupWindow,
    Prepared,
    DistinctOn,
    DistinctOnWindow,
    Exists,
}
use Pipeline::*;

const PIPELINES: [Pipeline; 9] = [
    Plain,
    Window,
    Limit,
    Rollup,
    RollupWindow,
    Prepared,
    DistinctOn,
    DistinctOnWindow,
    Exists,
];

fn run(db: &Database, sql: &str, params: Vec<Value>) -> Result<Vec<Shown>, String> {
    let rows = match params.is_empty() {
        true => db.query(sql, ()),
        false => db
            .prepare(sql)
            .and_then(|statement| statement.query(params)),
    };
    rows.and_then(|rows| {
        rows.map(|row| {
            let row = row?;
            (0..row.len())
                .map(|at| row.get::<Option<i64>>(at))
                .collect::<stoolap::Result<Shown>>()
        })
        .collect::<stoolap::Result<Vec<_>>>()
    })
    .map_err(|e| e.to_string())
}

/// Whether `got` is the first `limit` rows of `classes`, the rows of one
/// class in any order, or with `one` a single row of each class
fn matches(classes: &[Vec<Shown>], got: &[Shown], limit: usize, one: bool) -> bool {
    let mut got = got.iter();
    let mut left = limit;
    for class in classes {
        let mut class = class.clone();
        let take = if one { 1 } else { class.len() }.min(left);
        for _ in 0..take {
            let Some(row) = got.next() else {
                return false;
            };
            let Some(at) = class.iter().position(|c| c == row) else {
                return false;
            };
            class.swap_remove(at);
        }
        left -= take;
    }
    got.next().is_none()
}

/// The statement's text and whether `db` answers it as the rule says
fn judge(db: &Database, grouped: &Grouped<'_>, key: &E, pipeline: Pipeline) -> Result<(), String> {
    let window = matches!(pipeline, Window | RollupWindow | DistinctOnWindow);
    let rollup = matches!(pipeline, Rollup | RollupWindow);
    let keyed;
    let key = match pipeline {
        Prepared => {
            keyed = op(key.clone(), '+', Param);
            &keyed
        }
        _ => key,
    };
    let expected = grouped.expected(key, rollup, window);
    let list = |parts: Vec<String>| parts.join(", ");
    let mut items = list(
        (grouped.items.iter())
            .map(|(e, alias)| format!("{e} AS {alias}"))
            .collect(),
    );
    if window {
        items.push_str(", SUM(COUNT(*)) OVER () AS w");
    }
    let mut groups = list(grouped.written.iter().map(E::to_string).collect());
    if rollup {
        groups = format!("ROLLUP({groups})");
    }
    let rest = format!("{items} FROM {} GROUP BY {groups}", grouped.source.from);
    let with = grouped.source.with;
    let classes = expected.as_ref().map_or(0, Vec::len);
    let sql = match pipeline {
        DistinctOn => format!("{with}SELECT DISTINCT ON ({key}) {rest} ORDER BY {key}"),
        DistinctOnWindow => format!("{with}SELECT DISTINCT ON ({key}) {rest} ORDER BY {key}"),
        Exists => {
            let block = |offset: usize| {
                format!(
                    "CAST(EXISTS (SELECT DISTINCT ON ({key}) {rest} OFFSET {offset}) AS INTEGER)"
                )
            };
            format!(
                "{with}SELECT {}, {}",
                block(classes.saturating_sub(1)),
                block(classes)
            )
        }
        Limit => format!("{with}SELECT {rest} ORDER BY {key} LIMIT 2"),
        _ => format!("{with}SELECT {rest} ORDER BY {key}"),
    };
    let params = match pipeline {
        Prepared => vec![Value::Integer(0)],
        _ => Vec::new(),
    };
    let got = run(db, &sql, params);
    let right = match (&expected, &got) {
        (Ok(_), Ok(got)) if pipeline == Exists => *got == [[Some(1), Some(0)]],
        (Ok(classes), Ok(got)) => {
            let limit = if pipeline == Limit { 2 } else { usize::MAX };
            let one = matches!(pipeline, DistinctOn | DistinctOnWindow);
            matches(classes, got, limit, one)
        }
        (Err(names), Err(got)) => {
            // A block's error names the column its name is bound to
            (names.iter()).any(|name| {
                got.contains(&format!("Column '{name}' not found"))
                    || pipeline == Exists && got.contains(&format!("Column 'm.{name}' not found"))
            })
        }
        _ => false,
    };
    match right {
        true => Ok(()),
        false => Err(format!("{sql}\n  got  {got:?}\n  want {expected:?}")),
    }
}

fn check(name: &str, source: Source) {
    let db = database(name);
    let firsts = [
        (neg(Of("k")), "k"),
        (neg(Bare("k")), "k"),
        (Of("j"), "k"),
        (op(Of("k"), '%', Int(2)), "k"),
        (Count, "k"),
        (Of("k"), "g"),
        (Bare("k"), "g"),
    ];
    let group_by = [
        vec![Of("k")],
        vec![Bare("k")],
        vec![Int(1)],
        vec![Int(1), Of("k")],
        vec![Bare("k"), Of("k")],
        vec![Of("k"), Int(1)],
        vec![Of("k"), Bare("k")],
        vec![Int(1), Of("j"), Of("k")],
        vec![op(Of("k"), '+', Int(1))],
        vec![op(Of("k"), '+', Int(1)), Of("k")],
        vec![Bare("g")],
        vec![Bare("g"), Of("j")],
    ];
    let keys = [
        Bare("k"),
        Of("k"),
        op(Bare("k"), '*', Int(2)),
        op(Of("k"), '*', Int(2)),
        op(Bare("k"), '+', Of("k")),
        op(Bare("k"), '+', Bare("c")),
        op(Bare("k"), '+', Block(0)),
        op(Of("j"), '+', Bare("k")),
        op(Bare("c"), '*', Int(2)),
        Count,
        op(Count, '*', Int(2)),
        neg(Of("k")),
        op(neg(Of("k")), '*', Int(2)),
        op(Of("k"), '+', Int(1)),
        op(op(Of("k"), '+', Int(1)), '*', Int(2)),
        op(Bare("q"), '*', Int(2)),
        Bare("g"),
        op(Bare("g"), '*', Int(2)),
    ];
    // An inner join's merged column is the left side's by the time a
    // statement holding a subquery reads it: such a key answers from `m.k`
    // where any other reports `k` as ungrouped
    let one_column = (source.from.contains("NATURAL")).then(|| Source {
        merged: false,
        rows: source.rows.clone(),
        ..source
    });
    let mut wrong = Vec::new();
    let mut ran = 0;
    for first in &firsts {
        for extra in [None, Some((Of("k"), "q"))] {
            let mut items = vec![first.clone(), (Count, "c")];
            items.extend(extra);
            // A name that neither the FROM nor an alias of these items has
            let known = |e: &E| {
                let mut names = Vec::new();
                bare_names(e, &mut names);
                (names.iter())
                    .all(|name| Source::shows(name) || items.iter().any(|(_, alias)| alias == name))
            };
            for written in &group_by {
                if !written.iter().all(known) {
                    continue;
                }
                let groups: Vec<E> = (written.iter())
                    .map(|e| {
                        let named = match e {
                            Int(_) => Some(&items[0].0),
                            Bare(name) => (items.iter().rev())
                                .find(|(item, alias)| alias == name && !holds_count(item))
                                .map(|(item, _)| item),
                            _ => None,
                        };
                        named.unwrap_or(e).clone()
                    })
                    .collect();
                if groups.iter().any(holds_count) {
                    continue;
                }
                let grouped = Grouped {
                    source: &source,
                    items: &items,
                    written,
                    groups,
                };
                for key in &keys {
                    if !known(key) {
                        continue;
                    }
                    let grouped = match &one_column {
                        Some(source) if holds_block(key) => Grouped {
                            source,
                            groups: grouped.groups.clone(),
                            ..grouped
                        },
                        _ => Grouped {
                            groups: grouped.groups.clone(),
                            ..grouped
                        },
                    };
                    for pipeline in PIPELINES {
                        // One column twice in a ROLLUP: no rule says which one a name reads
                        let twice = (grouped.groups.iter().enumerate()).any(|(at, e)| {
                            (grouped.groups[..at].iter()).any(|g| same(grouped.source, g, e))
                        });
                        if twice && matches!(pipeline, Rollup | RollupWindow) {
                            continue;
                        }
                        ran += 1;
                        if let Err(report) = judge(&db, &grouped, key, pipeline) {
                            wrong.push(format!("{pipeline:?}: {report}"));
                        }
                    }
                }
            }
        }
    }
    let step = (wrong.len() / 40).max(1);
    let shown: Vec<_> = wrong.iter().step_by(step).cloned().collect();
    assert!(
        wrong.is_empty(),
        "{} of {ran} wrong:\n{}",
        wrong.len(),
        shown.join("\n")
    );
}

fn unmerged(from: &'static str, with: &'static str) -> Source {
    Source {
        from,
        with,
        merged: false,
        rows: plain_rows(),
    }
}

#[test]
fn over_one_table() {
    check("table", unmerged("m", ""));
}

#[test]
fn over_a_join() {
    check("join", unmerged("m JOIN n ON n.nid = m.k", ""));
}

#[test]
fn over_a_derived_table() {
    check("derived", unmerged("(SELECT * FROM m) AS m", ""));
}

#[test]
fn over_a_view() {
    check("view", unmerged("mv AS m", ""));
}

#[test]
fn over_a_cte() {
    check("cte", unmerged("m", "WITH m AS (SELECT id, k, j FROM mv) "));
}

#[test]
fn over_a_using_join() {
    let mut source = unmerged("m RIGHT JOIN q USING (k)", "");
    source.merged = true;
    source.rows.push((Some(9), None, None));
    check("using", source);
}

#[test]
fn over_a_natural_join() {
    let mut source = unmerged("m NATURAL JOIN q", "");
    source.merged = true;
    check("natural", source);
}
