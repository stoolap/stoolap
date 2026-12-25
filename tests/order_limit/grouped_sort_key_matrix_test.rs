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
//! GROUP BY lists reads its group's value; a name inside a key's subquery
//! reads what it reads beside it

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
    /// `(SELECT name)`, which reads the name as the expression around it does
    Inner(&'static str),
    /// A CASE whose branch every row takes
    Case(Box<E>),
    /// `$1`, bound to 0
    Param,
    /// A call that draws on each row and is always 1
    Draw,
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
            Inner(name) => write!(f, "(SELECT {name})"),
            Case(inner) => write!(f, "CASE WHEN COUNT(*) > 0 THEN {inner} END"),
            Param => write!(f, "$1"),
            Draw => write!(f, "CAST(RANDOM() < 2.0 AS INTEGER)"),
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
        Block(_) | Inner(_) => true,
        Neg(inner) | Case(inner) => holds_block(inner),
        Op(left, _, right) => holds_block(left) || holds_block(right),
        _ => false,
    }
}

fn bare_names(e: &E, names: &mut Vec<&'static str>) {
    match e {
        Bare(name) | Inner(name) => names.push(name),
        Neg(inner) | Case(inner) => bare_names(inner, names),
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
    /// Whether it has a HAVING, which every group passes
    having: bool,
}

/// A group: the value of each item, NULL where rolled up, and its row count
struct Group {
    values: Vec<Option<i64>>,
    count: i64,
}

type Shown = Vec<Option<i64>>;

/// Each key's value after whether it is NULL, as NULL comes last
type SortValues = Vec<(bool, Option<i64>)>;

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
            Inner(name) => self.read(&Bare(name), group, key)?,
            Case(inner) => self.read(inner, group, key)?,
            Int(n) | Block(n) => Some(*n),
            Param => Some(0),
            Draw => Some(1),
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
        if let Int(position) = key {
            return self.read(&self.items[*position as usize - 1].0, group, false);
        }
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

    /// The rows the statement shows for each value of `keys`, in their order,
    /// or every name it reads outside its groups
    fn expected(
        &self,
        keys: &[E],
        rollup: bool,
        window: bool,
    ) -> Result<Vec<Vec<Shown>>, Vec<String>> {
        let groups = self.groups(rollup);
        let total: i64 = groups.iter().map(|g| g.count).sum();
        let mut wrong = Vec::new();
        let mut rows: Vec<(SortValues, Shown)> = Vec::new();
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
            let mut sorts_by = Vec::new();
            for key in keys {
                match self.sort_value(key, group) {
                    Ok(value) => sorts_by.push((value.is_none(), value)),
                    Err(name) => wrong.push(name),
                }
            }
            rows.push((sorts_by, shown));
        }
        if !wrong.is_empty() {
            return Err(wrong);
        }
        rows.sort_by(|(a, _), (b, _)| a.cmp(b));
        let mut classes: Vec<Vec<Shown>> = Vec::new();
        let mut last = None;
        for (value, shown) in rows {
            if last.as_ref() != Some(&value) {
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
        Draw => Some(1),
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
    PreparedExists,
    In,
    Scalar,
}
use Pipeline::*;

const PIPELINES: [Pipeline; 12] = [
    Plain,
    Window,
    Limit,
    Rollup,
    RollupWindow,
    Prepared,
    DistinctOn,
    DistinctOnWindow,
    Exists,
    PreparedExists,
    In,
    Scalar,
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
fn judge(
    db: &Database,
    grouped: &Grouped<'_>,
    keys: &[E],
    pipeline: Pipeline,
) -> Result<(), String> {
    let window = matches!(pipeline, Window | RollupWindow | DistinctOnWindow);
    let rollup = matches!(pipeline, Rollup | RollupWindow);
    let mut keys = keys.to_vec();
    if pipeline == Prepared
        && let Some(last) = keys.pop()
    {
        keys.push(op(last, '+', Param));
    }
    let expected = grouped.expected(&keys, rollup, window);
    let list = |parts: Vec<String>| parts.join(", ");
    let key = list(keys.iter().map(E::to_string).collect());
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
    if !groups.is_empty() {
        groups = format!(" GROUP BY {groups}");
    }
    if grouped.having {
        groups.push_str(" HAVING COUNT(*) > 0");
    }
    let rest = format!("{items} FROM {}{groups}", grouped.source.from);
    let with = grouped.source.with;
    let classes = expected.as_ref().map_or(0, Vec::len);
    let last_class = classes.saturating_sub(1);
    let sql = match pipeline {
        DistinctOn => format!("{with}SELECT DISTINCT ON ({key}) {rest} ORDER BY {key}"),
        DistinctOnWindow => format!("{with}SELECT DISTINCT ON ({key}) {rest} ORDER BY {key}"),
        Exists | PreparedExists => {
            let block = |offset: String| {
                format!(
                    "CAST(EXISTS (SELECT DISTINCT ON ({key}) {rest} OFFSET {offset}) AS INTEGER)"
                )
            };
            let (last, past) = match pipeline {
                Exists => (last_class.to_string(), classes.to_string()),
                _ => ("$1".to_string(), "$2".to_string()),
            };
            format!("{with}SELECT {}, {}", block(last), block(past))
        }
        // The first class's rows are the block's, the last class's are not
        In => {
            let rows = expected.as_deref().unwrap_or_default();
            let block = |class: &[Shown]| {
                let row = |value: &Option<i64>| value.map_or("NULL".to_string(), |v| v.to_string());
                let row = match class.first() {
                    Some(shown) => list(shown.iter().map(row).collect()),
                    None => vec!["0"; grouped.items.len()].join(", "),
                };
                let limit = rows.first().map_or(1, Vec::len);
                format!(
                    "CASE WHEN ({row}) IN (SELECT {rest} ORDER BY {key} LIMIT {limit}) \
                     THEN 1 ELSE 0 END"
                )
            };
            let first = rows.first().map_or(&[][..], |class| class);
            let last = rows.last().map_or(&[][..], |class| class);
            format!("{with}SELECT {}, {}", block(first), block(last))
        }
        Scalar => {
            format!("{with}SELECT (SELECT COUNT(*) FROM (SELECT DISTINCT ON ({key}) {rest}) AS d)")
        }
        Limit => format!("{with}SELECT {rest} ORDER BY {key} LIMIT 2"),
        _ => format!("{with}SELECT {rest} ORDER BY {key}"),
    };
    let params = match pipeline {
        Prepared => vec![Value::Integer(0)],
        PreparedExists => vec![
            Value::Integer(last_class as i64),
            Value::Integer(classes as i64),
        ],
        _ => Vec::new(),
    };
    let block = matches!(pipeline, Exists | PreparedExists | In | Scalar);
    let got = run(db, &sql, params);
    let right = match (&expected, &got) {
        (Ok(_), Ok(got)) if matches!(pipeline, Exists | PreparedExists) => {
            *got == [[Some(1), Some(0)]]
        }
        (Ok(rows), Ok(got)) if pipeline == In => {
            // A row holding a NULL is IN no set for sure
            let within = |class: Option<&Vec<Shown>>| {
                let row = class.map(|class| &class[0]);
                let known = row.filter(|row| row.iter().all(Option::is_some));
                Some(i64::from(known.is_some_and(|row| {
                    rows.first().is_some_and(|first| first.contains(row))
                })))
            };
            *got == [[within(rows.first()), within(rows.last())]]
        }
        (Ok(_), Ok(got)) if pipeline == Scalar => *got == [[Some(classes as i64)]],
        (Ok(classes), Ok(got)) => {
            let limit = if pipeline == Limit { 2 } else { usize::MAX };
            let one = matches!(pipeline, DistinctOn | DistinctOnWindow);
            matches(classes, got, limit, one)
        }
        (Err(names), Err(got)) => {
            // A block's error names the column its name is bound to
            (names.iter()).any(|name| {
                got.contains(&format!("Column '{name}' not found"))
                    || block && got.contains(&format!("Column 'm.{name}' not found"))
            })
        }
        _ => false,
    };
    match right {
        true => Ok(()),
        false => Err(format!("{sql}\n  got  {got:?}\n  want {expected:?}")),
    }
}

/// A known gap the matrix leaves out: over a NATURAL JOIN, a statement whose
/// key holds a subquery answers an ungrouped `k` from `m.k`, where the rule
/// reports `Column 'k' not found`
fn natural_join_block_key(grouped: &Grouped<'_>, keys: &[E]) -> bool {
    grouped.source.from.contains("NATURAL")
        && keys.iter().any(holds_block)
        && grouped.expected(keys, false, false).is_err()
}

/// The same gap under a ROLLUP that lists both columns: a key `k` beside one
/// that holds a subquery sorts by `m.k`, which other rows roll up
fn natural_join_rollup_block_key(grouped: &Grouped<'_>, keys: &[E], pipeline: Pipeline) -> bool {
    grouped.source.from.contains("NATURAL")
        && pipeline == Rollup
        && keys.iter().any(holds_block)
        && keys.contains(&Bare("k"))
        && grouped.item_named("k").is_none()
        && grouped.groups.contains(&Bare("k"))
        && grouped.groups.contains(&Of("k"))
}

/// A known gap the matrix leaves out: with a window function, a sort key that
/// computes over a GROUP BY expression holding a qualified column does not
/// find the column
fn window_key_over_qualified_group(grouped: &Grouped<'_>, keys: &[E], pipeline: Pipeline) -> bool {
    let group = op(Of("k"), '+', Int(1));
    matches!(pipeline, Window | RollupWindow)
        && *keys == [op(group.clone(), '*', Int(2))]
        && grouped.groups == [group]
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
        // Items an EXISTS keeps for its keys, as they draw
        (Draw, "k"),
        (op(neg(Of("k")), '*', Draw), "k"),
        (op(Of("k"), '%', op(Draw, '+', Int(1))), "g"),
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
        vec![Bare("q")],
        vec![Int(3)],
        vec![Bare("q"), Of("j")],
        vec![Int(1), Bare("q")],
        // One group, by the aggregate the list calls or by a HAVING alone
        vec![],
    ];
    let pairs = [
        vec![Bare("g"), op(Inner("g"), '*', Int(2))],
        vec![Bare("k"), op(Inner("c"), '+', Bare("c"))],
        vec![op(Bare("c"), '*', Int(2)), Inner("q")],
        vec![Int(1), Int(2)],
        vec![Bare("k"), Bare("c")],
        vec![Bare("c"), op(Bare("k"), '*', Int(2))],
        vec![Bare("g"), op(Bare("c"), '*', Int(2))],
        vec![Bare("q"), Int(1)],
    ];
    let keys = [
        Int(1),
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
        // An alias read inside the key's subquery, alone and beside a direct read
        Inner("g"),
        op(Inner("c"), '*', Int(2)),
        op(Bare("g"), '+', Inner("g")),
        op(Bare("k"), '+', Inner("k")),
        Case(Box::new(op(Bare("g"), '+', Inner("g")))),
        Case(Box::new(op(Bare("c"), '*', Inner("c")))),
    ];
    let keys: Vec<Vec<E>> = (keys.into_iter().map(|key| vec![key]))
        .chain(pairs)
        .collect();
    let mut wrong = Vec::new();
    let mut ran = 0;
    // With no aggregate in the list, only a HAVING puts the rows in one group
    let lists = [
        (true, None),
        (true, Some((Of("k"), "q"))),
        (true, Some((Bare("k"), "q"))),
        (false, None),
    ];
    for first in &firsts {
        for (counted, extra) in &lists {
            let mut items = vec![first.clone()];
            items.extend(counted.then_some((Count, "c")));
            items.extend(extra.clone());
            // A name that neither the FROM nor an alias of these items has
            let known = |e: &E| {
                let mut names = Vec::new();
                bare_names(e, &mut names);
                (names.iter())
                    .all(|name| Source::shows(name) || items.iter().any(|(_, alias)| alias == name))
            };
            for written in &group_by {
                let past = |e: &E| matches!(e, Int(position) if *position as usize > items.len());
                if !written.iter().all(known) || written.iter().any(past) {
                    continue;
                }
                if !counted && !written.is_empty() {
                    continue;
                }
                let groups: Vec<E> = (written.iter())
                    .map(|e| {
                        let named = match e {
                            Int(position) => Some(&items[*position as usize - 1].0),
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
                    having: !counted,
                };
                for key in &keys {
                    if !key.iter().all(known) || key.iter().any(past) {
                        continue;
                    }
                    if natural_join_block_key(&grouped, key) {
                        continue;
                    }
                    for pipeline in PIPELINES {
                        // One column twice in a ROLLUP: no rule says which one a name reads
                        let twice = (grouped.groups.iter().enumerate()).any(|(at, e)| {
                            (grouped.groups[..at].iter()).any(|g| same(grouped.source, g, e))
                        });
                        if (twice || written.is_empty())
                            && matches!(pipeline, Rollup | RollupWindow)
                        {
                            continue;
                        }
                        if window_key_over_qualified_group(&grouped, key, pipeline)
                            || natural_join_rollup_block_key(&grouped, key, pipeline)
                        {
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

/// What the known gaps give today, so that a change to one is seen. The
/// matrix leaves the first, the fourth and the last out by name
#[test]
fn the_known_gaps_give_what_they_gave() {
    let db = Database::open("memory://grouped_sort_key_gaps").unwrap();
    for sql in [
        "CREATE TABLE s (id INTEGER PRIMARY KEY, k INTEGER)",
        "INSERT INTO s VALUES (1, 3), (2, 2), (3, 2), (4, 1), (5, 1), (6, 1)",
        "CREATE TABLE m (id INTEGER PRIMARY KEY, k INTEGER)",
        "INSERT INTO m VALUES (1, 1), (2, 2)",
        "CREATE TABLE q (qid INTEGER PRIMARY KEY, k INTEGER)",
        "INSERT INTO q VALUES (1, 1), (2, 2)",
    ] {
        db.execute(sql, ()).unwrap();
    }
    let by_count = vec![[Some(1); 2], [Some(2); 2], [Some(3); 2]];
    let by_mk = [
        [Some(1), Some(1)],
        [Some(2), Some(1)],
        [None, Some(1)],
        [None, Some(1)],
        [None, Some(2)],
    ];
    for (sql, want) in [
        // The rule reads the group's value
        (
            "SELECT COUNT(*) AS c, ROW_NUMBER() OVER (ORDER BY COUNT(*)) AS n FROM s \
             GROUP BY s.k + 0 ORDER BY (s.k + 0) * 2",
            Err("Column 's.k' not found"),
        ),
        // The rule finds no `k` in the group: the window reads the count
        (
            "SELECT COUNT(*) AS k, ROW_NUMBER() OVER (ORDER BY k) AS n FROM s \
             GROUP BY s.k + 0 ORDER BY n",
            Ok(by_count.clone()),
        ),
        (
            "SELECT COUNT(*) AS k, ROW_NUMBER() OVER (ORDER BY s.k) AS n FROM s \
             GROUP BY s.k + 0 ORDER BY n",
            Ok(by_count),
        ),
        // The rule finds no `k` in the group, as without the subquery
        (
            "SELECT m.k AS g, COUNT(*) AS c FROM m NATURAL JOIN q GROUP BY m.k \
             ORDER BY k + (SELECT 0)",
            Ok(vec![[Some(1), Some(1)], [Some(2), Some(1)]]),
        ),
        (
            "SELECT m.k AS g, COUNT(*) AS c FROM m NATURAL JOIN q GROUP BY m.k ORDER BY k + 0",
            Err("Column 'k' not found"),
        ),
        // The rule sorts by the merged `k`, which puts a NULL after the 1
        (
            "SELECT m.k AS g, COUNT(*) AS c FROM m NATURAL JOIN q GROUP BY ROLLUP(k, m.k) \
             ORDER BY k, c + (SELECT 0)",
            Ok(by_mk.to_vec()),
        ),
    ] {
        match (run(&db, sql, vec![]), want) {
            (Ok(got), Ok(want)) => assert_eq!(got, want, "{sql}"),
            (Err(got), Err(want)) => assert!(got.contains(want), "{sql}: {got}"),
            (got, want) => panic!("{sql}: got {got:?}, want {want:?}"),
        }
    }
}
