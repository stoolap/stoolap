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

//! Which indexes read a WHERE: one rule, for a statement's plan and for a
//! scan nobody planned. A plan holds no values; a run reads them from the
//! condition it scans by

use std::sync::Arc;

use smallvec::SmallVec;

use crate::common::names::eq_names;
use crate::core::{DataType, IndexType, Operator, Schema};
use crate::storage::expression::{BetweenExpr, Expression, InListExpr};
use crate::storage::traits::Index;

use super::VersionStore;

/// A WHERE term as the index rule reads it
#[derive(Clone, Copy)]
pub enum Term<'a> {
    And,
    Or,
    /// `column operator value`
    Compare {
        column: &'a str,
        operator: Operator,
    },
    /// `column BETWEEN low AND high`
    Between {
        column: &'a str,
    },
    /// `column IN (values)`
    In {
        column: &'a str,
    },
    /// `column LIKE pattern`, its pattern a prefix or, when `per_run`, a
    /// parameter whose bound pattern may have none
    LikePrefix {
        column: &'a str,
        per_run: bool,
    },
    Other,
}

/// A WHERE tree the index rule reads: the bound statement's at preparation,
/// the scan's condition otherwise
pub trait IndexTerm {
    fn term<'s>(&'s self, schema: &'s Schema) -> Term<'s>;
    /// Each operand of an AND or OR term
    fn each_operand<'s>(&'s self, each: &mut dyn FnMut(&'s Self));
}

impl<'e> IndexTerm for dyn Expression + 'e {
    fn term<'s>(&'s self, _schema: &'s Schema) -> Term<'s> {
        if let Some((column, operator, _)) = self.get_comparison_info() {
            return Term::Compare { column, operator };
        }
        if self.get_and_operands().is_some() {
            return Term::And;
        }
        if self.get_or_operands().is_some() {
            return Term::Or;
        }
        let any = self.as_any();
        if let Some(between) = any.downcast_ref::<BetweenExpr>() {
            return match (between.is_negated(), between.get_column_name()) {
                (false, Some(column)) => Term::Between { column },
                _ => Term::Other,
            };
        }
        if let Some(list) = any.downcast_ref::<InListExpr>() {
            return match (list.is_not(), list.get_column_name()) {
                (false, Some(column)) => Term::In { column },
                _ => Term::Other,
            };
        }
        match self.get_like_prefix_info() {
            Some((column, prefix, false))
                if crate::core::pattern::Pattern::prefix_range_end(&prefix).is_some() =>
            {
                Term::LikePrefix {
                    column,
                    per_run: false,
                }
            }
            _ => Term::Other,
        }
    }

    fn each_operand<'s>(&'s self, each: &mut dyn FnMut(&'s Self)) {
        let operands = self.get_and_operands().or_else(|| self.get_or_operands());
        for operand in operands.into_iter().flatten() {
            each(operand.as_ref());
        }
    }
}

/// How an index reads one column's conjuncts
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Read {
    Equal,
    In,
    /// The LIKE pattern's prefix; read only for a bound pattern that has
    /// one when `per_run`, a scan taking the rows otherwise
    LikePrefix {
        per_run: bool,
    },
    Range,
    /// `column <> value` as the two ranges around the value, read only
    /// when the value holds at least as many rows as they do, a scan
    /// taking the rows otherwise
    NotEqual,
}

/// The indexes a WHERE's rows are found by
pub enum IndexPlan {
    /// The row a primary key equality names
    Key,
    /// The rows a primary key IN list's members name, in member order
    Keys,
    /// One index reading one column's conjuncts
    Read { index: Arc<dyn Index>, read: Read },
    /// A multi-column index: equalities on its first `equal` columns, and
    /// bounds on the next one when `ranged`
    Prefix {
        index: Arc<dyn Index>,
        equal: usize,
        ranged: bool,
    },
    /// The rows every read names
    Intersect(Vec<IndexPlan>),
    /// The rows any read names, one read for each operand of an OR
    Union(Vec<IndexPlan>),
    /// An OR whose operands an index reads where it has one, by position,
    /// and a scan asks the others of the rows the reads did not name
    Mixed(Vec<Option<IndexPlan>>),
}

impl std::fmt::Debug for IndexPlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.explain().join("; "))
    }
}

impl IndexPlan {
    /// The plan as EXPLAIN shows it, one line per read, nested reads
    /// indented under their set operation
    pub fn explain(&self) -> Vec<String> {
        let mut lines = Vec::new();
        self.explain_into(0, &mut lines);
        lines
    }

    /// Whether the plan lists primary keys, which are row ids: it reads no
    /// index, and its ids name the transaction's own rows too
    pub fn names_keys(&self) -> bool {
        matches!(self, Self::Key | Self::Keys)
    }

    /// Whether every row the plan names is found by an equality or an IN
    /// list on some column, so it names no more rows than that holds
    pub fn reads_equality(&self) -> bool {
        match self {
            Self::Key | Self::Keys => true,
            Self::Read { read, .. } => matches!(read, Read::Equal | Read::In),
            Self::Prefix { equal, .. } => *equal > 0,
            Self::Intersect(reads) => reads.iter().any(Self::reads_equality),
            Self::Union(_) | Self::Mixed(_) => false,
        }
    }

    fn explain_into(&self, depth: usize, lines: &mut Vec<String>) {
        let indent = "  ".repeat(depth);
        match self {
            Self::Key => lines.push(format!("{indent}PkKey")),
            Self::Keys => lines.push(format!("{indent}PkKeys")),
            Self::Mixed(reads) => {
                lines.push(format!("{indent}MixedOr"));
                for read in reads {
                    match read {
                        Some(read) => read.explain_into(depth + 1, lines),
                        None => lines.push(format!("{indent}  Scan")),
                    }
                }
            }
            Self::Read { index, read } => lines.push(format!(
                "{indent}Index {} ({} {})",
                index.name(),
                index.column_names()[0],
                match read {
                    Read::Equal => "=",
                    Read::In => "IN",
                    Read::LikePrefix { per_run: false } => "LIKE prefix",
                    Read::LikePrefix { per_run: true } =>
                        "LIKE prefix, if the bound pattern has one",
                    Read::Range => "range",
                    Read::NotEqual => "<> as two ranges, if the value holds most rows",
                }
            )),
            Self::Prefix {
                index,
                equal,
                ranged,
            } => {
                let columns = index.column_names();
                let mut keys: Vec<String> =
                    columns[..*equal].iter().map(|c| format!("{c} =")).collect();
                if *ranged {
                    keys.push(format!("{} range", columns[*equal]));
                }
                lines.push(format!(
                    "{indent}CompositeIndex {} ({})",
                    index.name(),
                    keys.join(", ")
                ));
            }
            Self::Intersect(reads) | Self::Union(reads) => {
                let name = match self {
                    Self::Intersect(_) => "Intersect, fewest rows first",
                    _ => "Union",
                };
                lines.push(format!("{indent}{name}"));
                for read in reads {
                    read.explain_into(depth + 1, lines);
                }
            }
        }
    }
}

/// The conjuncts of `term`, AND terms opened
pub fn conjuncts<'s, T: IndexTerm + ?Sized>(
    term: &'s T,
    schema: &'s Schema,
    out: &mut SmallVec<[&'s T; 8]>,
) {
    match term.term(schema) {
        Term::And => term.each_operand(&mut |operand| conjuncts(operand, schema, out)),
        _ => out.push(term),
    }
}

/// The operands of an OR term, nested OR terms opened
pub fn disjuncts<'s, T: IndexTerm + ?Sized>(
    term: &'s T,
    schema: &'s Schema,
    out: &mut SmallVec<[&'s T; 4]>,
) {
    match term.term(schema) {
        Term::Or => term.each_operand(&mut |operand| disjuncts(operand, schema, out)),
        _ => out.push(term),
    }
}

/// What a scope's conjuncts ask of one column
struct Asked<'a> {
    column: &'a str,
    equal: bool,
    lower: bool,
    upper: bool,
    listed: bool,
    /// A LIKE prefix, `Some(true)` when each one is a parameter's
    prefixed: Option<bool>,
    apart: bool,
}

/// The indexes that find the rows of `where_` on a table of `schema`, None
/// when no index answers it. A PK equality names its row and a PK list its
/// members' rows; a multi-column index reads equalities on its leading
/// columns and a bounded range on the next; each other column, the PK's
/// bounds among them, is read by its own index, an equality before a list,
/// a LIKE prefix, a range and a `<>`. A truth value equality is left to the
/// scan.
/// An OR is read when each operand is; a `limited` read, one that stops at
/// a count of rows, reads a WHERE that is one OR by its indexed operands
/// first and scans for the others
pub fn decide<T: IndexTerm + ?Sized>(
    store: &VersionStore,
    schema: &Schema,
    where_: &T,
    limited: bool,
) -> Option<IndexPlan> {
    // A key equality alone, a point read's WHERE, answers before the scope
    if let Term::Compare {
        column,
        operator: Operator::Eq,
    } = where_.term(schema)
    {
        let pk = schema.pk_column_index().map(|at| &schema.columns[at].name);
        if pk.is_some_and(|pk| eq_names(pk, column)) {
            return Some(IndexPlan::Key);
        }
    }
    let mut scope = SmallVec::new();
    conjuncts(where_, schema, &mut scope);
    decide_scope(store, schema, &scope, limited)
}

fn decide_scope<T: IndexTerm + ?Sized>(
    store: &VersionStore,
    schema: &Schema,
    scope: &[&T],
    limited: bool,
) -> Option<IndexPlan> {
    let pk = schema
        .pk_column_index()
        .map(|index| schema.columns[index].name.as_str());
    let mut asked: SmallVec<[Asked<'_>; 4]> = SmallVec::new();
    let mut ors: SmallVec<[&T; 2]> = SmallVec::new();
    for &conjunct in scope {
        let term = conjunct.term(schema);
        let (column, operator) = match term {
            Term::Compare { column, operator } => (column, Some(operator)),
            Term::Between { column } | Term::In { column } | Term::LikePrefix { column, .. } => {
                (column, None)
            }
            Term::Or => {
                ors.push(conjunct);
                continue;
            }
            Term::And | Term::Other => continue,
        };
        if operator == Some(Operator::Eq) && pk.is_some_and(|pk| eq_names(pk, column)) {
            return Some(IndexPlan::Key);
        }
        let at = match asked.iter().position(|a| eq_names(a.column, column)) {
            Some(at) => at,
            None => {
                asked.push(Asked {
                    column,
                    equal: false,
                    lower: false,
                    upper: false,
                    listed: false,
                    prefixed: None,
                    apart: false,
                });
                asked.len() - 1
            }
        };
        let a = &mut asked[at];
        match (term, operator) {
            (_, Some(Operator::Eq)) => a.equal = true,
            (_, Some(Operator::Gt | Operator::Gte)) => a.lower = true,
            (_, Some(Operator::Lt | Operator::Lte)) => a.upper = true,
            (Term::Between { .. }, _) => (a.lower, a.upper) = (true, true),
            (Term::In { .. }, _) => a.listed = true,
            (Term::LikePrefix { per_run, .. }, _) => {
                a.prefixed = Some(a.prefixed.unwrap_or(true) && per_run)
            }
            (_, Some(Operator::Ne)) => a.apart = true,
            _ => {}
        }
    }
    if asked
        .iter()
        .any(|a| a.listed && pk.is_some_and(|pk| eq_names(pk, a.column)))
    {
        return Some(IndexPlan::Keys);
    }
    let mut reads: SmallVec<[IndexPlan; 2]> = SmallVec::new();
    let equal: SmallVec<[&str; 4]> = asked.iter().filter(|a| a.equal).map(|a| a.column).collect();
    // Two columns at least: two equalities, or one and another's range
    let pair = equal.len() >= 2 || (equal.len() == 1 && asked.iter().any(|a| a.upper && !a.equal));
    let prefix = pair.then(|| composite(store, &asked, &equal, 2)).flatten();
    let covered = prefix.as_ref().map_or(&[][..], |(index, (equal, ranged))| {
        &index.column_names()[..equal + *ranged as usize]
    });
    for a in &asked {
        if covered.iter().any(|c| eq_names(c, a.column)) {
            continue;
        }
        let Some(index) = store.get_index_by_column(a.column) else {
            // A column only a multi-column index leads is read by it
            if let Some((index, (1, ranged))) = composite(store, &asked, &[a.column], 1) {
                reads.push(IndexPlan::Prefix {
                    index,
                    equal: 1,
                    ranged,
                });
            }
            continue;
        };
        let truth = index.data_types() == [DataType::Boolean];
        let ranges = !matches!(index.index_type(), IndexType::Hash | IndexType::Bitmap);
        let read = if a.equal && !truth {
            Read::Equal
        } else if a.listed {
            Read::In
        } else if let Some(per_run) = a
            .prefixed
            .filter(|_| ranges && index.data_types() == [DataType::Text])
        {
            Read::LikePrefix { per_run }
        } else if (a.lower || a.upper) && ranges {
            Read::Range
        } else if a.apart && ranges && !truth {
            Read::NotEqual
        } else {
            continue;
        };
        reads.push(IndexPlan::Read { index, read });
    }
    if let Some((index, (equal, ranged))) = prefix {
        reads.insert(
            0,
            IndexPlan::Prefix {
                index,
                equal,
                ranged,
            },
        );
    }
    let whole_or = limited && scope.len() == 1 && ors.len() == 1;
    for or in ors {
        let mut operands = SmallVec::new();
        disjuncts(or, schema, &mut operands);
        let plans: Vec<Option<IndexPlan>> = operands
            .iter()
            .map(|&operand| {
                let mut scope = SmallVec::new();
                conjuncts(operand, schema, &mut scope);
                decide_scope(store, schema, &scope, false)
            })
            .collect();
        // A limited read of a WHERE that is one OR, some of its operands
        // indexed, reads those and scans for the others
        if plans.iter().all(Option::is_some) {
            reads.push(IndexPlan::Union(plans.into_iter().flatten().collect()));
        } else if whole_or && plans.iter().any(Option::is_some) {
            return Some(IndexPlan::Mixed(plans));
        }
    }
    match reads.len() {
        0 => None,
        1 => reads.pop(),
        _ => Some(IndexPlan::Intersect(reads.into_vec())),
    }
}

/// Whether no row whose `column` is NULL passes `where_`: one of its
/// conjuncts compares the column, and every comparison but IS NULL is
/// unknown on NULL
pub fn excludes_null<T: IndexTerm + ?Sized>(where_: &T, schema: &Schema, column: &str) -> bool {
    let mut scope = SmallVec::new();
    conjuncts(where_, schema, &mut scope);
    scope.iter().any(|conjunct| match conjunct.term(schema) {
        Term::Compare {
            column: c,
            operator,
        } => operator != Operator::IsNull && eq_names(c, column),
        Term::Between { column: c }
        | Term::In { column: c }
        | Term::LikePrefix { column: c, .. } => eq_names(c, column),
        Term::And | Term::Or | Term::Other => false,
    })
}

/// The multi-column index whose leading columns are `columns`, in that
/// order, which an ORDER BY of them walks in key order; None leaves the
/// order to a sort
pub fn keys_order_index(store: &VersionStore, columns: &[&str]) -> Option<Arc<dyn Index>> {
    store.get_all_indexes().into_iter().find(|index| {
        let names = index.column_names();
        index.index_type() == IndexType::MultiColumn
            && names.len() >= columns.len()
            && names
                .iter()
                .zip(columns)
                .all(|(name, column)| eq_names(name, column))
    })
}

/// The index a top-k read of `column` walks in key order under `where_`, a
/// conjunction of comparisons: a multi-column index its equalities lead,
/// walked on its next column, or the column's own index under bounds on it
/// alone. None leaves the order to a sort
pub fn top_k_walk<T: IndexTerm + ?Sized>(
    store: &VersionStore,
    schema: &Schema,
    where_: &T,
    column: &str,
) -> Option<IndexPlan> {
    let mut scope = SmallVec::new();
    conjuncts(where_, schema, &mut scope);
    let mut compares: SmallVec<[(&str, Operator); 8]> = SmallVec::new();
    for conjunct in scope {
        let Term::Compare { column, operator } = conjunct.term(schema) else {
            return None;
        };
        compares.push((column, operator));
    }
    let equal: SmallVec<[&str; 4]> = compares
        .iter()
        .filter(|(_, operator)| *operator == Operator::Eq)
        .map(|(column, _)| *column)
        .collect();
    let prefix = (!equal.is_empty())
        .then(|| store.get_multi_column_index(&equal))
        .flatten()
        .filter(|(index, matched)| index.column_names().len() > *matched);
    if let Some((index, equal)) = prefix {
        if !eq_names(&index.column_names()[equal], column) {
            return None;
        }
        let ranged = compares
            .iter()
            .any(|(name, operator)| eq_names(name, column) && *operator != Operator::Eq);
        return Some(IndexPlan::Prefix {
            index,
            equal,
            ranged,
        });
    }
    let bounded = compares.iter().all(|(name, operator)| {
        eq_names(name, column)
            && matches!(
                operator,
                Operator::Gt | Operator::Gte | Operator::Lt | Operator::Lte
            )
    });
    let index = store.get_index_by_column(column)?;
    bounded.then_some(IndexPlan::Read {
        index,
        read: Read::Range,
    })
}

/// The multi-column index `equal`'s columns lead, with how many it reads by
/// equality and whether it reads the next column's range, when it reads at
/// least `least` columns. A range needs an upper bound, and the next column
/// must be the index's last: a bound shorter than the keys cuts them wrongly
fn composite(
    store: &VersionStore,
    asked: &[Asked<'_>],
    equal: &[&str],
    least: usize,
) -> Option<(Arc<dyn Index>, (usize, bool))> {
    if equal.is_empty() {
        return None;
    }
    let (index, matched) = store.get_multi_column_index(equal)?;
    let columns = index.column_names();
    let ranged = matched + 1 == columns.len()
        && asked
            .iter()
            .any(|a| a.upper && eq_names(a.column, &columns[matched]));
    (matched + ranged as usize >= least).then_some((index, (matched, ranged)))
}
